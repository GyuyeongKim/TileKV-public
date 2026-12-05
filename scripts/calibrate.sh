#!/usr/bin/env bash
# Measures the cost models of a model on this CPU for context-aware step formation, and writes
# tilekv/cost/CPU/MODEL.{vllm,bf16,int8}.json. It runs the measurements below one after the other on this machine,
# which should be idle, with SMT off and the performance governor. A finished measurement is kept, so running the
# script again only does what is missing. scripts/calibrate.py describes how the measurements become a cost model.
#
#   t0                   12 single requests, GAP_S apart, with prefix caching off: documents cut at 1K to 24K tokens
#                        with a question (a document shorter than the cut is sent whole)
#   steps-uU             one 8K-token request computed with a token budget of U per step, then the same request three
#                        more times, as hits; for U = 64, 128, 256, 512, 2048, with vLLM's kernel and with shared-read
#                        hit attention
#   steps-u64-profile    the same at U = 64 with vLLM's kernel under vLLM's torch profiler
#   agent                the agent workload at DECODE_RATE sessions/s, with vLLM and with engine-native KV, for the
#                        decode-only steps
#   bench_linear         the linear layers at 1, 16 and 32 rows, three rounds (dense models)
#   rows-probe           1 to 64 requests that decode together (mixture-of-experts models)
#   bench_attention      hit attention of the hit's new tokens over 8,192 tokens in both kernels
#
#   CPU           name of this CPU for the cost models, for example xeon-gold-6530 (required)
#   CPU_INFO      one line about it for the files (default: the model name of /proc/cpuinfo and the model cores)
#   MODEL         model name under MODEL_DIR (default qwen3-8b-w8a8)
#   DECODE_RATE   session rate of the agent runs (default 0.06, the rate used on the Xeon Gold 5512U). The runs should
#                 hold many decode requests at once without overloading the server.
#   GAP_S         seconds between the single requests of t0, and from the cold request of a step run to its first
#                 hit (default 60 and 40, enough on the Xeon Gold 5512U). A request must finish before the next one
#                 is sent; scripts/calibrate.py stops otherwise and names the gap that this machine needs. These runs
#                 carry the gap in place of a rate in their directory name, so another GAP_S measures them again.
#   OUT           directory of the measurements (default calibration/CPU). When a measurement was made more than
#                 once, for example the agent runs at another DECODE_RATE, the newest finished run is used.
#   DATA, MODEL_DIR, PYTHON, MODEL_CPUS, FRONT_CPUS, CLIENT_CPUS, KV_GIB   as scripts/run.sh
set -uo pipefail
cd "$(dirname "$0")/.."
: "${CPU:?CPU=<a name for this CPU>}"
export MODEL=${MODEL:-qwen3-8b-w8a8} CPU DATA=${DATA:-data} MODEL_DIR=${MODEL_DIR:-models} PYTHON=${PYTHON:-python3}
export OUT=${OUT:-calibration/$CPU} STEP_LOG=1
DECODE_RATE=${DECODE_RATE:-0.06}
NCPU=$(getconf _NPROCESSORS_ONLN)
MODEL_CPUS=${MODEL_CPUS:-1-$((NCPU - 2))}
export MODEL_CPUS
M=$MODEL_DIR/$MODEL W=$DATA/$MODEL C=$OUT/$MODEL
die() { echo "$*" >&2; exit 1; }
run() { bash scripts/run.sh "$@" < /dev/null || die "failed: scripts/run.sh $*"; }
moe() { "$PYTHON" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1] + '/config.json')).get('num_experts') else 1)" "$M"; }

"$PYTHON" -m tilekv.build > /dev/null || die "the kernels do not build (python -m tilekv.build)"
"$PYTHON" scripts/datasets.py --data "$DATA" --models "$MODEL_DIR" --model "$MODEL" warm agent > /dev/null || die "scripts/datasets.py failed"
mkdir -p "$C"

# ---- t0: two requests at each length (a document cut at that length and a question), 16 output tokens
if [ ! -s "$C/t0.txt" ]; then
  : > "$C/t0.part"
  for L in 1000 2000 4000 8000 16000 24000; do
    "$PYTHON" scripts/workloads/loogle.py "$DATA/raw/shortdep_qa.jsonl" "$M" "$C/t0_$L.txt" 2 $L --outcap 16 --seed 1 > /dev/null \
      || die "scripts/workloads/loogle.py failed"
    awk '/^S /{n++} n<=2' "$C/t0_$L.txt" >> "$C/t0.part"
    rm -f "$C/t0_$L.txt"*
  done
  mv "$C/t0.part" "$C/t0.txt"
fi
N=$(grep -c "^S " "$C/t0.txt")
T0_GAP=${GAP_S:-60} HIT_GAP=${GAP_S:-40}
{ echo "# $N requests $T0_GAP s apart"; for i in $(seq 0 $((N - 1))); do echo "$((i * T0_GAP)).000000 $i"; done; } > "$C/t0_arr.txt"
PREFIX_CACHE=0 SESSIONS=$C/t0.txt ARRIVALS=$C/t0_arr.txt run vllm t0 "$T0_GAP"

# ---- steps: the first request of the 8K documents, cold, then three hits on it
head -n 2 "$W/loogle_d20_t8000.txt" > "$C/one.txt"
printf '0.0 0\n%d.0 0\n%d.0 0\n%d.0 0\n' "$HIT_GAP" $((HIT_GAP + 5)) $((HIT_GAP + 10)) > "$C/one_arr.txt"
for u in 64 128 256 512 2048; do
  budget="--max-num-batched-tokens $u --max-num-seqs $(( u < 128 ? u : 128 ))"
  for system in vllm tilekv-shared-reads; do
    SERVER_ARGS=$budget SESSIONS=$C/one.txt ARRIVALS=$C/one_arr.txt run $system steps-u$u "$HIT_GAP"
  done
done
PROFILE=1 SERVER_ARGS="--max-num-batched-tokens 64 --max-num-seqs 64" SESSIONS=$C/one.txt ARRIVALS=$C/one_arr.txt \
  run vllm steps-u64-profile "$HIT_GAP"

# ---- decode-only steps
run vllm agent "$DECODE_RATE"
run tilekv-native-kv agent "$DECODE_RATE"

# ---- small numbers of rows, and the two attention kernels on the hit
PRELOAD=$("$PYTHON" -c "from tilekv.cli import preload; print(preload())") || die "tilekv is not installed in $PYTHON"
first=${MODEL_CPUS%-*} last=${MODEL_CPUS#*-}
pinned() {   # as vLLM pins its worker: one OpenMP thread per model core
  OMP_NUM_THREADS=$((last - first + 1)) KMP_AFFINITY="granularity=fine,explicit,proclist=[$(seq -s, "$first" "$last")]" \
    KMP_BLOCKTIME=5 KMP_TPAUSE=0 LD_PRELOAD=$PRELOAD taskset -c "$MODEL_CPUS" "$@"
}
if moe; then
  [ -s "$C/rows.req" ] || "$PYTHON" scripts/workloads/rows_probe.py "$M" "$C/rows" > /dev/null || die "rows_probe.py failed"
  CLIENT=trace SESSIONS=$C/rows.req ARRIVALS=$C/rows.arr run vllm rows-probe 0
elif [ ! -s "$C/bench_linear.jsonl" ]; then
  for _ in 1 2 3; do pinned "$PYTHON" scripts/bench_linear.py "$M" --rows 1,16,32 || die "bench_linear.py failed"; done > "$C/bench_linear.part"
  mv "$C/bench_linear.part" "$C/bench_linear.jsonl"
fi
if [ ! -s "$C/bench_attention.jsonl" ]; then
  HIT=$("$PYTHON" scripts/calibrate.py "$OUT" "$MODEL" --hit) || die "calibrate.py --hit failed"
  pinned "$PYTHON" scripts/bench_attention.py "$M" --q "$HIT" --ctx 8192 > "$C/bench_attention.part" || die "bench_attention.py failed"
  mv "$C/bench_attention.part" "$C/bench_attention.jsonl"
fi

# ---- the cost models
INFO=${CPU_INFO:-"$(awk -F': ' '/^model name/ {print $2; exit}' /proc/cpuinfo), model cores $MODEL_CPUS"}
mkdir -p "tilekv/cost/$CPU"
"$PYTHON" scripts/calibrate.py "$OUT" "$MODEL" "$INFO" "tilekv/cost/$CPU/$MODEL"
