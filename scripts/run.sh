#!/usr/bin/env bash
# One measured run on this machine: starts the server of SYSTEM, warms it, replays WORKLOAD at RATE with the load
# generator, and stops the server.
#
#   scripts/run.sh SYSTEM WORKLOAD RATE
#
# SYSTEM
#   tilekv               TileKV: engine-native KV, shared-read hit attention, context-aware step formation
#   tilekv-native-kv     TileKV without step formation (vLLM's scheduler)
#   tilekv-shared-reads  shared-read hit attention over vLLM's 16-bit KV, vLLM's scheduler
#   vllm                 vLLM's CPU backend with prefix caching and chunked prefill at its default budget of 2,048 tokens
#   sarathi              vLLM's chunked prefill with a token budget of 512 (Sarathi-Serve)
#   slos-serve           the scheduler of SLOs-Serve in vLLM (baselines/slos_serve.py)
#   pd                   prefill and decode on separate cores, KV passed through shared memory (baselines/pd)
#   vllm-fp8             vLLM with FP8 KV and the upstream fix of its FP8 attention (baselines/build.sh vllm-fp8)
#   sglang               SGLang's CPU backend with its radix prefix cache (baselines/build.sh sglang)
# WORKLOAD (inputs from scripts/datasets.py)
#   loogle               1,951 questions on 105 LooGLE documents cut at 8,000 tokens; every document is sent once before
#                        the run; Poisson arrivals for max(900 s, 90 / RATE)
#   warm-4k|8k|16k       392 questions on 20 documents cut at 4,000 / 8,000 / 16,000 tokens, all stored before the run;
#                        Poisson arrivals until every question is sent
#   chat                 ShareGPT sessions arriving for 600 s, think time exponential with mean 60 s
#   agent                12 coding-agent sessions with the recorded gaps between calls; Poisson session arrivals
#   mooncake-conv, mooncake-tool
#                        the Mooncake conversation / tool-and-agent trace sampled to RATE requests/s, with the trace's
#                        own timestamps, for max(900 s, 90 / RATE) and at most 3,500 s
# RATE is in requests/s (sessions/s for chat and agent).
#
# Environment
#   MODEL        model name under MODEL_DIR (default qwen3-8b-w8a8)   MODEL_DIR  directory of the models (default models)
#   DATA         workload directory (default data)                    OUT        results directory (default results)
#   SEED         seed of the arrivals (default 1)                     KV_GIB     KV cache of the system (default 80,
#                                                                                70 for qwen3-30b-a3b-w8a8; pd always
#                                                                                uses 44 + 12)
#   CPU          name of the cost models of this CPU under tilekv/cost (default xeon-gold-5512u)
#   MODEL_CPUS   cores of the model, FIRST-LAST (default 1 to the last core but one)
#   FRONT_CPUS   cores of the front end of the server (default the last core)
#   CLIENT_CPUS  cores of the load generator (default 0)
#   DRAIN_CAP    end the run this many seconds after the last arrival (default: wait for every request)
#   PYTHON       Python of the environment with vLLM and TileKV (default python3)
#   SGLANG_PYTHON, FP8_PYTHON   Python of the baseline environments (default baselines/build/{sglang,vllm-fp8}/bin/python)
# For measurements other than the workloads above (scripts/calibrate.sh uses them; vLLM-based systems only):
#   SESSIONS, ARRIVALS   replay these files; WORKLOAD is then only the name of the run, and RATE is not used.
#                        CLIENT=trace replays token-id requests with scripts/trace_client.py
#   SERVER_ARGS          more options for the server
#   PREFIX_CACHE=0       turn prefix caching off
#   STEP_LOG=1           record every step of the server in steps.bin (tilekv/steplog.py)
#   PROFILE=1            run vLLM's torch profiler over the measured run (traces in profile/)
#
# Output: OUT/MODEL/WORKLOAD/SYSTEM/r<RATE>_s<SEED>/ with requests.txt (one line per request, see scripts/loadgen.c),
# run.json (settings and versions of the run), server.log, and the logs of the warm-up. A finished run is not repeated.
# One run at a time on a machine: a second one stops at once (lock in /dev/shm).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
SYSTEM=${1:?usage: scripts/run.sh SYSTEM WORKLOAD RATE}
WORKLOAD=${2:?usage: scripts/run.sh SYSTEM WORKLOAD RATE}
RATE=${3:?usage: scripts/run.sh SYSTEM WORKLOAD RATE}
MODEL=${MODEL:-qwen3-8b-w8a8}
MODEL_DIR=${MODEL_DIR:-models}
DATA=${DATA:-data}
OUT=${OUT:-results}
SEED=${SEED:-1}
CPU=${CPU:-xeon-gold-5512u}
PYTHON=${PYTHON:-python3}
NCPU=$(getconf _NPROCESSORS_ONLN)
MODEL_CPUS=${MODEL_CPUS:-1-$((NCPU - 2))}
FRONT_CPUS=${FRONT_CPUS:-$((NCPU - 1))}
CLIENT_CPUS=${CLIENT_CPUS:-0}
MAXLEN=32768
PORT=18100
M=$MODEL_DIR/$MODEL
W=$DATA/$MODEL
RUN=$OUT/$MODEL/$WORKLOAD/$SYSTEM/r${RATE}_s$SEED
log() { echo "$(date +%T) $*"; }
die() { log "$*" >&2; exit 1; }

[ -s "$M/config.json" ] || die "no model in $M"
[ -e "$RUN/done" ] && { log "$RUN is finished"; exit 0; }
BIN=$(dirname "$(command -v "$PYTHON")")
case $MODEL in qwen3-30b-a3b-*) KV=${KV_GIB:-70} ;; *) KV=${KV_GIB:-80} ;; esac   # the larger weights leave less memory
ulimit -n "$(ulimit -Hn)" 2> /dev/null || true   # the load generator holds one socket per request in flight

# ---- the workload: sessions, arrivals, client settings
TOOL='{"type":"function","function":{"name":"bash","description":"Execute a bash command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}'
NOTHINK='"chat_template_kwargs":{"enable_thinking":false}'
EXTRA=$NOTHINK THINK=0 CLIENT_ARGS="" WARM="" TRACE="" NSESS="" DOCS="" SERVER_PYTHON=""
at_least_900() { awk -v r="$RATE" -v cap="${1:-0}" 'BEGIN { d = 90 / r; if (d < 900) d = 900; if (cap && d > cap) d = cap; printf "%d", d }'; }
TOKENS=""   # 1: token-id requests, replayed by scripts/trace_client.py
if [ -n "${SESSIONS:-}" ]; then
  SESS=$SESSIONS
  [ "${CLIENT:-}" = trace ] && TOKENS=1
else
case $WORKLOAD in
  loogle)   SESS=$W/loogle_d105_t8000.txt DUR=$(at_least_900) WARM=1 DOCS=$SESS.docs ;;
  warm-*k)  n=${WORKLOAD#warm-}; SESS=$W/loogle_d20_t${n%k}000.txt DUR=100000 WARM=1 DOCS=$SESS.docs ;;
  chat)     SESS=$W/sharegpt.txt DUR=600 THINK=60 CLIENT_ARGS=--think-exp ;;
  agent)    SESS=$W/agent.txt DUR=100000 NSESS=12
            choice=none; [ "$SYSTEM" = sglang ] && choice=auto   # SGLang drops the tool schema from the prompt under "none"
            EXTRA="\"tools\":[$TOOL],\"tool_choice\":\"$choice\",$NOTHINK" ;;
  mooncake-conv|mooncake-tool)
            TRACE=conversation_trace; [ "$WORKLOAD" = mooncake-tool ] && TRACE=toolagent_trace
            DUR=$(at_least_900 3500) SESS=$DATA/raw/$TRACE.jsonl TOKENS=1 ;;
  *) die "unknown workload $WORKLOAD" ;;
esac
fi
[ -s "$SESS" ] || die "no $SESS (scripts/datasets.py)"
mkdir -p "$RUN"
RUN_ABS=$(cd "$RUN" && pwd)
exec 9> /dev/shm/tilekv-run.lock
flock -n 9 || die "another run is in progress on this machine (/dev/shm/tilekv-run.lock)"
if [ -n "${SESSIONS:-}" ]; then
  ARR=${ARRIVALS:?ARRIVALS goes with SESSIONS}
  [ -s "$ARR" ] || die "no $ARR"
elif [ -n "$TRACE" ]; then
  "$PYTHON" scripts/workloads/mooncake.py "$SESS" "$M" "$RUN/trace" --rate "$RATE" --start 0 --dur "$DUR" --seed "$SEED" \
    > "$RUN/workload.log" 2>&1 || die "mooncake.py failed: $(tail -1 "$RUN/workload.log")"
  SESS=$RUN/trace.req ARR=$RUN/trace.arr
else
  N=$(grep -c "^[SR] " "$SESS")
  [ -n "$NSESS" ] && N=$NSESS
  ARR=$RUN/arrivals.txt
  "$PYTHON" scripts/workloads/arrivals.py "$RATE" "$DUR" "$SEED" "$N" "$ARR" 0 > "$RUN/workload.log" 2>&1 \
    || die "arrivals.py failed: $(tail -1 "$RUN/workload.log")"
fi
[ -n "$DOCS" ] && [ -s "$DOCS" ] && cp "$DOCS" "$RUN/docs.txt"
[ -x scripts/loadgen ] && [ scripts/loadgen -nt scripts/loadgen.c ] \
  || cc -O2 -Wall -Wextra -pthread -o scripts/loadgen scripts/loadgen.c -lm || die "the load generator does not build"

# ---- the server
PIDS=() SERVER="" STORE=""
running() { pgrep -f "vllm serve|VLLM::|sglang[.]launch_server|sglang::|scripts/loadgen " > /dev/null; }
for _ in $(seq 120); do running || break; sleep 1; done
running && die "another server or load generator is running on this machine"
finish() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -TERM -- "-$p" 2> /dev/null; done
  sleep 3
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -KILL -- "-$p" 2> /dev/null; done
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && wait "$p" 2> /dev/null; done
  [ -n "$STORE" ] && rm -rf "$STORE"
  for f in /dev/shm/__KMP_REGISTERED_LIB_*; do   # left by OpenMP runtimes of processes that were killed
    [ -O "$f" ] || continue
    p=${f#/dev/shm/__KMP_REGISTERED_LIB_}
    kill -0 "${p%%_*}" 2> /dev/null || rm -f "$f"
  done
  for _ in $(seq 120); do running || break; sleep 1; done
  running && log "still running: $(pgrep -af "vllm serve|VLLM::|sglang" | head -3)"
}
trap finish EXIT

wait_up() {   # port, pid
  for _ in $(seq 1800); do
    curl -sf "http://127.0.0.1:$1/health" > /dev/null && return 0
    kill -0 "$2" 2> /dev/null || return 1
    sleep 1
  done
  return 1
}
pin_front() {   # process group: every process but the model worker goes to the front-end cores
  local worker=""
  for p in $(pgrep -g "$1"); do
    if grep -q "VLLM::Worker" "/proc/$p/cmdline" 2> /dev/null; then worker=$p; else taskset -a -cp "$FRONT_CPUS" "$p" > /dev/null; fi
  done
  [ -n "$worker" ] || die "no VLLM::Worker process in the server's process group"
}
vllm_server() {   # port, cores, KV GiB, log, LD_PRELOAD or "", command and its arguments
  local port=$1 cores=$2 kv=$3 logf=$4 pre=$5 steps="" caching=--enable-prefix-caching
  local -a more=()
  shift 5
  [ "${PREFIX_CACHE:-1}" = 0 ] && caching=--no-enable-prefix-caching
  if [ -n "${STEP_LOG:-}" ]; then
    steps=$RUN_ABS/steps.bin
    [ "$port" = $PORT ] || [ "$port" = 18102 ] || steps=$RUN_ABS/steps_$port.bin
  fi
  [ -n "${PROFILE:-}" ] && more+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$RUN_ABS/profile\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":true}")
  # shellcheck disable=SC2086
  env ${pre:+LD_PRELOAD=$pre} ${steps:+TILEKV_STEP_LOG=$steps} VLLM_CPU_KVCACHE_SPACE="$kv" \
    VLLM_CPU_OMP_THREADS_BIND="$cores" setsid "$@" $caching --enable-prompt-tokens-details \
    --served-model-name "$MODEL" --port "$port" --max-model-len $MAXLEN ${SERVER_ARGS:-} "${more[@]}" > "$logf" 2>&1 &
  SERVER=$!
  PIDS+=("$SERVER")
  wait_up "$port" "$SERVER" || die "the server did not come up: $(grep -E "Error|error" "$logf" | tail -2)"
  pin_front "$SERVER"
}
COST=$ROOT/tilekv/cost/$CPU/$MODEL
PRELOAD=$("$PYTHON" -c "from tilekv.cli import preload; print(preload())") || die "tilekv is not installed in $PYTHON"
case $SYSTEM in
  tilekv)
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "" "$BIN/tilekv" serve "$M" --cost-model "$CPU/$MODEL" ;;
  tilekv-native-kv)
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "" "$BIN/tilekv" serve "$M" --no-step-formation ;;
  tilekv-shared-reads)
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "" "$BIN/tilekv" serve "$M" --kv bf16 --no-step-formation ;;
  vllm)
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "$PRELOAD" "$BIN/vllm" serve "$M" ;;
  sarathi)
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "$PRELOAD" "$BIN/vllm" serve "$M" \
      --max-num-batched-tokens 512 --max-num-seqs 128 ;;
  slos-serve)
    [ -s "baselines/slos_serve_models/$CPU/$MODEL.json" ] || die "no SLOs-Serve model for $MODEL on $CPU"
    export PYTHONPATH=$ROOT/baselines${PYTHONPATH:+:$PYTHONPATH} SLOS_SERVE_MODEL=$ROOT/baselines/slos_serve_models/$CPU/$MODEL.json
    export TILEKV_COST_MODEL=$COST.vllm.json
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "$PRELOAD" "$BIN/vllm" serve "$M" \
      --scheduler-cls slos_serve.SLOsServeScheduler ;;
  pd)
    # Decode on the first 16 model cores with 44 GiB of KV, prefill on the others with 12 GiB, and a 12 GB store in
    # shared memory. The decode and prefill instances take ports 18102 and 18101, and the proxy takes the port of
    # the run.
    first=${MODEL_CPUS%-*} last=${MODEL_CPUS#*-}
    [ $((last - first)) -ge 17 ] || die "pd needs at least 18 model cores"
    STORE=/dev/shm/pdkv
    rm -rf $STORE && mkdir -p $STORE
    taskset -c "$FRONT_CPUS" setsid "$PYTHON" baselines/pd/kv_server.py --store $STORE --port 18300 --cap 12 \
      > "$RUN/kv_server.log" 2>&1 &
    PIDS+=("$!")
    kvc='{"kv_connector":"BlockStoreConnector","kv_connector_module_path":"kv_connector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"save":%s,"load":%s}}'
    export PYTHONPATH=$ROOT/baselines/pd${PYTHONPATH:+:$PYTHONPATH}
    # shellcheck disable=SC2059
    vllm_server 18101 "$((first + 16))-$last" 12 "$RUN/server_prefill.log" "$PRELOAD" "$BIN/vllm" serve "$M" \
      --kv-transfer-config "$(printf "$kvc" true false)"
    "$PYTHON" scripts/warmup.py "$MODEL" 18101 > "$RUN/warmup_prefill.log" 2>&1
    # shellcheck disable=SC2059
    vllm_server 18102 "$first-$((first + 15))" 44 "$RUN/server.log" "$PRELOAD" "$BIN/vllm" serve "$M" \
      --kv-transfer-config "$(printf "$kvc" false true)"
    taskset -c "$FRONT_CPUS" setsid "$PYTHON" baselines/pd/proxy.py --port $PORT --prefill http://127.0.0.1:18101 \
      --decode http://127.0.0.1:18102 > "$RUN/proxy.log" 2>&1 &
    PIDS+=("$!")
    for _ in $(seq 120); do curl -sf http://127.0.0.1:$PORT/health > /dev/null && break; sleep 0.5; done
    curl -sf http://127.0.0.1:$PORT/health > /dev/null || die "the proxy did not come up: $(tail -2 "$RUN/proxy.log")"
    KV="44+12" ;;
  vllm-fp8)
    F=${FP8_PYTHON:-$ROOT/baselines/build/vllm-fp8/bin/python}
    [ -x "$F" ] || die "no $F (baselines/build.sh vllm-fp8)"
    SERVER_PYTHON=$F
    # Started without the preload of tcmalloc and libiomp5, as in the results of the README. With the preload, the
    # TTFT median is up to 10% lower and the SLO attainment the same within one point.
    vllm_server $PORT "$MODEL_CPUS" "$KV" "$RUN/server.log" "" "$(dirname "$F")/vllm" serve "$M" --kv-cache-dtype fp8 ;;
  sglang)
    S=${SGLANG_PYTHON:-$ROOT/baselines/build/sglang/bin/python}
    SERVER_PYTHON=$S
    [ -x "$S" ] || die "no $S (baselines/build.sh sglang)"
    # SGLang sizes its KV cache in tokens: the tokens that KV GiB of 16-bit KV hold, in blocks of 128
    tokens=$("$PYTHON" -c "
import json, sys
c = json.load(open(sys.argv[1] + '/config.json'))
hd = c.get('head_dim') or c['hidden_size'] // c['num_attention_heads']
b = 2 * c['num_hidden_layers'] * c['num_key_value_heads'] * hd * 2
print(int(float(sys.argv[2]) * 2**30 // b) // 128 * 128)" "$M" "$KV")
    U=/usr/lib/x86_64-linux-gnu
    SGLANG_USE_CPU_ENGINE=1 LD_PRELOAD=$U/libtcmalloc.so.4:$U/libtbbmalloc.so.2:$(dirname "$(dirname "$S")")/lib/libiomp5.so \
      SGLANG_CPU_OMP_THREADS_BIND=$MODEL_CPUS setsid "$S" -m sglang.launch_server --model-path "$M" \
      --served-model-name "$MODEL" --trust-remote-code --disable-overlap-schedule --device cpu --tp 1 \
      --quantization w8a8_int8 --host 127.0.0.1 --port $PORT --context-length $MAXLEN --enable-cache-report \
      --enable-metrics --max-total-tokens "$tokens" > "$RUN/server.log" 2>&1 &
    SERVER=$!
    PIDS+=("$SERVER")
    wait_up $PORT "$SERVER" || die "the server did not come up: $(grep -E "Error|error" "$RUN/server.log" | tail -2)"
    worker=""
    for p in $(ps -s "$SERVER" -o pid=); do   # every process but the scheduler, which runs the model
      case "$(cat "/proc/$p/comm" 2> /dev/null)" in
        sglang::schedul*) worker=$p ;;
        *) taskset -a -cp "$FRONT_CPUS" "$p" > /dev/null ;;
      esac
    done
    [ -n "$worker" ] || die "no sglang::scheduler process in the server's session" ;;
  *) die "unknown system $SYSTEM" ;;
esac
case $SYSTEM in tilekv*)   # TileKV must be attached in the model worker
  grep -q "\[tilekv\] .*attached to vllm._custom_ops" "$RUN/server.log" || die "TileKV is not attached (see $RUN/server.log)" ;;
esac

# ---- untimed: warm-up prompts, and for the document workloads one request per document
"$PYTHON" scripts/warmup.py "$MODEL" $PORT > "$RUN/warmup.log" 2>&1 || die "the warm-up failed: $(tail -1 "$RUN/warmup.log")"
if [ -n "$WARM" ]; then
  scripts/loadgen --sessions "$SESS.warm" --arrivals "$SESS.warm_arr" --log "$RUN/warm.txt" --served-model "$MODEL" \
    --port $PORT --extra "$NOTHINK" > "$RUN/warm_client.log" 2>&1 || die "the warm run failed: $(tail -1 "$RUN/warm_client.log")"
  log "stored: $(grep -vc '^#' "$RUN/warm.txt") documents"
fi

# ---- the measured run
log "$SYSTEM $WORKLOAD at $RATE/s: $(grep -vc '^#' "$ARR") arrivals, model $MODEL, KV $KV GiB, model cores $MODEL_CPUS"
START=$(date +%s)
[ -n "${PROFILE:-}" ] && { curl -sf -X POST "http://127.0.0.1:$PORT/start_profile" > /dev/null || die "the profiler did not start"; }
if [ -n "$TOKENS" ]; then
  taskset -c "$CLIENT_CPUS" "$PYTHON" scripts/trace_client.py ${DRAIN_CAP:+--drain-cap "$DRAIN_CAP"} --requests "$SESS" \
    --arrivals "$ARR" --log "$RUN/requests.txt" --served-model "$MODEL" --port $PORT > "$RUN/client.log" 2>&1
else
  # shellcheck disable=SC2086
  taskset -c "$CLIENT_CPUS" scripts/loadgen ${DRAIN_CAP:+--drain-cap "$DRAIN_CAP"} --sessions "$SESS" --arrivals "$ARR" \
    --log "$RUN/requests.txt" --think $THINK --served-model "$MODEL" --port $PORT --max-prompt $((MAXLEN - 1100)) \
    $CLIENT_ARGS --extra "$EXTRA" > "$RUN/client.log" 2>&1
fi
RC=$?
if [ -n "${PROFILE:-}" ]; then
  curl -sf -m 900 -X POST "http://127.0.0.1:$PORT/stop_profile" > /dev/null || die "the profiler did not stop"
  ls "$RUN"/profile/*.pt.trace.json* > /dev/null 2>&1 || die "the profiler wrote no trace in $RUN/profile"
fi
curl -sf "http://127.0.0.1:$PORT/metrics" > "$RUN/metrics.txt" || true
ROWS=$(grep -vc '^#' "$RUN/requests.txt" 2> /dev/null)
SYSTEM=$SYSTEM WORKLOAD=$WORKLOAD RATE=$RATE SEED=$SEED MODEL=$MODEL KV=$KV CPU=$CPU MODEL_CPUS=$MODEL_CPUS \
  FRONT_CPUS=$FRONT_CPUS CLIENT_CPUS=$CLIENT_CPUS DRAIN_CAP=${DRAIN_CAP:-} START=$START RC=$RC SESS=$SESS ARR=$ARR \
  SERVER_ARGS=${SERVER_ARGS:-} PREFIX_CACHE=${PREFIX_CACHE:-1} STEP_LOG=${STEP_LOG:-} PROFILE=${PROFILE:-} \
  SERVER_PYTHON=${SERVER_PYTHON:-$PYTHON} "$PYTHON" scripts/run_record.py "$RUN" "$M" || die "run_record.py failed"
[ "${ROWS:-0}" -gt 0 ] || die "the load generator logged no request (status $RC): $(tail -1 "$RUN/client.log")"
# The load generator returns 2 when a request failed. Such a run is complete: failed requests count as misses.
[ $RC = 0 ] || log "the load generator returned $RC: $(tail -1 "$RUN/client.log")"
touch "$RUN/done"
log "done: $RUN ($ROWS requests in $(( $(date +%s) - START )) s)"
