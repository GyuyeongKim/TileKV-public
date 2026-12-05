#!/usr/bin/env bash
# Reproduces the main results: the SLO attainment of every system over load on every workload, and the goodput of each
# system. It builds the kernels and the baselines, fetches the models and datasets, runs every (system, workload,
# load) on this machine, scores the runs, and draws the figure. A finished step or run is kept, so running the script
# again only does what is missing.
#
#   MODELS      subset of "qwen3-8b-w8a8 llama3.1-8b-w8a8 qwen3-30b-a3b-w8a8" (default qwen3-8b-w8a8)
#   WORKLOADS   subset of "loogle warm-4k warm-8k warm-16k chat agent mooncake-tool mooncake-conv" (default all)
#   SYSTEMS     subset of "tilekv vllm vllm-fp8 sarathi sglang slos-serve pd" (default all), and also
#               "tilekv-native-kv tilekv-shared-reads"
#   LOADS       loads in requests/s for every system and workload, for example "0.1 0.4" (default: the loads of
#               LOADS_CSV for each model, workload and system)
#   LOADS_CSV   file of loads per model, workload and system (default scripts/loads.csv, the loads of the figure in
#               the README)
#   SEEDS       seeds of the arrivals (default 1)
#   SHARD       I/N runs the I-th of N parts of the runs, to spread them over N machines (default 1/1). Collect the
#               results directories in one place and run scripts/score.py and scripts/plot.py there.
#   OUT, DATA, MODEL_DIR, CPU, PYTHON, MODEL_CPUS, FRONT_CPUS, CLIENT_CPUS   as scripts/run.sh
#
# The machine should be idle, with SMT off and the performance governor.
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS=${MODELS:-qwen3-8b-w8a8}
WORKLOADS=${WORKLOADS:-"loogle warm-4k warm-8k warm-16k chat agent mooncake-tool mooncake-conv"}
SYSTEMS=${SYSTEMS:-"tilekv vllm vllm-fp8 sarathi sglang slos-serve pd"}
SEEDS=${SEEDS:-1}
SHARD=${SHARD:-1/1}
LOADS_CSV=${LOADS_CSV:-scripts/loads.csv}
export OUT=${OUT:-results} DATA=${DATA:-data} MODEL_DIR=${MODEL_DIR:-models} PYTHON=${PYTHON:-python3}
export CPU=${CPU:-xeon-gold-5512u}
want() { [[ " $SYSTEMS " == *" $1 "* ]]; }
loads() {   # model workload system -> the loads to run
  if [ -n "${LOADS:-}" ]; then echo "$LOADS"; else awk -F, -v k="$1,$2,$3" '$1 "," $2 "," $3 == k { print $4 }' "$LOADS_CSV"; fi
}
[ -n "${LOADS:-}" ] || [ -s "$LOADS_CSV" ] || { echo "no $LOADS_CSV" >&2; exit 2; }

# ---- what the runs need: kernels, baselines, models, workloads
"$PYTHON" -m tilekv.build > /dev/null || { echo "the kernels do not build (python -m tilekv.build)" >&2; exit 1; }
# a baseline environment given by SGLANG_PYTHON or FP8_PYTHON is used as it is
want sglang && [ -z "${SGLANG_PYTHON:-}" ] && { [ -e baselines/build/sglang/ready ] || bash baselines/build.sh sglang || exit 1; }
want vllm-fp8 && [ -z "${FP8_PYTHON:-}" ] && { [ -e baselines/build/vllm-fp8/ready ] || bash baselines/build.sh vllm-fp8 || exit 1; }
for model in $MODELS; do
  "$PYTHON" scripts/models.py --models "$MODEL_DIR" "$model" || exit 1
  sets=""
  for w in $WORKLOADS; do
    case $w in
      loogle|chat|agent) sets="$sets $w" ;;
      warm-*) sets="$sets warm" ;;
      mooncake-*) sets="$sets mooncake" ;;
      *) echo "unknown workload $w" >&2; exit 2 ;;
    esac
  done
  # shellcheck disable=SC2046,SC2086
  "$PYTHON" scripts/datasets.py --data "$DATA" --models "$MODEL_DIR" --model "$model" $(echo $sets | tr ' ' '\n' | sort -u) || exit 1
done

# ---- the runs, in a fixed order, so that SHARD splits them the same way on every machine
mkdir -p "$OUT"
RUNS=$(mktemp)
trap 'rm -f "$RUNS"' EXIT
for model in $MODELS; do
  systems=$SYSTEMS
  if want slos-serve && [ ! -s "baselines/slos_serve_models/$CPU/$model.json" ]; then
    # the step model of this baseline is fitted per CPU and model (baselines/fit_slos_serve.py)
    echo "slos-serve is left out for $model: no baselines/slos_serve_models/$CPU/$model.json" >&2
    systems=$(echo " $SYSTEMS " | sed 's/ slos-serve / /')
  fi
  for w in $WORKLOADS; do
    for system in $systems; do
      for load in $(loads "$model" "$w" "$system"); do
        for seed in $SEEDS; do echo "$model $w $system $load $seed"; done
      done
    done
  done
done > "$RUNS"
total=$(wc -l < "$RUNS")
i=${SHARD%/*} n=${SHARD#*/}
failed=0 ran=0 mine=0
while read -r model w system load seed; do
  ran=$((ran + 1))
  [ $(( (ran - 1) % n )) = $((i - 1)) ] || continue
  mine=$((mine + 1))
  cap=""
  case $w in loogle|warm-*|mooncake-*) cap=1800 ;; esac   # an overloaded server would stretch these runs to hours
  MODEL=$model SEED=$seed DRAIN_CAP=${DRAIN_CAP:-$cap} bash scripts/run.sh "$system" "$w" "$load" < /dev/null \
    || { failed=$((failed + 1)); echo "FAILED: $model $w $system $load seed $seed" >&2; }
done < "$RUNS"
echo "$total runs in all; part $SHARD: $mine runs, $failed failed"
"$PYTHON" scripts/score.py "$OUT" || exit 1
for model in $MODELS; do
  "$PYTHON" scripts/plot.py "$OUT/summary.csv" "$OUT/attainment_$model.svg" "$model" && echo "figure: $OUT/attainment_$model.svg"
done
[ "$failed" = 0 ]
