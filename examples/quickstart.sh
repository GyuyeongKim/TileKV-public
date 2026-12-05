#!/usr/bin/env bash
# Installs vLLM's CPU build and TileKV into ./venv, downloads Llama-3.1-8B with INT8 weights, starts a TileKV server,
# and sends two requests that share a document of about 8,000 tokens. The first request computes the document. The
# second finds it in the cache and attends over it with shared-read hit attention. The server is stopped at the end.
#
#   KV_GIB   KV cache of the server (default 16)
#   PORT     port of the server (default 8000)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-8000}
grep -q amx_tile /proc/cpuinfo || { echo "this CPU has no AMX" >&2; exit 1; }
[ -x venv/bin/python ] || python3 -m venv venv
if ! venv/bin/python -c "import vllm, tilekv" 2> /dev/null; then
  venv/bin/pip install -q -U pip
  venv/bin/pip install -q "https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl" \
    --extra-index-url https://download.pytorch.org/whl/cpu
  venv/bin/pip install -q -e .
fi
venv/bin/python scripts/models.py llama3.1-8b-w8a8
NCPU=$(nproc)
VLLM_CPU_KVCACHE_SPACE=${KV_GIB:-16} VLLM_CPU_OMP_THREADS_BIND=0-$((NCPU - 1)) \
  setsid venv/bin/tilekv serve models/llama3.1-8b-w8a8 --cost-model xeon-gold-5512u/llama3.1-8b-w8a8 \
  --served-model-name llama --port "$PORT" --max-model-len 32768 --enable-prompt-tokens-details > quickstart_server.log 2>&1 &
SERVER=$!
trap 'kill -TERM -- -$SERVER 2> /dev/null || true' EXIT
echo "starting the server (log in quickstart_server.log)"
for _ in $(seq 900); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  kill -0 $SERVER 2> /dev/null || { tail -5 quickstart_server.log >&2; exit 1; }
  sleep 1
done
venv/bin/python examples/two_requests.py llama "$PORT"
