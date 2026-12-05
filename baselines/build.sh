#!/usr/bin/env bash
# Builds the baselines that need their own environment, each into baselines/build/NAME (a Python virtual environment).
# A finished build holds the file baselines/build/NAME/ready.
#
#   baselines/build.sh sglang     SGLang v0.5.23 with its CPU backend, installed as its CPU documentation and
#                                 docker/xeon.Dockerfile describe: the PyTorch CPU index, the package, and its AMX
#                                 kernels built from source
#   baselines/build.sh vllm-fp8   vLLM v0.32.0 with the upstream fix of an underflow in its FP8 attention (commit
#                                 93de77c5ed7e, pull request 61329, merged one day after the release). The fix touches
#                                 three files, and the script checks that they equal those of the fix commit.
#
# The other baselines run in the environment of TileKV: vLLM and its token budget (Sarathi-Serve) need nothing,
# slos_serve.py is a scheduler class, and pd/ holds a KV connector, its store server and a proxy.
#
# sglang needs uv (https://docs.astral.sh/uv/) and the system packages of SGLang's Dockerfile:
#   sudo apt-get install libgoogle-perftools-dev libtbb-dev libnuma-dev numactl libssl-dev libsqlite3-dev
# vllm-fp8 needs python3.12 with venv, git, and a C++ compiler.
set -euo pipefail
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
cd "$(dirname "$0")"
mkdir -p build
B=$PWD/build
JOBS=$(nproc)
case ${1:-} in
  sglang)
    TAG=v0.5.23
    command -v uv > /dev/null || { echo "uv is not installed" >&2; exit 1; }
    for lib in libtcmalloc.so.4 libtbbmalloc.so.2; do
      [ -e /usr/lib/x86_64-linux-gnu/$lib ] || { echo "no /usr/lib/x86_64-linux-gnu/$lib (see the header of this script)" >&2; exit 1; }
    done
    [ -d "$B/sglang-src" ] || git clone -q https://github.com/sgl-project/sglang.git "$B/sglang-src"
    git -C "$B/sglang-src" fetch -q --tags
    git -C "$B/sglang-src" checkout -q $TAG
    [ -d "$B/sglang" ] || uv venv -q --python 3.12 "$B/sglang"
    for name in torch torchvision torchaudio triton; do
      printf '[[index]]\nname = "%s"\nurl = "https://download.pytorch.org/whl/cpu"\n\n' $name
    done > "$B/sglang/uv.toml"
    export UV_CONFIG_FILE=$B/sglang/uv.toml VIRTUAL_ENV=$B/sglang CMAKE_BUILD_PARALLEL_LEVEL=$JOBS MAX_JOBS=$JOBS
    cd "$B/sglang-src/python"
    cp pyproject_cpu.toml pyproject.toml
    uv pip install -q --upgrade pip setuptools
    uv pip install .
    cd sglang/kernels/aot
    cp pyproject_cpu.toml pyproject.toml
    uv pip install .
    git -C "$B/sglang-src" checkout -q -- python/pyproject.toml python/sglang/kernels/aot/pyproject.toml
    [ -e "$B/sglang/lib/libiomp5.so" ] || { echo "the environment has no libiomp5.so" >&2; exit 1; }
    "$B/sglang/bin/python" -c "import sglang; print('sglang', sglang.__version__)"
    touch "$B/sglang/ready" ;;
  vllm-fp8)
    TAG=v0.32.0 FIX=93de77c5ed7ecde1b92649318e95a1e1c45edf5e
    FILES="csrc/cpu/cpu_attn_amx.hpp csrc/cpu/cpu_attn_fp8.hpp csrc/cpu/cpu_types_x86.hpp"
    S=$B/vllm-fp8-src V=$B/vllm-fp8 IDX=https://download.pytorch.org/whl/cpu
    [ -d "$S/.git" ] || git clone -q --depth 1 -b $TAG https://github.com/vllm-project/vllm.git "$S"
    git -C "$S" cat-file -e "$FIX^{commit}" 2> /dev/null || git -C "$S" fetch -q --depth 2 origin $FIX
    # shellcheck disable=SC2086
    if ! git -C "$S" diff --quiet $FIX -- $FILES; then   # not patched yet: the three files become those of the fix commit
      git -C "$S" checkout -q $TAG -- $FILES
      git -C "$S" diff $FIX~1 $FIX -- $FILES > "$B/vllm-fp8-fix.patch"
      git -C "$S" apply "$B/vllm-fp8-fix.patch"
    fi
    # shellcheck disable=SC2086
    git -C "$S" diff --quiet $FIX -- $FILES || { echo "the patched files differ from the fix commit" >&2; exit 1; }
    [ -x "$V/bin/python" ] || python3.12 -m venv "$V"
    "$V/bin/pip" install -q -U pip
    "$V/bin/pip" install -q -r "$S/requirements/build/cpu.txt" --extra-index-url $IDX
    "$V/bin/pip" install -q -r "$S/requirements/cpu.txt" --extra-index-url $IDX
    (cd "$S" && VLLM_TARGET_DEVICE=cpu MAX_JOBS=$JOBS "$V/bin/pip" install -q . --no-build-isolation)
    (cd / && "$V/bin/python" -c "import vllm, vllm._C; print('vllm', vllm.__version__)")
    touch "$V/ready" ;;
  *) sed -n '2,17p' "$SELF" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
