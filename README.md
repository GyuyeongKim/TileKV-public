<p align="center">
  <img src="assets/logo.svg" width="110" alt="TileKV logo">
</p>

<h1 align="center">TileKV</h1>

<p align="center">
  <b>A KV cache for LLM serving on CPUs with matrix engines, built on vLLM.</b>
</p>

<p align="center">
  Paper: <a href="https://arxiv.org/abs/2612.12029"><i>Rearchitecting the KV Cache for On-CPU LLM Serving</i></a> (arXiv 2612.12029)
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.12029"><img src="https://img.shields.io/badge/arXiv-2612.12029-D85A4D?style=flat-square" alt="arXiv: 2612.12029"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1E1B24?style=flat-square" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/CPU-Intel%20AMX-3D6FA0?style=flat-square" alt="CPU: Intel AMX">
  <img src="https://img.shields.io/badge/engine-vLLM%200.32-D85A4D?style=flat-square" alt="Engine: vLLM 0.32">
  <img src="https://img.shields.io/badge/language-C%2B%2B%20%7C%20Python-4B3B63?style=flat-square" alt="Language: C++ and Python">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> · <a href="#results">Results</a> · <a href="#demo">Demo</a> · <a href="#getting-started">Getting started</a> ·
  <a href="#usage">Usage</a> · <a href="#reproducing-the-results">Reproducing the results</a> · <a href="#tests">Tests</a> ·
  <a href="#source-tree">Source tree</a> · <a href="#citation">Citation</a>
</p>

---

TileKV is a KV cache for prefix caching in LLM serving on CPUs with matrix engines such as Intel AMX. It runs inside
[vLLM](https://github.com/vllm-project/vllm): `tilekv serve` starts `vllm serve` with TileKV attached, and the server
keeps vLLM's OpenAI-compatible API, prefix lookup, block allocation, and eviction.

KV caches were designed for GPUs, where the question is how much cached KV fits in memory. On a CPU, the time of
reading cached KV matters as much as its size. A request whose prefix is cached (a hit request) skips the prefill of
that prefix, but its new tokens still attend over the whole prefix, and existing attention kernels read the prefix
many times. A smaller KV format is not always faster either, because a format that the matrix engine cannot multiply
is converted at every read. Both costs lengthen the step, and every decode request in the step waits for it.

TileKV changes how cached KV is read, how it is stored, and how steps are formed.

## How it works

<p align="center"><img src="assets/overview.svg" width="520" alt="A request passes the KV cache manager and the scheduler with context-aware step formation. On the CPU cores, shared-read hit attention and decode attention read engine-native KV from memory, and new KV is stored in 8 bits."></p>

- **Shared-read hit attention.** A hit request has several new tokens, and each of them attends over the cached prefix
  with every query head. vLLM's kernel runs one query head at a time, and each tile of rows reads the prefix again.
  TileKV stacks the new tokens and the query heads that share a KV head into the rows of a few tiles, reads a range of
  the prefix once, and lets every tile reuse it from the L2 cache. It also splits the prefix across cores, so that a
  single hit request uses all of them.
- **Engine-native KV.** TileKV stores keys and values as INT8 with one scale per token and KV head, in the order in
  which the matrix engine loads its operands. AMX multiplies INT8 directly, so decode steps and hit requests multiply
  the cached KV as stored. For a request with many rows, the kernel converts each range of cached values once and
  shares the result across its tiles. A token takes 264 bytes per KV head instead of the 512 bytes of 16-bit KV, so
  the same memory holds almost twice the tokens, and a step reads about half the bytes.
- **Context-aware step formation.** The time of a step on a CPU depends on the cached context that its prompts attend
  to, not only on the number of new tokens. TileKV predicts the time of each step with a cost model of the CPU and
  model, and admits prompts into a step only while the decode requests of that step stay within their TPOT SLO. A
  prompt that does not fit waits until the decode requests have earned enough slack, unless its own TTFT deadline is
  at risk.

## Results

`scripts/reproduce.sh` measures TileKV and six systems on eight workloads, with Qwen3-8B on one Intel Xeon Gold 5512U.
The measure is SLO attainment over load, and the goodput of a system is the highest load at which 90% of its requests
meet the SLO. A request meets the SLO when its TTFT is at most max(0.5 s, three times the unloaded prefill time of its
uncached tokens) and its TPOT is at most 100 ms.

<p align="center"><img src="assets/results.svg" width="1000" alt="SLO attainment over load of TileKV, vLLM with BF16 KV, vLLM with FP8 KV, Sarathi-Serve, SGLang, SLOs-Serve and prefill/decode disaggregation on LooGLE, Warm 4K, Warm 8K, Warm 16K, Chat, Agent, Tool and agent, and Conversation. The curve of TileKV stays above 90% up to higher loads than the others on every workload."></p>

In these runs, TileKV had the highest goodput of the seven systems on every workload.

| Workload | TileKV (req/s) | vLLM, BF16 (req/s) | vLLM, FP8 (req/s) | TileKV over BF16 | TileKV over FP8 |
|---|---:|---:|---:|---:|---:|
| LooGLE | 2.33 | 0.048 | 1.25 | 48.3x | 1.9x |
| Warm 4K | 4.89 | 2.63 | 3.65 | 1.9x | 1.3x |
| Warm 8K | 2.39 | 0.60 | 1.30 | 4.0x | 1.8x |
| Warm 16K | 1.89 | 0.46 | 0.99 | 4.1x | 1.9x |
| Chat | 0.49 | 0.44 | 0.48 | 1.1x | 1.0x |
| Agent | 0.0047 | none | none | | |
| Tool & agent | 0.075 | none | 0.034 | | 2.2x |
| Conversation | 0.026 | 0.0094 | 0.012 | 2.8x | 2.1x |

"none" means that the system was below 90% at the lowest load measured. On LooGLE, the 105 documents do not fit in
80 GiB of 16-bit KV, and vLLM computes evicted documents again, while engine-native KV holds all of them. FP8 KV also
halves the bytes per token, and vLLM with FP8 KV holds more of the documents, but it still reads a cached prefix once
per tile of rows and converts it to BF16 at every read. The other four systems reached 90% only on LooGLE (SLOs-Serve,
0.095 req/s) and Chat (Sarathi-Serve, 0.42 req/s). With Llama-3.1-8B and Qwen3-30B-A3B, the goodput of TileKV on
LooGLE was 29.3 and 8.8 times that of vLLM with BF16 KV, and 1.7 and 2.8 times that of vLLM with FP8 KV.

### Setup

- **Systems.** vLLM 0.32 with prefix caching and chunked prefill at its default token budget of 2,048, with BF16 KV;
  the same vLLM with FP8 KV, the quantized format of vLLM closest to engine-native KV, built with the upstream fix of
  an underflow in its FP8 attention (`baselines/build.sh vllm-fp8`); Sarathi-Serve, run as vLLM's chunked prefill with
  a token budget of 512; SGLang 0.5.23 with its radix prefix cache; the scheduler of SLOs-Serve, ported into vLLM
  (`baselines/slos_serve.py`); and prefill/decode disaggregation on separate cores of the same machine
  (`baselines/pd`).
- **Workloads.** LooGLE (1,951 questions on 105 documents cut at 8,000 tokens); Warm 4K, 8K and 16K (392 questions on
  20 documents that are all in the cache); Chat (ShareGPT sessions with think time); Agent (coding-agent sessions on
  SWE-bench problems with the recorded gaps between calls); and the tool-and-agent and conversation traces of
  Mooncake.
- **Testbed.** One CloudLab c6620 machine: Intel Xeon Gold 5512U with 28 cores and AMX, 128 GB of DDR5-4800 memory in
  eight channels, Ubuntu 24.04 with Linux 6.8, SMT off. Every system runs the model on 26 cores, the front end of the
  server on one core, and the load generator on the remaining core. The model is Qwen3-8B with INT8 weights and
  activations. Every system has 80 GiB for its KV cache. The prefill/decode baseline runs two instances in the same
  memory, with 44 GiB for decode, 12 GiB for prefill, and a 12 GB store that passes KV between them.

`assets/results.csv` lists the attainment of every system at every load. Each point is one run with one arrival
seed. `scripts/plot.py` draws the figure from it:

```sh
python scripts/plot.py assets/results.csv results.svg qwen3-8b-w8a8 tilekv vllm vllm-fp8 sarathi sglang slos-serve pd
```

## Demo

**[Try the recorded demo in your browser](https://gyuyeongkim.github.io/TileKV-public/).** The page replays runs
recorded on LooGLE and Warm 8K above, in which TileKV, vLLM, and vLLM with FP8 KV answer questions on long documents
while other users keep sending questions. Pick a question to see when each server answered it. It needs no server.

## Getting started

### Requirements

- An x86 CPU with AMX (Sapphire Rapids or later). The kernels use its tile instructions directly.
- Linux with glibc 2.39 or later (the testbed runs Ubuntu 24.04), Python 3.10 or later with its headers
  (`python3-dev`), and g++.
- Memory for the model and the KV cache, whose size `VLLM_CPU_KVCACHE_SPACE` sets as for vLLM's CPU backend. The
  experiments give the KV cache 80 GiB on a machine with 128 GB.

### Quick start

```sh
./examples/quickstart.sh
```

The script creates a virtual environment in `venv`, installs vLLM's CPU build and TileKV, downloads Llama-3.1-8B with
INT8 weights, starts a server, and sends two requests that share a long document. The second request finds the
document in the cache, and the script prints the TTFT of both. The commands of the next sections run in that
environment: `. venv/bin/activate`.

### Installation by hand

```sh
python3 -m venv venv && . venv/bin/activate
pip install https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl \
    --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
python scripts/models.py llama3.1-8b-w8a8
tilekv serve models/llama3.1-8b-w8a8 --cost-model xeon-gold-5512u/llama3.1-8b-w8a8 \
    --served-model-name llama --max-model-len 32768
```

## Usage

### Serve

```sh
tilekv serve MODEL [TileKV options] [vllm serve options]
```

`tilekv serve` builds the kernels on first use, attaches them to vLLM, and starts `vllm serve` with the INT8 KV type
and the scheduler of TileKV. Options that it does not know go to `vllm serve` unchanged. The size of the KV cache and
the cores of the model are set as for vLLM's CPU backend, with `VLLM_CPU_KVCACHE_SPACE` (GiB) and
`VLLM_CPU_OMP_THREADS_BIND`.

| Option | Meaning |
|---|---|
| `--kv int8\|bf16` | KV format: engine-native INT8 (default) or vLLM's 16-bit KV |
| `--no-shared-reads` | with `--kv bf16`: keep vLLM's attention kernel for hit requests |
| `--no-step-formation` | keep vLLM's scheduler |
| `--cost-model FILE` | cost model for step formation: a file, or the name of an included one as `CPU/MODEL` |
| `--tpot-ms MS` | TPOT SLO that step formation keeps (default 100) |
| `--ttft-mult X`, `--ttft-floor-s S` | TTFT SLO: max(S, X times the unloaded prefill time) (default 3 and 0.5) |
| `--sched-trace FILE` | write one record per step: its kind, its rows, and its predicted time |

Engine-native KV supports models with a head size of 128 and plain causal attention. The server refuses another
head size at start, and attention of another kind fails with an error. With `--kv bf16`, requests that the
shared-read kernel does not cover run on vLLM's own kernel.

Speculative decoding is vLLM's own, through `--speculative-config`, for example with draft tokens from n-gram matches
in the prompt:

```sh
tilekv serve MODEL --cost-model xeon-gold-5512u/qwen3-8b-w8a8 \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_max": 4}'
```

Step formation counts the draft tokens of each decode request in the rows of the step and in its attention.

### Cost models

Step formation predicts the time of a step as

```
step = decode-only step + rows of new tokens + attention of each prompt over its cached context
```

from a file with the decode-only step as a function of the summed context, a table for the rows, a table for
attention per 1,000 tokens of context, and the unloaded prefill time. A cost model belongs to one CPU and one model
and is not tuned per workload. `tilekv/cost/xeon-gold-5512u` holds the files of the three evaluated models, one per
attention kernel (`int8`, `bf16`, and `vllm` for vLLM's kernel).

For another CPU or model, `scripts/calibrate.sh` measures the cost models on the machine:

```sh
CPU=xeon-gold-6530 MODEL=llama3.1-8b-w8a8 ./scripts/calibrate.sh
tilekv serve models/llama3.1-8b-w8a8 --cost-model xeon-gold-6530/llama3.1-8b-w8a8
```

It times single requests of several lengths, a prompt computed in chunks of several sizes, decode-only steps, and the
attention of a hit request, and writes `tilekv/cost/CPU/MODEL.*.json`. The header of the script lists the
measurements, and `scripts/calibrate.py` describes how they become a cost model. It took two hours for Qwen3-8B on the
testbed. On a second machine of the same kind, its tables predicted step times within 5% of those that
`scripts/calibrate.py` gives on the measurements behind the results. The other two techniques need no cost model:
`tilekv serve MODEL --no-step-formation` runs on any CPU with AMX.

The files of Qwen3-8B and Qwen3-30B-A3B in `tilekv/cost/xeon-gold-5512u` are those of the results above. Their chunk
terms were fitted together with the steps of the warm-up prompts, and `scripts/calibrate.py` leaves those steps out.
On the same measurements, its tables are close to these up to 128 tokens per chunk and differ above that, with smaller
errors on the steps of TileKV's runs. In runs of the warm workloads at the same loads, the two tables reached the same
SLO attainment within one point.

### One technique at a time

```sh
tilekv serve MODEL --kv bf16 --no-step-formation    # shared-read hit attention over 16-bit KV
tilekv serve MODEL --no-step-formation              # and engine-native KV
tilekv serve MODEL --cost-model CPU/MODEL           # and context-aware step formation: TileKV
```

## Reproducing the results

```sh
pip install numpy matplotlib transformers huggingface_hub aiohttp
./scripts/reproduce.sh
```

The script builds the kernels and the baselines that need their own environment (`baselines/build.sh`), fetches the
model and the datasets (`scripts/models.py`, `scripts/datasets.py`), runs every system on every workload at the loads
of the figure (`scripts/loads.csv`), scores the runs (`scripts/score.py`), and draws `results/attainment_MODEL.svg`.
`results/summary.csv` holds the SLO attainment and the latencies of every run, and `results/goodput.csv` the goodput
of every system on every workload. A finished step or run is kept, so running the script again only does what is
missing.

### Before the first run

- **Model.** The models are `qwen3-8b-w8a8` (default), `llama3.1-8b-w8a8` and `qwen3-30b-a3b-w8a8`.
  `scripts/models.py` fetches each at a fixed revision and compares its files with `scripts/models.sha256`. The last
  two are checkpoints that Red Hat published. The first is Qwen/Qwen3-8B quantized with `scripts/quantize.py`, which
  follows the recipe that Red Hat published for its INT8 checkpoints.
- **SGLang.** Its build needs [uv](https://docs.astral.sh/uv/) and the system packages that `baselines/build.sh`
  lists. `SYSTEMS` without `sglang` skips it.
- **Machine.** The machine should be idle, with SMT off and the performance governor.
- **Disk.** The Qwen3-8B results need about 25 GB: 8.9 GB for the model, 1.5 GB for the datasets, 3.1 GB for the
  environment of TileKV and vLLM, 8.8 GB for the builds of SGLang and of vLLM with FP8 KV with their sources, and
  2.2 GB of download caches. Llama-3.1-8B adds 8.5 GB and Qwen3-30B-A3B 30 GB.
- **Time.** On the testbed, the runs of the seven systems took 74.5 hours for Qwen3-8B, and 81.5 hours with the two
  variants of TileKV. The agent workload takes a third of it, up to three hours per run, and no other run takes more
  than an hour. `SHARD` below spreads the runs over several machines.

### Subsets and several machines

`MODELS`, `WORKLOADS`, `SYSTEMS` and `LOADS` select a subset, for example

```sh
WORKLOADS="warm-8k" SYSTEMS="tilekv vllm" LOADS="0.6 2.4" ./scripts/reproduce.sh
```

and `SHARD=I/N` runs the I-th of N parts of the runs, to spread them over N machines. `scripts/run.sh SYSTEM WORKLOAD
RATE` does one run, and its header lists the systems, the workloads, and the settings.

### Another CPU

`MODEL_CPUS`, `FRONT_CPUS` and `CLIENT_CPUS` set the cores, `CPU` names the cost models to use (`scripts/calibrate.sh`
measures them, see [Cost models](#cost-models)), and `LOADS_CSV` names a file of loads in the format of
`scripts/loads.csv`. The loads of the 5512U do not fit another CPU: choose loads around the goodput of each system.
The scores use the unloaded prefill time of the cost model for the TTFT limit. The SLOs-Serve baseline has a step
model of its own per CPU and model, which `baselines/fit_slos_serve.py` fits from runs of vLLM; without it,
`scripts/reproduce.sh` leaves that baseline out.

## Tests

```sh
python tests/test_kernels.py     # on a CPU with AMX: the kernels against a float64 reference and vLLM's kernel
python tests/test_scoring.py     # the scoring rules and the cost models, on any machine
```

## Source tree

| Path | Contents |
|---|---|
| `src/hit_attention_bf16.cpp` | shared-read hit attention over vLLM's 16-bit KV cache |
| `src/native_kv.cpp` | engine-native KV: the INT8 format, its write path, and decode attention |
| `src/hit_attention_int8.cpp` | shared-read hit attention over engine-native KV |
| `tilekv/hooks.py` | attaches the kernels and the KV format to vLLM's CPU backend |
| `tilekv/scheduler.py` | context-aware step formation, a vLLM scheduler |
| `tilekv/cli.py`, `tilekv/build.py` | `tilekv serve`, and the build of the kernels |
| `tilekv/steplog.py` | a record of every step of the server, for cost models |
| `tilekv/cost/` | cost models per CPU and model |
| `scripts/reproduce.sh`, `scripts/run.sh` | the experiments, and one run |
| `scripts/datasets.py`, `scripts/models.py`, `scripts/workloads/` | datasets and models, and the preparation of each workload |
| `scripts/loadgen.c`, `scripts/trace_client.py` | load generators for sessions and for token traces |
| `scripts/score.py`, `scripts/plot.py` | SLO attainment and goodput, and the figure |
| `scripts/calibrate.sh`, `scripts/calibrate.py` | measuring the cost models of a CPU and model |
| `scripts/bench_linear.py`, `scripts/bench_attention.py` | the two benchmarks of the calibration |
| `baselines/` | the SLOs-Serve scheduler and the fit of its step model, prefill/decode disaggregation, and the builds of SGLang and of vLLM with FP8 KV |
| `tests/`, `examples/` | tests, and the quick start |

## Citation

If you use TileKV in your work, please cite the paper:

```bibtex
@misc{kim2026tilekv,
  title         = {Rearchitecting the KV Cache for On-CPU LLM Serving},
  author        = {Gyuyeong Kim and Soobin Cho},
  year          = {2026},
  eprint        = {2612.12029},
  archivePrefix = {arXiv},
  primaryClass  = {cs.OS},
  url           = {https://arxiv.org/abs/2612.12029}
}
```

## License and contact

TileKV is released under the Apache License 2.0. See [NOTICE](NOTICE) for the third-party software that it builds on
and compares with.

Questions and bug reports: Gyuyeong Kim, Yonsei University (gyuyeong.kim@yonsei.ac.kr) and Soobin Cho
(tnqls40168@gmail.com)
