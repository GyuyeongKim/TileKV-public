#!/usr/bin/env python3
"""Times hit attention of one request (Q new tokens over CTX cached tokens) in vLLM's CPU kernel and in shared-read
hit attention, both over vLLM's 16-bit KV cache in the shapes of a model.

    bench_attention.py MODEL_DIR [--q 35] [--ctx 8192] [--gb 16] [--mintime 1.0]

Each layer has its own cache with the blocks of the request scattered over it, and calls cycle over as many layers as
fit in GB of memory, as a step of the server visits them. The two kernels are timed in the same process, one after
the other. scripts/calibrate.sh runs it pinned to the cores of the model and uses the ratio of the two times.
Prints one JSON line per kernel (median and minimum time of a call in ms) and one with the ratio.
"""
import json
import math
import os
import sys
import time

import torch
import vllm._custom_ops as ops

from tilekv import build
from tilekv.hooks import MIN_ITEMS, ROW_CHUNK, SUB_KEYS, _load


def arg(k, d):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


c = json.load(open(sys.argv[1] + '/config.json'))
H, KVH, LAYERS = c['num_attention_heads'], c['num_key_value_heads'], c['num_hidden_layers']
D, BS = c.get('head_dim') or c['hidden_size'] // H, 128
assert D == 128, 'the kernels support head size 128 only'
Q, CTX, GB, MINTIME = int(arg('--q', '35')), int(arg('--ctx', '8192')), float(arg('--gb', '16')), float(arg('--mintime', '1.0'))
SCALE = 1.0 / math.sqrt(D)
assert torch.cpu._is_amx_tile_supported() and torch._C._cpu._init_amx(), 'this CPU has no AMX'
os.environ['TILEKV_KERNELS'] = build.build(os.environ.get('TILEKV_KERNELS'))
kernel = _load('tilekv_hit_bf16')
g = torch.Generator().manual_seed(1)
total = math.ceil((CTX + Q) / BS)
bt = torch.randperm(total, generator=g).to(torch.int32).view(1, total)
qsl = torch.tensor([0, Q], dtype=torch.int32)
seq = torch.tensor([CTX + Q], dtype=torch.int32)
L = int(max(2, min(LAYERS, (GB * 2**30) // (total * KVH * BS * 2 * D * 2))))
base = (torch.randn(total, KVH, BS, 2 * D, generator=g) * 0.5).to(torch.bfloat16)
caches = [base.clone().view(total, KVH, BS * 2, D).chunk(2, dim=2) for _ in range(L)]
queries = [(torch.randn(Q, H, D, generator=g) * 0.5).to(torch.bfloat16) for _ in range(min(L, 4))]
out = torch.empty(Q, H, D, dtype=torch.bfloat16)
meta = ops.cpu_attn_get_scheduler_metadata(num_reqs=1, num_heads=H, num_kv_heads=KVH, head_dim=D, seq_lens=seq,
                                           dtype=torch.bfloat16, query_start_loc=qsl, causal=True,
                                           sliding_window_size=-1, isa='amx', enable_kv_split=True)


def vllm(i):
    k, v = caches[i % L]
    ops.cpu_attention_with_kv_cache(query=queries[i % len(queries)], key_cache=k, value_cache=v, output=out,
                                    query_start_loc=qsl, seq_lens=seq, scale=SCALE, causal=True, alibi_slopes=None,
                                    sliding_window=-1, block_table=bt, softcap=0.0, scheduler_metadata=meta, s_aux=None)


def shared(i):
    k, v = caches[i % L]
    kernel.hit_attention(queries[i % len(queries)], k, v, out, qsl, seq, bt, SCALE, SUB_KEYS, ROW_CHUNK, MIN_ITEMS)


def timed(fn):
    for i in range(max(3, min(L, 6))):
        fn(i)
    ts, i, start = [], 0, time.perf_counter()
    while (i < max(5, L) or time.perf_counter() - start < MINTIME) and i < 400:
        t0 = time.perf_counter()
        fn(i)
        ts.append((time.perf_counter() - t0) * 1e3)
        i += 1
    ts.sort()
    return ts[len(ts) // 2], ts[0], len(ts)


print(json.dumps({'threads': torch.get_num_threads(), 'heads': H, 'kv_heads': KVH, 'layers_cycled': L}), flush=True)
res = {}
for name, fn in (('vllm', vllm), ('shared', shared)):
    med, mn, n = timed(fn)
    res[name] = med
    print(json.dumps({'kernel': name, 'q': Q, 'ctx': CTX, 'ms': round(med, 4), 'ms_min': round(mn, 4), 'calls': n}), flush=True)
print(json.dumps({'q': Q, 'ctx': CTX, 'shared_over_vllm': round(res['shared'] / res['vllm'], 3)}), flush=True)
