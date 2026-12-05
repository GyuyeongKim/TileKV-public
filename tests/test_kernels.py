#!/usr/bin/env python3
"""Checks the attention kernels against a float64 reference and against vLLM's own CPU kernel.

    python tests/test_kernels.py        (or: pytest tests/test_kernels.py)

It needs a CPU with AMX and an environment with vLLM's CPU build and TileKV. Shapes are those of the evaluated models:
32 query heads, 8 KV heads, head size 128, blocks of 128 tokens, with the blocks of each request scattered over the
cache. The cases cover a hit request alone, hit requests of several sizes together, a prefill chunk, decode requests,
and a batch that mixes them.

  shared-read hit attention over 16-bit KV   as close to the reference as vLLM's kernel on the same cache
  write_i8                                   the same scales as a plain PyTorch quantization, and values that
                                             dequant_blocks reads back within half a quantization step of vLLM's
                                             16-bit cache of the same tokens
  decode and hit attention over INT8 KV      close to the reference computed from the quantized values (the error of
                                             the kernel alone), and to the reference of the 16-bit values (with the
                                             error of the format)
"""
import math

import torch
import vllm._custom_ops as ops

from tilekv import build
from tilekv.hooks import BF16_PV_ROW_BLOCKS, BLOCK_BYTES, MIN_ITEMS, ROW_CHUNK, SUB_KEYS, _load

H, KVH, D, BS, G = 32, 8, 128, 128, 4
SCALE = 1.0 / math.sqrt(D)
# relative error (norm of the difference over the norm of the reference) allowed for the INT8 kernels
INT8_KERNEL_TOL, INT8_FORMAT_TOL = 0.01, 0.03

CASES = {
    'hit': [(99, 8000)],
    'hits': [(35, 4000), (99, 8000), (224, 1000)],
    'chunk': [(2048, 0)],
    'decode': [(1, 500), (1, 3000), (1, 8191), (1, 127)],
    'mixed': [(1, 2000), (99, 8000), (1, 6000), (600, 2400)],
}


def setup_module(module=None):
    import os
    assert torch.cpu._is_amx_tile_supported() and torch._C._cpu._init_amx(), 'this CPU has no AMX'
    os.environ['TILEKV_KERNELS'] = build.build(os.environ.get('TILEKV_KERNELS'))


def make(reqs, seed):
    """Random queries, keys and values of the requests [(new tokens, cached tokens)], and their block layout."""
    g = torch.Generator().manual_seed(seed)
    nblk = [math.ceil((c + q) / BS) for q, c in reqs]
    total = sum(nblk)
    perm = torch.randperm(total, generator=g).to(torch.int32)
    bt = torch.zeros(len(reqs), max(nblk), dtype=torch.int32)
    o = 0
    for i, n in enumerate(nblk):
        bt[i, :n] = perm[o:o + n]
        o += n
    qsl = torch.zeros(len(reqs) + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(torch.tensor([q for q, _ in reqs], dtype=torch.int32), 0)
    seq = torch.tensor([c + q for q, c in reqs], dtype=torch.int32)
    keys, vals, qs, slots = [], [], [], []
    for r, (q, c) in enumerate(reqs):
        S = c + q
        keys.append((torch.randn(S, KVH, D, generator=g) * 0.5).to(torch.bfloat16))
        vals.append((torch.randn(S, KVH, D, generator=g) * 0.5).to(torch.bfloat16))
        qs.append((torch.randn(q, H, D, generator=g) * 0.5).to(torch.bfloat16))
        slots.append(torch.tensor([int(bt[r, t // BS]) * BS + t % BS for t in range(S)], dtype=torch.int64))
    return dict(reqs=reqs, total=total, bt=bt, qsl=qsl, seq=seq, keys=keys, vals=vals, qs=qs, slots=slots,
                query=torch.cat(qs))


def reference(x, keys, vals, qs=None):
    """Causal attention in float64, per request: softmax(Q K^T / sqrt(d)) V with the query heads of a KV head."""
    out = []
    for r, (q, c) in enumerate(x['reqs']):
        Q = (qs or x['qs'])[r].double().transpose(0, 1)
        K = keys[r].double().transpose(0, 1).repeat_interleave(G, 0)
        V = vals[r].double().transpose(0, 1).repeat_interleave(G, 0)
        s = Q @ K.transpose(1, 2) * SCALE
        s = s.masked_fill(~torch.ones(q, c + q, dtype=torch.bool).tril(diagonal=c), float('-inf'))
        out.append((torch.softmax(s, -1) @ V).transpose(0, 1))
    return torch.cat(out)


def rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


def bf16_cache(x):
    kv = torch.zeros(x['total'], KVH, BS, 2 * D, dtype=torch.bfloat16)
    k, v = kv.view(x['total'], KVH, BS * 2, D).chunk(2, dim=2)
    for kk, vv, slots in zip(x['keys'], x['vals'], x['slots']):
        ops.cpu_attn_reshape_and_cache(kk, vv, k, v, slots, 'amx')
    return k, v


def int8_cache(x):
    raw = torch.zeros(x['total'], KVH, BLOCK_BYTES, dtype=torch.int8)
    views = (raw[:, :, :16384], raw[:, :, 16384:32768], raw[:, :, 32768:33280].view(torch.float32),
             raw[:, :, 33280:33792].view(torch.float32))
    native = _load('tilekv_native_kv')
    for kk, vv, slots in zip(x['keys'], x['vals'], x['slots']):
        native.write_i8(kk, vv, *views, slots)
    return views


def quantize(v):
    """[..., 128] -> INT8 values and one scale per vector: scale = max|x| / 127, x_hat = round(x / scale)."""
    s = v.float().abs().amax(-1).clamp_min(1e-12) / 127.0
    return torch.round(v.float() / s.unsqueeze(-1)).clamp_(-127, 127), s


def dequantized(vectors):
    out = []
    for v in vectors:
        q, s = quantize(v)
        out.append(q.double() * s.double().unsqueeze(-1))
    return out


def test_hit_attention_bf16():
    kernel = _load('tilekv_hit_bf16')
    for name in ('hit', 'hits', 'chunk', 'mixed'):
        x = make(CASES[name], 1)
        k, v = bf16_cache(x)
        ref = reference(x, x['keys'], x['vals'])
        ours, theirs = torch.empty_like(x['query']), torch.empty_like(x['query'])
        kernel.hit_attention(x['query'], k, v, ours, x['qsl'], x['seq'], x['bt'], SCALE, SUB_KEYS, ROW_CHUNK, MIN_ITEMS)
        meta = ops.cpu_attn_get_scheduler_metadata(
            num_reqs=len(x['reqs']), num_heads=H, num_kv_heads=KVH, head_dim=D, seq_lens=x['seq'], dtype=torch.bfloat16,
            query_start_loc=x['qsl'], causal=True, sliding_window_size=-1, isa='amx', enable_kv_split=True)
        ops.cpu_attention_with_kv_cache(
            query=x['query'], key_cache=k, value_cache=v, output=theirs, query_start_loc=x['qsl'], seq_lens=x['seq'],
            scale=SCALE, causal=True, alibi_slopes=None, sliding_window=-1, block_table=x['bt'], softcap=0.0,
            scheduler_metadata=meta, s_aux=None)
        e_ours, e_vllm = rel(ours, ref), rel(theirs, ref)
        print(f'bf16 {name}: error {e_ours:.5f} (vLLM {e_vllm:.5f})')
        assert torch.isfinite(ours.float()).all()
        assert e_ours <= 2 * e_vllm + 1e-3, (name, e_ours, e_vllm)


def test_write_i8():
    x = make(CASES['hits'], 2)
    kc, vc, ks, vs = int8_cache(x)
    for r, slots in enumerate(x['slots']):   # one scale per token and KV head: max|x| / 127
        blk, off = slots // BS, slots % BS
        assert torch.allclose(ks[blk, :, off], quantize(x['keys'][r])[1], rtol=1e-5, atol=0)
        assert torch.allclose(vs[blk, :, off], quantize(x['vals'][r])[1], rtol=1e-5, atol=0)
    # the cache read back in vLLM's layout against vLLM's 16-bit cache of the same tokens: within half a
    # quantization step, plus the rounding of the 16-bit floats on both sides (below 0.01 at these magnitudes)
    back = torch.empty(x['total'], KVH, 2 * BS * D, dtype=torch.bfloat16)
    _load('tilekv_native_kv').dequant_blocks(kc, vc, ks, vs, torch.arange(x['total'], dtype=torch.int64), back)
    k16, v16 = back.view(x['total'], KVH, 2 * BS, D).chunk(2, dim=2)
    k, v = bf16_cache(x)
    step = max(ks.max().item(), vs.max().item())
    for mine, theirs in ((k16, k), (v16, v)):
        worst = (mine.float() - theirs.float()).abs().max().item()
        print(f'write_i8: largest difference {worst:.5f} (quantization step {step:.5f})')
        assert worst <= 0.5 * step + 0.01, worst


def test_attention_int8():
    native, hit = _load('tilekv_native_kv'), _load('tilekv_hit_int8')
    for name in ('hit', 'hits', 'chunk', 'decode', 'mixed'):
        x = make(CASES[name], 3)
        kc, vc, ks, vs = int8_cache(x)
        same = reference(x, dequantized(x['keys']), dequantized(x['vals']), dequantized(x['qs']))
        full = reference(x, x['keys'], x['vals'])
        runs = {'hit_attention_i8': lambda o: hit.hit_attention_i8(
            x['query'], kc, vc, ks, vs, o, x['qsl'], x['seq'], x['bt'], SCALE, SUB_KEYS, ROW_CHUNK, MIN_ITEMS,
            -BF16_PV_ROW_BLOCKS)}
        if all(q == 1 for q, _ in x['reqs']):
            runs['decode_i8'] = lambda o: native.decode_i8(x['query'], kc, vc, ks, vs, o, x['seq'], x['bt'], SCALE, 0,
                                                           MIN_ITEMS)
        for kernel, run in runs.items():
            out = torch.empty_like(x['query'])
            run(out)
            e_kernel, e_format = rel(out, same), rel(out, full)
            print(f'int8 {name} {kernel}: error {e_kernel:.5f} against the quantized values, {e_format:.5f} against '
                  f'the 16-bit values')
            assert torch.isfinite(out.float()).all()
            assert e_kernel <= INT8_KERNEL_TOL and e_format <= INT8_FORMAT_TOL, (name, kernel, e_kernel, e_format)


if __name__ == '__main__':
    setup_module()
    test_hit_attention_bf16()
    test_write_i8()
    test_attention_int8()
    print('ok')
