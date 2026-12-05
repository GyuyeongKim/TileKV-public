"""Attaches TileKV's attention kernels and KV format to vLLM's CPU backend.

vLLM's CPU attention backend calls three functions of `vllm._custom_ops`:

    cpu_attn_reshape_and_cache      stores the keys and values of the new tokens of a step
    cpu_attention_with_kv_cache     computes attention over the cached keys and values
    cpu_attn_get_scheduler_metadata prepares the work split of vLLM's own kernel

`install()` registers import hooks that wrap these functions when vLLM first imports the module. The hooks must be in
place before any vLLM module binds the functions, and in every process of the server, so `tilekv serve` puts
`tilekv/_site` (a `sitecustomize.py` that calls `install()`) on `PYTHONPATH`.

Two modes, chosen by `TILEKV_KV`:

    int8  Engine-native KV. The backend accepts `--kv-cache-dtype int8_per_token_head` and allocates 264 bytes per
          token and KV head. Writes, decode attention and hit attention run on the INT8 kernels.
    bf16  vLLM's 16-bit KV cache stays as it is. Batches with a multi-token request over a long cached context run on
          shared-read hit attention (unless `TILEKV_SHARED_READS=0`); everything else stays on vLLM's kernel.

In bf16 mode, calls that the kernel does not cover (another KV type, head size or block size, non-causal attention,
sliding windows, ALiBi, soft capping, attention sinks) go to vLLM's kernel unchanged. In int8 mode, only the INT8
kernels can read the cache: the backend refuses a head size other than 128 when it sizes the cache, and attention that
is not plain causal attention fails with an error.
"""
import importlib.abc
import importlib.util
import os
import sys

KV_DTYPE = 'int8_per_token_head'
BLOCK_BYTES = 33792   # per (block, KV head): 16,384 K + 16,384 V + 512 K scales + 512 V scales

# Work split of the hit kernels: keys read once per work item and reused from L2, rows per work item, and the number of
# work items that the cached range is split toward.
SUB_KEYS, ROW_CHUNK, MIN_ITEMS = 1024, 512, 104
# hit_attention_i8: P V in bf16 for items with at least this many 32-row blocks, in INT8 below
BF16_PV_ROW_BLOCKS = 8
# Shared-read hit attention over 16-bit KV takes a batch when one of its multi-token requests has at least this many
# cached tokens or this many new tokens. Below that, vLLM's kernel is as fast.
MIN_CONTEXT, MIN_NEW_TOKENS = 1024, 512


def _log(msg):
    print(f'[tilekv] pid {os.getpid()}: {msg}', file=sys.stderr, flush=True)


def _load(name):
    path = os.path.join(os.environ['TILEKV_KERNELS'], name)   # as tilekv.build.kernel_dir
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(name)


class NativeKVCache:
    """Engine-native KV inside the tensor that vLLM allocates per layer.

    vLLM allocates one INT8 tensor per layer with 264 bytes per token and KV head. Each (block, KV head) holds 33,792
    bytes laid out for the kernels: K tiles, V tiles, K scales, V scales. The kernels get four strided views of it.
    """

    def __init__(self, native, hit_attention):
        self.native, self.hit_attention = native, hit_attention
        self._views = {}

    def views(self, key_cache):
        import torch
        p = key_cache.data_ptr()
        v = self._views.get(p)
        if v is None:
            nb, kvh = key_cache.shape[0], key_cache.shape[1]
            assert key_cache.dtype == torch.int8 and key_cache.stride(1) == BLOCK_BYTES, \
                (key_cache.dtype, key_cache.stride())
            raw = key_cache.as_strided((nb, kvh, BLOCK_BYTES), (key_cache.stride(0), BLOCK_BYTES, 1))
            v = (raw[:, :, :16384], raw[:, :, 16384:32768], raw[:, :, 32768:33280].view(torch.float32),
                 raw[:, :, 33280:33792].view(torch.float32))
            self._views[p] = v
            if len(self._views) == 1:
                _log(f'engine-native KV, {nb} blocks x {kvh} KV heads ({nb * kvh * BLOCK_BYTES / 2**30:.2f} GiB per '
                     'layer)')
        return v

    def write(self, key, value, key_cache, slot_mapping):
        import torch
        kc, vc, ks, vs = self.views(key_cache)
        self.native.write_i8(key, value, kc, vc, ks, vs,
                             slot_mapping if slot_mapping.dtype == torch.long else slot_mapping.long())

    def attention(self, query, key_cache, output, query_start_loc, seq_lens, scale, block_table):
        kc, vc, ks, vs = self.views(key_cache)
        # decode_i8 is written for 4 query heads per KV head. Other group sizes, and every batch with a multi-token
        # request, run on hit_attention_i8, which takes decode requests, hit requests and prefill chunks in one call.
        if query.shape[0] == seq_lens.shape[0] and query.shape[1] == 4 * kc.shape[1]:
            self.native.decode_i8(query, kc, vc, ks, vs, output, seq_lens, block_table, float(scale), 0, MIN_ITEMS)
        else:
            self.hit_attention(query, kc, vc, ks, vs, output, query_start_loc, seq_lens, block_table, float(scale),
                               SUB_KEYS, ROW_CHUNK, MIN_ITEMS, -BF16_PV_ROW_BLOCKS)


def _wrap_int8(ops):
    cache = NativeKVCache(_load('tilekv_native_kv'), _load('tilekv_hit_int8').hit_attention_i8)
    vllm_write, vllm_attention = ops.cpu_attn_reshape_and_cache, ops.cpu_attention_with_kv_cache
    vllm_metadata = ops.cpu_attn_get_scheduler_metadata

    def write(key, value, key_cache, value_cache, slot_mapping, isa, k_scale=1.0, v_scale=1.0, kv_cache_dtype='auto'):
        if kv_cache_dtype == KV_DTYPE:
            return cache.write(key, value, key_cache, slot_mapping)
        return vllm_write(key, value, key_cache, value_cache, slot_mapping, isa, k_scale, v_scale, kv_cache_dtype)

    def attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, scale, causal, alibi_slopes,
                  sliding_window, block_table, softcap, scheduler_metadata, s_aux, dynamic_causal=None, k_scale=1.0,
                  v_scale=1.0, kv_cache_dtype='auto'):
        if kv_cache_dtype == KV_DTYPE:
            assert causal is True and dynamic_causal is None and alibi_slopes is None and sliding_window == -1 \
                and not softcap and s_aux is None, 'engine-native KV supports plain causal attention only'
            return cache.attention(query, key_cache, output, query_start_loc, seq_lens, scale, block_table)
        return vllm_attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, scale, causal,
                              alibi_slopes, sliding_window, block_table, softcap, scheduler_metadata, s_aux,
                              dynamic_causal, k_scale, v_scale, kv_cache_dtype)

    def metadata(*args, **kwargs):
        # vLLM's kernel never reads the INT8 cache, so its metadata is built as for the default KV type
        if kwargs.get('kv_cache_dtype') == KV_DTYPE:
            kwargs['kv_cache_dtype'] = 'auto'
        return vllm_metadata(*args, **kwargs)

    ops.cpu_attn_reshape_and_cache = write
    ops.cpu_attention_with_kv_cache = attention
    ops.cpu_attn_get_scheduler_metadata = metadata
    _log('engine-native KV attached to vllm._custom_ops')


def _wrap_bf16(ops):
    import torch
    kernel = _load('tilekv_hit_bf16')
    vllm_attention = ops.cpu_attention_with_kv_cache

    def worth_it(query_start_loc, seq_lens):
        qs, sl = query_start_loc.tolist(), seq_lens.tolist()
        for r in range(min(len(sl), len(qs) - 1)):
            q = qs[r + 1] - qs[r]
            if q > 1 and (sl[r] - q >= MIN_CONTEXT or q >= MIN_NEW_TOKENS):
                return True
        return False

    def attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, scale, causal, alibi_slopes,
                  sliding_window, block_table, softcap, scheduler_metadata, s_aux, dynamic_causal=None, k_scale=1.0,
                  v_scale=1.0, kv_cache_dtype='auto'):
        if (causal is True and dynamic_causal is None and alibi_slopes is None and sliding_window == -1
                and not softcap and s_aux is None and kv_cache_dtype == 'auto' and query.dtype == torch.bfloat16
                and key_cache.dtype == torch.bfloat16 and query.dim() == 3 and query.stride(2) == 1
                and query.size(2) == 128 and key_cache.size(2) == 128 and key_cache.size(3) == 128
                and query.shape[0] > seq_lens.shape[0] and worth_it(query_start_loc, seq_lens)):
            kernel.hit_attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, block_table,
                                 float(scale), SUB_KEYS, ROW_CHUNK, MIN_ITEMS)
            return None
        return vllm_attention(query, key_cache, value_cache, output, query_start_loc, seq_lens, scale, causal,
                              alibi_slopes, sliding_window, block_table, softcap, scheduler_metadata, s_aux,
                              dynamic_causal, k_scale, v_scale, kv_cache_dtype)

    ops.cpu_attention_with_kv_cache = attention
    _log('shared-read hit attention over 16-bit KV attached to vllm._custom_ops')


def _accept_kv_dtype(module):
    """Lets CPUAttentionBackend take the INT8 KV type and size its cache: 128 K + 128 V + two fp32 scales per token and
    KV head."""
    from dataclasses import replace
    cls = module.CPUAttentionBackend
    if KV_DTYPE not in cls.supported_kv_cache_dtypes:
        cls.supported_kv_cache_dtypes = list(cls.supported_kv_cache_dtypes) + [KV_DTYPE]
    inherited = cls.__dict__.get('customize_spec')

    def customize_spec(c, spec):
        from vllm.v1.kv_cache_interface import KVQuantMode
        if spec.kv_quant_mode == KVQuantMode.INT8_PER_TOKEN_HEAD and spec.state_content_bytes is None:
            assert spec.head_size == 128 and spec.head_size_v == 128, 'engine-native KV supports head size 128 only'
            return replace(spec, state_content_bytes=spec.head_size + spec.head_size_v + 8)
        return inherited.__func__(c, spec) if inherited is not None else spec

    cls.customize_spec = classmethod(customize_spec)
    _log(f'{cls.__name__} accepts {KV_DTYPE} (264 bytes per token and KV head)')


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Calls patch(module) right after the module `name` is first executed."""

    def __init__(self, name, patch):
        self.name, self.patch, self.done = name, patch, False

    def find_spec(self, name, path, target=None):
        if name != self.name or self.done:
            return None
        self.done = True
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            self.patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


def install():
    """Registers the import hooks for the mode in `TILEKV_KV`. Does nothing without `TILEKV_KERNELS`."""
    if not os.environ.get('TILEKV_KERNELS'):
        return
    kv = os.environ.get('TILEKV_KV', 'int8')
    if kv == 'int8':
        sys.meta_path.insert(0, _PatchOnImport('vllm._custom_ops', _wrap_int8))
        sys.meta_path.insert(0, _PatchOnImport('vllm.v1.attention.backends.cpu_attn', _accept_kv_dtype))
    elif kv == 'bf16':
        if os.environ.get('TILEKV_SHARED_READS', '1') != '0':
            sys.meta_path.insert(0, _PatchOnImport('vllm._custom_ops', _wrap_bf16))
    else:
        raise ValueError(f'TILEKV_KV must be int8 or bf16, not {kv!r}')
