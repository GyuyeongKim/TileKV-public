"""BlockStoreConnector: a KV connector for the CPU backend of vLLM 0.32, used by the prefill/decode baseline.

vLLM ships connectors for passing KV between instances, but none fits this setting. With its ExampleConnector (the
file-based reference of its disaggregated-prefill example), a prompt longer than the token budget (2,048) was loaded
short when tried here, because only the first scheduled chunk of a request was stored, and the decode instance failed with
a shape mismatch. NIXL, Mooncake, LMCache and P2pNccl need GPU or RDMA transfer libraries that the CPU wheel does not
carry. This connector keeps the mechanism of the reference (the producer saves KV per layer after each attention
layer; the consumer reports the stored prefix to the scheduler and injects it into its paged pool before the forward
pass) and adds what the reference lacks:
- blocks, not prompts: every full block of 128 tokens is stored once, in the step in which it becomes complete
  (chunked prefill, decode and later turns included), under a chained hash of its token ids (blake2b-128 over the
  previous key and the block's tokens: the same on every instance, unlike vLLM's block hashes, which are seeded per
  process unless PYTHONHASHSEED is set);
- one file per block in STORE (/dev/shm/pdkv): all layers of the block, [L, *block_shape] in the pool's dtype, written
  through a shared mapping and renamed into place when the last layer of the step is saved;
- a peer tier: the scheduler asks the peers (kv_server.py on each node, over TCP) how many of the next blocks they
  hold; the worker pulls them over parallel connections straight into one buffer and injects them.
Loads are synchronous (before the forward pass of the step), as in the reference. Every load and store is logged with
sizes and times ("PDKV").
kv_connector_extra_config: store (path, default /dev/shm/pdkv), save (bool), load (bool), peers (["ip:port", ...]),
streams (parallel connections per fetch, default 8).
Use: --kv-transfer-config '{"kv_connector":"BlockStoreConnector","kv_connector_module_path":"kv_connector",
"kv_role":"kv_both","kv_connector_extra_config":{"save":true,"load":true}}' with this directory on PYTHONPATH."""
import hashlib
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (KVConnectorBase_V1, KVConnectorMetadata,
                                                               KVConnectorRole)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger('vllm.kv_connector')   # under vllm's logger so INFO lines reach the server log
ROOT = b'pdkv-v1'


def block_keys(token_ids, block_size, n):
    """Chained keys of the first n full blocks of token_ids."""
    keys, prev = [], ROOT
    for b in range(n):
        h = hashlib.blake2b(prev, digest_size=16)
        h.update(struct.pack(f'<{block_size}i', *token_ids[b * block_size:(b + 1) * block_size]))
        prev = h.digest()
        keys.append(prev.hex())
    return keys


def recv_exact(sock, view):
    got = 0
    while got < len(view):
        r = sock.recv_into(view[got:])
        if r == 0:
            raise ConnectionError('peer closed')
        got += r


def peer_has(peer, keys, timeout=2.0):
    """How many of keys, from the first, the peer holds (0 on any failure)."""
    host, port = peer.rsplit(':', 1)
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as s:
            s.sendall(('HAS ' + ' '.join(keys) + '\n').encode())
            buf = b''
            while not buf.endswith(b'\n'):
                c = s.recv(64)
                if not c:
                    break
                buf += c
            return int(buf.strip() or 0)
    except OSError:
        return 0


@dataclass
class BlockStoreMeta(KVConnectorMetadata):
    loads: list = field(default_factory=list)    # (req_id, key, block_id, peer or None)
    stores: list = field(default_factory=list)   # (key, block_id)


class BlockStoreConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole, kv_cache_config: "KVCacheConfig" = None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        cfg = self._kv_transfer_config
        get = cfg.get_from_extra_config
        self.B = vllm_config.cache_config.block_size
        self.store = get('store', '/dev/shm/pdkv')
        self.save = bool(get('save', True))
        self.load = bool(get('load', True))
        self.peers = list(get('peers', []) or [])
        self.streams = int(get('streams', 8))
        os.makedirs(self.store, exist_ok=True)
        # scheduler side
        self._reqs: dict[str, Any] = {}
        self._blocks: dict[str, list[int]] = {}
        self._plan: dict[str, tuple] = {}
        self._need: dict[str, tuple] = {}
        self._stored: set[str] = set()
        # worker side
        self._kv: list[torch.Tensor] = []
        self._li: dict[str, int] = {}
        self._staging: dict[str, torch.Tensor] = {}
        self._rbuf: torch.Tensor | None = None
        self._loadlog = os.environ.get('PDKV_LOG')
        self._load_err: set[int] = set()   # pool block ids whose load failed in this step (vLLM computes them again)
        logger.info('PDKV role %s save %s load %s store %s peers %s', role, self.save, self.load, self.store, self.peers)

    def _path(self, key):
        return os.path.join(self.store, key + '.kv')

    # ---------------- scheduler side ----------------
    def on_new_request(self, request: "Request") -> None:
        self._reqs[request.request_id] = request

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int):
        self._reqs[request.request_id] = request
        if not self.load:
            return 0, False
        prompt = list(request.prompt_token_ids or [])
        nmax = (len(prompt) - 1) // self.B          # leave at least one token to compute
        start = num_computed_tokens // self.B
        if start >= nmax or num_computed_tokens % self.B:
            return 0, False
        keys = block_keys(prompt, self.B, nmax)[start:]
        plan, i = [], 0
        while i < len(keys):   # runs from the local store and from any peer, chained
            if os.path.exists(self._path(keys[i])):
                plan.append((keys[i], None))
                i += 1
                continue
            best, bn = None, 0
            for p in self.peers:
                n = peer_has(p, keys[i:])
                if n > bn:
                    best, bn = p, n
            if bn == 0:
                break
            plan += [(k, best) for k in keys[i:i + bn]]
            i += bn
        if not plan:
            return 0, False
        self._plan[request.request_id] = (start, plan)
        return len(plan) * self.B, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        if num_external_tokens > 0 and request.request_id in self._plan:
            self._need[request.request_id] = self._plan.pop(request.request_id)
        else:
            self._plan.pop(request.request_id, None)

    def build_connector_meta(self, so: "SchedulerOutput") -> KVConnectorMetadata:
        meta = BlockStoreMeta()
        progress = []
        for nr in so.scheduled_new_reqs:
            bids = list(nr.block_ids[0])
            self._blocks[nr.req_id] = bids
            if nr.req_id in self._need:
                start, plan = self._need.pop(nr.req_id)
                for j, (k, peer) in enumerate(plan):
                    meta.loads.append((nr.req_id, k, bids[start + j], peer))
            progress.append((nr.req_id, nr.num_computed_tokens))
        cr = so.scheduled_cached_reqs
        for i, rid in enumerate(cr.req_ids):
            nb = cr.new_block_ids[i]
            if rid in cr.resumed_req_ids:
                self._blocks[rid] = list(nb[0]) if nb is not None else []
            elif nb is not None:
                self._blocks.setdefault(rid, []).extend(nb[0])
            progress.append((rid, cr.num_computed_tokens[i]))
        if self.save:
            for rid, done in progress:
                req, bids = self._reqs.get(rid), self._blocks.get(rid)
                if req is None or bids is None:
                    continue
                after = done + so.num_scheduled_tokens.get(rid, 0)
                b0, b1 = done // self.B, min(after // self.B, len(bids))
                if b1 <= b0:
                    continue
                keys = block_keys(list(req.all_token_ids), self.B, b1)
                for b in range(b0, b1):
                    k = keys[b]
                    if k in self._stored or os.path.exists(self._path(k)):
                        self._stored.add(k)
                        continue
                    self._stored.add(k)
                    meta.stores.append((k, bids[b]))
        return meta

    def request_finished(self, request: "Request", block_ids: list[int]):
        rid = request.request_id
        for d in (self._reqs, self._blocks, self._plan, self._need):
            d.pop(rid, None)
        return False, None

    # ---------------- worker side ----------------
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        self._li = {name: i for i, name in enumerate(kv_caches)}
        self._kv = list(kv_caches.values())
        t = self._kv[0]
        self._bshape = tuple(t.shape[1:])
        self._bnumel = t[0].numel()
        self._bbytes = self._bnumel * t.element_size()
        self._fbytes = self._bbytes * len(self._kv)
        logger.info('PDKV registered %d layers, cache %s %s, %.1f MB per block file', len(self._kv), tuple(t.shape),
                    t.dtype, self._fbytes / 1e6)

    def _fetch(self, peer, keys, out, rows, done):
        host, port = peer.rsplit(':', 1)
        with socket.create_connection((host, int(port)), timeout=30) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
            s.sendall(('MGET ' + ' '.join(keys) + '\n').encode())
            hdr = bytearray(8)
            for k, r in zip(keys, rows):
                recv_exact(s, memoryview(hdr))
                n = struct.unpack('<q', hdr)[0]
                if n != self._fbytes:
                    raise IOError(f'peer {peer} block {k}: {n} bytes, expected {self._fbytes}')
                recv_exact(s, memoryview(out[r].numpy()).cast('B'))
                done.append(r)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, BlockStoreMeta) or not meta.loads:
            return
        t0 = time.perf_counter()
        L, dt = len(self._kv), self._kv[0].dtype
        n = len(meta.loads)
        need = n * self._fbytes   # one receive buffer kept across loads (a fresh one costs a page fault per 4 KB)
        if self._rbuf is None or self._rbuf.numel() < need:
            self._rbuf = torch.zeros(int(need * 1.25), dtype=torch.uint8)
        buf = self._rbuf[:need].view(n, self._fbytes)
        remote = {}
        nloc = 0
        errs, failed = [], []   # a block deleted from a store between the lookup and the load is a miss, not an error
        for r, (rid, k, bid, peer) in enumerate(meta.loads):
            if peer is None:
                try:
                    f = torch.from_file(self._path(k), shared=False, size=self._fbytes, dtype=torch.uint8)
                    buf[r].copy_(f)
                except Exception as e:  # noqa: BLE001
                    errs.append(repr(e))
                    failed.append(r)
                nloc += 1
            else:
                remote.setdefault(peer, []).append((k, r))
        t1 = time.perf_counter()
        for peer, items in remote.items():
            parts = [items[i::self.streams] for i in range(min(self.streams, len(items)))]

            def run(part, peer=peer):
                done = []
                try:
                    self._fetch(peer, [k for k, _ in part], buf, [r for _, r in part], done)
                except Exception as e:  # noqa: BLE001
                    errs.append(repr(e))
                    got = set(done)
                    failed.extend(r for _, r in part if r not in got)
            th = [threading.Thread(target=run, args=(p,)) for p in parts]
            for x in th:
                x.start()
            for x in th:
                x.join()
        t2 = time.perf_counter()
        bad = set(failed)
        if bad:   # reported through get_block_ids_with_load_errors (kv_load_failure_policy "recompute")
            self._load_err.update(meta.loads[r][2] for r in bad)
            logger.warning('PDKV load: %d of %d blocks failed, recomputed: %s', len(bad), n, errs[:2])
        ok = [r for r in range(n) if r not in bad]
        blocks = buf.view(dt).view(n, L, *self._bshape)
        if bad:
            blocks = blocks[torch.tensor(ok, dtype=torch.long)]
        idx = torch.tensor([meta.loads[r][2] for r in ok], dtype=torch.long)
        for li, kv in enumerate(self._kv):
            if ok:
                kv[idx] = blocks[:, li]
        t3 = time.perf_counter()
        if self._loadlog:   # per request: blocks read locally, fetched and computed again
            per = {}
            for r, (rid, _, _, peer) in enumerate(meta.loads):
                c = per.setdefault(rid, [0, 0, 0])
                c[peer is not None] += 1
                c[2] += r in bad
            with open(self._loadlog, 'a') as f:   # the 8th field counts the blocks that failed to load
                for rid, (nl, nr, nf) in per.items():
                    f.write(f'{time.time():.3f} {rid} {nl} {nr} {self.B} {(t2 - t1) * 1e3:.1f} {(t3 - t2) * 1e3:.1f} {nf}\n')
        logger.info('PDKV load %d blocks (%d local, %d remote), %.1f MB: local read %.1f ms, fetch %.1f ms '
                    '(%.2f GB/s), inject %.1f ms', n, nloc, n - nloc, n * self._fbytes / 1e6, (t1 - t0) * 1e3,
                    (t2 - t1) * 1e3, (n - nloc) * self._fbytes / 1e9 / max(t2 - t1, 1e-9), (t3 - t2) * 1e3)

    def get_block_ids_with_load_errors(self) -> set[int]:
        e, self._load_err = self._load_err, set()
        return e

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, BlockStoreMeta) or not meta.stores:
            return
        li = self._li.get(layer_name)
        if li is None:
            return
        L = len(self._kv)
        for k, bid in meta.stores:
            st = self._staging.get(k)
            if st is None:
                tmp = self._path(k) + '.tmp'
                with open(tmp, 'wb') as f:
                    f.truncate(self._fbytes)
                st = torch.from_file(tmp, shared=True, size=self._bnumel * L, dtype=kv_layer.dtype).view(L, *self._bshape)
                self._staging[k] = st
            st[li].copy_(kv_layer[bid])

    def wait_for_save(self):
        if not self._staging:
            return
        n = len(self._staging)
        for k in list(self._staging):
            del self._staging[k]
            os.replace(self._path(k) + '.tmp', self._path(k))
        logger.debug('PDKV stored %d blocks', n)
