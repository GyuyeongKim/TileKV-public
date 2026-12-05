"""Step log: one record per engine step of vLLM's CPU worker, for measuring and checking cost models.

A vLLM general plugin (entry point `vllm.general_plugins`). vLLM loads it in every process, and it does nothing unless
TILEKV_STEP_LOG names a file. In the CPU worker it then records, per step, the start and the end of the step
(execute_model through sample_tokens), how many requests it held, how many of them decoded one token, the prompt
tokens it computed, the context of the decode requests, and the tokens that were already computed before the prompt
chunks of the step.

A prompt of a request is tracked from its first step (prompt length minus the tokens computed), so that a prompt chunk
of one token is not taken for a decode token.

File (little endian): uint64 records written, uint64 capacity, then the records (RECORD). They wrap around at the
capacity. `read(path)` returns them as a numpy array.
"""
import mmap
import os
import struct
import time

# start and end (ns, monotonic), requests, decode tokens, prompt tokens, prompts that started, prompt chunks that
# continued, summed context of the decode requests (tokens), tokens computed before the prompt chunks
RECORD = struct.Struct('<qq5i2q')
FIELDS = [('t0', '<i8'), ('t1', '<i8'), ('requests', '<i4'), ('decode', '<i4'), ('prompt_tokens', '<i4'),
          ('prompts_new', '<i4'), ('prompts_cont', '<i4'), ('decode_context', '<i8'), ('prompt_context', '<i8')]
HEADER = struct.Struct('<QQ')
CAPACITY = 1 << 20


def read(path):
    """The records of a step log, oldest first when the log has not wrapped."""
    import numpy as np
    with open(path, 'rb') as f:
        written, capacity = HEADER.unpack(f.read(HEADER.size))
        a = np.frombuffer(f.read(capacity * RECORD.size), dtype=np.dtype(FIELDS))
    if written > capacity:
        raise ValueError(f'{path}: the log wrapped ({written} steps, capacity {capacity})')
    return a[:written]


class _Log:
    def __init__(self, path):
        size = HEADER.size + CAPACITY * RECORD.size
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        self.map = mmap.mmap(fd, size)
        os.close(fd)
        HEADER.pack_into(self.map, 0, 0, CAPACITY)
        self.written = 0
        self.left = {}      # request id -> prompt tokens not yet scheduled
        self.t0 = self.rec = None

    def before(self, so):
        dec = pf_tok = pf_new = pf_cont = ctx_dec = ctx_pf = 0
        left, scheduled = self.left, so.num_scheduled_tokens
        for rid in so.finished_req_ids:
            left.pop(rid, None)
        for rid in so.preempted_req_ids or ():
            left.pop(rid, None)
        for r in so.scheduled_new_reqs:
            n = scheduled.get(r.req_id, 0)
            plen = len(r.prompt_token_ids) if r.prompt_token_ids is not None else r.num_computed_tokens + n
            left[r.req_id] = max(0, plen - r.num_computed_tokens - n)
            pf_tok += n
            pf_new += 1
            ctx_pf += r.num_computed_tokens
        cached = so.scheduled_cached_reqs
        resumed = cached.resumed_req_ids
        for i, rid in enumerate(cached.req_ids):
            n = scheduled.get(rid, 0)
            if n == 0:
                continue
            done = cached.num_computed_tokens[i]
            if rid in resumed:   # back after a preemption: every token of it is computed again
                left[rid] = max(0, len(cached.all_token_ids.get(rid, ())) - done)
            if left.get(rid, 0) > 0:
                left[rid] = max(0, left[rid] - n)
                pf_tok += n
                pf_cont += 1
                ctx_pf += done
            else:
                dec += n
                ctx_dec += done + n
        self.rec = (len(scheduled), dec, pf_tok, pf_new, pf_cont, ctx_dec, ctx_pf)
        self.t0 = time.monotonic_ns()

    def after(self):
        if self.t0 is None:
            return
        RECORD.pack_into(self.map, HEADER.size + (self.written % CAPACITY) * RECORD.size, self.t0,
                         time.monotonic_ns(), *self.rec)
        self.written += 1
        struct.pack_into('<Q', self.map, 0, self.written)
        self.t0 = None


_log = None


def register():
    """Wraps the CPU worker's execute_model (the start of a step) and sample_tokens (its end)."""
    path = os.environ.get('TILEKV_STEP_LOG')
    if not path:
        return
    try:
        from vllm.v1.worker.cpu_worker import CPUWorker
    except Exception:
        return
    if getattr(CPUWorker, '_tilekv_step_log', False):
        return
    execute, sample = CPUWorker.execute_model, CPUWorker.sample_tokens

    def execute_model(self, scheduler_output, *args, **kwargs):
        global _log
        if _log is None:
            _log = _Log(path)
        if scheduler_output.total_num_scheduled_tokens > 0:
            _log.before(scheduler_output)
        out = execute(self, scheduler_output, *args, **kwargs)
        if out is not None:   # no separate sampling call for this step
            _log.after()
        return out

    def sample_tokens(self, *args, **kwargs):
        out = sample(self, *args, **kwargs)
        if _log is not None:
            _log.after()
        return out

    CPUWorker.execute_model, CPUWorker.sample_tokens = execute_model, sample_tokens
    CPUWorker._tilekv_step_log = True
