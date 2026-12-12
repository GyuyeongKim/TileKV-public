"""Context-aware step formation: a vLLM scheduler that predicts the time of every step with a cost model and decides,
per step, whether prompt work runs now or waits.

On a CPU, the time of a step depends on the cached context that its prompts attend to, not only on the number of new
tokens. A hit request with 99 new tokens over 8K cached tokens can take several decode steps, and every decode request
in that step waits for it. This scheduler therefore

  1. keeps the decode requests in every step. A decode-only step takes dec_a + dec_b x (summed context of the decode
     requests);
  2. gives each decode request a slack: TPOT x (tokens after its first) minus the time since its first token. A
     request earns slack while steps are shorter than its TPOT limit, and the smallest slack bounds the step;
  3. plans the prompt work of the step. Candidates are the running prefills and the waiting requests in the order of
     their TTFT deadlines (arrival + max(floor, mult x unloaded prefill time of the uncached part)). They are taken
     whole while the predicted step time stays within the limit, and only the last one may be a partial chunk;
  4. runs that step when it holds a prompt. When nothing fits and decode requests are running, it runs a decode-only
     step, and the slack of every decode request grows. When waiting longer would miss the earliest deadline, the
     step is urgent: the candidates are planned again at the full token budget, without the limit.

The limit of a step is also at most the time that a hit request arriving during it can wait: max(L - c, c), with c the
predicted step of a typical hit (the median new tokens and context of the hits seen) and L its TTFT limit. A candidate
that cannot meet its deadline even alone at the full token budget goes behind the feasible ones. With no prompt work,
the step is vLLM's own.

The cost model is a JSON file (TILEKV_COST_MODEL), measured once per CPU and model by scripts/calibrate.sh:

    dec_a_ms, dec_b_ms_per_1k     decode-only step = dec_a + dec_b x summed decode context / 1000
    dec_rows [[n, ms], ...]       optional: added time of n decode requests over one (models whose decode step grows
                                  with the number of requests, such as mixture-of-experts models)
    rows   [[q, ms], ...]         added time of q rows of new tokens
    attn   [[q, ms_per_1k], ...]  attention of q new tokens per 1k tokens of context before them
    t0     [c0, c1, c2]           unloaded prefill time (s) of L tokens, L in 1k: c0 + c1 L + c2 L^2
    chunk_min                     the smallest chunk that the model was measured on

Environment: TILEKV_COST_MODEL (required), TILEKV_TPOT_MS (100), TILEKV_TTFT_MULT (3), TILEKV_TTFT_FLOOR_S (0.5), and
TILEKV_SCHED_TRACE, a file that receives one record per step (TRACE_RECORD) for checking the cost model against
measured step times.

Use: vllm serve ... --scheduler-cls tilekv.scheduler.StepFormationScheduler (`tilekv serve` adds it). The scheduler
requires the FCFS policy, chunked prefill, and synchronous scheduling, which is vLLM's setting on CPUs.
"""
import bisect
import json
import math
import mmap
import os
import struct
import sys
import time

from vllm.v1.core.sched.scheduler import Scheduler

# One trace record per step: time (ns, monotonic), kind (0 vLLM's own step, 1 decode-only, 2 prompt step, 3 urgent
# prompt step), rows of the step, decode requests, prompt requests, predicted step time (ms), smallest slack (ms).
# The file starts with two uint64: records written and capacity. Records wrap around at the capacity.
TRACE_RECORD = struct.Struct('<qiiiiff')
TRACE_CAPACITY = 1 << 20


def _interp(table, q):
    xs = [p[0] for p in table]
    i = bisect.bisect_left(xs, q)
    if i == 0:
        return table[0][1] * q / max(1, xs[0]) if xs[0] > 0 else table[0][1]
    if i >= len(xs):   # beyond the last point: linear from the last two
        (x0, y0), (x1, y1) = table[-2], table[-1]
        return y1 + (y1 - y0) / (x1 - x0) * (q - x1)
    (x0, y0), (x1, y1) = table[i - 1], table[i]
    return y0 + (y1 - y0) * (q - x0) / (x1 - x0)


class StepFormationScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        sc = self.scheduler_config
        if sc.async_scheduling:
            raise ValueError('tilekv.scheduler requires synchronous scheduling (the CPU platform)')
        if sc.long_prefill_token_threshold or not sc.enable_chunked_prefill or self.need_mamba_block_aligned_split:
            raise ValueError('tilekv.scheduler does not support a long-prefill threshold, chunked prefill turned off, '
                             'or Mamba block alignment')
        if type(self.waiting).__name__ != 'FCFSRequestQueue':
            raise ValueError('tilekv.scheduler requires the FCFS scheduling policy')
        path = os.environ['TILEKV_COST_MODEL']
        c = json.load(open(path))
        self._dec_a, self._dec_b = float(c['dec_a_ms']), float(c['dec_b_ms_per_1k'])
        self._dec_rows = c.get('dec_rows')
        self._rows, self._attn, self._t0c = c['rows'], c['attn'], c['t0']
        self._qmin = int(c['chunk_min'])
        self._tpot = float(os.environ.get('TILEKV_TPOT_MS', '100'))
        self._mult = float(os.environ.get('TILEKV_TTFT_MULT', '3'))
        self._floor = float(os.environ.get('TILEKV_TTFT_FLOOR_S', '0.5'))
        print(f'[tilekv] pid {os.getpid()}: {type(self).__name__}, TPOT {self._tpot} ms, TTFT max({self._floor} s, '
              f'{self._mult} x unloaded prefill), cost model {path}', file=sys.stderr, flush=True)
        self._base = self.max_num_scheduled_tokens
        self._first = {}     # request id -> time its first output token was seen
        # request id -> its cached prefix, recorded when vLLM first schedules it. A running prefill needs it for its
        # deadline, and the request object does not keep it.
        self._cached0 = {}
        self._hitseen = {}   # request id -> (new tokens, context) of the latest hits, for the typical hit
        self.stats = dict.fromkeys(('steps', 'plain', 'decode_only', 'prompt', 'urgent', 'prompt_requests', 'preempted',
                                    'infeasible'), 0)
        self._trace = None
        path = os.environ.get('TILEKV_SCHED_TRACE')
        if path:
            size = 16 + TRACE_CAPACITY * TRACE_RECORD.size
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            os.ftruncate(fd, size)
            self._trace = mmap.mmap(fd, size)
            os.close(fd)
            struct.pack_into('<QQ', self._trace, 0, 0, TRACE_CAPACITY)
            self._traced = 0

    def _emit(self, kind, rows, ndec, nreq, pred, slack):
        if self._trace is None:
            return
        TRACE_RECORD.pack_into(self._trace, 16 + (self._traced % TRACE_CAPACITY) * TRACE_RECORD.size,
                               time.monotonic_ns(), kind, rows, ndec, nreq, float(pred),
                               float(slack if math.isfinite(slack) else 1e9))
        self._traced += 1
        struct.pack_into('<Q', self._trace, 0, self._traced)

    def _need(self, r):
        """Tokens that vLLM's scheduler would give r in this step with budget to spare."""
        if r.num_output_placeholders > 0 and \
                r.num_computed_tokens + 2 - r.num_output_placeholders >= r.num_prompt_tokens + r.max_tokens:
            return 0
        n = r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
        return max(0, min(n, self.max_model_len - r.num_computed_tokens - self.num_sampled_tokens_per_step))

    def _t0(self, tok):
        k = tok / 1000.0
        return self._t0c[0] + self._t0c[1] * k + self._t0c[2] * k * k

    def _deadline(self, r, cached):
        L = r.num_prompt_tokens
        C = min(max(cached, 0), L)
        return r.arrival_time + max(self._floor, self._mult * (self._t0c[0] + self._t0(L) - self._t0(C)))

    def _cached_now(self, r):
        """Tokens of r's prompt that the prefix cache holds now: the lookup that vLLM's own admission makes."""
        try:
            return self.kv_cache_manager.get_computed_blocks(r)[1]
        except Exception:
            return 0

    def schedule(self, *args, **kwargs):
        now = time.time()
        self.stats['steps'] += 1
        alive = set()
        dec, pre_run = [], []
        for r in self.running:
            alive.add(r.request_id)
            if r.num_output_tokens >= 1 and r.request_id not in self._first:
                self._first[r.request_id] = now
            n = self._need(r)
            if n == 1 + len(getattr(r, 'spec_token_ids', ()) or ()) and not r.is_prefill_chunk:
                dec.append(r)   # with speculative decoding, its draft tokens come with it
            elif n > 0:
                pre_run.append(r)
        for rid in [k for k in self._first if k not in alive and k not in self.requests]:
            del self._first[rid]
        for rid in [k for k in self._cached0 if k not in self.requests]:
            del self._cached0[rid]
        waiting = list(self.waiting)
        # A preempted request that resumes past its prompt needs several tokens but has no prompt tokens left, so it is
        # no candidate. vLLM's own step finishes it.
        if any(r.num_prompt_tokens - r.num_computed_tokens <= 0 for r in pre_run):
            return self._run(*args, **kwargs)
        if not (pre_run or waiting):
            self.stats['plain'] += 1
            self._emit(0, 0, len(dec), 0, 0.0, float('inf'))
            return self._run(*args, **kwargs)

        d = self._dec_a + self._dec_b * sum(r.num_computed_tokens for r in dec) / 1000.0
        # Draft tokens of speculative decoding: each decode request with k drafts verifies 1 + k tokens. The k extra rows
        # count as rows of the step, and their attention over the request's context as that of k + 1 new tokens minus
        # the one token the decode law already holds.
        R_dec = sum(self._need(r) for r in dec)
        if R_dec > len(dec):
            d += _interp(self._rows, R_dec - len(dec)) + sum(
                (_interp(self._attn, self._need(r)) - _interp(self._attn, 1)) * r.num_computed_tokens / 1000.0
                for r in dec if self._need(r) > 1)
        if self._dec_rows:
            d += _interp(self._dec_rows, len(dec))
        smin = float('inf')
        for r in dec:
            elapsed = (now - self._first.get(r.request_id, now)) * 1000.0
            smin = min(smin, self._tpot * max(1, r.num_output_tokens - 1) - elapsed)

        cands = []   # (deadline, is_running, request, uncached tokens, context before them)
        for r in pre_run:
            u = r.num_prompt_tokens - r.num_computed_tokens
            if u > 0:
                cands.append((self._deadline(r, self._cached0.get(r.request_id, 0)), 1, r, u, r.num_computed_tokens))
        for r in waiting:
            c = self._cached_now(r)
            u = max(1, r.num_tokens - c)
            cands.append((self._deadline(r, c), 0, r, u, c))
            if c >= u and r.request_id not in self._hitseen:   # a hit: one of the 256 latest
                self._hitseen[r.request_id] = (u, c)
                if len(self._hitseen) > 256:
                    del self._hitseen[next(iter(self._hitseen))]
        cands.sort(key=lambda x: x[0])
        # A candidate that cannot meet its deadline even alone at the full budget goes behind the feasible ones.
        # Serving it first under overload would make the others late too.
        feas = [c for c in cands if c[3] <= self._qmin or now + self._full_ms(c[3], c[4], d) / 1000.0 <= c[0]]
        if len(feas) < len(cands):
            ids = {id(c[2]) for c in feas}
            cands = feas + [c for c in cands if id(c[2]) not in ids]
            self.stats['infeasible'] += len(cands) - len(feas)

        # The limit of the step. A hit that arrives during this step must still start within its TTFT limit, so the
        # step may take at most that limit minus the step of a typical hit. With decode requests, it may also take at
        # most a decode-only step plus their smallest slack.
        h_est, h_lim = self._hit_est(d)
        cap_t = max(h_lim - h_est, h_est)   # at least one typical hit fits a step
        cap = min(cap_t, d + smin) if dec else cap_t

        def cost(R, attn):
            return d + _interp(self._rows, R - len(dec)) - _interp(self._rows, R_dec - len(dec)) + attn

        def plan_of(items, limit):
            plan, R, attn = [], R_dec, 0.0
            for dl, run, r, u, ctx in items:
                room = self._base - R
                if room <= 0:
                    break
                take = min(u, room)
                a = _interp(self._attn, take) * ctx / 1000.0
                if cost(R + take, attn + a) > limit:
                    # the largest chunk that fits, never below the smallest measured chunk
                    lo, hi = 0, take
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if cost(R + mid, attn + _interp(self._attn, mid) * ctx / 1000.0) <= limit:
                            lo = mid
                        else:
                            hi = mid - 1
                    take = lo
                    if take < min(u, self._qmin):
                        break
                    a = _interp(self._attn, take) * ctx / 1000.0
                plan.append((r, run, take))
                R += take
                attn += a
                if take < u:   # a partial chunk is the last item of the step
                    break
            return plan, R, cost(R, attn) - d

        plan, R, extra = plan_of(cands, cap)
        # Urgency: can the candidate with the earliest deadline still meet it in steps of at most cap_t, after waiting
        # (when it is not in this step) for the slack of the decode requests to admit its first step?
        dl0, run0, r0, u0, c0 = cands[0]
        alone, _, ex0 = plan_of([cands[0]], cap_t)
        per = alone[0][2] if alone else min(u0, self._base)
        wait = 0.0
        if not any(p[0] is r0 for p in plan) and dec:
            gain = self._tpot - d
            k = math.ceil(max(0.0, ex0 - smin) / gain) if gain > 0 else math.inf
            wait = k * d
        urgent = bool(feas) and now + (wait + math.ceil(u0 / per) * max(cap_t, d)) / 1000.0 > dl0
        # the earliest candidate at the smallest measured chunk, for a step that must carry prompt work
        smallest = lambda: plan_of([cands[0]], float('inf')) if u0 <= self._qmin else \
            ([(r0, run0, self._qmin)], self._qmin, cost(self._qmin, _interp(self._attn, self._qmin) * c0 / 1000.0) - d)
        if urgent:
            plan, R, extra = plan_of(cands, float('inf'))
            if not plan:   # the decode requests alone fill the token budget
                plan, R, extra = smallest()
            self.stats['urgent'] += 1
        elif not plan and dec:
            self.stats['decode_only'] += 1
            self._emit(1, len(dec), len(dec), 0, d, smin)
            return self._decode_only(*args, **kwargs)
        elif not plan:   # nothing fits the limit and nothing decodes
            plan, R, extra = smallest()
        self.stats['prompt'] += 1
        self.stats['prompt_requests'] += len(plan)
        self._emit(3 if urgent else 2, R, len(dec), len(plan), d + extra, smin)
        return self._prompt_step(plan, R, dec, pre_run, waiting, *args, **kwargs)

    def _full_ms(self, u, ctx, d):
        """Predicted time (ms) to compute u prompt tokens over ctx cached ones alone, in chunks of the full budget."""
        t, done = 0.0, 0
        while done < u:
            q = min(self._base, u - done)
            t += d + _interp(self._rows, q) + _interp(self._attn, q) * (ctx + done) / 1000.0
            done += q
        return t

    def _hit_est(self, d):
        """A typical hit (the median new tokens and context of the hits seen so far): its predicted step time (ms) and
        its TTFT limit (ms)."""
        if not self._hitseen:
            return d, self._floor * 1000.0
        v = list(self._hitseen.values())
        q = sorted(x[0] for x in v)[len(v) // 2]
        c = sorted(x[1] for x in v)[len(v) // 2]
        lim = max(self._floor, self._mult * (self._t0c[0] + self._t0(c + q) - self._t0(c))) * 1000.0
        return d + _interp(self._rows, q) + _interp(self._attn, q) * c / 1000.0, lim

    def _note(self, out):
        for nr in (out.scheduled_new_reqs or ()):
            self._cached0.setdefault(nr.req_id, nr.num_computed_tokens)
        self.stats['preempted'] += len(out.preempted_req_ids or ())
        return out

    def _run(self, *args, **kwargs):
        return self._note(super().schedule(*args, **kwargs))

    def _decode_only(self, *args, **kwargs):
        self.prefill_capacity_bound = False   # vLLM defers prefills only when it is not bound by capacity
        kwargs.pop('throttle_prefills', None)
        return self._note(super().schedule(throttle_prefills=True))

    def _prompt_step(self, plan, R, dec, pre_run, waiting, *args, **kwargs):
        planned = {id(r) for r, _, _ in plan}
        run_plan = [r for r, run, _ in plan if run]
        hidden = [r for r in pre_run if id(r) not in planned]
        others = [r for r in self.running if r not in dec and r not in pre_run]
        self.running = dec + others + run_plan
        wplan = [r for r, run, _ in plan if not run]
        if wplan:
            rest = [r for r in waiting if id(r) not in planned]
            self.waiting.clear()
            for r in wplan + rest:
                self.waiting.append(r)
        self.max_num_scheduled_tokens = min(self._base, R)
        # vLLM gives running requests their tokens before any waiting one, so a running prefill planned for a partial
        # chunk would take the whole budget and starve the hits planned beside it. For this step only, every request's
        # new tokens are capped at the largest partial chunk planned for a running request (vLLM's long-prefill
        # threshold).
        part = [take for r, run, take in plan if run and take < self._need(r)]
        sc = self.scheduler_config
        old_thr, old_ad = sc.long_prefill_token_threshold, self.adaptive_long_prefill_threshold
        if part and len(plan) > 1:
            sc.long_prefill_token_threshold = max(part)
            self.adaptive_long_prefill_threshold = False
        # The hidden prefills still hold slots of the model runner, so they count against the active requests.
        old_active = self.max_num_active_reqs
        self.max_num_active_reqs = max(0, old_active - len(hidden))
        try:
            out = super().schedule(*args, **kwargs)
        finally:
            self.max_num_active_reqs = old_active
            self.max_num_scheduled_tokens = self._base
            sc.long_prefill_token_threshold, self.adaptive_long_prefill_threshold = old_thr, old_ad
            self.running = self.running + hidden
        return self._note(out)
