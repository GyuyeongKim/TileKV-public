"""Baseline: the scheduler of SLOs-Serve, ported to vLLM's CPU backend.

S. Chen, Z. Jia, S. Khan, A. Krishnamurthy, P. B. Gibbons, "SLOs-Serve: Optimized Serving of Multi-SLO LLMs",
arXiv 2504.08784. What is ported, by section of the paper:

  3.1.1 Performance model. The time of a batch is max_l (k1_l x #Tokens + b_l), "parameters obtained by regression on
        profiled data". #Tokens is all tokens of the batch, with no term for the context. The model file holds the
        terms fitted on step times of vLLM on the same CPU.
  3.2.2 Batch formation (Algorithm 2). The latency of a batch is the tightest TPOT among the decode requests, and
        the batch is "the largest possible batch size that satisfies the decoding SLOs of all running requests": its
        token budget is Time2BS(TPOT) under the model. Every decode request gets its token in each batch, and the rest
        is the prefill budget, "allocate[d] ... by prioritizing requests with earlier prefill deadlines". With no
        decode request, no TPOT bounds the batch, and the budget is the token budget of the engine.
  3.2.1 / 4.1 Soft admission control. New requests are admitted only if every admitted request can still finish its
        prefill by its deadline at the rate of the prefill budget. Declined requests go to the best-effort tier, which
        uses the budget left after the admitted ones. The paper's dynamic program maximizes the number of admitted
        requests. With equal values and one prefill rate, this is the single-machine problem that the Moore-Hodgson
        rule solves exactly (deadline order; drop the largest admitted job whenever the newest one would be late).
        Running requests stay admitted.

Not ported, because they are outside this setting: speculative decoding (3.2.3), routing across replicas (4.2), and
preemption of best-effort requests by discarding KV (4.1; best-effort prompt work waits behind admitted work here).

The prefill demand of a request is its uncached prompt tokens, and its prefill deadline is the TTFT limit of the
evaluation (arrival + max(0.5 s, 3 x unloaded prefill time of the uncached part)), as for step formation.

Environment: SLOS_SERVE_MODEL (the fitted model: {"terms": [[k1, b], ...]}), and the settings of tilekv.scheduler, of
which TILEKV_COST_MODEL supplies only the unloaded prefill time for the deadlines.
Use: vllm serve ... --scheduler-cls slos_serve.SLOsServeScheduler with this directory on PYTHONPATH.
"""
import json
import os
import time

from tilekv.scheduler import StepFormationScheduler


class SLOsServeScheduler(StepFormationScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        m = json.load(open(os.environ['SLOS_SERVE_MODEL']))
        self._terms = [(float(k1), float(b)) for k1, b in m['terms']]
        self._adm = {}   # request id -> True (admitted) / False (declined: best-effort tier)

    def _T(self, tok):
        return max(k1 * tok + b for k1, b in self._terms)

    def _time2bs(self, t_ms):
        lo, hi = 0, self._base
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._T(mid) <= t_ms:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def schedule(self, *args, **kwargs):
        now = time.time()
        self.stats['steps'] += 1
        dec, pre_run = [], []
        for r in self.running:
            n = self._need(r)
            if n == 1 and not r.is_prefill_chunk:
                dec.append(r)
            elif n > 0:
                pre_run.append(r)
        live = {r.request_id for r in self.running}
        live.update(r.request_id for r in self.waiting)
        for rid in [x for x in self._adm if x not in live]:
            del self._adm[rid]
        waiting = list(self.waiting)
        if not (pre_run or waiting):
            self.stats['plain'] += 1
            return self._run(*args, **kwargs)

        if dec:
            t0 = self._tpot                   # Algorithm 2, line 1: the tightest TPOT among the decode requests
            B = max(1, self._time2bs(t0))     # the largest batch that the model says meets it
        else:
            # No request decodes, so the minimum of line 1 is over an empty set and no decode SLO bounds the batch.
            # The batch is the token budget of the engine, and its time under the model sets the prefill rate.
            B = self._base
            t0 = self._T(B)
        pbgt = max(0, B - len(dec))           # the token of each decode request first, the rest is prefill
        cands = []   # (prefill deadline, is_running, request, uncached tokens)
        for r in pre_run:
            u = r.num_prompt_tokens - r.num_computed_tokens
            if u > 0:
                cands.append((self._deadline(r, self._cached0.get(r.request_id, 0)), 1, r, u))
        for r in waiting:
            c = self._cached_now(r)
            cands.append((self._deadline(r, c), 0, r, max(1, r.num_tokens - c)))

        # soft admission control over the requests not yet decided (Moore-Hodgson at the rate of the prefill budget)
        new = [c for c in cands if c[2].request_id not in self._adm]
        if new:
            rate = pbgt / t0 if pbgt > 0 else 0.0   # prefill tokens per ms
            forced = [c for c in cands if self._adm.get(c[2].request_id)]
            acc, demand = [], 0.0
            for c in sorted(forced + new, key=lambda x: x[0]):
                acc.append(c)
                demand += c[3]
                if rate <= 0 or now + demand / rate / 1000.0 > c[0]:
                    drop = [x for x in acc if x[2].request_id not in self._adm]
                    if drop:
                        x = max(drop, key=lambda y: y[3])
                        acc.remove(x)
                        demand -= x[3]
            ids = {id(c[2]) for c in acc}
            for c in new:
                ok = id(c[2]) in ids
                self._adm[c[2].request_id] = ok
                if not ok:
                    self.stats['infeasible'] += 1
        adm = sorted([c for c in cands if self._adm.get(c[2].request_id)], key=lambda x: x[0])
        best = sorted([c for c in cands if not self._adm.get(c[2].request_id)], key=lambda x: x[2].arrival_time)

        plan, R = [], len(dec)
        room = pbgt
        for dl, run, r, u in adm + best:      # admitted by prefill deadline, then the best-effort tier on what is left
            if room <= 0:
                break
            take = min(u, room)
            plan.append((r, run, take))
            R += take
            room -= take
            if take < u:   # a partial chunk is the last item of the batch
                break
        if not plan:
            if dec:
                self.stats['decode_only'] += 1
                return self._decode_only(*args, **kwargs)
            dl, run, r, u = (adm + best)[0]
            plan, R = [(r, run, min(u, B))], min(u, B)
        self.stats['prompt'] += 1
        self.stats['prompt_requests'] += len(plan)
        self._emit(2, R, len(dec), len(plan), self._T(R), float('inf'))
        return self._prompt_step(plan, R, dec, pre_run, waiting, *args, **kwargs)
