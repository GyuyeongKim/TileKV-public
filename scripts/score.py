#!/usr/bin/env python3
"""Scores the runs of scripts/run.sh: SLO attainment per run, and the goodput of each system.

    score.py [RESULTS] [--scale S]

A request meets the SLO when

    TTFT <= max(0.5 s, 3 x the unloaded prefill time of its uncached tokens)   and   TPOT <= 100 ms

TTFT is the time from sending the request to its first token, and TPOT is (end - first token) / (output tokens - 1).
The unloaded prefill time comes from the cost model of the CPU and model (tilekv/cost/CPU/MODEL.vllm.json, "t0").
The uncached tokens of a request are those of vLLM's run at the same load and seed, so that every system is held to
the same limit per request. A system without such a vLLM run is scored with its own cached tokens, and so is a
request that vLLM's run did not finish (a run cut at its drain cap). On the document workloads, a request that
arrived while the first request on its document was still being computed counts as uncached. Requests that failed
count as misses.

A run that ended at a drain cap holds requests that were cut: without a first token (status -1), after it (-3), or
never sent (-2). The attainment counts all of them as misses. The upper bound counts as met every cut request that
could still have met its SLO.

Goodput is the load at which the attainment falls below 90%, linear between the first load below 90% and the load
before it. It is empty when the lowest load is already below 90%, and "inf" when no load is.

Writes RESULTS/summary.csv (one line per run) and RESULTS/goodput.csv (one line per model, workload and system), and
prints both. --scale S multiplies both limits.
"""
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TTFT_FLOOR_S, TTFT_MULT, TPOT_MS, TARGET = 0.5, 3.0, 100.0, 0.9
REFERENCE = 'vllm'


def read_log(run):
    """Rows of requests.txt (session, turn, send, first, end, prompt, cached, completion, status) and the cap time."""
    rows, cap_at = [], None
    for l in open(os.path.join(run, 'requests.txt')):
        if l.startswith('# cap_at '):
            cap_at = float(l.split()[2])
        elif not l.startswith('#'):
            rows.append([float(x) for x in l.split()])
    return np.array(rows).reshape(-1, 9), cap_at


def cached_at_arrival(q, run):
    """Cached tokens (k) of each finished request. On a document workload, a hit that arrived while a miss on the same
    document was in flight gets 0: its prefix was not in the cache when it arrived."""
    L = q[:, 5] / 1e3
    C = np.minimum(np.clip(q[:, 6], 0, None) / 1e3, L)
    path = os.path.join(run, 'docs.txt')
    if os.path.exists(path):
        docs = [int(x) for x in open(path)]
        doc = np.array([docs[int(s)] if int(s) < len(docs) else -1 for s in q[:, 0]])
        miss = C / np.maximum(L, 1e-9) < 0.5
        for i in np.where(~miss)[0]:
            if (miss & (doc == doc[i]) & (q[:, 2] < q[i, 2]) & (q[:, 3] > q[i, 2])).any():
                C[i] = 0.0
    return C


def finished(rows):
    return rows[(rows[:, 8] == 200) & (rows[:, 3] >= 0)]


def score(run, meta, t0, reference, scale):
    c0, c1, c2 = t0
    T0 = lambda k: c0 + c1 * k + c2 * k * k
    limit = lambda L, C: np.maximum(TTFT_FLOOR_S, TTFT_MULT * (c0 + T0(L) - T0(C))) * scale
    rows, cap_at = read_log(run)
    q = finished(rows)
    L = q[:, 5] / 1e3
    C = cached_at_arrival(q, run)
    if reference is not None:
        C = np.array([min(reference.get((int(a), int(b)), c), l) for a, b, c, l in zip(q[:, 0], q[:, 1], C, L)])
    ttft = q[:, 3] - q[:, 2]
    tpot = (q[:, 4] - q[:, 3]) / np.maximum(1, q[:, 7] - 1) * 1e3
    met = int(np.sum((ttft <= limit(L, C)) & (tpot <= TPOT_MS * scale)))
    cut = rows[np.isin(rows[:, 8], (-1, -2, -3))]
    failed = len(rows) - len(q) - len(cut)
    total = max(1, len(rows))
    att = att_hi = met / total
    if len(cut):
        # A request without a first token has surely missed when it waited longer than the largest limit of the run.
        longest = max(float(rows[:, 5].max()) / 1e3, 1e-3)
        no_first = cut[:, 8] == -1
        sure = no_first & ((cap_at - cut[:, 2]) > float(limit(longest, 0.0))) if cap_at is not None \
            else np.zeros(len(cut), bool)
        c3 = cut[cut[:, 8] == -3]
        L3 = c3[:, 5] / 1e3
        C3 = np.minimum(np.clip(c3[:, 6], 0, None) / 1e3, L3)
        ttft_met = int(np.sum((c3[:, 3] - c3[:, 2]) <= limit(L3, C3)))   # the TPOT beyond the cut is unknown
        att_hi = (met + ttft_met + int((no_first & ~sure).sum()) + int((cut[:, 8] == -2).sum())) / total
    pct = lambda v, p: float(np.percentile(v, p)) if len(v) else float('nan')
    return dict(model=meta['model'], workload=meta['workload'], system=meta['system'], load=meta['rate'],
                seed=meta['seed'], requests=len(q), failed=failed, cut=len(cut),
                cached=float(q[:, 6].clip(0).sum() / max(1, q[:, 5].sum())), attainment=att, attainment_hi=att_hi,
                ttft_p50_s=pct(ttft, 50), ttft_p99_s=pct(ttft, 99), tpot_p50_ms=pct(tpot, 50), tpot_p99_ms=pct(tpot, 99),
                limit='own' if reference is None else REFERENCE, run=run)


def goodput(points):
    s = sorted(points)
    if not s or s[0][1] < TARGET:
        return None
    for i in range(1, len(s)):
        if s[i][1] < TARGET:
            (x0, y0), (x1, y1) = s[i - 1], s[i]
            return x0 + (y0 - TARGET) * (x1 - x0) / (y0 - y1)
    return float('inf')


def main():
    args = sys.argv[1:]
    scale = 1.0
    if '--scale' in args:
        i = args.index('--scale')
        scale = float(args[i + 1])
        del args[i:i + 2]
    root = args[0] if args else 'results'
    runs = []
    for d, _, files in os.walk(root):
        if 'run.json' in files and 'requests.txt' in files and 'done' in files:
            runs.append((d, json.load(open(os.path.join(d, 'run.json')))))
    if not runs:
        sys.exit(f'no finished runs under {root}')
    reference, t0 = {}, {}
    for d, m in runs:
        if m['system'] == REFERENCE:
            q = finished(read_log(d)[0])
            reference[(m['model'], m['workload'], m['rate'], m['seed'])] = \
                {(int(a), int(b)): c for a, b, c in zip(q[:, 0], q[:, 1], cached_at_arrival(q, d))}
        k = (m['cost_cpu'], m['model'])
        if k not in t0:
            t0[k] = json.load(open(os.path.join(HERE, '..', 'tilekv', 'cost', k[0], k[1] + '.vllm.json')))['t0']
    out = []
    for d, m in runs:
        ref = None if m['system'] == REFERENCE else reference.get((m['model'], m['workload'], m['rate'], m['seed']))
        out.append(score(d, m, t0[(m['cost_cpu'], m['model'])], ref, scale))
    out.sort(key=lambda r: (r['model'], r['workload'], r['system'], r['load'], r['seed']))
    keys = list(out[0])
    with open(os.path.join(root, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in out:
            w.writerow({k: f'{v:.4f}' if isinstance(v, float) else v for k, v in r.items()})
    print(f"{'model':20s} {'workload':14s} {'system':20s} {'load':>7s} {'requests':>8s} {'cached':>6s} {'attain':>7s} "
          f"{'TTFT p50':>9s} {'TPOT p50':>9s}")
    for r in out:
        print(f"{r['model']:20s} {r['workload']:14s} {r['system']:20s} {r['load']:7g} {r['requests']:8d} "
              f"{r['cached']:6.2f} {r['attainment'] * 100:6.1f}% {r['ttft_p50_s']:8.3f}s {r['tpot_p50_ms']:7.1f}ms")
    # a point is the mean over the seeds of a load
    curves = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in out:
        curves[(r['model'], r['workload'], r['system'])][r['load']].append(r['attainment'])
    with open(os.path.join(root, 'goodput.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'workload', 'system', 'goodput', 'loads'])
        print()
        for k, by_load in sorted(curves.items()):
            g = goodput([(load, sum(v) / len(v)) for load, v in by_load.items()])
            text = '' if g is None else ('inf' if g == float('inf') else f'{g:.4g}')
            w.writerow([*k, text, len(by_load)])
            print(f"{k[0]:20s} {k[1]:14s} {k[2]:20s} goodput at {TARGET:.0%}: {text or '-':>8s} ({len(by_load)} loads)")


if __name__ == '__main__':
    main()
