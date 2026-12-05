#!/usr/bin/env python3
"""Assembles the cost models of a model on a CPU from the measurements of scripts/calibrate.sh.

    calibrate.py DIR MODEL CPU_DESCRIPTION OUT_PREFIX     writes OUT_PREFIX.{vllm,bf16,int8}.json
    calibrate.py DIR MODEL --hit                          prints the new tokens of the hit request of the step runs

DIR holds the runs of one CPU (the OUT of scripts/run.sh). The cost model of a step is

    step = decode-only step + rows(new tokens) + sum over prompts of attn(new tokens) x context / 1000

and its parts come from these measurements (format of the files: tilekv/scheduler.py):

  t0        the TTFT of single requests of 1K tokens up to the longest documents (about 19K tokens), with prefix
            caching off, fitted as c0 + c1 L + c2 L^2. A first request that took more than twice what the others
            give at its length is a cold start and is left out.
  dec       a + b x (summed context / 1000), fitted on the decode-only steps of an agent run: with vLLM for the vllm
            and bf16 models, with engine-native KV for the int8 model
  rows      64 tokens and more: the intercept of the chunk-step fit (below) minus the decode-only step; 16 and 32
            tokens: the time that 16 and 32 rows add to the linear layers over one row (scripts/bench_linear.py)
  attn      64 tokens and more: the slope of the chunk-step fit. One 8K-token request is computed in chunks of U
            tokens (U = 64 to 2,048), and the time of a chunk is fitted as a(U) + b(U) x context / 1000. Only the
            chunks of that request are fitted: the steps of the warm-up prompts and of the hits are left out.
            At the new tokens of a hit request: the attention time of the hit steps in a profiled run, per 1,000
            tokens of context; for shared reads, times the ratio of the two kernels (scripts/bench_attention.py).
            At one token: the slope of the decode-only step.

The vllm model uses the chunk steps of vLLM's kernel, and the bf16 and int8 models those of shared-read hit attention
over 16-bit KV. The int8 model is the bf16 model with the decode-only step of engine-native KV.

For a mixture-of-experts model, the time that n decode requests add over one comes from the rows probe (decode-only
steps with n short requests). It gives the rows of up to 32 tokens and the table dec_rows, and the decode-only step is
fitted after taking it out.
"""
import bisect
import collections
import glob
import gzip
import json
import os
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from tilekv import steplog   # noqa: E402

BUDGETS = (64, 128, 256, 512, 2048)


def run_dir(root, model, name, system):
    """The finished run of a measurement; the newest one when it was repeated at another rate or seed."""
    d = [x for x in glob.glob(os.path.join(root, model, name, system, 'r*_s*'))
         if os.path.exists(os.path.join(x, 'done'))]
    if not d:
        sys.exit(f'no finished run {os.path.join(root, model, name, system)}')
    d.sort(key=lambda x: os.path.getmtime(os.path.join(x, 'done')))
    if len(d) > 1:
        print(f'{len(d)} runs of {name} with {system}: using {d[-1]}', file=sys.stderr)
    return d[-1]


def requests(run, want=None):
    """The rows of requests.txt, by send time: session, turn, send, first token and end times (s), prompt, cached and
    output tokens, status. Exits when a request failed, when the run does not have `want` requests, or when a request
    was sent before the one before it had finished: these measurements need one request at a time."""
    q = np.array([[float(x) for x in l.split()] for l in open(os.path.join(run, 'requests.txt'))
                  if not l.startswith('#')]).reshape(-1, 9)
    if not len(q) or (q[:, 8] != 200).any() or (q[:, 3] < 0).any() or (want is not None and len(q) != want):
        sys.exit(f'{run}: {len(q)} requests' + (f' of {want}' if want is not None else '')
                 + f', {int((q[:, 8] != 200).sum()) if len(q) else 0} failed')
    q = q[np.argsort(q[:, 2])]
    if (q[1:, 2] < q[:-1, 4]).any():
        sys.exit(f'{run}: a request was sent before the one before it had finished. This machine needs longer gaps: '
                 f'run scripts/calibrate.sh again with GAP_S above {float((q[:-1, 4] - q[:-1, 2]).max()):.0f}')
    return q


def steps(run):
    a = steplog.read(os.path.join(run, 'steps.bin'))
    return a, (a['t1'] - a['t0']) / 1e6


def unloaded_prefill(run):
    q = requests(run)
    L, t = q[:, 5] / 1e3, q[:, 3] - q[:, 2]
    if len(L) < 6:
        sys.exit(f'{run}: {len(L)} requests, the fit of the unloaded prefill time needs at least six')
    rest = np.polyval(np.polyfit(L[1:], t[1:], 2), L[0])
    if t[0] > 2 * rest:
        print(f't0: left out the first request as a cold start ({t[0]:.3f} s against {rest:.3f} s from the others)',
              file=sys.stderr)
        L, t = L[1:], t[1:]
    c2, c1, c0 = np.polyfit(L, t, 2)
    print(f't0: {len(L)} requests of {L.min():.1f}K to {L.max():.1f}K tokens', file=sys.stderr)
    return [round(float(c0), 4), round(float(c1), 4), round(float(c2), 5)]


def decode_law(run):
    """(a, b) of the decode-only steps: step = a + b x summed context / 1000."""
    a, ms = steps(run)
    m = (a['prompt_tokens'] == 0) & (a['decode'] > 0)
    b, c = np.polyfit(a['decode_context'][m] / 1e3, ms[m], 1)
    return float(c), float(b)


def request_chunks(run):
    """The steps of a step run that compute the measured request, and the steps of its hits. A step run sends one
    request cold and then three times again, after the warm-up prompts. The last four prompts that start in the step
    log are therefore the cold request and its three hits, and the prompt-only steps (prompt tokens, no decode request)
    from the start of the cold request to the start of the first hit are its chunks."""
    requests(run, 4)
    a, ms = steps(run)
    po = np.where((a['prompt_tokens'] > 0) & (a['decode'] == 0))[0]
    starts = po[a['prompts_new'][po] > 0]
    if len(starts) < 4 or (a['prompts_new'][starts[-4:]] != 1).any():
        sys.exit(f'{run}: the step log does not show the cold request and its three hits')
    chunks, hits = po[(po >= starts[-4]) & (po < starts[-3])], po[po >= starts[-3]]
    ctx, tok = a['prompt_context'][chunks], a['prompt_tokens'][chunks]
    if ctx[0] >= a['prompt_context'][hits[0]] or (ctx[1:] != ctx[:-1] + tok[:-1]).any():
        sys.exit(f'{run}: the chunks of the cold request do not follow one another in the step log')
    return a, ms, chunks, hits


def chunk_law(run):
    """(U, a, b) of the chunk steps of the measured request, without cold steps (more than ten times the median)."""
    a, ms, ch, _ = request_chunks(run)
    ch = ch[ms[ch] <= 10 * np.median(ms[ch])]
    if len(ch) < 2:
        sys.exit(f'{run}: {len(ch)} chunk steps, a fit needs two')
    b, a0 = np.polyfit(a['prompt_context'][ch] / 1e3, ms[ch], 1)
    return int(np.median(a['prompt_tokens'][ch])), float(a0), float(b)


def hit_tokens(run):
    """The prompt tokens of the last step of a hit. With a budget of 64 tokens, a hit of more new tokens than that
    takes two steps, and the second one is a chunk of fewer than 64 tokens over the whole document."""
    a, _, _, hits = request_chunks(run)
    return int(a['prompt_tokens'][hits[-1]])


def hit_attention_ms(run, tokens):
    """Median time of vLLM's attention operator in the steps of `tokens` prompt tokens and no decode request, from the
    torch profiler trace of a step run. vLLM marks each step as execute_context_<n>(<tokens>)_generation_<m>(<k>)."""
    path = sorted(glob.glob(os.path.join(run, 'profile', '*rank0.*.pt.trace.json.gz')))
    if not path:
        sys.exit(f'no profiler trace in {run}/profile')
    ev = [e for e in json.load(gzip.open(path[-1]))['traceEvents'] if e.get('ph') == 'X' and 'dur' in e]
    ops = sorted([e for e in ev if e['name'] == '_C::cpu_attention_with_kv_cache'], key=lambda e: e['ts'])
    starts = [e['ts'] for e in ops]
    times = []
    for s in ev:
        m = re.match(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)', s['name'])
        if m and int(m.group(2)) == tokens and int(m.group(4)) == 0:
            a, b = s['ts'], s['ts'] + s['dur']
            times.append(sum(e['dur'] for e in ops[bisect.bisect_left(starts, a):bisect.bisect_right(starts, b)]
                             if e['ts'] + e['dur'] <= b))
    if not times:
        sys.exit(f'no step with {tokens} prompt tokens in {path[-1]}')
    return round(statistics.median(times) / 1e3, 1)


def jsonl(path):
    return [json.loads(l) for l in open(path) if l.startswith('{')]


def rows_probe(run, least=20):
    """[[n, ms], ...]: the median decode-only step with n decode requests minus that with one."""
    a, ms = steps(run)
    out, base = [], None
    for n in sorted(set(a['decode'][(a['prompt_tokens'] == 0) & (a['decode'] > 0)].tolist())):
        m = (a['prompt_tokens'] == 0) & (a['decode'] == n)
        if m.sum() < least:
            continue
        med = float(np.median(ms[m]))
        base = med if n == 1 else base
        if base is None:
            sys.exit(f'{run}: no steps with one decode request')
        out.append([int(n), round(med - base, 2)])
    return out


def decode_law_with_rows(run, dec_rows):
    """(a, b) of the decode-only steps after the time of their number of requests is taken out (least squares)."""
    a, ms = steps(run)
    m = (a['prompt_tokens'] == 0) & (a['decode'] > 0) & (ms < 2000)
    y = ms[m] - np.interp(a['decode'][m].astype(float), [r[0] for r in dec_rows], [r[1] for r in dec_rows])
    (ca, cb), *_ = np.linalg.lstsq(np.vstack([np.ones(m.sum()), a['decode_context'][m] / 1e3]).T, y, rcond=None)
    return round(float(ca), 2), round(float(cb), 4)


def main():
    root, model = sys.argv[1], sys.argv[2]
    step_run = lambda u, system: run_dir(root, model, f'steps-u{u}', system)
    if sys.argv[3] == '--hit':
        print(hit_tokens(step_run(64, 'vllm')))
        return
    cpu, prefix = sys.argv[3], sys.argv[4]
    config = os.path.join(os.environ.get('MODEL_DIR', 'models'), model, 'config.json')
    moe = bool(json.load(open(config)).get('num_experts'))
    t0 = unloaded_prefill(run_dir(root, model, 't0', 'vllm'))
    dec_vllm = run_dir(root, model, 'agent', 'vllm')
    dec_int8 = run_dir(root, model, 'agent', 'tilekv-native-kv')
    da, db = decode_law(dec_vllm)
    hq = hit_tokens(step_run(64, 'vllm'))
    hit = hit_attention_ms(run_dir(root, model, 'steps-u64-profile', 'vllm'), hq)
    hit_context = 8.0   # the hit attends over the 8,000 tokens of the document
    ratio = jsonl(os.path.join(root, model, 'bench_attention.jsonl'))[-1]['shared_over_vllm']
    if moe:
        probe = rows_probe(run_dir(root, model, 'rows-probe', 'vllm'))
        low = [[1, 0.0]] + [r for r in probe if 1 < r[0] <= 32]
        dec_rows = low + [r for r in probe if r[0] > 32]
    else:
        by_rows = collections.defaultdict(list)
        for d in jsonl(os.path.join(root, model, 'bench_linear.jsonl')):
            if 'rows' in d:
                by_rows[d['rows']].append(d['pass_ms_median'])
        med = {k: statistics.median(v) for k, v in by_rows.items()}
        low = [[1, 0.0], [16, round(med[16] - med[1], 2)], [32, round(med[32] - med[1], 2)]]

    models = {}
    for kernel, system in (('vllm', 'vllm'), ('bf16', 'tilekv-shared-reads')):
        rows, attn = [], []
        for u in BUDGETS:
            n, a0, b = chunk_law(step_run(u, system))
            n = 2048 if n > 1024 else n   # the chunks of the largest budget are a little below it
            print(f'{kernel} U {n}: chunk step {a0:.1f} ms + {b:.2f} ms per 1k of context', file=sys.stderr)
            rows.append([n, round(a0 - da, 2)])
            attn.append([n, round(b, 3)])
        models[kernel] = dict(dec_a_ms=round(da, 2), dec_b_ms_per_1k=round(db, 4),
                              rows=sorted(low + [r for r in rows if r[0] >= 64]), attn=[a for a in attn if a[0] >= 64])
    if moe:
        ma, mb = decode_law_with_rows(dec_vllm, dec_rows)
        shift = round(models['vllm']['dec_a_ms'] - ma, 2)   # keeps the step of one decode request and a chunk unchanged
        for d in models.values():
            d['rows'] = [[x, round(y + shift, 2) if x >= 64 else y] for x, y in d['rows']]
            d['dec_a_ms'], d['dec_b_ms_per_1k'], d['dec_rows'] = ma, mb, dec_rows
    one = models['vllm']['dec_b_ms_per_1k']
    q = round(hit / hit_context, 3)
    for kernel, at_hit in (('vllm', q), ('bf16', round(q * ratio, 3))):
        table = dict(map(tuple, models[kernel]['attn']))
        table.update({1: one})
        if 1 < hq < 64:   # the hit's own point; a hit of 1 or of 64 tokens and more is covered by the other points
            table[hq] = at_hit
        models[kernel]['attn'] = [[x, table[x]] for x in sorted(table)]
    models['int8'] = dict(models['bf16'])
    if moe:
        models['int8']['dec_a_ms'], models['int8']['dec_b_ms_per_1k'] = decode_law_with_rows(dec_int8, dec_rows)
    else:
        a8, b8 = decode_law(dec_int8)
        models['int8']['dec_a_ms'], models['int8']['dec_b_ms_per_1k'] = round(a8, 2), round(b8, 3)
    keys = ['dec_a_ms', 'dec_b_ms_per_1k'] + (['dec_rows'] if moe else []) + ['rows', 'attn']
    for kernel, d in models.items():
        out = {'model': model, 'cpu': cpu, 'kernel': kernel, **{k: d[k] for k in keys}, 't0': t0, 'chunk_min': 64}
        with open(f'{prefix}.{kernel}.json', 'w') as f:
            json.dump(out, f, indent=1)
            f.write('\n')
        print(f"{prefix}.{kernel}.json: decode-only step {d['dec_a_ms']} + {d['dec_b_ms_per_1k']} ms per 1k, rows "
              f"{d['rows']}, attn {d['attn']}")


if __name__ == '__main__':
    main()
