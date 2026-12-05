#!/usr/bin/env python3
"""Fits the step model of the SLOs-Serve baseline on this CPU from runs of vLLM.

    STEP_LOG=1 ./scripts/run.sh vllm loogle RATE          (and warm-8k, chat, agent, each at one load)
    python baselines/fit_slos_serve.py MODEL CPU_DESCRIPTION RUN_DIR [RUN_DIR ...] > baselines/slos_serve_models/CPU/MODEL.json

SLOs-Serve predicts the time of a step from its tokens alone, as the largest of a few lines k x tokens + b
(baselines/slos_serve.py). Two lines are fitted here over every step of the runs' step logs (steps.bin): a floor
(k = 0, b = the median time of the steps without prompt tokens) and one line, chosen on a grid (k in steps of 0.01 ms
per token, b in steps of 1 ms) to minimise the mean relative error of the larger of the two. The tokens of a step are
its prompt tokens plus its decode requests.

The model of the Xeon Gold 5512U was fitted on four runs with Qwen3-8B: LooGLE at 0.37 requests/s, warm 8K at
2.6 requests/s, chat at 0.8 sessions/s, and agent at 0.015 sessions/s.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from tilekv import steplog   # noqa: E402

if len(sys.argv) < 4:
    sys.exit(__doc__)
model, cpu, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
MS, TOK, PF = [], [], []
for d in runs:
    a = steplog.read(os.path.join(d, 'steps.bin'))
    ms = (a['t1'] - a['t0']) / 1e6
    pf, dec = a['prompt_tokens'].astype(float), a['decode'].astype(float)
    ok = (ms > 0) & ((pf > 0) | (dec > 0))
    MS.append(ms[ok])
    TOK.append((pf + dec)[ok])
    PF.append(pf[ok])
    print(f'{d}: {int(ok.sum())} steps', file=sys.stderr)
ms, tok, pf = np.concatenate(MS), np.concatenate(TOK), np.concatenate(PF)
if not (pf == 0).any():
    sys.exit('the runs have no step without prompt tokens')
floor = float(np.median(ms[pf == 0]))
best = None
B = np.arange(0.0, 400.0, 1.0)
for k in np.arange(0.0, 2.0001, 0.01):
    pred = np.maximum(floor, k * tok[:, None] + B[None, :])
    err = np.mean(np.abs(pred - ms[:, None]) / ms[:, None], axis=0)
    j = int(np.argmin(err))
    if best is None or err[j] < best[0]:
        best = (float(err[j]), float(k), float(B[j]))
err, k, b = best
print(f'mean relative error {err:.3f} over {len(ms)} steps', file=sys.stderr)
json.dump({'model': model, 'cpu': cpu, 'form': 'T = max_l (k1_l x tokens + b_l) in ms, fitted on step times of vLLM (tokens only)',
           'terms': [[0.0, round(floor, 2)], [round(k, 3), round(b, 2)]]}, sys.stdout, indent=1)
print()
