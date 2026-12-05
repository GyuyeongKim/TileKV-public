#!/usr/bin/env python3
"""Poisson arrivals of sessions for scripts/loadgen.c: exponential gaps at RATE sessions per second for DUR seconds
(numpy default_rng(SEED)), sessions taken in file order from FIRST, each once.
usage: arrivals.py RATE DUR SEED NSESSIONS OUT [FIRST=0]"""
import sys

import numpy as np

rate, dur, seed, nsess, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
first = int(sys.argv[6]) if len(sys.argv) > 6 else 0
rng = np.random.default_rng(seed)
t, i, lines = 0.0, first, []
while True:
    t += rng.exponential(1.0 / rate)
    if t >= dur or i >= nsess:
        break
    lines.append(f'{t:.6f} {i}')
    i += 1
with open(out, 'w') as f:
    f.write(f'# Poisson {rate:g} sessions/s over {dur:g} s, seed {seed}, sessions {first}..{i - 1}: {len(lines)} arrivals\n')
    f.write('\n'.join(lines) + '\n')
print(f'{len(lines)} arrivals, last at {lines[-1].split()[0] if lines else "-"} s')
