#!/usr/bin/env python3
"""Checks the scoring rules of scripts/score.py and the table lookup of the scheduler on small hand-made inputs.

    python tests/test_scoring.py        (or: pytest tests/test_scoring.py)

It needs numpy only.
"""
import ast
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import score   # noqa: E402

T0 = [0.03, 0.4, 0.02]   # unloaded prefill of L thousand tokens: 0.03 + 0.4 L + 0.02 L^2 seconds


def run_dir(root, rows, docs=None, cap_at=None):
    os.makedirs(root)
    with open(os.path.join(root, 'requests.txt'), 'w') as f:
        if cap_at is not None:
            f.write(f'# cap_at {cap_at:.6f} s\n')
        for r in rows:
            f.write(' '.join(str(x) for x in r) + '\n')
    if docs is not None:
        with open(os.path.join(root, 'docs.txt'), 'w') as f:
            f.write('\n'.join(str(d) for d in docs) + '\n')
    return root


def test_goodput():
    assert abs(score.goodput([(0.1, 1.0), (0.2, 0.95), (0.4, 0.85)]) - 0.3) < 1e-9   # halfway between 0.2 and 0.4
    assert score.goodput([(0.1, 0.8), (0.2, 0.5)]) is None
    assert score.goodput([(0.1, 0.95), (0.2, 0.92)]) == float('inf')


def test_attainment():
    meta = dict(model='m', workload='w', system='vllm', rate=1.0, seed=1)
    with tempfile.TemporaryDirectory() as d:
        # session turn send first end prompt cached completion status
        rows = [
            [0, 0, 0.0, 0.40, 1.21, 8000, 7900, 10, 200],    # a hit: TTFT 0.4 <= 0.5, TPOT 90 ms: met
            [1, 0, 1.0, 1.70, 2.00, 8000, 7900, 10, 200],    # TTFT 0.7 > 0.5: missed
            [2, 0, 2.0, 2.30, 4.30, 8000, 7900, 11, 200],    # TPOT 200 ms: missed
            [3, 0, 3.0, 10.0, 10.5, 8000, 0, 10, 200],       # a miss: limit 3 x (0.03 + 3.2 + 1.28) = 13.5 s: met
            [4, 0, 4.0, -1, 4.1, 0, -1, 0, 500],             # failed: missed
        ]
        r = score.score(run_dir(os.path.join(d, 'a'), rows), meta, T0, None, 1.0)
        assert (r['requests'], r['failed'], r['cut']) == (4, 1, 0)
        assert abs(r['attainment'] - 2 / 5) < 1e-9
        # with the cached tokens of a reference run, request 3 counts as a hit and misses its limit of 0.5 s
        ref = {(i, 0): 7.9 for i in range(4)}
        r = score.score(os.path.join(d, 'a'), dict(meta, system='x'), T0, ref, 1.0)
        assert abs(r['attainment'] - 1 / 5) < 1e-9
        # a hit that arrived while the first request on its document was in flight is held to the limit of a miss
        rows = [[0, 0, 0.0, 9.0, 9.81, 8000, 0, 10, 200], [1, 0, 5.0, 9.5, 10.31, 8000, 7900, 10, 200]]
        r = score.score(run_dir(os.path.join(d, 'b'), rows, docs=[7, 7]), meta, T0, None, 1.0)
        assert abs(r['attainment'] - 1.0) < 1e-9
        r = score.score(run_dir(os.path.join(d, 'c'), rows), meta, T0, None, 1.0)
        assert abs(r['attainment'] - 0.5) < 1e-9
        # a run cut by the drain cap: the lower bound counts every cut request as missed
        rows = [[0, 0, 0.0, 0.4, 1.21, 8000, 7900, 10, 200], [1, 0, 1.0, -1, 100.0, 8000, 0, 0, -1],
                [2, 0, 99.0, -1, 100.0, 8000, 0, 0, -1], [3, 0, 50.0, 50.3, 100.0, 8000, 7900, 5, -3]]
        r = score.score(run_dir(os.path.join(d, 'e'), rows, cap_at=100.0), meta, T0, None, 1.0)
        assert r['cut'] == 3 and abs(r['attainment'] - 1 / 4) < 1e-9
        assert abs(r['attainment_hi'] - 3 / 4) < 1e-9   # request 1 waited 99 s, more than any limit of the run


def test_interp():
    # the table lookup of tilekv/scheduler.py, read from its source so that the test needs no vLLM
    src = open(os.path.join(HERE, '..', 'tilekv', 'scheduler.py')).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == '_interp')
    ns = {'bisect': __import__('bisect')}
    exec(ast.get_source_segment(src, fn), ns)
    interp = ns['_interp']
    table = [[1, 0.0], [16, 2.0], [64, 26.0], [128, 50.0]]
    close = lambda a, b: abs(a - b) < 1e-9
    assert close(interp(table, 16), 2.0) and close(interp(table, 40), 14.0)
    assert close(interp(table, 256), 98.0)          # beyond the last point: the slope of the last two
    assert close(interp([[35, 7.0], [64, 12.8]], 7), 1.4)   # below the first point: through the origin


def test_cost_models():
    cost = os.path.join(HERE, '..', 'tilekv', 'cost')
    n = 0
    for d, _, files in os.walk(cost):
        for f in files:
            c = json.load(open(os.path.join(d, f)))
            assert c['kernel'] == f.split('.')[-2] and len(c['t0']) == 3 and c['chunk_min'] > 0
            for key in ('rows', 'attn'):
                xs = [p[0] for p in c[key]]
                assert xs == sorted(xs) and len(set(xs)) == len(xs), (f, key)
            n += 1
    assert n > 0


if __name__ == '__main__':
    test_goodput()
    test_attainment()
    test_interp()
    test_cost_models()
    print('ok')
