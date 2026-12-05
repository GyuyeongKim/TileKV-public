#!/usr/bin/env python3
"""Times the linear layers of one step of a model in vLLM's CPU kernel for INT8 weights and activations, alone, against
the number of rows (tokens in the step).

    bench_linear.py MODEL_DIR [--rows 1,16,32] [--passes 15]

The layers are those that vLLM fuses per decoder layer: query, key and value projections; output projection; gate and
up projections; down projection. Their shapes come from the model's config, each layer has its own random INT8 weights,
and one pass runs all of them once (`_C.int8_scaled_mm_with_quant` on weights packed by `_C.convert_weight_packed`).
The LM head and attention are not included. scripts/calibrate.sh runs it pinned to the cores of the model with the
allocator and the OpenMP runtime of the server, and uses the time added by 16 and by 32 rows over one row.
Prints one JSON line per number of rows: the median, minimum and maximum pass time (ms) over PASSES timed passes after
two untimed ones.
"""
import json
import sys
import time

import torch
import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)


def arg(k, d):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


c = json.load(open(sys.argv[1] + '/config.json'))
if c.get('num_experts'):
    sys.exit('a mixture-of-experts model: its small-row times come from the rows probe (scripts/calibrate.sh)')
rows = [int(x) for x in arg('--rows', '1,16,32').split(',')]
passes, layers = int(arg('--passes', '15')), c['num_hidden_layers']
hidden, inter = c['hidden_size'], c['intermediate_size']
head = c.get('head_dim') or hidden // c['num_attention_heads']
q, kv = c['num_attention_heads'] * head, c['num_key_value_heads'] * head
shapes = [(q + 2 * kv, hidden), (hidden, q), (2 * inter, hidden), (hidden, inter)]   # (outputs, inputs)
g = torch.Generator().manual_seed(1)
W, total = [], 0
for _ in range(layers):
    for n, k in shapes:
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=g)
        W.append((torch.ops._C.convert_weight_packed(w), torch.rand(n, generator=g, dtype=torch.float32) * 0.01, k))
        total += n * k
        del w
print(json.dumps({'threads': torch.get_num_threads(), 'layers': layers, 'shapes': shapes,
                  'weights_gb': round(total / 1e9, 3)}), flush=True)
for m in rows:
    x = {k: torch.randn(m, k, dtype=torch.bfloat16, generator=g) for k in {k for _, k in shapes}}
    ts = []
    for p in range(passes + 2):
        t0 = time.perf_counter()
        for pw, s, k in W:
            torch.ops._C.int8_scaled_mm_with_quant(x[k], pw, s, None, torch.bfloat16, True)
        if p >= 2:
            ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    print(json.dumps({'rows': m, 'pass_ms_median': round(ts[len(ts) // 2], 3), 'pass_ms_min': round(ts[0], 3),
                      'pass_ms_max': round(ts[-1], 3), 'passes': passes}), flush=True)
