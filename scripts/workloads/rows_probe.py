"""Requests that put N requests in decode together, for N in a list, so that the step log of the server gives the
time of a decode-only step against the number of decode requests at short context. In a dense model that time hardly
depends on N, because the weights are read once per step. In a mixture-of-experts model each token activates its own
experts, so the experts read per step, and the step time, grow with N until every expert is read.
Group N: N requests sent at the same instant, each with its own random prompt of PROMPT tokens (ids drawn from the
ordinary vocabulary below tokenizer.vocab_size, no special ids; a distinct seed per request, so no prefix is shared)
and max_tokens = OUT, so the N requests decode together for about OUT steps. Groups are GAP s apart, long enough for
the previous group to finish. Output: OUT_PREFIX.req ('max_tokens<TAB>ids') and OUT_PREFIX.arr ('<t_s> <index>'), the
formats of scripts/trace_client.py.
usage: rows_probe.py TOKENIZER_DIR OUT_PREFIX [--n 1,2,4,8,16,32,64] [--prompt 32] [--out 160] [--gap 90] [--seed 7]"""
import sys

import numpy as np
from transformers import AutoTokenizer


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


tok_dir, out = sys.argv[1], sys.argv[2]
ns = [int(x) for x in arg('--n', '1,2,4,8,16,32,64').split(',')]
plen, olen, gap, seed = int(arg('--prompt', '32')), int(arg('--out', '160')), float(arg('--gap', '90')), int(arg('--seed', '7'))
tok = AutoTokenizer.from_pretrained(tok_dir)
special = set(tok.all_special_ids)
vocab = np.array([t for t in range(tok.vocab_size) if t not in special], dtype=np.int64)
idx = 0
with open(out + '.req', 'w') as fr, open(out + '.arr', 'w') as fa:
    fa.write(f'# rows probe: groups {ns}, prompt {plen} tokens, max_tokens {olen}, gap {gap:g} s, seed {seed}\n')
    for g, n in enumerate(ns):
        t = 5.0 + g * gap
        for j in range(n):
            ids = vocab[np.random.default_rng(seed * (1 << 20) + idx).integers(0, len(vocab), plen)]
            fr.write(f"{olen}\t{','.join(map(str, ids.tolist()))}\n")
            fa.write(f'{t:.6f} {idx}\n')
            idx += 1
print(f'{idx} requests in {len(ns)} groups, last group at {5.0 + (len(ns) - 1) * gap:g} s')
