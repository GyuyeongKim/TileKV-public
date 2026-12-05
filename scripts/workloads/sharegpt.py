#!/usr/bin/env python3
"""ShareGPT conversations as chat sessions for scripts/loadgen.c.

From ShareGPT_V3_unfiltered_cleaned_split.json, in file order: a conversation is kept if it starts with a human turn
and alternates human / gpt with non-empty texts. Each (human, gpt) pair is one turn: the user text and max_tokens =
the token count of the recorded answer under the model's tokenizer (at least 1, at most OUTCAP). A session is cut
before the turn whose prompt (all earlier user texts and recorded answers plus this user text, counted in tokens, plus
PER_TURN tokens of chat template per message) would pass MAXCTX. Sessions left with fewer than MINTURNS turns are
dropped.
Output: the sessions file ("S <turns>", then "<max_tokens>\\t<JSON-escaped user text>" per turn) and, on stdout, the
counts and the distributions (turns per session, prompt tokens of the last turn, answer tokens).
usage: sharegpt.py SHAREGPT.json MODEL_DIR OUT.sessions [--maxctx 16384] [--outcap 1024] [--minturns 1] [--limit N]"""
import json
import sys

import numpy as np
from transformers import AutoTokenizer


def opt(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


src, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
MAXCTX, OUTCAP, MINTURNS, LIMIT = opt('--maxctx', 16384), opt('--outcap', 1024), opt('--minturns', 1), opt('--limit', 0)
PER_TURN = 8   # <|im_start|>role\n ... <|im_end|>\n around a message in Qwen's chat template: 5 tokens; 8 leaves room
tok = AutoTokenizer.from_pretrained(model)
data = json.load(open(src))
kept, turns_n, last_prompt, ans_tok, seen = [], [], [], [], 0
for conv in data:
    seen += 1
    m = conv.get('conversations', [])
    if len(m) < 2 or m[0].get('from') != 'human':
        continue
    turns, ctx, ok = [], 0, True
    for i in range(0, len(m) - 1, 2):
        u, a = m[i], m[i + 1]
        if u.get('from') != 'human' or a.get('from') != 'gpt' or not u.get('value', '').strip() or not a.get('value', '').strip():
            break
        ut = len(tok.encode(u['value'], add_special_tokens=False))
        at = len(tok.encode(a['value'], add_special_tokens=False))
        if ctx + ut + PER_TURN > MAXCTX:
            break
        mt = max(1, min(at, OUTCAP))
        turns.append((mt, u['value'], ctx + ut + PER_TURN))
        ctx += ut + mt + 2 * PER_TURN
    if len(turns) < MINTURNS:
        continue
    kept.append(turns)
    turns_n.append(len(turns))
    last_prompt.append(turns[-1][2])
    ans_tok.extend(t[0] for t in turns)
    if LIMIT and len(kept) >= LIMIT:
        break
with open(out, 'w', encoding='utf-8') as f:
    for turns in kept:
        f.write(f'S {len(turns)}\n')
        for mt, text, _ in turns:
            f.write(f'{mt}\t{json.dumps(text, ensure_ascii=False)[1:-1]}\n')


def dist(v):
    v = np.array(v)
    return f'mean {v.mean():.1f} p50 {np.percentile(v, 50):.0f} p90 {np.percentile(v, 90):.0f} p99 {np.percentile(v, 99):.0f} max {v.max()}'


print(f'{len(kept)} sessions of {seen} conversations read (maxctx {MAXCTX}, outcap {OUTCAP}, minturns {MINTURNS}); {sum(turns_n)} turns')
print('turns per session: ' + dist(turns_n))
print('prompt tokens at the last turn: ' + dist(last_prompt))
print('answer tokens per turn: ' + dist(ans_tok))
