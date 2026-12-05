#!/usr/bin/env python3
"""LooGLE long-document question answering as single-turn sessions for scripts/loadgen.c.

From shortdep_qa.jsonl (the Wikipedia portion of LooGLE: 105 documents, 1,951 questions): the first NDOCS documents in
file order. Each question becomes one request whose user text is an instruction + the document cut at DOCTOK tokens of
the model's tokenizer (0: whole) + "\\n\\nQuestion: " + the question, so every request on a document starts with the
same tokens. max_tokens is the token count of the recorded answer, at least 8 and at most OUTCAP. Requests are
shuffled (random.Random(SEED)), and the sessions file is in that order.
Output: the sessions file ("S 1" then "<max_tokens>\\t<JSON-escaped text>"); OUT + ".docs" (one line per request: the
index of its document); OUT + ".warm" (one session per document: its first question with max_tokens 1, in document
order) and OUT + ".warm_arr" (all at 0 s), which store every document in the cache before a measured run; and counts
on stdout.
usage: loogle.py SHORTDEP_QA.jsonl MODEL_DIR OUT.sessions NDOCS DOCTOK [--outcap 128] [--seed 1]"""
import json
import random
import sys

import numpy as np
from transformers import AutoTokenizer

src, model, out, ndocs, doctok = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
outcap = int(sys.argv[sys.argv.index('--outcap') + 1]) if '--outcap' in sys.argv else 128
seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 1
INSTR = 'Answer the question using the document below.\n\n'
tok = AutoTokenizer.from_pretrained(model)
rows = [json.loads(x) for x in open(src)]
order, docs = [], {}
for r in rows:
    if r['doc_id'] not in docs:
        if len(docs) >= ndocs:
            continue
        ids = tok.encode(r['context'], add_special_tokens=False)
        text = r['context'] if doctok == 0 or len(ids) <= doctok else tok.decode(ids[:doctok])
        docs[r['doc_id']] = (len(docs), text, min(len(ids), doctok) if doctok else len(ids), len(ids))
        order.append(r['doc_id'])
reqs = []
for r in rows:
    if r['doc_id'] in docs:
        d = docs[r['doc_id']]
        mt = max(8, min(outcap, len(tok.encode(r['answer'], add_special_tokens=False))))
        reqs.append((d[0], mt, INSTR + d[1] + '\n\nQuestion: ' + r['question']))
random.Random(seed).shuffle(reqs)
with open(out, 'w', encoding='utf-8') as f, open(out + '.docs', 'w') as g:
    for di, mt, text in reqs:
        f.write(f'S 1\n{mt}\t{json.dumps(text, ensure_ascii=False)[1:-1]}\n')
        g.write(f'{di}\n')
first_q = {}
for r in rows:
    if r['doc_id'] in docs and r['doc_id'] not in first_q:
        first_q[r['doc_id']] = r['question']
with open(out + '.warm', 'w', encoding='utf-8') as f, open(out + '.warm_arr', 'w') as g:
    g.write(f'# warm: one request per document, all at 0 s\n')
    for i, k in enumerate(order):
        text = INSTR + docs[k][1] + '\n\nQuestion: ' + first_q[k]
        f.write(f'S 1\n1\t{json.dumps(text, ensure_ascii=False)[1:-1]}\n')
        g.write(f'0 {i}\n')
dl = np.array([docs[k][2] for k in order])
full = np.array([docs[k][3] for k in order])
per = np.bincount([r[0] for r in reqs])
print(f'{len(docs)} documents, {len(reqs)} requests (seed {seed}); document tokens as sent: mean {dl.mean():.0f} min {dl.min()} max {dl.max()} '
      f'(whole documents: mean {full.mean():.0f} max {full.max()}); questions per document: mean {per.mean():.1f} min {per.min()} max {per.max()}; '
      f'answer cap {outcap}; all documents together {dl.sum()} tokens')
