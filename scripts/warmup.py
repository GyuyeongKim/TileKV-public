#!/usr/bin/env python3
"""Untimed warm-up of a server before a measured run: three completions of 128 tokens on prompts of about 500, 1,000
and 1,500 words, one at a time. Prints the TTFT and TPOT of each.
usage: warmup.py SERVED_NAME PORT"""
import http.client
import json
import sys
import time

name, port = sys.argv[1], int(sys.argv[2])
SENTENCE = 'The committee met again on the following morning to review the remaining items of the report. '
for words in (500, 1000, 1500):
    prompt = SENTENCE * (words // len(SENTENCE.split()))
    body = json.dumps({'model': name, 'prompt': prompt, 'max_tokens': 128, 'min_tokens': 1, 'temperature': 0, 'seed': 42,
                       'stream': True})
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=1800)
    t0 = time.time()
    c.request('POST', '/v1/completions', body, {'Content-Type': 'application/json'})
    r = c.getresponse()
    if r.status != 200:
        sys.exit(f'status {r.status}: {r.read()[:300]!r}')
    ts = [time.time() for line in r if line.startswith(b'data: ') and not line.startswith(b'data: [DONE]')]
    if not ts:
        sys.exit('no tokens')
    print(f'{words} words: TTFT {ts[0] - t0:.3f} s, TPOT {(ts[-1] - ts[0]) / max(1, len(ts) - 1) * 1000:.1f} ms over '
          f'{len(ts)} chunks', flush=True)
