#!/usr/bin/env python3
"""Sends two questions on one long document to an OpenAI-compatible server, one after the other, and prints the TTFT
and the cached prompt tokens of each. The second request shares the document with the first.
usage: two_requests.py SERVED_NAME PORT"""
import http.client
import json
import sys
import time

name, port = sys.argv[1], int(sys.argv[2])
facts = [f'Shelf {i} of the archive holds the records of the year {1500 + i}, bound in volume {7 * i % 97}.' for i in range(400)]
document = ' '.join(facts)
for question in ('Which year do the records on shelf 123 belong to?', 'Which volume holds the records of shelf 321?'):
    body = json.dumps({'model': name, 'max_tokens': 32, 'temperature': 0, 'stream': True,
                       'stream_options': {'include_usage': True},
                       'messages': [{'role': 'user', 'content': f'{document}\n\nQuestion: {question}'}]})
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=1800)
    t0, first, text, usage = time.time(), None, '', {}
    c.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    r = c.getresponse()
    if r.status != 200:
        sys.exit(f'status {r.status}: {r.read()[:300]!r}')
    for line in r:
        if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'):
            continue
        event = json.loads(line[6:])
        usage = event.get('usage') or usage
        delta = ''.join(ch.get('delta', {}).get('content') or '' for ch in event.get('choices') or ())
        if delta and first is None:
            first = time.time() - t0
        text += delta
    if first is None:
        sys.exit('the server sent no token')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
    print(f'{question}\n  TTFT {first:.2f} s, {usage.get("prompt_tokens")} prompt tokens, {cached} from the cache: '
          f'{" ".join(text.split())}')
