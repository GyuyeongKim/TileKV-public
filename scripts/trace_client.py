#!/usr/bin/env python3
"""Open-loop replay of token-id requests (OUT.req / OUT.arr of scripts/workloads/mooncake.py) against an
OpenAI-compatible /v1/completions endpoint, the token-prompt counterpart of scripts/loadgen.c.

Each request is sent at its arrival time (CLOCK_MONOTONIC from the start of the client) with
  {"model", "prompt": [token ids], "max_tokens", "temperature": 0, "seed": 42, "ignore_eos": true, "stream": true,
   "stream_options": {"include_usage": true, "continuous_usage_stats": true}}
The time of the first token is the first streamed chunk that carries text or raises completion_tokens. Prompt, cached
(usage.prompt_tokens_details.cached_tokens, -1 if absent) and completion tokens come from the last usage seen.
Log: the format of scripts/loadgen.c, one line per request with session = request index and turn 0:
"session turn send first end prompt_tokens cached_tokens completion_tokens status" (times in s from t0; first = -1 if
no token arrived; status = HTTP status, 0 on a connection error).
--drain-cap C: C s after the last arrival every open request is cancelled (the connection closes and the server
aborts it) and logged with status -1 (no first token) or -3 (cut after the first token).
usage: trace_client.py --requests F.req --arrivals F.arr --log OUT --served-model NAME [--port 18100] [--host 127.0.0.1]
       [--drain-cap C]"""
import asyncio
import json
import sys
import time

import aiohttp


def arg(k, d=None):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


reqf, arrf, logf, served = arg('--requests'), arg('--arrivals'), arg('--log'), arg('--served-model')
url = f"http://{arg('--host', '127.0.0.1')}:{arg('--port', '18100')}/v1/completions"
if not (reqf and arrf and logf and served):
    sys.exit(__doc__)
reqs = []
for line in open(reqf):
    mt, ids = line.rstrip('\n').split('\t')
    reqs.append((int(mt), ids))
arrs = []
for line in open(arrf):
    if line.startswith('#') or not line.strip():
        continue
    t, i = line.split()
    arrs.append((float(t), int(i)))
t0 = time.monotonic_ns()
log = open(logf, 'w', buffering=1)
log.write(f'# t0_ns {t0} (CLOCK_MONOTONIC); session turn send first end prompt_tokens cached_tokens completion_tokens status\n')
drain_cap = float(arg('--drain-cap', '-1'))
if drain_cap >= 0:
    log.write(f'# drain_cap {drain_cap:.3f} s after the last arrival; status -1 no first token by the cap, -2 not sent, -3 censored\n')
now = lambda: (time.monotonic_ns() - t0) / 1e9


async def one(sess, idx):
    mt, ids = reqs[idx]
    body = ('{"model":' + json.dumps(served) + ',"prompt":[' + ids + '],"max_tokens":' + str(mt) +
            ',"temperature":0,"seed":42,"ignore_eos":true,"stream":true,'
            '"stream_options":{"include_usage":true,"continuous_usage_stats":true}}')
    ts, tf, status, pt, ct, comp = now(), -1.0, 0, -1, -1, 0
    try:
        async with sess.post(url, data=body, headers={'Content-Type': 'application/json',
                                                      'X-Request-Id': f'trace{idx}'}) as resp:
            status = resp.status
            buf = b''
            async for chunk in resp.content.iter_any():
                buf += chunk
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    line = line.strip()
                    if not line.startswith(b'data:'):
                        continue
                    d = line[5:].strip()
                    if d == b'[DONE]':
                        continue
                    try:
                        j = json.loads(d)
                    except ValueError:
                        continue
                    u = j.get('usage')
                    got = any((c.get('text') or '') for c in j.get('choices') or ())
                    if u:
                        pt = u.get('prompt_tokens', pt)
                        n = u.get('completion_tokens') or 0
                        got = got or n > comp
                        comp = max(comp, n)
                        det = u.get('prompt_tokens_details') or {}
                        if det.get('cached_tokens') is not None:
                            ct = det['cached_tokens']
                    if got and tf < 0:
                        tf = now()
    except asyncio.CancelledError:   # the drain cap
        log.write(f'{idx} 0 {ts:.6f} {tf:.6f} {now():.6f} {pt} {ct} {comp} {-1 if tf < 0 else -3}\n')
        return
    except Exception as e:   # connection error: status 0
        print(f'request {idx}: {e!r}', file=sys.stderr)
    log.write(f'{idx} 0 {ts:.6f} {tf:.6f} {now():.6f} {pt} {ct} {comp} {status}\n')


async def main():
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as sess:
        tasks = []
        for at, idx in arrs:
            d = at - now()
            if d > 0:
                await asyncio.sleep(d)
            tasks.append(asyncio.create_task(one(sess, idx)))
        if drain_cap < 0:
            await asyncio.gather(*tasks)
            return
        cap_at = now() + drain_cap   # the last arrival was dispatched just now
        log.write(f'# cap_at {cap_at:.6f} s\n')
        done, pending = await asyncio.wait(tasks, timeout=drain_cap)
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


asyncio.run(main())
log.close()
print(f'{len(arrs)} requests sent, {now():.1f} s')
