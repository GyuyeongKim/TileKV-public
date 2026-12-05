#!/usr/bin/env python3
"""Prefill/decode proxy of the prefill/decode baseline, after vLLM's disaggregated-prefill proxy
(examples/online_serving/disaggregated_serving): every POST goes first to the prefill instance with max_tokens 1 (not
streamed), whose connector stores the KV of the prompt, then unchanged to the decode instance, whose connector loads
it. The response of the decode instance is relayed as it streams. The cached_tokens of the usage is replaced by that
of the prefill instance (its own prefix-cache hit, so hits and misses read as in one engine; the decode instance
counts loaded KV as cached). GET /health and /metrics are those of the decode instance.
usage: proxy.py --port 18100 --prefill http://127.0.0.1:18101 --decode http://127.0.0.1:18102"""
import json
import re
import sys

import aiohttp
from aiohttp import web


def arg(k, d):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


PORT, PF, DC = int(arg('--port', 18100)), arg('--prefill', 'http://127.0.0.1:18101'), arg('--decode', 'http://127.0.0.1:18102')
CACHED = re.compile(rb'"cached_tokens":\s*-?\d+')
session: aiohttp.ClientSession = None


async def on_start(app):
    global session
    session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None))


async def on_stop(app):
    await session.close()


def fwd_headers(req):
    return {k: v for k, v in req.headers.items() if k.lower() in ('content-type', 'x-request-id', 'authorization')}


async def handle_post(req: web.Request):
    raw = await req.read()
    body = json.loads(raw)
    pb = dict(body)
    pb['max_tokens'] = 1
    pb.pop('max_completion_tokens', None)
    pb['stream'] = False
    pb.pop('stream_options', None)
    h = fwd_headers(req)
    async with session.post(PF + req.path, json=pb, headers=h) as r:
        pj = await r.json(content_type=None)
        if r.status != 200:
            return web.json_response(pj, status=r.status)
    cached = ((pj.get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
    rep = f'"cached_tokens":{int(cached)}'.encode() if cached is not None else None
    async with session.post(DC + req.path, data=raw, headers=h) as r:
        if not body.get('stream'):
            data = await r.read()
            if rep:
                data = CACHED.sub(rep, data)
            return web.Response(body=data, status=r.status, content_type='application/json')
        resp = web.StreamResponse(status=r.status, headers={'Content-Type': r.headers.get('Content-Type', 'text/event-stream')})
        await resp.prepare(req)
        while True:
            line = await r.content.readline()
            if not line:
                break
            if rep and b'cached_tokens' in line:
                line = CACHED.sub(rep, line)
            await resp.write(line)
        await resp.write_eof()
        return resp


async def handle_get(req: web.Request):
    async with session.get(DC + req.path) as r:
        return web.Response(body=await r.read(), status=r.status, content_type=r.content_type)


app = web.Application(client_max_size=1 << 30)
app.on_startup.append(on_start)
app.on_cleanup.append(on_stop)
app.router.add_post('/{tail:.*}', handle_post)
app.router.add_get('/{tail:.*}', handle_get)
web.run_app(app, host='0.0.0.0', port=PORT, access_log=None, print=None)
