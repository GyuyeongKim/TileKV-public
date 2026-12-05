#!/usr/bin/env python3
"""Peer server of the store of BlockStoreConnector (kv_connector.py): serves the block files of STORE over TCP.
Protocol, one request line per connection:
  HAS k1 k2 ...   -> "N\\n", N = how many of the keys, from the first, are stored
  MGET k1 k2 ...  -> per key: 8-byte little-endian length, then the file (sendfile); a missing key ends the reply
Janitor: every 10 s, if the store holds more than CAP GB, deletes the oldest block files (by mtime) not touched in the
last 120 s until it is under 90% of CAP (a block is read within a second of being reported, so a reported block is
not deleted before its load).
usage: kv_server.py [--store /dev/shm/pdkv] [--port 18300] [--cap 24]"""
import asyncio
import os
import socket
import struct
import sys
import time


def arg(k, d):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


STORE, PORT, CAP = arg('--store', '/dev/shm/pdkv'), int(arg('--port', 18300)), float(arg('--cap', 24)) * 1e9
os.makedirs(STORE, exist_ok=True)


async def handle(reader, writer):
    try:
        line = (await reader.readline()).decode().split()
        if not line:
            return
        cmd, keys = line[0], line[1:]
        if cmd == 'HAS':
            n = 0
            for k in keys:
                if not os.path.exists(os.path.join(STORE, k + '.kv')):
                    break
                n += 1
            writer.write(f'{n}\n'.encode())
            await writer.drain()
        elif cmd == 'MGET':
            sock = writer.get_extra_info('socket')
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 << 20)
            loop = asyncio.get_running_loop()
            for k in keys:
                p = os.path.join(STORE, k + '.kv')
                try:
                    f = open(p, 'rb')
                except OSError:
                    break
                with f:
                    n = os.fstat(f.fileno()).st_size
                    writer.write(struct.pack('<q', n))
                    await writer.drain()
                    await loop.sendfile(writer.transport, f, 0, n)
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def janitor():
    while True:
        await asyncio.sleep(10)
        try:
            fs = [(e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(STORE) if e.name.endswith('.kv')]
        except OSError:
            continue
        tot = sum(s for _, s, _ in fs)
        if tot <= CAP:
            continue
        now = time.time()
        for mt, s, p in sorted(fs):
            if tot <= 0.9 * CAP:
                break
            if now - mt < 120:
                continue
            try:
                os.remove(p)
                tot -= s
            except OSError:
                pass


async def main():
    srv = await asyncio.start_server(handle, '0.0.0.0', PORT, reuse_address=True)
    print(f'kvserve on :{PORT}, store {STORE}, cap {CAP / 1e9:.0f} GB', flush=True)
    asyncio.get_running_loop().create_task(janitor())
    async with srv:
        await srv.serve_forever()


asyncio.run(main())
