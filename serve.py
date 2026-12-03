"""
Multi-process server: python serve.py [--workers N] [--host HOST] [--port PORT]

N worker processes (main:app on the ports after PORT) behind a dispatcher. A request goes to the
worker of its client (which holds the client's saved expressions) when that is idle, else to an
idle worker; only when all are busy do calculations share a worker (interleaved). Requests on a
result (saving it, its exponential form) go to the worker holding it. The workers share the
bn_simp results in cache/bn_simp.sqlite.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import Route

ROOT = Path(__file__).parent
_SKIP_REQ = {'host', 'content-length', 'connection', 'accept-encoding'}
_SKIP_RESP = {'content-length', 'connection', 'transfer-encoding', 'content-encoding', 'keep-alive'}
_BY_RESULT = {'/api/variable/save', '/api/wave_mixing/assert/exp'}
_ALL = {'/api/variables/clear'}


class Workers:
    def __init__(self, n: int, port: int, cache: str):
        self.ports = [port + k for k in range(n)]
        self.cache = cache
        self.procs = [None] * n
        self.load = [0] * n
        self.home = {}  # client id -> worker
        self.http = None

    def spawn(self, k: int):
        # single-threaded BLAS (the workers run in parallel), which commits ~0.1 GB instead of ~1 GB
        env = {'OPENBLAS_NUM_THREADS': '1', **os.environ,
               'PYTHONHASHSEED': '0', 'CALC_WORKER': str(k), 'CALC_CACHE': self.cache}
        self.procs[k] = subprocess.Popen(
            [sys.executable, '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1',
             '--port', str(self.ports[k]), '--log-level', 'warning'], cwd=ROOT, env=env, stdin=subprocess.PIPE)

    async def ready(self, k: int):
        while True:
            if self.procs[k].poll() is not None:
                raise RuntimeError(f'worker {k} exited with code {self.procs[k].returncode}')
            try:
                await self.http.get(f'http://127.0.0.1:{self.ports[k]}/openapi.json')
                return
            except httpx.TransportError:
                await asyncio.sleep(0.3)

    def pick(self, client: str) -> int:
        n = len(self.ports)
        h = self.home.get(client)
        if h is None:
            clients = [0] * n
            for w in self.home.values():
                clients[w] += 1
            h = self.home[client] = min(range(n), key=lambda k: (self.load[k], clients[k]))
        if self.load[h] == 0:
            return h
        return min(range(n), key=lambda k: (self.load[k], k != h))

    def by_result(self, body: bytes):
        try:
            tag = json.loads(body).get('result_id', '').split('.', 1)
            k = int(tag[0]) if len(tag) == 2 else -1
        except (ValueError, AttributeError):
            return None
        return k if 0 <= k < len(self.ports) else None

    async def send(self, k: int, request, body: bytes) -> httpx.Response:
        headers = {a: b for a, b in request.headers.items() if a not in _SKIP_REQ}
        url = f'http://127.0.0.1:{self.ports[k]}{request.url.path}'
        self.load[k] += 1
        try:
            for attempt in (0, 1):
                try:
                    return await self.http.request(request.method, url, params=request.query_params,
                                                   content=body, headers=headers)
                except httpx.TransportError:
                    if attempt or self.procs[k].poll() is None:
                        raise
                    print(f'worker {k} exited; restarting', file=sys.stderr)
                    self.spawn(k)
                    await self.ready(k)
        finally:
            self.load[k] -= 1


def build_app(workers: Workers) -> Starlette:
    @asynccontextmanager
    async def lifespan(app):
        workers.http = httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=None))
        for k in range(len(workers.ports)):
            workers.spawn(k)
        await asyncio.gather(*(workers.ready(k) for k in range(len(workers.ports))))
        print(f'{len(workers.ports)} workers ready', file=sys.stderr)
        try:
            yield
        finally:
            for p in workers.procs:
                p.terminate()
            await workers.http.aclose()

    async def proxy(request):
        body = await request.body()
        path = request.url.path
        client = request.headers.get('x-client-id', 'local')
        if path in _ALL:
            rs = await asyncio.gather(*(workers.send(k, request, body) for k in range(len(workers.ports))))
            r, k = rs[0], 0
        else:
            k = workers.by_result(body) if path in _BY_RESULT else None
            if k is None:
                k = workers.pick(client)
            elif path == '/api/variable/save':
                workers.home[client] = k  # where the saved expression is now held
            r = await workers.send(k, request, body)
        headers = {a: b for a, b in r.headers.items() if a not in _SKIP_RESP}
        headers['x-calc-worker'] = str(k)
        return Response(r.content, status_code=r.status_code, headers=headers)

    return Starlette(routes=[Route('/{path:path}', proxy, methods=['GET', 'POST', 'PUT', 'DELETE', 'HEAD'])],
                     lifespan=lifespan)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Multi-process calculator server')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help='worker processes (default: half the logical CPUs)')
    ap.add_argument('--host', default='127.0.0.1', help='0.0.0.0 to serve the local network')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--worker-port', type=int, default=None, help='port of the first worker (default: PORT + 1)')
    ap.add_argument('--cache', default=str(ROOT / 'cache' / 'bn_simp.sqlite'))
    a = ap.parse_args()
    w = Workers(a.workers, a.worker_port or a.port + 1, a.cache)
    uvicorn.run(build_app(w), host=a.host, port=a.port, log_level='warning')
