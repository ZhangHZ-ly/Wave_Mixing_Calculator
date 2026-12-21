"""
Multi-process server: python serve.py [--workers N] [--host HOST] [--port PORT] [--max-memory MB]

N worker processes (main:app on the ports after PORT) behind a dispatcher. Each client address
has a worker of its own (shared only when there are more addresses than workers), which holds its
saved expressions; while that is busy, its requests may also take idle workers that no address
owns, else they share its own worker (interleaved). Requests on a result (saving it, its
exponential form) go to the worker holding it. The workers share the bn_simp results in
cache/bn_simp.sqlite.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent
_SKIP_REQ = {'host', 'content-length', 'connection', 'accept-encoding'}
_SKIP_RESP = {'content-length', 'connection', 'transfer-encoding', 'content-encoding', 'keep-alive'}
_BY_RESULT = {'/api/variable/save', '/api/wave_mixing/assert/exp'}
_ALL = {'/api/variables/clear'}
_IDLE_OWNER = 3600  # seconds after which an address no longer owns its worker


class TooLarge(Exception):
    pass


class WorkerDied(Exception):
    pass


async def _body(request, limit: int) -> bytes:
    if int(request.headers.get('content-length') or 0) > limit:
        raise TooLarge
    chunks, size = [], 0
    async for c in request.stream():
        size += len(c)
        if size > limit:
            raise TooLarge
        chunks.append(c)
    return b''.join(chunks)


def _memory_job(limit_mb: int):
    """Windows job whose processes may commit at most limit_mb (0: no limit) and die with the dispatcher."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [('user_time', ctypes.c_int64), ('job_user_time', ctypes.c_int64), ('flags', wintypes.DWORD),
                    ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t), ('processes', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [('basic', Basic), ('io', ctypes.c_uint64 * 6), ('process_memory', ctypes.c_size_t),
                    ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]

    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x2000 | (0x100 if limit_mb else 0)  # kill on close | process memory
    info.process_memory = limit_mb << 20
    if not job or not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error(), 'job object not created')
    return lambda proc: k32.AssignProcessToJobObject(job, int(proc._handle))


class Workers:
    def __init__(self, n: int, port: int, cache: str, max_memory: int = 0):
        self.ports = [port + k for k in range(n)]
        self.cache = cache
        self.procs = [None] * n
        self.starting = [None] * n  # task of a restarted worker getting ready
        self.load = [0] * n
        self.home = {}  # client address -> worker
        self.seen = {}  # client address -> time of its last request
        self.http = None
        self.max_memory = max_memory
        self.assign = _memory_job(max_memory) if sys.platform == 'win32' else None

    def spawn(self, k: int):
        # single-threaded BLAS (the workers run in parallel), which commits ~0.1 GB instead of ~1 GB
        env = {'OPENBLAS_NUM_THREADS': '1', **os.environ,
               'PYTHONHASHSEED': '0', 'CALC_WORKER': str(k), 'CALC_CACHE': self.cache}
        limit = None
        if self.max_memory and self.assign is None:
            import resource
            b = self.max_memory << 20
            limit = lambda: resource.setrlimit(resource.RLIMIT_DATA, (b, b))
        self.procs[k] = subprocess.Popen(
            [sys.executable, '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1',
             '--port', str(self.ports[k]), '--log-level', 'warning'], cwd=ROOT, env=env, stdin=subprocess.PIPE,
            preexec_fn=limit)
        if self.assign is not None:
            self.assign(self.procs[k])

    async def ready(self, k: int):
        while True:
            if self.procs[k].poll() is not None:
                raise RuntimeError(f'worker {k} exited with code {self.procs[k].returncode}')
            try:
                await self.http.get(f'http://127.0.0.1:{self.ports[k]}/openapi.json')
                return
            except httpx.TransportError:
                await asyncio.sleep(0.3)

    def owners(self, now: float) -> list:
        """Number of addresses (seen within _IDLE_OWNER) owning each worker."""
        n = [0] * len(self.ports)
        for c, w in self.home.items():
            if now - self.seen.get(c, 0) < _IDLE_OWNER:
                n[w] += 1
        return n

    def pick(self, client: str) -> int:
        now = time.monotonic()
        owners = self.owners(now)
        h = self.home.get(client)
        if h is None or now - self.seen.get(client, 0) >= _IDLE_OWNER:
            h = self.home[client] = min(range(len(self.ports)), key=lambda k: (owners[k], self.load[k]))
            owners[h] += 1
        self.seen[client] = now
        if self.load[h] == 0:
            return h
        free = [k for k in range(len(self.ports)) if self.load[k] == 0 and owners[k] == 0]
        return free[0] if free else h

    def moved(self, client: str, k: int):
        """The client's saved expressions are now on worker k: k becomes its worker unless another address owns it."""
        now = time.monotonic()
        if self.home.get(client) != k and self.owners(now)[k] == 0:
            self.home[client] = k
        self.seen[client] = now

    def by_result(self, body: bytes):
        try:
            tag = json.loads(body).get('result_id', '').split('.', 1)
            k = int(tag[0]) if len(tag) == 2 else -1
        except (ValueError, AttributeError):
            return None
        return k if 0 <= k < len(self.ports) else None

    def respawn(self, k: int, proc):
        if self.procs[k] is proc:
            print(f'worker {k} exited; restarting', file=sys.stderr)
            self.spawn(k)
            self.starting[k] = asyncio.ensure_future(self.ready(k))

    async def send(self, k: int, request, body: bytes) -> httpx.Response:
        headers = {a: b for a, b in request.headers.items() if a not in _SKIP_REQ}
        url = f'http://127.0.0.1:{self.ports[k]}{request.url.path}'
        self.load[k] += 1
        try:
            for attempt in (0, 1):
                if self.starting[k] is not None:
                    await self.starting[k]
                proc = self.procs[k]
                try:
                    return await self.http.request(request.method, url, params=request.query_params,
                                                   content=body, headers=headers)
                except httpx.ConnectError:  # the worker had exited before
                    if attempt or proc.poll() is None:
                        raise
                    self.respawn(k, proc)
                except httpx.TransportError:  # it exited during the request (e.g. beyond the memory limit)
                    try:
                        await asyncio.to_thread(proc.wait, 5)
                    except subprocess.TimeoutExpired:
                        raise
                    self.respawn(k, proc)
                    raise WorkerDied
        finally:
            self.load[k] -= 1


def build_app(workers: Workers, max_body: int = 10 << 20) -> Starlette:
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
        try:
            body = await _body(request, max_body)
        except TooLarge:
            return JSONResponse({'detail': f'Request larger than {max_body >> 20} MB'}, status_code=413)
        path = request.url.path
        client = request.client.host if request.client else 'local'
        try:
            if path in _ALL:
                rs = await asyncio.gather(*(workers.send(k, request, body) for k in range(len(workers.ports))))
                r, k = rs[0], 0
            else:
                k = workers.by_result(body) if path in _BY_RESULT else None
                if k is None:
                    k = workers.pick(client)
                elif path == '/api/variable/save':
                    workers.moved(client, k)
                r = await workers.send(k, request, body)
        except WorkerDied:
            return JSONResponse({'detail': 'The calculation stopped its server process (most likely beyond the memory '
                                           'allowed for one process); the process has been restarted.'}, status_code=503)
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
    ap.add_argument('--max-memory', type=int, default=1024,
                    help='memory a worker may commit, in MB (0: no limit); a calculation beyond it fails')
    ap.add_argument('--max-body', type=int, default=10, help='largest request accepted, in MB')
    a = ap.parse_args()
    w = Workers(a.workers, a.worker_port or a.port + 1, a.cache, a.max_memory)
    uvicorn.run(build_app(w, a.max_body << 20), host=a.host, port=a.port, log_level='warning')
