"""
Store of bn_simp results shared by the processes of the server and kept across restarts (see
cas_qwm.pattern_perturb.set_simp_store): SQLite keyed by the structural hash of the expression,
which agrees between processes started with the same PYTHONHASHSEED. It is emptied when cas_qwm,
SymPy or Python change.
"""
from __future__ import annotations
import hashlib
import os
import pickle
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

import cas_qwm
import sympy
from sympy.core.symbol import Dummy
from cas_qwm.jacobi import EllipticTail

__all__ = ['SimpStore', 'fingerprint']

_CAS_QWM = Path(cas_qwm.__file__).resolve().parent


def fingerprint() -> str:
    """Hash of what the stored results depend on: the cas_qwm sources, SymPy, Python and the hash seed."""
    h = hashlib.sha1(f'{sympy.__version__} {sys.version_info[:2]} {os.environ.get("PYTHONHASHSEED")}'.encode())
    for p in sorted(_CAS_QWM.rglob('*.py')):
        h.update(p.relative_to(_CAS_QWM).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class SimpStore:
    """
    get / put of bn_simp results in the SQLite file `path`. Expressions with Dummies other than
    `dummies` (those of fixed index, the same in every process) are not shared. New results are
    written in batches (see flush); beyond `cap` entries or `max_bytes` of entries the least recently
    used are dropped, and the file gives the freed space back.
    """

    def __init__(self, path, dummies: Iterable[Dummy] = (), cap: int = 50000, max_bytes: int = 256 << 20,
                 batch: int = 64):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fixed = frozenset(dummies)
        self._cap, self._max_bytes, self._batch = cap, max_bytes, batch
        self._lock = threading.Lock()
        self._new, self._used = {}, set()
        self._last, self._added, self._added_bytes = time.monotonic(), 0, 0
        self._db = db = sqlite3.connect(str(path), timeout=60, check_same_thread=False, isolation_level=None)
        fp = fingerprint()
        for attempt in range(100):
            try:
                self._setup(fp)
                break
            except sqlite3.OperationalError:  # processes opening a new file at once
                if db.in_transaction:
                    db.execute('ROLLBACK')
                if attempt == 99:
                    raise
                time.sleep(0.1)
        self.hits = self.misses = 0

    def _setup(self, fp: str):
        db = self._db
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=NORMAL')
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS simp (h INTEGER PRIMARY KEY, k BLOB, v BLOB, used REAL)')
        db.execute('CREATE INDEX IF NOT EXISTS simp_used ON simp (used)')
        db.execute('CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT)')
        row = db.execute("SELECT value FROM meta WHERE name = 'fingerprint'").fetchone()
        emptied = row is None or row[0] != fp
        if emptied:
            db.execute('DELETE FROM simp')
            db.execute("INSERT OR REPLACE INTO meta VALUES ('fingerprint', ?)", (fp,))
        db.execute('COMMIT')
        # files of before the incremental vacuum get it (and a file emptied gives its space back)
        if emptied or db.execute('PRAGMA auto_vacuum').fetchone()[0] != 2:
            db.execute('PRAGMA auto_vacuum=INCREMENTAL')
            db.execute('VACUUM')

    def _shared(self, expr) -> bool:
        # EllipticTail IDs refer to a process-local coefficient registry.
        return not expr.has(EllipticTail) and all(d in self._fixed for d in expr.atoms(Dummy))

    def get(self, expr):
        if not self._shared(expr):
            return None
        h = hash(expr)
        res = None
        try:
            with self._lock:
                row = self._db.execute('SELECT k, v FROM simp WHERE h = ?', (h,)).fetchone()
        except sqlite3.Error:
            row = None
        if row is not None:
            try:
                if pickle.loads(row[0]) == expr:
                    res = pickle.loads(row[1])
            except Exception:
                pass
        with self._lock:
            if res is None:
                self.misses += 1
            else:
                self.hits += 1
                self._used.add(h)
        return res

    def put(self, expr, res):
        if not (self._shared(expr) and self._shared(res)):
            return
        item = (pickle.dumps(expr, pickle.HIGHEST_PROTOCOL), pickle.dumps(res, pickle.HIGHEST_PROTOCOL))
        with self._lock:
            self._new[hash(expr)] = item
            due = len(self._new) >= self._batch or time.monotonic() - self._last > 5
        if due:
            self.flush()

    def flush(self):
        """Writes the new results (and the use times of the hits) to the file."""
        with self._lock:
            new, used = self._new, self._used
            self._new, self._used = {}, set()
            self._last = time.monotonic()
            if not (new or used):
                return
            now = time.time()
            db = self._db
            trimmed = False
            db.execute('BEGIN IMMEDIATE')
            try:
                db.executemany('INSERT OR REPLACE INTO simp VALUES (?, ?, ?, ?)',
                               [(h, k, v, now) for h, (k, v) in new.items()])
                db.executemany('UPDATE simp SET used = ? WHERE h = ?', [(now, h) for h in used])
                self._added += len(new)
                self._added_bytes += sum(len(k) + len(v) for k, v in new.values())
                if self._added >= self._cap // 20 or self._added_bytes >= self._max_bytes // 20:
                    self._added = self._added_bytes = 0
                    count, size = db.execute('SELECT COUNT(*), TOTAL(LENGTH(k) + LENGTH(v)) FROM simp').fetchone()
                    if count > self._cap or size > self._max_bytes:
                        # the most recently used kept within 90% of both limits
                        db.execute('DELETE FROM simp WHERE h IN (SELECT h FROM (SELECT h, ROW_NUMBER() OVER w AS n, '
                                   'SUM(LENGTH(k) + LENGTH(v)) OVER w AS acc FROM simp WINDOW w AS (ORDER BY used DESC)) '
                                   'WHERE n > ? OR acc > ?)', (self._cap * 9 // 10, self._max_bytes * 9 // 10))
                        trimmed = True
                db.execute('COMMIT')
                if trimmed:
                    db.execute('PRAGMA incremental_vacuum').fetchall()
            except sqlite3.Error as e:
                if db.in_transaction:
                    db.execute('ROLLBACK')
                print(f'bn_simp store not written: {e}', file=sys.stderr)

    def close(self):
        self.flush()
        self._db.close()


def open_store(path: Optional[str]) -> Optional[SimpStore]:
    """The store at `path` with the time Dummies shared, or None if there is no path or the hash seed is random."""
    if not path:
        return None
    if os.environ.get('PYTHONHASHSEED', 'random') == 'random':
        print('bn_simp store disabled: PYTHONHASHSEED is not fixed', file=sys.stderr)
        return None
    from cas_qwm.wm_variables import t_
    from .wave_mixing.cascaded import tc
    return SimpStore(path, (t_, tc))
