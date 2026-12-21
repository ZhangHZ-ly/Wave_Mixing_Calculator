"""
Stored form of the saved expressions: the browser keeps the object of each saved expression (packed
here) and sends it back when the backend no longer holds it, so that it is rebuilt as it was saved.
"""
from __future__ import annotations
import base64
import json
import zlib
from contextvars import ContextVar
from typing import Any, Dict, List

from cas_qwm.op_pattern import BosonNum, BosonPat, FermionPat
from cas_qwm.op_pattern.pattern_exponents import PatExps
from cas_qwm.parametric_multimode.sym_sol_wrapped.multimode import MultimodeCOP, MultimodeNum, MultimodeNum2
from cas_qwm.pattern_perturb import PF
from cas_qwm.wm_variables import t_
from sympy.core.basic import Basic
from sympy.core.symbol import Dummy
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.dagger import Dagger
from sympy.physics.quantum.fermion import FermionOp
from sympy.printing.repr import srepr

from .common import read_srepr

__all__ = ['StoredMissing', 'pack', 'unpack', 'collect_stored', 'new_stored']

_CLASSES = {c.__name__: c for c in (BosonNum, BosonPat, FermionPat, PatExps, MultimodeCOP, MultimodeNum,
                                    MultimodeNum2, BosonOp, FermionOp, Dagger)}
_MAX_SIZE = 64 << 20  # of an unpacked object (bytes)


class StoredMissing(Exception):
    """Saved expressions the backend does not hold, whose stored objects the browser has to send."""

    def __init__(self, ids: List[str]):
        super().__init__('Stored expressions required: ' + ', '.join(ids))
        self.ids = ids


def _enc(x):
    if isinstance(x, PF):
        return {'pf': [_enc(x.table), _enc(x.npf), _enc(x.rem)]}
    if isinstance(x, dict):
        return {'d': [[_enc(k), _enc(v)] for k, v in x.items()]}
    if isinstance(x, tuple):
        return {'t': [_enc(e) for e in x]}
    if isinstance(x, Basic):
        if x.atoms(Dummy) - {t_}:  # other dummies are not the same in another process
            raise ValueError('The expression cannot be stored')
        return srepr(x)
    if x is None or isinstance(x, (bool, int)):
        return x
    raise ValueError('The expression cannot be stored')


def pack(obj: Any) -> str:
    """Text of an object made of PFs, dicts, tuples, SymPy objects, bools and None."""
    return base64.b64encode(zlib.compress(json.dumps(_enc(obj), separators=(',', ':')).encode(), 9)).decode()


def unpack(text: str) -> Any:
    """Object of a text of `pack` (ValueError if invalid)."""
    try:
        z = zlib.decompressobj()
        raw = z.decompress(base64.b64decode(text, validate=True), _MAX_SIZE)
        if z.unconsumed_tail:
            raise ValueError('Stored expression too large')
        data = json.loads(raw)
    except (ValueError, zlib.error) as e:
        raise ValueError('Invalid stored expression') from e
    leaves: Dict[str, Basic] = {}

    def dec(x):
        if isinstance(x, str):
            if x not in leaves:
                leaves[x] = read_srepr(x, _CLASSES, Basic)
            return leaves[x]
        if isinstance(x, dict) and len(x) == 1:
            (k, v), = x.items()
            if k == 'pf' and isinstance(v, list) and len(v) == 3:
                return PF(dec(v[0]), dec(v[1]), rem=dec(v[2]))
            if k == 'd' and isinstance(v, list):
                return {dec(a): dec(b) for a, b in v}
            if k == 't' and isinstance(v, list):
                return tuple(dec(e) for e in v)
        if x is None or isinstance(x, (bool, int)):
            return x
        raise ValueError('Invalid stored expression')

    try:
        return dec(data)
    except (TypeError, ValueError) as e:
        raise ValueError('Invalid stored expression') from e


# stored objects of the saved expressions rebuilt during a request ({definition id: text}), returned to the browser
_NEW: ContextVar = ContextVar('new_stored', default=None)


def collect_stored() -> Dict[str, str]:
    """Starts collecting the stored objects of rebuilt saved expressions in this context; returns the collection."""
    out: Dict[str, str] = {}
    _NEW.set(out)
    return out


def new_stored(def_id: str, obj: Any, packer=pack) -> None:
    """Records the stored object (by `packer`) of a saved expression rebuilt from its source input, if it can be stored."""
    out = _NEW.get()
    if out is not None:
        try:
            out[def_id] = packer(obj)
        except ValueError:
            pass
