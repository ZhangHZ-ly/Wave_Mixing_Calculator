"""
Grouped numerical evaluation of SymPy expressions: values over sequences of parameter values, as
curves of one coordinate (grouped by further parameters) or surfaces of two coordinates, in
arrays ready for plotting (e.g. by matplotlib), with sections of surfaces and dict (JSON) storage.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy
from sympy import Basic, Dummy, Expr, Float, Function, Symbol, lambdify, srepr, sympify
from sympy.core.parameters import evaluate

__all__ = ['U', 'V', 'Curves', 'Surface', 'curves', 'surface']

# coordinates of surfaces (u, v; polar: radius, angle) in the assignments of `surface`
U, V = Dummy('u', real=True), Dummy('v', real=True)
_SU, _SV = Symbol('u', real=True), Symbol('v', real=True)


def _pack(a, digits: Optional[int] = None) -> Dict[str, Any]:
    a = np.asarray(a, dtype=complex)
    q = (lambda x: float(x)) if digits is None else (lambda x: float(f'{x:.{digits}g}'))
    lst = lambda v: [q(x) if np.isfinite(x) else None for x in v.ravel()]
    im = a.imag[np.isfinite(a.imag)]
    return {'re': lst(a.real), **({'im': lst(a.imag)} if np.any(im) else {}), 'shape': list(a.shape)}


_NAMED = (Symbol, Dummy, Function, Float)  # classes taking a string (a name, a decimal)


def _read_srepr(text: str) -> Expr:
    """Expression from its srepr, building SymPy objects only (no other code runs; text from outside is safe)."""
    def build(n, named=False):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, bool) or (
                isinstance(n, ast.Constant) and named and isinstance(n.value, str)):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
            return -build(n.operand)
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(build(e) for e in n.elts)
        if isinstance(n, ast.Name) and not n.id.startswith('_'):
            o = getattr(sympy, n.id, None)
            if isinstance(o, Basic):
                return o
        if isinstance(n, ast.Call) and all(k.arg for k in n.keywords):
            f = n.func
            if isinstance(f, ast.Name) and not f.id.startswith('_'):
                f = getattr(sympy, f.id, None)
                if not (isinstance(f, type) and issubclass(f, Basic)):
                    raise ValueError
            else:
                f = build(f)
                if not (isinstance(f, type) and issubclass(f, Basic)):
                    raise ValueError
            nm = f in _NAMED
            return f(*(build(a, nm and i == 0) for i, a in enumerate(n.args)),
                     **{k.arg: build(k.value) for k in n.keywords})
        raise ValueError

    try:
        with evaluate(False):
            res = build(ast.parse(text, mode='eval').body)
    except (SyntaxError, ValueError, TypeError) as e:
        raise ValueError('Invalid stored function') from e
    if not isinstance(res, Expr):
        raise ValueError('Invalid stored function')
    return res


def _unpack(d: Dict[str, Any]) -> np.ndarray:
    a = np.array(d['re'], dtype=float)
    if 'im' in d:
        a = a + 1j * np.array(d['im'], dtype=float)
    return a.reshape(d.get('shape') or a.shape)


def _real(a: np.ndarray) -> np.ndarray:
    return a.real if np.iscomplexobj(a) and not np.any(a.imag[np.isfinite(a.imag)]) else a


@dataclass
class Curves:
    """
    Values of an expression on curves: values[i_1, ..., i_k, j] at the coordinate x[j] and the
    values groups[m][1][i_m] of the grouping parameters.
    """
    x: np.ndarray
    values: np.ndarray
    groups: List[Tuple[Any, np.ndarray]] = field(default_factory=list)

    def to_dict(self, digits: Optional[int] = None) -> Dict[str, Any]:
        """JSON-compatible dict (numbers to `digits` significant digits; None: full precision)."""
        return {'x': _pack(self.x, digits), 'values': _pack(self.values, digits),
                'groups': [{'symbol': str(s), 'values': _pack(v, digits)} for s, v in self.groups]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Curves':
        return cls(_real(_unpack(d['x'])), _unpack(d['values']).astype(complex),
                   [(g['symbol'], _unpack(g['values'])) for g in d.get('groups', [])])


@dataclass
class Surface:
    """
    Values of an expression on the grid of the coordinates u, v: values[j, i] at (u[i], v[j]);
    `function` is the expression in U, V. Polar: u is the radius and v the angle.
    """
    u: np.ndarray
    v: np.ndarray
    function: Expr
    polar: bool = False
    values: Optional[np.ndarray] = None

    def __post_init__(self):
        self.u, self.v = np.asarray(self.u, dtype=float), np.asarray(self.v, dtype=float)
        if self.values is None:
            self.values = self._eval(*np.meshgrid(self.u, self.v))

    def _eval(self, u, v) -> np.ndarray:
        f = lambdify((U, V), self.function, 'numpy')
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        with np.errstate(all='ignore'):
            return np.broadcast_to(np.asarray(f(u, v), dtype=complex), np.broadcast(u, v).shape).copy()

    @property
    def X(self) -> np.ndarray:
        """x coordinates of the grid points (polar: u cos v)."""
        u, v = np.meshgrid(self.u, self.v)
        return u * np.cos(v) if self.polar else u

    @property
    def Y(self) -> np.ndarray:
        """y coordinates of the grid points (polar: u sin v)."""
        u, v = np.meshgrid(self.u, self.v)
        return u * np.sin(v) if self.polar else v

    def section(self, start: Sequence[float] = None, end: Sequence[float] = None, angle: float = None,
                n: int = 400) -> Curves:
        """
        Values on the straight line from start = (u, v) to end (x: u, or v for a line of constant u),
        or, for a polar surface, on the line through the origin at `angle` (x: the radius, negative
        for angle + pi; outside the radii of the surface: nan).
        """
        if angle is not None:
            rmax = float(np.max(np.abs(self.u)))
            s = np.linspace(-rmax, rmax, n)
            vals = self._eval(np.abs(s), angle + np.pi * (s < 0))
            rmin = float(np.min(self.u))
            if rmin > 0:
                vals[np.abs(s) < rmin * (1 - 1e-12)] = np.nan
            return Curves(s, vals)
        (u0, v0), (u1, v1) = start, end
        s = np.linspace(0, 1, n)
        u, v = u0 + s * (u1 - u0), v0 + s * (v1 - v0)
        return Curves(u if u1 != u0 else v, self._eval(u, v))

    def to_dict(self, digits: Optional[int] = None, values: bool = True) -> Dict[str, Any]:
        """JSON-compatible dict (numbers to `digits` significant digits; values=False: without the grid values)."""
        return {'u': _pack(self.u, digits), 'v': _pack(self.v, digits), 'polar': self.polar,
                'function': srepr(self.function.xreplace({U: _SU, V: _SV})),
                **({'values': _pack(self.values, digits)} if values else {})}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Surface':
        fn = _read_srepr(d['function']).xreplace({_SU: U, _SV: V})
        return cls(_unpack(d['u']).real, _unpack(d['v']).real, fn, bool(d.get('polar')),
                   _unpack(d['values']).astype(complex) if 'values' in d else None)


def _check(expr: Expr, given) -> None:
    left = expr.free_symbols - set(given)
    if left:
        raise ValueError(f'Unassigned symbols: {", ".join(sorted(map(str, left)))}')


def curves(expr: Expr, x: Sequence[float], assign: Dict[Any, Sequence], groups: Sequence[Tuple[Any, Sequence]] = (),
           fixed: Dict[Any, Any] = None) -> Curves:
    """
    Values of expr at the points of the coordinate sequence x. assign: {symbol: its values at the
    points (a sequence of len(x))}; groups: [(symbol, values), ...], one curve for each combination
    of their values; fixed: {symbol: value}.
    """
    fixed = dict(fixed or {})
    syms = list(assign) + [s for s, _ in groups] + list(fixed)
    _check(expr, syms)
    f = lambdify(syms, expr, 'numpy')
    x = np.asarray(x)
    pts = [np.asarray(a, dtype=complex) for a in assign.values()]
    gv = [np.atleast_1d(np.asarray(v, dtype=complex)) for _, v in groups]
    fv = [complex(sympify(v)) for v in fixed.values()]
    out = np.empty(tuple(len(g) for g in gv) + x.shape, dtype=complex)
    with np.errstate(all='ignore'):
        for idx in product(*(range(len(g)) for g in gv)):
            out[idx] = np.broadcast_to(np.asarray(f(*pts, *(g[i] for g, i in zip(gv, idx)), *fv), dtype=complex), x.shape)
    return Curves(x, out, [(s, g) for (s, _), g in zip(groups, gv)])


def surface(expr: Expr, u: Sequence[float], v: Sequence[float], assign: Dict[Any, Any],
            fixed: Dict[Any, Any] = None, polar: bool = False) -> Surface:
    """
    Values of expr on the grid of the coordinate sequences u, v (polar: radius, angle). assign:
    {symbol: expression in U, V}, e.g. {a: U, b: V} or {z: U + I*V}; fixed: {symbol: value}.
    """
    fn = expr.xreplace({k: sympify(c) for k, c in (fixed or {}).items()})
    fn = fn.xreplace({k: sympify(c) for k, c in assign.items()})
    _check(fn, (U, V))
    return Surface(u, v, fn, polar)
