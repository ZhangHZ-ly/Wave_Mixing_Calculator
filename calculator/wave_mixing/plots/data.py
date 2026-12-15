"""
Plot data of Tab 3: expectation values of the last calculated expression with the drive in a
coherent state and the multimode weak fields in vacuum (plus the seeding option). The parameter
texts are parsed, sampled and classified here and evaluated by
cas_qwm.parametric_multimode.grouped_evaluation; processing makes the figures.
"""
from __future__ import annotations
import json
import re
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import numpy as np
from sympy.core.numbers import I
from sympy.core.symbol import Dummy, Symbol
from sympy.core.sympify import sympify
from sympy.functions.elementary.exponential import exp
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.fermion import FermionOp

from cas_qwm.op_pattern import BosonPat, FermionPat
from cas_qwm.parametric_multimode.grouped_evaluation import U, V, Surface, _pack, curves, surface
from cas_qwm.wm_variables import gain, nlc, t_
from ...common import display_latex, read_srepr
from ..cascaded import resolve_cascade_phase, resolve_cascade_symbol
from ..eval import assign_values, cascade_config, evaluate_context, prepare_evaluation
from ..parsing import coherent_alpha, parse_number
from ..results import record_result, saved_wrapper
from .processing import _TAKE, LIMITS

__all__ = ['plot_assertions', 'plot_parameters', 'plot_data', 'section_data', 'parse_values']

_BASE_MODES = {Symbol('a_0'), Symbol('a_1'), Symbol('a_2')}
_POINTS_2D, _POINTS_3D = 400, 60
_C = Dummy('c', real=True)
# evaluated requests (both forms) and surfaces (for their sections), the latest 8 of each
_CACHE: 'OrderedDict[str, Any]' = OrderedDict()
_SURFACES: 'OrderedDict[str, Surface]' = OrderedDict()


def _remember(cache: OrderedDict, key: str, value):
    cache.pop(key, None)
    cache[key] = value
    while len(cache) > 8:
        try:
            cache.popitem(last=False)
        except KeyError:
            break
    return value


def plot_assertions(req: Dict[str, Any]) -> Dict[str, Any]:
    """Assertion configuration of Plot Output: coherent drive, weak fields in vacuum, the seeding and cascaded stage of a request."""
    return {'coherent_drive': True, 'vacuum_signal': True, 'vacuum_other_weak': True,
            'seed_mode': req.get('seed_mode'), 'seed_vac_c': req.get('seed_vac_c', True),
            'seed_observed': req.get('seed_observed', False), 'order': req['order'],
            'cascade': cascade_config(req.get('cascade_symbol'), req.get('cascade_phases'))}


def _evaluated(req: Dict[str, Any]):
    """
    (context, time form, gain form) of a request under the Plot Output assertions, cached with the
    PE and function order of the evaluation (set again on reuse).
    """
    key = json.dumps({k: v for k, v in req.items() if k != 'use_gain'}, sort_keys=True, default=str)
    if (hit := _CACHE.get(key)) is not None:
        *res, pe, func_order = _remember(_CACHE, key, hit)
        p = res[0].solver.processor
        p.pe, p.func_order = pe.copy(cache=True), func_order
        return tuple(res)
    ctx = prepare_evaluation(req['text'], req['order'], req['symbols'], req['operators'], req['mm_operators'],
                             req['named_expressions'], process=req['process'], mismatch=req['mismatch'],
                             single_mode=req['single_mode'], degenerate=req['degenerate'])
    ops = ctx.val.expr.atoms(BosonOp, FermionOp, BosonPat, FermionPat)
    if any(isinstance(o, (FermionOp, FermionPat)) or o.name not in _BASE_MODES for o in ops):
        raise ValueError('Plot Output accepts only expressions without custom boson / fermion modes')
    res = (ctx, *evaluate_context(ctx, req['order'], plot_assertions(req)))
    p = ctx.solver.processor
    _remember(_CACHE, key, (*res, p.pe, p.func_order))
    return res


def _expectation(req: Dict[str, Any]):
    """(expectation value in the form of the request, angle symbols (cascade phases), context, time / gain forms)."""
    ctx, val_t, val_g = _evaluated(req)
    expr = (val_g if req.get('use_gain') else val_t).expr
    if not expr.is_commutative or expr.atoms(BosonOp, FermionOp, BosonPat, FermionPat):
        raise ValueError('The expectation value still contains operators')
    return expr, _cascade_symbols(req, ctx)[1], ctx, val_t, val_g


def _cascade_symbols(req: Dict[str, Any], ctx) -> Tuple[Any, frozenset]:
    """(time symbol, symbols of the phases) of the cascaded stage of a request ((None, {}) without one)."""
    cascade = plot_assertions(req)['cascade']
    if not cascade:
        return None, frozenset()
    phases = (resolve_cascade_phase(ph, ctx, k) for k, ph in enumerate(cascade.get('phases') or []))
    return resolve_cascade_symbol(cascade['symbol'], ctx), frozenset(ph for ph in phases if isinstance(ph, Symbol))


def _ordered(expr, disp_subs, t_cascade=None) -> list:
    first = lambda s: s in (t_, gain, t_cascade)
    return sorted(expr.free_symbols, key=lambda s: (not first(s), display_latex(s, disp_subs)))


def plot_parameters(req: Dict[str, Any]) -> Dict[str, Any]:
    """
    Symbols of the expectation value: [{key, latex, real, angle (a cascade phase)}], its LaTeX and
    the largest numbers of colors and line styles of a plot.
    """
    expr, angles, ctx = _expectation(req)[:3]
    disp = ctx.disp_subs
    syms = _ordered(expr, disp, _cascade_symbols(req, ctx)[0])
    return {'symbols': [{'key': str(s), 'latex': display_latex(s, disp), 'real': bool(s.is_real), 'angle': s in angles}
                        for s in syms],
            'latex': display_latex(expr, disp), 'limits': LIMITS}


def parse_values(text: str):
    """('blank', None) | ('single', v) | ('discrete', [v, ...]) | ('range', (a, b)) of an assignment."""
    s = (text or '').strip()
    if not s:
        return 'blank', None
    if re.search(r'[~;]', s):
        a, b = (complex(parse_number(x)) for x in re.split(r'[~;]', s, maxsplit=1))
        if a == b:
            raise ValueError(f'"{s}" is an empty range')
        return 'range', (a, b)
    vals = [parse_number(p) for p in re.split(r'[,\s]+', s) if p]
    return ('single', vals[0]) if len(vals) == 1 else ('discrete', vals)


def _roles(kinds: List[str], planes: List[bool], angles: List[bool]):
    """Plot kind and {index: role} of the parameter kinds in table order."""
    rng = [i for i, k in enumerate(kinds) if k == 'range']
    dis = [i for i, k in enumerate(kinds) if k == 'discrete']
    if not rng and not dis:
        return 'expr', {}
    if 'blank' in kinds:
        raise ValueError('Assign all parameters for a plot (blanks only with single values, for an expression)')
    if any(planes[i] for i in rng):
        if len(rng) > 1 or dis:
            raise ValueError('A range with Re/Im or abs/arg treatment over the complex plane gives a surface '
                             'by itself: no other ranged or discrete parameters')
        return '3d', {rng[0]: 'plane'}
    if len(rng) == 2 and not dis:
        a = [i for i in rng if angles[i]]
        if a:
            return '3d', {a[0]: 'angle', next(i for i in rng if i != a[0]): 'radius'}
        return '3d', {rng[0]: 'x', rng[1]: 'y'}
    if len(rng) > 1 or len(rng) + len(dis) > 3:
        raise ValueError('At most three discrete or ranged parameters, one of them ranged '
                         '(or two ranged and no discrete for a surface)')
    return '2d', dict(zip(rng + dis, ('x', 'color', 'style')))


def _sweep(kind: str, v, comp: str, n: int, label: str):
    """
    (coordinates, values, value in terms of the coordinate _C or None, axis component or None)
    of a ranged parameter: a segment a~b (the coordinate by `comp`), or the circle of a modulus (abs/arg).
    """
    if kind == 'single':
        r = complex(v)
        if r.imag or r.real <= 0:
            raise ValueError(f'Parameter {label}: abs/arg takes a positive modulus or a range of moduli')
        th = np.linspace(0, 2 * np.pi, n)
        return th, r.real * np.exp(1j * th), r.real * exp(I * _C), 'arg'
    a, b = v
    pts = np.linspace(a, b, n)
    if comp not in _TAKE:
        comp = 're' if a.real != b.real else 'im'
    real = not a.imag and not b.imag
    fn = None
    if comp == 're' and real:
        fn = _C
    elif comp == 're' and a.real != b.real:
        fn = sympify(a) + (_C - a.real) / (b.real - a.real) * sympify(b - a)
    elif comp == 'im' and a.imag != b.imag:
        fn = sympify(a) + (_C - a.imag) / (b.imag - a.imag) * sympify(b - a)
    return _TAKE[comp](pts), pts, fn, (None if comp == 're' and real else comp)


def _is_real(a) -> bool:
    a = np.asarray(a, dtype=complex).ravel()
    fin = a[np.isfinite(a)]
    return bool(not fin.size or np.abs(fin.imag).max() <= 1e-9 * max(1.0, np.abs(fin.real).max()))


_KEPT_NOTE = ('Saving to the table and the time / gain conversion need the drive amplitude, the coupling '
              'and the time (gain) left unassigned.')


def _expression(req, ctx, expr, val_t, val_g, singles, rows) -> Dict[str, Any]:
    """
    Expression of the assigned values. With the drive amplitude, the coupling and the time / gain
    unassigned, both forms are recorded for saving to the table as an asserted expression.
    """
    res = expr.xreplace(singles)
    out = {'kind': 'expr', 'numeric': None, 'savable': False, 'note': _KEPT_NOTE, 'assertion': None}
    shown = lambda note=_KEPT_NOTE: {**out, 'latex': display_latex(res, ctx.disp_subs), 'note': note}
    if not res.free_symbols:
        z = complex(res.evalf())
        return {**shown(), 'numeric': (f'{z.real:.6g}' if abs(z.imag) <= 1e-12 * max(1.0, abs(z.real))
                                       else f'{z.real:.6g} {z.imag:+.6g} i')}
    if {coherent_alpha(ctx), nlc, t_, gain} & set(singles):
        return shown()
    texts = {p['key']: p['value'].strip() for p in rows if p['key'] in {str(s) for s in singles}}
    vt, vg = assign_values(val_t, texts), assign_values(val_g, texts)
    try:
        saved_wrapper(vt, ctx.solver, req['order'])
    except ValueError as e:
        return shown(f'The expression cannot be saved: {e}')
    labels = {str(s): display_latex(s, ctx.disp_subs) for s in singles}
    return {**out, **record_result(ctx, vt, vg, req['order'], bool(req.get('use_gain'))),
            'savable': True, 'note': '', 'assertion': {**plot_assertions(req), 'subs': texts, 'labels': labels}}


def plot_data(req: Dict[str, Any], params: List[Dict[str, Any]], options: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Expectation value for the parameters [{key, value, label, component}] in table order: an
    expression for single values and blanks, else plot data (2D: x, color, line style / marker;
    3D: x, y, a cascade phase with a radius in polar coordinates, or one range over the complex
    plane with component 'reim' / 'absarg'). Labels, components and `options` (title, ytitle,
    component) are passed on.
    """
    expr, angles, ctx, val_t, val_g = _expectation(req)
    syms = {str(s): s for s in expr.free_symbols}
    rows = [p for p in params if p['key'] in syms]
    rows += [{'key': k, 'value': ''} for k in sorted(set(syms) - {p['key'] for p in rows})]
    sym = [syms[p['key']] for p in rows]
    lab = [display_latex(s, ctx.disp_subs) for s in sym]
    comps = [p.get('component') or 'auto' for p in rows]
    parsed = []
    for p, l in zip(rows, lab):
        try:
            parsed.append(parse_values(p.get('value', '')))
        except ValueError as e:
            raise ValueError(f'Parameter {l}: {e}') from None
    values = lambda k, v: [] if k == 'blank' else [v] if k == 'single' else list(v)
    for s, l, (k, v) in zip(sym, lab, parsed):
        vs = values(k, v)
        if s.is_real and any(complex(x).imag for x in vs):
            raise ValueError(f'Parameter {l} is real')
    kinds = ['range' if k == 'single' and c == 'absarg' else k for (k, _), c in zip(parsed, comps)]
    planes = [k == 'range' and (c == 'absarg' and pk == 'range' or c == 'reim' and v[0].real != v[1].real
                                and v[0].imag != v[1].imag)
              for k, (pk, v), c in zip(kinds, parsed, comps)]
    kind, roles = _roles(kinds, planes, [s in angles for s in sym])
    singles = {s: v for s, k, (pk, v) in zip(sym, kinds, parsed) if k == 'single'}
    if kind == 'expr':
        return _expression(req, ctx, expr, val_t, val_g, singles, rows)
    at = {r: i for i, r in roles.items()}
    axes = [None] * len(rows)
    if kind == '2d':
        i = at['x']
        if kinds[i] == 'discrete':
            pts = np.array([complex(x) for x in parsed[i][1]])
            c = comps[i] if comps[i] in _TAKE else ('re' if not np.any(pts.imag) else 'abs')
            coords, axes[i] = _TAKE[c](pts), (None if c == 're' and not np.any(pts.imag) else c)
        else:
            coords, pts, _, axes[i] = _sweep(parsed[i][0], parsed[i][1], comps[i], _POINTS_2D, lab[i])
        groups = [(sym[at[d]], [complex(x) for x in parsed[at[d]][1]]) for d in ('color', 'style') if d in at]
        res = curves(expr, coords, {sym[i]: pts}, groups, singles)
        data = {'curves': res.to_dict(6), 'is_real': _is_real(res.values)}
    else:
        n = _POINTS_3D
        if 'plane' in at:
            i = at['plane']
            a, b = parsed[i][1]
            frame, polar = comps[i], comps[i] == 'absarg'
            if polar:
                if a.imag or b.imag:
                    raise ValueError(f'Parameter {lab[i]}: abs/arg takes a real range of moduli, e.g. 0~2')
                u, v, assign = np.linspace(a.real, b.real, n), np.linspace(0, 2 * np.pi, n), {sym[i]: U * exp(I * V)}
            else:
                u, v, assign = np.linspace(a.real, b.real, n), np.linspace(a.imag, b.imag, n), {sym[i]: U + I * V}
        else:
            polar = 'angle' in at
            frame = 'polar' if polar else 'cartesian'
            iu, iv = (at['radius'], at['angle']) if polar else (at['x'], at['y'])
            (u, _, fu, axes[iu]), (v, _, fv, axes[iv]) = (_sweep(parsed[i][0], parsed[i][1], comps[i], n, lab[i])
                                                          for i in (iu, iv))
            for f, i in ((fu, iu), (fv, iv)):
                if f is None:
                    raise ValueError(f'Parameter {lab[i]}: a surface takes a range of real values, '
                                     f'or Re / Im of a complex range')
            assign = {sym[iu]: fu.xreplace({_C: U}), sym[iv]: fv.xreplace({_C: V})}
        srf = surface(expr, u, v, assign, singles, polar)
        d = srf.to_dict(6)
        _remember(_SURFACES, _surface_key(d), srf)
        data = {'surface': d, 'frame': frame, 'is_real': _is_real(srf.values)}
    return {
        'kind': kind,
        'source': req['text'],
        'params': [{
            'key': p['key'], 'latex': l, 'text': (p.get('value') or '').strip(), 'kind': k, 'role': roles.get(i, 'fixed'),
            'values': _pack([complex(x) for x in values(pk, v)], 6),
            'label': (p.get('label') or '').strip(), 'component': c, 'axis': axes[i],
        } for i, (p, l, k, (pk, v), c) in enumerate(zip(rows, lab, kinds, parsed, comps))],
        'options': dict(options or {}),
        **data,
    }


def _point(text: str, label: str):
    parts = [x for x in (text or '').split(',') if x.strip()]
    try:
        if len(parts) == 2:
            p = [complex(parse_number(x)) for x in parts]
            if any(z.imag for z in p):
                raise ValueError
            return p[0].real, p[1].real
        if len(parts) == 1:
            z = complex(parse_number(parts[0]))
            return z.real, z.imag
    except ValueError:
        pass
    raise ValueError(f'The {label} point takes "x, y" (or a complex number x + y i)')


def _fmt(x: float) -> str:
    return f'{x:.4g}'


def _surface_key(d: Dict[str, Any]) -> str:
    return json.dumps([d[k] for k in ('u', 'v', 'function', 'polar')])


def section_data(spec: Dict[str, Any], start: str = '', end: str = '', angle: str = '') -> Dict[str, Any]:
    """
    Plot data (as of plot_data) of a section of a 3D plot specification (processing.figure):
    the line from `start` to `end` ("x, y" in the coordinates of a surface in Cartesian
    coordinates), or the line at `angle` of a polar one (negative radii at angle + pi).
    """
    srf = _SURFACES.get(_surface_key(spec['surface'])) or Surface.from_dict(
        spec['surface'], read_srepr(spec['surface']['function']))
    cu, cv = spec['coords']
    if srf.polar:
        try:
            th = complex(parse_number(angle))
        except ValueError:
            raise ValueError('The section takes an angle') from None
        if th.imag:
            raise ValueError('The section takes a real angle')
        th = th.real
        lo, hi = float(srf.v.min()), float(srf.v.max())
        if hi - lo < 2 * np.pi - 1e-9 and not any(lo - 1e-9 <= th + 2 * np.pi * k <= hi + 1e-9 for k in (-1, 0, 1)):
            raise ValueError(f'The angle is outside the range {_fmt(lo)} ~ {_fmt(hi)}')
        res = srf.section(angle=th)
        xkey, xlabel, note = f"{cu['key']}@{cv['key']}", cu['label'], f"{cv['label']} = {_fmt(th)}"
    else:
        p, q = _point(start, 'start'), _point(end, 'end')
        for z in (p, q):
            if not (srf.u.min() - 1e-9 <= z[0] <= srf.u.max() + 1e-9 and srf.v.min() - 1e-9 <= z[1] <= srf.v.max() + 1e-9):
                raise ValueError(f'The point ({_fmt(z[0])}, {_fmt(z[1])}) is outside the plotted range')
        if p == q:
            raise ValueError('The section needs two different points')
        res = srf.section(start=p, end=q)
        c = cu if p[0] != q[0] else cv
        xkey, xlabel = c['key'], c['label']
        note = f'({_fmt(p[0])}, {_fmt(p[1])}) to ({_fmt(q[0])}, {_fmt(q[1])})'
    sub = spec.get('subtitle') or ''
    return {
        'kind': '2d',
        'source': spec['title'],
        'params': [{'key': xkey, 'latex': '', 'text': '', 'kind': 'range', 'role': 'x', 'values': _pack([], 6),
                    'label': xlabel, 'component': 'auto', 'axis': None}],
        'options': {'title': spec['title'], 'ytitle': spec['zlabel'], 'component': spec['component'],
                    'subtitle': f'{sub}; ' * bool(sub) + f'section {note}'},
        'curves': res.to_dict(6),
        'is_real': _is_real(res.values),
    }
