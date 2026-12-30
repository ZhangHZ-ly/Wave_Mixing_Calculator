"""Parsing of Tab 3 inputs: the evaluation context (WMEvalContext, build_context, parse_input)."""
from __future__ import annotations
import io
import re
import threading
import tokenize

from dataclasses import dataclass, field
from functools import partial
from operator import matmul, mul
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cas_qwm.op_pattern import BosonNum, BosonPat, FermionPat
from cas_qwm.pattern_perturb.pattern_form import _vpk
from cas_qwm.parametric_multimode import WMSolver, WMWrapper
from cas_qwm.wm_variables import t_, nlc, pm, nm
from cas_qwm.pattern_perturb import PF, PF1
from sympy.core.function import diff
from sympy.core.numbers import I
from sympy.core.singleton import S
from sympy.core.symbol import Dummy, Symbol
from sympy.core.sympify import SympifyError, sympify
from sympy.functions.elementary.integers import ceiling
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.fermion import FermionOp

from ..common import (
    CONSTANTS,
    DAGGER_ALIASES,
    ELEMENTARY_FUNCS,
    NUMBER_TRANSFORMS,
    RESERVED_NAMES,
    WM_TRANSFORMS,
    check_displays,
    latex_key,
    object_name,
    pf_operator,
    single_mode_pat,
    safe_parse,
    symbol_display,
    symbol_object,
    validated_name,
)
from .entries import (
    AMPLITUDES, EVOLVED_KEYS, INITIAL_KEYS, _PRESET_DISPLAYS, builtin_symbol_key, drive_alpha, entry_key,
    SOLVERS, get_wm_solver, is_custom_op, saved_entries, table_entries, table_symbol,
)
from .orders import as_order, analyze_expression_terms


def validate_input_identifiers(expr_str: str, local_dict: dict):
    """
    Validates identifiers in expr_str. Variable names concatenated without spaces (e.g. a_sa_i)
    are recognized as a single overall long variable name (containing two or more underscores).
    """
    if not expr_str or not expr_str.strip():
        return
    try:
        toks = list(tokenize.tokenize(io.BytesIO(expr_str.encode('utf-8')).readline))
    except Exception:
        return
    for tok in toks:
        if tok.type == tokenize.NAME:
            name = tok.string
            if name.count('_') >= 2 and name not in local_dict and name not in RESERVED_NAMES:
                raise ValueError(
                    f"Invalid input: undefined compound identifier '{name}'. To multiply, separate the "
                    f"variables with a space / '@' (multimode product) or '*' (single-mode product)."
                )



# order of every object of the table entries, the same for all requests (an object keeps one order;
# the frontend gives an object of another order another object id), the latest used last; beyond
# _MAX_OBJECTS the older half is dropped, also from the expanders of all solvers (except the preset objects)
_ORDERS: Dict[Any, Any] = {}
_MAX_OBJECTS = 4096
_ORDERS_LOCK = threading.Lock()


def register_orders(p, orders: Dict[Any, Any]) -> None:
    """Enters the orders of objects in the shared expander of the processor `p` (ValueError if an object had another order)."""
    with _ORDERS_LOCK:
        for obj, v in orders.items():
            if (known := _ORDERS.get(obj, v)) != v:
                raise ValueError(f"'{obj}' is used with the order {known} elsewhere: an object keeps its order, "
                                 f"give an entry of another order another object id.")
            _ORDERS.pop(obj, None)
            _ORDERS[obj] = v
        if len(_ORDERS) > _MAX_OBJECTS:
            preset = {k for s in SOLVERS for k in s.processor.base_orders}
            old = [obj for obj in list(_ORDERS)[:-_MAX_OBJECTS // 2]
                   if obj not in orders and (obj.name if isinstance(obj, BosonOp) else obj) not in preset]
            for obj in old:
                del _ORDERS[obj]
            for s in SOLVERS:
                s.processor.pe.discard(*old)
        new = {obj: v for obj, v in orders.items() if v != 0 and p.pe.assumptions.get(obj) != v}
        if new:
            p.pe.update(new)


@dataclass
class WMEvalContext:
    """Parsed Tab 3 expression (val) together with the evaluation settings it was parsed under."""
    val: Optional[WMWrapper]
    solver: WMSolver
    sol: tuple
    evolved_order: int
    disp_subs: Dict[Any, Any]
    local_dict: Dict[str, Any]
    proc: str
    mismatch: bool
    single_mode: bool
    degenerate: bool = False
    # table entries by name (see table_entries) and by id, also the hidden ones (found only by the
    # saved expressions referencing them), with the objects of the entries by id
    entries: Dict[str, Any] = field(default_factory=dict)
    by_id: Dict[str, Any] = field(default_factory=dict)
    objects: Dict[str, Any] = field(default_factory=dict)
    # namespace of the table entries (without the saved expressions) and the preset objects by key
    base: Dict[str, Any] = field(default_factory=dict)
    presets: Dict[str, Any] = field(default_factory=dict)
    # warnings for the user (e.g. saved expressions rebuilt below their order)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_dc(self) -> bool:
        return self.proc != 'twm_fc'

    def saved_scope(self, ne: Dict[str, Any], built: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        (namespace, entries by name) of the source input of a saved expression: the objects of the
        entries it referred to when saved (`built`: the saved expressions by id), over the presets
        by their keys and the current table entries.
        """
        refs = ne.get('refs') or {}
        scope = {**self.base, **self.presets,
                 **{n: built.get(r, self.objects.get(r)) for n, r in refs.items() if r in built or r in self.objects}}
        return scope, saved_entries(ne, self.by_id, self.entries)


def build_context(
    targets: Sequence[Tuple[str, Any, Optional[Dict[str, Any]]]],
    symbols: List[Dict[str, Any]],
    operators: List[Dict[str, Any]],
    named_expressions: List[Dict[str, Any]],
    process: str = 'twm_dc',
    mismatch: bool = False,
    single_mode: bool = False,
    degenerate: bool = False,
) -> WMEvalContext:
    """
    Evaluation context of Tab 3 inputs, without a parsed value (see parse_input): the solver with
    the evolved operators of the order the `targets` [(input text, accuracy order, its entries by
    name (see saved_entries) or None for those of the table)] need, and the namespace of the table
    entries (the saved expressions are bound by the caller).
    With `degenerate` (the effective flag, see effective_degenerate), every object is converted to
    the degenerate single mode (signal = idler = a_1), so that all products are exact single-mode
    products of the degenerate process.
    """
    mismatch = bool(mismatch)
    _sm = (lambda w: w.assert_mode_number(degenerate=True)) if degenerate else (lambda w: w)
    s = get_wm_solver(process, mismatch=mismatch)
    p = s.processor

    entries, by_id = table_entries(symbols, operators, named_expressions)
    # an analysis that is not complete falls back to its target order
    evolved_order = -1
    for src, target, src_entries in targets:
        ev, _ = analyze_expression_terms(src, target, entries if src_entries is None else src_entries, process)
        evolved_order = max(evolved_order, ceiling(target) if ev is None else ev)
    sol = tuple(_sm(w) for w in getattr(s, 'evolved_ops', s.get_sol)(evolved_order))

    init_ops = {k: _sm(p.init_ops[k]) if degenerate else p.init_ops[k] for k in INITIAL_KEYS}
    # degenerate: the converted evolved operators and their adjoints, as (annihilation wrapper,
    # is_annihilation) pairs, so that patterns of them are recognized
    deg_evolved = ([pair for w in sol for pair in ((w, True), (w.adjoint(), False))]
                   if degenerate else [])

    op_mode_map = {
        'a_0': 'a_0', 'a_p': 'a_0',
        'a_1': 'a_1', 'a_s': 'a_1',
        'a_2': 'a_2', 'a_i': 'a_2',
    }
    mode_kind_map = {k: 'boson' for k in op_mode_map}

    # custom orders keyed by the objects (boson modes as operators; fermions are of order 0)
    custom_orders = {}
    for kind, defs in (('symbol', symbols), ('operator', operators)):
        for d in defs:
            if d.get('order') is None or entry_key(kind, d):
                continue
            if kind == 'symbol':
                obj = symbol_object(d)
            elif is_custom_op(d) and d.get('kind', 'boson') == 'boson':
                obj = BosonOp(object_name(d))
            else:
                continue
            try:
                custom_orders[obj] = as_order(d['order'])
            except Exception:
                pass
    register_orders(p, custom_orders)

    def _resolve_mode_name(item) -> str:
        if isinstance(item, WMWrapper):
            for idx, ew in enumerate(sol):
                if item is ew:
                    return f'a_{idx}'
            for k in ('a_0', 'a_1', 'a_2'):
                if item is init_ops[k]:
                    return k
            if item.b_left is not None and len(item.dict_repr) == 1:
                name = str(next(iter(item.dict_repr)).name)
            else:
                name = str(item.expr)
        else:
            name = str(getattr(item, 'name', item))
        return op_mode_map.get(name, name)

    def _unwrap_scalar(x):
        if isinstance(x, WMWrapper):
            sc = x.as_scalar
            return sc if sc is not None else x.expr
        return sympify(x)

    def _raw_args(args) -> list:
        return [a if isinstance(a, bool) else _unwrap_scalar(a) for a in args]

    def _split_pat_args(args):
        """Split pattern arguments into (explicit leading annihilation flag or None, exponents)."""
        exps = _raw_args(args)
        explicit_ann = exps.pop(0) if (exps and isinstance(exps[0], bool)) else None
        return explicit_ann, (exps or [1])

    def _make_boson_num(item):
        return _sm(WMWrapper.from_val(BosonNum(_resolve_mode_name(item)), p))

    def _make_pat(item, *args):
        explicit_ann, exps = _split_pat_args(args)

        def _alternate(op_ann, is_a, product):
            is_a = is_a if explicit_ann is None else bool(explicit_ann)
            res = WMWrapper(p, PF1)
            for e in exps:
                res = product(res, (op_ann if is_a else op_ann.adjoint()) ** int(sympify(e)))
                is_a = not is_a
            return res

        # Degenerate single mode: patterns of the converted evolved operators (single-mode products)
        deg_match = (next(((w, ann) for w, ann in deg_evolved if item is w or item == w), None)
                     if degenerate and isinstance(item, WMWrapper) else None)
        if deg_match is not None:
            w, ann = deg_match
            return _alternate(w if ann else w.adjoint(), ann, mul)

        # Evolved / multimode wrapped operators: alternate the operator and its adjoint
        if isinstance(item, WMWrapper) and (item.b_left is not None or set(item.dict_repr.keys()) != {(None,)}):
            if item.b_left is not None and len(item.dict_repr) == 1:
                b_first = next(iter(item.dict_repr))
                return _alternate(item if b_first.is_annihilation else item.adjoint(),
                                  bool(b_first.is_annihilation), matmul)
            return _alternate(item, True, matmul)

        # Plain single-mode field operators
        op = pf_operator(item.dict_repr.get((None,), PF1)) if isinstance(item, WMWrapper) else item
        pat = single_mode_pat(op, ([explicit_ann] if explicit_ann is not None else []) + exps,
                              mode_kind_map, op_mode_map)
        if isinstance(pat, FermionPat):
            return WMWrapper.from_val(pat, p)
        return _sm(WMWrapper(p, PF.from_val(pat)))

    def _make_op_pat(pat_cls, item, *args):
        return _sm(WMWrapper.from_val(pat_cls(_resolve_mode_name(item), *_raw_args(args)), p))

    def _wrap_fn(fn):
        def _inner(item):
            if isinstance(item, WMWrapper):
                sc = item.as_scalar
                if sc is not None:
                    res = WMWrapper(p, PF({_vpk: sympify(fn(sc))}))
                    if not item.is_exact and res:
                        acc = res.lo + item.rel_order  # relative accuracy is kept
                        if acc.is_number and acc.is_finite:
                            res = res.with_order(acc)
                    return res
                # power handles (e.g. sqrt) follow the power rules of WMWrapper
                x = Dummy()
                fx = sympify(fn(x))
                if fx.is_Pow and fx.base == x:
                    return item.pow(fx.exp)
                if item.b_left is not None:
                    raise ValueError(f"{getattr(fn, '__name__', 'A function')} of operators: the leading part "
                                     "of its argument must be free of ladder operators.")
                return p.expand_func_d(fn, None, item)
            raw_item = item.expr if isinstance(item, WMWrapper) else item
            return WMWrapper.from_val(fn(sympify(raw_item)), p)
        return _inner

    def _diff_fn(expr, *args, **kwargs):
        if isinstance(expr, WMWrapper):
            return expr.diff(*args, gc=s.gc, **kwargs)
        return diff(expr, *args, **kwargs)

    def wrap(v):
        return WMWrapper.from_val(v, p)

    w_g_internal = WMWrapper(p, PF({_vpk: s.gc * t_}))
    w_g_internal._is_g = True
    w_g_internal._gc = s.gc

    w_t = wrap(t_)
    w_t._is_t = True

    pm_internal = s.pm if process == 'fwm' else (pm if mismatch else S.Zero)

    local_dict: Dict[str, Any] = {
        **{k: wrap(v) for k, v in CONSTANTS.items()},
        **{k: _wrap_fn(fn) for k, fn in ELEMENTARY_FUNCS.items()},
        **dict.fromkeys(DAGGER_ALIASES, lambda item: wrap(item).adjoint()),
        **dict.fromkeys(('N_', 'BosonNum'), _make_boson_num),
        **dict.fromkeys(('Pat', 'pattern'), _make_pat),
        **dict.fromkeys(('BP', 'BosonPat'), partial(_make_op_pat, BosonPat)),
        **dict.fromkeys(('FP', 'FermionPat'), partial(_make_op_pat, FermionPat)),
        **dict.fromkeys(('diff', 'Derivative'), _diff_fn),
    }
    presets: Dict[str, Any] = {
        't': w_t,
        'g': w_g_internal,
        'n_m': wrap(S.Half if degenerate else (S.One if single_mode else nm)),
        'nlc': wrap(nlc),
        'pm': wrap(pm_internal),
        **{k: wrap(v) for k, v in AMPLITUDES.items()},
        **{k: init_ops[k] for k in INITIAL_KEYS},
        **{k: sol[i] for k, i in EVOLVED_KEYS.items()},
    }
    disp_subs: Dict[Any, Any] = {}

    def entry_object(kind: str, d: Dict[str, Any]):
        key = entry_key(kind, d)
        if key:
            return presets[key]
        if kind == 'symbol':
            return wrap(symbol_object(d))
        if d.get('type') == 'preset':
            raise ValueError(f"Unknown preset object '{d.get('key')}'.")
        name = (d.get('name') or '').strip()
        d_name = (d.get('display_name') or '').strip() or name
        if is_custom_op(d):
            # the operator object is named by its object id, shown by its display name
            kind_ = d.get('kind', 'boson')
            obj_name = object_name(d)
            mode_kind_map[obj_name] = kind_
            op_mode_map[obj_name] = obj_name
            if name:
                op_mode_map[name] = obj_name
            if d_name and d_name != obj_name:
                disp_subs[Symbol(obj_name)] = Symbol(d_name)
            return wrap(BosonOp(obj_name) if kind_ == 'boson' else FermionOp(obj_name))
        mode_idx = int(d.get('mode_index') or 0)  # evolved operator of a table without preset keys
        if not 0 <= mode_idx <= 2:
            raise ValueError(f"Invalid mode index {mode_idx}.")
        if name:
            op_mode_map[name] = f'a_{mode_idx}'
        if d_name and d_name != f'a_{mode_idx}':
            disp_subs[Symbol(f'a_{mode_idx}')] = Symbol(d_name)
        return sol[mode_idx]

    objects: Dict[str, Any] = {}
    for name, (kind, d) in entries.items():
        if kind == 'preset':
            local_dict[name] = presets[d['key']]
    for kind, defs in (('symbol', symbols), ('operator', operators)):
        for d in defs:
            if not d.get('hidden'):
                validated_name(d, kind)
            obj = entry_object(kind, d)
            if d.get('id'):
                objects[d['id']] = obj
            if entries.get((d.get('name') or '').strip(), (None, None))[1] is d:
                local_dict[d['name'].strip()] = obj
            if kind == 'symbol':
                sym = table_symbol(d)
                d_name = symbol_display(d)
                if latex_key(d_name) != latex_key(str(sym)):
                    disp_subs[sym] = Symbol(d_name)
    keyed = {builtin_symbol_key(d) for d in symbols}
    check_displays([(table_symbol(d), symbol_display(d), d['name']) for d in symbols]
                   + [(('op', object_name(d)), symbol_display(d), d.get('name') or object_name(d))
                      for d in operators if is_custom_op(d)]
                   + [(('preset', k), k, k) for k in INITIAL_KEYS]
                   + [(o, d, n) for n, o, d in _PRESET_DISPLAYS]
                   + [(a, k, k) for k, a in AMPLITUDES.items() if k not in keyed])

    ctx = WMEvalContext(
        val=None, solver=s, sol=sol, evolved_order=evolved_order, disp_subs=disp_subs, local_dict=local_dict,
        proc=process, mismatch=mismatch, single_mode=single_mode, degenerate=degenerate,
        entries=entries, by_id=by_id, objects=objects, base=dict(local_dict), presets=presets,
    )
    # the coherent amplitude of the drive is of the drive's order (as the coherent assertion sets it)
    register_orders(p, {coherent_alpha(ctx): p.base_orders[p.nd.name]})
    return ctx


def parse_input(text: str, ctx: WMEvalContext, scope: Optional[Dict[str, Any]] = None) -> WMWrapper:
    """WMWrapper of an input text in the namespace of ctx (or `scope`)."""
    scope = ctx.local_dict if scope is None else scope
    validate_input_identifiers(text, scope)
    return WMWrapper.from_val(safe_parse(text, scope, WM_TRANSFORMS), ctx.solver.processor)


def coherent_alpha(ctx: WMEvalContext) -> Symbol:
    """Coherent amplitude symbol of the strong driving field (alpha_0 for dc, alpha_2 for fc)."""
    return AMPLITUDES[drive_alpha(ctx.proc)]


def parse_number(text: str):
    """Exact SymPy number of a text such as 0.5, pi/2, 1+2i or 3j."""
    try:
        v = safe_parse(re.sub(r'(?<=[\d.])\s*(pi|[ij])\b', r'*\1', text.strip()),
                       {**CONSTANTS, 'j': I}, NUMBER_TRANSFORMS)
        z = complex(v.evalf())
    except (TypeError, ValueError, SyntaxError, AttributeError, SympifyError) as e:
        raise ValueError(f'"{text}" is not a number') from e
    if z != z or abs(z) == float('inf'):
        raise ValueError(f'"{text}" is not finite')
    return v

