"""
Cascaded wave-mixing evolution for Tab 3: the calculated expression, written in the t = 0 input
operators a_0, a_1, a_2, evolved for a further time t_c (cas_qwm `cascade`), each input operator
carrying an optional real phase phi_k (a_k -> exp(i phi_k) a_k(t_c); the multimode COPs take the
phases of their two modes, i.e. the phases are assumed to be the same for all the modes of a field).
"""
from __future__ import annotations
import threading
from collections import OrderedDict
from typing import Any, Dict, Tuple

from cas_qwm.parametric_multimode import WMWrapper, cascade
from cas_qwm.wm_variables import t_
from sympy.core.expr import Expr
from sympy.core.numbers import I
from sympy.core.singleton import S
from sympy.core.symbol import Dummy, Symbol
from sympy.core.sympify import sympify
from sympy.functions.elementary.exponential import exp

from ..common import is_valid_variable_name, lru_put, symbol_object
from .entries import builtin_symbol_key
from .parsing import WMEvalContext, parse_number

__all__ = ['tc', 'evo_cache', 'cascade_evolve', 'resolve_cascade_symbol', 'resolve_cascade_phase',
           'cascade_stage']

tc = Dummy('t_c', dummy_index=1, real=True)  # further evolution time of the cascaded stage (fixed index)
# {(solver, phases, degenerate): cache of cas_qwm cascade}, the least recently used dropped beyond _EVO_CAP
evo_cache: 'OrderedDict[tuple, dict]' = OrderedDict()
_EVO_CAP = 16
_evo_lock = threading.Lock()


def _evo_cache(key: tuple) -> dict:
    with _evo_lock:
        c = evo_cache.get(key)
        return lru_put(evo_cache, key, {} if c is None else c, _EVO_CAP)


def cascade_evolve(ctx: WMEvalContext, order: int, phases=(S.Zero, S.Zero, S.Zero)) -> WMWrapper:
    """
    Evolves the parsed expression of ctx for a further time t_c (the Dummy `tc`), with the
    real phases (phi_0, phi_1, phi_2) of the input operators (a_k -> exp(i phi_k) a_k(t_c)),
    retaining terms up to the given absolute perturbative order. With degenerate processing,
    the evolved operators are those of the degenerate single mode a_1 (phase phi_1).
    """
    s = ctx.solver
    phases = tuple(sympify(ph) for ph in phases)
    degenerate = bool(ctx.degenerate)

    def sol(k):
        ws = getattr(s, 'evolved_ops', s.get_sol)(k)
        if degenerate:
            ws = tuple(w.assert_mode_number(degenerate=True) for w in ws)
        return tuple(w.apply(lambda e, f=exp(I * ph): e * f, on_npf=True) if ph != 0 else w
                     for w, ph in zip(ws, phases))

    return cascade(ctx.val, sol, order, t=tc, cache=_evo_cache((s, phases, degenerate)))


def _user_symbol(name: str, ctx: WMEvalContext, label: str) -> Symbol:
    """
    The user-defined commutative symbol `name` of the table; names of built-in parameters, other
    preset objects and defined expressions / operators, and names not in the table are rejected.
    """
    kind, d = ctx.entries.get(name, (None, None))
    if kind == 'symbol':
        if builtin_symbol_key(d):
            raise ValueError(f"{label} '{name}' conflicts with a built-in parameter.")
        return symbol_object(d)
    if name in ctx.local_dict:
        raise ValueError(f"{label} '{name}' conflicts with a preset object or a defined expression / operator.")
    raise ValueError(f"{label} '{name}' is not defined: add it to the table as a commutative symbol.")


def resolve_cascade_symbol(name: str, ctx: WMEvalContext) -> Expr:
    """
    Returns the symbol substituted for t_c: the time t or a user-defined commutative symbol
    (see _user_symbol).
    """
    name = (name or '').strip()
    if getattr(ctx.local_dict.get(name), '_is_t', False):
        return t_
    valid, err_msg = is_valid_variable_name(name)
    if not valid:
        raise ValueError(f"Invalid cascaded evolution time: {err_msg}")
    return _user_symbol(name, ctx, 'Cascaded evolution time')


def resolve_cascade_phase(text: str, ctx: WMEvalContext, k: int) -> Expr:
    """
    Returns the phase phi_k of the input operator a_k in the cascaded system: a real numeric
    expression (e.g. 0, -1.5, pi/2) or a user-defined real commutative symbol (empty: 0; see
    _user_symbol); non-real symbols are rejected.
    """
    text = (text or '').strip()
    if not text:
        return S.Zero
    label = f'Phase phi_{k}'
    if is_valid_variable_name(text)[0] and text not in ('pi', 'E'):
        sym = _user_symbol(text, ctx, label)
        if not sym.is_real:
            raise ValueError(f"{label} '{text}' must be a real symbol (set it as real, "
                             f"integer, nonnegative or positive).")
        return sym
    try:
        val = parse_number(text)
    except ValueError:
        raise ValueError(f"{label} '{text}' is neither a number nor a symbol name.") from None
    if val.is_real is not True:
        raise ValueError(f"{label} '{text}' must be a real number or a real symbol.")
    return val


def cascade_stage(ctx: WMEvalContext, order: int, cascade: Dict[str, Any]) -> Tuple[WMWrapper, Expr]:
    """
    The parsed expression of ctx evolved for a further time in a cascaded stage
    {symbol, phases} (see resolve_cascade_symbol, resolve_cascade_phase), and its time symbol.
    """
    t_sym = resolve_cascade_symbol(cascade['symbol'], ctx)
    phases = tuple(resolve_cascade_phase(ph, ctx, k)
                   for k, ph in enumerate((list(cascade.get('phases') or []) + ['', '', ''])[:3]))
    return cascade_evolve(ctx, order, phases).apply(lambda e: e.xreplace({tc: t_sym}), on_npf=True), t_sym
