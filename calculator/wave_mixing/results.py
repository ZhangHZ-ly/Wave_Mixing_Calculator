"""
Results of Tab 3 kept by the backend: the saved expressions (by definition id) and the evaluated
results (by result id), recorded for saving to the table and their exponential form.
"""
from __future__ import annotations
from collections import OrderedDict
from typing import Any, Dict, Optional

from cas_qwm.parametric_multimode import WMSolver, WMWrapper
from sympy.core.singleton import S
from sympy.functions.elementary.exponential import exp

from ..common import display_latex, keep_result
from .parsing import WMEvalContext, as_order, order_text
from .transforms import compute_val_leading_order

__all__ = ['WM_VARIABLES', 'saved_wrapper', 'save_wm_variable', 'RESULTS', 'record_result',
           'save_result_variable', 'exp_latex']

# saved Tab 3 expressions by definition id
WM_VARIABLES: Dict[str, WMWrapper] = {}

# evaluated results by result id (the least recently recorded dropped)
RESULTS: 'OrderedDict[str, Dict[str, Any]]' = OrderedDict()

_DEFAULT_MODES = frozenset(('a_0', 'a_1', 'a_2'))


def saved_wrapper(val: Any, solver: WMSolver, order: Any = None) -> WMWrapper:
    """A value as kept for a saved expression, of accuracy `order` (the recorded one, or its own if lower)."""
    w = WMWrapper.from_val(val, solver.processor)
    if order is not None and not w.is_exact:
        order = min(as_order(order), w.order)
    elif order is None:
        order = w.order
    return WMWrapper(w.processor, dict(w.dict_repr), w.b_left, order)


def save_wm_variable(def_id: str, val: Any, solver: WMSolver, order: Any = None) -> WMWrapper:
    WM_VARIABLES[def_id] = w = saved_wrapper(val, solver, order)
    return w


def record_result(ctx: WMEvalContext, val_t: WMWrapper, val_g: WMWrapper, order: int,
                  use_gain: bool) -> Dict[str, Any]:
    """
    The rendered time / gain results, the leading order, the accuracy order and whether the
    default modes remain, recorded under the returned `result_id` (for saving to the table).
    The accuracy order follows the product rule of WMWrapper (the referenced variables entering
    with their recorded orders), so it may fall below the preset `order`.
    """
    s = ctx.solver
    res_order = order if val_t.is_exact else min(val_t.order, order)
    latex_t = display_latex(val_t.expr, ctx.disp_subs)
    latex_g = display_latex(val_g.expr, ctx.disp_subs)
    try:
        leading_order = compute_val_leading_order(val_t, s, ctx.proc)
    except Exception:
        leading_order = S.Zero
    # with the orders of the evaluation (a copy of its PE without caches), set again when saved
    rid = keep_result(RESULTS, {'val_t': val_t, 'val_g': val_g, 'solver': s, 'order': res_order,
                                'disp_subs': ctx.disp_subs, 'pe': s.processor.pe.copy()})
    return {
        'result_id': rid,
        'latex': latex_g if use_gain else latex_t, 'latex_t': latex_t, 'latex_g': latex_g,
        'leading_order': order_text(leading_order), 'order': order_text(res_order), 'sol_len': len(s),
        'warnings': ctx.warnings, 'process': ctx.proc, 'single_mode': bool(ctx.single_mode),
        'degenerate': ctx.degenerate,
        'has_default_ops': any(sym.name in _DEFAULT_MODES for sym in val_t.expr.free_symbols),
    }


def save_result_variable(result_id: str, def_id: str) -> Optional[WMWrapper]:
    """Saves a recorded result as a saved expression (None if the result is no longer kept)."""
    store = RESULTS.get(result_id)
    if store is None:
        return None
    store['solver'].processor.pe = store['pe'].copy()
    return save_wm_variable(def_id, store['val_t'], store['solver'], order=store['order'])


def exp_latex(result_id: str, use_gain: bool = False) -> str:
    """
    Cached LaTeX of a recorded result in exponential form (the gain form is rewritten itself,
    i.e. after t -> g).
    """
    store = RESULTS.get(result_id)
    if store is None:
        raise ValueError('The result is no longer kept: please calculate again.')
    key = 'val_g' if use_gain else 'val_t'
    cache = store.setdefault('exp', {})
    if key not in cache:
        cache[key] = store[key].expr.rewrite(exp).expand()
    return display_latex(cache[key], store['disp_subs'])
