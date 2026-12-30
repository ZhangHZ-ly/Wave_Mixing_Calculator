"""
Results of Tab 3 kept by the backend: the saved expressions (by definition id) and the evaluated
results (by result id), recorded for saving to the table and for their other display forms.
"""
from __future__ import annotations
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

from cas_qwm.parametric_multimode import WMSolver, WMWrapper
from cas_qwm.wm_variables import g_hat, gain, t_
from sympy.core.singleton import S
from sympy.functions.elementary.exponential import exp

from ..common import display_latex, keep_result
from ..stored import pack, unpack
from .entries import get_wm_solver
from .orders import as_order, order_text
from .parsing import WMEvalContext

__all__ = ['WM_VARIABLES', 'saved_wrapper', 'save_wm_variable', 'pack_wm', 'unpack_wm', 'RESULTS',
           'record_result', 'save_result_variable', 'form_latex']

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


_SOLVER_KEYS = (('twm_dc', False), ('twm_dc', True), ('twm_fc', False), ('twm_fc', True), ('fwm', False))


def pack_wm(w: WMWrapper) -> str:
    """Stored form of a saved expression (see calculator.stored)."""
    k = next(k for k, key in enumerate(_SOLVER_KEYS) if get_wm_solver(*key).processor is w.processor)
    return pack((k, w.dict_repr, w.b_left, w.order))


def unpack_wm(text: str) -> WMWrapper:
    """Saved expression of its stored form (ValueError if invalid)."""
    data = unpack(text)
    if not (isinstance(data, tuple) and len(data) == 4 and data[0] in range(len(_SOLVER_KEYS))
            and isinstance(data[1], dict) and data[2] in (None, True, False)):
        raise ValueError('Invalid stored expression')
    k, dr, b_left, order = data
    return WMWrapper(get_wm_solver(*_SOLVER_KEYS[k]).processor, dr, b_left, order, truncate=False)


def record_result(ctx: WMEvalContext, val_t: WMWrapper, gain_form: Callable[[], WMWrapper], order: int,
                  use_gain: bool) -> Dict[str, Any]:
    """
    The rendered time / gain results, the leading order, the accuracy order and whether the
    default modes remain, recorded under the returned `result_id` (for saving to the table).
    Only the time form is kept; `gain_form` derives the gain form from it.
    The accuracy order follows the product rule of WMWrapper (the referenced variables entering
    with their recorded orders), so it may fall below the preset `order`.
    """
    s = ctx.solver
    res_order = order if val_t.is_exact else min(val_t.order, order)
    latex_t = display_latex(val_t.expr, ctx.disp_subs)
    latex_g = display_latex(gain_form().expr, ctx.disp_subs)
    leading_order = val_t.lo  # a vanishing result: order 0
    if leading_order is S.Infinity:
        leading_order = S.Zero
    rid = keep_result(RESULTS, {'val_t': val_t, 'gain_form': gain_form, 'solver': s, 'order': res_order,
                                'mismatch': ctx.mismatch, 'disp_subs': ctx.disp_subs})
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
    return save_wm_variable(def_id, store['val_t'], store['solver'], order=store['order'])


def form_latex(result_id: str, form: str, use_gain: bool = False) -> str:
    """
    LaTeX of a recorded result (time or gain form) with its hyperbolic / trigonometric functions
    as sums of functions of multiple angles ('sum') or as exponentials ('exp').
    """
    store = RESULTS.get(result_id)
    if store is None:
        raise ValueError('The result is no longer kept: please calculate again.')
    val, s = store['gain_form']() if use_gain else store['val_t'], store['solver']
    if form == 'exp':
        expr = val.expr.rewrite(exp).expand()
    else:
        rad = (2 * s.gc) ** 2 if store['mismatch'] else None
        expr = val.apply(lambda e: s.processor.time_simp(e, (t_, gain, g_hat), rad, True)).expr
    return display_latex(expr, store['disp_subs'])
