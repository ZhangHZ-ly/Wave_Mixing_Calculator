"""
Results of Tab 3 kept by the backend: the saved expressions (by definition id) and the latest
result of each workspace, recorded for saving to the table and its exponential form.
"""
from __future__ import annotations
from typing import Any, Dict, Optional

from cas_qwm.parametric_multimode import WMSolver, WMWrapper
from sympy.core.singleton import S
from sympy.functions.elementary.exponential import exp

from ..common import display_latex
from .parsing import WMEvalContext, as_order, order_text
from .transforms import compute_val_leading_order

__all__ = ['WM_VARIABLES', 'saved_wrapper', 'save_wm_variable', 'LATEST', 'record_result', 'clear_latest',
           'save_latest_variable', 'exp_latex']

# saved Tab 3 expressions by definition id
WM_VARIABLES: Dict[str, WMWrapper] = {}

# latest results by workspace: 'tab3' (main area), 'tab3_assert' (under assertions), 'tab3_plot'
# (Plot Output expression)
LATEST: Dict[str, Dict[str, Any]] = {'tab3': {}, 'tab3_assert': {}, 'tab3_plot': {}}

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


def record_result(ctx: WMEvalContext, val_t: WMWrapper, val_g: WMWrapper, order: int, use_gain: bool,
                  workspace: str) -> Dict[str, Any]:
    """
    The rendered time / gain results, the leading order, the accuracy order and whether the
    default modes remain, recorded as the latest result of `workspace` (for saving to the table).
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
    store = LATEST[workspace]
    store.clear()
    store.update({'val_t': val_t, 'val_g': val_g, 'solver': s, 'order': res_order, 'disp_subs': ctx.disp_subs})
    return {
        'latex': latex_g if use_gain else latex_t, 'latex_t': latex_t, 'latex_g': latex_g,
        'leading_order': order_text(leading_order), 'order': order_text(res_order), 'sol_len': len(s),
        'warnings': ctx.warnings, 'process': ctx.proc, 'single_mode': bool(ctx.single_mode),
        'degenerate': ctx.degenerate,
        'has_default_ops': any(sym.name in _DEFAULT_MODES for sym in val_t.expr.free_symbols),
    }


def clear_latest(workspace: str) -> None:
    LATEST[workspace].clear()


def save_latest_variable(workspace: str, def_id: str) -> Optional[WMWrapper]:
    """Saves the latest result of a Tab 3 workspace ('tab3', 'tab3_assert' or 'tab3_plot') as a saved expression."""
    store = LATEST[workspace]
    if not store:
        return None
    return save_wm_variable(def_id, store['val_t'], store['solver'], order=store['order'])


def exp_latex(use_gain: bool = False, workspace: str = 'tab3_assert') -> str:
    """
    Cached LaTeX of the latest result of `workspace` ('tab3_assert' or 'tab3_plot') in exponential
    form (the gain form is rewritten itself, i.e. after t -> g).
    """
    store = LATEST[workspace]
    if not store:
        raise ValueError('No result available: please calculate first.')
    key = 'val_g' if use_gain else 'val_t'
    cache = store.setdefault('exp', {})
    if key not in cache:
        cache[key] = store[key].expr.rewrite(exp).expand()
    return display_latex(cache[key], store['disp_subs'])
