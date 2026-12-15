"""
Evaluation of Tab 3 inputs: the saved expressions they refer to (held, or rebuilt from their
source inputs), input-state assertions, cascaded stages and assigned parameter values.
"""
from __future__ import annotations
from dataclasses import replace
from typing import Any, Dict, List, Optional, Set, Tuple

from cas_qwm.parametric_multimode import WMWrapper

from ..common import order_by_refs, ref_symbols, validated_name
from .cascaded import cascade_stage
from .parsing import WMEvalContext, as_order, build_context, effective_degenerate, parse_input, parse_number, \
    referenced_expressions
from .results import WM_VARIABLES, record_result, save_wm_variable
from .transforms import apply_assertions

__all__ = ['ASSERTION_KEYS', 'cascade_config', 'prepare_evaluation', 'evaluate_context', 'replay_assertions',
           'assign_values', 'eval_wave_mixing']

# keys of an assertion configuration besides 'order', 'cascade' ({symbol, phases}) and the
# assigned values 'subs' ({symbol name: number text}) with their LaTeX 'labels'
ASSERTION_KEYS = ('coherent_drive', 'vacuum_signal', 'vacuum_other_weak', 'seed_mode', 'seed_vac_c', 'seed_observed')


def cascade_config(symbol: Optional[str], phases: Optional[List[str]]) -> Optional[Dict[str, Any]]:
    """Cascaded stage {symbol, phases} of a request, or None without a cascade time."""
    return {'symbol': symbol, 'phases': list(phases or [])} if symbol else None


def _seeded_split(text: str, named_expressions: List[Dict[str, Any]], process: str, single_mode: bool,
                  degenerate: bool) -> Tuple[Set[str], Set[str], List[Dict[str, Any]]]:
    """
    Seeded expressions of multimode processing in single-mode processing: no modes are left besides
    the seeded ones; the seed keeps its degeneracy, which must be that of the preset (the expressions
    of the other one are left out, and must not be referenced). Returns (ids of the seeded multimode
    expressions, ids evaluated again (degenerate seeds, not convertible), the expressions kept).
    """
    if not single_mode:
        return set(), set(), named_expressions
    seeded_mm, other_deg = set(), set()
    for ne in named_expressions:
        seed = (ne.get('assertion') or {}).get('seed_mode')
        if seed is not None and not ne.get('single_mode'):
            (seeded_mm if (process == 'twm_dc' and int(seed) == 0) == degenerate else other_deg).add(ne['id'])
    for ne in referenced_expressions(text, named_expressions):
        if ne['id'] in other_deg:
            kind = 'degenerate' if degenerate else 'non-degenerate'
            raise ValueError(
                f"Seeded expression '{ne.get('name') or ne.get('source_input')}' has a "
                f"{'non-degenerate' if degenerate else 'degenerate'} seed, incompatible with the "
                f"current {kind} single-mode preset.")
    return seeded_mm, (seeded_mm if degenerate else set()), [ne for ne in named_expressions if ne['id'] not in other_deg]


def _bind_saved(ctx: WMEvalContext, named_expressions: List[Dict[str, Any]], seeded_mm: Set[str],
                direct: Set[str]) -> None:
    """
    Binds the saved expressions in the namespace of ctx: the held object of each definition, or its
    source input evaluated again with the definitions (saved expressions, symbols) it was saved with
    (and its assertions or cascaded stage); the table names are bound to their current definitions.
    """
    s, single_mode, degenerate = ctx.solver, ctx.single_mode, ctx.degenerate
    base_dict = dict(ctx.local_dict)
    built: Dict[str, WMWrapper] = {}
    for ne in order_by_refs(named_expressions):
        ne_name = validated_name(ne, 'expression') if ne.get('name') else None
        is_direct = ne['id'] in direct
        w_ne = None if is_direct else WM_VARIABLES.get(ne['id'])
        is_new = w_ne is None
        cfg = ne.get('assertion')
        vacant = ne['id'] in seeded_mm
        replay_mm = vacant and not is_direct
        if is_new:
            ne_str = (ne.get('source_input') or '').strip()
            if not ne_str:
                continue
            refs = ne.get('refs', {})
            syms = ref_symbols(refs, ctx.symbol_defs)
            scope = {**base_dict, **{n: WMWrapper.from_val(o, s.processor) for n, o in syms.items()},
                     **{n: built[r] for n, r in refs.items() if r in built}}
            sym_defs = [*(d for d in ctx.symbols if d.get('name') not in syms),
                        *({**ctx.symbol_defs[refs[n]], 'name': n} for n in syms)]
            try:
                w_ne = parse_input(ne_str, ctx, scope)
                if cfg:  # asserted expression: its assertions are applied again
                    w_ne = replay_assertions(replace(ctx, val=w_ne, local_dict=scope, symbols=sym_defs,
                                                     single_mode=single_mode and not replay_mm), cfg)
                elif ne.get('cascade'):  # its cascaded stage, applied again
                    casc = ne['cascade']
                    w_ne = evaluate_context(replace(ctx, val=w_ne, local_dict=scope, symbols=sym_defs),
                                            int(casc.get('order', 1)), {'cascade': casc})[0]
            except Exception as e:
                raise ValueError(f"Failed to evaluate named expression '{ne_name or ne_str}': {e}")
        # a value without an accuracy of its own takes the recorded order of the table entry
        if w_ne.is_exact and ne.get('order') is not None:
            w_ne = w_ne.with_order(as_order(ne['order']))
        if is_new:
            rec = ne.get('order')
            if rec is not None and not w_ne.is_exact and w_ne.order < as_order(rec):
                # not kept, so that it is rebuilt when needed
                ctx.warnings.append(
                    f"Saved expression '{ne_name or ne_str}' was rebuilt from its source input "
                    f"(not held by the backend) only up to order {w_ne.order}, below its "
                    f"recorded order {rec}.")
            elif not is_direct:
                save_wm_variable(ne['id'], w_ne, s, order=None if w_ne.is_exact else w_ne.order)
        if single_mode and not (is_new and cfg and not replay_mm):  # replayed assertions convert it
            w_ne = w_ne.assert_mode_number(not vacant, degenerate)
        built[ne['id']] = w_ne
        if ne_name:
            ctx.local_dict[ne_name] = w_ne


def prepare_evaluation(
    text: str,
    order: int,
    symbols: List[Dict[str, Any]],
    operators: List[Dict[str, Any]],
    mm_operators: List[Dict[str, Any]],
    named_expressions: List[Dict[str, Any]],
    process: str = 'twm_dc',
    mismatch: bool = False,
    single_mode: bool = False,
    degenerate: bool = False,
) -> WMEvalContext:
    """
    WMEvalContext of a Tab 3 input parsed with the saved expressions it refers to (see build_context;
    degenerate is effective only with single_mode in down-conversion).
    """
    degenerate = effective_degenerate(single_mode, degenerate, process)
    seeded_mm, direct, named_expressions = _seeded_split(text, named_expressions, process, single_mode, degenerate)
    # the input and, to their recorded orders, the saved expressions to rebuild set the evolved order
    targets = [(text, as_order(order))]
    for ne in named_expressions:
        src = (ne.get('source_input') or '').strip()
        if src and (ne['id'] not in WM_VARIABLES or ne['id'] in direct):
            targets.append((src, as_order(ne['order'] if ne.get('order') is not None else order)))
    ctx = build_context(targets, symbols, operators, mm_operators, named_expressions, process=process,
                        mismatch=mismatch, single_mode=single_mode, degenerate=degenerate)
    _bind_saved(ctx, named_expressions, seeded_mm, direct)
    try:
        ctx.val = parse_input(text, ctx)
    except Exception as e:
        raise ValueError(f"Calculation failed: {e}")
    return ctx


def evaluate_context(ctx: WMEvalContext, order: int, cfg: Optional[Dict[str, Any]] = None) -> Tuple[WMWrapper, WMWrapper]:
    """(time form, gain form) of a parsed input under the assertion configuration cfg (with its cascaded stage)."""
    cfg = cfg or {}
    val, times = ctx.val, ()
    if cfg.get('cascade'):
        val, t_sym = cascade_stage(ctx, order, cfg['cascade'])
        times = (t_sym,)
    return apply_assertions(val, ctx, order, cfg, times)


def assign_values(val: WMWrapper, subs: Dict[str, str]) -> WMWrapper:
    """Value with parameters assigned by name ({str(symbol): number text})."""
    syms = {str(s): s for s in val.expr.free_symbols}
    rep = {syms[k]: parse_number(v) for k, v in subs.items() if k in syms}
    return val.apply(lambda e: e.xreplace(rep), on_npf=True) if rep else val


def replay_assertions(ctx: WMEvalContext, cfg: Dict[str, Any]) -> WMWrapper:
    """Asserted expression rebuilt from its source input (ctx.val): its assertions and assigned values applied again."""
    val_t, _ = evaluate_context(ctx, int(cfg.get('order', 1)), cfg)
    return assign_values(val_t, cfg.get('subs') or {})


def eval_wave_mixing(
    text: str,
    order: int,
    use_gain: bool,
    symbols: List[Dict[str, Any]],
    operators: List[Dict[str, Any]],
    mm_operators: List[Dict[str, Any]],
    named_expressions: List[Dict[str, Any]],
    process: str = 'twm_dc',
    mismatch: bool = False,
    single_mode: bool = False,
    degenerate: bool = False,
    assertions: Optional[Dict[str, Any]] = None,
    cascade: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates a Tab 3 input (see record_result for the result, kept under its result id),
    optionally under the input-state assertions {coherent_drive, vacuum_signal, vacuum_other_weak,
    seed_mode, seed_vac_c, seed_observed} (see apply_assertions) and evolved for a further time in a
    cascaded stage {symbol, phases} (phases (phi_0, phi_1, phi_2): real numbers or symbols, '' for 0).
    """
    ctx = prepare_evaluation(text, order, symbols, operators, mm_operators, named_expressions,
                             process=process, mismatch=mismatch, single_mode=single_mode, degenerate=degenerate)
    val_t, val_g = evaluate_context(ctx, order, {**(assertions or {}), 'cascade': cascade})
    return record_result(ctx, val_t, val_g, order, use_gain)
