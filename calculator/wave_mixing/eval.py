"""
Evaluation of Tab 3 inputs: the saved expressions they refer to (held, or rebuilt from their
source inputs), input-state assertions, the gain form, cascaded stages and assigned parameter values.
"""
from __future__ import annotations
from dataclasses import replace
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from cas_qwm.parametric_multimode import WMWrapper
from cas_qwm.pattern_perturb.pattern_form import _ps
from cas_qwm.wm_variables import t_, nlc
from sympy.core.traversal import bottom_up
from sympy.functions.elementary.complexes import Abs

from ..common import order_by_refs, validated_name
from ..stored import StoredMissing, new_stored
from .cascaded import cascade_stage
from .checks import referenced_expressions
from .entries import effective_degenerate, saved_entries, table_entries
from .orders import as_order
from .parsing import WMEvalContext, build_context, coherent_alpha, parse_input, parse_number
from .results import WM_VARIABLES, pack_wm, record_result, save_wm_variable, unpack_wm

__all__ = ['ASSERTION_KEYS', 'cascade_config', 'prepare_evaluation', 'apply_assertions', 'evaluate_context', 'gain_form',
           'replay_assertions', 'assign_values', 'eval_wave_mixing']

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
    Binds the saved expressions in the namespace of ctx: the held object of each definition, else
    its stored object (`stored`, kept by the browser), else its source input evaluated again with
    the objects of the entries it referred to when saved (and its assertions or cascaded stage);
    the table names are bound to their current definitions.
    """
    s, single_mode, degenerate = ctx.solver, ctx.single_mode, ctx.degenerate
    built: Dict[str, WMWrapper] = {}
    for ne in order_by_refs(named_expressions):
        ne_name = validated_name(ne, 'expression') if ne.get('name') else None
        is_direct = ne['id'] in direct
        w_ne = None if is_direct else WM_VARIABLES.get(ne['id'])
        if w_ne is None and not is_direct and ne.get('stored'):
            try:
                WM_VARIABLES[ne['id']] = w_ne = unpack_wm(ne['stored'])
            except ValueError as e:
                raise ValueError(f"Saved expression '{ne_name or ne.get('source_input')}': {e}")
        is_new = w_ne is None
        cfg = ne.get('assertion')
        vacant = ne['id'] in seeded_mm
        replay_mm = vacant and not is_direct
        if is_new:
            ne_str = (ne.get('source_input') or '').strip()
            if not ne_str:
                continue
            scope, entries = ctx.saved_scope(ne, built)
            try:
                w_ne = parse_input(ne_str, ctx, scope)
                if cfg:  # asserted expression: its assertions are applied again
                    w_ne = replay_assertions(replace(ctx, val=w_ne, local_dict=scope, entries=entries,
                                                     single_mode=single_mode and not replay_mm), cfg)
                elif ne.get('cascade'):  # its cascaded stage, applied again
                    casc = ne['cascade']
                    w_ne = evaluate_context(replace(ctx, val=w_ne, local_dict=scope, entries=entries),
                                            int(casc.get('order', 1)), {'cascade': casc})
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
                w = save_wm_variable(ne['id'], w_ne, s, order=None if w_ne.is_exact else w_ne.order)
                new_stored(ne['id'], w, pack_wm)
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
    named_expressions: List[Dict[str, Any]],
    process: str = 'twm_dc',
    mismatch: bool = False,
    single_mode: bool = False,
    degenerate: bool = False,
) -> WMEvalContext:
    """
    WMEvalContext of a Tab 3 input parsed with the saved expressions it refers to (see build_context;
    degenerate is effective only with single_mode in down-conversion). Raises StoredMissing for the
    saved expressions neither held nor sent with their stored objects although the browser has them
    (`has_stored`).
    """
    degenerate = effective_degenerate(single_mode, degenerate, process)
    seeded_mm, direct, named_expressions = _seeded_split(text, named_expressions, process, single_mode, degenerate)
    rebuilt = [ne for ne in named_expressions
               if ne['id'] in direct or (ne['id'] not in WM_VARIABLES and not ne.get('stored'))]
    missing = [ne['id'] for ne in rebuilt if ne.get('has_stored') and ne['id'] not in direct]
    if missing:
        raise StoredMissing(missing)
    # the input and, to their recorded orders, the saved expressions to rebuild set the evolved order
    entries, by_id = table_entries(symbols, operators, named_expressions)
    targets = [(text, as_order(order), None)]
    for ne in rebuilt:
        src = (ne.get('source_input') or '').strip()
        if src:
            targets.append((src, as_order(ne['order'] if ne.get('order') is not None else order),
                            saved_entries(ne, by_id, entries)))
    ctx = build_context(targets, symbols, operators, named_expressions, process=process,
                        mismatch=mismatch, single_mode=single_mode, degenerate=degenerate)
    _bind_saved(ctx, named_expressions, seeded_mm, direct)
    try:
        ctx.val = parse_input(text, ctx)
    except Exception as e:
        raise ValueError(f"Calculation failed: {e}")
    return ctx


def apply_assertions(val, ctx: WMEvalContext, order: int, cfg: Dict[str, Any], times: Tuple = ()) -> WMWrapper:
    """
    Evaluates `val` (parsed in ctx) under the input-state assertions of `cfg` as a function of time
    (see gain_form for the gain):
    - coherent_drive: strong driving field input is in coherent state |alpha>, with the
      amplitude symbol coherent_alpha(ctx)
    - vacuum_signal: signal field (a_1) input is in vacuum |0>
    - vacuum_other_weak: remaining weak field (a_2 if dc else a_0) input is in vacuum |0>
    Without any assertion, the result is expanded to the given order and simplified
    as a polynomial in the functions of t and of the further time variables in `times`
    (cascaded systems).
    With ctx.degenerate (single-mode down-conversion, signal = idler = a_1), the value is
    converted to the degenerate single mode first, and either vacuum assertion puts
    the degenerate mode a_1 in vacuum.
    - seed_mode (None: no seeding), seed_vac_c (default True), seed_observed: coherent seeding of
      a separate weak mode |beta_j>, coupled with its partner in vacuum (seed_vac_c) or in |beta_k>;
      see WMWrapper.seeded_separate for the modes (down-conversion: 1 signal, 0 degenerate;
      state transfer: the index of the seeded mode; four-wave mixing: signal). In multimode
      processing, the seeded modes are split from the multimode sums (whose rest keeps n_m)
      and averaged exactly; `seed_observed` makes the single-mode weak-field operators the
      seeded modes themselves, and the vacuum assertions then apply to the remaining modes.
      In single-mode processing, the weak modes themselves are in these states (the vacuum
      assertions of the weak fields are void); a degenerate seed then requires degenerate
      single-mode processing.
    """
    s, proc, mismatch, single_mode, degenerate = ctx.solver, ctx.proc, ctx.mismatch, ctx.single_mode, ctx.degenerate
    p = s.processor
    if degenerate:
        val = val.assert_mode_number(degenerate=True)

    seed_mode, seed_vac_c = cfg.get('seed_mode'), cfg.get('seed_vac_c', True)
    seed_observed = bool(cfg.get('seed_observed'))
    seeding = seed_mode is not None
    if seeding:
        if not single_mode:
            val = val.seeded_separate(seed_mode, seed_vac_c, observed=seed_observed)
        elif degenerate:  # the degenerate single mode a_1 itself is in |beta_1>
            val = val.seeded_separate(1, True, observed=True)
        else:
            if proc == 'twm_dc' and int(seed_mode) == 0:
                raise ValueError('A degenerate seed requires multimode or degenerate '
                                 'single-mode processing')
            val = val.assert_mode_number().seeded_separate(seed_mode, seed_vac_c, observed=True)

    # with seeding in single-mode processing, the weak modes are in the seeded states
    weak_vac = not (seeding and single_mode)
    vac_signal = weak_vac and bool(cfg.get('vacuum_signal'))
    vac_other = weak_vac and bool(cfg.get('vacuum_other_weak'))
    if degenerate:
        vac_modes = ['a_1'] if vac_signal or vac_other else []
    else:
        vac_modes = ['a_1'] * vac_signal + ['a_2' if s.dc else 'a_0'] * vac_other
    if vac_modes:
        val = val.eval_vacuum(vac_modes)

    if cfg.get('coherent_drive'):
        if single_mode:
            val = val.assert_mode_number(degenerate=degenerate)
        alpha = coherent_alpha(ctx)
        val_t = val.eval_coherent(order, alpha)
        if proc == 'fwm' and not mismatch:
            pm_cohr = 2 * nlc * (Abs(alpha) ** 2)
            val_t = val_t.apply(lambda x: bottom_up(x.subs({s.pm: pm_cohr}), _ps), on_npf=True)
        return val_t

    ts = tuple(dict.fromkeys((t_, *times)))

    def _postprocess_pf(pf_item):
        if not pf_item:
            return pf_item
        if order >= 0:
            return pf_item.apply(lambda t: p.time_simp(t, ts, rad))
        return pf_item.apply(p.n_simp)

    rad = (2 * s.gc) ** 2 if mismatch else None
    val = val.expand(order)
    if proc == 'fwm' and not mismatch:
        val = s._zq(val)
    if mismatch:  # one form of the radicand of gc, so that its powers merge in the simplification
        val = s._unify(val)
    val = val.apply(_postprocess_pf)
    if single_mode:
        val = val.assert_mode_number(degenerate=degenerate)
    return val


def gain_form(ctx: WMEvalContext, cfg: Optional[Dict[str, Any]] = None) -> Callable[[WMWrapper], WMWrapper]:
    """
    The conversion of the time form of a result (of the assertion configuration cfg) to the gain
    form: in the gain g of the coherent drive also for expressions of saved expectation values.
    """
    alpha, nd = coherent_alpha(ctx), ctx.solver.processor.nd

    def convert(val):
        coherent = bool(cfg and cfg.get('coherent_drive')) or val.expr.has(alpha) and not val.expr.has(nd)
        return ctx.solver.t2g(val, mismatch=ctx.mismatch, coherent=coherent, alpha=alpha)
    return convert


def evaluate_context(ctx: WMEvalContext, order: int, cfg: Optional[Dict[str, Any]] = None) -> WMWrapper:
    """Time form of a parsed input under the assertion configuration cfg (with its cascaded stage)."""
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
    val_t = evaluate_context(ctx, int(cfg.get('order', 1)), cfg)
    return assign_values(val_t, cfg.get('subs') or {})


def eval_wave_mixing(
    text: str,
    order: int,
    use_gain: bool,
    symbols: List[Dict[str, Any]],
    operators: List[Dict[str, Any]],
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
    ctx = prepare_evaluation(text, order, symbols, operators, named_expressions,
                             process=process, mismatch=mismatch, single_mode=single_mode, degenerate=degenerate)
    cfg = {**(assertions or {}), 'cascade': cascade}
    val_t = evaluate_context(ctx, order, cfg)
    return record_result(ctx, val_t, partial(gain_form(ctx, cfg), val_t), order, use_gain)
