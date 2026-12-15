"""
Transforms of Tab 3 results: time to gain (t_to_g), the leading order of a result and the
input-state assertions (apply_assertions), with the check of assertions mixed in an input.
"""
from __future__ import annotations
from typing import Any, Dict, Iterable, List, Optional, Tuple

from cas_qwm.op_pattern import BosonNum
from cas_qwm.pattern_perturb import PF
from cas_qwm.pattern_perturb.pattern_form import _ps, bn_simp
from cas_qwm.parametric_multimode import WMWrapper
from cas_qwm.parametric_multimode.sym_sol_wrapped.wm_processor import unify_radicand
from cas_qwm.wm_variables import a_p, a_i, t_, nlc, pm, alpha_0, alpha_2, betas, gain, g_hat
from sympy.core.expr import Expr
from sympy.core.singleton import S
from sympy.core.symbol import Dummy
from sympy.core.traversal import bottom_up
from sympy.functions.elementary.complexes import Abs
from sympy.functions.elementary.exponential import exp

from .parsing import WMEvalContext, coherent_alpha, mentions, seed_amplitudes

__all__ = ['t_to_g', 'compute_val_leading_order', 'apply_assertions', 'assertion_conflicts']


def t_to_g(
    obj,
    process: str = 'twm_dc',
    mismatch: bool = False,
    coherent: bool = False,
    alpha=None,
):
    r"""
    Convert time variable t_ to parametric gain (operator \hat{g} / gc or scalar g / gc)
    and simplify expressions involving the driving field.
    Supports Three-Wave Mixing ('twm_dc', 'twm_fc') and Four-Wave Mixing ('fwm').
    """
    is_dc = process != 'twm_fc'
    nd = BosonNum(a_p.name if is_dc else a_i.name)

    if process == 'fwm':
        gc = S.Half * (pm * (-pm + 4 * nlc * nd)) ** S.Half if mismatch else nlc * nd
    elif mismatch:
        gc = S.Half * (4 * nlc**2 * nd - pm**2)**S.Half if is_dc else S.Half * (4 * nlc**2 * nd + pm**2)**S.Half
    else:
        gc = nlc * nd ** S.Half

    if coherent:
        nd_drive = Abs((alpha_0 if is_dc else alpha_2) if alpha is None else alpha) ** 2
        gc = gc.subs({nd: nd_drive})
        if process != 'fwm' and not mismatch:
            gc = _ps(gc)
        g_sym, extra_subs = gain, {nd: nd_drive}
    else:
        g_sym, extra_subs = g_hat, {}

    inv_gc = bottom_up(1 / gc, _ps)
    sub_dict = {t_: g_sym * inv_gc, **extra_subs}

    if process == 'fwm' and mismatch:
        # all powers of the radicand of gc take its form, so that gc t -> g cancels
        rad = (2 * gc) ** 2

        # the self-phase-modulation phases exp(±i nlc N t) keep t (in g they would carry 1/gc)
        def f(expr):
            spm = {a: Dummy() for a in expr.atoms(exp) if a.has(t_) and not a.has(pm)}
            back = {d: a.subs(extra_subs) for a, d in spm.items()}
            e = expr.xreplace(spm).subs(extra_subs)
            e = unify_radicand(e, rad).subs(sub_dict)
            return bn_simp(e).xreplace(back)
    else:
        f = lambda expr: bn_simp(expr.subs(sub_dict))
    return obj.apply(f, on_npf=True) if hasattr(obj, 'apply') else f(obj)


def compute_val_leading_order(val: Any, s, process: str):
    """Exact leading perturbation order of a calculated WMWrapper result `val`."""
    pe = s.pe

    def _sub_t_for_order(expr_t: Expr) -> Expr:
        if not expr_t.has(t_):
            return expr_t
        gc_eff = (nlc * s.nd) if (process == 'fwm' and not expr_t.has(pm)) else s.gc
        return expr_t.xreplace({t_: gain / gc_eff})

    w_sub = WMWrapper.from_val(val, s.processor).apply(_sub_t_for_order, on_npf=True)
    if w_sub.b_left is None:
        groups = [(0, w_sub.dict_repr.values())]
    else:
        groups = [(pe.leading_order(b)[1], d.values()) for b, d in w_sub.dict_repr.items()]
    orders: List[Any] = []
    for b_ord, pfs in groups:
        for p in pfs:
            try:
                o = pe.lo_pf(p)[1]
                if o is not S.Infinity:
                    orders.append(o + b_ord)
            except Exception:
                pass
    try:
        return min(orders) if orders else S.Zero
    except Exception:
        return S.Zero


def apply_assertions(val, ctx: WMEvalContext, order: int, cfg: Dict[str, Any], times: Tuple = ()) -> Tuple:
    """
    Evaluates `val` (parsed in ctx) under the input-state assertions of `cfg` and returns its
    time and gain representations (val_t, val_g):
    - coherent_drive: strong driving field input is in coherent state |alpha>, with the
      amplitude symbol coherent_alpha(ctx)
    - vacuum_signal: signal field (a_1) input is in vacuum |0>
    - vacuum_other_weak: remaining weak field (a_2 if dc else a_0) input is in vacuum |0>
    Without any assertion, the result is expanded to the given order and simplified
    by product-to-sum grouping of the functions of t and, separately, of each further
    time variable in `times` (cascaded systems).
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
        # the amplitudes of the table (with their assumptions)
        amps = {b: a for b, a in zip(betas, seed_amplitudes(ctx)) if a != b}
        if amps:
            val = val.apply(lambda e: e.xreplace(amps), on_npf=True)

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
        return val_t, t_to_g(val_t, process=proc, mismatch=mismatch, coherent=True, alpha=alpha)

    ts = tuple(dict.fromkeys((t_, *times)))

    def _postprocess_pf(pf_item: PF) -> PF:
        if not pf_item:
            return pf_item
        if order >= 0:
            return pf_item.apply(lambda t: p.p2s(t, ts, simp=p.n_simp))
        return pf_item.apply(p.n_simp)

    val = val.expand(order)
    if proc == 'fwm' and not mismatch:
        val = s._zq(val)
    if mismatch:
        # one form of the radicand of gc (= 4 gc^2), so that its powers merge in the simplification
        rad = (2 * s.gc) ** 2
        val = val.apply(lambda e: unify_radicand(e, rad), on_npf=True)
    val = val.apply(_postprocess_pf)
    if single_mode:
        val = val.assert_mode_number(degenerate=degenerate)
    return val, t_to_g(val, process=proc, mismatch=mismatch)


def _assertion_key(cfg: Dict[str, Any], single_mode: bool) -> Optional[tuple]:
    weak_vac = not (cfg.get('seed_mode') is not None and single_mode)
    key = (bool(cfg.get('coherent_drive')), weak_vac and bool(cfg.get('vacuum_signal')),
           weak_vac and bool(cfg.get('vacuum_other_weak')))
    return key if any(key) else None


def assertion_conflicts(text: str, named_expressions: List[Dict[str, Any]],
                        operator_names: Iterable[str], process: str) -> List[Dict[str, Any]]:
    """
    Asserted expressions entered in `text` together with content under no assertions (operators,
    saved expressions of operators) or with asserted expressions of another configuration.
    Seeding is not compared: expressions asserted only by seeding count as unasserted ones.
    Returns [{name, kind}] of all the mixed items ([] if there is no such mixing), kind 'asserted'
    (with its `assertion` configuration, `process` and `single_mode`), 'seeded' (seeding only),
    'saved' (a saved expression of operators without assertions) or 'operator'.
    """
    named = [ne for ne in named_expressions if mentions(text, ne.get('name'))]
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for ne in named:
        cfg = ne.get('assertion')
        if cfg:
            sm = bool(ne.get('single_mode'))
            key = _assertion_key(cfg, sm)
            entry = ({'name': ne['name'], 'kind': 'asserted', 'assertion': cfg,
                      'process': ne.get('process') or process, 'single_mode': sm}
                     if key else {'name': ne['name'], 'kind': 'seeded'})
            groups.setdefault(key, []).append(entry)
        elif ne.get('has_default_ops'):
            groups.setdefault(None, []).append({'name': ne['name'], 'kind': 'saved'})
    named_names = {ne['name'] for ne in named}
    for name in dict.fromkeys(('a_0', 'a_1', 'a_2', 'N_', 'MMN', 'MMN2', *operator_names)):
        if name not in named_names and mentions(text, name):
            groups.setdefault(None, []).append({'name': name, 'kind': 'operator'})
    if len(groups) > 1 and any(k is not None for k in groups):
        return [e for entries in groups.values() for e in entries]
    return []
