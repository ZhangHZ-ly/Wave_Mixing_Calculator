"""Cascaded stages: an expression of a later stage evolved through an earlier one."""
from __future__ import annotations
from collections import defaultdict
from sympy.core.add import Add
from sympy.core.mul import Mul
from sympy.core.singleton import S
from sympy.core.sympify import sympify
from sympy.functions.elementary.integers import ceiling
from sympy.physics.quantum.boson import BosonOp
from ...op_pattern import BosonNum, BosonPat
from ...pattern_perturb import PF, PF1
from ...wm_variables import t_, nm, a_p, a_s, a_i
from .multimode import MultimodeCOP, MultimodeNum, MultimodeNum2
from .substitution import SubsExpander
from .wm_wrapper import WMWrapper
from .wm_solver import WMSolver

__all__ = ['cascade']

_MODE_INDEX = {a_p.name: 0, a_s.name: 1, a_i.name: 2}
_MODE_ATOMS = (BosonNum, MultimodeNum, MultimodeNum2)


class _Evolver:
    """
    Evolves input-operator objects to the end of an earlier stage, caching the results.

    Every evolved object X of leading order lo_X is truncated at the absolute order
    lo_X + rel, where `rel` is the largest relative accuracy needed by any term
    (target order minus the lowest term order), so that no product carries terms
    beyond the retained order.
    """

    def __init__(self, p, get_sol, t, rel, cache: dict):
        self.p = p
        self.get_sol = get_sol
        self.t = t
        self.rel = sympify(rel)
        self.cache = cache
        self.weak_names = set(p.a[0].names)

    def lo(self, name):
        """Leading order of a single-mode operator of the given mode."""
        return self.p.base_orders.get(name, S.Zero)

    def trunc(self, w: WMWrapper, lo) -> WMWrapper:
        return w.expand(lo + self.rel)

    def _cached(self, key, build):
        if key not in self.cache:
            self.cache[key] = build()
        return self.cache[key]

    @property
    def sol(self) -> tuple:
        def build():
            sol = tuple(self.get_sol())
            if self.t == t_:
                return sol
            return tuple(w.apply(lambda e: e.xreplace({t_: self.t}), on_npf=True) for w in sol)
        return self._cached('sol', build)

    def op(self, b: BosonOp) -> WMWrapper:
        """Single-mode input operator a_k or a_k^dagger, evolved."""
        def build():
            w = self.sol[_MODE_INDEX[b.name]]
            return self.trunc(w if b.is_annihilation else w.adjoint(), self.lo(b.name))
        return self._cached(b, build)

    def cop(self, c: MultimodeCOP) -> WMWrapper:
        """Multimode canonical operator, as the multimode product of its two evolved modes."""
        def build():
            o1, o2 = Mul.make_args(c.mode_expr)
            return self.trunc(self.op(o1) @ self.op(o2), S.Zero)
        return self._cached(c, build)

    def mm_num(self, name) -> WMWrapper:
        """Multimode number operator Σ N_name (zero displacement)."""
        return self._cached(MultimodeNum(name), lambda: self.trunc(
            self.op(BosonOp(name, False)) @ self.op(BosonOp(name)), S.Zero))

    def atom(self, x) -> WMWrapper:
        """Number-like input-operator object appearing in a PF tail."""
        def build():
            if isinstance(x, BosonNum):
                dag, ann = self.op(BosonOp(x.name, False)), self.op(BosonOp(x.name))
                # n_drive is a multimode product; a weak-field BosonNum is single-mode
                prod = dag * ann if x.name in self.weak_names else dag @ ann
                return self.trunc(prod, 2 * self.lo(x.name))
            if isinstance(x, MultimodeNum):
                return self.mm_num(x.name) + x.displacement * nm
            # MultimodeNum2: decomposed into multimode number operators
            coeffs = x.bn_coeffs
            const = sympify(x.mode_expr - Add(*(c * BosonNum(n) for n, c in coeffs.items())))
            return self.p.d_add(*(c * self.mm_num(n) for n, c in coeffs.items()), const * nm)
        return self._cached(x, build)

    def pattern(self, b: BosonPat) -> WMWrapper:
        """Boson pattern a^e1 a^dagger^e2 ... of a PF key, as single-mode products."""
        def build():
            lo = self.lo(b.name)
            res, k = None, 0
            is_ann = bool(b.left_base.is_annihilation)
            for j, e in enumerate(b.exps):
                op = self.op(BosonOp(b.name, is_ann ^ bool(j & 1)))
                for _ in range(int(e)):
                    k += 1  # a partial product of k factors is needed up to order k * lo + rel
                    res = op if res is None else self.trunc(res * op, k * lo)
            return res if res is not None else WMWrapper(self.p, PF1)
        return self._cached(b, build)

    def key(self, k: tuple) -> WMWrapper:
        """Multimode exponent tuple T_k = Π COP^e (alternating)."""
        if k == (None,):
            return WMWrapper(self.p, PF1)
        def build():
            i, *exps = k
            res = WMWrapper(self.p, PF1)
            for e in exps:
                for _ in range(int(e)):
                    res = self.trunc(res @ self.cop(self.p.a[i]), S.Zero)
                i = not i
            return res
        return self._cached(k, build)

    def is_mode_atom(self, x) -> bool:
        return getattr(x, 'name', None) in _MODE_INDEX or isinstance(x, (MultimodeNum, MultimodeNum2))

    def tail(self, tail, order) -> WMWrapper:
        """Evolves a number-operator expression up to the absolute order `order` (see WMProcessor.expand_subs)."""
        atoms = [x for x in tail.atoms(*_MODE_ATOMS) if self.is_mode_atom(x)]
        if not atoms:
            return WMWrapper(self.p, PF({((), ()): tail}))
        subs = {x: self.atom(x) for x in atoms}
        return SubsExpander(self.p, subs, self._cached('leading', dict)).expand(tail, order)

    def npf(self, npf) -> WMWrapper:
        if any(self.is_mode_atom(x) for x in npf.atoms(BosonOp, BosonPat, MultimodeNum,
                                                         MultimodeNum2, MultimodeCOP)):
            raise ValueError('non-pattern-form (npf) terms containing the wave-mixing modes are not supported')
        return WMWrapper(self.p, PF(npf=npf))

    def tuple_dict(self, d: dict, order) -> WMWrapper:
        """Evolves a {tuple: PF} dict term by term: T_k · bs · tail · fs."""
        p, pe = self.p, self.p.pe
        parts = []
        for k, pf_v in d.items():
            wk = self.key(k)
            if pf_v.npf != 0:
                parts.append(wk @ self.npf(pf_v.npf))
            for (bs, fs), tail in pf_v.table.items():
                bs_los = [pe.leading_order(b)[1] for b in bs]
                fs_lo = Add(*(pe.leading_order(f)[1] for f in fs))
                tail_lo = pe.leading_order(tail)[1]
                ops_o = Add(*bs_los, fs_lo)
                # Every partial product is truncated at the order left by the factors still
                # to come. The patterns of a PF key form a single-mode product (*); the
                # multimode key, the pattern product, the tail and the fermion patterns are
                # joined by multimode products (@).
                w = wk
                if bs:
                    w_bs = None
                    for j, b in enumerate(bs):
                        w_b = (self.pattern(b) if self.is_mode_atom(b)
                               else WMWrapper(p, PF({((b,), ()): S.One})))
                        rest = Add(*bs_los[j + 1:], tail_lo, fs_lo)
                        w_bs = w_b if w_bs is None else (w_bs * w_b).expand(order - rest)
                    w = (w @ w_bs).expand(order - tail_lo - fs_lo)
                if w:
                    w = (w @ self.tail(tail, order - ops_o)).expand(order - fs_lo)
                if w and fs:
                    w = (w @ WMWrapper(p, PF({((), fs): S.One}))).expand(order)
                if w:
                    parts.append(w)
        return p.d_add(*parts)

    def wrapper(self, w: WMWrapper, order) -> WMWrapper:
        if w.b_left is None:
            return self.tuple_dict(w.dict_repr, order)
        parts = []
        for b, d in w.dict_repr.items():
            lo_b = self.lo(b.name)
            wb, wd = self.op(b), self.tuple_dict(d, order - lo_b)
            parts.append((wb @ wd if w.b_left else wd @ wb).expand(order))
        return self.p.d_add(*parts)


def _sol_order(p, pieces: dict, order):
    """
    Solution order of the evolved operators needed for an absolute accuracy `order`:
    an evolved operator Y of leading order lo_Y inside a term of order o is needed up to
    order - o + lo_Y (lo_Y = 0 for the weak fields, the drive order for drive-only terms).
    """
    weak_names = set(p.a[0].names)
    drive_lo = p.base_orders[p.nd.name]
    # FWM: get_sol takes the highest solution not above the order
    req = -1
    for o, ws in pieces.items():
        has_weak = any(
            (w.b_left is not None) or any(k != (None,) for k in w.dict_repr)
            or any(getattr(x, 'name', None) in weak_names or isinstance(x, (MultimodeNum, MultimodeNum2))
                   for x in w.expr.atoms(BosonOp, BosonPat, MultimodeNum, MultimodeNum2))
            for w in ws
        )
        need = order - o + (S.Zero if has_weak else drive_lo)
        req = max(req, ceiling(need))
    return int(req)


def cascade(w: WMWrapper, sol, order, t=None, cache: dict | None = None) -> WMWrapper:
    """
    Evolves the expression w of a later stage through an earlier stage: every input-operator
    object of w (the single-mode operators a_0, a_1, a_2 and the number operators of the
    coefficients, the multimode canonical and number operators) is replaced by its evolved
    counterpart at the end of the earlier stage, retaining the terms up to the absolute
    perturbative order `order`.

    :param w: WMWrapper of the later stage, written in its input operators.
    :param sol: The earlier stage: a WMSolver of w's processor (its get_sol, for FWMSolver its
        evolved_ops), or a callable taking a solution order and returning the evolved annihilation
        operators (a_0, a_1, a_2) as WMWrappers accurate to that order, e.g. a solution with phase
        factors.
    :param t: Duration of the earlier stage: replaces the time t_ of the evolved operators
        (default t_, the duration of the later stage).
    :param cache: Dict kept by the caller to reuse the evolved operators and their products
        across calls with the same `sol`.
    :return: WMWrapper in the input operators of the earlier stage.
    """
    p = w.processor
    pieces = defaultdict(list)
    for x, o in w.expand(order, with_order=True):
        pieces[o].append(x)
    if not pieces:
        return WMWrapper(p)
    rel = order - min(pieces)  # largest relative accuracy needed by any term
    k = _sol_order(p, pieces, order)
    t = t_ if t is None else sympify(t)
    store = {} if cache is None else cache.setdefault((k, rel, t), {})
    get = getattr(sol, 'evolved_ops', sol.get_sol) if isinstance(sol, WMSolver) else sol
    ev = _Evolver(p, lambda: get(k), t, rel, store)
    try:
        return p.d_add(*(ev.wrapper(p.d_add(*ws), order) for ws in pieces.values()))
    except ValueError as err:
        raise ValueError(f'Cascaded evolution: {err}') from None
