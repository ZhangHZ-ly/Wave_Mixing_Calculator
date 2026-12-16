from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import product
from math import comb
from collections.abc import Sequence
from functools import cached_property, lru_cache, reduce
from operator import mul
from sympy.core.singleton import S
from sympy.core.sympify import sympify
from sympy.core.expr import Expr
from sympy.core.symbol import Dummy, Symbol, symbols
from sympy.core.numbers import Integer
from sympy.core.add import Add
from sympy.core.mul import Mul
from sympy.core.power import Pow
from sympy.core.function import _mexpand
from sympy.core.traversal import bottom_up, preorder_traversal
from sympy.core.exprtools import factor_terms
from sympy.core.sorting import default_sort_key
from sympy.polys.polytools import Poly, parallel_poly_from_expr
from sympy.polys.polyerrors import ExactQuotientFailed, PolynomialError
from sympy.polys.rationaltools import together
from sympy.simplify.radsimp import collect
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.commutator import Commutator
from ...wm_variables import *
from ...op_pattern import BosonNum, BosonPat, NumShift
from ...pattern_perturb import BSC, PF, PF0, PF1, PE
from ...pattern_perturb.pattern_form import pf_add, _vpk, _ps, _mps
from ...pattern_perturb.perturb_expander import perturb_rec
from ...dsolve_pm import group_terms, TR8h_selective, TR8_selective
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.hyperbolic import cosh, sinh
from sympy.functions.elementary.trigonometric import cos, sin
from .multimode import (MultimodeCOP, MultimodeNum, MultimodeNum2)

__all__ = ['WMProcessor', 'vac_pf', 'unify_radicand', 'pe_scope']

_SCOPE = ContextVar('wm_pe_scope', default=None)


@contextmanager
def pe_scope(state: dict | None = None):
    """
    Evaluation scope: inside it, each WMProcessor uses its own PE copy (made on first use, with
    empty caches) and function truncation order, so that the orders set inside do not outlive the
    scope. `state` (the yielded dict of an earlier scope) resumes that scope.
    """
    token = _SCOPE.set({} if state is None else state)
    try:
        yield _SCOPE.get()
    finally:
        _SCOPE.reset(token)


def _collapse_boson_num(expr, vac_names):
    if not isinstance(expr, Expr) or expr.is_number:
        return expr
    return expr.replace(
        lambda x: isinstance(x, BosonNum),
        lambda x: S.Zero if (x.name in vac_names or str(x.name) in vac_names) else x
    )

def vac_pf(p: PF, vac_mode) -> PF:
    """
    Evaluates the vacuum projection of a PatternForm (PF) for given mode(s).

    :param p: Input PatternForm object.
    :param vac_mode: Mode name, Symbol, or iterable of mode names asserted to be in vacuum.
    :return: Collapsed PatternForm.
    """
    if not p:
        return PF0

    if isinstance(vac_mode, (str, Symbol)) or not hasattr(vac_mode, '__iter__'):
        vac_set = {vac_mode.name if hasattr(vac_mode, 'name') else vac_mode}
    else:
        vac_set = {m.name if hasattr(m, 'name') else m for m in vac_mode}
    vac_names = {Symbol(m) if isinstance(m, str) else m for m in vac_set} | {str(m) for m in vac_set}

    new_table = {}
    for (bs, fs), tail in p.table.items():
        if any((b.name in vac_names or str(b.name) in vac_names) for b in bs):
            continue
        c_tail = _collapse_boson_num(tail, vac_names)
        if c_tail != 0:
            new_table[(bs, fs)] = c_tail

    return PF(new_table, p.npf) if (new_table or p.npf != 0) else PF0

def _merge_dicts(ds) -> dict:
    """Merges multiple {tuple_key: PF} dicts by summing PF values for identical keys."""
    grouped = defaultdict(list)
    for d in ds:
        for k, v in d.items():
            grouped[k].append(v)
    return {k: p for k, vs in grouped.items() if (p := pf_add(*vs))}

# Dummy symbols for MultimodeNum, MultimodeNum2, driving BosonNum
_n1, _n2, _nd = symbols('n_1 n_2 n_d', Dummy=True, nonnegative=True)

_e = lambda p: S.Zero if p == 1 else (p.exp if p.is_Pow else S.One)


def unify_radicand(expr, rad):
    """
    Brings the powers of the radicand `rad` of the gain coefficient (gc = sqrt(rad)/2, e.g.
    4 nlc^2 N - Δk^2 for mismatched TWM, Δk(4 nlc N - Δk) for mismatched FWM) to the base `rad`
    itself, so that they merge (and cancel against gc) instead of standing in expanded forms:
    - a base that expands to rad is replaced by rad;
    - an integer power of a base q * rad^k (q a monomial, possibly with roots of rad, e.g.
      rad^2 expanded or -Δk^2 sqrt(rad) + 4 nlc^2 N sqrt(rad) = rad^(3/2)) is split into
      q^e rad^(k e).
    """
    target = _mexpand(rad)
    root = rad ** S.Half
    g = Dummy(positive=True)

    def canon(x):
        if not x.is_Pow or x.base == rad or not x.base.has(pm):
            return x
        if _mexpand(x.base) == target:
            return rad ** x.exp
        if not (x.exp.is_Integer and x.base.is_Add):
            return x
        # number operators commute here; commutative dummies make polynomials of the base and rad
        nums = {a: Dummy() for a in preorder_traversal(x.base)
                if isinstance(a, (BosonNum, MultimodeNum, MultimodeNum2))}
        b = x.base.xreplace({root: g}).xreplace(nums)
        r = target.xreplace(nums)
        if not (b.is_commutative and r.is_commutative):
            return x
        b, den = b.as_numer_denom()
        if den.atoms(Add):
            return x
        try:
            (pb, pr), _ = parallel_poly_from_expr((b, r))
        except PolynomialError:
            return x
        pb, pr = pb.to_field(), pr.to_field()
        back = {d: a for a, d in nums.items()}
        for k in range(1, 5):
            try:
                q = pb.exquo(pr ** k)
            except ExactQuotientFailed:
                return x
            if q.is_monomial:
                # (q rad^k)^e = q^e rad^(k e): the number operators in q commute with rad
                return (q.as_expr() / den).xreplace(back).xreplace({g: root}) ** x.exp * rad ** (k * x.exp)
        return x

    return bottom_up(expr, canon)


class WMProcessor:
    """
    Base processor for quantum multimode parametric wave-mixing processes (TWM, FWM).

    Retains multi-object addition (d_add) and methods depending on lower-level
    objects (Expr, PF, BosonOp, tuple) or external parameters (order, func, vac_modes).
    
    :param dc: down-conversion (True) or frequency-conversion (False) mode structure.
    :param nlc_order: perturbative order of the nonlinear coupling χ (1 for three-wave mixing,
    2 for four-wave mixing, so that the parametric gain χ a_0^n is of order 0 in both).
    The strong driving field is always of order -1, the two weak fields of order 0.
    """
    _func_order = 1

    def __init__(self, dc=True, nlc_order=1):
        self.dc = bool(dc)
        self.nd = BosonNum(a_p.name) if dc else BosonNum(a_i.name)
        self.a = ((MultimodeCOP(a_s.name, a_i.name, annih1=0),
                   MultimodeCOP(a_s.name, a_i.name))
                  if dc else (MultimodeCOP(a_p.name, a_s.name, 1, 0),
                              MultimodeCOP(a_p.name, a_s.name, 1)))
        self.mmn2 = MultimodeNum2(*self.a[0].args[:3])
        self.base_orders = {**dict.fromkeys(self.a[0].names, S.Zero),
                            self.nd.name: S.NegativeOne, nlc: nlc_order}
        self._pe = PE()
        self._pe.register(MultimodeNum)
        self._pe.register(MultimodeNum2)
        self._pe.register(MultimodeCOP)
        self._init_pe()

    @property
    def pe(self) -> PE:
        """Perturbative expander: the copy of the current pe_scope, else the processor's own."""
        st = _SCOPE.get()
        if st is None:
            return self._pe
        if (pe := st.get(self)) is None:
            pe = st[self] = self._pe.copy()
        return pe

    @pe.setter
    def pe(self, pe: PE):
        st = _SCOPE.get()
        if st is None:
            self._pe = pe
        else:
            st[self] = pe

    @property
    def func_order(self):
        """Truncation order of functions / powers of inexact operator expressions (per pe_scope)."""
        st = _SCOPE.get()
        return self._func_order if st is None else st.get((self, 'func_order'), self._func_order)

    @func_order.setter
    def func_order(self, n):
        st = _SCOPE.get()
        if st is None:
            self._func_order = n
        else:
            st[(self, 'func_order')] = n

    def _init_pe(self, clear=False):
        self.pe.update(self.base_orders, clear=clear)

    @cached_property
    def init_ops(self) -> dict:
        from .wm_wrapper import WMWrapper
        if self.dc:
            return {
                'a_0': WMWrapper(self, {(None,): PF({((a_p,), ()): S.One})}),
                'a_1': WMWrapper(self, {a_s: {(None,): PF1}}),
                'a_2': WMWrapper(self, {a_i: {(None,): PF1}}),
                'a_p': WMWrapper(self, {(None,): PF({((a_p,), ()): S.One})}),
                'a_s': WMWrapper(self, {a_s: {(None,): PF1}}),
                'a_i': WMWrapper(self, {a_i: {(None,): PF1}}),
                'A': WMWrapper(self, {(True, 1): PF1}),
                'N_t': WMWrapper(self, {(None,): PF({_vpk: MultimodeNum2(a_s.name, a_i.name, S.Zero)})}),
            }
        return {
            'a_0': WMWrapper(self, {a_p: {(None,): PF1}}),
            'a_1': WMWrapper(self, {a_s: {(None,): PF1}}),
            'a_2': WMWrapper(self, {(None,): PF({((a_i,), ()): S.One})}),
            'a_p': WMWrapper(self, {(None,): PF({((a_i,), ()): S.One})}),
            'a_s': WMWrapper(self, {a_p: {(None,): PF1}}),
            'a_i': WMWrapper(self, {a_s: {(None,): PF1}}),
            'A': WMWrapper(self, {(True, 1): PF1}),
            'N_t': WMWrapper(self, {(None,): PF({_vpk: MultimodeNum2(a_p.name, a_s.name, S.One)})}),
        }
    
    def _t_expr(self, t: tuple) -> Expr:
        i, *exps = t
        factors = []
        for j in exps:
            factors.append(self.a[i]**j)
            i = not i
        return Mul(*factors)

    def _d_expr(self, d: dict) -> Expr:
        return Add(*(self._t_expr(k) * p.expr() for k, p in d.items()))

    def odag(self, b: BosonOp) -> BosonOp:
        """
        Returns the partner single-mode operator according to the parity rule of self.a[0].
        """
        n1, n2, p = self.a[0].args[:3]
        if not isinstance(b, BosonOp):
            raise ValueError(f'{b} is not a legal weak-field key for this instance')
        if b.name == n1:
            return BosonOp(n2, b.is_annihilation == p)
        if b.name == n2:
            return BosonOp(n1, b.is_annihilation == p)
        raise ValueError(f'{b} is not a legal weak-field key for this instance')

    def f_parity(self, dk: Sequence[BosonOp]):
        """
        Determines the parity class (0 or 1) of a sequence of weak-field BosonOp keys.
        Raises ValueError if keys have mixed parities.
        """
        if not dk:
            return None
        dk = tuple(dk)
        b0 = dk[0]
        b0_od = self.odag(b0)
        for b in dk[1:]:
            if not (b == b0 or b == b0_od):
                raise ValueError('Inconsistent BosonOp keys within weak-field expression')
        n1, _, p = self.a[0].args[:3]
        if b0.name == n1:
            return bool(b0.is_annihilation)
        return bool(b0.is_annihilation) == bool(p)

    def expand_subs(self, expr, subs: dict, order):
        """
        Perturbative expansion, up to `order`, of the commutative expression expr (e.g. a function
        of number operators) with the objects that are keys of `subs` (number operators, multimode
        number operators, symbols, ...) replaced by WMWrapper-convertible values. Returns a
        WMWrapper. A value whose leading part is a scalar / number-operator expression may enter
        any function of expr (expand_func_d about that part); the other values must enter
        polynomially (sums, products, positive integer powers).
        """
        from .substitution import SubsExpander
        return SubsExpander(self, subs).expand(sympify(expr), order)

    def expand_func_d(self, func, order, *ds, with_order=False):
        """
        Perturbatively expands func(*ds) of WMWrapper-convertible arguments up to `order`.
        Returns the summed WMWrapper, or, if with_order=True, a generator of
        (WMWrapper, order) pairs, one per perturbative term (orders may repeat).
        Input validation is performed eagerly in both cases.
        The summed result is accurate up to min(order, flo + min_j(order_j - lo_j)), with flo
        the leading order of func and order_j, lo_j the accuracy and leading orders of the
        inexact arguments.
        """
        from .wm_wrapper import WMWrapper
        if not ds:
            terms = ((WMWrapper.from_val(t, self), o)
                     for t, o in self.pe.expand_expr(sympify(func()), order))
            if with_order:
                return terms
            return self.d_add(*(t for t, _ in terms)).with_order(order, False)

        ord_lims, flo = self.pe.handle_order_limits(func, len(ds))
        x0_list = []
        perturb_list = []
        rels = []  # relative accuracies of the inexact arguments
        for j, (d, ol) in enumerate(zip(ds, ord_lims)):
            w = WMWrapper.from_val(d, self)
            if w.b_left is not None:
                raise ValueError('The expression does not support expand-with-func')
            odl = defaultdict(list)
            for k, v in w.dict_repr.items():
                for p, op in self.pe.expand_pf(v, order, True):
                    if op < ol:
                        raise ValueError('The input exceeds order limit')
                    odl[op].append({k: p})
            odt = {op: md for op, dl in odl.items() if (md := _merge_dicts(dl))}
            if ol is S.NegativeInfinity:
                if not odt:
                    raise ValueError('Unappropriate input for the function')
                ol = min(odt)
            v0 = odt.pop(ol, None)
            if not v0:
                x0_list.append(S.Zero)
            elif (v0.keys() == {(None,)} and v0[(None,)].npf == 0
                  and v0[(None,)].table.keys() == {_vpk}):
                x0_list.append(v0[(None,)].table[_vpk])
            else:
                raise ValueError('Unappropriate input for the function')
            if not w.is_exact:
                rels.append(w.order - ol)
            for od, td in odt.items():
                if td:
                    perturb_list.append((j, od - ol, WMWrapper(self, td, None)))

        dummies = tuple(Dummy() for _ in ds)
        f_sym = func(*dummies)
        subs_dict = dict(zip(dummies, x0_list))
        fl = f_sym.subs(subs_dict)
        fle, fo = self.pe.leading_order(fl)
        if flo is S.NegativeInfinity:
            flo = fo
        if flo == fo and fle != fl:
            raise ValueError('The function is not properly defined')
        nol = order - flo
        if nol < 0:
            terms = iter(())
        else:
            @perturb_rec(_comm = lambda *_: False,
                         _is_comm = lambda d: getattr(d.as_scalar, 'is_commutative', False),
                         _is_num = lambda d: bool(d.as_scalar),
                         _add=self.d_add, _mul=lambda args: reduce(mul, args), independent=True)
            def term(df):
                if (val := df.subs(subs_dict)) != 0:
                    return WMWrapper(self, {(None,): PF({_vpk: val})}, None)

            # perturb_rec yields orders relative to the leading order flo
            terms = ((t, o + flo) for t, o in term(perturb_list, nol, dummies, f_sym))

        if with_order:
            return terms
        # from the actual leading order of func(x0) (flo may be a lower generic bound)
        lead = fo if fo not in (S.Infinity, S.NegativeInfinity) else flo
        acc = min([order, *(lead + r for r in rels)])
        return self.d_add(*(t for t, _ in terms)).with_order(acc)

    def n_simp(self, expr):
        n1, n2 = self.a[0].names
        def mmn_d(n, d):
            if n == n1:
                return _n1 + d * nm
            if n == n2:
                # _n2 stands for mmn2: Σ(1 + N_1 + N_2) for dc, Σ(N_2 - N_1) for fc
                if self.dc:
                    return _n2 - _n1 + (d - 1) * nm
                return _n1 + _n2 + d * nm
            return MultimodeNum(n, d)

        def combine_n(expr):
            if expr.is_Add:
                weak_in_expr = {m.name for m in expr.atoms(MultimodeNum) if m.name in (n1, n2)}
                has_mmn2 = self.mmn2 in expr.atoms(MultimodeNum2)
                if len(weak_in_expr) == 2 or (len(weak_in_expr) == 1 and has_mmn2):
                    subbed = expr.replace(MultimodeNum, mmn_d).subs({self.mmn2: _n2})
                    # the sum is brought over a common denominator (with commuting dummies for
                    # the number operators; together also normalises the bases of the powers),
                    # so that the coefficients of the powers of _n1 that vanish drop out of the
                    # expanded numerator; each coefficient is then divided by the denominator
                    bn = {b: Dummy() for b in subbed.atoms(BosonNum)}
                    num, den = together(subbed.xreplace(bn)).as_numer_denom()
                    den = factor_terms(den)
                    parts = collect(_mexpand(num), _n1, evaluate=False)
                    r = factor_terms(Add(*(factor_terms(c / den) * k for k, c in parts.items())))
                    r = r.xreplace({d: b for b, d in bn.items()})
                    expr = r.subs({_n1: MultimodeNum(n1), _n2: self.mmn2})
            if expr.is_Mul:
                expr = _mps(expr, {self.nd: _nd})
            return _ps(expr)

        return bottom_up(expr, combine_n)

    def p2s_group(self, expr):
        """
        Group the functions of g and process product-to-sum to
        hyperbolic/triangular functions.
        """
        grouped = defaultdict(list)
        for term in Add.make_args(expr):
            coeffs = []
            x_part = []
            for factor in Mul.make_args(term):
                if factor.has(gain):
                    x_part.append(factor)
                else:
                    coeffs.append(factor)
            term_grouped = group_terms(_mexpand(Mul(*x_part)), gain, self.dc)
            for k, v in term_grouped.items():
                grouped[k].append(Mul(Add(*v), *coeffs))
        return grouped

    def p2s(self, expr, xs=(t_,), simp=None):
        """
        Product-to-sum of the hyperbolic (dc) / trigonometric (fc) functions of the time
        variables xs, applied to each variable separately (functions of different variables
        are not combined), with the terms grouped by their time-dependent parts; the
        optional `simp` is applied to the coefficient of each time-dependent part.

        The functions of a variable x have arguments k*x with constant k, so they are
        grouped directly in x. The number operators of a PF tail commute with each other and
        are replaced by commutative nonnegative dummies during the transformation: the time
        functions are then factored out freely, and powers and exponential phases (e.g. the
        FWM self-phase modulation) merge.
        """
        simp = simp or (lambda e: e)
        if not isinstance(expr, Expr) or expr.is_number or not expr.has(*xs):
            return simp(expr)
        nums = {a: Dummy(nonnegative=True) for a in sorted(
            expr.atoms(BosonNum, MultimodeNum, MultimodeNum2), key=default_sort_key)}
        e = expr.xreplace(nums)
        if not e.is_commutative:
            return simp(expr)
        funcs = (cosh, sinh) if self.dc else (cos, sin)
        tr8 = TR8h_selective if self.dc else TR8_selective

        groups = {S.One: e}  # {time-dependent part: coefficient}

        def expand_x(m):
            # only products are distributed: powers other than positive integer ones (denominators,
            # roots, also inside the function arguments) and exponentials of the time variables
            # are held fixed, since expand_mul would expand their bases and move exp(-x), numbers
            # and roots into expanded denominators
            held = {a: Dummy() for a in m.atoms(Pow, exp)
                    if (a.func is exp and a.has(*xs))
                    or (a.is_Pow and not (a.exp.is_Integer and a.exp > 0))}
            return _mexpand(m.xreplace(held)).xreplace({d: a for a, d in held.items()})
        for x in xs:
            def is_time(f):
                if f.is_Pow and f.exp.is_Integer and f.exp > 0:
                    f = f.base
                return f == x or (f.func in funcs and f.args[0].has(x))

            p2s_cache = {}

            def time_terms(tp):
                """[(time part, constant)] of the product-to-sum of a product of time factors."""
                if tp not in p2s_cache:
                    out = []
                    for t in Add.make_args(expand_x(tr8(tp, x))):
                        key, const = [], []
                        for f in Mul.make_args(t):
                            (key if is_time(f) else const).append(f)
                        out.append((Mul(*key), Mul(*const)))
                    p2s_cache[tp] = out
                return p2s_cache[tp]

            grouped = defaultdict(list)
            for k0, coeff in groups.items():
                for term in Add.make_args(coeff):
                    # the factors free of x are kept unexpanded
                    cs, x_part = [], []
                    for f in Mul.make_args(term):
                        (x_part if f.has(x) else cs).append(f)
                    for t in Add.make_args(expand_x(Mul(*x_part))):
                        tf, rest = [], []
                        for f in Mul.make_args(t):
                            (tf if is_time(f) else rest).append(f)
                        for key, const in time_terms(Mul(*tf)):
                            grouped[k0 * key].append(Mul(const, *cs, *rest))
            groups = {k: Add(*v) for k, v in grouped.items()}

        back = {d: a for a, d in nums.items()}

        def simp_coeff(c):
            # exponentials of the time variables (e.g. phases) are held fixed, so that
            # `simp` does not merge them into the powers of the other factors
            c = c.xreplace(back)
            phases = {a: Dummy() for a in c.atoms(exp) if a.has(*xs)}
            return simp(c.xreplace(phases)).xreplace({d: a for a, d in phases.items()})

        return Add(*(k.xreplace(back) * simp_coeff(c) for k, c in groups.items()))

    def d_add(self, *ws):
        """
        Adds multiple WMWrapper objects together, collecting identical keys.
        """
        from .wm_wrapper import WMWrapper
        items = []
        orders = []  # accuracy orders of all terms, including vanishing ones
        for w in ws:
            if isinstance(w, WMWrapper):
                orders.append(w.order)
            if not w:
                continue
            if not isinstance(w, WMWrapper):
                w = WMWrapper.from_val(w, self)
            if w.dict_repr:
                items.append(w)
        # the sum is accurate to the lowest order of its terms: the more accurate terms are
        # truncated there, so that the merged result needs no further truncation
        acc = min(orders, default=S.Infinity)
        items = [w if w.order == acc else w.with_order(acc) for w in items]
        items = [w for w in items if w.dict_repr]

        if not items:
            return WMWrapper(self, {}, None, acc)
        if len(items) == 1:
            return items[0]

        if all(w.b_left is None for w in items):
            return WMWrapper(self, _merge_dicts(w.dict_repr for w in items), None, acc, False)

        if all(w.b_left is not None for w in items):
            parities = {self.f_parity(tuple(w.dict_repr)) for w in items}
            if len(parities) > 1:
                raise ValueError("Cannot add single-mode weak-field operators of different parities")
            b_left = items[0].b_left
            result = defaultdict(list)
            for w in items:
                if w.b_left == b_left:
                    for k, v in w.dict_repr.items():
                        result[k].append(v)
                else:
                    for k, v in w.dict_repr.items():
                        for nk, nv in self.bd_swap(k, v, to_left=b_left).items():
                            result[nk].append(nv)
            out = {k: m for k, vs in result.items() if (m := _merge_dicts(vs))}
            return WMWrapper(self, out, b_left if out else None, acc, False)

        raise ValueError("Cannot add expressions with and without single-mode weak-field operators")

    def d_mul(self, d0: defaultdict, d1: dict, d2: dict, mid=None, sc=False, order=S.Infinity):
        """
        Accumulates the products of the {tuple: PF} dicts d1 * [mid] * d2 into d0.
        `mid` is a middle operator: a bool (the multimode / single-mode COP of self.a[mid],
        `sc` selecting the single-mode one) or a number-operator expression.
        With a finite `order`, the products are truncated at that absolute perturbative order: the
        pairs whose leading orders already exceed it are skipped (the reorderings and the
        weak-field middle operators only raise the order).
        """
        if not d1 or not d2:
            return
        if isinstance(mid, bool):
            mid_op = self.a[mid].mode_expr if sc else None
        else:
            mid_op = mid
            sc = False
        use_mid_t = isinstance(mid, bool) and not sc
        if (trunc := order is not S.Infinity):
            lo = self.pe.lo_order_pf
            lo2s = {k2: lo(v2) for k2, v2 in d2.items()}
        for k1, v1 in d1.items():
            if trunc:
                lo1 = lo(v1)
                ks2 = [k2 for k2, o2 in lo2s.items() if lo1 + o2 <= order]
                if not ks2:
                    continue
            else:
                ks2 = d2
            v1_mid = v1 if mid_op is None else v1 * mid_op
            if not v1_mid:
                continue
            for k2 in ks2:
                v2 = d2[k2]
                if not v2:
                    continue
                k_right = _t_mul((mid, 1), k2) if use_mid_t else k2
                for k_new, p_new in self.tp_swap(k_right, v1_mid, to_left=True):
                    prod = p_new * v2
                    if trunc and prod:
                        prod = self.pe.expand_pf(prod, order)
                    if prod:
                        d0[_t_mul(k1, k_new)].append(prod)

    def tp_swap(self, k: tuple, p: PF, to_left=False):
        """
        Swaps a multimode exponent tuple k and a PatternForm p.
        `to_left` is the movement direction of the tuple:
        True for p * T_k -> sum T_k_new * p_new,
        False for T_k * p -> sum p_new * T_k_new.
        Yields (k_new, new_pf) pairs.
        """
        if not p:
            return
        if k == (None,):
            yield k, p
            return
        pd = _pd(k)
        if p.npf != 0:
            npf_s = p.npf + (-1)**to_left*Commutator(self._t_expr(k), p.npf)
            yield k, PF(npf=npf_s)
        for (bs, fs), vp in p.table.items():
            vp_s = (NumShift(vp, 1, {b: pd for b in self.a[0].mode_expr.args}).doit(deep=False)
                    if to_left and pd else vp)
            cop_a1, cop_exp, bs_other = self.match_cop(bs)
            for k_new, ec, tail in self.tcp_swap(cop_a1, cop_exp, k, to_left=not to_left):
                bs_new = (bs_other if ec == 0
                          else tuple(bp if bp in bs_other else bp.left_base**ec
                                     for bp in bs))
                v_new = (tail * vp_s if to_left or not (pd_new := _pd(k_new))
                         else NumShift(tail * vp_s, -1,
                                       {b: pd_new for b in self.a[0].mode_expr.args}).doit(deep=False))
                if v_new != 0:
                    yield k_new, PF({(bs_new, fs): v_new})

    def bp_swap(self, a: BosonOp, p: PF, s, to_left=True):
        """
        Swaps the single-mode boson operator (a) and given PF (p) with Multimode operators.
        """
        shift_n = lambda expr, b=a: s * NumShift(expr, 1 if to_left else -1, b).doit(deep=False)
        a_od = self.odag(a)
        table_a, table_od = dict(), dict()
        new_npf = s*(p.npf + (-1)**to_left*Commutator(a, p.npf))
        pa = self.f_parity((a,))
        for (bs, fs), tail in p.table.items():
            a1, ec, bs_other = self.match_cop(bs)
            if a1 is None or pa == a1:
                table_a[(bs, fs)] = shift_n(tail)
            elif ec == 1:
                n = BosonNum(a.name) + Integer(a.is_annihilation==to_left)
                new_tail = n*shift_n(tail) if to_left else shift_n(n*tail, a_od)
                table_od[(bs_other, fs)] = new_tail
            else:
                new_bs = tuple(bp if bp in bs_other else bp.left_base**(ec-1)
                               for bp in bs)
                table_od[(new_bs, fs)] = new_tail
        p_a = PF(table_a, new_npf) if (table_a or new_npf != 0) else PF0
        p_od = PF(table_od) if table_od else PF0
        return p_a, p_od

    def bt_swap(self, a: BosonOp, i, exps, to_left=False):
        yield S.One, a, exps
        if to_left:
            for j, e in enumerate(exps):
                if i ^ (j & 1) ^ (not self.dc and a.name == a_s.name) != a.is_annihilation:
                    for s, b, nes in self.bt_swap(self.odag(a), i, exps[:j], True):
                        yield (S.NegativeOne**int(a.is_annihilation) * s * e,
                               b, (*nes, e - 1, *exps[j+1:]))
        else:
            for j, e in enumerate(exps):
                ic = i ^ (j & 1)
                if ic ^ (not self.dc and a.name == a_s.name) != a.is_annihilation:
                    for s, b, nes in self.bt_swap(self.odag(a), not ic, exps[j+1:], False):
                        yield (S.NegativeOne**int(not a.is_annihilation) * s * e,
                               b, (*exps[:j], e - 1, *nes))

    def bd_swap(self, a: BosonOp, d: dict, to_left=True) -> dict:
        """
        Swaps the order of the operator a and the {tuple: PF} dict d.
        Returns a {BosonOp: {tuple: PF}} dict.
        """
        new_fdl = {a: defaultdict(list), self.odag(a): defaultdict(list)}
        for t, p in d.items():
            i, *exps = t
            if to_left:
                # t p a: a passes p first, then the multimode operators of t
                for a0, p0 in zip((a, self.odag(a)), self.bp_swap(a, p, S.One, True)):
                    if p0:
                        for s, b, nes in self.bt_swap(a0, i, exps, to_left=True):
                            new_fdl[b][_tdz(i, nes)].append(s * p0)
                continue
            for s, b, nes in self.bt_swap(a, i, exps, to_left=False):
                key = _tdz(i, nes)
                p_b, p_od = self.bp_swap(b, p, s, False)
                new_fdl[b][key].append(p_b)
                new_fdl[self.odag(b)][key].append(p_od)
        res_fd = dict()
        for k, dl in new_fdl.items():
            k_dict = {key: v for key, ps in dl.items() if (v := pf_add(*ps))}
            if k_dict:
                res_fd[k] = k_dict
        return res_fd

    def match_cop(self, bs: tuple):
        """
        Matches the boson operator tuple bs from a PF table key against the
        single-mode canonical operators defined in self.a.
        """
        *names, p = self.a[0].args[:3]
        b_exps = dict(zip(names, (S.Zero, S.Zero)))
        bs_other = []
        for b in bs:
            if b.name in b_exps:
                b_exps[b.name] += b.exps[0] if b.args[1] else -b.exps[0]
            else:
                bs_other.append(b)

        es = tuple(b_exps[k] for k in names)
        if es[0] != es[1] * (-1)**p:
            raise ValueError('Failed to extract single-mode coupled operator product from the pattern')

        return (None if es[0] == 0 else bool(es[0] > 0)), abs(es[0]), tuple(bs_other)

    def tcp_swap(self, cop_a1, cop_exp, k, to_left=False, _head=(), _tail=S.One):
        """
        Swaps a single-mode weak-field coherent operator product (COP) power
        with a multimode exponent tuple k = (i, *exps).

        Yields a tuple with three elements — resulting multimode exponent tuple,
        output COP exp and number-operator tail.
        """
        if k == (None,):
            yield (None,), cop_exp, _tail
            return

        i, *exps = k
        cop_a1_b = None if cop_a1 is None else bool(cop_a1)
        cop_idx = 1 if cop_a1_b else 0

        if cop_a1_b is None or cop_exp == 0 or not exps:
            i0 = i ^ (len(_head) & 1) if not to_left else i
            combined = (_head + tuple(exps)) if not to_left else (tuple(exps) + _head)
            yield _tdz(i0, combined), cop_exp, _tail
            return

        if to_left:
            em = exps.pop()
            nj = i ^ (len(exps) & 1)

            if nj != cop_idx:
                for m1, m2, t in self.a[nj].swap_exps(em, cop_exp):
                    new_cop_exp = _e(m1)
                    new_b_exp = _e(m2)
                    new_head = (new_b_exp,) + _head
                    t_shift = (NumShift(t, 1, {b: pd_h for b in self.a[0].mode_expr.args}).doit(deep=False)
                               if _head and (pd_h := _pd((not nj, *_head))) else t)
                    new_tail = t_shift * _tail

                    if new_cop_exp == 0 or not exps:
                        yield _tdz(i, tuple(exps) + new_head), new_cop_exp, new_tail
                    else:
                        yield from self.tcp_swap(
                            cop_a1_b, new_cop_exp, (i, *exps),
                            to_left=True, _head=new_head, _tail=new_tail
                        )

            new_head = (em,) + _head
        else:
            i0 = i ^ (len(_head) & 1)
            em = exps.pop(0)

            if i != cop_idx:
                for m1, m2, t in self.a[cop_idx].swap_exps(cop_exp, em):
                    new_b_exp = _e(m1)
                    new_cop_exp = _e(m2)
                    new_head = _head + (new_b_exp,)
                    t_shift = (NumShift(t, 1, {b: pd_e for b in self.a[0].mode_expr.args}).doit(deep=False)
                               if exps and (pd_e := _pd((not i, *exps))) else t)
                    new_tail = t_shift * _tail

                    if new_cop_exp == 0 or not exps:
                        yield _tdz(i0, new_head + tuple(exps)), new_cop_exp, new_tail
                    else:
                        yield from self.tcp_swap(
                            cop_a1_b, new_cop_exp, (not i, *exps),
                            to_left=False, _head=new_head, _tail=new_tail
                        )

            new_head = _head + (em,)
            i = not i

        yield from self.tcp_swap(
            cop_a1_b, cop_exp, (i, *exps),
            to_left=to_left, _head=new_head, _tail=_tail
        )

    def _mn_modes(self, n, degenerate, part=0):
        """
        (explicit weak-mode pairs, renaming of the single-mode weak-field operators, name of the
        degenerate mode) of n asserted modes, one of them degenerate if `degenerate`.
        `part`: 0 all modes asserted; 1 / 2 the other modes kept in the multimode sums, with the
        single-mode operators taken as the first asserted mode / kept as one of the other modes.
        """
        n1, n2 = self.a[0].names
        if not part and n == 1 and not degenerate:
            return ((n1, n2),), {}, None
        pairs = tuple((Symbol(f'{n1}_{k}'), Symbol(f'{n2}_{k}'))
                      for k in range(1, n + 1 - degenerate))
        dn = (Symbol(f'{n1}_0') if part else n1) if degenerate else None
        if part == 2:
            rep = {}
        elif degenerate:
            rep = {n2: n1} if dn == n1 else {n1: dn, n2: dn}
        else:
            rep = dict(zip((n1, n2), pairs[0])) if pairs else {}
        return pairs, rep, dn

    def _mn_sums(self, expr) -> list:
        """The multimode sums over the weak modes in expr (nm included)."""
        n1, n2 = self.a[0].names
        res = [x for x in expr.atoms(MultimodeNum, MultimodeNum2, MultimodeCOP)
               if not isinstance(x, MultimodeNum) or x.name in (n1, n2)]
        return res + [nm] if expr.has(nm) else res

    def _mn_parts(self, x, n=1, degenerate=False, part=0) -> list:
        """
        Per-mode terms of the multimode sum x (or nm) over the n asserted modes, the degenerate
        one first, entering via Σ(a_1 a_2) -> a_1**2/2, Σ(1 + N_1 + N_2) -> N_1 + 1/2,
        Σ(N_j + d) -> (N_1 + d)/2, n_m -> 1/2; with `part`, x itself (the other modes) last.
        """
        n1, n2 = self.a[0].names
        pairs, _, dn = self._mn_modes(n, degenerate, part)
        parts = [S.One if x == nm else x.mode_expr.xreplace({n1: m1, n2: m2})
                 for m1, m2 in pairs]
        if degenerate:
            bn = BosonNum(dn)
            if x == nm:
                d = S.Half
            elif isinstance(x, MultimodeCOP):
                d = BosonOp(dn, x.annih1) * BosonOp(dn, x.annih2) / 2
            elif isinstance(x, MultimodeNum2):
                d = bn + S.Half
            else:
                d = (bn + x.displacement) / 2
            parts.insert(0, d)
        if part:
            parts.append(x)
        return parts

    def _mn_expr(self, expr, n=1, degenerate=False, part=0):
        """Expression with the multimode sums taken over n explicit modes (see WMWrapper.assert_mode_number)."""
        sub = {x: (x.mode_expr if isinstance(x, MultimodeNum) and x.name not in self.a[0].names
                   else Add(*self._mn_parts(x, n, degenerate, part)))
               for x in expr.atoms(MultimodeNum, MultimodeNum2, MultimodeCOP)}
        sub[nm] = Add(*self._mn_parts(nm, n, degenerate, part))
        rep = self._mn_modes(n, degenerate, part)[1]
        guard = {x: Dummy(commutative=x.is_commutative) for x in sub}
        return expr.xreplace(guard).xreplace(rep).xreplace({d: sub[x] for x, d in guard.items()})

    def _mn_monomials(self, t):
        """(coefficient, [multimode sums with multiplicity]) of a tail polynomial in the sums."""
        sums = self._mn_sums(t)
        if not sums:
            return [(t, [])]
        nc = {x: Dummy() for x in preorder_traversal(t) if x.is_commutative is False and x not in sums
              and all(a.is_commutative is not False for a in x.args)}
        ds = [Dummy() for _ in sums]
        back = {d: x for x, d in nc.items()}
        try:
            poly = Poly(t.xreplace({**nc, **dict(zip(sums, ds))}), *ds)
        except PolynomialError:
            raise ValueError('Per-mode phase mismatch: a multimode sum enters a tail non-polynomially')
        return [(c.xreplace(back), [x for x, e in zip(sums, mon) for _ in range(e)])
                for mon, c in poly.terms()]

    def _mn_split(self, k, v: PF, n, degenerate, mismatch, rep=False, part=0) -> list:
        """
        (remaining key, PF) terms of _mn_key_terms(k) * _mn_pf(v) with the phase mismatch pm
        taken per asserted mode (see WMWrapper.assert_mode_number); the remaining modes keep pm.
        `rep`: v is under a single-mode key.
        """
        weak = self.a[0].names
        key_sums = 0 if isinstance(k, BosonOp) else sum(k[1:])
        first = {pm: mismatch[0]} if mismatch and part != 2 else {}
        err = ValueError('Per-mode phase mismatch: a term depending on the mismatch involves more '
                         'than one mode (several multimode sums, or a sum and single-mode '
                         'weak-field operators)')
        plain, split = [], defaultdict(list)
        if v.npf != 0:
            if v.npf.has(pm) and (key_sums or self._mn_sums(v.npf)):
                raise err
            plain.append(PF(npf=v.npf.xreplace(first)))
        for (bs, fs), t in v.table.items():
            if not t.has(pm):
                plain.append(PF({(bs, fs): t}))
                continue
            has_rep = rep or any(b.name in weak for b in bs) or any(
                b.name in weak for b in t.atoms(BosonNum))
            for c, sums in self._mn_monomials(t):
                n_sums = key_sums + len(sums)
                if n_sums == 0 or not c.has(pm):
                    plain.append(PF({(bs, fs): (c * Mul(*sums)).xreplace(first if n_sums == 0 else {})}))
                elif n_sums == 1 and not has_rep:
                    split[(bs, fs)].append((c, sums[0] if sums else None))
                else:
                    raise err
        res = []
        if plain:
            pv = self._mn_pf(pf_add(*plain), n, degenerate, part)
            res = [(rk, kp * pv) for rk, kp in self._mn_key_terms(k, n, degenerate, part)]
        if split:
            parts = {x: self._mn_parts(x, n, degenerate, part)
                     for cs in split.values() for _, x in cs if x is not None}
            keys = (self._mn_parts(self.a[k[0]], n, degenerate, part) if key_sums else None)
            for u, dk in enumerate(mismatch):
                tab = {e: Add(*(c.xreplace({pm: dk}) * (parts[x][u] if x is not None else 1) for c, x in cs))
                       for e, cs in split.items()}
                key = PF.from_val(keys[u]) if keys else PF1
                res.append(((None,), key * self._mn_pf(PF({e: t for e, t in tab.items() if t != 0}),
                                                       n, degenerate, part)))
            if part:
                tab = {e: Add(*(c * (1 if x is None else x) for c, x in cs)) for e, cs in split.items()}
                res.append((k if key_sums else (None,), PF({e: t for e, t in tab.items() if t != 0})))
        return res

    @lru_cache(maxsize=None)
    def _mn_key_terms(self, k, n=1, degenerate=False, part=0) -> tuple:
        """
        (remaining key, PF) terms of a multimode exponent tuple k with its sums split into the
        asserted modes and, with `part`, the remaining ones (each block expanded binomially).
        """
        i, *exps = k
        if not exps:
            return (((None,), PF1),)
        ex = [PF.from_val(Add(*(ps[:-1] if part else ps)))
              for ps in (self._mn_parts(self.a[c], n, degenerate, part) for c in (0, 1))]
        out = defaultdict(list)
        for js in product(*((range(int(e) + 1) if part else (int(e),)) for e in exps)):
            res, c = PF1, 1
            for b, (e, j) in enumerate(zip(exps, js)):
                if j:
                    c *= comb(int(e), j)
                    res = res * ex[int(i) ^ (b & 1)] ** j
            if res:
                out[_tdz(i, [e - j for e, j in zip(exps, js)])].append(res * c)
        return tuple((rk, s) for rk, ps in out.items() if (s := pf_add(*ps)))

    def _mn_pf(self, p: PF, n=1, degenerate=False, part=0) -> PF:
        """`_mn_expr` of a PF (tails, npf and the weak-field patterns of its table keys)."""
        p = p.apply(lambda e: self._mn_expr(e, n, degenerate, part), on_npf=True)
        rep = self._mn_modes(n, degenerate, part)[1]
        if not any(b.name in rep for bs, _ in p.table for b in bs):
            return p
        terms = [PF(npf=p.npf)] if p.npf != 0 else []
        for (bs, fs), t in p.table.items():
            if any(b.name in rep for b in bs):
                bs, c = BSC([b.xreplace(rep) for b in bs]).result_ind()
                t = c * t
            terms.append(PF({(bs, fs): t}))
        return pf_add(*terms)

    def _mn_op(self, b: BosonOp, n=1, degenerate=False, part=0) -> PF:
        """A single-mode key b of the asserted modes as a PF."""
        return PF({((b.xreplace(self._mn_modes(n, degenerate, part)[1]),), ()): S.One})

    def _dr_prep(self, d: dict, order=S.Infinity):
        """
        Normalizes a {tuple: PF} dict (zero-free multimode exponent tuples, merged PFs), or
        returns None if d is not such a dict. A finite `order` truncates every PF there.
        """
        new_d = defaultdict(list)
        for k, v in d.items():
            if not isinstance(k, Sequence) or not k or not isinstance(v, PF):
                return None
            i, *exps = k
            new_k = _tdz(i, exps)
            if not all(isinstance(x, Integer) and x >= 0 for x in new_k[1:]):
                return None
            if v:
                new_d[new_k].append(v)
        if order is S.Infinity:
            return {k: vs for k, v in new_d.items() if (vs := pf_add(*v))}
        return {k: vs for k, v in new_d.items()
                if (vs := pf_add(*v)) and (vs := self.pe.expand_pf(vs, order))}

def _t_mul(t1, t2, mid=None):
    if not isinstance(mid, bool):
        mid = None
    i1, *exps1 = t1
    if not exps1:
        if mid is None:
            return t2
        i1 = mid
        exps1 = [1]
    elif mid is not None:
        if i1^(len(exps1)&1)^mid:
            # the annih1 of last multimode operator in t1 equals mid
            exps1[-1] += 1
        else:
            exps1.append(1)
    i2, *exps2 = t2
    if not exps2:
        return (i1, *exps1)
    if i1^(len(exps1)&1)^i2:
        return (i1, *exps1[:-1], exps1[-1]+ exps2[0], *exps2[1:])
    return (i1, *exps1, *exps2)

def _tdz(i, exps):
    """Drops the zeros in a multimode exponent tuple"""
    i = bool(i)
    lz = False
    new_exps = []
    for e in exps:
        if lz:
            new_exps[-1] += sympify(e)
            lz = False
        elif e == 0:
            if not new_exps:
                i = not i
            else:
                lz = True
        else:
            new_exps.append(sympify(e))
    if new_exps:
        return (i, *new_exps)
    return (None,)

def _pd(t: tuple):
    """Parity difference of the multimode exponent tuple"""
    total = S.Zero
    es = iter(t)
    temp = next(es)
    for j in es:
        if temp:
            total -= j
        else:
            total += j
        temp = not temp
    return total
