"""
Second-order FWM weak fields with the weak-field Kerr terms (experimental, not exported by the package).

The Hamiltonian is that of FWMSolver plus the χ(3) terms among the weak modes, all phase matched
under the overall phase matching:
    χ [ Σ_x N_x (N_x - 1)/2 + 2 Σ_{x<y, not partners} N_x N_y + 2 A†A ],   A = Σ a_1 a_2,
i.e. self-phase modulation of every weak mode, cross-phase modulation between weak modes of
different pairs, and the pair exchange a_1j† a_2j† a_1k a_2k (its j = k part is the intra-pair
cross-phase modulation). In Σ notation this needs the pair-local sums Σ N_1^p N_2^q
(MultimodeNumProd).

The solutions are given in the frame rotating with the conserved number Ñ = N_0 + Σ(N_1 + N_2):
a_x(t) = a_x^Ñ(t) exp(-i χ (Ñ + 2 n_p) t) (Ñ of the input, n_p pairs in total), so operators
commuting with Ñ (a_1 a_2 a_0†², N_1, a_0†² a_0², ...) are the same in both frames. One pair is
explicit (a_1_1, a_2_1, as WMWrapper.assert_mode_number(1, partially=True)); the other n_m pairs
stay in the sums.
"""
from functools import cached_property
from sympy.core.singleton import S
from sympy.core.numbers import I, Rational
from sympy.core.sympify import sympify
from sympy.core.symbol import Symbol, symbols
from sympy.core.function import diff, expand
from sympy.functions.elementary.miscellaneous import sqrt
from sympy.functions.elementary.complexes import Abs
from sympy.functions.combinatorial.factorials import factorial
from sympy.series.series import series
from sympy.polys.polytools import cancel, factor
from sympy.functions.elementary.hyperbolic import sinh
from sympy.functions.elementary.exponential import exp
from sympy.physics.quantum.operator import HermitianOperator
from sympy.physics.quantum.dagger import Dagger
from ...op_pattern import BosonNum
from ...pattern_perturb.pattern_form import PF, _vpk
from ...dsolve_pm import dsd1, dsd2
from ...wm_variables import t_, nlc, pm, nm, gain
from .multimode import MultimodeCOP
from .wm_processor import pe_scope
from .wm_wrapper import WMWrapper
from .wm_solver import FWMSolver

__all__ = ['MultimodeNumProd', 'FWMSolver2']


class MultimodeNumProd(HermitianOperator):
    """
    Pair-local sum Σ_modes N_1^p N_2^q of the two weak modes of every pair.

    The NumShift behavior of this operator is not yet defined,
    but in the truncation circumstance this can be neglected.
    """

    def __new__(cls, name1, name2, p=1, q=1):
        return HermitianOperator.__new__(cls, sympify(name1), sympify(name2), sympify(p), sympify(q))

    @property
    def names(self):
        return self.args[:2]

    @property
    def exps(self):
        return self.args[2:]

    @property
    def mode_expr(self):
        """The summand, with the number operators of one pair."""
        (n1, n2), (p, q) = self.names, self.exps
        return BosonNum(n1)**p * BosonNum(n2)**q

    def split(self, name1, name2):
        """The summand of the explicit pair (name1, name2) plus the sum over the other pairs."""
        p, q = self.exps
        return BosonNum(name1)**p * BosonNum(name2)**q + self

    def _eval_commutator_BosonOp(self, other, **options):
        # [Σ f, b] = (f(N) - f(N ± 1)) b on the mode of b (b one of the summed modes)
        if other.name not in self.names:
            return S.Zero
        f = self.mode_expr
        n = BosonNum(other.name)
        return (f - f.subs(n, n + (1 if other.is_annihilation else -1))) * other

    def _eval_commutator_MultimodeNum2(self, other, **options):
        return S.Zero

    def _print_contents(self, printer, *args):
        return 'Σ(%s)' % str(self.mode_expr)

    def _print_contents_latex(self, printer, *args):
        return r'\sum_\text{modes}{%s}' % printer._print(self.mode_expr)


class FWMSolver2:
    """
    Weak fields of one observed FWM pair up to order 2 (drive up to order 1) with the weak-field
    Kerr terms (`kerr=False`: the FWMSolver Hamiltonian only), in the Ñ frame (module docstring).

    `get_sol()`: (a_0, a_1, a_2) as WMWrapper with the explicit pair a_1_1, a_2_1.
    `quadrature(u)`: two-mode quadrature with the output drive as phase reference.
    `fock_moments()`: <N_1>, <a_1 a_2 e^{-2iφ}> for a Fock drive |N_0> and vacuum weak modes.
    `quadrature_variance()`: its variance for a coherent drive |α|² = N_0 and Δk = 2χN_0, as
    V_0 + V_1(g)/N_0, g = χ N_0 t.
    """

    def __init__(self, kerr=True):
        self.kerr = bool(kerr)
        self.base = FWMSolver()
        self.processor = self.base.processor
        self.gc = self.base.gc
        self._sol = None

    @cached_property
    def hamiltonian_expr(self):
        """The lab-frame Hamiltonian in Σ notation (SymPy expression)."""
        p = self.processor
        n1, n2 = p.a[0].names
        nw = p.mmn2 - nm
        A = MultimodeCOP(n1, n2)
        loc = lambda a, b: MultimodeNumProd(n1, n2, a, b)
        h_ww = nlc * (nw**2 - (loc(2, 0) + loc(0, 2)) / 2 - nw / 2 - 2 * loc(1, 1) + 2 * Dagger(A) * A)
        return self.base.hamiltonian.expr + (h_ww if self.kerr else S.Zero)

    # ---- order-by-order solution
    def _expand_g(self, w, order):
        return w.expand(order).apply(lambda e: e.subs({t_: gain / self.gc}), on_npf=True).with_order(S.Infinity)

    def _solve1(self, rhs, order):
        """f' = rhs, f(0) = 0."""
        p, gc = self.processor, self.gc
        w = self._expand_g(rhs * (1 / gc), order)
        return w.apply(lambda e: self.base._unify(p.n_simp(dsd1(gain, p.p2s_group(e), subs=gc * t_))))

    def _solve2(self, rhs, order):
        """f'' - gc² f = rhs, f(0) = f'(0) = 0."""
        p, gc = self.processor, self.gc
        w = self._expand_g(rhs * gc**-2, order)
        return w.apply(lambda e: self.base._unify(p.n_simp(dsd2(gain, p.p2s_group(e), True, subs=gc * t_))))

    def rhs_weak(self, a0, x1, x2, nw_r, a_r):
        """Ñ-frame Heisenberg right-hand side of the explicit weak field x1 (partner x2); nw_r, a_r:
        Σ(N_1 + N_2) and Σ a_1 a_2 of the other pairs."""
        n0 = a0.adjoint() @ a0
        n1, n2 = x1.adjoint() * x1, x2.adjoint() * x2
        lin = (n0 @ x1 + a0 @ a0 @ x2.adjoint()) * (-I * nlc) + x1 * (I * pm / 2)
        own = (n1 + n2 + nw_r + 1 + 2 * (nm + 1)) @ x1 * (I * nlc)
        if self.kerr:
            own = own + (n1 * x1 + n2 * x1 * 2 + nw_r @ x1 * 2 + x2.adjoint() @ a_r * 2) * (-I * nlc)
        return lin + own

    def rhs_pump(self, a0, x1, x2, nw_r, a_r):
        nw = x1.adjoint() * x1 + x2.adjoint() * x2 + nw_r
        return (a0 @ nw + a0.adjoint() @ (x1 * x2 + a_r) * 2) * (-I * nlc)

    def get_sol(self):
        """(a_0 to order 1, a_1, a_2 to order 2) of the explicit pair, as exact (unlabeled) wrappers."""
        if self._sol is not None:
            return self._sol
        p = self.processor
        _, w1, w2 = (w.with_order(S.Infinity, False) for w in self.base.get_sol(0))
        a0 = p.init_ops['a_0']
        nw_r = w1.adjoint() @ w1 + w2.adjoint() @ w2
        a_r = w1 @ w2
        pump = a0 + self._solve1((a0 @ nw_r + a0.adjoint() @ a_r * 2) * (-I * nlc), 1)
        amn = lambda w: w.assert_mode_number(1, partially=True)
        P, W1, W2 = amn(pump), amn(w1), amn(w2)
        # inhomogeneous terms σ: what the lower orders leave in the Heisenberg equations at order 2;
        # the correction C solves C'' - gc² C = σ' + λσ - iχ a_0² σ_partner† (dsd2)
        sig1 = -(W1.diff(t_) - self.rhs_weak(P, W1, W2, nw_r, a_r)).expand(2)
        sig2 = -(W2.diff(t_) - self.rhs_weak(P, W2, W1, nw_r, a_r)).expand(2)
        lam = WMWrapper(p, {(None,): PF({_vpk: I * (pm / 2 - nlc * p.nd)})})
        a0e = amn(a0)
        a0sq = a0e @ a0e
        at0 = lambda w: w.apply(lambda e: e.subs({t_: 0}), on_npf=True)
        shg = WMWrapper(p, {(None,): PF({_vpk: sinh(self.gc * t_) / self.gc})})

        def corr(sa, sb):
            rhs = sa.diff(t_) + lam @ sa + a0sq @ sb.adjoint() * (-I * nlc)
            return self._solve2(rhs, 2) + shg @ at0(sa)

        self._sol = (P, W1 + corr(sig1, sig2), W2 + corr(sig2, sig1))
        self._rest = (nw_r, a_r)
        return self._sol

    def residuals(self):
        """Residuals of the Heisenberg equations (drive to order 1, weak fields to order 2)."""
        a0, x1, x2 = self.get_sol()
        nw_r, a_r = self._rest
        return ((a0.diff(t_) - self.rhs_pump(a0, x1, x2, nw_r, a_r)).expand(1),
                (x1.diff(t_) - self.rhs_weak(a0, x1, x2, nw_r, a_r)).expand(2),
                (x2.diff(t_) - self.rhs_weak(a0, x2, x1, nw_r, a_r)).expand(2))

    @cached_property
    def phase(self):
        """e^{iφ} = a_0 N_0^{-1/2} of the output drive, to relative order 1/N_0."""
        p = self.processor
        a0 = self.get_sol()[0].with_order(1, False)
        with pe_scope():
            p.func_order = 3
            return a0 @ (a0.adjoint() @ a0) ** Rational(-1, 2)

    def quadrature(self, u=Symbol('u')):
        """X = (y_1 - y_2)/√2, y_1 = u a_1 e^{-iφ} + h.c., y_2 = a_2 e^{-iφ} + h.c., |u| = 1
        (vacuum variance 1)."""
        _, x1, x2 = (w.with_order(2, False) for w in self.get_sol())
        ph = self.phase
        phd = ph.adjoint()
        y1 = (x1 @ phd) * u + (ph @ x1.adjoint()) * (1 / u)
        y2 = x2 @ phd + ph @ x2.adjoint()
        return (y1 - y2) * (1 / sqrt(2))

    @cached_property
    def _fock(self):
        _, x1, x2 = (w.with_order(2, False) for w in self.get_sol())
        phd = self.phase.adjoint()
        n = Symbol('n', positive=True)
        out = {}
        for k, w in (('N1', x1.adjoint() * x1), ('Q', x1 * x2 * phd * phd)):
            v = w.expand(2).eval_vacuum(['a_1', 'a_2']).eval_vacuum(['a_1_1', 'a_2_1']).expr
            out[k] = v.xreplace({b: n for b in v.atoms(BosonNum)})
        return n, out

    def fock_moments(self):
        """(n, {'N1', 'Q'}): <N_1>, <a_1 a_2 e^{-2iφ}> in |n>|vac> (n = Symbol('n')); accurate to
        relative order 1/n, with Δk = pm and t = _t free."""
        return self._fock

    @cached_property
    def _variance(self):
        n, mom = self._fock
        g, x, e, E = symbols('g x epsilon E', positive=True)
        U = Symbol('U')
        rep = {n: (1 + x) / e}

        def to_eu(w):  # exponentials of g -> monomials in E = e^g, U = e^{ig}
            def f(z):
                c = expand(z.args[0]).coeff(g)
                cr, ci = c.as_real_imag()
                return E**cr * U**ci
            return cancel(expand(w.rewrite(exp)).replace(lambda z: z.func == exp, f))

        conj = lambda w: w.subs({U: 1 / U, I: -I}, simultaneous=True)
        cf = {}
        for k in ('N1', 'Q'):
            F = mom[k].subs(rep).subs({pm: 2 * nlc / e, t_: g * e / nlc})
            cm = {0: 1, 1: 0, 2: e}  # central moments of x = (n - N_0)/N_0, Poisson(N_0), to O(1/N_0)
            tot, d = 0, F
            for j in range(3):
                tot += d.subs(x, 0) * cm[j] / factorial(j)
                d = diff(d, x)
            avg = series(expand(tot), e, 0, 2).removeO()
            cf[k] = [to_eu(avg.coeff(e, j)) for j in (0, 1)]
        (N10, N11), (Q0, Q1) = cf['N1'], cf['Q']
        r0 = sqrt(factor(cancel(Q0 * conj(Q0)))).replace(Abs, lambda z: z)  # E > 1
        q = Q1 / Q0
        V0 = cancel(1 + 2 * N10 - 2 * r0)
        V1 = cancel(2 * N11 - r0 * (q + conj(q)))
        return g, expand(V0).subs(E, exp(g)), expand(V1).subs(E, exp(g))

    def quadrature_variance(self):
        """(g, V_0, V_1): min_u <X²> = V_0 + V_1 / N_0 + O(1/N_0²), coherent drive |α|² = N_0,
        Δk = 2χN_0, g = χ N_0 t, n_m further vacuum pairs (the symbol nm). Only the terms of X²
        that conserve N_1 - N_2 survive, and e^{-iφ} e^{iφ} = 1, so
        <X²> = 1 + <N_1> + <N_2> - 2 Re(u <a_1 a_2 e^{-2iφ}>)."""
        return self._variance
