"""
Single-mode second-harmonic generation from a strong fundamental field.

The Hamiltonian is H = (ħχ/2) (a_1² a_0† + a_1†² a_0) with the second harmonic a_0 (weak input,
order 0) and the fundamental a_1 (strong, order -1); χ is of order 1. With the conserved
L = N_1/2 + N_0 both fields obey closed second-order equations,
    d²a_1/dt² = χ² [L a_1 - a_1† a_1 a_1](t),
    d²a_0/dt² = χ² [-(2L + 1/2) a_0 + 2 a_0† a_0 a_0](t),
of the form solved by TWMDualSolver, whose recursion is used here at m = 1: the coefficients are
polynomials in u, sinh u, 1/cosh u, cosh u and n = N_0, with u = χ t sqrt(L) and λ = L^(-1/2).
The leading order is the classical solution a_1 / cosh u, -(i/2) λ a_1² tanh u.
"""
from __future__ import annotations
from sympy.core.add import Add
from sympy.core.numbers import I, Rational
from sympy.core.symbol import Symbol
from sympy.functions.elementary.hyperbolic import cosh, sinh
from sympy.functions.elementary.miscellaneous import sqrt
from sympy.polys.domains import QQ
from .dsolve_lame import HYPERBOLIC
from .jacobi.elliptic_algebra import EllipticAlgebra
from .op_pattern.boson_pattern import BosonNum
from .twm_dual_stimulated import TWMDualSolver, _MODES, _cheb_expi
from .wm_variables import a_p, a_s

__all__ = ['SHGSolver', 'exact_shg_apply']

R = HYPERBOLIC.R
_n, _u, _S = R.gens[:3]
_half = Rational(1, 2)


class HyperbolicAlgebra(EllipticAlgebra):
    """Coefficients in (N_0, N_1): series in λ = L^(-1/2) with functions of u = χ t sqrt(L) and n = N_0."""
    space = HYPERBOLIC

    def __init__(self):
        self.nops = N0, N1 = BosonNum(a_p.name), BosonNum(a_s.name)
        self.sig = (self.nops, 'shg')
        self.nmode = {N0: 0, N1: 1}
        self.N = [{0: _n}, {-2: R(2), 0: -2 * _n}]

    def lshift(self, dN):
        return 0, QQ(dN[1], 2) + dN[0], dN[0]

    def shift_ring(self, r, p, _, dL, dn, K):
        """Taylor coefficients along the shift of L at fixed time, through λ^(p+2K); n is shifted exactly."""
        out, f, diff_u = {}, r, HYPERBOLIC.diff_u
        for i in range(K + 1 if dL else 1):
            if i:
                f = _u * diff_u(f) - (p + 2 * i - 2) * f
                f = f * (dL / (2 * i))
            if not f:
                break
            out[p + 2 * i] = f.compose(_n, _n + dn) if dn else f
        return out

    def symbols(self, chi_t=None):
        """SymPy expressions of L and n in the number operators, and u = chi_t sqrt(L)."""
        N0, N1 = self.nops
        L = N1 / 2 + N0
        return dict(L=L, n=N0) if chi_t is None else dict(L=L, n=N0, u=chi_t * sqrt(L))

    def to_expr(self, f, chi_t=None):
        """SymPy expression of an LSeries: in the number operators if chi_t is given, else in λ, u, n."""
        if chi_t is None:
            lam, u, n = Symbol('λ', positive=True), Symbol('u', real=True), Symbol('n')
        else:
            sy = self.symbols(chi_t)
            lam, u, n = 1 / sqrt(sy['L']), sy['u'], sy['n']
        sub = dict(zip(R.symbols, (n, u, sinh(u), cosh(u), I)))
        return Add(*[lam**p * r.as_expr().xreplace(sub) for p, r in f.items()])

    def evaluator(self, nvals, chi_t):
        """Function returning the numerical value (mpmath) of an LSeries at (N_0, N_1) = nvals, χt = chi_t."""
        import mpmath
        L = mpmath.mpf(nvals[1]) / 2 + nvals[0]
        u, lam = chi_t * mpmath.sqrt(L), 1 / mpmath.sqrt(L)
        gv = [nvals[0], u, mpmath.sinh(u), mpmath.cosh(u), mpmath.mpc(0, 1)]
        return lambda f: sum(lam**p * HYPERBOLIC.evaluate(r, gv, mpmath.mpf(1)) for p, r in f.items())


class SHGSolver(TWMDualSolver):
    """
    Perturbative Heisenberg solution of single-mode second-harmonic generation from a strong
    fundamental a_1 (order -1), with a weak input a_0 (order 0) of the second harmonic.

    The methods are those of TWMDualSolver with the targets 0 (a_0) and 1 (a_1) and the Fock
    states (n_0, n_1). The orbit is a separatrix: the corrections grow exponentially with u
    and hold for e^u well below sqrt(N_1).
    """
    _target = {0: ((-2, -1), -_half, 2, (0, 2, 0), _half),
               1: ((1, _half), 0, -1, (1, -1, 0), 1)}
    _sn = _S * HYPERBOLIC.sech

    def __init__(self):
        self.weak = 0
        self.alg = HyperbolicAlgebra()
        self._start({a_s: -1})

    def _strong_lead(self, t):
        return HYPERBOLIC.sech


def exact_shg_apply(target, fock, chi_t):
    """
    Exact action of the Heisenberg operator a_0(t) or a_1(t) (target 0 or 1) on the Fock state
    |n_0, n_1>, propagated in the conserved blocks N_1 + 2 N_0. Returns {(n_0, n_1): amplitude}.
    """
    target = _MODES[target]
    n0, n1 = fock
    chi_t, M = float(chi_t), n1 + 2 * n0

    def beta(M):
        return [((k + 1.0) * (M - 2 * k) * (M - 2 * k - 1))**0.5 / 2 for k in range(M // 2)]

    v = [0j] * (M // 2 + 1)
    v[n0] = 1
    v = _cheb_expi(beta(M), v, -chi_t)
    M1 = M - (1 if target else 2)
    if M1 < 0:
        return {}
    if target:
        w = [(M - 2 * k)**0.5 * x for k, x in enumerate(v)][:M1 // 2 + 1]
    else:
        w = [(k + 1)**0.5 * x for k, x in enumerate(v[1:])]
    w = _cheb_expi(beta(M1), w, chi_t)
    return {(k, M1 - 2 * k): x for k, x in enumerate(w)}
