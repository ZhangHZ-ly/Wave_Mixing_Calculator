"""
Steady state of open wave-mixing systems by the adjoint Lindbladian on normally ordered symbols, and the
single-pair OPO as a series in 1/N_th.

Symbols: an operator with normally ordered symbol f(α, β) (β ~ α*) is multiplied as
    a·f = (α + ∂_β) f,  a†·f = β f,  f·a = α f,  f·a† = (β + ∂_α) f,
so the adjoint Lindbladian L†(X) = i[H, X] + Σ γ (L†XL - {L†L, X}/2) acts on f as a second-order
differential operator: the generator of the positive-P process (drift and diffusion of its variables).
"""
from collections import defaultdict
from functools import cached_property
from itertools import combinations_with_replacement
import math
from sympy.core.add import Add
from sympy.core.function import diff, expand
from sympy.core.mul import Mul
from sympy.core.numbers import I, Integer
from sympy.core.power import Pow
from sympy.core.symbol import Symbol, symbols
from sympy.core.sympify import sympify
from sympy.polys.polytools import Poly, factor
from sympy.simplify.simplify import nsimplify
from sympy.solvers.solvers import solve
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.dagger import Dagger
from sympy.polys.matrices import DomainMatrix

__all__ = ['AdjointLindblad', 'stationary_moments', 'OPO']


def _words(expr):
    out = []
    for term in Add.make_args(expand(expr)):
        c, nc = term.args_cnc()
        word = []
        for f in nc:
            base, k = (f.base, int(f.exp)) if isinstance(f, Pow) else (f, 1)
            if isinstance(base, BosonOp):
                word += [(str(base.name), int(not base.is_annihilation))] * k
            else:
                raise TypeError(f'not a boson operator: {base}')
        out.append((Mul(*c), word))
    return out


class AdjointLindblad:
    """L† on normally ordered symbols. `hamiltonian`: expression in BosonOp; `jumps`: [(rate, L)] with L an
    expression in BosonOp. Symbols of mode a are `alpha[a.name]`, `beta[a.name]`."""

    def __init__(self, hamiltonian, jumps=()):
        self.h = _words(hamiltonian)
        self.jumps = [(rate, _words(L), _words(Dagger(L)), _words(Dagger(L) * L)) for rate, L in jumps]
        names = sorted({n for _, w in self.h + [t for j in self.jumps for t in j[1]] for n, _ in w}, key=str)
        self.alpha = {n: Symbol(f'alpha_{n}') for n in names}
        self.beta = {n: Symbol(f'beta_{n}') for n in names}

    def _left(self, words, f):
        out = 0
        for c, w in words:
            g = f
            for n, dag in reversed(w):
                g = expand(self.beta[n] * g if dag else self.alpha[n] * g + diff(g, self.beta[n]))
            out += c * g
        return out

    def _right(self, words, f):
        out = 0
        for c, w in words:
            g = f
            for n, dag in w:
                g = expand(self.beta[n] * g + diff(g, self.alpha[n]) if dag else self.alpha[n] * g)
            out += c * g
        return out

    def __call__(self, f):
        out = I * (self._left(self.h, f) - self._right(self.h, f))
        for rate, L, Ld, LdL in self.jumps:
            out += rate * (self._left(Ld, self._right(L, f)) - (self._left(LdL, f) + self._right(LdL, f)) / 2)
        return expand(out)

    def process(self, variables):
        """Drift and diffusion of the variables {Symbol: polynomial in α, β}, written in these variables:
        (drift list, diffusion matrix) in the order of `variables`; raises if they do not close."""
        syms, polys = list(variables), list(variables.values())
        drift = [self._express(self(p), syms, polys) for p in polys]
        dmat = [[None] * len(syms) for _ in syms]
        for i in range(len(syms)):
            for j in range(i, len(syms)):
                pi, pj = polys[i], polys[j]
                d = expand(self(pi * pj) - pi * self(pj) - pj * self(pi))
                dmat[i][j] = dmat[j][i] = self._express(d, syms, polys)
        return drift, dmat

    def _express(self, target, syms, polys):
        gens = list(self.alpha.values()) + list(self.beta.values())
        P = Poly(target, *gens)
        if P.is_zero:
            return Integer(0)
        deg = P.total_degree()
        mins = min(Poly(p, *gens).total_degree() for p in polys)
        cands = [m for n in range(deg // max(mins, 1) + 1)
                 for m in combinations_with_replacement(range(len(syms)), n)]
        cs = symbols(f'c0:{len(cands)}')
        trial = sum(c * Mul(*[polys[i] for i in m]) for c, m in zip(cs, cands))
        eqs = Poly(expand(trial) - target, *gens).coeffs()
        sol = solve(eqs, cs, dict=True)
        if not sol:
            raise ValueError(f'{target} is not a polynomial in the variables')
        free = {c: 0 for c in cs}
        return expand(sum(sympify(sol[0].get(c, c)).subs(free) * Mul(*[syms[i] for i in m])
                             for c, m in zip(cs, cands)))


def _monomials(nv, n):
    out = []
    for c in combinations_with_replacement(range(nv), n):
        e = [0] * nv
        for i in c:
            e[i] += 1
        out.append(tuple(e))
    return out


def _generator_terms(xs, A, D, xbar, eps):
    xi = symbols(f'xi0:{len(xs)}')
    sub = {x: xbar[x] + eps * z for x, z in zip(xs, xi)}
    terms = defaultdict(dict)

    def put(expr, key):
        for mon, c in Poly(expand(expr), eps, *xi).terms():
            d = terms[mon[0]].setdefault(key, {})
            d[mon[1:]] = d.get(mon[1:], 0) + c
    for i in range(len(xs)):
        put(expand(A[i].subs(sub, simultaneous=True)) / eps, (i, None))
        for j in range(len(xs)):
            if D[i][j] != 0:
                put(expand(D[i][j].subs(sub, simultaneous=True)) / eps**2 / 2, (i, j))
    return terms


def _apply_terms(terms_k, alpha):
    out = defaultdict(int)
    for (i, j), poly in terms_k.items():
        base = list(alpha)
        if j is None:
            if not alpha[i]:
                continue
            c0 = alpha[i]; base[i] -= 1
        elif i == j:
            if alpha[i] < 2:
                continue
            c0 = alpha[i] * (alpha[i] - 1); base[i] -= 2
        else:
            if not (alpha[i] and alpha[j]):
                continue
            c0 = alpha[i] * alpha[j]; base[i] -= 1; base[j] -= 1
        for mono, c in poly.items():
            out[tuple(b + m for b, m in zip(base, mono))] += c0 * c
    return out


def stationary_moments(xs, A, D, xbar, eps, order, degree):
    """Small-noise expansion of the stationary state of dx = A dt + noise, <dx dx^T> = D dt, D = O(eps²), around
    the stable fixed point xbar: m[j][alpha] = coefficient of eps^j in E[ξ^alpha], ξ = (x - xbar)/eps,
    for j <= order and |alpha| <= degree."""
    nv = len(xs)
    terms = _generator_terms(xs, A, D, xbar, eps)
    m = []
    for j in range(order + 1):
        mj = {(0,) * nv: Integer(1 if j == 0 else 0)}
        for n in range(1, degree + order - j + 1):
            mons = _monomials(nv, n)
            if (n + j) % 2:
                mj.update({a: Integer(0) for a in mons})
                continue
            idx = {a: r for r, a in enumerate(mons)}
            M = [[0] * len(mons) for _ in mons]
            rhs = [0] * len(mons)
            for r, a in enumerate(mons):
                for k in range(min(j, max(terms)) + 1):
                    for beta, c in _apply_terms(terms.get(k, {}), a).items():
                        if k == 0 and sum(beta) == n:
                            M[r][idx[beta]] += c
                        else:
                            rhs[r] -= c * (mj if k == 0 else m[j - k])[beta]
            Md = DomainMatrix.from_list_sympy(len(mons), len(mons), M)
            bd = DomainMatrix.from_list_sympy(len(mons), 1, [[v] for v in rhs])
            dom = Md.domain.unify(bd.domain)
            sol = Md.convert_to(dom).to_field().lu_solve(bd.convert_to(dom).to_field()).to_Matrix()
            mj.update({a: (factor(v) if v.free_symbols else v) for a, v in zip(mons, sol)})
        m.append(mj)
    return m


class OPO:
    """Single-pair OPO: H = iκ(a_0 a_1†a_2† - h.c.) + iE(a_0† - a_0), losses γ_0 = r (pump) and γ = 1
    (signal, idler). Units: κ = 1/(2√N), E = σ r/(4κ); N = N_th is the intracavity pump photon number at
    threshold and σ the drive in units of the threshold drive. Steady state as a series in ε² = 1/N."""

    def __init__(self, r=1):
        self.r = nsimplify(r)

    @cached_property
    def process(self):
        """(variables, drift, diffusion) of (X0, B0, Y, Yp, W) = ε(α0, β0), ε²(α1α2, β1β2, β1α1 + β2α2),
        with symbols sigma, epsilon."""
        a0, a1, a2 = BosonOp('a_0'), BosonOp('a_1'), BosonOp('a_2')
        kap, E = symbols('kappa E', positive=True)
        al = AdjointLindblad(I * kap * (a0 * Dagger(a1) * Dagger(a2) - Dagger(a0) * a1 * a2)
                             + I * E * (Dagger(a0) - a0), [(self.r, a0), (1, a1), (1, a2)])
        A, B = al.alpha, al.beta
        xs = symbols('X0 B0 Y Yp W')
        scale = [1, 1, 2, 2, 2]
        var = dict(zip(xs, [A['a_0'], B['a_0'], A['a_1'] * A['a_2'], B['a_1'] * B['a_2'],
                            B['a_1'] * A['a_1'] + B['a_2'] * A['a_2']]))
        drift, dmat = al.process(var)
        sig, eps = symbols('sigma epsilon', positive=True)
        sub = {kap: eps / 2, E: sig * self.r / (2 * eps)}
        sub.update({x: x / eps**s for x, s in zip(xs, scale)})
        drift = [expand(eps**s * d.subs(sub, simultaneous=True)) for s, d in zip(scale, drift)]
        dmat = [[expand(eps**(si + sj) * d.subs(sub, simultaneous=True)) for sj, d in zip(scale, row)]
                for si, row in zip(scale, dmat)]
        return xs, drift, dmat

    def series(self, sigma, order=2):
        """Coefficients c_j (j = 0..order) of <O> = N Σ_j c_j N^{-j} for O in N1 = a_1†a_1, N0 = a_0†a_0,
        a1a2 = a_1 a_2, VarD = Var(N1 - N2); σ ≠ 1 (a number)."""
        xs, drift, dmat = self.process
        sigma = nsimplify(sigma)
        s, eps = symbols('sigma epsilon', positive=True)
        A = [d.subs(s, sigma) for d in drift]
        D = [[d.subs(s, sigma) for d in row] for row in dmat]
        X0, B0, Y, Yp, W = xs
        if sigma < 1:
            xbar = {X0: sigma, B0: sigma, Y: 0, Yp: 0, W: 0}
        else:
            yb = self.r * (sigma - 1)
            xbar = {X0: 1, B0: 1, Y: yb, Yp: yb, W: 2 * yb}
        m = stationary_moments(xs, A, D, xbar, eps, 2 * order + 1, 2)
        z = symbols('z0:5')

        def mean(mono):
            x = [xbar[v] + eps * zi for v, zi in zip(xs, z)]
            out = 0
            for mon, c in Poly(expand(Mul(*[xi**e for xi, e in zip(x, mono)])), eps, *z).terms():
                for j, mj in enumerate(m):
                    v = mj.get(mon[1:])
                    if v:
                        out += c * v * eps**(mon[0] + j)
            return expand(out)
        ew = mean((0, 0, 0, 0, 1))
        obs = {'N1': ew / 2, 'N0': mean((1, 1, 0, 0, 0)), 'a1a2': mean((0, 0, 1, 0, 0)),
               'VarD': ew - (mean((1, 0, 0, 1, 0)) + mean((0, 1, 1, 0, 0))) / 2}
        return {k: [expand(v).coeff(eps, 2 * j) for j in range(order + 1)] for k, v in obs.items()}

    def threshold_signal(self, sigma, N):
        """Leading <N1> uniformly across threshold, σ - 1 = O(N^{-1/2}): N/2 times the mean of a normal
        variable of mean 2r(σ - 1) and variance r/N truncated to positive values (error O(1));
        √(rN/(2π)) at σ = 1."""
        r = float(self.r)
        mu, sd = 2 * r * (sigma - 1), math.sqrt(r / N)
        a = mu / sd
        phi, Phi = math.exp(-a * a / 2) / math.sqrt(2 * math.pi), 0.5 * math.erfc(-a / math.sqrt(2))
        return N / 2 * (mu + sd * phi / Phi)
