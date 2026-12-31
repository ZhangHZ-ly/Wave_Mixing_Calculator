"""
Closed-form Lamé solver for coefficients that are polynomials in elliptic or hyperbolic functions.

JACOBI: functions sn, cn, dn(u|m) and Jacobi's epsilon E(u|m), with coefficients rational in m.
HYPERBOLIC: the case m = 1 in sinh u and cosh u (negative powers of cosh u allowed).

Each LameFunctions object holds the polynomials `R` in its functions, u, the weak number n and the
imaginary unit j, their reduction, derivatives and integrals, and the table `LAME` of the
fundamental solutions, from which solve_lame builds the solution for a source by variation of
constants. An integral outside the function set (e.g. ∫E du, ∫tanh u du) raises ObstructionError.
"""
from __future__ import annotations
from functools import lru_cache
from sympy.core.numbers import Rational
from sympy.core.symbol import Symbol
from sympy.polys.domains import QQ, ZZ
from sympy.polys.rings import ring

__all__ = ['m', 'M', 'LameFunctions', 'JACOBI', 'HYPERBOLIC', 'ObstructionError', 'conj']


class ObstructionError(ArithmeticError):
    """The antiderivative is not a polynomial in the functions (e.g. ∫E du = log θ4 + ...)."""


def conj(f):
    """Complex conjugate (j -> -j, the last generator; every other generator is real)."""
    return f.new({mon: (-co if mon[-1] else co) for mon, co in f.iterterms()})


class LameFunctions:
    """Operations common to both function sets. Generator 0 is n, 1 is u and the last one is j."""
    # indices of the generators that are 1 at u = 0 (the others except n, j vanish), and of E(u)
    _one, _eps = (), None

    def mul(self, f, g):
        return self.red(f * g)

    def at0(self, f):
        """Value at u = 0."""
        out = {}
        for mon, co in f.iterterms():
            if not any(e for i, e in enumerate(mon[1:-1], 1) if i not in self._one):
                b = (mon[0], *[0] * (len(mon) - 2), mon[-1])
                out[b] = out.get(b, 0) + co
        return self.R(out)

    # --------------------------------- integration in u -------------------------------------
    def _split(self, f):
        """Groups f by the powers (a, b) of (u, E)."""
        out = {}
        for mon, co in f.iterterms():
            mm = list(mon)
            a, mm[1] = mm[1], 0
            b = 0
            if self._eps:
                b, mm[self._eps] = mm[self._eps], 0
            out.setdefault((a, b), {})[tuple(mm)] = co
        return {k: self.R(v) for k, v in out.items()}

    def antideriv(self, f):
        """
        F with dF/du = f, by recursion on the total degree in (u, E): u^a E^b P with
        P = Q' + α + β E' (_primitive) is (u^a E^b Q)' - (lower degree) + α u^a E^b + β u^a E^b E'.
        """
        R, res = self.R, self.R.zero
        u, E = R.gens[1], R.gens[self._eps] if self._eps else R.one
        groups = self._split(f)
        while groups:
            dmax = max(a + b for a, b in groups)
            pure, pureE = {}, {}   # coefficients of u^a E^b and of u^a E^b E'
            for a, b in [k for k in groups if sum(k) == dmax]:
                Q, al, be = self._primitive(groups.pop((a, b)))
                if Q:
                    res += self.mul(u**a * E**b, Q)
                    low = R.zero
                    if a:
                        low += a * u**(a - 1) * E**b * Q
                    if b:
                        low += b * u**a * E**(b - 1) * self.mul(self._dE, Q)
                    for kk, v in self._split(self.red(-low)).items():
                        groups[kk] = groups.get(kk, R.zero) + v
                if al:
                    pure[a, b] = pure.get((a, b), R.zero) + al
                if be:
                    pureE[a, b] = be
            # u^a E^b E' = [(u^a E^(b+1))' - a u^(a-1) E^(b+1)] / (b+1)
            for (a, b), v in pureE.items():
                res += v * u**a * E**(b + 1) * Rational(1, b + 1)
                if a:
                    pure[a - 1, b + 1] = pure.get((a - 1, b + 1), R.zero) - v * Rational(a, b + 1)
            for (a, b), v in pure.items():
                if v and b:
                    raise ObstructionError(f'non-elementary term u^{a} E^{b}')
                res += v * u**(a + 1) * Rational(1, a + 1)
            groups = {k: v for k, v in groups.items() if v}
        return self.red(res)

    def integrate0(self, f):
        """∫_0^u f du."""
        F = self.antideriv(f)
        return F - self.at0(F)

    # -------------------------------------- solution ----------------------------------------
    def lame(self, V):
        """(y1, y2) of y'' = V y with y1(0) = y2'(0) = 1, y1'(0) = y2(0) = 0."""
        key = self._lame_key(V)
        if key not in self.LAME:
            raise ValueError(f'no closed-form Lamé solutions tabulated for {V.as_expr()}')
        return self.LAME[key]

    def solve_lame(self, V, src, y0, dy0):
        """
        Solves y'' - V y = src with y(0) = y0, y'(0) = dy0 by variation of constants:
        y = y0 y1 + dy0 y2 + y2 ∫_0^u y1 src - y1 ∫_0^u y2 src.
        """
        mul, (y1, y2) = self.mul, self.lame(V)
        out = mul(y1, y0) + mul(y2, dy0)
        if src:
            out += mul(y2, self.integrate0(mul(y1, src))) - mul(y1, self.integrate0(mul(y2, src)))
        return self.red(out)

    def _number(self, co, mval):
        return int(co.numerator) / (mval**0 * int(co.denominator))

    def evaluate(self, f, gvals, mval):
        """
        Numerical value of f at the generator values gvals, in the order of R.gens, and the
        parameter mval (1 for hyperbolic functions; numbers of any type supporting arithmetic, e.g. mpmath numbers).
        """
        out = 0
        for mon, co in f.iterterms():
            v = self._number(co, mval)
            for e, g in zip(mon, gvals):
                if e:
                    v *= g**e
            out += v
        return out


# ============================================================================================
# Jacobi functions: c² = 1 - s², d² = 1 - m s², E' = d²
# ============================================================================================

m = Symbol('m')
_K = ZZ.frac_field(m)  # Q(m), with integer numerators and denominators
M = _K.convert(m)
_U, _EE, _S, _C, _D, _J = range(1, 7)


class JacobiFunctions(LameFunctions):
    """Q(m)[n, u, E, s, c, d, j] with s, c, d = sn, cn, dn(u|m) and E = ∫_0^u dn²."""
    R = ring('n u E s c d j', _K)[0]
    _one, _eps = (_C, _D), _EE

    def __init__(self):
        _, u, E, s, c, d, _ = self.R.gens
        m, red = M, self.red
        self._dE = 1 - m * s**2
        # derivatives in m at fixed u
        X = (u * (1 - m) - E) * (1 / (2 * m * (1 - m)))
        dphi = -d * E * (1 / (2 * m * (1 - m))) + d * u * (1 / (2 * m)) + s * c * (1 / (2 * (1 - m)))
        self._dm = {
            s: red(c * d * X + s * c**2 * (1 / (2 * (1 - m)))),
            c: red(-s * dphi),
            d: red(-s**2 * d * (1 / (2 * (1 - m))) - m * s * c * X),
            E: red((E - u) * (1 / (2 * m)) + d * dphi),
        }
        # y'' = (ν(ν+1) m sn² - h) y, keyed by (ν, h)
        one = _K.one
        self.LAME = {k: (red(y1), red(y2)) for k, (y1, y2) in {
            (1, one): (c, (c * ((1 - m) * u - E) + s * d) * (1 / (1 - m))),
            (1, m): (d, (E * d - m * s * c) * (1 / (1 - m))),
            (1, 1 + m): (c * d - s * (u - E), s),
            (2, 1 + m): (c * d, ((1 - m) * u * c * d - (1 + m) * E * c * d + (1 + m**2) * s
                                 - m * (1 + m) * s**3) * (1 / (1 - m)**2)),
            (2, 1 + 4 * m): (c - u * s * d + ((2 * m - 1) * E * s * d + m * (1 - 2 * m) * c * s**2)
                             * (1 / (m - 1)), s * d),
            (2, 4 + m): (d - 2 * u * s * c + ((m - 2) * E * s * c + (2 - m) * d * s**2) * (1 / (m - 1)),
                         s * c),
        }.items()}

    @staticmethod
    @lru_cache(maxsize=None)
    def _cd_pow(kc, kd):
        """(1 - s²)^kc (1 - m s²)^kd."""
        s = JacobiFunctions.R.gens[_S]
        return tuple((mon[_S], co) for mon, co in ((1 - s**2)**kc * (1 - M * s**2)**kd).iterterms())

    def red(self, f):
        """Reduces c², d², j² in a polynomial."""
        if all(mon[_C] < 2 and mon[_D] < 2 and mon[_J] < 2 for mon in f.itermonoms()):
            return f
        out, zero = self.R.zero, _K.zero
        for mon, co in f.iterterms():
            ec, ed, ej = mon[_C], mon[_D], mon[_J]
            base = list(mon)
            base[_C], base[_D], base[_J] = ec & 1, ed & 1, ej & 1
            if ej & 2:
                co = -co
            for power, factor in self._cd_pow(ec >> 1, ed >> 1):
                base[_S] = mon[_S] + power
                exp = tuple(base)
                out[exp] = out.get(exp, zero) + co * factor
        out.strip_zero()
        return out

    def mul(self, f, g):
        R = self.R
        if not R.is_element(f) or not R.is_element(g):
            return self.red(f * g)
        out, zero = R.zero, _K.zero
        for a, x in f.iterterms():
            for b, y in g.iterterms():
                mon = R.monomial_mul(a, b)
                out[mon] = out.get(mon, zero) + x * y
        out.strip_zero()
        return self.red(out)

    def diff_u(self, f):
        """∂/∂u at fixed m."""
        if not f:
            return f
        _, u, E, s, c, d, _ = self.R.gens
        return self.red(f.diff(u) + f.diff(E) * self._dE + f.diff(s) * c * d
                        - f.diff(c) * s * d - f.diff(d) * M * s * c)

    def diff_m(self, f):
        """∂/∂m at fixed u."""
        if not f:
            return f
        r = self.R({mon: co.diff(_K.gens[0]) for mon, co in f.iterterms()})
        for g, dg in self._dm.items():
            if df := f.diff(g):
                r += df * dg
        return self.red(r)

    @lru_cache(maxsize=1024)
    def diff_um(self, f, a, b):
        """∂_u^a ∂_m^b f (cached)."""
        if a:
            return self.diff_u(self.diff_um(f, a - 1, b))
        return self.diff_m(self.diff_um(f, 0, b - 1)) if b else f

    @lru_cache(maxsize=None)
    def _even_red(self, k):
        """s^(2k) = Q' + α + β d²; returns (Q, α, β)."""
        if k == 0:
            return self.R.zero, _K.one, _K.zero
        if k == 1:
            return self.R.zero, 1 / M, -1 / M
        # (s^(2k-3) c d)' = (2k-3) s^(2k-4) - (2k-2)(1+m) s^(2k-2) + (2k-1) m s^(2k)
        (q1, a1, b1), (q2, a2, b2) = self._even_red(k - 1), self._even_red(k - 2)
        _, _, _, s, c, d, _ = self.R.gens
        f, x, y = 1 / ((2 * k - 1) * M), 2 * k - 3, (2 * k - 2) * (1 + M)
        return self.red((s**x * c * d - x * q2 + y * q1) * f), (y * a1 - x * a2) * f, (y * b1 - x * b2) * f

    def _primitive(self, P):
        """P = Q' + α + β d² for P of the terms s^(2k) and s^(2k+1) c d."""
        R = self.R
        Q, al, be = R.zero, R.zero, R.zero
        for mon, co in P.iterterms():
            ks, kc, kd = mon[_S], mon[_C], mon[_D]
            coef = R({(*mon[:_S], 0, 0, 0, mon[_J]): co})
            if kc == 0 and kd == 0 and ks % 2 == 0:
                q, a, b = self._even_red(ks // 2)
                Q += coef * q
                al += coef * a
                be += coef * b
            elif kc == 1 and kd == 1 and ks % 2 == 1:
                Q += coef * R.gens[_S]**(ks + 1) * Rational(1, ks + 1)
            else:
                raise ObstructionError(f'integrand term s^{ks} c^{kc} d^{kd} has no such antiderivative')
        return self.red(Q), al, be

    def _lame_key(self, V):
        s2 = self.R.gens[_S]**2
        A, h = V.coeff(s2), -V.coeff(1)
        if V != A * s2 - h or A not in (2 * M, 6 * M):
            raise ValueError(f'not a Lamé potential of degree 1 or 2: {V.as_expr()}')
        return (1 if A == 2 * M else 2), h

    def _number(self, co, mval):
        num, den = (sum(mval**e[0] * int(c.numerator) / int(c.denominator) for e, c in p.iterterms())
                    for p in (co.numer, co.denom))
        return num / den


# ============================================================================================
# Hyperbolic functions (m = 1): S² = C² - 1
# ============================================================================================

class HyperbolicFunctions(LameFunctions):
    """Q[n, u, S, C, 1/C, j] with S, C = sinh, cosh(u); at most one factor S."""
    R = ring('n u S C j', QQ)[0]
    _one = (3,)

    def __init__(self):
        _, u, S, C, _ = self.R.gens
        sech = self.sech = self.R({(0, 0, 0, -1, 0): 1})
        half = QQ(1, 2)
        # y'' = (a - b / cosh² u) y, keyed by (a, b)
        self.LAME = {
            (1, 2): (sech, (S + u * sech) * half),
            (1, 6): ((3 * sech - C - 3 * u * S * sech**2) * half, S * sech**2),
            (0, 2): (1 - u * S * sech, S * sech),
            (4, 6): (sech**2, (2 * S * C + 3 * S * sech + 3 * u * sech**2) * QQ(1, 8)),
        }

    def red(self, f):
        """Reduces S² and j² in a polynomial."""
        while any(mon[2] > 1 or mon[4] > 1 for mon in f.itermonoms()):
            out = {}
            for (n, u, s, c, j), co in f.iterterms():
                if j > 1:
                    j, co = j & 1, -co if j & 2 else co
                for e, v in ((c, co),) if s < 2 else ((c + 2, co), (c, -co)):
                    mon = n, u, s if s < 2 else s - 2, e, j
                    out[mon] = out.get(mon, 0) + v
            f = self.R(out)
        return f

    def diff_u(self, f):
        """∂/∂u."""
        _, u, S, C, _ = self.R.gens
        return self.red(f.diff(u) + f.diff(S) * C + f.diff(C) * S)

    @lru_cache(maxsize=None)
    def _cosh_red(self, k):
        """C^k = Q' + α + β/C; returns (Q, α, β). From (S C^(k-1))' = k C^k - (k-1) C^(k-2)."""
        R = self.R
        if k in (0, -1):
            return R.zero, QQ(k + 1), QQ(-k)
        if k == 1:
            return R.gens[2], QQ(0), QQ(0)
        i, e, x, y = (k - 2, k - 1, QQ(1, k), QQ(k - 1, k)) if k > 0 else \
            (k + 2, k + 1, QQ(-1, k + 1), QQ(k + 2, k + 1))
        q, a, b = self._cosh_red(i)
        return R({(0, 0, 1, e, 0): x}) + q * y, a * y, b * y

    def _primitive(self, P):
        """P = Q' + α."""
        R = self.R
        Q, al, rest = R.zero, R.zero, R.zero
        for (n, _, s, c, j), co in P.iterterms():
            if s and c != -1:
                Q += R({(n, 0, 0, c + 1, j): co / (c + 1)})
            elif s:
                rest += R({(n, 0, s, c, j): co})
            else:
                coef = R({(n, 0, 0, 0, j): co})
                q, a, b = self._cosh_red(c)
                Q += coef * q
                al += coef * a
                rest += coef * b * self.sech
        if rest:
            raise ObstructionError(f'non-elementary integrand {rest.as_expr()}')
        return Q, al, R.zero

    def _lame_key(self, V):
        b = -V.get((0, 0, 0, -2, 0), 0)
        a = V + b * self.sech**2
        return (a.coeff(1), b) if a == a.coeff(1) else None


JACOBI, HYPERBOLIC = JacobiFunctions(), HyperbolicFunctions()
