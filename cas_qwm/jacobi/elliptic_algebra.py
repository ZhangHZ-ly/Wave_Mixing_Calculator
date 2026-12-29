"""
λ-series of Jacobi functions for pattern forms (PF).

Three number operators (N_1, N_2, N_3) are mapped linearly onto two large quantities L_X, L_Y and
one parameter n,
    L_X = Σ x_k N_k,  L_Y = Σ y_k N_k,  n = Σ z_k N_k,
with m = ε L_X / L_Y, λ = L_Y^(-1/2) and the elliptic argument u = χ t sqrt(L_Y). A function of
the number operators is an LSeries {p: f_p} = Σ λ^p f_p(u, m, n). NumShift shifts the arguments
of its EllipticTail exactly. EllipticExpansion truncates each PF coefficient using its key order
and the directional derivatives of the Jacobi functions along the shift.
"""
from __future__ import annotations
from copy import copy
from sympy.core.add import Add
from sympy.core.function import Function
from sympy.core.numbers import I, Integer, Rational
from sympy.core.singleton import S
from sympy.core.symbol import Symbol
from sympy.functions.elementary.miscellaneous import sqrt
from sympy.matrices import Matrix
from sympy.polys.domains import QQ
from ..op_pattern.boson_pattern import BosonNum
from ..pattern_perturb import PE, PF, OPF
from ..pattern_perturb.perturb_expander import GenCache
from .jacobi import jacobi_sn, jacobi_cn, jacobi_dn, jacobi_epsilon
from .dsolve_lame import m as _m, R, M, mul, red, conj, key, diff_um, evaluate

__all__ = ['ls_add', 'ls_mul', 'ls_scale', 'ls_map', 'EllipticTail', 'EllipticAlgebra', 'EllipticExpansion']

_n, _u, _E, _s, _c, _d, _j = R.gens


# ============================================================================================
# λ-series: {p: ring element} = Σ λ^p f_p
# ============================================================================================

def ls_add(*fs):
    """Sum of LSeries."""
    out = {}
    for f in fs:
        for p, r in f.items():
            v = out.get(p, R.zero) + r
            if v:
                out[p] = v
            else:
                out.pop(p, None)
    return out


def ls_mul(f, g, maxp, *, after=None):
    """Product of LSeries, truncated at λ^maxp."""
    out = {}
    for p, r in f.items():
        for q, h in g.items():
            if p + q > maxp or (after is not None and p + q <= after):
                continue
            v = out.get(p + q, R.zero) + mul(r, h)
            if v:
                out[p + q] = v
            else:
                out.pop(p + q, None)
    return out


def ls_scale(f, r, dp=0):
    """λ^dp r f for a ring element r."""
    identity = r == R.one
    out = {}
    for p, v in f.items():
        w = red(v) if identity and R.is_element(v) else mul(v, r)
        if w:
            out[p + dp] = w
    return out


def ls_map(f, fn):
    """fn applied to every coefficient."""
    out = {}
    for p, v in f.items():
        w = fn(v)
        if w:
            out[p] = w
    return out


# ============================================================================================
# PF coefficients
# ============================================================================================

_TAILS = []        # id -> (algebra signature, LSeries)
_TAIL_IDS = {}


def _tail_id(sig, f):
    k = (sig, tuple(sorted((p, key(r)) for p, r in f.items())))
    if k not in _TAIL_IDS:
        _TAIL_IDS[k] = len(_TAILS)
        _TAILS.append((sig, dict(f)))
    return _TAIL_IDS[k]


class EllipticTail(Function):
    """
    EllipticTail(id, N_1, N_2, N_3): the function of the number operators given by the registered
    LSeries `id`, with λ, u, m, n expressed in its arguments by the EllipticAlgebra that created
    it. Shifted arguments (e.g. N_2 - 1) represent the exactly shifted function.
    """

    @classmethod
    def eval(cls, *args):
        return None

    def _eval_adjoint(self):
        sig, f = _TAILS[int(self.args[0])]
        return self.func(Integer(_tail_id(sig, ls_map(f, conj))), *self.args[1:])

    def _sympystr(self, printer):
        return 'F%s(%s)' % (self.args[0], ', '.join(printer._print(a) for a in self.args[1:]))


class EllipticExpansion(PE):
    """Expand a bosonic PF with known elliptic coefficients, one pattern key at a time."""

    def __init__(self, alg, orders):
        super().__init__()
        self.alg = alg
        self.update(orders)

    def _caches(self):
        return *super()._caches(), self.alg._shift_cache, self.alg._ls_cache

    def copy(self, cache=False):
        new = super().copy(cache)
        new.alg = copy(self.alg)
        new.alg._shift_cache = self.alg._shift_cache.copy(cache)
        new.alg._ls_cache = self.alg._ls_cache.copy(cache)
        return new

    def leading_order(self, expr):
        if not expr.is_number and self.alg._match(expr):
            return expr, Integer(self.alg._lo(expr))
        return super().leading_order(expr)

    def _expand_expr(self, expr, n, **kwargs):
        # Support mixed expressions through the inherited expand_expr / expand_pf API.
        if not expr.is_number and self.alg._match(expr):
            for p, r in sorted(self.alg.to_ls(expr, int(n)).items()):
                yield self.alg.tail({p: r}), Integer(p)
        else:
            yield from super()._expand_expr(expr, n, **kwargs)

    def key_order(self, key):
        return int(sum(PE.leading_order(self, b)[1] for b in key[0]))

    def terms(self, pf, cap):
        """Yield (pattern key, key order, truncated coefficient series)."""
        if isinstance(pf, OPF):
            pf = self.expand_pf(pf, cap, with_order=True).pf()
        if pf.npf or any(key[1] for key in pf.table):
            raise ValueError('Expected a normally ordered elliptic pattern form')
        for key, expr in pf.table.items():
            order = self.key_order(key)
            series = self.alg.to_ls(expr, cap - order)
            if series:
                yield key, order, series

    def truncate(self, pf, cap):
        return PF({key: self.alg.tail(f) for key, _, f in self.terms(pf, cap)})

    def _sum_pf(self, *terms):
        # Adding tails at one order can cancel entire pattern keys.
        result = super()._sum_pf(*terms)
        return result.apply(lambda e: self.alg.tail(self.alg.to_ls(e, self.alg._lo(e))) if e.is_Add else e)

    def _by_order(self, pf, cap):
        out = {}
        for key, order, f in self.terms(pf, cap):
            for p, r in f.items():
                out.setdefault(order + p, {})[key] = self.alg.tail({p: r})
        return {k: PF(table) for k, table in out.items()}


class EllipticAlgebra:
    """
    Coefficient algebra of LSeries in the number operators `nops` (three BosonNum objects), with
    L_X, L_Y, n given by the integer coefficient tuples `lx`, `ly`, `ln` over `nops` and
    m = eps L_X / L_Y.
    """

    def __init__(self, nops, lx, ly, ln, eps=1):
        self.nops = tuple(nops)
        self.lx, self.ly, self.ln = tuple(lx), tuple(ly), tuple(ln)
        self.eps = eps
        self.sig = (self.nops, self.lx, self.ly, self.ln, eps)
        self.nmode = {N: k for k, N in enumerate(self.nops)}
        # number operators in (L_X, L_Y, n) = (ε m λ^-2, λ^-2, n)
        inv = Matrix([self.lx, self.ly, self.ln]).inv()
        self.N = []
        for k in range(3):
            a, b, c = (QQ.convert(inv[k, i]) for i in range(3))
            self.N.append({p: r for p, r in ((-2, R(a * eps) * M + R(b)), (0, c * _n)) if r})
        self._shift_cache = GenCache()
        self._ls_cache = GenCache()

    def lshift(self, dN):
        """Number shift dN -> (dL_X, dL_Y, dn)."""
        return tuple(sum(c * d for c, d in zip(row, dN)) for row in (self.lx, self.ly, self.ln))

    # ------------------------------------- shifts -----------------------------------------
    def shift_ring(self, r, p, dLX, dLY, dn, K):
        """Taylor coefficients along the number shift at fixed time, through λ^(p+2K)."""
        if K == 0 or not (dLX or dLY):
            return {p: r.compose(_n, _n + dn) if dn else r}
        # Acting on λ^q f, the directional derivative raises q by two.
        # The weak occupation is translated exactly, independently of this derivative.
        ck = (key(r), p, dLX, dLY)
        terms = self._shift_cache.get(ck) or (r,)
        while len(terms) <= K and terms[-1]:
            k, f = len(terms), terms[-1]
            q = p + 2 * (k - 1)
            df = diff_um(f, 0, 1) * (self.eps * dLX - M * dLY)
            if dLY:
                df += (_u * diff_um(f, 1, 0) - q * f) * Rational(dLY, 2)
            terms += (df * Rational(1, k),)
        self._shift_cache.put(ck, terms)
        return {p + 2*i: f.compose(_n, _n + dn) if dn else f
                for i, f in enumerate(terms[:K + 1]) if f}

    def shift(self, f, dN, maxp):
        """f(N + dN), truncated at λ^maxp."""
        dLX, dLY, dn = self.lshift(dN)
        out = {}
        for p, r in f.items():
            if p > maxp:
                continue
            for q, v in self.shift_ring(r, p, dLX, dLY, dn, (maxp - p) // 2).items():
                w = out.get(q, R.zero) + v
                if w:
                    out[q] = w
                else:
                    out.pop(q, None)
        return out

    # ------------------------------ PF coefficients ---------------------------------------
    def tail(self, f):
        """The PF coefficient of an LSeries f (1 and 0 stay numbers)."""
        if not f:
            return S.Zero
        if f == {0: R.one}:
            return S.One
        return EllipticTail(Integer(_tail_id(self.sig, f)), *self.nops)

    def series(self, e):
        """Exact LSeries of a canonical coefficient: a number, an unshifted tail or a sum of them."""
        if e.is_Add:
            return ls_add(*(self.series(x) for x in e.args))
        if isinstance(e, EllipticTail) and e.args[1:] == self.nops:
            return _TAILS[int(e.args[0])][1]
        if e.is_number:
            return self.to_ls(e, 0)
        if e.is_Mul:
            c, rest = e.as_coeff_mul()
            if c != 1 and len(rest) == 1:
                return ls_scale(self.series(rest[0]), self.to_ls(c, 0)[0])
        raise ValueError(f'not a canonical coefficient: {e}')

    def map(self, e, fn):
        """The coefficient fn(series(e)) for a function fn of LSeries."""
        return self.tail(fn(self.series(e)))

    def _lo(self, e):
        """Leading λ power of a recognized expression (a lower bound if terms cancel)."""
        if e.is_number:
            return 0
        if isinstance(e, EllipticTail):
            return min(_TAILS[int(e.args[0])][1])
        if isinstance(e, BosonNum):
            return min(self.N[self.nmode[e]])
        if e.is_Add:
            return min(self._lo(x) for x in e.args)
        if e.is_Mul:
            return sum(self._lo(x) for x in e.args)
        return int(e.exp) * self._lo(e.base)

    def to_ls(self, e, maxp):
        """LSeries of a recognized expression, truncated at λ^maxp."""
        previous = self._ls_cache.get(e)
        if previous is not None:
            limit, series = previous
            if limit >= maxp:
                return series if limit == maxp else {p: r for p, r in series.items() if p <= maxp}
        if e.is_number:
            re, im = e.as_real_imag()
            r = R(QQ.convert(re)) + R(QQ.convert(im)) * _j
            res = {0: r} if r and maxp >= 0 else {}
        elif isinstance(e, EllipticTail):
            f = _TAILS[int(e.args[0])][1]
            dN = tuple(int(x - n0) for x, n0 in zip(e.args[1:], self.nops))
            res = self.shift(f, dN, maxp)
        elif isinstance(e, BosonNum):
            res = {p: v for p, v in self.N[self.nmode[e]].items() if p <= maxp}
        elif e.is_Add:
            parts = [self.to_ls(x, maxp) for x in e.args]
            if previous is None:
                res = ls_add(*parts)
            else:
                res = series | ls_add(*({p: r for p, r in f.items() if p > limit} for f in parts))
        else:
            fs = e.args if e.is_Mul else (e.base,) * int(e.exp)
            los = [self._lo(x) for x in fs]
            tot = sum(los)
            if not fs:
                return {0: R.one} if maxp >= 0 else {}
            rest = tot - los[0]
            res = self.to_ls(fs[0], maxp - rest)
            for i in range(1, len(fs)):
                rest -= los[i]
                other = self.to_ls(fs[i], maxp - tot + los[i])
                if previous is not None and i == len(fs) - 1:
                    # Only the final product has the same powers as the cached series.
                    res = series | ls_mul(res, other, maxp, after=limit)
                else:
                    res = ls_mul(res, other, maxp - rest)
                if not res:
                    break
        self._ls_cache.put(e, (maxp, res))
        return res

    def _match(self, e):
        """Whether e can be converted to a series in this set of number operators."""
        if e.is_number:
            return True
        if isinstance(e, EllipticTail):
            return _TAILS[int(e.args[0])][0] == self.sig
        if isinstance(e, BosonNum):
            return e in self.nmode
        if e.is_Add or e.is_Mul:
            return all(self._match(x) for x in e.args)
        if e.is_Pow:
            return e.exp.is_Integer and e.exp >= 0 and self._match(e.base)
        return False

    # ------------------------------------ output ------------------------------------------
    def symbols(self, chi_t=None):
        """SymPy expressions of L_X, L_Y, m, n in the number operators, and u = chi_t sqrt(L_Y)."""
        LX, LY, n = (Add(*[c * N for c, N in zip(row, self.nops)])
                     for row in (self.lx, self.ly, self.ln))
        out = dict(LX=LX, LY=LY, m=self.eps * LX / LY, n=n)
        if chi_t is not None:
            out['u'] = chi_t * sqrt(LY)
        return out

    def to_expr(self, f, chi_t=None, *, jacobi_args=None):
        """
        SymPy expression of an LSeries: in the number operators with u = chi_t sqrt(L_Y) if chi_t
        is given. Pass jacobi_args=(u, m) for differentiable Jacobi functions with independent
        arguments. With neither option, use the compact symbols λ, m, n, u, sn, cn, dn, E.
        """
        gens = [Symbol(str(g)) for g in R.gens]
        if chi_t is not None and jacobi_args is not None:
            raise ValueError('Specify either chi_t or jacobi_args')
        nv, lamv = Symbol('n'), Symbol('λ')
        if chi_t is not None:
            sy = self.symbols(chi_t)
            jacobi_args = sy['u'], sy['m']
            nv, lamv = sy['n'], sy['LY']**Rational(-1, 2)
        if jacobi_args is not None:
            uu, mv = jacobi_args
            vals = [nv, uu, jacobi_epsilon(uu, mv), jacobi_sn(uu, mv), jacobi_cn(uu, mv),
                    jacobi_dn(uu, mv), I]
        else:
            vals = [Symbol(x) for x in ('n', 'u', 'E', 'sn', 'cn', 'dn')] + [I]
            mv = Symbol('m')
        sub = dict(zip(gens, vals))
        sub[_m] = mv
        return Add(*[lamv**p * r.as_expr().xreplace(sub) for p, r in f.items()])

    def evaluator(self, nvals, chi_t):
        """Function returning the numerical value (mpmath) of an LSeries at N = nvals, χt = chi_t."""
        import mpmath
        LX, LY, n = (sum(c * v for c, v in zip(row, nvals)) for row in (self.lx, self.ly, self.ln))
        mval = mpmath.mpf(self.eps * LX) / LY
        uval = chi_t * mpmath.sqrt(LY)
        lam = 1 / mpmath.sqrt(LY)
        gv = [n, uval, jacobi_epsilon._mp(uval, mval)] + \
             [mpmath.ellipfun(k, uval, m=mval) for k in ('sn', 'cn', 'dn')] + [mpmath.mpc(0, 1)]
        return lambda f: sum(lam**p * evaluate(r, mval, gv) for p, r in f.items())
