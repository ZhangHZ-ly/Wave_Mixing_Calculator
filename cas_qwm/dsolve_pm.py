"""
Time dependence of the perturbative wave-mixing solutions as polynomials in x, s = sinh(x) (sin(x)) and
c = cosh(x) (cos(x)), where c² = 1 ± s² leaves at most one factor c, like the Jacobi functions in
jacobi/dsolve_lame.py.
"""
from functools import cache
from sympy.core.singleton import S
from sympy.core.add import Add
from sympy.core.mul import Mul
from sympy.core.numbers import Rational
from sympy.core.function import count_ops, expand_mul, expand_trig
from sympy.core.sorting import default_sort_key
from sympy.core.symbol import Dummy
from sympy.core.sympify import sympify
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.hyperbolic import cosh, sinh
from sympy.functions.elementary.trigonometric import cos, sin
from sympy.polys.domains import QQ
from sympy.polys.orderings import lex
from sympy.polys.rings import PolyRing

__all__ = ['TimePolys', 'p2s', 'dsolve_pm1', 'dsolve_pm2']


def _replace(f, i, n, value):
    """x_i^(n k) in the terms of the polynomial f replaced by value^k."""
    if all(m[i] < n for m in f):
        return f
    parts = {}
    for m, v in f.items():
        k = max(m[i] // n, 0)
        parts.setdefault(k, {})[m[:i] + (m[i] - n * k,) + m[i + 1:]] = v
    return _replace(f.ring.add(*(f.new(p) * value ** k for k, p in parts.items())), i, n, value)


def _strip(f):
    low = tuple(map(min, zip(*f)))
    return low, f.new({tuple(a - b for a, b in zip(m, low)): v for m, v in f.items()})


def _powers(e):
    """[(quantity, exponent)] of a power or an exponential, with exponents in units of 1/2."""
    if isinstance(e, exp):
        powers = [t.as_coeff_Mul()[::-1] for t in Add.make_args(expand_mul(e.exp))]
        if all((2 * n).is_Integer for _, n in powers):
            return [(exp(b), n) for b, n in powers]
    elif e.is_Pow and (2 * e.exp).is_Integer:
        return [e.as_base_exp()]
    return [(e, S.One)]


class TimePolys:
    """
    Expressions as polynomials (SymPy's sparse ring, negative exponents allowed) in s and c of each
    function argument and in the square roots of all other quantities, which commute.

    exprs: the expressions to be converted; h: hyperbolic or trigonometric functions.
    canon(q): expression used in place of the quantity q, so that equal terms cancel, or None.
    forms: groups of alternative substitutions {power of a quantity: expression} for the output, of
    which the (first) shortest result is taken, one group after another; names: {symbol: expression} for the output.
    """

    def __init__(self, exprs, h=True, canon=None, forms=(), names=None):
        self.even, self.odd = (cosh, sinh) if h else (cos, sin)
        self.canon, self.names = None, names or {}
        args, bases, seen = {}, {}, set()

        def visit(e, canon=None):
            if (e, canon) in seen or e.is_Rational or e is S.ImaginaryUnit:
                return
            seen.add((e, canon))
            if e.func in (self.even, self.odd):
                args[e.args[0]] = None
                visit(e.args[0], canon)
            elif canon and (new := canon(e)) is not None:
                visit(new, canon)
            elif e.is_Add or e.is_Mul:
                for a in e.args:
                    visit(a, canon)
            else:
                for b, _ in _powers(e):
                    bases[b] = None
                    if b is not e and e.is_Pow:
                        visit(b, canon)
        rules = [(*q.as_base_exp(), e, group) for group in forms for form in group for q, e in form.items()]
        for b, _, e, _ in rules:
            visit(b)
            visit(e)
        for e in exprs:
            visit(e, canon)
        self.bases = [S.ImaginaryUnit, *(f(x) for x in args for f in (self.odd, self.even)), *bases]
        self._index = {b: i for i, b in enumerate(self.bases)}
        self._order = sorted(range(1 + 2 * len(args), len(self.bases)), reverse=True,
                             key=lambda i: default_sort_key(self.bases[i]))
        self._order += range(1, 1 + 2 * len(args))
        self.ring = ring = PolyRing([Dummy() for _ in self.bases], QQ, lex)
        self._rules = [(0, 2, -ring.one)]
        self._known, self._pairs, self._lengths = {}, [], None
        self.forms = [[[(self._index[q.as_base_exp()[0]], int(2 * q.as_base_exp()[1]), self(e))
                        for q, e in form.items()] for form in group] for group in forms]
        self._known, self.canon = {}, canon
        for i, x in enumerate(args):
            f = self(x)
            if not any(f in (g, -g) for g, _ in self._pairs):
                self._pairs.append((f, 2 * i + 1))
                self._rules.append((2 * i + 2, 2, ring.one + (1 if h else -1) * self.gen(2 * i + 1, 2)))

    def gen(self, i, n=1):
        m = [0] * self.ring.ngens
        m[i] = int(n)
        return self.ring.zero.new({tuple(m): QQ.one})

    def mul(self, *fs):
        res = self.ring.one
        for f in fs:
            res = res * f
            for rule in self._rules:
                res = _replace(res, *rule)
        return res

    def pow(self, f, n):
        """f^n for an integer n or a single term f; None if it is no polynomial."""
        if n.is_Integer and n > 0:
            return self.mul(*[f] * int(n))
        if len(f) != 1:
            return None
        (m, v), = f.items()
        v, m = QQ.to_sympy(v) ** n, [k * n for k in m]
        if not v.is_Rational or not all(k.is_Integer for k in m):
            return None
        m[0] %= 4
        return self.mul(f.new({tuple(map(int, m)): QQ.from_sympy(v)}))

    def __call__(self, e):
        if (f := self._known.get(e)) is None:
            f = self._known[e] = self._convert(e)
        return f

    def _convert(self, e):
        if e.is_Rational:
            return self.ring.ground_new(QQ.from_sympy(e))
        if e is S.ImaginaryUnit:
            return self.gen(0)
        if e.func in (self.even, self.odd):
            x = self(e.args[0])
            i, sign = next((i, 1 if x == g else -1) for g, i in self._pairs if x in (g, -g))
            return self.gen(i + 1) if e.func is self.even else self.gen(i) * sign
        if self.canon and (new := self.canon(e)) is not None:
            return self(new)
        if e.is_Add:
            return self.ring.add(*map(self, e.args))
        if e.is_Mul:
            return self.mul(*map(self, e.args))
        if e.is_Pow and (2 * e.exp).is_Integer and (f := self.pow(self(e.base), e.exp)) is not None:
            return f
        return self.mul(*(self.gen(self._index[b], 2 * n) for b, n in _powers(e)))

    def solve(self, f, n, x, rate):
        """
        The solution of y' (n = 1) or y'' ∓ rate² y (n = 2) = f in the quantity x with zero initial
        values, for functions of the argument rate * x.
        """
        (_, s), = self._pairs
        sign = 1 if self.odd is sinh else -1
        ix, rate = self._index[x], self(rate)
        out = []
        for m, v in f.items():
            m = list(m)
            key, m[ix], m[s], m[s + 1] = (m[ix] // 2, m[s], m[s + 1]), 0, 0, 0
            c = f.new({tuple(m): v})
            for (p, a, b), r in _particular(key, n, sign):
                m = [0] * self.ring.ngens
                m[ix], m[s], m[s + 1] = 2 * p, a, b
                out.append(self.mul(c, self.pow(rate, S(p - key[0] - n)) or self.ring.one, f.new({tuple(m): r})))
        return self.ring.add(*out)

    def expr(self, f, xs, angles=False):
        """
        Expression of f, with the terms grouped by their dependence on the quantities xs.
        angles: the powers of the functions written as functions of multiple angles.
        """
        time = [b.has(*xs) or angles and b.func in (self.even, self.odd) for b in self.bases]
        groups = {}
        for m, v in f.items():
            key = tuple(k if t else 0 for k, t in zip(m, time))
            groups.setdefault(key, {})[tuple(0 if t else k for k, t in zip(m, time))] = v
        terms = {}
        for key, c in groups.items():
            for time, r in self._multiple_angles(key) if angles else ((self._monomial(key), 1),):
                terms[time] = terms.get(time, 0) + f.new(c) * r
        # the terms free of xs stand alone if that is shorter
        return Add(*(self._coeff_expr(c) * time if time != 1 else
                     min((self._coeff_expr(c, factor) for factor in (True, False)), key=count_ops)
                     for time, c in terms.items() if c))

    def _multiple_angles(self, m):
        """[(expression, coefficient)] of a monomial with the powers s^a c^b of every argument expanded."""
        m, funcs = list(m), [(S.One, QQ.one)]
        for _, i in self._pairs:
            a, b = m[i:i + 2]
            if a >= 0 and b >= 0:
                m[i:i + 2] = 0, 0
                func, x = (self.odd if a & 1 else self.even), self.bases[i].args[0]
                funcs = [(e * func(k * x), r * v) for e, r in funcs
                         for k, v in _angle_coeffs(a, b, 1 if self.odd is sinh else -1)]
        rest = self._monomial(m)
        return [(rest * e, r) for e, r in funcs]

    def _monomial(self, m):
        return Mul(S.ImaginaryUnit ** m[0], *(
            self.names.get(b := self.bases[i], b) ** (m[i] if b.func in (self.even, self.odd) else Rational(m[i], 2))
            for i in self._order if m[i]))

    def _length(self, f):
        if self._lengths is None:
            self._lengths = [len(str(self.names.get(b, b))) for b in self.bases]
        return sum(n for m in f for k, n in zip(m, self._lengths) if k)

    def _coeff_expr(self, f, factor=True):
        """Shortest form of a coefficient; factor: with its common factors extracted."""
        low, f = _strip(f)
        for group in self.forms:
            if len(f) == 1:
                break
            alts = []
            for form in group:
                g = f
                for rule in form:
                    g = _replace(g, *rule)
                alts.append(g)
            low_n = min(map(len, alts))
            f = min((g for g in alts if len(g) == low_n), key=self._length)
        rest, f = _strip(f)
        low = tuple(a + b for a, b in zip(low, rest))
        content = f.content() * (-1 if all(v < 0 for v in f.values()) else 1)
        if factor:
            return Mul(QQ.to_sympy(content), self._monomial(low),
                       Add(*(QQ.to_sympy(v / content) * self._monomial(m) for m, v in f.items())))
        return Add(*(QQ.to_sympy(v) * self._monomial([a + b for a, b in zip(m, low)]) for m, v in f.items()))


@cache
def _angle_coeffs(a, b, sign):
    """((k, r), ...) with s^a c^b = Σ r f(k x), f = c for even a and s for odd a."""
    row = [1]  # coefficients of e^(n x), e^((n-2) x), ... in (e^x - e^-x)^a (e^x + e^-x)^b
    for t in (-1,) * a + (1,) * b:
        row = [p + t * q for p, q in zip(row + [0], [0] + row)]
    n = a + b
    return tuple((n - 2 * j, QQ(sign**(a // 2) * v * (1 if n == 2 * j else 2), 2**n))
                 for j, v in enumerate(row[:n // 2 + 1]) if v)


def _diff(f, sign):
    """Derivative of Σ r x^p s^a c^b = {(p, a, b): r}."""
    out = {}
    for (p, a, b), r in f.items():
        for key, k in (((p - 1, a, b), p), ((p, a - 1, 1 - b), a), ((p, a + 1, 0), sign * (a + 1) if b else 0)):
            if k:
                out[key] = out.get(key, 0) + k * r
    return out


@cache
def _particular(key, n, sign):
    """Terms ((p, a, b), r) of the solution of y' (n = 1) or y'' - sign y (n = 2) = x^p s^a c^b
    (key) with zero initial values."""
    rest, y = {key: QQ.one}, {}
    while rest:
        # the term of highest degree is matched by the leading part of the derivatives of one term
        p, a, b = lead = max(rest, key=lambda k: (k[0], k[1] + k[2]))
        r = rest[lead]
        if n == 2:
            if a + b == 1:
                new, k = (p + 1, b, a), 2 * (p + 1) * (1 if b else sign)
            else:
                new, k = lead, sign * ((a + b)**2 - 1)
        elif b:
            new, k = (p, a + 1, 0), a + 1
        else:
            new, k = ((p, a - 1, 1), sign * a) if a else ((p + 1, 0, 0), p + 1)
        term = {new: r / k}
        y[new] = y.get(new, 0) + r / k
        lhs = _diff(term, sign)
        if n == 2:
            lhs = _diff(lhs, sign)
            lhs[new] = lhs.get(new, 0) - sign * term[new]
        for q, v in lhs.items():
            rest[q] = rest.get(q, 0) - v
        rest = {q: v for q, v in rest.items() if v}
    value = lambda f: sum(r for (p, a, _), r in f.items() if p == a == 0)
    y0, dy0 = value(y), value(_diff(y, sign))
    for q, v in (((0, 0, n - 1), y0), ((0, 1, 0), dy0 if n == 2 else 0)):
        y[q] = y.get(q, 0) - v
    return tuple((q, v) for q, v in y.items() if v)


def p2s(expr, x, h=True):
    """
    Product-to-sum: expr collected by x and by sinh(k x), cosh(k x) (h) or sin(k x), cos(k x) at most to the
    first power. Functions of arguments that are no integer multiples of each other are not combined.
    """
    expr = expand_trig(sympify(expr))
    p = TimePolys([expr], h)
    return p.expr(p(expr), (x,), True)


def _dsolve(rhs, x, h, n):
    rhs = expand_trig(sympify(rhs))
    p = TimePolys([rhs, cosh(x) if h else cos(x), x], h)
    return p.expr(p.solve(p(rhs), n, x, S.One), (x,))


def dsolve_pm1(rhs, x, h=True, f0=0):
    """
    Solution of f'(x) = rhs, f(0) = f0, for a polynomial rhs in x and in the functions sinh, cosh (h) or
    sin, cos of integer multiples of x.
    """
    return f0 + _dsolve(rhs, x, h, 1)


def dsolve_pm2(rhs, x, h=True, f0=0, df0=0):
    """
    Solution of f''(x) - f(x) = rhs (h) or f''(x) + f(x) = rhs, f(0) = f0, f'(0) = df0, for the rhs of
    dsolve_pm1.
    """
    even, odd = (cosh, sinh) if h else (cos, sin)
    return f0 * even(x) + df0 * odd(x) + _dsolve(rhs, x, h, 2)
