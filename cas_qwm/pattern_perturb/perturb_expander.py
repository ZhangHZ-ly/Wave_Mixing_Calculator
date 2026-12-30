import copy

from sympy.core.containers import Tuple
from sympy.core.singleton import S
from sympy.core.add import Add
from sympy.core.mul import Mul
from sympy.core.power import Pow
from sympy.functions.elementary.complexes import Abs, conjugate
from sympy.core.function import FunctionClass, Function, Derivative, diff, Subs, _mexpand
from sympy.core.relational import Relational
from sympy.core.numbers import Integer
from sympy.concrete.summations import Sum
from sympy.integrals.integrals import Integral
from sympy.core.symbol import Symbol, Dummy
from sympy.core.sorting import default_sort_key
from sympy.functions.combinatorial.numbers import bell
from sympy.physics.quantum.boson import BosonOp
from sympy.polys.polyerrors import PolynomialError
from sympy.polys.polytools import Poly
from sympy.core.sympify import sympify
from sympy.physics.quantum.anticommutator import AntiCommutator
from sympy.physics.quantum.commutator import Commutator
from ..op_pattern import *
from ..op_pattern.boson_pattern import fac, NumShift
from .pattern_form import PF, pf_add
from .pf_with_order import OPF
from collections import defaultdict
from sympy.core.traversal import bottom_up, preorder_traversal
from sympy.series.limits import limit
from sympy.utilities.iterables import multiset_permutations
from functools import lru_cache, reduce
from operator import mul
import inspect
import threading
import warnings

__all__ = ['PE', 'perturb_rec', 'poly_perm']

warnings.simplefilter("once", FutureWarning)
@lru_cache(maxsize=32)
def _taylor_variables(n):
    # stable dummy arguments
    return tuple(Dummy() for _ in range(n))


class DerivCache:
    """
    Cache for diff(f) per variable, for the time of one expansion.
    """
    def __init__(self, f, xs, lim=None):
        self.f = f
        self.xs = tuple(xs)
        if not self.xs:
            raise ValueError('Requires at least one variable entrance')
        self.dim = len(xs)
        # Upper limit for the order of partial derivatives
        # Also be used for regular cache management
        self.lim = lim
        # Raw partial derivatives. poly_perm accounts for factorials.
        self.cache = {(0,)*self.dim: f}

    def get(self, orders, i=None, **kwargs):
        """
        Calculates and caches the partial derivatives of f,
        given the updated index.

        If the updated index is invalid or unspecified, search from the last non-zero index.

        :param orders: tuple of total derivative orders (l+k)
        :param i: index of variable currently being increased (k_i)
        """
        if len(orders) != self.dim:
            raise ValueError('Wrong input dimension, expected %s' % self.dim)
        if any(n < 0 for n in orders):
            raise ValueError('The order must be nonnegative')
        if self.lim is not None and sum(orders) > self.lim:
            raise ValueError('Exceeds the maximal order limit')
        if orders in self.cache:
            return self.cache[orders]
        if i is None or orders[i] == 0:
            i = next(j for j in range(self.dim - 1, -1, -1) if orders[j] > 0)
        prev = (*orders[:i], orders[i] - 1, *orders[i+1:])
        expr = self.cache[orders] = diff(self.get(prev, i, **kwargs), self.xs[i], **kwargs)
        return expr

    def release(self, orders, i):
        if len(orders) != self.dim:
            raise ValueError('Wrong input dimension, expected %s' % self.dim)
        # if sum(orders) == self.lim:
        for j in range(i, self.dim):
            for n in range(1, orders[j]+1):
                pos = (*orders[:j], n, *orders[j+1:])
                if pos in self.cache:
                    del self.cache[pos]

@lru_cache(maxsize=None)
def R_coeff(l: int, k: int) -> int:
    """
    Calculates flipped OEIS-A035342
    i.e. the (l, l-k+1) element of the array
    """
    if l == 0:
        return 1 if k == 0 else 0
    if k <= 0 or l < k:
        return 0
    return k * R_coeff(l - 1, k) + (k + l - 1) * R_coeff(l - 1, k - 1)

_eta = Dummy('eta')


@lru_cache(maxsize=None)
def _bernoulli_cumulants(r: int) -> tuple:
    """Cumulants c_1..c_r of a Bernoulli variable of mean _eta: c_(j+1) = η(1 - η) dc_j/dη."""
    cs = [_eta]
    while len(cs) < r:
        cs.append(_mexpand(_eta * (1 - _eta) * diff(cs[-1], _eta)))
    return tuple(cs)


@lru_cache(maxsize=None)
def _thin_poly(m: int, k: int):
    """B_(m,k)(0, c_2, c_3, ...): the N^k part of the m-th central moment of Binomial(N, η)."""
    if m == 0:
        return S.One if k == 0 else S.Zero
    return _mexpand(bell(m, k, (S.Zero,) + _bernoulli_cumulants(m - k + 1)[1:]))


def _thin_coeff(m: int, k: int, eta):
    return _thin_poly(m, k).xreplace({_eta: eta})


class DerivFactorCache:
    """
    Cache for (diff(f)/factorial) per variable.
    Automatically handles one-variable-at-a-time growth along 'grow_index'.
    """
    def __init__(self, f, Ns, lim=None):
        self.f = f
        self.Ns = tuple(Ns)
        self.dim = len(Ns)
        self.lim = lim
        self.cache = {(0,) * self.dim: f}

    def get(self, orders, i=None, **kwargs):
        if len(orders) != self.dim:
            raise ValueError('Wrong input dimension, expected %s' % self.dim)
        if any(n < 0 for n in orders):
            raise ValueError('The order must be nonnegative')
        if self.lim is not None and sum(orders) > self.lim:
            raise ValueError('Exceeds the maximal order limit')
        if orders in self.cache:
            expr = self.cache[orders]
        elif i is None:
            expr = self.f
            for idx, n in enumerate(orders):
                if n > 0:
                    expr = self.get(orders[:idx] + (n,) + (0,) * (self.dim - idx - 1), idx, **kwargs)
        else:
            if i < 0:
                i = self.dim + i
            n = orders[i]
            if n == 0:
                return self.get(orders)
            prev_orders = orders[:i] + (n - 1,) + orders[i + 1:]
            expr = diff(self.get(prev_orders, i, **kwargs), self.Ns[i], **kwargs) / n
            self.cache[orders] = expr
        return expr

    def release(self, orders, i):
        if len(orders) != self.dim:
            raise ValueError('Wrong input dimension, expected %s' % self.dim)
        if i < 0:
            i = self.dim + i
        prefix = orders[:i]
        to_del = [k for k in self.cache if k[:i] == prefix and any(k[j] > 0 for j in range(i, self.dim))]
        for k in to_del:
            del self.cache[k]
@lru_cache()
def gperm(x, m: int|Integer):
    if m < 0:
        return 0 if isinstance(m, int) else S.Zero
    if m == 0:
        return 1 if isinstance(m, int) else S.One
    return gperm(x, m-1) * (x+1-m)

class _Caches(threading.local):
    # per thread (cleared after each expansion, so that concurrent computations do not interfere)
    def __init__(self):
        self.modes, self.num, self.dep, self.ind = {}, {}, {}, {}


_caches = _Caches()


def extract_modes_cached(x):
    if x in _caches.modes:
        return _caches.modes[x]
    result = extract_modes(x)
    _caches.modes[x] = result
    return result

def commute(a, b, _comm=None, _is_comm=None, _is_num=None, **hints):
    if a is b:
        return True
    if _is_comm is None:
        _is_comm = lambda x : x.is_commutative
    if _is_num is None:
        _is_num = lambda x: check_num(x, _caches.num)
    if _is_comm(a) or _is_comm(b):
        return True
    if hints.get('independent', False):
        if a in _caches.ind and b in _caches.ind[a]:
            return _caches.ind[a][b]
        elif b in _caches.ind and a in _caches.ind[b]:
            return _caches.ind[b][a]
        elif a not in _caches.ind:
            _caches.ind[a] = dict()
        if _is_num(a) and _is_num(b):
            result = True
        elif _comm is None:
            ba, fa, na, _, _ = extract_modes_cached(a)
            bb, fb, nb, _, _ = extract_modes_cached(b)
            if fa or na or fb or nb:
                pass
            elif not (ba & bb) or Commutator(a, b).doit(independent=True) == 0:
                result = True
            result = False
        else:
            result = _comm(a, b)
        _caches.ind[a][b] = result
        return result
    if _comm is None:
        if a in _caches.dep and b in _caches.dep[a]:
            return _caches.dep[a][b]
        elif b in _caches.dep and a in _caches.dep[b]:
            return _caches.dep[b][a]
        elif a not in _caches.dep:
            _caches.dep[a] = dict()
        ba = extract_modes_cached(a)[0]
        bb = extract_modes_cached(b)[0]
        if (len(ba) == 1 and ba == bb
            and check_num(a, _caches.num) and check_num(b, _caches.num)):
            result = True
        elif Commutator(a, b).doit() == 0:
            result = True
        result = False
    else:
        result = _comm(a, b)
    _caches.dep[a][b] = result
    return result

def poly_perm(ts, _comm=None, _is_comm=None, _is_num=None,
              _add=Add, _mul=None, _pow=None, **hints):
    items = [(k, v) for k, v in (ts.items() if isinstance(ts, dict) else ts) if v]
    if not items:
        return S.One
    if _mul is None:
        _mul = (lambda args: Mul(*args).doit(**hints)) if hints.get('deep', False) else (lambda args: Mul(*args))
    if _pow is None:
        _pow = (lambda a, m: Pow(a, m).doit(**hints)) if hints.get('deep', False) else pow
    coeffs = []
    nc = []
    for a, m in items:
        if all(commute(a, b, _comm, _is_comm, _is_num, **hints) for b, _ in items):
            coeffs.append(_pow(a, m) / fac(m))
        else:
            nc.append((a, m))
    if nc:
        total_order = sum(m for _, m in nc)
        l = sum(([i] * m for i, (_, m) in enumerate(nc)), [])
        coeffs.append(
            _add(*(_mul([nc[i][0] for i in p]) for p in multiset_permutations(l))) / fac(total_order)
        )
    return coeffs[0] if len(coeffs) == 1 else _mul(coeffs)

def perturb_rec(_comm=None, _is_comm=None, _is_num=None,
                _add=Add, _mul=None, _pow=None, **hints):
    """
    Decorator factory that unifies multivariable perturbation recursion and Taylor expansions
    with support for non-commutative operator algebra.

    Encapsulates the branch-and-bound recursive search over perturbation orders,
    automatically assembling symmetrized operator permutations (`poly_perm`) and managing
    derivative caching via `DerivCache`.

    Parameters
    ----------
    _comm : callable, optional
        Custom commutator checker `_comm(a, b) -> bool`.
        If None, falls back to mode commutation checks or `Commutator(a, b).doit() == 0`.
    _is_comm : callable, optional
        Predicate `_is_comm(x) -> bool` testing if an element commutes with all others.
        Defaults to `lambda x: x.is_commutative`.
    _is_num : callable, optional
        Predicate `_is_num(x) -> bool` testing if an element is a scalar number.
        Defaults to `check_num(x, _caches.num)`.
    _add : callable, optional
        Addition operator function `_add(*args)`. Defaults to SymPy's `Add`.
    _mul : callable, optional
        Multiplication operator function `_mul(args)`.
        Defaults to `Mul(*args).doit(**hints)` if `hints.get('deep')` else `Mul(*args)`.
    _pow : callable, optional
        Power operator function `_pow(a, m)`.
        Defaults to `Pow(a, m).doit(**hints)` if `hints.get('deep')` else `pow`.
    **hints : dict
        Additional algebra or expansion hints passed down to `poly_perm`, `DerivCache.get`,
        `commute`, etc. (e.g. `independent=True`, `deep=True`).

    Returns
    -------
    decorator : callable
        Takes an evaluation callback `term` and returns `wrapper(ao, n, xs, f=None)`.

    Decorated Function (`term`)
    ---------------------------
    term(arg) -> nf or None
        Evaluates the coefficient / prefactor for a given order combination.
        - If `dfc` is active (`f` is not None and `xs` is a sequence):
          `arg` is the cached partial derivative:
          `dfc.get(tuple(deriv_orders), **hints)`
        - If `dfc` is None (`xs` is an int or `f` is None):
          `arg` is `deriv_orders`, a list of non-negative integers specifying
          the variation count (derivative order) for each variable index.
        - Return value `nf`: the evaluated prefactor (e.g. scalar derivative value,
          falling factorial factor `gperm(m, tot) * lt**(m - tot)`, or WMWrapper).
          If `nf is None` or `nf == 0` (or `S.Zero`), the recursion branch is pruned.

    Wrapper Function (`wrapper`)
    ----------------------------
    wrapper(ao, n, xs, f=None) -> Generator[(term_expr, order)]
        Executes the recursive perturbation expansion.
        - `ao` : list of tuples `(idx, weight, term)`
          - `idx` (`int`): Variable index in `[0, l-1]` being perturbed.
          - `weight` (`int` or number): Perturbation order `w > 0` of this variation.
          - `term`: The perturbation term / operator variation.
        - `n` : maximum perturbation order budget.
        - `xs` : either `int` (total number of independent variables `l`),
          or a sequence of symbols/Dummy variables of length `l`.
        - `f` : optional expression for base function `f(*xs)` to differentiate.
        - Yields: `(expr, order)` pairs where `expr = _mul((*cs, nf))` and
          `order = n - remaining = sum(x_k * w_k)` is the relative perturbation order.
        - Automatically clears mode, commutativity, and number check caches on exit.
    """
    if _mul is None:
        _mul = (lambda args: Mul(*args).doit(**hints)) if hints.get('deep', False) else (lambda args: Mul(*args))
    if _pow is None:
        _pow = (lambda a, m: Pow(a, m).doit(**hints)) if hints.get('deep', False) else pow

    def decorator(term):
        def wrapper(ao, n, xs, f=None):
            if isinstance(xs, int):
                l = xs
                dfc = None
            else:
                l = len(xs)
                dfc = DerivCache(f, xs) if f is not None else None
            ao = sorted(ao, key=lambda item: (item[0], item[1]))
            dim = len(ao)
            min_i = {i for i in range(dim) if i == 0 or ao[i][0] != ao[i - 1][0]}

            def rec(i, remaining, prefix, deriv_orders):
                if i == dim:
                    arg = dfc.get(tuple(deriv_orders), **hints) if dfc is not None else deriv_orders
                    nf = term(arg)
                    if nf is None or nf == 0:
                        return
                    collection = [[] for _ in range(l)]
                    for (idx, _, ta), o in zip(ao, prefix):
                        if o:
                            collection[idx].append((ta, o))
                    cs = tuple(poly_perm(pt, _comm, _is_comm, _is_num, _add, _mul, _pow, **hints)
                               for pt in collection if pt)
                    yield _mul((*cs, nf)), n - remaining
                    return
                curr, w, _ = ao[i]
                max_count = remaining // w
                for x in range(max_count + 1):
                    prefix.append(x)
                    deriv_orders[curr] += x
                    yield from rec(i + 1, remaining - x * w, prefix, deriv_orders)
                    if dfc is not None and x == max_count and i in min_i:
                        dfc.release(deriv_orders, curr)
                    del prefix[-1]
                    deriv_orders[curr] -= x

            yield from rec(0, n, [], [0] * l)
            _caches.modes.clear()
            _caches.num.clear()
            _caches.dep.clear()
            _caches.ind.clear()

        return wrapper
    return decorator

class GenCache:
    """
    Bounded cache in two generations: a full young generation (cap entries) replaces the old one,
    and hits in the old one move back, so only entries unused for a generation are dropped.
    With rotate=False a full cache is cleared instead; cap=None leaves it unbounded.
    """
    __slots__ = ('cap', 'rotate', 'young', 'old')

    def __init__(self, cap=1 << 14, rotate=True):
        self.cap, self.rotate = cap, rotate
        self.young, self.old = {}, {}

    def get(self, key):
        v = self.young.get(key)
        if v is None and (v := self.old.get(key)) is not None:
            self.put(key, v)
        return v

    def put(self, key, value):
        if self.cap == 0:
            return
        if self.cap is not None and len(self.young) >= self.cap:
            self.young, self.old = {}, (self.young if self.rotate else {})
        self.young[key] = value

    def clear(self):
        self.young, self.old = {}, {}

    def copy(self, cache=True):
        new = GenCache(self.cap, self.rotate)
        if cache:
            new.young, new.old = self.young.copy(), self.old.copy()
        return new

    def __len__(self):
        return len(self.young.keys() | self.old.keys())

class PE:
    """
    Includes methods that can expand an expression
    composed of symbols with self-defined orders

    order of 0: ~ 1
    order of 1: << 1, adds one order of perturbation
    order of -1: >> 1, cancels one order of perturbation
    order of oo (S.Infinity): pure zero

    An order is fixed once an expansion has used it, also as the default 0: entries can be added
    later, but not changed, so that caches and OPFs never go stale. Use a copy for other orders
    and `discard` for objects no longer needed.
    """
    exclude = frozenset({Add, Mul, Pow, conjugate, Abs,
                        Integral, Sum, Derivative, Subs,
                        Commutator, AntiCommutator, UidCommutator})
    __slots__ = ('assumptions', 'rc', 'rs', 'rp', '_lo_cache', '_local', '_ex_cache', '_pf_cache', '_used')

    def __init__(self, assumptions=None, cache_cap=1 << 14, cache_rotate=True):
        # plain dict (faster than a sympy Dict) with sympified keys and values
        self.assumptions = {} if assumptions is None else {
            sympify(k): sympify(v) for k, v in dict(assumptions).items()
        }
        # fermion patterns (and FermionOp) are of order 0 (exponents 0 or 1 only)
        self.rc = {FermionPat}
        self.rs = {Symbol}
        self.rp = {BosonPat: ('name', lambda p: Add(*p.exps))}
        # modes, symbols and types whose order rule has been used
        self._used = set()
        self._lo_cache = GenCache(cache_cap, cache_rotate)
        self._local = threading.local()
        self._ex_cache = GenCache(cache_cap, cache_rotate)
        self._pf_cache = GenCache(cache_cap, cache_rotate)

    def _caches(self):
        return self._lo_cache, self._ex_cache, self._pf_cache

    @property
    def cache_cap(self):
        """Entries per generation of each cache (leading orders, expressions, ordered PF products); None: unbounded."""
        return self._lo_cache.cap

    @cache_cap.setter
    def cache_cap(self, cap):
        for cache in self._caches():
            cache.cap = cap
            if cap == 0:
                cache.clear()

    @property
    def cache_rotate(self):
        """Whether a full cache keeps its recently used entries (True) or is cleared (False)."""
        return self._lo_cache.rotate

    @cache_rotate.setter
    def cache_rotate(self, rotate):
        for cache in self._caches():
            cache.rotate = rotate

    def clear_cache(self):
        """Drops the cached leading orders and expansions."""
        for cache in self._caches():
            cache.clear()

    @property
    def _subs_cache(self) -> dict:
        d = getattr(self._local, 'subs', None)
        if d is None:
            d = self._local.subs = {}
        return d

    @_subs_cache.setter
    def _subs_cache(self, d):
        self._local.subs = d

    def register(self, t:type, category='s', cancel=False, id='name', fh=lambda _: 1):
        """
        Include the new type of expression in one of the cases
        where the order of the expression should be directly given.

        category 'c': constant type, always considered as zero-order

        category 's': symbolic type, has constant order to be given (default 0)

        category 'p': pattern type, identified by attribute id, has order
        factorized by the given coeff (default 0) times the total exponent
        determined by the received function handle

        If cancel == True, remove the given type from any 
        """
        if t in self.exclude or issubclass(t, Function):
            warnings.warn('Type excluded from registration')
            return
        if any(issubclass(u, t) if isinstance(u, type) else isinstance(u, t) for u in tuple(self._used)):
            raise ValueError(f'The order rule of {t.__name__} is already in use')
        if cancel:
            self.rc.discard(t)
            self.rs.discard(t)
            if t in self.rp:
                del self.rp[t]
            return
        match category:
            case 'c':
                self.rc.add(t)
            case 's':
                self.rs.add(t)
            case 'p':
                self.rp[t] = (id, fh)

    def _entry(self, k):
        """Key of the entry of k and the multiple of its order k has: its mode and total exponent for a pattern."""
        k = sympify(k)
        if isinstance(k, tuple(self.rp)):
            id, fh = self.rp[next(t for t in self.rp if isinstance(k, t))]
            return getattr(k, id), fh(k)
        return k, S.One

    def update(self, orders: dict | None = None, clear: bool = False):
        """
        Set the orders of symbols / modes (an order of 0 removes the entry), with clear=True after
        dropping all previous ones; registered types are kept. An order in use cannot change
        (ValueError): update a copy instead. The assumptions dict is replaced, not changed, so
        that expansions running meanwhile are not disturbed.
        """
        old = self.assumptions
        assumptions = {} if clear else dict(old)
        for k, v in (orders or {}).items():
            if v is None:
                continue
            k, n = self._entry(k)
            v = sympify(v) / n
            if v == 0:
                assumptions.pop(k, None)
            else:
                assumptions[k] = v
        fixed = [k for k in {**old, **assumptions} if k in self._used and old.get(k, 0) != assumptions.get(k, 0)]
        if fixed:
            raise ValueError(f'The order of {", ".join(map(str, fixed))} is already in use. '
                             f'Set other orders on a copy of the expander')
        self.assumptions = assumptions

    def discard(self, *keys):
        """
        Removes the entries of symbols / modes also if their orders are in use, and drops the caches:
        for objects no longer needed. Expansions and OPFs with these objects must not be used further.
        """
        keys = {self._entry(k)[0] for k in keys}
        self.assumptions = {k: v for k, v in self.assumptions.items() if k not in keys}
        self._used -= keys
        self.clear_cache()

    def copy(self, cache=False):
        """
        Returns a copy of the current instance.
        If cache == True, also copies the caches of leading orders and expansions;
        otherwise all orders of the copy can be changed.
        """
        # Keep subclass-specific expansion rules, but isolate mutable PE state.
        new = copy.copy(self)
        new.assumptions = self.assumptions.copy()
        new._local = threading.local()
        new.rc = self.rc.copy()
        new.rs = self.rs.copy()
        new.rp = self.rp.copy()
        new._lo_cache = self._lo_cache.copy(cache)
        new._ex_cache = self._ex_cache.copy(cache)
        new._pf_cache = self._pf_cache.copy(cache)
        new._used = self._used.copy() if cache else set()
        return new

    def leading_order(self, expr):
        """
        Returns the leading order of the expr:
        the Expr of the leading contribution with its order.

        For registered type, the order of an expression is directly given
        by dict self.assumptions, and those are not included in the dict
        are considered as zero-order by default.
        """
        if expr is S.Zero:
            return S.Zero, S.Infinity
        if expr.is_number:
            return expr, S.Zero
        if isinstance(expr, (Abs, conjugate)):
            le, oe = self.leading_order(expr.args[0])
            return expr.func(le), oe
        if isinstance(expr, tuple(self.rc)):
            self._used.add(type(expr))
            return expr, S.Zero
        if isinstance(expr, tuple(self.rs)):
            self._used.add(expr)
            if expr in self.assumptions:
                return expr, self.assumptions[expr]
            if expr in self._subs_cache:
                return self.leading_order(self._subs_cache[expr])
            return expr, S.Zero
        if isinstance(expr, tuple(self.rp)):
            id, fh = self.rp[next(t for t in self.rp if isinstance(expr, t))]
            eid = sympify(getattr(expr, id))
            self._used.update((eid, type(expr)))
            if (o := self.assumptions.get(eid, S.Zero)) != 0:
                return expr, fh(expr) * o
            return expr, S.Zero
        if (r := self._lo_cache.get(expr)) is not None:
            return r
        if isinstance(expr, Function):
            # Our framework only generates Zero-order inputs for functions
            # The output may be zero but is always considered as zeroth order
            new_args = []
            for arg in expr.args:
                l, o = self.leading_order(arg)
                if (o >= 0) != True:
                    raise ValueError('Only accepts nonnegative-order inputs for functions')
                new_args.append(l)
            return expr.func(*new_args), S.Zero
        if isinstance(expr, Derivative):
            le, oe = self.leading_order(expr.expr)
            lo = []
            for vc in expr.variable_count:
                if isinstance(vc, Tuple):
                    ov = self.leading_order(vc[0])[1]
                    if ov != 0:
                        lo.append(-vc[1]*ov)
                else:
                    lo.append(-self.leading_order(vc)[1])
            return Derivative(le, expr.variable_count), Add(oe, *lo)
        if isinstance(expr, (Integral, Sum)):
            # assume that the integral is always finite and irrelevant to the order
            f, m = self.leading_order(expr.function)
            if m.atoms(Symbol) & set(expr.variables):
                raise ValueError('Expect sum/intengral indices only as coefficients')
            return expr.func(f, *expr.limits), m
        if isinstance(expr, (Commutator, AntiCommutator, UidCommutator)):
            # the commutation relation that causes order change has been considered by NumShift
            a, b = expr.args
            la, oa = self.leading_order(a)
            lb, ob = self.leading_order(b)
            return expr.func(la, lb), oa + ob
        elif isinstance(expr, Subs):
            # assume that this only appears with Derivative,
            # used for assigning values to the differential variables
            self._subs_cache = dict(zip(expr.variables, expr.point))
            subs = dict()
            for p in expr.point:
                subs[p] = self.leading_order(p)[0]
                t = expr.xreplace(subs)
                m = self.leading_order(expr.expr)[1]
            self._subs_cache.clear()
        elif expr.is_Add:
            m = S.Infinity
            terms = []
            for arg in expr.args:
                l, o = self.leading_order(arg)
                if m == o:
                    terms.append(l)
                else:
                    cond = m is S.Infinity or m > o
                    if isinstance(cond, Relational):
                        warnings.warn('Unable to determine the leading order', FutureWarning)
                        if o.is_number:
                            m = o
                            terms = [l]
                        continue
                    if cond:
                        m = o
                        terms = [l]
            t = Add(*terms)
        elif expr.is_Mul:
            ma = []
            ta = []
            for arg in expr.args:
                l, o = self.leading_order(arg)
                ma.append(o)
                ta.append(l)
            m = Add(*ma)
            t = Mul(*ta)
        elif expr.is_Pow:
            if expr.base is S.NegativeOne and expr.exp.is_real:
                return expr, S.Zero
            le, oe = self.leading_order(expr.exp)
            if oe is S.Infinity:
                return S.One, S.Zero
            lb, ob = self.leading_order(expr.base)
            if oe is S.Zero:
                t, m = lb ** le, ob * le
            else:
                raise ValueError('Nonzero order in the exponent')
        else:
            self._used.add(type(expr))
            warnings.warn('Unable to determine the leading order', FutureWarning)
            return expr, S.Zero

        if m is S.Infinity:
            return S.Zero, S.Infinity
        self._lo_cache.put(expr, (t, m))
        return t, m

    def expand_expr(self, expr, n, **kwargs):
        """
        Yields perturbative terms up to the order of n.
        Terms with unidentified order will be ignored.
        """
        if kwargs or self._subs_cache:
            return self._expand_expr(expr, n, **kwargs)
        n = sympify(n)
        if not n.is_number or n.is_infinite:
            raise ValueError('Expect identified finite order')
        entry = self._ex_cache.get(expr)
        limit, terms = entry if entry is not None else (None, ())
        if limit is None or limit < n:
            terms = tuple(self._expand_expr(expr, n))
            self._ex_cache.put(expr, (n, terms))
        elif limit > n:
            return ((t, o) for t, o in terms if o <= n)
        return iter(terms)

    def _expand_expr(self, expr, n, **kwargs):
        n = sympify(n)
        # we expect the order limit to be identified
        if not n.is_number or n.is_infinite:
            raise ValueError('Expect identified finite order')
        if expr in self._subs_cache:
            yield from self.expand_expr(self._subs_cache[expr], n)
            return
        if expr.is_number or isinstance(expr, (*self.rc, *self.rs, *self.rp)):
            o = self.leading_order(expr)[1]
            if o is not S.Infinity and o.is_number and o <= n:
                yield expr, o
        elif isinstance(expr, Subs):
            if not isinstance(expr.expr, Derivative):
                ne = expr.doit(**kwargs)
                if ne == expr:
                    yield from self.expand_expr(ne, n, **kwargs)
                    return
                raise ValueError('Failed to deal with the expression')
            # assume that this only appears with Derivative,
            # used for assigning values to the differential variables
            self._subs_cache = dict(zip(expr.variables, expr.point))
            yield from self.expand_expr(expr.expr, n, **kwargs)
            self._subs_cache.clear()
        elif isinstance(expr, (Abs, conjugate)):
            le, oe = self.leading_order(expr)
            if oe is not S.Infinity and oe.is_number and oe <= n:
                yield le, oe
        elif isinstance(expr, (Integral, Sum)):
            # assume that the integral is always finite and irrelevant to the order
            yield from ((expr.func(t, *expr.limits), o)
                         for t, o in self.expand_expr(expr.function, n))
        elif expr.is_Add:
            for arg in expr.args:
                yield from self.expand_expr(arg, n)
        elif expr.is_Mul:
            lo = [self.leading_order(arg)[1] for arg in expr.args]
            n0 = 0
            for o in lo:
                if o is S.Infinity:
                    return
                if not o.is_number or o.is_infinite:
                    raise ValueError('Expect the leading order to be an indentified number')
                n0 += o
            if n0 > n:
                return
            ts = []
            for arg, o in zip(expr.args, lo):
                d = {}
                ni = n - n0 + o
                for ta, oa in self.expand_expr(arg, ni, **kwargs):
                    od = oa - o
                    d[od] = d.get(od, S.Zero) + ta
                ts.append(d)
            dim = len(ts)
            def rec(i, remaining, prefix):
                if i == dim:
                    yield Mul(*prefix), n - remaining
                    return
                for k, v in ts[i].items():
                    if k <= remaining:
                        prefix.append(v)
                        yield from rec(i + 1, remaining - k, prefix)
                        del prefix[-1]
            yield from rec(0, n-n0, [])
        elif expr.is_Pow and expr.exp.is_number:
            lt, lo = self.leading_order(expr.base)
            m = expr.exp
            if not lo.is_number:
                raise ValueError('Expect the leading order to be an identified number')
            if (lt is S.Zero
                or (lt**m is S.Zero and m.is_infinite)
                or lo * m > n):
                return
            d = {}
            n_new = n - m * lo
            for t, o in self.expand_expr(expr.base, lo + n_new):
                if o == lo:
                    continue
                o -= lo
                d[o] = d.get(o, 0) + t
            if not d:
                yield lt**m, lo * m
                return
            ao = [(0, o, t) for o, t in d.items()]
            @perturb_rec(**kwargs)
            def term(deriv_orders):
                tot = deriv_orders[0]
                if m.is_Integer and 0 <= m < tot:
                    return None
                return Mul(gperm(m, tot), lt**(m - tot))
            for res, o in term(ao, n_new, 1):
                yield res, o + lo * m
        else:
            if isinstance(expr, Derivative):
                args = expr.expr.args if isinstance(expr.expr, Function) else ()
                if any((v[0] if isinstance(v, Tuple) else v) not in args
                       for v in expr.variable_count):
                    # canonicalize the expression
                    ne = expr.doit(**kwargs)
                    if ne == expr:
                        yield from self.expand_expr(ne, n, **kwargs)
                        return
                    raise ValueError('Failed to deal with the expression')
                lo = []
                for vc in expr.variable_count:
                    if isinstance(vc, Tuple):
                        ov = self.leading_order(vc[0])[1]
                        if not ov.is_number:
                            raise ValueError('Expect differential variable with identified order')
                        if ov != 0:
                            lo.append(-vc[1]*ov)
                    else:
                        lo.append(-self.leading_order(vc)[1])
                n = Add(n, *lo)
                if n < 0:
                    return
                a0 = []
                ao = []
                syms = dict()
                d = {}
                for i, arg in enumerate(args):
                    if isinstance(arg, Symbol):
                        syms[arg] = i
                    for ta, oa in self.expand_expr(arg, n):
                        if (oa < 0) == True:
                            raise ValueError('Expect nonnegative-order inputs for functions')
                        if oa.is_number:
                            d[oa] = d.get(oa, S.Zero) + ta
                    if S.Zero in d:
                        a0.append(d.pop(S.Zero))
                    else:
                        a0.append(S.Zero)
                    for oa, ta in d.items():
                        ao.append((i, oa, ta))
                    d.clear()
                d0 = tuple(Dummy() for _ in a0)
                subs_pt = dict(zip(d0, a0))
                ini_order = [0] * len(args)
                for v in expr.variable_count:
                    if isinstance(v, Tuple):
                        ini_order[syms[v[0]]] += v[1]
                f_arg = None
                @perturb_rec(**kwargs)
                def term(deriv_orders):
                    return Derivative(
                        expr.expr.func(*d0),
                        *((d, p + q) for d, p, q in zip(d0, ini_order, deriv_orders))
                    ).subs(subs_pt)
            elif expr.is_Pow or isinstance(expr, Function):
                if n < 0:
                    return
                a0 = []
                ao = []
                d = {}
                for i, arg in enumerate(expr.args):
                    for ta, oa in self.expand_expr(arg, n):
                        if (oa < 0) == True:
                            raise ValueError('Expect nonnegative-order inputs for functions')
                        if oa.is_number:
                            d[oa] = d.get(oa, S.Zero) + ta
                    if S.Zero in d:
                        a0.append(d.pop(S.Zero))
                    else:
                        a0.append(S.Zero)
                    for oa, ta in d.items():
                        ao.append((i, oa, ta))
                    d.clear()
                if not ao:
                    yield expr.func(*a0), S.Zero
                    return
                d0 = _taylor_variables(len(a0))
                subs_a0 = dict(zip(d0, a0))
                f_arg = expr.func(*d0)

                @perturb_rec(**kwargs)
                def term(df):
                    return df.subs(subs_a0)
            else:
                ne = expr.doit(**kwargs)
                if ne != expr:
                    yield from self.expand_expr(ne, n, **kwargs)
                    return
                warnings.warn('Failed to deal with the expression', FutureWarning)
                o = self.leading_order(expr)[1]
                if o is not S.Infinity and o <= n:
                    yield expr, o
                return
            yield from term(ao, n, d0, f_arg)

    def lo_order_pf(self, pf: PF):
        """
        Leading order of a pattern-form expression (S.Infinity if it vanishes), without
        expanding it.
        """
        return self.lo_pf(pf, _order_only=True)

    def lo_pf(self, pf: PF, _order_only=False, **kwargs):
        """
        Returns the leading-order pattern-form expression and its order under kwargs rules.
        """
        if isinstance(pf, OPF):
            value = self.expand_pf(pf, pf.order, with_order=True)
            return value.lo if _order_only else (value.dict_repr.get(value.lo, PF()), value.lo)
        m = S.Infinity
        for (bs, fs), t in pf.table.items():
            if t == 0 or t is S.Zero:
                continue
            nb = Add(*(self.leading_order(b)[1] for b in bs + fs))
            ot = self.leading_order(t)[1]
            if ot is not S.Infinity:
                o = nb + ot
                cond = m is S.Infinity or m > o
                if isinstance(cond, Relational):
                    warnings.warn('Unable to determine the leading order', FutureWarning)
                    if o.is_number:
                        m = o
                    continue
                if cond:
                    m = o
        if pf.npf != 0 and pf.npf is not S.Zero:
            on = self.leading_order(pf.npf)[1]
            if on is not S.Infinity:
                cond = m is S.Infinity or m > on
                if isinstance(cond, Relational):
                    warnings.warn('Unable to determine the leading order', FutureWarning)
                    if on.is_number:
                        m = on
                elif cond:
                    m = on

        if _order_only:
            return m
        if m is S.Infinity:
            return PF(), S.Infinity

        new_t = dict()
        for (bs, fs), t in pf.table.items():
            nb = Add(*(self.leading_order(b)[1] for b in bs + fs))
            if (v := Add(*(e[0] for e in self.expand_expr(t, m-nb, **kwargs)))) != 0:
                new_t[(bs, fs)] = v  # the higher-order entries vanish
        return PF(new_t, Add(*(e[0] for e in self.expand_expr(pf.npf, m, **kwargs)))), m

    def expand_pf(self, pf, n, with_order=False, **kwargs):
        """Expand to a summed PF, or to an OPF grouped by order with with_order=True."""
        if isinstance(pf, OPF):
            value = OPF.from_val(pf, self, n)
            return value if with_order else value.pf()
        if with_order:
            if kwargs:
                return OPF(self, PE._by_order(self, PF.from_val(pf), n, **kwargs), n)
            return OPF.from_val(pf, self, n)
        pf = PF.from_val(pf)
        new_t = dict()
        for (bs, fs), t in pf.table.items():
            nb = Add(*(self.leading_order(b)[1] for b in bs + fs))
            if (v := Add(*(e[0] for e in self.expand_expr(t, n-nb, **kwargs)))) != 0:
                new_t[(bs, fs)] = v  # the entries beyond order n vanish
        return PF(new_t, Add(*(e[0] for e in self.expand_expr(pf.npf, n, **kwargs))))

    def _expand_pf_terms(self, pf: PF, n, **kwargs):
        """Yields (PF, order) pairs of the perturbative terms of pf up to order n."""
        for (bs, fs), t in pf.table.items():
            nb = Add(*(self.leading_order(b)[1] for b in bs + fs))
            for term, o in self.expand_expr(t, n-nb, **kwargs):
                if term != 0:
                    yield PF({(bs, fs): term}), nb + o
        if pf.npf != 0:
            for term, o in self.expand_expr(pf.npf, n, **kwargs):
                if term != 0:
                    yield PF(npf=term), o

    def _by_order(self, pf, cap, **kwargs):
        groups = defaultdict(list)
        for term, order in self._expand_pf_terms(pf, cap, **kwargs):
            groups[order].append(term)
        return {o: v for o, terms in groups.items() if (v := pf_add(*terms))}

    _sum_pf = staticmethod(pf_add)

    def _ordered_terms(self, left, right, cap):
        # Keep the ordered product across cutoffs. Shifts can generate further
        # orders, so only a higher cutoff can supply a lower one.
        key = (left, right)
        cache = self._pf_cache if not self._subs_cache else None
        entry = cache.get(key) if cache is not None else None
        if entry is None:
            raw = left if right is None else left * right
        else:
            raw, limit, parts = entry
            if limit >= cap:
                return parts if limit == cap else {o: p for o, p in parts.items() if o <= cap}
        parts = self._by_order(raw, cap)
        if cache is not None:
            cache.put(key, (raw, cap, parts))
        return parts

    def by_order(self, pf, cap):
        """Group an expansion by absolute order, combining terms at equal orders."""
        if isinstance(pf, OPF):
            return self.expand_pf(pf, cap, with_order=True).dict_repr.copy()
        return self._ordered_terms(PF.from_val(pf), None, cap).copy()

    def expand_func_pf(self, func, order=None, *args, with_order=False):
        """Taylor-expand a function of PFs or OPFs about scalar leading parts.

        Return an OPF, or grouped (PF, order) pairs when with_order is true.
        Exact inputs require a finite cutoff.
        """

        def parts(w, n):
            return self.expand_pf(w, n, with_order=True).dict_repr

        ws = [self.expand_pf(a, a.order, with_order=True) if isinstance(a, OPF) else PF.from_val(a) for a in args]
        if not ws:
            if order is None:
                raise ValueError('The expansion of a constant needs a truncation order.')
            result = self.expand_pf(func(), order, with_order=True)
        else:
            terms, acc = self._func_terms(func, order, ws, parts, pf_add, PF.from_val)
            result = self.expand_pf(pf_add(*(t for t, _ in terms)), acc, with_order=True)
        return result.expand(result.order, True) if with_order else result

    def _func_terms(self, func, order, ws, parts, add, scalar):
        """Shared Taylor expansion for pattern forms and multimode wrappers."""
        ord_lims, _ = self.handle_order_limits(func, len(ws))
        lows, x0_list, rels = [], [], []
        for w, ol in zip(ws, ord_lims):
            lo = self.lo_order_pf(w) if isinstance(w, PF) else w.lo
            if ol is S.NegativeInfinity:
                if lo is S.Infinity:
                    raise ValueError('Undefined expansion about zero')
                ol = lo
            elif lo < ol:
                raise ValueError('The input exceeds order limit')
            v0 = parts(w, ol).get(ol) if lo == ol else None
            x0 = v0.as_scalar if v0 else S.Zero
            if x0 is None:
                raise ValueError('The leading part must be scalar or a number operator')
            x0_list.append(x0)
            if not isinstance(w, PF) and w.order is not S.Infinity:
                rels.append(w.order - ol)
            lows.append(ol)

        dummies = _taylor_variables(len(ws))
        f_sym = sympify(func(*dummies))
        subs_dict = dict(zip(dummies, x0_list))
        # Count independent inputs before substitution. Cancellation at the
        # expansion point must not increase the guaranteed accuracy.
        formal = self.copy()
        formal.update(dict(zip(dummies, lows)))
        flo = formal.leading_order(f_sym)[1] if f_sym else S.Zero
        acc = min([flo + r for r in rels] + ([] if order is None else [order]), default=None)
        if acc is None:
            raise ValueError('A function or non-integer power of exact operator expressions '
                             'needs a truncation order.')
        nol = acc - flo
        if nol < 0:
            terms = iter(())
        else:
            perturb_list = []
            for j, (w, ol) in enumerate(zip(ws, lows)):
                for od, td in parts(w, ol + nol).items():
                    if od != ol:
                        perturb_list.append((j, od - ol, td))

            @perturb_rec(_comm=lambda *_: False,
                         _is_comm = lambda d: getattr(d.as_scalar, 'is_commutative', False),
                         _is_num = lambda d: bool(d.as_scalar),
                         _add=add, _mul=lambda args: reduce(mul, args), independent=True)
            def term(df):
                if (val := df.subs(subs_dict)) != 0:
                    return scalar(val)

            # perturb_rec yields orders relative to the leading order flo
            terms = ((t, o + flo) for t, o in term(perturb_list, nol, dummies, f_sym))

        return terms, acc

    def _cohr_register(self, cohr_dict: dict) -> tuple:
        """
        (expander, {mode: amplitude}) with the orders of the coherent modes and amplitudes set:
        this expander, or a copy if they are in use with other orders.
        """
        cohr_dict = {sympify(getattr(k, 'name', k)): sympify(v) for k, v in cohr_dict.items()}
        orders = {}
        for mode, alpha in cohr_dict.items():
            order = self.assumptions.get(mode, S.Zero)
            order = order if (order < 0) == True else S.NegativeOne
            orders[mode] = order
            if isinstance(alpha, Symbol):
                orders[alpha] = order
        pe = self
        try:
            pe.update(orders)
        except ValueError:
            pe = self.copy()
            pe.update(orders)
        return pe, cohr_dict

    def cohr_avr(self, expr, cohr_dict, n, **kwargs):
        """
        Yields perturbative expansion terms of the expectation value of expr
        under coherent state(s) for specified mode(s), up to the given order.

        :param expr: Expr or operator expression.
        :param cohr_dict: Mapping mode identifiers to coherent amplitudes alpha.
        :param n: Perturbative order cutoff.
        """
        n = sympify(n)
        pe, cohr_dict = self._cohr_register(cohr_dict)

        Ns = []
        subs_dict = {}
        weights = []
        def _reg(bn):
            if isinstance(bn, BosonNum) and bn.name in cohr_dict and bn not in Ns:
                Ns.append(bn)
                subs_dict[bn] = Pow(Abs(cohr_dict[bn.name]), 2)
                weights.append(-2 * pe.assumptions[bn.name])
            return bn
        bottom_up(expr, _reg)

        if not Ns:
            yield from pe.expand_expr(expr, n, **kwargs)
            return
        lo_base = pe.leading_order(expr)[1]
        if lo_base is S.Infinity:
            return
        rem_budget = n - lo_base
        if rem_budget < 0:
            return

        Ns = tuple(Ns)
        dim = len(Ns)
        dfc = DerivFactorCache(expr, Ns)

        def rec(i, remaining, coeff_list, deriv_orders, last_nz):
            if i == dim:
                cat = Mul(*coeff_list) * dfc.get(tuple(deriv_orders), last_nz, **kwargs)
                if cat is S.Zero or cat == 0:
                    return
                for t, ot in pe.expand_expr(cat, n, **kwargs):
                    yield t.subs(subs_dict), ot
                return

            w = weights[i]
            max_l = remaining // w
            for l in range(max_l + 1):
                k_range = (0,) if l == 0 else range(1, l + 1)
                for k in k_range:
                    c = R_coeff(l, k) * (Ns[i] ** k)
                    m = l + k
                    coeff_list.append(c)
                    deriv_orders[i] = m
                    next_last = i if m != 0 else last_nz
                    yield from rec(i + 1, remaining - l * w, coeff_list, deriv_orders, next_last)
                    del coeff_list[-1]
                    deriv_orders[i] = 0

            dfc.release(tuple(deriv_orders), i)

        yield from rec(0, rem_budget, [], [0] * dim, 0)

    def cohr_pf(self, p: PF, cohr_dict: dict, n, **kwargs) -> PF:
        """
        Evaluates a PatternForm object under coherent state assertion for specified modes,
        expanded perturbatively up to order.

        :param p: Input PatternForm object.
        :param cohr_dict: Dict mapping mode identifier (or symbol) to coherent amplitude alpha.
        :param order: Perturbative expansion order cutoff.
        :return: Evaluated and expanded PatternForm.
        """
        n = sympify(n)
        pe, cohr_dict = self._cohr_register(cohr_dict)

        ntl = defaultdict(list)
        for (bs, fs), tail in p.table.items():
            bs_rest = []
            rest_order = n
            for b in bs:
                bn = b.name
                if bn in cohr_dict:
                    exponent = b.exps[0]
                    rest_order -= exponent * pe.assumptions[bn]
                    if b.args[1]:
                        tail = NumShift(tail, -1, b).doit() * cohr_dict[bn] ** exponent
                    else:
                        tail *= conjugate(cohr_dict[bn]) ** exponent
                else:
                    bs_rest.append(b)
            ntl[(tuple(bs_rest), fs)].append(tail)

        new_table = {}
        new_npf = Add(*(t[0] for t in pe.cohr_avr(p.npf, cohr_dict, n, **kwargs)))
        for k, v in ntl.items():
            new_table[k] = Add(*(t[0] for t in pe.cohr_avr(Add(*v), cohr_dict, n, **kwargs)))
        clean_table = {k: v for k, v in new_table.items() if v != 0}
        return PF(clean_table, new_npf) if (clean_table or new_npf != 0) else PF()

    def loss_avr(self, expr, eta_dict: dict, n, **kwargs):
        """
        Yields the perturbative expansion terms, up to order n, of a number-operator expression
        after loss on the given boson modes: every function f(N) of the number operator N of a
        lossy mode becomes its average E[f(M)] over the binomial thinning M ~ Binomial(N, η).
        The average is exact for expressions polynomial in N; N of a mode of negative order may
        also enter non-polynomially, the average is then expanded in 1/N.

        :param expr: Commutative number-operator expression.
        :param eta_dict: Dict mapping mode identifier (or symbol) to its transmission η (order 0).
        :param n: Perturbative order cutoff.
        """
        n = sympify(n)
        eta = {sympify(getattr(k, 'name', k)): sympify(v) for k, v in eta_dict.items()}
        Ns = sorted((b for b in sympify(expr).atoms(BosonNum) if b.name in eta), key=default_sort_key)
        if not Ns:
            yield from self.expand_expr(expr, n, **kwargs)
            return
        lo_base = self.leading_order(expr)[1]
        if lo_base is S.Infinity or n - lo_base < 0:
            return
        rem = n - lo_base
        xs = tuple(Dummy() for _ in Ns)
        f = expr.xreplace(dict(zip(Ns, xs)))
        f_c = f.xreplace({b: Dummy() for b in f.atoms(BosonNum)})  # commutative, for Poly
        opts = []
        for N, x in zip(Ns, xs):
            w = -2 * self.assumptions.get(N.name, S.Zero)
            if w > 0:
                if not rem.is_finite:
                    raise ValueError(f'Loss on {N.name}: a finite order is needed for the expansion in 1/{N}')
                mk = [(0, 0, 0)] + [(l + k, k, l * w) for l in range(1, int(rem // w) + 1)
                                    for k in range(1, l + 1)]
            else:
                try:
                    d = Poly(f_c, x).degree()
                except PolynomialError:
                    raise ValueError(f'Loss on {N.name}: the expression is not polynomial in {N}') from None
                mk = [(m, k, 0) for m in range(d + 1) for k in range(m // 2 + 1) if (m == 0) == (k == 0)]
            opts.append([(m, _thin_coeff(m, k, eta[N.name]) * N ** k, cost) for m, k, cost in mk])
        dfc = DerivFactorCache(f, xs)
        center = {x: eta[N.name] * N for N, x in zip(Ns, xs)}

        def rec(i, remaining, coeff, orders):
            if i == len(Ns):
                if (cat := coeff * dfc.get(tuple(orders))) != 0:
                    yield from self.expand_expr(cat.xreplace(center), n, **kwargs)
                return
            for m, c, cost in opts[i]:
                if cost <= remaining:
                    orders.append(m)
                    yield from rec(i + 1, remaining - cost, coeff * c, orders)
                    orders.pop()

        yield from rec(0, rem, S.One, [])

    def loss_pf(self, p: PF, eta_dict: dict, n, **kwargs) -> PF:
        """
        A PatternForm object after loss on the given boson modes, each mixed with a vacuum mode at
        a beam splitter of transmission η (a -> sqrt(η) a + sqrt(1 - η) v, the vacuum modes traced
        out), expanded perturbatively up to order n: every pattern a^e or (a†)^e of a lossy mode
        gains the factor η^(e/2), and the number-operator tails are averaged over the binomial
        thinning of the photon numbers (see loss_avr).

        :param p: Input PatternForm object.
        :param eta_dict: Dict mapping mode identifier (or symbol) to its transmission η (order 0).
        :param n: Perturbative order cutoff.
        :return: PatternForm object in the same operators.
        """
        eta = {sympify(getattr(k, 'name', k)): sympify(v) for k, v in eta_dict.items()}
        if p.npf != 0 and any(getattr(a, 'name', None) in eta
                              for a in p.npf.atoms(BosonOp, BosonPat, BosonNum)):
            raise ValueError('Loss on non-pattern-form (npf) terms is not supported')
        new_table = {}
        for (bs, fs), tail in p.table.items():
            factor, shifted = S.One, []
            for b in bs:
                if b.name not in eta:
                    continue
                if len(b.exps) != 1:
                    raise ValueError(f'Loss on {b.name}: the pattern {b} is not a single power')
                factor *= eta[b.name] ** (b.exps[0] / Integer(2))
                if b.left_base.is_annihilation:
                    # a^e f(N) = g(N) a^e: the tail is averaged in normal order
                    tail = NumShift(tail, -1, b).doit()
                    shifted.append(b)
            nb = Add(*(self.leading_order(b)[1] for b in bs + fs))
            t = Add(*(term for term, _ in self.loss_avr(tail, eta, n - nb, **kwargs)))
            for b in shifted:
                t = NumShift(t, 1, b).doit()
            if t != 0:
                new_table[(bs, fs)] = factor * t
        new_npf = Add(*(e[0] for e in self.expand_expr(p.npf, n, **kwargs)))
        return PF(new_table, new_npf) if (new_table or new_npf != 0) else PF()

    def handle_order_limits(self, handle, n_args=1):
        """
        Analyzes the perturbative order constraints of handle.

        Returns (limits, out_order):

        limits: tuple of the minimum acceptable order for each input argument.
        -oo (S.NegativeInfinity) for no lower bound, oo if no legal input exists.

        out_order: lower bound (infimum) of the leading order of the output
        over all legal inputs. -oo if unbounded below,
        oo if the output vanishes or no legal input exists.

        Consistent with leading_order and expand_expr, Function and
        Pow with non-numeric exponent are considered as zeroth order,
        and their arguments are required to be of nonnegative order.
        """
        if isinstance(handle, FunctionClass):
            nargs = getattr(handle.nargs, 'args', ())
            if len(nargs) == 1:
                n_args = max(n_args, int(nargs[0]))
        elif callable(handle):
            try:
                params = inspect.signature(handle).parameters.values()
            except (TypeError, ValueError):
                params = ()
            n_args = max(n_args, sum(
                p.default is inspect.Parameter.empty and p.kind in (
                    inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for p in params))

        xs = tuple(Dummy() for _ in range(n_args))
        # order of xs[j] is represented by ws[j]; each distinct opaque (zeroth-order)
        # node is represented by its own dummy, so that different nodes cannot cancel
        ws = tuple(Dummy() for _ in range(n_args))
        expr = sympify(handle(*xs) if callable(handle) else handle)

        pe = self.copy()
        pe.update(dict(zip(xs, ws)))
        zero_w = dict.fromkeys(ws, S.Zero)
        zs = {}

        def opaque(e):
            return isinstance(e, Function) or (e.is_Pow and not e.exp.is_number)

        def z_of(node):
            if node not in zs:
                zs[node] = Dummy()
                pe.update({zs[node]: S.Zero})
            return zs[node]

        def lin_orders(e):
            # yields (term, (B, A)) for each additive term of e, whose
            # leading order reads B + sum_j A[j]*ws[j]; (term, None) if unidentified
            for term in Add.make_args(e.replace(opaque, z_of).expand()):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', FutureWarning)
                        o = pe.leading_order(term)[1]
                except (ValueError, TypeError):
                    yield term, None
                    continue
                if o is not S.Infinity:
                    yield term, (o.subs(zero_w), tuple(o.coeff(w) for w in ws))

        # order limits of the inputs: all arguments of opaque nodes must be nonnegative,
        # evaluated term by term with the other inputs kept at zeroth order
        bounds = [[] for _ in xs]
        for sub in (a for node in preorder_traversal(expr) if opaque(node) for a in node.args):
            for term, lin in lin_orders(sub):
                for j, x in enumerate(xs):
                    if not term.has(x):
                        continue
                    try:
                        B, A = lin[0], lin[1][j]
                        if A > 0:
                            b = -B / A
                            bounds[j].append(b if b.is_number else S.Zero)
                        elif A == 0 and B < 0:
                            bounds[j].append(S.Infinity)
                    except TypeError:
                        bounds[j].append(S.Zero)
        limits = tuple(max(b, default=S.NegativeInfinity) for b in bounds)

        # output order: infimum of each term's order over ws[j] >= limits[j]
        if S.Infinity in limits:
            return limits, S.Infinity
        out_order = S.Infinity
        B_min = S.Infinity
        for term, lin in lin_orders(expr):
            try:
                B, A = lin
                if B.is_number and B < B_min:
                    B_min = B
                o = B + Add(*(a * l if a > 0 else S.NegativeInfinity
                              for a, l in zip(A, limits) if a != 0))
                if not o.is_number:
                    raise TypeError
            except TypeError:
                warnings.warn('Unable to determine the output order', FutureWarning)
                return limits, S.NegativeInfinity
            if o < out_order:
                out_order = o

        # If out_order is -oo, check whether inputs approaching infinity yield a bounded result
        if out_order is S.NegativeInfinity:
            inf_xs = [x for x, lim in zip(xs, limits) if lim is S.NegativeInfinity]
            if inf_xs:
                curr = expr
                bounded = True
                for x in inf_xs:
                    try:
                        curr = limit(curr, x, S.Infinity)
                    except Exception:
                        bounded = False
                        break
                if bounded and not (curr.has(S.Infinity, S.NegativeInfinity, S.ComplexInfinity)
                                    or getattr(curr, 'is_infinite', False) is True):
                    if curr == S.Zero or curr == 0:
                        out_order = B_min if B_min.is_number else S.Zero
                    else:
                        try:
                            o_inf = self.leading_order(curr)[1]
                            if o_inf.is_number:
                                out_order = min(B_min, o_inf) if B_min.is_number else o_inf
                            elif B_min.is_number:
                                out_order = B_min
                        except Exception:
                            if B_min.is_number:
                                out_order = B_min

        return limits, out_order


