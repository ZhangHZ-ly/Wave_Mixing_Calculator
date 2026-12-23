# `cas_qwm.pattern_perturb`

## `pf` — pattern form

```python
pf(expr, as_dict=False, rem=False, ignore=(), _s=True)   # alias of pattern_form
```

Reorders a quantum expression into its **pattern form**: a sum of terms, each a product of a commutative coefficient, powers of canonical operators (at most one per mode, always on the left), and a function of number operators. The pattern form of equal expressions is identical, which makes it possible to establish equalities in the non-commutative operator algebra.

| Parameter | Description |
|---|---|
| `as_dict` | Output type: `False` → SymPy `Expr`; `None` → `PF` object; `True` → raw `dict`. |
| `rem` | If true, does not assume independent modes: also returns the commutator **remainder** generated while reordering, as a pair `(pattern_form, remainder)`. |
| `ignore` | Non-commutative types to be treated as if they were number operators. |
| `_s` | Whether to simplify the expression before reordering. |

```python
>>> from cas_qwm import pf
>>> from sympy import symbols, sin, cos
>>> a, b = symbols('a b', cls=BosonOp)
>>> pf(a**2*(cos(Dagger(a)*a) + Dagger(b)*sin(b*Dagger(b)))*Dagger(a)*b**2)
a*b*(-1 + N_(b))*(1 + N_(a))*sin(-1 + N_(b)) + a*BP(b; 2)*(1 + N_(a))*cos(1 + N_(a))

>>> pf(Dagger(b)*sin(b*Dagger(b))*Dagger(a), rem=True)
(Dagger(a)*Dagger(b)*sin(1 + N_(b)), -Dagger(b)*[Dagger(a),sin(1 + N_(b))] - [Dagger(a),Dagger(b)]*sin(1 + N_(b)))
```

Related functions: `is_pattern_form(*exprs)` checks whether expressions are already in pattern form; `bn_simp(expr)` simplifies expressions of number operators. `set_simp_store(store)` adds a second-level store of `bn_simp` results after the in-process cache (an object with `get(expr)`, `None` if absent, and `put(expr, result)`, e.g. one shared between processes; `None` removes it).

## `PF` class

```python
PF(table=None, npf=0, cache=None, rem=0)
```

Table representation of a pattern-formed expression. `table` maps keys `(boson_patterns, fermion_patterns)` — tuples of canonical-operator powers — to number-operator coefficients; `npf` holds the part of the expression that has no pattern form. Algebra on `PF` objects stays in pattern form and is usually much faster than working with `sympy.Expr`.

> Creating a `PF` directly from a dict does not validate the input; prefer `pf(expr, as_dict=None)` or `PF.from_val(expr)`.

`PF` objects are treated as immutable: every operation returns a new object, and the table must not be modified after construction. They are therefore hashable (by `table`, `npf` and `rem`) and can be used as cache keys. Equality is checked after simplifying the coefficients, so equal objects may still hash differently, which only costs cache hits.

| Member | Description |
|---|---|
| `PF.from_val(val)` | Converts an `Expr`, a `PF` or a `(PF, remainder)` pair to `PF`. |
| `+`, `-`, `*` (= `@`), `/` by scalars, `**` (non-negative integer) | Pattern-form algebra (modes assumed independent). |
| `expr(with_npf=True)` | Convert back to a SymPy expression. |
| `adjoint()` | Hermitian adjoint. |
| `apply(f, on_npf=False)` | Apply `f` to every coefficient (and to `npf` if requested). |
| `diff(*symbols)` | Derivative with respect to commutative symbols. |
| `with_rem(rem)` | The same pattern form with the remainder `rem`. |
| `is_hermitian` | Whether the pattern form is Hermitian (`None` if it has an `npf` or remainder part). |
| `pattern_modes` | Names of the boson and fermion modes, and the non-commutative symbols, of the table. |
| `table`, `npf`, `rem` | Raw data. |
| `PF0`, `PF1` | The zero and identity pattern forms. |
| `pf_add(*pfs)` | Sum of several `PF` objects. |

```python
>>> from cas_qwm import PF, pf
>>> pf(a**2*(cos(Dagger(a)*a) + Dagger(b)*sin(b*Dagger(b)))*Dagger(a)*b**2, as_dict=None)
PatternForm({((a, b), ()): (-1 + N_(b))*(1 + N_(a))*sin(-1 + N_(b)), ((a, BP(b; 2)), ()): (1 + N_(a))*cos(1 + N_(a))}, 0)

>>> x = symbols('x', real=True)
>>> p = PF.from_val(x*a + Dagger(a))
>>> (p**2).expr()
x**2*BP(a; 2) + x*(1 + N_(a)) + x*N_(a) + BP(D(a); 2)
>>> p.adjoint().expr()
x*Dagger(a) + a

>>> pf(sin(a), as_dict=None)       # no pattern form: everything goes to npf
PatternForm({}, sin(a))
```

`BSC` and `FSC` are the internal *sort contexts* used to merge sorted boson / fermion pattern sequences; they are exported for advanced use.

## `PE` — perturbative expander

```python
PE(assumptions=None, cache_cap=1 << 14, cache_rotate=True)
```

Expands expressions perturbatively, given the order of each symbol or operator in the `assumptions` dict:

| Order | Meaning |
|---|---|
| `0` | $\sim 1$ (default for anything not listed) |
| `1` | $\ll 1$, adds one perturbative order |
| `-1` | $\gg 1$, removes one perturbative order |
| `oo` | exactly zero |

Non-integer orders (e.g. `-1/2`) are allowed. Functions are expanded as multivariate Taylor series, taking operator ordering into account.

The dict items then get sympified and saved as the `assumptions: dict` property of the expander object. Unincluded symbols are considered as 0-order.

An expander categorizes the variable types in three kinds:

| Kind | Order of an expression of the kind | Types by default |
|---|---|---|
| `'c'` constant | Always 0. | `FermionPat` |
| `'s'` symbol | Its own entry in `assumptions`. | `Symbol` |
| `'p'` pattern | The entry of its mode (the attribute `id`, by default `name`) times its total exponent (given by a function handle `fh` of the expression, default `lambda _: 1`). | `BosonPat` (identified by its `name`, multiplied by the sum of its `exps`) |

Further types are added to one of these kind by `register` — see the class methods listed as follows.

| Method | Description |
|---|---|
| `update(orders, clear=False, keep_cache=False)` | Add / change orders of symbols or modes (an order of 0 removes the entry); `clear=True` first drops all previous assumptions. Registered types are kept. A change clears the caches; with `keep_cache=True`, new entries do not (for objects not expanded yet). The `assumptions` dict is replaced rather than changed, so one `PE` can serve several threads. |
| `register(type, category, ...)` | Teach the expander the order rule of a new expression kind (`'c'` constant, `'s'` symbol, `'p'` pattern). |
| `register_algebra(alg, cancel=False)` | Hand the expressions recognized by a coefficient algebra over to it (see below); `cancel=True` removes it. The algebras are kept in a set. |
| `expand_expr(expr, n)` | Generator of `(term, order)` pairs up to order `n` (kept per `(expr, n)` until the orders change). |
| `leading_order(expr)` | `(leading_term, order)`. |
| `expand_pf(pf, n, with_order=False)` | Expansion of a `PF` object up to order `n`. |
| `lo_pf(pf)` | Leading-order part of a `PF` and its order. |
| `lo_order_pf(pf)` | Leading order of a `PF` only (`oo` if it vanishes), without expanding it. |
| `cohr_avr(expr, cohr_dict, n)` / `cohr_pf(pf, cohr_dict, n)` | Expectation value under coherent states `{mode: alpha}`, expanded up to order `n`. |
| `loss_avr(expr, eta_dict, n)` / `loss_pf(pf, eta_dict, n)` | Loss on the modes of `eta_dict` (`{mode: η}`, transmissions of order 0): each mode mixed with vacuum at a beam splitter, $a \to \sqrt\eta\,a + \sqrt{1-\eta}\,v$, the vacuum traced out, up to order `n`. |
| `handle_order_limits(handle, n_args=1)` | Analyse the order constraints of a function handle. |
| `copy(cache=False)` | Copy of the expander. |
| `clear_cache()` | Drop the cached leading orders and expansions. |

Each cache (leading orders, expansions) holds two generations of `cache_cap` entries: when the new one is full it replaces the old one, and entries used meanwhile move back, so only entries unused for a generation are dropped. `cache_rotate=False` clears a full cache instead; `cache_cap=None` leaves it unbounded. Both are also attributes that can be changed later, e.g. `p.pe.cache_cap = 1 << 16` for a processor `p`.

```python
>>> from cas_qwm import PE
>>> from sympy import Symbol
>>> pe = PE({})
>>> P = pf((Dagger(a)*a)**2, as_dict=None)
>>> pe.cohr_pf(P, {'a': Symbol('alpha')}, 0)          # <N²> in a coherent state
PatternForm({((), ()): Abs(alpha)**4 + Abs(alpha)**2}, 0)
>>> eta = Symbol('eta', positive=True)
>>> pe.loss_pf(P, {'a': eta}, 0).expr()               # N² after a loss of transmission η
eta**2*N_(a)**2 + (-eta**2 + eta)*N_(a)
>>> pe.loss_pf(pf(a**2, as_dict=None), {'a': eta}, 0).expr()
eta*BP(a; 2)
```

```python
>>> x, y = symbols('x y')
>>> pe = PE({x: 1})
>>> tuple(pe.expand_expr(sin(x + y), 2))
((sin(y), 0), (x*cos(y), 1), (-x**2*sin(y)/2, 2))
>>> pe.leading_order(x**2*sin(y) + x**3)
(x**2*sin(y), 2)
```

Some coefficients are better expanded in their own canonical representation than as SymPy expressions, by a registered coefficient algebra. It provides `match(expr) -> bool`, `leading_order(expr) -> (term, order)` and `expand(expr, n) -> iterable of (term, order)`. `leading_order`, `expand_expr` and therefore `lo_pf` / `expand_pf` hand every matching expression to it. The orders stay entirely in the expansion step: `NumShift` and the `PF` products shift the number operators exactly, and the algebra expands the shifted coefficients when `PE` truncates them. `EllipticAlgebra` ([`cas_qwm.jacobi.elliptic_algebra`](other_models.md#elliptic-pf-coefficients--cas_qwmjacobielliptic_algebra)) is such an algebra; `TWMDualSolver` uses it for its elliptic coefficients.

## `perturb_rec`

```python
perturb_rec(_comm=None, _is_comm=None, _is_num=None, _add=Add, _mul=None, _pow=None)
```

Decorator factory unifying multivariable perturbative recursion and Taylor expansion for non-commutative arguments. It implements a branch-and-bound search over perturbation orders, builds the symmetrised operator permutations of each Taylor term, and caches derivatives. The keyword arguments customise commutation tests (`_comm`, `_is_comm`), scalar detection (`_is_num`) and the arithmetic used to assemble terms (`_add`, `_mul`, `_pow`), so that the same machinery works for `Expr`, `PF` and `WMWrapper` objects. It is used internally by `PE` and `WMProcessor.expand_func_d`.
