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

`BSC` and `FSC` in `pattern_perturb.sort_context` are the internal *sort contexts* used to merge sorted boson / fermion pattern sequences; they are exported for advanced use.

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
| `update(orders, clear=False)` | Set the orders of symbols or modes (an order of 0 removes the entry); `clear=True` first drops all previous ones. Registered types are kept. An order already used by an expansion is fixed (`ValueError`), see below. |
| `discard(*keys)` | Remove symbols or modes that are no longer needed, also if their orders are in use, and drop the caches. Expansions and OPFs containing them must not be used further. |
| `register(type, category, ...)` | Teach the expander the order rule of a new expression kind (`'c'` constant, `'s'` symbol, `'p'` pattern), before the kind is used. |
| `expand_expr(expr, n)` | Generator of `(term, order)` pairs up to order `n` (kept per `(expr, n)` until the orders change). |
| `leading_order(expr)` | `(leading_term, order)`. |
| `expand_pf(pf, n, with_order=False)` | Expand a PF or expression through order `n`. Returns the summed `PF` by default and an `OPF` with `with_order=True`. An existing OPF is truncated to at most its known accuracy. |
| `by_order(pf, cap)` | Dictionary of the nonzero terms grouped by absolute order. |
| `expand_func_pf(func, order, *args, with_order=False)` | Taylor expansion of a function of PFs or OPFs about scalar or number-operator leading parts. Returns an `OPF`, or grouped `(PF, order)` pairs. Set `order=None` to infer accuracy from inexact inputs. |
| `lo_pf(pf)` | Leading-order part of a `PF` and its order. |
| `lo_order_pf(pf)` | Leading order of a `PF` only (`oo` if it vanishes), without expanding it. |
| `cohr_avr(expr, cohr_dict, n)` / `cohr_pf(pf, cohr_dict, n)` | Expectation value under coherent states `{mode: alpha}`, expanded up to order `n`. |
| `loss_avr(expr, eta_dict, n)` / `loss_pf(pf, eta_dict, n)` | Loss on the modes of `eta_dict` (`{mode: η}`, transmissions of order 0): each mode mixed with vacuum at a beam splitter, $a \to \sqrt\eta\,a + \sqrt{1-\eta}\,v$, the vacuum traced out, up to order `n`. |
| `handle_order_limits(handle, n_args=1)` | Analyse the order constraints of a function handle. |
| `copy(cache=False)` | Copy of the expander. Without the caches, all its orders can be changed. |
| `clear_cache()` | Drop the cached leading orders and expansions. |

Each cache (leading orders, expression expansions, ordered PF products) holds two generations of `cache_cap` entries. A full generation replaces the previous one and hits move back to the current generation. Use `cache_rotate=False` to discard a full generation immediately, `cache_cap=None` for unbounded storage or `cache_cap=0` to disable caching. Both settings can be changed on the expander.

**Orders in use are fixed.** Entries can be added at any time, but an order that an expansion has used, also as the default 0, cannot change: a truncated expansion does not show which terms it dropped, so it cannot be corrected afterwards. Caches and existing OPFs therefore stay valid. For other orders, update a copy and expand the original expression again:

```python
>>> x = Symbol('x')
>>> pe = PE({x: 1})
>>> pe.expand_pf(1 + x, 0).expr()
1
>>> other = pe.copy()
>>> other.update({x: 0})                              # pe.update({x: 0}) raises ValueError
>>> other.expand_pf(1 + x, 0).expr()
x + 1
```

`cohr_avr` and `cohr_pf` give the coherent modes and amplitudes a negative order. If they are in use with another order, a copy is used internally and the expander stays unchanged.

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

## `OPF` - pattern forms grouped by order

`OPF(pe, {order: PF, ...}, order)` accepts already grouped terms. For a general expression use `pe.expand_pf(expr, order, with_order=True)`. The finite cutoff `A.order` records accuracy even when the last term cancels. Missing orders through that cutoff are zero. Treat `A.dict_repr` and its PFs as read-only.

```python
>>> from cas_qwm import PE
>>> from sympy.physics.quantum.boson import BosonOp
>>> a = BosonOp('a')
>>> pe = PE({a.name: -1})
>>> A = pe.expand_pf(a, 1, with_order=True)
>>> B = A * A.adjoint()
>>> B.order, sorted(B.dict_repr)
(0, [-2, 0])
>>> B[0].expr()
1
```

Here $aa^\dagger=N_a+1$. The shift generates the order-zero term. Each ordered PF pair is multiplied once while cached. A higher cutoff expands that product again to include new shift terms. Reversing the factors uses a different entry.

When a number shift changes an argument such as $x\sqrt{N+1}$ to $x\sqrt{N+2}$, the Taylor coefficients depend on the shift, and each shift is cached as an expression of its own.

To iterate over grouped terms, use `A.dict_repr.items()` for `(order, PF)` pairs. The old `expand_pf(..., with_order=True)` generator could yield several terms at the same order.

* `A.lo` is the lowest occupied order, or `oo` for an empty expansion. Addition keeps the smaller cutoff. Multiplication keeps $\min(k_A+\ell_B,k_B+\ell_A)$ for nonzero factors with cutoffs $k$ and leading orders $\ell$. Plain PFs and expressions are exact operands. For an OPF starting at $a$ and known through $k$, and an exact PF starting at $b$, either product is accurate through $k+b$. The OPF's expander therefore expands the PF through $k+b-a$ before multiplication. Factor order is preserved. In a mixed `pf_add`, the lowest finite accuracy determines the cutoff.
* Use `A.adjoint_mul(B)` for $A^\dagger B$ with both shifts expanded together. Nonnegative integer powers use repeated squaring. Other powers use the same Taylor expansion as `pe.expand_func_pf`.
* `A.expand(k)` can only lower the cutoff. `A.with_order(k)` explicitly assumes zero corrections when raising it. `A.pf()` sums the known orders into a PF and drops the accuracy information. `A.expr()` converts the sum to an expression.
* Combine OPFs from the same expander. Clearing its caches leaves existing expansions valid.

## `perturb_rec`

```python
perturb_rec(_comm=None, _is_comm=None, _is_num=None, _add=Add, _mul=None, _pow=None)
```

Decorator factory unifying multivariable perturbative recursion and Taylor expansion for non-commutative arguments. It implements a branch-and-bound search over perturbation orders, builds the symmetrised operator permutations of each Taylor term, and caches derivatives. The keyword arguments customise commutation tests (`_comm`, `_is_comm`), scalar detection (`_is_num`) and the arithmetic used to assemble terms (`_add`, `_mul`, `_pow`), so that the same machinery works for `Expr`, `PF` and `WMWrapper` objects. It is used internally by `PE` and `WMProcessor.expand_func_d`.
