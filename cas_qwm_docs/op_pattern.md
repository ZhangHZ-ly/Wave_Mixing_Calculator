# `cas_qwm.op_pattern`

## `BosonPat`

```python
BosonPat(name, is_annihilation, *exps, merge_ends=None)
```

Collects a product of operators of the same boson mode into one *pattern*.

- With 1 or 2 arguments, creates a plain `BosonOp(name, is_annihilation)`.
- With 3 or more arguments, the first operator is `BosonOp(name)` (annihilation) or its adjoint (if `is_annihilation` is false), and the remaining arguments are the exponents of the factors, which alternate between annihilation and creation. Exponents may be symbolic.
- With `merge_ends` set, the first argument must be an existing `BosonPat`, which is extended by further exponents.

Main members:

| Member | Description |
|---|---|
| `name`, `exps` | Mode name and exponent tuple. |
| `left_base`, `right_base` | Left-most / right-most factor base. |
| `parity_diff` | Number of creation minus number of annihilation operators. |
| `num_repr(left_p=True)` | Returns `(canonical_power, f(N))` such that the pattern equals `canonical_power * f(N)` (`left_p=True`) or `f(N) * canonical_power`. |
| `to_normal_order(via_dict=False)` | Normal-ordered form; `via_dict=True` uses a faster method valid only for known non-negative integer exponents. |
| `rewrite(BosonOp)` / `rewrite(BosonNum)` | Explicit product of operators / number-operator form. |

```python
>>> from cas_qwm import BosonPat as BP, BosonNum
>>> from sympy.physics.quantum.boson import BosonOp
>>> bp = BP('a', True, 2, 2)
>>> bp
BP(a; 2, 2)
>>> bp.num_repr()
(1, (1 + N_(a))*(2 + N_(a)))
>>> bp.rewrite(BosonOp)
a**2*Dagger(a)**2
>>> bp.rewrite(BosonNum)
(1 + N_(a))*(2 + N_(a))
>>> bp.to_normal_order()          # _k is a dummy summation index
Sum(FallingFactorial(2, _k)*binomial(2, _k)*BP(D(a); 2 - _k, 2 - _k), (_k, 0, 2))
```

## `BosonNum`

```python
BosonNum(mode)
```

Hermitian number operator $\hat N = a^\dagger a$ of the given mode (printed `N_(a)`). It is a subclass of `BosonPat` and supports differentiation with respect to it, which is used by the perturbative expansion.

## `FermionPat`

```python
FermionPat(name, is_annihilation, *exps, eval_exp=True, merge_ends=None)
```

Fermionic counterpart of `BosonPat`: represents $\cdots c^x (c^\dagger)^y c^z \cdots$. Because $c^2 = 0$, any product of operators of one fermion mode equals one of $0, 1, c, c^\dagger, c^\dagger c, c c^\dagger$; the constructor collapses the pattern to this form whenever all exponents are known (`eval_exp=True`). Patterns with unknown exponents are kept symbolic.

```python
>>> from cas_qwm import FermionPat as FP
>>> FP('c', True, 1, 1, 1)     # c c† c = c
c
>>> FP('c', True, 2)           # c² = 0
0
```

## `redo_mul`

```python
redo_mul(expr, prune_zero=True, num_repr=False)
```

Direct SymPy multiplication of operators does not merge factors of the same mode. `redo_mul` redoes all multiplications in an expression with the pattern rules; `num_repr=True` additionally rewrites $a^\dagger a$ as `N_(a)` (or $a a^\dagger$ as $1 \pm$ `N_(a)`).

```python
>>> from cas_qwm import redo_mul
>>> from sympy.physics.quantum.boson import BosonOp
>>> from sympy.physics.quantum.dagger import Dagger
>>> a = BosonOp('a')
>>> a**2 * Dagger(a)**2
BP(a; 2)*BP(D(a); 2)
>>> redo_mul(a**2 * Dagger(a)**2)
BP(a; 2, 2)
```

## `NumShift` / `apply_num_shift`

```python
NumShift(expr_num, *shift)
apply_num_shift(expr)
```

`NumShift` is an unevaluated object representing the reordering $f(\hat N)\, a^d \to a^d\, g(\hat N)$, i.e. the shift of number operators in `expr_num` by the exponents in `shift` (dicts `{op: d}` or pairs `(op, d)`). Its `doit()` performs the shift; `apply_num_shift(expr)` evaluates all `NumShift` objects in an expression. Keeping the shift unevaluated allows caching during pattern-form processing.

```python
>>> from cas_qwm import BosonNum, NumShift, pf
>>> N = BosonNum('a')
>>> NumShift(N**2, {a: 1}).doit()     # N² a = a (N - 1)²
(-1 + N_(a))**2
>>> pf(N**2 * a)
a*(-1 + N_(a))**2
```

## `UidCommutator`

```python
UidCommutator(A, B)
```

*Unidentified* commutator between fermion patterns whose exponents are not fully known: depending on the parities of the exponents, it is either a commutator or an anticommutator. `doit()` evaluates it when possible.

## Utilities

| Function | Description |
|---|---|
| `extract_modes(expr)` | Returns a 5-tuple of sets: boson modes, fermion modes, non-commutative symbols, commutative symbols, and integration / summation variables. |
| `check_num(expr)` | Whether `expr` is expressed purely in number operators (and commutative quantities). |
| `in_boson_num(expr, mode, prune=False)` | Returns `(check_num(expr), commutes_with_N_mode)`. |
| `mul_pattern(e1, e2)` | Pattern-aware product of two factors. |

```python
>>> from cas_qwm import extract_modes
>>> from sympy import symbols
>>> x = symbols('x', real=True)
>>> a, b = symbols('a b', cls=BosonOp)
>>> extract_modes(x*a*Dagger(b))
({a, b}, set(), set(), {x}, set())
```
