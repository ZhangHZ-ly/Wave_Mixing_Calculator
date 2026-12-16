# `cas_qwm` — Python API Reference

**`cas_qwm`** (*Computer Algebra System for Quantum Wave Mixing*) is a SymPy-based library for symbolic calculations with canonical operators in quantum mechanics and quantum optics. It is the engine behind the web calculator described in the [main README](readme.md).

It provides the following capabilities:

1. **Operator patterns** — products of boson / fermion operators of the same mode are collected into a single object, and boson patterns are rewritten in terms of number operators as far as possible.
2. **Pattern form and perturbative expansion** — any expression is reordered into a unique *pattern form*, enabling equality tests and fast algebra in the non-commutative operator algebra; expressions can be Taylor-expanded up to a given perturbative order, where the order of every symbol / operator is user-defined.
3. **Multimode wave mixing** — Heisenberg-picture solutions of three- and four-wave mixing, solved order by order in the pump depletion, together with an algebra for the resulting multimode operator expressions.
4. **Exact numerical evolution** — evolution of given Fock or coherent input states at any gain and depletion, with symbolic observables and `FockState` inputs / outputs.
5. **Open systems and collective spins** — steady states from the adjoint Lindbladian (the OPO in $1/N_{\rm th}$), and collective spins written in Schwinger bosons.

All examples on this page were run with SymPy 1.14 from the repository root.

---

## Contents

- [Installation and import](#installation-and-import)
- [Architecture](#architecture)
- [Printing conventions](#printing-conventions)
- [Layer 1 — `cas_qwm.op_pattern`](#layer-1--cas_qwmop_pattern)
  - [`BosonPat`](#bosonpat) · [`BosonNum`](#bosonnum) · [`FermionPat`](#fermionpat) · [`redo_mul`](#redo_mul) · [`NumShift` / `apply_num_shift`](#numshift--apply_num_shift) · [`UidCommutator`](#uidcommutator) · [Utilities](#utilities)
- [Layer 2 — `cas_qwm.pattern_perturb`](#layer-2--cas_qwmpattern_perturb)
  - [`pf`](#pf--pattern_form) · [`PF`](#pf-class) · [`PE`](#pe--perturbative-expander) · [`perturb_rec`](#perturb_rec) · [`FockState`](#fockstate)
- [Layer 3 — `cas_qwm.parametric_multimode`](#layer-3--cas_qwmparametric_multimode)
  - [Shared symbols](#shared-symbols) · [Multimode operators](#multimode-operators) · [`TWMSolver` / `FWMSolver`](#twmsolver--fwmsolver) · [`WMWrapper`](#wmwrapper) · [`WMProcessor`](#wmprocessor) · [Cascaded stages](#cascaded-stages--cascade) · [`dsolve_pm1` / `dsolve_pm2` / `p2s`](#differential-equation-helpers) · [Exact numerical evolution](#exact-numerical-evolution--cas_qwmparametric_multimodenumeric) · [Grouped evaluation](#grouped-evaluation--cas_qwmparametric_multimodegrouped_evaluation) · [High pump depletion](#high-pump-depletion--cas_qwmparametric_multimodehigh_depletion) · [FWM second order](#fwm-second-order-with-weak-field-kerr-terms--cas_qwmparametric_multimodesym_sol_wrappedfwm_sol_2)
- [Two strong inputs — `cas_qwm.twm_dual_stimulated`](#two-strong-inputs--cas_qwmtwm_dual_stimulated)
  - [Method](#method) · [`TWMDualSolver`](#twmdualsolver) · [`exact_fock_apply`](#exact_fock_apply) · [Accuracy](#accuracy) · [Jacobi elliptic functions](#jacobi-elliptic-functions--cas_qwmjacobi) · [`dsolve_lame`](#elliptic-polynomial-algebra--cas_qwmjacobidsolve_lame) · [`elliptic_algebra`](#elliptic-pf-coefficients--cas_qwmjacobielliptic_algebra)
- [OPO steady state — `cas_qwm.opo`](#opo-steady-state--cas_qwmopo)
- [Collective spins — `cas_qwm.schwinger`](#collective-spins--cas_qwmschwinger)
- [Exported names](#exported-names)

---

## Installation and import

`cas_qwm` only depends on SymPy:

```bash
pip install sympy==1.14.0
```

Run Python from the repository root (or add it to `PYTHONPATH`) and import from the package:

```python
import cas_qwm
from cas_qwm import BosonPat, BosonNum, FermionPat, redo_mul, pf, PF, PE, TWMSolver
```

The package uses lazy loading ([PEP 562](https://peps.python.org/pep-0562/)): a submodule is only imported when one of its names is first accessed. Importing `cas_qwm.op_pattern` patches SymPy so that powers of `BosonOp` / `FermionOp` become `BosonPat` / `FermionPat` objects, and so that `Dagger` works on sums / integrals with limits.

## Architecture

The package is organised in three layers; each layer only depends on the ones above it.

| Layer | Module | Content |
|---|---|---|
| $1$ | `cas_qwm.op_pattern` | Single-mode operator patterns (`BosonPat`, `FermionPat`), number operators (`BosonNum`), number shifts and commutators. |
| 2 | `cas_qwm.pattern_perturb` | Pattern-form reordering (`pf`), the `PF` algebra, perturbative expansion (`PE`). |
| 3 | `cas_qwm.parametric_multimode` | The `sym_sol_wrapped` subpackage: multimode operators, wave-mixing processors (`WMProcessor`), solvers (`TWMSolver`, `FWMSolver`) and the `WMWrapper` algebra, re-exported by `parametric_multimode` together with the ODE helpers (`dsolve_pm1`, `dsolve_pm2`, `p2s`); the `numeric` subpackage for the exact numerical evolution of given states; the experimental `high_depletion` subpackage (loaded on first use). |
| – | `cas_qwm.jacobi`, `cas_qwm.twm_dual_stimulated` | The `jacobi` package holds all the elliptic algebra: Jacobi elliptic functions (`jacobi.py`), the elliptic-polynomial ring with its closed-form Lamé solver (`dsolve_lame.py`), and the λ-series of that ring as `PF` coefficients with their `PE` coefficient algebra (`elliptic_algebra.py`). `twm_dual_stimulated` applies it to single-mode three-wave mixing with two strong inputs (`TWMDualSolver`). |
| – | `cas_qwm.opo`, `cas_qwm.schwinger` | Adjoint Lindbladian on normally ordered symbols and the OPO steady state (`AdjointLindblad`, `stationary_moments`, `OPO`); collective spins in Schwinger bosons (`Schwinger`). |

## Printing conventions

| Printed form | Meaning |
|---|---|
| `BP(a; 2, 2)` | Boson pattern $a^2 (a^\dagger)^2$; the exponents alternate between $a$ and $a^\dagger$, starting from the operator shown. |
| `BP(D(a); 2)` | Pattern starting with a creation operator: $(a^\dagger)^2$. `D(·)` stands for `Dagger(·)`. |
| `FP(c; 1, n, 1)` | Fermion pattern $c\,(c^\dagger)^n c$. |
| `N_(a)` | Number operator $\hat N_a = a^\dagger a$ (`BosonNum`). |
| `Σ(...)` | Sum over all mode pairs of a multimode process (`MultimodeCOP`, `MultimodeNum`, `MultimodeNum2`). |
| `PatternForm({...}, npf)` | A `PF` object: table of pattern-form terms and the part `npf` that has no pattern form. |
| `_t`, `χ`, `Δk`, `n_m` | Time, nonlinear coupling, phase mismatch, number of mode pairs. |

---

## Layer 1 — `cas_qwm.op_pattern`

### `BosonPat`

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

### `BosonNum`

```python
BosonNum(mode)
```

Hermitian number operator $\hat N = a^\dagger a$ of the given mode (printed `N_(a)`). It is a subclass of `BosonPat` and supports differentiation with respect to it, which is used by the perturbative expansion.

### `FermionPat`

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

### `redo_mul`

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

### `NumShift` / `apply_num_shift`

```python
NumShift(expr_num, *shift)
apply_num_shift(expr)
```

`NumShift` is an unevaluated object representing the reordering $f(\hat N)\, a^d \to a^d\, g(\hat N)$, i.e. the shift of number operators in `expr_num` by the exponents in `shift` (dicts `{op: d}` or pairs `(op, d)`). Its `doit()` performs the shift; `apply_num_shift(expr)` evaluates all `NumShift` objects in an expression. Keeping the shift unevaluated allows caching during pattern-form processing.

### `UidCommutator`

```python
UidCommutator(A, B)
```

*Unidentified* commutator between fermion patterns whose exponents are not fully known: depending on the parities of the exponents, it is either a commutator or an anticommutator. `doit()` evaluates it when possible.

### Utilities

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

---

## Layer 2 — `cas_qwm.pattern_perturb`

### `pf` — pattern form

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

### `PF` class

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

### `PE` — perturbative expander

```python
PE(assumptions)
```

Expands expressions perturbatively, given the order of each symbol or operator in the `assumptions` dict:

| Order | Meaning |
|---|---|
| `0` | $\sim 1$ (default for anything not listed) |
| `1` | $\ll 1$, adds one perturbative order |
| `-1` | $\gg 1$, removes one perturbative order |
| `oo` | exactly zero |

Non-integer orders (e.g. `-1/2`) are allowed. Functions are expanded as multivariate Taylor series, taking operator ordering into account.

| Method | Description |
|---|---|
| `expand_expr(expr, n)` | Generator of `(term, order)` pairs up to order `n` (kept per `(expr, n)` until the orders change). |
| `leading_order(expr)` | `(leading_term, order)`. |
| `expand_pf(pf, n, with_order=False)` | Expansion of a `PF` object up to order `n`. |
| `lo_pf(pf)` | Leading-order part of a `PF` and its order. |
| `lo_order_pf(pf)` | Leading order of a `PF` only (`oo` if it vanishes), without expanding it. |
| `cohr_avr(expr, cohr_dict, n)` / `cohr_pf(pf, cohr_dict, n)` | Expectation value under coherent states `{mode: alpha}`, expanded up to order `n`. |
| `loss_avr(expr, eta_dict, n)` / `loss_pf(pf, eta_dict, n)` | Loss on the modes of `eta_dict` (`{mode: η}`, transmissions of order 0): each mode mixed with a vacuum mode at a beam splitter, $a \to \sqrt\eta\,a + \sqrt{1-\eta}\,v$, and the vacuum modes traced out, up to order `n`. `loss_pf` returns a `PF` in the same operators: a pattern $a^e$ or $a^{\dagger e}$ gains $\eta^{e/2}$, and a function $f(\hat N)$ becomes its average over $M \sim \text{Binomial}(\hat N, \eta)$ (`loss_avr` yields the `(term, order)` pairs of a number-operator expression). The average is exact for polynomials in $\hat N$; other functions need a mode of negative order and are expanded in $1/\hat N$. Non-pattern-form terms (`npf`) of a lossy mode are not supported. |
| `update(orders, clear=False)` | Add / change orders of symbols or modes (an order of 0 removes the entry); `clear=True` first drops all previous orders. Registered types are kept. |
| `assumptions` | Plain `dict` of orders. Its keys and values are sympified (by `PE(assumptions)` and `update`), so store the entries as SymPy objects, e.g. `Symbol('a_1')` for a mode, or strings SymPy converts to them (`'a_1'`); attributes of other objects are not supported. `update` also accepts boson operators / patterns: their mode gets the order per unit of total exponent. |
| `register(type, category, ...)` | Teach the expander the order rule of a new expression type (`'c'` constant, `'s'` symbol, `'p'` pattern). |
| `register_algebra(alg, cancel=False)` | Hand the expressions recognized by a coefficient algebra over to it (see below); `cancel=True` removes it. The algebras are kept in a set. |
| `handle_order_limits(handle, n_args=1)` | Analyse the order constraints of a function handle. |
| `copy(cache=False)` | Copy of the expander. |

```python
>>> from cas_qwm import PE
>>> x, y = symbols('x y')
>>> pe = PE({x: 1})
>>> tuple(pe.expand_expr(sin(x + y), 2))
((sin(y), 0), (x*cos(y), 1), (-x**2*sin(y)/2, 2))
>>> pe.leading_order(x**2*sin(y) + x**3)
(x**2*sin(y), 2)
```

**Coefficient algebras.** Some coefficients are better expanded in their own canonical representation than as SymPy expressions. A registered algebra provides `match(expr) -> bool`, `leading_order(expr) -> (term, order)` and `expand(expr, n) -> iterable of (term, order)`. `leading_order`, `expand_expr` and therefore `lo_pf` / `expand_pf` hand every matching expression to it. The orders stay entirely in the expansion step: `NumShift` and the `PF` products shift the number operators exactly, and the algebra expands the shifted coefficients when `PE` truncates them. `EllipticAlgebra` (`cas_qwm.jacobi.elliptic_algebra`) is such an algebra; `TWMDualSolver` uses it for its elliptic coefficients.

### `perturb_rec`

```python
perturb_rec(_comm=None, _is_comm=None, _is_num=None, _add=Add, _mul=None, _pow=None)
```

Decorator factory unifying multivariable perturbative recursion and Taylor expansion for non-commutative arguments. It implements a branch-and-bound search over perturbation orders, builds the symmetrised operator permutations of each Taylor term, and caches derivatives. The keyword arguments customise commutation tests (`_comm`, `_is_comm`), scalar detection (`_is_num`) and the arithmetic used to assemble terms (`_add`, `_mul`, `_pow`), so that the same machinery works for `Expr`, `PF` and `WMWrapper` objects. It is used internally by `PE` and `WMProcessor.expand_func_d`.

### `FockState`

```python
FockState(bs, fs, *states, ket=True, strict=True)
```

A superposition of Fock basis states of the boson modes `bs` and fermion modes `fs` (operators or names), stored as `{(n_b1, ..., n_f1, ...): coefficient}` with the modes sorted by name, like the `PF` keys. `states` are `(basis, coefficient)` pairs or `{basis: coefficient}` dicts; a shorter basis is padded with zeros. With `strict=True`, occupation numbers must be non-negative integers (at most 1 for fermions); symbolic ones are accepted unless they are known to be invalid. Fermion basis states are ordered as $(c_1^\dagger)^{n_1} (c_2^\dagger)^{n_2} \cdots |0\rangle$, which fixes the signs of fermion operators.

| Member | Description |
|---|---|
| `operate(operator)` | Apply an operator (`Expr` or `PF`) to the state; a bra is operated from the right, $\langle\psi\rvert  O = (O^\dagger \lvert \psi\rangle)^\dagger$. The state must contain every mode of the operator. |
| `inner_prod(other)` | Inner product of a bra and a ket; if both are kets (or bras), `other` is flipped first. |
| `adjoint()` | The bra of a ket and vice versa. |
| `update(*states)` | Add `(basis, coefficient)` pairs or dicts, or one basis and its coefficient. |
| `amplitude`, `normalize(renew=False)` | The norm, and the normalised state (a new one, or this one with `renew=True`). |
| `boson_modes`, `fermion_modes`, `modes`, `nm`, `state_dict`, `ket` | Raw data. |

A state is displayed with its modes and one basis state per line (fermion occupations after `;`); numerical amplitudes are shown to 6 digits, largest first, and only the first 20 terms.

```python
>>> psi = FockState([a], [], {(2,): 1, (0,): 1}).normalize()
>>> psi
FockState(a):
    sqrt(2)/2 |2>
  + sqrt(2)/2 |0>
>>> psi.operate(Dagger(a)*a).state_dict
{(2,): sqrt(2)}
>>> psi.inner_prod(psi.operate(Dagger(a)*a))     # <N> = 1
1
```

---

## Layer 3 — `cas_qwm.parametric_multimode`

This layer applies the framework to multimode parametric wave mixing. Mode 0 is the pump (high frequency); modes 1 and 2 are signal and idler. Every weak field is multimode, with all mode pairs sharing the same nonlinear coupling $\chi$ and phase mismatch $\Delta k$. In three-wave mixing, the Heisenberg equations are

$$\dot a_0 = -i\chi\, a_1 a_2\, e^{-i\Delta k t},\qquad
\dot a_1 = -i\chi\, a_0 a_2^\dagger\, e^{i\Delta k t},\qquad
\dot a_2 = -i\chi\, a_1^\dagger a_0\, e^{i\Delta k t}.$$

In down-conversion (`dc=True`) the strong driving field is $a_0$; in frequency conversion / state transfer (`dc=False`) it is $a_2$.

### Shared symbols

| Name | Value |
|---|---|
| `a_p`, `a_s`, `a_i` | `BosonOp('a_0')`, `BosonOp('a_1')`, `BosonOp('a_2')` |
| `t_` | time, `Dummy('t', dummy_index=1, real=True)` (the same in every process) |
| `nlc` | nonlinear coupling $\chi$ (real, non-negative) |
| `pm` | phase mismatch $\Delta k$ (real) |
| `nm` | number of mode pairs $n_m$ |
| `alpha_0`, `alpha_2` | coherent amplitudes of the strong driving field (down-conversion and four-wave mixing: $a_0$; state transfer: $a_2$) |
| `beta_0`, `beta_1`, `beta_2`, `betas` | coherent amplitudes of a seeded weak mode, `betas[j]` = `beta_j` |
| `gain`, `g_hat` | scalar parametric gain $g$ (real; also the integration variable of the g-domain solutions) and the gain operator $\hat g$ (non-commutative) used by the gain display |

### Multimode operators

```python
MultimodeCOP(name1, name2, parity=0, annih1=1)
MultimodeNum(name, displacement=0)
MultimodeNum2(name1, name2, parity=0)
```

| Class | Represents |
|---|---|
| `MultimodeCOP` | Multimode canonical operator $\sum_\text{modes} a_1^{(\dagger)} a_2^{(\dagger)}$; `parity` says whether the two operators differ in being annihilation / creation, `annih1` whether the left one is an annihilation operator. `swap_exps(exp1, exp2, ...)` yields the reordering of $[C^{e_1}, (C^\dagger)^{e_2}]$. |
| `MultimodeNum` | $\sum_\text{modes} (\hat N + d)$ with a shift `displacement` $d$ per mode. |
| `MultimodeNum2` | The commutator of a `MultimodeCOP` with its adjoint, e.g. $\sum_\text{modes}(1 + \hat N_1 + \hat N_2)$ for `parity=0`. |

```python
>>> from cas_qwm import MultimodeCOP, MultimodeNum, MultimodeNum2
>>> MultimodeCOP('a_1', 'a_2')
Σ(a_1*a_2)
>>> MultimodeCOP('a_1', 'a_2', 1)
Σ(a_1*D(a_2))
>>> MultimodeNum('a_1')
Σ(N_(a_1))
>>> MultimodeNum2('a_1', 'a_2')
Σ(1 + N_(a_1) + N_(a_2))
```

### `TWMSolver` / `FWMSolver`

```python
TWMSolver(dc=True, mismatch=False)
FWMSolver()
```

Solvers of the Heisenberg equations, order by order in the depletion of the strong driving field.

- **`TWMSolver`** — three-wave mixing. `dc=True`: down-conversion $a_0 \to a_1 + a_2$ driven by a strong pump $a_0$; `dc=False`: frequency conversion / state transfer $a_0 \leftrightarrow a_1$ driven by a strong idler $a_2$. `mismatch=True` keeps the phase mismatch $\Delta k$ as a symbol (otherwise $\Delta k = 0$).
- **`FWMSolver`** — four-wave mixing $2a_0 \to a_1 + a_2$ with a strong degenerate pump $a_0$, including self- and cross-phase modulation, with a symbolic $\Delta k$ ($\Delta k = 2\chi\hat N_0$ compensates the self-phase modulation).

The strong field is of order $-1$, the weak fields of order $0$, and $\chi$ of order $1$ (TWM) or $2$ (FWM), so the parametric gain is of order $0$: order $0$ is the undepleted-pump solution, order $1$ adds the first depletion correction.

| Member | Description |
|---|---|
| `get_sol(order)` | `(a_0(t), a_1(t), a_2(t))` as `WMWrapper`s accurate up to `order` (solved on demand and cached, so a high order takes a while the first time). FWM provides orders $-1$ to $1$; a higher order gives the order-$1$ solution. |
| `sol_expr(mode, order)` | The SymPy expression of mode `0`, `1` or `2`, with its phase factors (mismatch; for FWM the self-phase modulation of the pump, which `get_sol` leaves out). |
| `evolved_ops(order)` | `FWMSolver` only: `get_sol(order)` with the self-phase modulation of `sol_expr` (from order 0 on). |
| `hamiltonian` | The Hamiltonian as a `WMWrapper` (see `WMWrapper.bch`): $\chi(d^\dagger A + d A^\dagger) + \tfrac{\Delta k}{2}\sum(1 + \hat N_1 + \hat N_2)$ for TWM ($d$ the driving field, $A = \sum a_1 a_2$ or $\sum a_0 a_1^\dagger$); for FWM $\chi\left[\tfrac12 \hat N_0(\hat N_0 + 1) + 2\hat N_0\sum(1 + \hat N_1 + \hat N_2) + a_0^{\dagger 2} A + a_0^2 A^\dagger\right] - \tfrac{\Delta k}{2}\sum(1 + \hat N_1 + \hat N_2)$. |
| `processor` | The underlying `WMProcessor`; `processor.init_ops` holds the input operators at $t = 0$. |

```python
>>> from cas_qwm import TWMSolver, FWMSolver
>>> s = TWMSolver(dc=True)
>>> s.sol_expr(1, 0)        # signal at order 0 (undepleted pump)
cosh(_t*χ*sqrt(N_(a_0)))*a_1 - I*a_0*N_(a_0)**(-1/2)*sinh(_t*χ*sqrt(N_(a_0)))*Dagger(a_2)

>>> s.sol_expr(0, 1)        # pump up to the first depletion correction
a_0*(1 + Σ(1 + N_(a_1) + N_(a_2))*N_(a_0)**(-1)/4 - Σ(1 + N_(a_1) + N_(a_2))*N_(a_0)**(-1)*cosh(2*_t*χ*sqrt(N_(a_0)))/4) + Σ(D(a_1)*D(a_2))*BP(a_0; 2)*(-_t*I*χ*N_(a_0)**(-1)/2 + I*N_(a_0)**(-3/2)*sinh(2*_t*χ*sqrt(N_(a_0)))/4) + Σ(a_1*a_2)*(-_t*I*χ/2 - I*N_(a_0)**(-1/2)*sinh(2*_t*χ*sqrt(N_(a_0)))/4)

>>> FWMSolver().sol_expr(1, 0)
exp(-_t*I*χ*N_(a_0))*(-2*I*χ*BP(a_0; 2)*(Δk*(-Δk + 4*χ*N_(a_0)))**(-1/2)*sinh(_t*sqrt(Δk*(-Δk + 4*χ*N_(a_0)))/2)*Dagger(a_2) + (I*(Δk - 2*χ*N_(a_0))*(Δk*(-Δk + 4*χ*N_(a_0)))**(-1/2)*sinh(_t*sqrt(Δk*(-Δk + 4*χ*N_(a_0)))/2) + cosh(_t*sqrt(Δk*(-Δk + 4*χ*N_(a_0)))/2))*a_1)
```

Module-level instances: `twm_processors` (`(WMProcessor(False), WMProcessor(True))`, indexed by `dc`) and `fwm_processor` (`WMProcessor(True, nlc_order=2)`).

### `WMWrapper`

```python
WMWrapper(processor, dict_repr=None, b_left=None, order=S.Infinity, truncate=True)
WMWrapper.from_val(val, processor)
```

Container of multimode wave-mixing expressions: the solver outputs are `WMWrapper`s, and further expressions are built from them and from the input operators `processor.init_ops` with the operations below.

Each wrapper records the order up to which it is accurate (`order`; $+\infty$ for an exact expression). A product of factors with leading orders $l_1, l_2$ and accuracy orders $o_1, o_2$ is accurate to $l_1 + l_2 + \min(o_1 - l_1,\, o_2 - l_2)$, a sum to the lowest order of its terms; terms beyond that order are dropped automatically.

| Member | Description |
|---|---|
| `@` | **Multimode product**: paired weak-field operators are summed over all modes, e.g. `dag(a_1) @ a_1` → $\sum_\text{modes}\hat N_1$. |
| `*` | **Single-mode product**: paired weak-field operators belong to the same mode, e.g. $a_1^\dagger a_1 \to \hat N_1$. |
| `+`, `-`, `/` by scalars, `**` | Usual algebra. |
| `adjoint()` | Hermitian adjoint. |
| `expr` | Conversion to a SymPy expression. |
| `order`, `lo` | Accuracy order ($+\infty$ if exact) and leading order ($+\infty$ if zero). |
| `with_order(order, truncate=True)` | Copy with another accuracy order, truncated there when the order is lowered. |
| `expand(order, with_order=False)` | Truncate / expand to a perturbative order; with `with_order=True`, yields `(term, order)` pairs. |
| `eval_vacuum(vac_modes)` | (Partial) expectation value with the given weak modes (`'a_1'`, `'a_2'`, …) in vacuum. |
| `eval_coherent(order=0)` | Expectation value with the driving field in a coherent state $\lvert \alpha\rangle$ (`alpha_0` or `alpha_2`). |
| `seeded_separate(mode=1, vac_c=True, observed=False)` | (Partial) expectation value with one separate weak mode in the coherent state $\lvert \beta_j\rangle$ (the global symbol `beta_j`, $j$ the mode index). `mode`: the seeded mode (down-conversion: `1` the signal, `0` a degenerate mode; state transfer: `1` the signal, `0` the pump; FWM: the signal). `vac_c`: its partner in vacuum, otherwise in its own coherent state. `observed=True`: the single-mode operators of the expression are the seeded mode. The rest of each multimode sum keeps $n_m$ modes. |
| `assert_mode_number(n=1, degenerate=False, mismatch=None, partially=False, observed=True)` | Replaces the multimode sums by $n$ explicit mode pairs ($n_m = n$), e.g. $\sum a_1 a_2 \to \sum_{k=1}^n a_{1,k} a_{2,k}$. Names: for $n = 1$ the modes keep the names `a_1`, `a_2`; otherwise they are `a_1_k`, `a_2_k` ($k = 1, \dots, n$), and the single-mode operators of the expression become those of $k = 1$; $n = 0$ leaves no mode in the sums. `degenerate=True` (down-conversion): one of the $n$ modes is a degenerate mode `a_1` (signal = idler), which is then the single-mode one, and the others are `a_1_k`, `a_2_k` ($k = 1, \dots, n - 1$). `mismatch` $= (\Delta k_1, \Delta k_2, \dots)$: a phase mismatch per non-degenerate pair (a degenerate mode keeps $\Delta k$). **With `TWMSolver(mismatch=True)`, `mismatch` only applies to the solutions up to order $1$ and to expressions linear in their sums** (it raises an error otherwise). Take single-mode products (`*`) after the conversion. `partially=True` keeps the sums over the other modes ($n_m$ of them) and names the explicit modes `a_1_k`, `a_2_k` ($k = 1, \dots, n$) for every $n$, a degenerate one `a_1_0`; the single-mode operators of the expression become the first explicit mode (the degenerate one if any); with `observed=False` they keep the names `a_1`, `a_2` as one of the $n_m$ remaining modes. |
| `eval_state(fock=None, seeds=None)` | Expectation value over the explicit modes of `assert_mode_number(n, partially=True)`: `fock` is a normalised `FockState` of some of them (any superposition or entangled state), `seeds` $=$ `{mode: β}` puts others in coherent states, and the rest are in vacuum. The other modes stay in the sums (e.g. for `eval_vacuum`). A degenerate mode can only be observed through products taken after the conversion. |
| `diff(*symbols, gc=None)` | Derivative (w.r.t. time or gain). |
| `apply(f, on_npf=False)` | Apply `f` to every number-operator coefficient. |
| `h.bch(a, n)` | Term $\frac{(it)^n}{n!}[h,[h,\dots[h,a]]]$ of the series $e^{iht} a e^{-iht}$, `h` being a Hamiltonian such as `solver.hamiltonian`; the series is in powers of $t$ (truncate a term in orders with `expand(order)`). |
| `h.bch_sum(a, n)` | Sum of the BCH terms up to $n$. |

```python
>>> s = TWMSolver(dc=True)
>>> a0, a1, a2 = s.get_sol(0)
>>> n1 = a1.adjoint() @ a1                     # total signal photon number at time t
>>> n1.eval_vacuum(['a_1', 'a_2']).expr        # signal and idler in vacuum
n_m*N_(a_0)*sinh(_t*χ*sqrt(N_(a_0)))*N_(a_0)**(-1)*sinh(_t*χ*sqrt(N_(a_0)))

>>> a0, a1, a2 = s.get_sol(1)
>>> n0 = (a0.adjoint() @ a0).eval_vacuum(['a_1', 'a_2'])
>>> n0.eval_coherent(1).expr                   # pump photon number, coherent pump, order 1
-n_m*cosh(2*_t*χ*Abs(alpha_0))/2 + n_m/2 + Abs(alpha_0)**2
```

The last result is the pump depletion $\langle \hat N_0(t)\rangle = |\alpha_0|^2 - n_m \sinh^2(\chi t |\alpha_0|)$.

Two explicit pairs in an entangled state, with the other $n_m$ pairs in vacuum:

```python
>>> from sympy import sqrt
>>> from cas_qwm import FockState
>>> a0, a1, a2 = s.get_sol(0)
>>> u = a1.assert_mode_number(2, partially=True)           # a_1(t) of the first explicit pair
>>> psi = FockState(['a_1_1', 'a_1_2', 'a_2_1', 'a_2_2'], [], {(1, 0, 0, 1): 1/sqrt(2), (0, 1, 1, 0): 1/sqrt(2)})
>>> psi
FockState(a_1_1, a_1_2, a_2_1, a_2_2):
    sqrt(2)/2 |1, 0, 0, 1>
  + sqrt(2)/2 |0, 1, 1, 0>
>>> (u.adjoint() * u).eval_state(fock=psi).eval_vacuum(['a_1', 'a_2']).expr
3*sinh(_t*χ*sqrt(N_(a_0)))**2/2 + cosh(_t*χ*sqrt(N_(a_0)))**2/2
```

`seeded_separate` is the case $n = 1$ with coherent `seeds`.

The same evolution as a series in $t$, from the solver's Hamiltonian:

```python
>>> h = s.hamiltonian
>>> h.bch('a_1', 1).expr
-_t*I*χ*a_0*Dagger(a_2)
>>> h.bch_sum('a_1', 2).expr
(-_t**2*χ**2*Σ(a_1*a_2)/2 - _t*I*χ*a_0)*Dagger(a_2) + (_t**2*χ**2/2 + _t**2*χ**2*N_(a_0)/2 + 1)*a_1
```

### `WMProcessor`

```python
WMProcessor(dc=True, nlc_order=1)
```

Base processor shared by the solvers and wrappers of one process: it stores the mode structure, the perturbative expander (`pe`), and the low-level dict algebra. The strong driving field is of order $-1$ and the weak fields of order $0$; `nlc_order` is the order of $\chi$ ($1$ for three-wave mixing, $2$ for four-wave mixing).

| Member | Description |
|---|---|
| `init_ops` | Input-operator wrappers at $t = 0$: `'a_0'`, `'a_1'`, `'a_2'` (and aliases `'a_p'`, `'a_s'`, `'a_i'`), the multimode canonical operator `'A'` and the multimode number operator `'N_t'`. |
| `pe` | The processor's `PE`; orders set by `pe.update` persist. Inside a `pe_scope`, a copy of it for that scope. |
| `func_order` | Truncation order of functions / non-integer powers of inexact `WMWrapper` expressions (default `1`; per `pe_scope` inside one). |
| `expand_func_d(func, order, *ds, with_order=False)` | Perturbative expansion of `func(*ds)` with `WMWrapper` arguments (without arguments, of the constant `func()` by `PE.expand_expr`), accurate to $\min(\text{order},\ l_f + \min_j(o_j - l_j))$ with $l_f$ the leading order of `func` and $o_j, l_j$ the accuracy and leading orders of the inexact arguments. |
| `expand_subs(expr, subs, order)` | Perturbative expansion, up to `order`, of a commutative expression (e.g. a function of number operators) with the objects that are keys of `subs` (number operators, multimode number operators, symbols) replaced by `WMWrapper`-convertible values; returns a `WMWrapper`. A value whose leading part is a scalar / number-operator expression may enter any function (expanded by `expand_func_d`); the other values must enter polynomially. |
| `p2s(expr, xs=(t_,), simp=None)` | Product-to-sum transformation of hyperbolic (dc) or trigonometric (fc) functions of time, grouping terms by time dependence. |
| `d_add(*ws)` | Sum of several wrappers, accurate to the lowest order of its terms (vanishing terms included). |
| `d_mul(d0, d1, d2, mid=None, sc=False, order=S.Infinity)` | Accumulates the products of two `{tuple: PF}` dicts (with an optional middle operator `mid`) into `d0`; with a finite `order`, pairs whose leading orders already exceed it are skipped and every product is truncated there. |
| `bd_swap`, `bp_swap`, `bt_swap`, `tp_swap`, `tcp_swap` | Commutation of single-mode operators, `PF` objects and multimode exponent tuples. |

`pe_scope(state=None)` is a context manager: inside it, every `WMProcessor` uses its own copy of `pe` (made on first use, without caches) and its own `func_order`, so that orders set inside do not outlive the block. The yielded `dict` can be passed back as `state` to resume the scope. The web backend runs each request in a new scope.

```python
>>> with pe_scope():
...     p.pe.update({g: 1})        # only inside the block
>>> g in p.pe.assumptions
False
```

```python
>>> from sympy import sqrt
>>> from cas_qwm import WMWrapper, BosonNum
>>> p = s.processor
>>> w = WMWrapper.from_val(BosonNum('a_0'), p)
>>> p.expand_func_d(sqrt, 1, w + 1).expr       # sqrt(N_0 + 1) up to order 1
N_(a_0)**(-1/2)/2 + sqrt(N_(a_0))
```

The module-level function `vac_pf(p, vac_mode)` evaluates the vacuum projection of a `PF` for one or several modes:

```python
>>> from cas_qwm import vac_pf, pf, BosonNum
>>> vac_pf(pf((BosonNum('a_1') + 1)**2, as_dict=None), 'a_1').expr()
1
```

### Cascaded stages — `cascade`

```python
from cas_qwm.parametric_multimode import cascade
cascade(w, sol, order, t=None, cache=None)
```

Evolves the `WMWrapper` `w` of a stage through a preceding stage: every input-operator object of `w` (the single-mode operators $a_0, a_1, a_2$ and the number operators of the coefficients, the multimode canonical and number operators) is replaced by its evolved counterpart at the end of the preceding stage. Returns a `WMWrapper` in the input operators of the preceding stage, accurate up to the absolute order `order`.

| Argument | Description |
|---|---|
| `sol` | The preceding stage: a `TWMSolver` (its `get_sol`) or `FWMSolver` (its `evolved_ops`) of the processor of `w`, or a callable taking a solution order and returning the evolved annihilation operators `(a_0, a_1, a_2)` as `WMWrapper`s accurate to it (e.g. a solution with phase factors). |
| `t` | Duration of the preceding stage: replaces `t_` in its evolved operators (default `t_`, the duration of the stage of `w`). |
| `cache` | `dict` kept by the caller to reuse the evolved operators and their products across calls with the same `sol`. |

`TWMDualSolver` stages are not supported.

```python
>>> from sympy import Symbol
>>> s = TWMSolver(dc=True)
>>> a1 = s.get_sol(0)[1]
>>> cascade(a1, s, 0, t=Symbol('t_2', positive=True)).expr      # a stage of t_2, then of t: a_1(t + t_2)
(cosh(_t*χ*sqrt(N_(a_0)))*cosh(t_2*χ*sqrt(N_(a_0))) + sqrt(N_(a_0))*sinh(_t*χ*sqrt(N_(a_0)))*sinh(t_2*χ*sqrt(N_(a_0)))*N_(a_0)**(-1/2))*a_1 + a_0*(-I*cosh(_t*χ*sqrt(N_(a_0)))*N_(a_0)**(-1/2)*sinh(t_2*χ*sqrt(N_(a_0))) - I*N_(a_0)**(-1/2)*sinh(_t*χ*sqrt(N_(a_0)))*cosh(t_2*χ*sqrt(N_(a_0))))*Dagger(a_2)
```

A loss between the stages can be applied to `w` before, by `PE.loss_pf` on its pattern forms (see the [readme example](readme.md#example--loss-between-the-cascaded-stages)).

### Differential-equation helpers

```python
p2s(expr, x, h=True, subs=None)
dsolve_pm1(rhs, x, h=True, f0=0, subs=None)
dsolve_pm2(rhs, x, h=True, f0=0, df0=0, subs=None)
```

Closed-form solvers for the linear ODEs that appear in the order-by-order solution, with sources of the form $\sum x^{\text{deg}}\, F(n_k x)$, $F \in \{\cos, \sin, \cosh, \sinh\}$. The flag `h` selects hyperbolic (`True`) or trigonometric (`False`) functions.

| Function | Solves |
|---|---|
| `p2s` | Product-to-sum rewriting of the (hyperbolic) trigonometric functions of `x`. |
| `dsolve_pm1` | $f'(x) = \text{rhs}$, $f(0) = f_0$. |
| `dsolve_pm2` | $f''(x) \mp f(x) = \text{rhs}$ (`−` for `h=True`, `+` for `h=False`), $f(0) = f_0$, $f'(0) = f'_0$. |

```python
>>> from cas_qwm import p2s, dsolve_pm1, dsolve_pm2
>>> from sympy import symbols, sinh, cosh
>>> x = symbols('x')
>>> p2s(sinh(x)*cosh(x), x)
sinh(2*x)/2
>>> dsolve_pm1(x*cosh(2*x), x)
x*sinh(2*x)/2 - cosh(2*x)/4 + 1/4
>>> dsolve_pm2(sinh(2*x), x, True, 0, 0)       # f'' - f = sinh(2x), f(0) = f'(0) = 0
-2*sinh(x)/3 + sinh(2*x)/3
```

### Exact numerical evolution — `cas_qwm.parametric_multimode.numeric`

Numerical evolution of given input states under the down-conversion Hamiltonian of `TWMSolver` or the Hamiltonian of `FWMSolver`, exact at any gain and depletion. The drive is in a Fock state $|N\rangle$ or a coherent state $|\alpha\rangle$; the weak modes are in Fock states, superpositions or coherent states. The results are expectation values of symbolic operators, photon-number distributions and evolved `FockState`s. It needs NumPy and SciPy; the names below are also exported by `cas_qwm`.

**Weak modes.** They are given as a list of *chains*:

| Chain | Weak modes |
|---|---|
| `pair(n1=0, n2=0, mismatch=0)` | One signal / idler pair with its own input $\lvert n_1, n_2\rangle$ and phase mismatch $\Delta k$. |
| `degenerate(n=0, mismatch=0)` | One degenerate mode (signal = idler) with its input $\lvert n\rangle$. |
| `collective(n_modes, mismatch=0)` | `n_modes` pairs in vacuum with a common $\Delta k$, evaluated together (any number of modes at the cost of one). |

**Names.** `Layout(processor, chains, observed=True)` names the modes of the explicit chains as `assert_mode_number(n, partially=True, observed)` does: the pairs `a_1_k`, `a_2_k` ($k = 1, 2, \dots$ in their order), a degenerate mode `a_1_0`. The single-mode operators `a_1`, `a_2` of the processor are the degenerate mode, or else the first pair; with `observed=False` they are the first pair itself, which keeps the names `a_1`, `a_2`. In an expression in multimode notation the sums $\sum$ run over all chains; after `assert_mode_number(n, partially=True, observed)` ($n$ the number of numbered explicit chains) they run over the collective chains, plus the pair `a_1`, `a_2` with `observed=False`, and $n_m$ is their number of modes.

**Input.** `initial_state(layout, fock=None, seeds=None)` gives the input arguments of `Evolution`: `fock` is a `FockState` of the drive `a_0` and the explicit modes (default: their vacuum), `seeds` puts explicit modes in coherent states, e.g. `{'a_1_1': 2.0}`. Drive photons given in `fock` add to the drive of the evaluation.

**Evolution.**

```python
Evolution(chains, nlc, t, process='twm', **initial_state(layout, fock, seeds))
```

`nlc` is $\chi$, `t` the time or an array of times (the results then have a leading time axis), `process` `'twm'` or `'fwm'`. The operators are those of `TWMSolver.get_sol` and `FWMSolver.sol_expr`. `workers` sets the number of processes for large evaluations (default: half the logical CPUs, at low priority; `1`: none); scripts need no `if __name__ == '__main__'` guard.

| Output | Description |
|---|---|
| `.expect(op, N=0, alpha=None)` | $\langle \text{op}\rangle(t)$ with the drive in $\lvert N\rangle$ or $\lvert \alpha\rangle$. `op = observable(w, layout)` converts a `WMWrapper` `w` built from `processor.init_ops` (multimode products `@`, single-mode products `*`). |
| `.distribution(chain=None, N=0, alpha=None, single=False)` | Probabilities of $0, 1, 2, \dots$ signal photons of a chain (of pairs in all chains if `None`); `single=True`: of one mode of a collective chain. |
| `to_fock(evolution, layout, N=0, time=0)` | The evolved state as a `FockState` of the drive and the explicit modes (without collective chains or strong coherent seeds). |
| `.edge_weight(N=0)` | An estimate of the numerical error (normally below $10^{-12}$). |

Operators can also be built directly from `K_plus(c)`, `K_minus(c)`, `K_0(c)`, `N_1(c)`, `N_2(c)`, `a_1(c)`, `a_2(c)` of chain `c` and `a_0`, `a_0_dag`, `N_0`. The remaining arguments of `Evolution` (`method`, `cutoff`, `tol`, `seed_nodes`, `max_dim`, `rtol`) and `nodes` of `expect` are numerical settings chosen automatically; they are described in the docstrings.

```python
>>> from cas_qwm import TWMSolver, FockState
>>> from cas_qwm.parametric_multimode.numeric import *
>>> p = TWMSolver().processor
>>> ops = p.init_ops
>>> chains = [pair(mismatch=0.2), collective(20, mismatch=0.2)]
>>> lay = Layout(p, chains)                    # a_1_1, a_2_1 (= a_1, a_2): the pair; Σ: the pair + 20 modes
>>> E = Evolution(chains, nlc=1e-3, t=15, **initial_state(lay, seeds={'a_1_1': 1.0}))
>>> E.expect(observable(ops['a_1'], lay), alpha=100)           # <a_1(t)>, g = 1.5
(0.998083...-1.498262...j)
>>> E.expect(observable(ops['a_1'].adjoint() @ ops['a_1'], lay), alpha=100)   # <Σ N_1(t)>
(50.304252...+0j)
>>> E.distribution(1, alpha=100, single=True)[:3]              # one unseeded mode
array([0.308502..., 0.213338..., 0.147527...])

>>> lay = Layout(p, [pair()])
>>> psi = FockState(['a_0', 'a_1_1', 'a_2_1'], [], {(100, 1, 0): 1})
>>> E = Evolution([pair()], nlc=0.02, t=1, **initial_state(lay, psi))
>>> to_fock(E, lay)
FockState(a_0, a_1_1, a_2_1):
    0.961036 |100, 1, 0>
  - 0.268359j |99, 2, 1>
  - 0.064584 |98, 3, 2>
  + 0.0145827j |97, 4, 3>
  ...
```

### Grouped evaluation — `cas_qwm.parametric_multimode.grouped_evaluation`

Values of a SymPy expression over sequences of parameter values, in arrays ready for plotting (e.g. by matplotlib); it needs only NumPy and SymPy. The names are imported from this module (not exported by `cas_qwm`).

| Function | Result |
|---|---|
| `curves(expr, x, assign, groups=(), fixed=None)` | `Curves`: the values at the points of the coordinate sequence `x`. `assign` gives the values of symbols at the points (`{symbol: sequence of len(x)}`), `groups` the grouping parameters `[(symbol, values), ...]` (one curve for each combination), `fixed` the other symbols `{symbol: value}`. |
| `surface(expr, u, v, assign, fixed=None, polar=False)` | `Surface`: the values on the grid of the coordinate sequences `u`, `v` (`polar`: radius and angle). `assign` gives symbols in terms of the coordinates `U`, `V`, e.g. `{a: U, b: V}` or `{z: U + I*V}`. |

| Attribute / method | Description |
|---|---|
| `Curves.x`, `.values`, `.groups` | Coordinates, values of shape (sizes of the groups..., `len(x)`), and `[(symbol, values), ...]`. |
| `Surface.u`, `.v`, `.values`, `.function`, `.polar` | Coordinates, values of shape (`len(v)`, `len(u)`), the expression in `U`, `V`. |
| `Surface.X`, `.Y` | Grid of the points in the plane (polar: $u\cos v$, $u\sin v$), e.g. for `plot_surface(X, Y, values.real)`. |
| `Surface.section(start, end, n=400)` | `Curves` on the straight line from `start` $=(u, v)$ to `end`; x: $u$ (or $v$ on a line of constant $u$). |
| `Surface.section(angle=θ, n=400)` | `Curves` of a polar surface on the line through the origin at angle $\theta$; x: the radius, negative for the angle $\theta + \pi$. |
| `.to_dict(digits=None)`, `.from_dict(d)` | JSON-compatible dict (complex arrays as `re`, `im`, `shape`; the function of a surface as `srepr`); `Surface.to_dict(values=False)` leaves out the values. `Surface.from_dict(d, function)` takes the expression of `d['function']` read by the caller (e.g. `sympify` for trusted text). |

```python
>>> import numpy as np
>>> from sympy import symbols, Symbol, sinh, exp, I
>>> from cas_qwm.parametric_multimode.grouped_evaluation import U, V, curves, surface
>>> t, n = symbols('t n', real=True); z = Symbol('z')
>>> c = curves(n * sinh(t)**2, np.linspace(0, 2, 5), {t: np.linspace(0, 2, 5)}, [(n, [1, 2])])
>>> c.values.shape
(2, 5)
>>> s = surface(abs(z)**2 * sinh(t)**2, np.linspace(0, 2, 30), np.linspace(0, 2*np.pi, 60),
...             {z: U * exp(I*V)}, {t: 1}, polar=True)
>>> s.section(angle=0.5, n=5).x
array([-2., -1.,  0.,  1.,  2.])
```

---

### High pump depletion — `cas_qwm.parametric_multimode.high_depletion`

Experimental, not developed further: down-conversion with $\Delta k = 0$ of a drive with a given initial photon number $N_0$ (Fock or coherent) and no drive loss; the symbolic part is lossless, the numerical layer functions also take an equal loss rate $\gamma$ of all weak modes. This lossy model does not match a usual optical parametric oscillator (continuously pumped in a cavity, with losses of all modes, observed in its steady state), the application it was meant for, so the work stopped here: loss is covered up to layer $1$ and only for $n_m = 1$, and the all-order resummation of operators (rather than of $\langle N_1\rangle$) to layer $0$. Every term of a solution has the form $c\, g^j e^{k g}$ ($g = \chi t \sqrt{N_0}$) at a perturbative order $o$; it belongs to the *harmonic layer* $L = (o + 1 - k)/2$. Layer $0$ holds the terms $e^{2m g} N_0^{-m}$ of $a_0$ and $e^{(2m+1) g} N_0^{-m}$ of $a_1, a_2$, which are all of the same size when $e^{2g} \sim N_0$; layer $L$ is smaller by $N_0^{-L}$ (up to powers of $g$).

| Name | Description |
|---|---|
| `harmonic_layers(w, order=None)` | Splits a `WMWrapper` solution of `TWMSolver(dc=True)` into `{L: {(k, j): WMWrapper}}`, the coefficients of $g^j e^{k g}$ in layer $L$, up to `order` (default: `w.order`). |
| `harmonic_terms(expr, gc)` | `{(k, j): coefficient}` of one expression in $t$, with $g$ = `gc` $\cdot\, t$. |
| `TWMLeadingLayer()` | Layer $0$ to all orders. `.coeffs(m)`: the coefficients $(a_0, a_1, a_2)$ of $e^{2mg}$, $e^{(2m+1)g}$, $e^{(2m+1)g}$; `.sol(mode, m_max)`: their sum up to `m_max` as a function of $t$; `.C_hat`: $\hat C$ below; `.n_series(k_max)`: the coefficients $n_k$ of $\langle N_1\rangle = \sum_k n_k\, e^{(2k+2)g} N_0^{-k}$ for one weak mode (vacuum weak fields, coherent drive). |
| `signal_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24)` | $\langle N_1\rangle$ per mode (float) for vacuum weak fields and $n_m$ mode pairs, summed over the layers $0, \dots,$ `layers` (default $2$ without loss, up to $4$; $1$ with loss, layers $\geq 1$ only for $n_m = 1$); `loss` $= \varepsilon = \gamma/(\chi\sqrt{N_0})$. `drive='fock'`: the drive $\lvert n_0\rangle$; `drive='coherent'`: $\lvert\alpha\rvert^2 = n_0$, averaged over the Poisson drive photon number by a Gauss–Charlier quadrature with `nodes` nodes. |
| `drive_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24)` | $\langle N_0\rangle = N_0 - n_m\big(\langle N_1\rangle + \varepsilon\int_0^g \langle N_1\rangle\, dg'\big)$ (exact balance) with $\langle N_1\rangle$ from `signal_number`. |
| `difference_nrf(g, n0, n_m=1, loss=0, efficiency=1, layers=None)` | Noise reduction factor $\mathrm{Var}(N_{1j} - N_{2j}) / \langle N_{1j} + N_{2j}\rangle$ of one pair: the exact relation $\tfrac{d}{dg}\mathrm{Var} = \varepsilon\,(\langle N_{1j} + N_{2j}\rangle - 2\,\mathrm{Var})$ evaluated with `signal_number`; `efficiency`: detection efficiency $\eta$. |
| `layer_coefficients(loss=0, n_m=1, layers=2)` | The coefficients of layers $1, \dots,$ `layers` (below) as `{'poly': {(l, p, m): κ}, 'explicit': {(l, K, p): c}}`. They are computed from the exact $1/N_0$ expansion on first use (without loss under $1$ s for layers $1$–$2$, about $6$ s for layer $3$ and $20$ s for layer $4$; with loss about $10$ s for layer $1$) and cached; with loss they are interpolated in $\varepsilon$ from the grid $\varepsilon = k/40$. |
| `set_layer_cache(path=None, workers=None)` | Directory of the cached coefficients (default `cache/high_depletion/` in the project root; `False`: memory only) and the number of processes computing them. |
| `signal_series(J, n_m=1, loss=0)` | The exact coefficients $[f_0, \dots, f_J]$ of $\langle\sum_j N_{1j}\rangle = \sum_j N_0^{-j} f_j(g)$ (Fock drive, vacuum weak fields), each `{(e, p): c}` for the terms $c\, g^p e^{e g}$; `loss` $= \varepsilon$ rational (with loss, $n_m = 1$). Computed on first use and cached with the layer coefficients: without loss about $1.4$ s for $J = 8$ and $8$ s for $J = 12$; with loss seconds up to $J = 6$, about $1.5$ min for $J = 8$, roughly $\times 7$ per two further orders. |
| `borel_pade(coeffs, x, L=None, M=None, gevrey=1, dps=30)` | Borel–Padé sum of $\sum_n$ `coeffs[n]` $x^n$ ($x > 0$): the Padé approximant $[L/M]$ (default $L + M$ = `len(coeffs)` $- 1$, $M = L$ or $L + 1$) of $B(s) = \sum_n$ `coeffs[n]` $s^n/(n!)^{s_G}$, $s_G$ = `gevrey`, integrated against the density of a product of $s_G$ unit exponentials ($e^{-u}$ for $s_G = 1$); poles on the positive axis as principal values. Returns an mpmath number at `dps` digits. |
| `signal_number_bp(g, n0, n_m=1, drive='fock', loss=0, order=10, L=None, M=None, nodes=24, dps=None)` | $\langle N_1\rangle$ per mode as `signal_number`, from `borel_pade` of `signal_series(order, n_m, loss)` in $1/N_0$ at fixed $g$ instead of the layers (`dps` default $30 + 6\,$`order`). Against the exact evolution ($N_0 = 400$, one pair, order $16$): error $\le 10^{-6}$ photons up to $g \approx 1.2\cdot\tfrac12\ln(16N_0)$ (better than layers $0$–$2$ up to the depletion peak), $3\times10^{-4}$ at $1.4$, $10^{-2}$ at $1.6$, and $0.5$ at $2\cdot\tfrac12\ln(16N_0)$; not for the return. `drive='coherent'` only without loss. |
| `passage_moments(m, K, n_m=1, correction=False)` | Exact moments $[E_m[X^k]]_{k=0..K}$ (`Fraction`s) of the seed $X = e^{2u}$ of passage $m$ ($m = 0$: first depletion, $X\sim\Gamma(n_m,1)$, $E_0[X^k] = (n_m)_k$; $m = 1$: first return, $E_1[X] = n_m(n_m^2-n_m+2)$; …). Alone, passage $m$ gives $n_m\langle N_1\rangle \simeq N_0\sum_k 4(-1)^{k-1}k\,E_m[X^k]\,e^{2ks_m}$, $s_m = g - \tfrac{2m+1}{2}\ln(16N_0)$ (asymptotic; growth $(k!)^{2m+1}$). `correction=True`: the coefficients $\delta_k$ of the first correction $E_m[X^k] + \delta_k/N$ for a drive of $N$ photons (to be used with $N_{\rm W}$ and the clock of `passage_number`). No loss. |
| `passage_density(m, n_m=1)` | `(u, rho)`: the delay density $\rho_m(u) = |h_m(u)|^2$ of passage $m$ on a grid, with $\hat h_m(t) \propto 2^{-(2m+1)it/2}\,\Gamma(\tfrac{n_m-it}{2})^{m+1}/\Gamma(\tfrac{n_m+it}{2})^m$. No loss. |
| `passage_number(g, n0, n_m=1, drive='fock', passages=3, nodes=24)` | $\langle N_1\rangle$ per weak mode through the first `passages` depletion / return passages (no loss, vacuum weak fields): $n_m\langle N_1\rangle = N_{\rm W}\sum_m\int\rho_m(u)\,\mathrm{sech}^2(s_m+u)\,du - n_m/2 + \tfrac{n_m}{4}e^{-2g_{\rm W}}$ with the first correction of each $\rho_m$ (the last term is the time mirror of the first passage), $g_{\rm W} = g\sqrt{N_{\rm W}/N}$, $s_m = g_{\rm W} - \tfrac{2m+1}{2}\ln(16N_{\rm W})$, $N_{\rm W} = N + \tfrac{n_m+1}{2}$ for a drive of $N$ photons. `g` scalar or array. Interference between passages is left out; against the exact evolution (Fock drive, per mode) the error is $\le 10^{-3}$ photons in the first passage and $\le 0.05$ photons through passage $m = 3$ for $n_m \ge 2$, but grows from $m = 1$ on for $n_m = 1$ ($0.14$, $1.6$, $20$ photons for $m = 1, 2, 3$); with `drive='coherent'` (Poisson average over the drive photon number, each sector with its own clock) adjacent passages do not interfere and the error stays $\le 0.003$ photons ($n_m = 1$, $N_0 = 400$). |
| `spectral_number(g, n0, n_m=1, drive='fock', nodes=24)` | $\langle N_1\rangle$ per weak mode for all passages, interference included (no loss, vacuum weak fields), from the spectral form of the drive chain: $n_m\langle N_1\rangle = \sum_{k,l}Q_{kl}\cos[(E_k-E_l)g]$, $E = t\sqrt{N_{\rm W}/N_0}$, levels, to leading order, $\Theta(t_k) = t_k\ln(8N_{\rm W}) - 2\arg\Gamma(\tfrac{n_m+it_k}{2}) = \pi(2k + N\bmod 2)$, $Q_{kl} = (-1)^{k-l}N_{\rm W}\,S(t_k-t_l)\sqrt{W_kW_l/\Theta'_k\Theta'_l} - \delta_{kl}W_k\,n_m/2$, $S(x) = \pi x/\sinh(\pi x/2)$, $W = \tfrac{2\pi}{\Theta'}\,\tfrac{2^{n_m-2}}{\pi\Gamma(n_m)}|\Gamma(\tfrac{n_m+it}{2})|^2e^{(n_m-t^2)/4N}$; levels and weights include their corrections of order $1/N^2$. `g` scalar or array. Error $O(1/N)$ photons, not growing with $g$ (exact chain: $1\times10^{-4}$ photons at $N = 1600$, $5\times10^{-4}$ at $N = 401$); milliseconds. `drive='coherent'`: Poisson average (Gauss–Charlier, `nodes` nodes) over both drive parities ($5\times10^{-4}$ photons at $N_0 = 400$). || `echo_dark_port(g, n0, n_m=1)` | Layer $0$ of the dark-port signal $\langle\sum_j N_{1j}\rangle/\delta^2$ of two stages sharing the drive with equal gains $g$ and signal phase $\pi+\delta$ between them ($\delta\ll1$, no loss). |
| `echo_fisher(g, n0, n_m=1)` | Layer $0$ of the quantum Fisher information of $\delta$ in the same scheme, $4\,\mathrm{Var}\,\hat N_1(g)$. |

In closed form, with $E = e^g$, $(\,\cdot\,, c_1, c_2)$ = `coeffs(0)`, $\hat C = \sum c_1^\dagger c_1$ and $z = E^2 \hat C / (4 N_0)$, layer $0$ is

$$a_0 \to a_0\, \frac{1 - z}{1 + z},\qquad a_1 \to \frac{E\, c_1}{1 + z},\qquad a_2 \to \frac{E\, c_2}{1 + z},$$

and for vacuum weak fields $\langle N_1 \rangle = \frac{E^2}{4}\, {}_2F_0\!\left(n_m + 1, 2;\, ;\, -\frac{E^2}{16 N_0}\right)$, a divergent series whose Borel sum is $4 N_0\, \theta^{-n_m}\, U(n_m + 1, n_m, 1/\theta)$, $\theta = E^2/(16 N_0)$ ($U$: Tricomi's confluent hypergeometric function).

With the loss rate $\gamma$ on every weak mode, layer $0$ keeps this form with $\lambda = 1 - \varepsilon/2$, $E \to e^{\lambda g}$, $c_j$ including the amplified Langevin noise ($\langle c_j^\dagger c_j\rangle = 1/(4\lambda)$), $z = E^2\hat C/(4\lambda^2 N_0)$ and $a_0 \to a_0\,[\varepsilon/2 + \lambda(1 - z)/(1 + z)]$; then $\langle N_1\rangle = 4\lambda^2 N_0\, \theta^{-n_m} U(n_m + 1, n_m, 1/\theta)$ with $\theta = e^{2\lambda g}/(16\lambda^3 N_0)$.

For the Fock drive, layer $l \geq 1$ of $\langle\sum_j N_{1j}\rangle$ is

$$N_0^{1-l}\Big[\sum_{p,m} \kappa_{lpm}\, g^p\, \theta^m G^{(m)}(\theta) + \sum_{K,p} c_{lKp}\, g^p\, (16\lambda^3\theta)^K\Big],\qquad m \leq 2l,$$

with $G(\theta) = 4 n_m\lambda^2\theta^{-n_m}U(n_m + 1, n_m, 1/\theta)$ (layer $0$ over $N_0$; every $\theta^m G^{(m)}$ is a combination of $U$ functions) and finitely many explicit harmonics $K$. With loss, layer $1$ also contains $\tfrac12\,\mathbb{E}_X[S(\theta X, g)]$, $X \sim \mathrm{Exp}(1)$, where $S$ is the second-order truncated-Wigner shift of $N_1 + N_2$ along the classical lossy orbit (evaluated numerically). Without loss, layer $1$ is $G + (g - 1)\,\theta G' + \tfrac14\theta^2 G'' - \tfrac12$ for $n_m = 1$; the error after layer $L$ is of order $N_0^{-L}$ photons (times powers of $\ln N_0$).

```python
>>> from cas_qwm.parametric_multimode.high_depletion import TWMLeadingLayer, signal_number
>>> TWMLeadingLayer().n_series(2)
[1/4, -n_m/32 - 1/32, 3*n_m**2/1024 + 9*n_m/1024 + 3/512]
>>> signal_number(3.0, 400, layers=0)          # exact evolution: 81.37...
80.88...
>>> signal_number(3.0, 400, drive='coherent')
81.37...
>>> signal_number(4.0, 100, loss=0.5, layers=0)   # exact density matrix: 40.578
39.69...
>>> signal_number(4.0, 100, loss=0.5)
40.589...
```

### FWM second order with weak-field Kerr terms — `cas_qwm.parametric_multimode.sym_sol_wrapped.fwm_sol_2`

Experimental, not exported by `sym_sol_wrapped`. Adds to the `FWMSolver` Hamiltonian the $\chi^{(3)}$ terms among the weak modes that are phase matched under the overall phase matching: self-phase modulation of every weak mode, cross-phase modulation between weak modes of different pairs, and the pair exchange $a_{1j}^\dagger a_{2j}^\dagger a_{1k}a_{2k}$. Solutions are given in the frame rotating with the conserved $\tilde N = N_0 + \Sigma(N_1 + N_2)$, $a_x(t) = a_x^{\tilde N}(t)\,e^{-i\chi(\tilde N + 2n_p)t}$ ($n_p$ pairs), so operators that commute with $\tilde N$ ($N_1$, $a_1a_2a_0^{\dagger2}$, …) are the same as in the lab frame.

| Name | Description |
|---|---|
| `MultimodeNumProd(name1, name2, p=1, q=1)` | The pair-local sum $\Sigma\, N_1^p N_2^q$. |
| `FWMSolver2(kerr=True)` | `kerr=False`: the `FWMSolver` Hamiltonian only. `.hamiltonian_expr`: the lab-frame Hamiltonian in $\Sigma$ notation. |
| `FWMSolver2.get_sol()` | $(a_0, a_1, a_2)$ as `WMWrapper`s: $a_0$ to order $1$, $a_1, a_2$ to order $2$, for one explicit pair (`a_1_1`, `a_2_1`, as `assert_mode_number(1, partially=True)`) and the other $n_m$ pairs in the sums. About $4$ min on first use. |
| `FWMSolver2.residuals()` | Residuals of the Heisenberg equations, by order. |
| `FWMSolver2.fock_moments()` | `(n, {'N1', 'C', 'D'})`: $\langle N_1\rangle$, $\langle a_1a_2a_0^{\dagger2}\rangle$, $\langle a_0^{\dagger2}a_0^2\rangle$ for the drive $\lvert n\rangle$ and vacuum weak modes, to relative order $1/n$, in $t$, $\chi$, $\Delta k$, $n_m$. |
| `FWMSolver2.pump_ref_variance()` | `(g, V_0, V_1)`: $V = \tfrac12\mathrm{Var}(X_1 - X_2)$ with the pair phase referred to the output drive, $V = 1 + 2\langle N_1\rangle - 2\lvert\langle a_1a_2a_0^{\dagger2}\rangle\rvert/\langle a_0^{\dagger2}a_0^2\rangle^{1/2} = V_0 + V_1/N_0 + O(N_0^{-2})$, for a coherent drive $\lvert\alpha\rvert^2 = N_0$, $\Delta k = 2\chi N_0$, $g = \chi N_0 t$. |

With the Kerr terms, $V_0 = e^{-2g}$ and

$$V_1 = \tfrac14 e^{4g} - g\,e^{2g} + \tfrac{n_m}{2} + \big(2g^2 - (2n_m + 3)g + 1\big)e^{-2g} - \big(\tfrac{n_m}{2} + \tfrac54\big)e^{-4g},$$

so the minimum over $g$ is $V_{\min} \simeq \tfrac32 (2N_0)^{-1/3}$ at $e^{6g} \simeq 2N_0$ for large $N_0$.

## Two strong inputs — `cas_qwm.twm_dual_stimulated`

Single-mode three-wave mixing $H = \hbar\chi(a_1 a_2 a_0^\dagger + a_1^\dagger a_2^\dagger a_0)$ in which **two inputs are strong** and one is weak: sum-frequency generation from a strong signal and idler (weak pump, `weak='p'`), or difference-frequency generation from a strong pump and one strong lower-frequency field (`weak='s'` or `weak='i'`). The leading order is the classical Jacobi elliptic solution; the solver computes the quantum corrections recursively, to any order. The derivation, the check of the first-order formulas of the original notes and the corrections to them are in [docs/dual_stimulated_twm.md](docs/dual_stimulated_twm.md).

### Method

The strong fields are of order $-1$, the weak one of order $0$, and $\chi$ of order $1$. The leading order (order $-1$) is the classical solution in Jacobi elliptic functions; the quantum corrections are added order by order. Each correction is found in closed form: its coefficients are polynomials in $u$, Jacobi's epsilon function $E(u)$ and $\mathrm{sn}, \mathrm{cn}, \mathrm{dn}(u|m)$ with coefficients rational in $m$ (the elliptic-polynomial ring of `cas_qwm.jacobi.dsolve_lame`), so no numerical step is involved. The variables are the weak photon number $n = \hat N_w$ and two conserved strong quantities $L_X, L_Y$:

| `weak` | $L_X$ | $L_Y$ | parameter $m$ | strong fields at leading order |
|---|---|---|---|---|
| `'p'` | $\hat N_1 + \hat N_0$ | $\hat N_2 + \hat N_0$ | $L_X/L_Y$ | $a_1 \to \mathrm{cn}\,a_1$, $a_2 \to \mathrm{dn}\,a_2$, $a_0 \to -i\lambda\,\mathrm{sn}\,a_1a_2$ |
| `'s'` | $\hat N_0 + \hat N_1$ | $\hat N_2 - \hat N_1$ | $-L_X/L_Y$ | $a_0 \to \mathrm{cn}\,a_0$, $a_2 \to \mathrm{dn}\,a_2$, $a_1 \to -i\lambda\,\mathrm{sn}\,a_0a_2^\dagger$ |
| `'i'` | $\hat N_0 + \hat N_2$ | $\hat N_1 - \hat N_2$ | $-L_X/L_Y$ | $a_0 \to \mathrm{cn}\,a_0$, $a_1 \to \mathrm{dn}\,a_1$, $a_2 \to -i\lambda\,\mathrm{sn}\,a_0a_1^\dagger$ |

with $u = \chi t\sqrt{L_Y}$, $\lambda = L_Y^{-1/2}$ and the Jacobi functions of $(u|m)$. The solution is returned in **pattern form** (canonical-operator keys with number-operator coefficients on the right), as used by `PF`.

### `TWMDualSolver`

```python
TWMDualSolver(weak='p')
```

| Member | Description |
|---|---|
| `get_sol(target, order)` | List of the `PF` terms of orders $-1, \dots,$ `order` of mode `target` (`0`/`'p'`, `1`/`'s'`, `2`/`'i'`); their coefficients are `EllipticTail`s of `alg`. Computed recursively and cached. |
| `sol_pf(target, order)` | The solution accurate up to `order` as one `PF`. It can be multiplied with other `PF`s and truncated with `pe.expand_pf`. |
| `sol_expr(target, order, explicit=True)` | SymPy expression accurate up to `order`. `explicit=True`: in number operators and $t$ (Jacobi functions of operator arguments); `explicit=False`: with the symbols `u`, `m`, `λ`, `n`, `sn`, `cn`, `dn`, `E`. |
| `apply(target, order, fock, chi_t)` | Numerical action on $\lvert n_0, n_1, n_2\rangle$ at $\chi t$ = `chi_t`; returns `{(n_0, n_1, n_2): amplitude}`. |
| `symbols()` | Expressions of $L_X, L_Y, m, n, u$ in number operators. |
| `residual(target, A, cap)` | Residual of the closed equation (in $u$ units) of a `PF` `A`, expanded up to order `cap`. |
| `alg`, `pe` | The `EllipticAlgebra` of the coefficients, and the `PE` instance (strong modes of order $-1$, `alg` registered) that counts and truncates the orders. |

```python
>>> P = s.sol_pf('s', 1)
>>> n_s = s.pe.expand_pf(P.adjoint() * P, 0)   # N_s(t) up to order 0, as a PF
```

```python
>>> from cas_qwm import TWMDualSolver
>>> s = TWMDualSolver('p')
>>> s.sol_expr('s', 0, explicit=False)     # signal, accurate up to the first correction
cn*a_1 + λ**3*(-I*E*cn/(2*m**2 - 2*m) - I*cn*u/(2*m) + I*dn*sn/(2*m - 2))*Dagger(a_0)*BP(a_1; 2)*a_2 + λ*(-I*E*cn/(2*m - 2) - I*cn*u/2 + I*dn*sn*(2 - m)/(2*m - 2))*a_0*Dagger(a_2)
```

Solving order $2$ takes about 2 s per field, and order $3$ about 10 s.

### `exact_fock_apply`

```python
exact_fock_apply(target, fock, chi_t)
```

Exact numerical reference, $a_\text{target}(t)|n_0, n_1, n_2\rangle$ as `{(n_0, n_1, n_2): amplitude}` (pure Python; $N = 3200$ takes a few seconds).

```python
>>> from cas_qwm import exact_fock_apply
>>> ex = exact_fock_apply('s', (1, 400, 800), 2.0 / 801**0.5)
>>> ap = s.apply('s', 2, (1, 400, 800), 2.0 / 801**0.5)
```

### Accuracy

Each order gains a factor $L^{-1/2}$. Typical errors $\|(a^\text{exact} - a^\text{pert})|n\rangle\|$ for `weak='p'`, target $a_1$, $u = 3$, $n_0 = 2$, $(\hat N_1, \hat N_2) = (N/2, N)$:

| order | $N = 200$ | $N = 800$ | $N = 3200$ |
|---|---|---|---|
| $-1$ (classical) | 2.1 | 2.2 | 2.2 |
| $0$ | 1.0e-1 | 3.8e-2 | 1.7e-2 |
| $1$ | 8.1e-2 | 2.1e-2 | 5.3e-3 |
| $2$ | 5.6e-3 | 5.8e-4 | 6.8e-5 |

All nine (weak mode, target) combinations were checked up to order $2$ (weak pump up to order $3$), at times beyond the first zero of $\mathrm{cn}$.

### Jacobi elliptic functions — `cas_qwm.jacobi`

`jacobi_sn(u, m)`, `jacobi_cn(u, m)`, `jacobi_dn(u, m)` and Jacobi's epsilon function `jacobi_epsilon(u, m)` $= E(u|m) = \int_0^u \mathrm{dn}^2(v|m)\,dv$, with the parameter convention $m = k^2$ (as in mpmath and DLMF §22). They evaluate numerically through `evalf` / `N` for any real or complex arguments, and their derivatives in $u$ and $m$ are in closed form.

```python
>>> from sympy import Rational, N
>>> from cas_qwm import jacobi_sn, jacobi_epsilon
>>> N(jacobi_sn(Rational(23, 10), Rational(37, 100)))
0.905451503535721
>>> N(jacobi_epsilon(Rational(23, 10), -Rational(1, 2)))
2.94782630151328
```

### Elliptic-polynomial algebra — `cas_qwm.jacobi.dsolve_lame`

The ring algebra behind `TWMDualSolver`, independent of the operator layer. Its elements are SymPy `PolyElement`s of the ring `R` $= \mathbb Q(m)[n, u, E, s, c, d, j]$ ($s, c, d = \mathrm{sn}, \mathrm{cn}, \mathrm{dn}(u|m)$, $j^2 = -1$), kept reduced modulo $c^2 = 1 - s^2$, $d^2 = 1 - m s^2$.

| Name | Description |
|---|---|
| `m`, `R`, `M` | The parameter symbol, the ring (generators `R.gens` = $n, u, E, s, c, d, j$; `R.one`, `R.zero`) and $m$ as a coefficient. |
| `red(f)`, `mul(f, g)` | Reduction of $c^2, d^2, j^2$; reduced product. |
| `diff_u(f)`, `diff_m(f)`, `diff_um(f, a, b)` | $\partial_u$, $\partial_m$, and the cached $\partial_u^a\partial_m^b$. |
| `conj(f)`, `at0(f)`, `key(f)` | Complex conjugate ($j \to -j$), value at $u = 0$, hashable key. |
| `antideriv(f)`, `integrate0(f)` | Antiderivative in $u$ and $\int_0^u$, by the recurrence of $\int\mathrm{sn}^{2k}$ and integration by parts; `ObstructionError` if it leaves the ring (e.g. $\int E\,du$). |
| `LAME`, `lame(V)` | Closed-form fundamental solutions of the Lamé equations $y'' = V y$ that occur, keyed by $(\nu, h)$; lookup by the potential $V = \nu(\nu+1)m s^2 - h$. |
| `solve_lame(V, S, y0, dy0)` | Solution of $y'' - V y = S$, $y(0) = y_0$, $y'(0) = y'_0$, by variation of constants. |
| `evaluate(f, m, values)` | Numerical value at the parameter `m` and the generator values $(n, u, E, s, c, d, j)$ (e.g. mpmath numbers). |

```python
>>> from cas_qwm.jacobi.dsolve_lame import R, M, solve_lame
>>> n, u, E, s, c, d, j = R.gens
>>> y = solve_lame(2*M*s**2 - 1, c, 0, 0)       # y'' = (2m sn² - 1) y + cn, y(0) = y'(0) = 0
>>> y.as_expr()
E**2*c/(2*m**2 - 2*m) + E*c*u/m - E*d*s/(m**2 - m) + c*s**2/(2*m - 2) + c*u**2*(m - 1)/(2*m) - d*s*u/m
```

### Elliptic PF coefficients — `cas_qwm.jacobi.elliptic_algebra`

Functions of three number operators $(N_1, N_2, N_3)$ in the variables of the ring: $L_X = \sum_k x_k N_k$, $L_Y = \sum_k y_k N_k$, $n = \sum_k z_k N_k$, with $m = \varepsilon L_X/L_Y$, $\lambda = L_Y^{-1/2}$ and $u = \chi t\sqrt{L_Y}$. Such a function is an **LSeries** `{p: f_p}` $= \sum_p \lambda^p f_p(u, m, n)$ with $f_p$ in the ring of `dsolve_lame`.

```python
EllipticAlgebra(nops, lx, ly, ln, eps=1)
```

| Member | Description |
|---|---|
| `N` | The number operators `nops` as LSeries. |
| `tail(f)` | The `PF` coefficient of an LSeries: `EllipticTail(id, N_1, N_2, N_3)`, a SymPy function of the number operators. `NumShift` (and therefore every `PF` product) shifts its arguments exactly, e.g. to `F3(N_0, -1 + N_1, N_2)`; its adjoint conjugates the series. |
| `match`, `leading_order`, `expand` | The `PE` coefficient-algebra interface (see `PE`): polynomials in `nops` and the tails of this algebra are expanded here. A shifted tail is expanded exactly in $n$ and as a Taylor series in $\lambda^2$ on $(u, m, \lambda)$, using the closed-form derivatives of the Jacobi functions. |
| `to_ls(expr, maxp)` | LSeries of such a polynomial, truncated at $\lambda^{\text{maxp}}$. |
| `shift(f, dN, maxp)` | $f(N + \Delta N)$, truncated at $\lambda^{\text{maxp}}$. |
| `symbols(chi_t=None)` | $L_X, L_Y, m, n$ (and $u$) in the number operators. |
| `to_expr(f, chi_t=None)` | SymPy expression of an LSeries: in number operators and Jacobi functions if `chi_t` is given, otherwise in the symbols `λ`, `m`, `n`, `u`, `sn`, `cn`, `dn`, `E`. |
| `evaluator(nvals, chi_t)` | Function giving the numerical value of an LSeries at given numbers of quanta. |

The module also provides the LSeries operations `ls_add`, `ls_mul` (truncated), `ls_scale` and `ls_map`.

```python
>>> from cas_qwm import PE, PF, a_s
>>> from cas_qwm.op_pattern import BosonNum
>>> from cas_qwm.jacobi.dsolve_lame import R
>>> from cas_qwm.jacobi.elliptic_algebra import EllipticAlgebra
>>> n, u, E, s, c, d, j = R.gens
>>> nops = [BosonNum(x) for x in ('a_0', 'a_1', 'a_2')]
>>> alg = EllipticAlgebra(nops, (1, 1, 0), (1, 0, 1), (1, 0, 0))   # weak pump
>>> pe = PE({'a_1': -1, 'a_2': -1}); pe.register_algebra(alg)
>>> A = PF({k: alg.tail({0: c}) for k in PF.from_val(a_s).table})  # a_1 cn(u|m)
>>> (A * A).table                                                  # exact shift (ids vary)
{((BP(a_1; 2),), ()): F0(N_(a_0), -1 + N_(a_1), N_(a_2))*F0(N_(a_0), N_(a_1), N_(a_2))}
>>> (t,) = pe.expand_pf(A * A, 0).table.values()                    # expanded up to order 0
>>> alg.to_expr(alg.to_ls(t, 2))
-sn**2 + λ**2*(E*cn*dn*sn/(2*m**2 - 2*m) + cn*dn*sn*u/(2*m) + sn**4/(2*m - 2) - sn**2/(2*m - 2)) + 1
```

## OPO steady state — `cas_qwm.opo`

The adjoint Lindbladian $\mathcal L^\dagger(X) = i[H, X] + \sum_k\gamma_k(L_k^\dagger X L_k - \tfrac12\{L_k^\dagger L_k, X\})$ acting on normally ordered symbols (the generator of the positive-P process), and the single-pair OPO in its steady state as a series in $1/N_{\rm th}$.

| Name | Description |
|---|---|
| `AdjointLindblad(hamiltonian, jumps=())` | `hamiltonian`: expression in `BosonOp`s; `jumps`: `[(rate, L)]`. Called on a polynomial in the symbols `.alpha[name]`, `.beta[name]` ($\alpha \leftrightarrow a$, $\beta \leftrightarrow a^\dagger$), it returns $\mathcal L^\dagger$ of it. `.process(variables)`: drift list and diffusion matrix of `{Symbol: polynomial}` written in these variables (raises if they do not close). |
| `stationary_moments(xs, A, D, xbar, eps, order, degree)` | Small-noise expansion of the stationary state of $dx = A\,dt + $ noise, $\langle dx\,dx^T\rangle = D\,dt = O(\varepsilon^2)$, around the stable fixed point `xbar`: `m[j][alpha]` is the coefficient of $\varepsilon^j$ in $E[\xi^\alpha]$, $\xi = (x - \bar x)/\varepsilon$. |
| `OPO(r=1)` | $H = i\kappa(a_0a_1^\dagger a_2^\dagger - \mathrm{h.c.}) + iE(a_0^\dagger - a_0)$, loss rates $r$ (pump) and $1$ (signal, idler); $\kappa = 1/(2\sqrt N)$, $E = \sigma r/(4\kappa)$, so $N = N_{\rm th}$ is the intracavity pump photon number at threshold and $\sigma$ the drive in units of the threshold drive. `.process`: the closed process of $(X_0, B_0, Y, Y_p, W) = \varepsilon(\alpha_0, \beta_0)$, $\varepsilon^2(\alpha_1\alpha_2, \beta_1\beta_2, \beta_1\alpha_1 + \beta_2\alpha_2)$, $\varepsilon^2 = 1/N$. |
| `OPO.series(sigma, order=2)` | $\sigma \neq 1$: `{'N1', 'N0', 'a1a2', 'VarD'}`, the coefficients $c_j$ of $\langle O\rangle = N\sum_{j\le\text{order}} c_j N^{-j}$ for $N_1$, $N_0$, $a_1a_2$, $\mathrm{Var}(N_1 - N_2)$ (exact rationals; order $3$ takes a few minutes). |
| `OPO.threshold_signal(sigma, N)` | Leading $\langle N_1\rangle$ across threshold ($\sigma - 1 = O(N^{-1/2})$): $\tfrac N2\,E[v]$ for $v$ normal with mean $2r(\sigma - 1)$ and variance $r/N$, truncated to $v > 0$; $\sqrt{rN/(2\pi)}$ at $\sigma = 1$. Error $O(1)$ photons. |

```python
>>> from cas_qwm import OPO
>>> OPO(1).series(0.5, 2)['N1']      # <N1> = 1/6 - 295/(864 N) + ...
[0, 1/6, -295/864]
>>> OPO(1).threshold_signal(1, 1600)  # positive-P simulation: 15.88
15.957...
```

## Collective spins — `cas_qwm.schwinger`

A collective spin $j$ in two Schwinger bosons $b$ (up) and $c$ (down): $J_+ = b^\dagger c$, $J_- = c^\dagger b$, $J_z = (N_b - N_c)/2$, $j = (N_b + N_c)/2$. The spin operators of `sympy.physics.quantum.spin` (`Jx`, `Jy`, `Jz`, `Jplus`, `Jminus`, `J2`) are replaced by boson expressions, which `FockState`, `AdjointLindblad` and the other boson tools accept.

| Member | Description |
|---|---|
| `Schwinger(up='b', down='c', name='J')` | Modes as `BosonOp`s or names; `name`: the spin operators to replace (`JzOp('S')` has name `S`). |
| `__call__(expr)` | `expr` with its spin operators replaced, expanded. |
| `.jp`, `.jm`, `.jz`, `.jx`, `.jy`, `.j2` | The boson expressions of $J_+, J_-, J_z, J_x, J_y, J^2$. |
| `dicke(j, m)` | $\lvert j, m\rangle = \lvert j + m\rangle_b\lvert j - m\rangle_c$ as `FockState`. |
| `coherent(j, theta, phi=0)` | Spin-coherent state along $(\theta, \varphi)$ as `FockState`: $\langle \mathbf J\rangle = j(\sin\theta\cos\varphi, \sin\theta\sin\varphi, \cos\theta)$. |

With wave-mixing modes the spin models become wave-mixing problems:

| Spin model | Wave-mixing problem |
|---|---|
| Tavis–Cummings $g(aJ_+ + a^\dagger J_-)$, `Schwinger(a_p, a_i)`, cavity `a_s` | TWM $g(a_0^\dagger a_1a_2 + \mathrm{h.c.})$; the inverted state $\lvert j, j\rangle$ is the Fock pump $\lvert 2j\rangle$ (`numeric.pair(0, 0)` with `N=2j`); cavity detuning = phase mismatch |
| One-axis twisting $\chi J_z^2$ | Kerr (SPM / XPM) terms of $b, c$ |
| Two-axis countertwisting / LMG $\chi(J_+^2 + J_-^2)$ | Degenerate FWM $\chi(b^{\dagger2}c^2 + \mathrm{h.c.})$ |
| Collective decay $\Gamma\mathcal D[J_-]$ | Jump $c^\dagger b$ in `AdjointLindblad` |

```python
>>> from sympy.physics.quantum.spin import Jplus, Jminus
>>> from sympy.physics.quantum.dagger import Dagger
>>> from cas_qwm import Schwinger, a_p, a_s, a_i, nlc
>>> Schwinger(a_p, a_i)(nlc * (a_s * Jplus + Dagger(a_s) * Jminus))
χ*Dagger(a_1)*Dagger(a_2)*a_0 + χ*a_1*Dagger(a_0)*a_2
```

---

## Exported names

Every name below can be imported directly from `cas_qwm`.

| Module | Names |
|---|---|
| `op_pattern` | `BosonNum`, `BosonPat`, `NumShift`, `apply_num_shift`, `FermionPat`, `UidCommutator`, `extract_modes`, `check_num`, `in_boson_num`, `mul_pattern`, `redo_mul` |
| `pattern_perturb` | `BSC`, `FSC`, `PF`, `pf`, `pf_add`, `PF0`, `PF1`, `PE`, `perturb_rec`, `FockState` |
| `parametric_multimode` (`sym_sol_wrapped`) | `a_p`, `a_s`, `a_i`, `t_`, `nlc`, `pm`, `nm`, `gain`, `g_hat`, `p2s`, `dsolve_pm1`, `dsolve_pm2`, `MultimodeCOP`, `MultimodeNum`, `MultimodeNum2`, `WMProcessor`, `pe_scope`, `twm_processors`, `fwm_processor`, `vac_pf`, `WMWrapper`, `WMSolver`, `TWMSolver`, `FWMSolver` |
| `parametric_multimode.high_depletion` | `harmonic_layers`, `harmonic_terms`, `TWMLeadingLayer`, `signal_number`, `drive_number`, `difference_nrf`, `layer_coefficients`, `set_layer_cache`, `echo_dark_port`, `echo_fisher`, `signal_series`, `borel_pade`, `signal_number_bp`, `passage_moments`, `passage_density`, `passage_number`, `spectral_number` (only from `cas_qwm.parametric_multimode.high_depletion`) |
| `parametric_multimode.numeric` | `Evolution`, `Chain`, `pair`, `collective`, `degenerate`, `Layout`, `observable`, `initial_state`, `to_fock` (loaded on first use) |
| `parametric_multimode.grouped_evaluation` | `curves`, `surface`, `Curves`, `Surface`, `U`, `V` (only from this module) |
| `jacobi` | `jacobi_sn`, `jacobi_cn`, `jacobi_dn`, `jacobi_epsilon` |
| `twm_dual_stimulated` | `TWMDualSolver`, `exact_fock_apply` |
| `opo` | `AdjointLindblad`, `stationary_moments`, `OPO` |
| `schwinger` | `Schwinger` |

Further functions (e.g. `pattern_form`, `is_pattern_form`, `bn_simp` in `cas_qwm.pattern_perturb.pattern_form`) can be imported from their submodules.
