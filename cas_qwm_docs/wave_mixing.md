# `cas_qwm.parametric_multimode`

This layer applies the framework to multimode parametric wave mixing. Mode 0 is the pump (high frequency); modes 1 and 2 are signal and idler. Every weak field is multimode, with all mode pairs sharing the same nonlinear coupling $\chi$ and phase mismatch $\Delta k$. In three-wave mixing, the Heisenberg equations are

$$\dot a_0 = -i\chi\, a_1 a_2\, e^{-i\Delta k t},\qquad
\dot a_1 = -i\chi\, a_0 a_2^\dagger\, e^{i\Delta k t},\qquad
\dot a_2 = -i\chi\, a_1^\dagger a_0\, e^{i\Delta k t}.$$

In down-conversion (`dc=True`) the strong driving field is $a_0$; in frequency conversion / state transfer (`dc=False`) it is $a_2$.

## Shared symbols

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

## Multimode operators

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

## `WMProcessor`

```python
WMProcessor(dc=True, nlc_order=1)
```

Base processor shared by the wrappers and solvers of one process: it stores the mode structure, the perturbative expander (`pe`), and the low-level dict algebra. The strong driving field is of order $-1$ and the weak fields of order $0$; `nlc_order` is the order of $\chi$ ($1$ for three-wave mixing, $2$ for four-wave mixing). Module-level instances: `twm_processors` (`(WMProcessor(False), WMProcessor(True))`, indexed by `dc`) and `fwm_processor` (`WMProcessor(True, nlc_order=2)`).

| Member | Description |
|---|---|
| `init_ops` | Input-operator wrappers at $t = 0$: `'a_0'`, `'a_1'`, `'a_2'` (and aliases `'a_p'`, `'a_s'`, `'a_i'`), the multimode canonical operator `'A'` and the multimode number operator `'N_t'`. |
| `pe` | The processor's `PE`, shared by its solvers and wrappers. Set the orders of further symbols by `pe.update` before using them; [orders in use are fixed](pattern_perturb.md#pe--perturbative-expander). |
| `expand_func_d(func, order=None, *ds, with_order=False)` | Perturbative expansion of `func(*ds)` with `WMWrapper` arguments (without arguments, of the constant `func()` by `PE.expand_expr`), up to the order it is accurate to, $l_f + \min_j(o_j - l_j)$, with $l_f$ the leading order of `func(*ds)` and $o_j, l_j$ the accuracy and leading orders of the inexact arguments. `order` caps it; it is required if all arguments are exact. |
| `expand_subs(expr, subs, order)` | Perturbative expansion, up to `order`, of a commutative expression (e.g. a function of number operators) with the objects that are keys of `subs` (number operators, multimode number operators, symbols) replaced by `WMWrapper`-convertible values; returns a `WMWrapper`. A value whose leading part is a scalar / number-operator expression may enter any function (expanded by `expand_func_d`); the other values must enter polynomially. |
| `time_simp(expr, xs=(t_,), rad=None, angles=False)` | Collects `expr` by the time variables as a polynomial in the hyperbolic (dc) or trigonometric (fc) functions of time, with cosh (cos) at most to the first power, and simplifies the coefficients. With a phase mismatch, pass `rad` $= 4g_c^2$ of the solver to merge the powers of this radicand. `angles=True` gives the functions of multiple angles instead (product-to-sum). |
| `d_add(*ws)` | Sum of several wrappers, accurate to the lowest order of its terms (vanishing terms included). |
| `d_mul(d0, d1, d2, mid=None, sc=False, order=S.Infinity)` | Accumulates the products of two `{tuple: PF}` dicts (with an optional middle operator `mid`) into `d0`; with a finite `order`, pairs whose leading orders already exceed it are skipped and every product is truncated there. |
| `bd_swap`, `bp_swap`, `bt_swap`, `tp_swap`, `tcp_swap` | Commutation of single-mode operators, `PF` objects and multimode exponent tuples. |

The module-level function `vac_pf(p, vac_mode)` evaluates the vacuum projection of a `PF` for one or several modes:

```python
>>> from cas_qwm import vac_pf, pf, BosonNum
>>> vac_pf(pf((BosonNum('a_1') + 1)**2, as_dict=None), 'a_1').expr()
1
```

## `WMWrapper`

```python
WMWrapper(processor, dict_repr=None, b_left=None, order=S.Infinity, truncate=True)
WMWrapper.from_val(val, processor)
```

Container of multimode wave-mixing expressions: the solver outputs are `WMWrapper`s, and further expressions are built from them and from the input operators `processor.init_ops` with the operations below.

Finite-order arithmetic stores an [OPF](pattern_perturb.md#opf---pattern-forms-grouped-by-order) at each multimode key. The wrapper handles the weak-field and multimode swaps, which preserve perturbative order. OPF handles the ordered products, including corrections from shifts of the strong number operator. Exact inputs stay in PF until a finite cutoff is known. The public `dict_repr` supplies summed PFs for serialization and evaluation.

`WMProcessor.expand_func_d` and `PE.expand_func_pf` share the Taylor expansion. The wrapper groups the result by absolute order for `expand(..., with_order=True)` and for cascaded evolution.

Each wrapper records the order up to which it is accurate (`order`; $+\infty$ for an exact expression). A product of factors with leading orders $l_1, l_2$ and accuracy orders $o_1, o_2$ is accurate to $l_1 + l_2 + \min(o_1 - l_1,\, o_2 - l_2)$, a sum to the lowest order of its terms; terms beyond that order are dropped automatically.

| Member | Description |
|---|---|
| `@` | **Multimode product**: paired weak-field operators are summed over all modes, e.g. `dag(a_1) @ a_1` → $\sum_\text{modes}\hat N_1$. |
| `*` | **Single-mode product**: paired weak-field operators belong to the same mode, e.g. $a_1^\dagger a_1 \to \hat N_1$. |
| `+`, `-`, `/` by scalars, `**` | Usual algebra. |
| `pow(power, order=None)` | `**` with a cap `order` on a non-integer power of an operator expression, which otherwise keeps the relative accuracy of the base (see `WMProcessor.expand_func_d`; `order` is required for an exact base). |
| `adjoint()` | Hermitian adjoint. |
| `expr` | Conversion to a SymPy expression. |
| `order`, `lo` | Accuracy order ($+\infty$ if exact) and leading order ($+\infty$ if zero). |
| `with_order(order, truncate=True)` | Copy with another accuracy order, truncated there when the order is lowered. |
| `expand(order, with_order=False)` | Truncate / expand to a perturbative order; with `with_order=True`, yields one `(WMWrapper, order)` pair per nonzero order. |
| `eval_vacuum(vac_modes)` | (Partial) expectation value with the given weak modes (`'a_1'`, `'a_2'`, …) in vacuum. |
| `eval_coherent(order=0)` | Expectation value with the driving field in a coherent state $\lvert \alpha\rangle$ (`alpha_0` or `alpha_2`), up to `order` but not beyond the accuracy order of the wrapper: the coherent average adds corrections of higher orders, which an inexact wrapper does not determine (e.g. $\hat N_0$ from `get_sol(2)` is accurate to order $1$). |
| `seeded_separate(mode=1, vac_c=True, observed=False)` | (Partial) expectation value with one separate weak mode in the coherent state $\lvert \beta_j\rangle$ (the global symbol `beta_j`, $j$ the mode index). `mode`: the seeded mode (down-conversion: `1` the signal, `0` a degenerate mode; state transfer: `1` the signal, `0` the pump; FWM: the signal). `vac_c`: its partner in vacuum, otherwise in its own coherent state. `observed=True`: the single-mode operators of the expression are the seeded mode. The rest of each multimode sum keeps $n_m$ modes. |
| `assert_mode_number(n=1, degenerate=False, mismatch=None, partially=False, observed=True)` | Replaces the multimode sums by $n$ explicit mode pairs ($n_m = n$), e.g. $\sum a_1 a_2 \to \sum_{k=1}^n a_{1,k} a_{2,k}$; options and mode names [below the table](#explicit-modes-of-assert_mode_number). Take single-mode products (`*`) after the conversion. |
| `eval_state(fock=None, seeds=None)` | Expectation value over the explicit modes of `assert_mode_number(n, partially=True)`: `fock` is a normalised `FockState` of some of them (any superposition or entangled state), `seeds` $=$ `{mode: β}` puts others in coherent states, and the rest are in vacuum. The other modes stay in the sums (e.g. for `eval_vacuum`). A degenerate mode can only be observed through products taken after the conversion. |
| `diff(*symbols, gc=None)` | Derivative (w.r.t. time or gain). |
| `apply(f, on_npf=False)` | Apply `f` to every number-operator coefficient. |
| `h.bch(a, n)` | Term $\frac{(it)^n}{n!}[h,[h,\dots[h,a]]]$ of the series $e^{iht} a e^{-iht}$, `h` being a Hamiltonian such as `solver.hamiltonian`; the series is in powers of $t$ (truncate a term in orders with `expand(order)`). |
| `h.bch_sum(a, n)` | Sum of the BCH terms up to $n$. |

### Explicit modes of `assert_mode_number`

- Names: for $n = 1$ the modes keep the names `a_1`, `a_2`; otherwise they are `a_1_k`, `a_2_k` ($k = 1, \dots, n$), and the single-mode operators of the expression become those of $k = 1$. $n = 0$ leaves no mode in the sums.
- `degenerate=True` (down-conversion): one of the $n$ modes is a degenerate mode `a_1` (signal = idler), which is then the single-mode one; the others are `a_1_k`, `a_2_k` ($k = 1, \dots, n - 1$).
- `mismatch` $= (\Delta k_1, \Delta k_2, \dots)$: a phase mismatch per non-degenerate pair (a degenerate mode keeps $\Delta k$). **With `TWMSolver(mismatch=True)`, it only applies to the solutions up to order $1$ and to expressions linear in their sums** (it raises an error otherwise).
- `partially=True` keeps the sums over the other modes ($n_m$ of them) and names the explicit modes `a_1_k`, `a_2_k` ($k = 1, \dots, n$) for every $n$, a degenerate one `a_1_0`. The single-mode operators of the expression become the first explicit mode (the degenerate one if any); with `observed=False` they keep the names `a_1`, `a_2` as one of the $n_m$ remaining modes.

## `TWMSolver` / `FWMSolver`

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
| `t_to_g(obj, mismatch=None, coherent=False, alpha=None)` | `obj` (expression, `PF` or `WMWrapper`) in the gain: $t \to \hat g / g_c$, or with `coherent` $t \to g / g_c$ and $\hat N_d \to \lvert\alpha\rvert^2$ (`alpha`: `alpha_0` or `alpha_2` by default), $g_c$ being the rate of the gain $g = g_c t$. `mismatch` defaults to that of the solver; phase-matched FWM takes `mismatch=False`. |
| `hamiltonian` | The Hamiltonian as a `WMWrapper` (see `WMWrapper.bch`): $\chi(d^\dagger A + d A^\dagger) + \tfrac{\Delta k}{2}\sum(1 + \hat N_1 + \hat N_2)$ for TWM ($d$ the driving field, $A = \sum a_1 a_2$ or $\sum a_0 a_1^\dagger$); for FWM $\chi\left[\tfrac12 \hat N_0(\hat N_0 + 1) + 2\hat N_0\sum(1 + \hat N_1 + \hat N_2) + a_0^{\dagger 2} A + a_0^2 A^\dagger\right] - \tfrac{\Delta k}{2}\sum(1 + \hat N_1 + \hat N_2)$. |
| `processor` | The underlying `WMProcessor`; `processor.init_ops` holds the input operators at $t = 0$. |

## Examples

Solutions of a solver:

```python
>>> from cas_qwm import TWMSolver, FWMSolver
>>> s = TWMSolver(dc=True)
>>> s.sol_expr(1, 0)        # signal at order 0 (undepleted pump)
cosh(_t*χ*sqrt(N_(a_0)))*a_1 - I*a_0*N_(a_0)**(-1/2)*sinh(_t*χ*sqrt(N_(a_0)))*Dagger(a_2)

>>> s.sol_expr(0, 1)        # pump up to the first depletion correction
a_0*(1 - Σ(1 + N_(a_1) + N_(a_2))*N_(a_0)**(-1)*sinh(_t*χ*sqrt(N_(a_0)))**2/2) + Σ(D(a_1)*D(a_2))*BP(a_0; 2)*(-_t*I*χ*N_(a_0)**(-1)/2 + I*N_(a_0)**(-3/2)*sinh(_t*χ*sqrt(N_(a_0)))*cosh(_t*χ*sqrt(N_(a_0)))/2) + Σ(a_1*a_2)*(-_t*I*χ/2 - I*N_(a_0)**(-1/2)*sinh(_t*χ*sqrt(N_(a_0)))*cosh(_t*χ*sqrt(N_(a_0)))/2)

>>> FWMSolver().sol_expr(1, 0)
exp(-_t*I*χ*N_(a_0))*(-2*I*χ*BP(a_0; 2)*(Δk*(-Δk + 4*χ*N_(a_0)))**(-1/2)*sinh(_t*sqrt(Δk*(-Δk + 4*χ*N_(a_0)))/2)*Dagger(a_2) + (I*(Δk - 2*χ*N_(a_0))*(Δk*(-Δk + 4*χ*N_(a_0)))**(-1/2)*sinh(_t*sqrt(Δk*(-Δk + 4*χ*N_(a_0)))/2) + cosh(_t*sqrt(Δk*(-Δk + 4*χ*N_(a_0)))/2))*a_1)
```

Photon numbers with the weak fields in vacuum and a coherent pump:

```python
>>> a0, a1, a2 = s.get_sol(0)
>>> n1 = a1.adjoint() @ a1                     # total signal photon number at time t
>>> n1.eval_vacuum(['a_1', 'a_2']).expr        # signal and idler in vacuum
n_m*N_(a_0)*sinh(_t*χ*sqrt(N_(a_0)))*N_(a_0)**(-1)*sinh(_t*χ*sqrt(N_(a_0)))

>>> a0, a1, a2 = s.get_sol(1)
>>> n0 = (a0.adjoint() @ a0).eval_vacuum(['a_1', 'a_2'])
>>> n0.eval_coherent(1).expr                   # pump photon number, coherent pump, order 1
-n_m*sinh(_t*χ*Abs(alpha_0))**2 + Abs(alpha_0)**2
```

The last result is the pump depletion $\langle \hat N_0(t)\rangle = |\alpha_0|^2 - n_m \sinh^2(\chi t |\alpha_0|)$.

Two explicit pairs in an entangled state, with the other $n_m$ pairs in vacuum (`seeded_separate` is the case $n = 1$ with coherent `seeds`):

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

The same evolution as a series in $t$, from the solver's Hamiltonian:

```python
>>> h = s.hamiltonian
>>> h.bch('a_1', 1).expr
-_t*I*χ*a_0*Dagger(a_2)
>>> h.bch_sum('a_1', 2).expr
(-_t**2*χ**2*Σ(a_1*a_2)/2 - _t*I*χ*a_0)*Dagger(a_2) + (_t**2*χ**2/2 + _t**2*χ**2*N_(a_0)/2 + 1)*a_1
```

A function of a wrapper, on the solver's processor:

```python
>>> from cas_qwm import WMWrapper, BosonNum
>>> p = s.processor
>>> w = WMWrapper.from_val(BosonNum('a_0'), p)
>>> p.expand_func_d(sqrt, 1, w + 1).expr       # sqrt(N_0 + 1) up to order 1
N_(a_0)**(-1/2)/2 + sqrt(N_(a_0))
```

## Cascaded stages — `cascade`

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
>>> a1 = s.get_sol(0)[1]
>>> cascade(a1, s, 0, t=Symbol('t_2', positive=True)).expr      # a stage of t_2, then of t: a_1(t + t_2)
(cosh(_t*χ*sqrt(N_(a_0)))*cosh(t_2*χ*sqrt(N_(a_0))) + sqrt(N_(a_0))*sinh(_t*χ*sqrt(N_(a_0)))*sinh(t_2*χ*sqrt(N_(a_0)))*N_(a_0)**(-1/2))*a_1 + a_0*(-I*cosh(_t*χ*sqrt(N_(a_0)))*N_(a_0)**(-1/2)*sinh(t_2*χ*sqrt(N_(a_0))) - I*N_(a_0)**(-1/2)*sinh(_t*χ*sqrt(N_(a_0)))*cosh(t_2*χ*sqrt(N_(a_0))))*Dagger(a_2)
```

A loss between the stages is applied to `w` beforehand, by `PE.loss_pf` on its pattern forms; beyond order 0 this averages the functions of the drive number over the binomial thinning of its photons rather than only rescaling them:

```python
from sympy import Symbol
from cas_qwm import TWMSolver, WMWrapper
from cas_qwm.parametric_multimode import cascade

s, order = TWMSolver(dc=True), 1
a = s.get_sol(order)                                  # a_0(t), a_1(t), a_2(t): the expression's stage
w = (a[1].adjoint() * a[1]).assert_mode_number()      # photon number of one signal mode, in that stage's inputs
eta = {f'a_{k}': Symbol(f'eta_{k}', positive=True) for k in range(3)}
w = WMWrapper(s.processor, {k: s.pe.loss_pf(v, eta, order) for k, v in w.dict_repr.items()})
res = cascade(w, s, order, t=Symbol('t_c', positive=True))   # loss, then a preceding stage of time t_c
```

## Differential-equation helpers

```python
p2s(expr, x, h=True)
dsolve_pm1(rhs, x, h=True, f0=0)
dsolve_pm2(rhs, x, h=True, f0=0, df0=0)
```

Closed-form solutions of the linear ODEs that appear in the order-by-order solution. The source `rhs` is a polynomial in $x$ and in $\sinh, \cosh$ (`h=True`) or $\sin, \cos$ (`h=False`) of integer multiples of $x$; its coefficients do not depend on $x$. The solution is a polynomial in $x$, $\sinh x$, $\cosh x$ (or $\sin x$, $\cos x$), with $\cosh x$ ($\cos x$) at most to the first power.

| Function | Result |
|---|---|
| `p2s` | Product-to-sum form of `expr` in the functions of $x$, e.g. for the coefficients of a wrapper: `w.apply(lambda e: p2s(e, t_))`. Arguments that are not integer multiples of each other are not combined. |
| `dsolve_pm1` | $f'(x) = \text{rhs}$, $f(0) = f_0$. |
| `dsolve_pm2` | $f''(x) \mp f(x) = \text{rhs}$ (`−` for `h=True`, `+` for `h=False`), $f(0) = f_0$, $f'(0) = f'_0$. |

```python
>>> from cas_qwm import p2s, dsolve_pm1, dsolve_pm2
>>> from sympy import symbols, sinh, cosh
>>> x = symbols('x')
>>> p2s(sinh(x)**3*cosh(x), x)
-sinh(2*x)/4 + sinh(4*x)/8
>>> dsolve_pm1(x*cosh(2*x), x)
x*sinh(x)*cosh(x) - sinh(x)**2/2
>>> dsolve_pm2(sinh(2*x), x)       # f'' - f = sinh(2x), f(0) = f'(0) = 0
2*sinh(x)*cosh(x)/3 - 2*sinh(x)/3
```

`TimePolys` converts between SymPy expressions and these polynomials; `WMProcessor.time_polys` sets it up for wave-mixing coefficients.

## Grouped evaluation — `cas_qwm.parametric_multimode.grouped_evaluation`

Values of a SymPy expression over sequences of parameter values, in arrays ready for plotting; it draws no figures. The names are imported from this module (not exported by `cas_qwm`).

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

## FWM second order with weak-field Kerr terms — `cas_qwm.parametric_multimode.sym_sol_wrapped.fwm_sol_2`

Experimental, not exported by `sym_sol_wrapped`. Adds to the `FWMSolver` Hamiltonian the $\chi^{(3)}$ terms among the weak modes that are phase matched under the overall phase matching: self-phase modulation of every weak mode, cross-phase modulation between weak modes of different pairs, and the pair exchange $a_{1j}^\dagger a_{2j}^\dagger a_{1k}a_{2k}$. Solutions are given in the frame rotating with the conserved $\tilde N = N_0 + \Sigma(N_1 + N_2)$, $a_x(t) = a_x^{\tilde N}(t)\,e^{-i\chi(\tilde N + 2n_p)t}$ ($n_p$ pairs), so operators that commute with $\tilde N$ ($N_1$, $a_1a_2a_0^{\dagger2}$, …) are the same as in the lab frame.

| Name | Description |
|---|---|
| `MultimodeNumProd(name1, name2, p=1, q=1)` | The pair-local sum $\Sigma\, N_1^p N_2^q$. |
| `FWMSolver2(kerr=True)` | `kerr=False`: the `FWMSolver` Hamiltonian only. `.hamiltonian_expr`: the lab-frame Hamiltonian in $\Sigma$ notation. |
| `FWMSolver2.get_sol()` | $(a_0, a_1, a_2)$ as `WMWrapper`s: $a_0$ to order $1$, $a_1, a_2$ to order $2$, for one explicit pair (`a_1_1`, `a_2_1`, as `assert_mode_number(1, partially=True)`) and the other $n_m$ pairs in the sums. About $4$ min on first use. |
| `FWMSolver2.residuals()` | Residuals of the Heisenberg equations, by order. |
| `FWMSolver2.phase` | $e^{i\varphi} = a_0N_0^{-1/2}$ of the output drive, to relative order $1/N_0$. |
| `FWMSolver2.quadrature(u)` | $X = (y_1 - y_2)/\sqrt2$, $y_1 = u\,a_1e^{-i\varphi} + \text{h.c.}$, $y_2 = a_2e^{-i\varphi} + \text{h.c.}$, $\lvert u\rvert = 1$ (symbol `u` by default); vacuum $\langle X^2\rangle = 1$. |
| `FWMSolver2.fock_moments()` | `(n, {'N1', 'Q'})`: $\langle N_1\rangle$, $\langle a_1a_2e^{-2i\varphi}\rangle$ for the drive $\lvert n\rangle$ and vacuum weak modes, to relative order $1/n$, in $t$, $\chi$, $\Delta k$, $n_m$. |
| `FWMSolver2.quadrature_variance()` | `(g, V_0, V_1)`: $\min_u\langle X^2\rangle = 1 + 2\langle N_1\rangle - 2\lvert\langle a_1a_2e^{-2i\varphi}\rangle\rvert = V_0 + V_1/N_0 + O(N_0^{-2})$ for a coherent drive $\lvert\alpha\rvert^2 = N_0$, $\Delta k = 2\chi N_0$, $g = \chi N_0 t$. |

With the Kerr terms, $V_0 = e^{-2g}$ and

$$V_1 = \tfrac14 e^{2g} + \tfrac{n_m}{2} + \big(2g^2 - 2(n_m + 1)g + \tfrac34\big)e^{-2g} - \big(\tfrac{n_m}{2} + 1\big)e^{-4g},$$

so $V \approx e^{-2g} + e^{2g}/4N_0$ at high gain, with minimum $V_{\min} \simeq N_0^{-1/2}$ at $e^{4g} \simeq 4N_0$. There the next order, $\approx 0.047\,e^{6g}/N_0^2$ by exact evolution, is of the same size, and the exact minimum is $1.20$–$1.25\,N_0^{-1/2}$ for $N_0 = 400$–$25600$.
