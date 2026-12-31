# Other models

Models beyond multimode wave mixing with one strong drive, not used by the web calculator.

## Two strong inputs — `cas_qwm.twm_dual_stimulated`

Single-mode three-wave mixing $H = \hbar\chi(a_1 a_2 a_0^\dagger + a_1^\dagger a_2^\dagger a_0)$ in which **two inputs are strong** and one is weak: sum-frequency generation from a strong signal and idler (weak pump, `weak='p'`), or difference-frequency generation from a strong pump and one strong lower-frequency field (`weak='s'` or `weak='i'`). The leading order is the classical Jacobi elliptic solution; the solver computes the quantum corrections recursively, to any order. The derivation is in [dual_stimulated_twm.md](dual_stimulated_twm.md).

### Method

The strong fields are of order $-1$, the weak one of order $0$, and $\chi$ of order $1$. The leading order (order $-1$) is the classical solution in Jacobi elliptic functions; the quantum corrections are added order by order. Each correction is found in closed form: its coefficients are polynomials in $u$, Jacobi's epsilon function $E(u)$ and $\mathrm{sn}, \mathrm{cn}, \mathrm{dn}(u|m)$ with coefficients rational in $m$, so no numerical step is involved. The variables are the weak photon number $n = \hat N_w$ and two conserved strong quantities $L_X, L_Y$:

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
| `sol_opf(target, order)` | The same solution as an [OPF](pattern_perturb.md#opf---pattern-forms-grouped-by-order), with one PF per order and automatic accuracy propagation. |
| `sol_expr(target, order, explicit=True)` | SymPy expression accurate up to `order`. `explicit=True`: in number operators and $t$ (Jacobi functions of operator arguments); `explicit=False`: with the symbols `u`, `m`, `λ`, `n`, `sn`, `cn`, `dn`, `E`. |
| `apply(target, order, fock, chi_t)` | Numerical action on $\lvert n_0, n_1, n_2\rangle$ at $\chi t$ = `chi_t`; returns `{(n_0, n_1, n_2): amplitude}`. |
| `symbols()` | Expressions of $L_X, L_Y, m, n, u$ in number operators. |
| `residual(target, A, cap)` | Residual in $u$ units of a PF or OPF through `cap`, limited by the accuracy of the input. |
| `pe.clear_cache()` | Clear the expansion and product caches while retaining solved orders. |
| `expansion` | `EllipticExpansion` groups terms by operator key and truncates each coefficient to the required order. |
| `alg`, `pe` | The coefficient functions and an alias for `expansion`. The latter also supports the `PE` methods for mixed expressions. |

The recursion sets the unknown correction at order $k$ to zero. The known terms have no second derivative at that order, so only order $k-2$ of the right-hand side before multiplication by $\lambda^2$ is needed.

Each directional derivative for a strong-field shift raises the order by two. The weak-field shift is an exact substitution.

```python
>>> from cas_qwm import TWMDualSolver
>>> s = TWMDualSolver('p')
>>> A = s.sol_opf('s', 1)
>>> n_s = A.adjoint_mul(A)
>>> n_s.order
0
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

### Lamé equation in elliptic or hyperbolic functions — `cas_qwm.dsolve_lame`

`JACOBI` works with $s, c, d=\mathrm{sn}, \mathrm{cn}, \mathrm{dn}(u\mid m)$ and $E(u)=\int_0^u d(v)^2\,dv$, `HYPERBOLIC` with $S, C = \sinh u, \cosh u$ (the case $m = 1$, negative powers of $C$ allowed). Both are `LameFunctions` with the same members, and like terms are collected with $c^2=1-s^2$, $d^2=1-ms^2$ or $S^2 = C^2 - 1$. The module also exports the parameter symbol `m` and the corresponding coefficient `M`.

| Member | Description |
|---|---|
| `R` | The polynomials used for collecting terms, in the generators $(n, u, E, s, c, d, j)$ or $(n, u, S, C, j)$. |
| `red(f)`, `mul(f, g)` | Collect like terms, or multiply and collect in one step. |
| `diff_u(f)` | $\partial_u$. `JACOBI` also has $\partial_m$ (`diff_m`) and the cached $\partial_u^a\partial_m^b$ (`diff_um(f, a, b)`). |
| `at0(f)` | Value at $u = 0$. |
| `antideriv(f)`, `integrate0(f)` | Antiderivative in $u$ and $\int_0^u$; `ObstructionError` if the integral is outside the function set (e.g. $\int E\,du$, $\int\tanh u\,du$). |
| `LAME`, `lame(V)` | Closed-form fundamental solutions of the equations $y'' = V y$ that occur, keyed by $(\nu, h)$ for $V = \nu(\nu+1)m s^2 - h$, or by $(a, b)$ for $V = a - b/C^2$; lookup by $V$. |
| `solve_lame(V, S, y0, dy0)` | Solution of $y'' - V y = S$, $y(0) = y_0$, $y'(0) = y'_0$, by variation of constants. |
| `evaluate(f, values, m)` | Numerical value at the generator values and the parameter `m` (e.g. mpmath numbers). |

```python
>>> from cas_qwm.dsolve_lame import JACOBI, M
>>> n, u, E, s, c, d, j = JACOBI.R.gens
>>> y = JACOBI.solve_lame(2*M*s**2 - 1, c, 0, 0)       # y'' = (2m sn² - 1) y + cn, y(0) = y'(0) = 0
>>> y.as_expr()
E**2*c/(2*m**2 - 2*m) + E*c*u/m - E*d*s/(m**2 - m) + c*s**2/(2*m - 2) + c*u**2*(m - 1)/(2*m) - d*s*u/m
```

### Elliptic PF coefficients — `cas_qwm.jacobi.elliptic_algebra`

Functions of three number operators $(N_1, N_2, N_3)$ in the variables $L_X = \sum_k x_k N_k$, $L_Y = \sum_k y_k N_k$, $n = \sum_k z_k N_k$, with $m = \varepsilon L_X/L_Y$, $\lambda = L_Y^{-1/2}$ and $u = \chi t\sqrt{L_Y}$. Such a function is an **LSeries** `{p: f_p}` $= \sum_p \lambda^p f_p(u, m, n)$ with $f_p$ expressed in the functions above.

```python
EllipticAlgebra(nops, lx, ly, ln, eps=1)
```

| Member | Description |
|---|---|
| `N` | The number operators `nops` as LSeries. |
| `tail(f)` | The `PF` coefficient of an LSeries: `EllipticTail(id, N_1, N_2, N_3)`, a SymPy function of the number operators. `NumShift` (and therefore every `PF` product) shifts its arguments exactly, e.g. to `F3(N_0, -1 + N_1, N_2)`; its adjoint conjugates the series. |
| `to_ls(expr, maxp)` | LSeries of such a polynomial, truncated at $\lambda^{\text{maxp}}$. |
| `shift(f, dN, maxp)` | $f(N + \Delta N)$, truncated at $\lambda^{\text{maxp}}$. |
| `symbols(chi_t=None)` | $L_X, L_Y, m, n$ (and $u$) in the number operators. |
| `to_expr(f, chi_t=None, *, jacobi_args=None)` | Use `chi_t` for physical variables or `jacobi_args=(u, m)` for Jacobi functions that can be differentiated with respect to either argument. Omit both for compact symbols. |
| `evaluator(nvals, chi_t)` | Function giving the numerical value of an LSeries at given numbers of quanta. |

For a pattern key of order $b$, `solver.expansion.truncate(P, k)` keeps coefficient powers through $k-b$. `solver.expansion.by_order(P, k)` returns the same contributions grouped by total order. The shift is computed by repeatedly differentiating along the change in $(L_X,L_Y)$ at fixed time. Each derivative raises the power of $\lambda$ by two.

The module also provides the LSeries operations `ls_add`, `ls_mul` (truncated), `ls_scale` and `ls_map`.

```python
>>> from cas_qwm import PF, a_s
>>> from cas_qwm.op_pattern import BosonNum
>>> from cas_qwm.dsolve_lame import JACOBI
>>> from cas_qwm.jacobi import EllipticAlgebra, EllipticExpansion
>>> n, u, E, s, c, d, j = JACOBI.R.gens
>>> nops = [BosonNum(x) for x in ('a_0', 'a_1', 'a_2')]
>>> alg = EllipticAlgebra(nops, (1, 1, 0), (1, 0, 1), (1, 0, 0))   # weak pump
>>> from sympy import symbols, diff
>>> u0, m0 = symbols("u0 m0")
>>> f = alg.to_expr({0: c}, jacobi_args=(u0, m0))
>>> diff(f, u0)
-jacobi_dn(u0, m0)*jacobi_sn(u0, m0)
>>> expansion = EllipticExpansion(alg, {'a_1': -1, 'a_2': -1})
>>> A = PF({k: alg.tail({0: c}) for k in PF.from_val(a_s).table})  # a_1 cn(u|m)
>>> (A * A).table                                                  # exact shift (ids vary)
{((BP(a_1; 2),), ()): F0(N_(a_0), -1 + N_(a_1), N_(a_2))*F0(N_(a_0), N_(a_1), N_(a_2))}
>>> (t,) = expansion.truncate(A * A, 0).table.values()              # expanded up to order 0
>>> alg.to_expr(alg.to_ls(t, 2))
-sn**2 + λ**2*(E*cn*dn*sn/(2*m**2 - 2*m) + cn*dn*sn*u/(2*m) + sn**4/(2*m - 2) - sn**2/(2*m - 2)) + 1
```

## Second-harmonic generation — `cas_qwm.shg`

Single-mode $H = \frac{\hbar\chi}{2}(a_1^2 a_0^\dagger + a_1^{\dagger 2} a_0)$ with a **strong fundamental** $a_1$ (order $-1$) and a weak input of the second harmonic $a_0$ (order $0$). With the conserved $L = \hat N_1/2 + \hat N_0$, $u = \chi t\sqrt L$ and $\lambda = L^{-1/2}$, the leading order is

$$a_1 \to \frac{a_1}{\cosh u}, \qquad a_0 \to -\frac{i\lambda}{2}\tanh u\; a_1^2 .$$

The corrections follow from the recursion of `TWMDualSolver` at $m = 1$, where the Jacobi functions become hyperbolic: the coefficients are polynomials in $u$, $\sinh u$, $\cosh^{\pm1} u$ and $n = \hat N_0$.

`SHGSolver()` has the methods of [`TWMDualSolver`](#twmdualsolver), with these differences:

- `target` is `0` ($a_0$) or `1` ($a_1$); Fock states are `(n_0, n_1)`.
- `symbols()` gives $L$, $n$ and $u$; `explicit=False` writes the result in `λ`, `u`, `n`.

`exact_shg_apply(target, (n_0, n_1), chi_t)` is the exact numerical reference.

```python
>>> from cas_qwm import SHGSolver
>>> s = SHGSolver()
>>> s.sol_expr(0, 0, explicit=False)     # second harmonic, accurate up to the first correction
λ**4*(-u*sinh(u)/(8*cosh(u)) + 1/8 - 1/(8*cosh(u)**2))*Dagger(a_0)*BP(a_1; 4) - I*λ*sinh(u)*BP(a_1; 2)/(2*cosh(u)) + (-u*sinh(u)/(2*cosh(u)) + 1/2 + 1/(2*cosh(u)**2))*a_0
```

**Range of validity.** The expansion parameter is $e^u/\sqrt{N_1}$. The solution therefore covers nearly complete conversion (at $N_1 = 3200$, $u = 3$ only 1 % of the fundamental is left), but not the later return of the energy to the fundamental. Errors $\|(a_1^\text{exact} - a_1^\text{pert})|0, N_1\rangle\|/\sqrt{N_1}$ for $N_1 = 3200$:

| $u$ | $e^u/\sqrt{N_1}$ | order $-1$ | $0$ | $1$ | $2$ | $4$ |
|---|---|---|---|---|---|---|
| 1 | 0.05 | 5.2e-3 | 6.0e-5 | 1.0e-6 | 1.6e-8 | 1.1e-11 |
| 3 | 0.36 | 6.3e-2 | 1.8e-3 | 2.8e-4 | 1.8e-5 | 2.7e-7 |
| 4 | 0.97 | 1.7e-1 | 8.1e-3 | 4.8e-3 | 5.1e-4 | 5.0e-5 |
| 5 | 2.6 | 4.1e-1 | 7.5e-2 | 7.3e-2 | 2.8e-2 | 1.6e-2 |

A strong pump at the second-harmonic frequency (degenerate down-conversion) is covered by `TWMSolver` with [`assert_mode_number(degenerate=True)`](wave_mixing.md).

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
| Tavis–Cummings $g(aJ_+ + a^\dagger J_-)$, `Schwinger(a_p, a_i)`, cavity `a_s` | TWM $g(a_0^\dagger a_1a_2 + \mathrm{h.c.})$; the inverted state $\lvert j, j\rangle$ is the Fock pump $\lvert 2j\rangle$ (`numeric.Layout(processor, (None, 0))` with `N=2j`); cavity detuning = phase mismatch |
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

## High pump depletion — `cas_qwm.parametric_multimode.high_depletion`

Experimental: down-conversion with $\Delta k = 0$ of a drive with a given initial photon number $N_0$ (Fock or coherent), vacuum weak fields, no drive loss.

- Moments are computed per drive sector $N$ as exact series in $1/N$ (an algebra of chain operators), resummed into harmonic layers, and averaged over the Poisson photon number for a coherent drive.
- Observables: `'n1'` is $\langle\sum_j N_{1j}\rangle$ (per mode in the user functions); `'a0'` is the sector amplitude $f_N = \langle N\rvert e^{iHt}a_0e^{-iHt}\lvert N+1\rangle/\sqrt{N+1}$, whose Poisson average is $\langle a_0\rangle/\alpha$.
- Loss: an equal loss rate $\gamma$ of all weak modes, for `'n1'` up to layer $1$ and only for $n_m = 1$. This model is not a usual optical parametric oscillator (continuously pumped in a cavity, all modes lossy, steady state).

Use `signal_number` and `drive_amplitude` around the **first depletion**. The finite layer expansion can exceed the photon budget near a return. For later peaks use `spectral_number` (signal, no loss) or `chain_moment` (signal or drive amplitude, no loss).

### First depletion and exact references

Every term of a sector series has the form $c\, g^p e^{2Kg} N^{-j}$ ($g = \chi t \sqrt{N}$) and belongs to the *harmonic layer* $L = j + d - K$ ($d = 1$ for `'n1'`, $0$ for `'a0'`). With $\theta = e^{2g}/(16N)$ all terms of one layer are of the same size, and layer $L$ is smaller than layer $0$ by $N^{-L}$ (up to powers of $g$).

| Name | Description |
|---|---|
| `exact_series(J, n_m=1, loss=0, observable='n1')` | The exact coefficients $[f_0, \dots, f_J]$ of a sector moment $\sum_j N^{-j} f_j(g)$, each `{(e, p): c}` for the terms $c\, g^p e^{e g}$; `loss` $= \varepsilon$ rational (`'n1'`, $n_m = 1$). Cached with the layer coefficients: without loss about $1.4$ s for $J = 8$ and $8$ s for $J = 12$; with loss seconds up to $J = 6$, about $1.5$ min for $J = 8$. |
| `layer_coefficients(loss=0, n_m=1, layers=2, observable='n1')` | The coefficients of layers $1, \dots,$ `layers` (up to $4$; $1$ with loss) as `{'poly': {(l, p, m): κ}, 'explicit': {(l, K, p): c}}` (below). Computed from `exact_series` on first use (layers $1$–$2$ under $1$ s, layer $3$ about $6$ s, layer $4$ about $20$ s; with loss about $10$ s for layer $1$) and cached; with loss interpolated in $\varepsilon$ from the grid $\varepsilon = k/40$. |
| `layer_cumulants(layers=2, observable='n1')` | $[c_1, \dots, c_{\rm layers}]$, sympy polynomials in `n`, `g`, `n_m` (no loss): $\ln\big(1 + \sum_l N^{-l}P_l\big) = \sum_l N^{-l}c_l$ at the harmonic $\theta^n$, $P_l$ the `'poly'` part of layer $l$ with $\theta^m G^{(m)} \to n(n-1)\cdots(n-m+1)$. $c_l$ has total degree $\le l + 1$ in $(n, n_m)$; it is interpolated from $n_m = 1, \dots, l + 2$ and checked on $n_m = l + 3$. |
| `set_layer_cache(path=None, workers=None)` | Directory of the cached coefficients and series (default `cache/high_depletion/` in the project root, or `cas_qwm/high_depletion/` in the user cache directory (`%LOCALAPPDATA%`, `~/.cache`) for a copy in site-packages; `False`: memory only) and the number of processes computing them. |
| `signal_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24)` | $\langle N_1\rangle$ per mode (float), layers $0, \dots,$ `layers` (default $2$ without loss, up to $4$; $1$ with loss); `loss` $= \varepsilon = \gamma/(\chi\sqrt{N_0})$. `drive='fock'`: the drive $\lvert n_0\rangle$; `'coherent'`: $\lvert\alpha\rvert^2 = n_0$, averaged over the drive photon number by a Gauss–Charlier quadrature with `nodes` nodes, each sector with the clock $g\sqrt{N/n_0}$. |
| `drive_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24)` | $\langle N_0\rangle = N_0 - n_m\big(\langle N_1\rangle + \varepsilon\int_0^g \langle N_1\rangle\, dg'\big)$ (exact balance) with $\langle N_1\rangle$ from `signal_number`. |
| `drive_amplitude(g, n0, n_m=1, layers=None, nodes=24)` | $\langle a_0\rangle/\alpha$ for the coherent drive $\lvert\alpha\rvert^2 = n_0$ (no loss), layers $0, \dots,$ `layers` (default $2$, up to $4$) of $f_N$ averaged as in `signal_number`. Layer $0$ is $F(\theta) = \langle(1-\theta X)/(1+\theta X)\rangle$, $X\sim\Gamma(n_m, 1)$. |
| `difference_nrf(g, n0, n_m=1, loss=0, efficiency=1, layers=None)` | Noise reduction factor $\mathrm{Var}(N_{1j} - N_{2j}) / \langle N_{1j} + N_{2j}\rangle$ of one pair: the exact relation $\tfrac{d}{dg}\mathrm{Var} = \varepsilon\,(\langle N_{1j} + N_{2j}\rangle - 2\,\mathrm{Var})$ evaluated with `signal_number`; `efficiency`: detection efficiency $\eta$. |
| `echo_dark_port(g, n0, n_m=1)` | Layer $0$ of the dark-port signal $\langle\sum_j N_{1j}\rangle/\delta^2$ of two stages sharing the drive with equal gains $g$ and signal phase $\pi+\delta$ between them ($\delta\ll1$, no loss). |
| `echo_fisher(g, n0, n_m=1)` | Layer $0$ of the quantum Fisher information of $\delta$ in the same scheme, $4\,\mathrm{Var}\,\hat N_1(g)$. |
| `chain_moment(g, n0, n_m=1, drive='fock', observable='n1')` | Exact reference (no loss): $\langle N_1\rangle$ per mode or, for `'a0'`, $f_N$ (`'fock'`; $\langle a_0\rangle = 0$ for a Fock drive) and $\langle a_0\rangle/\alpha$ (`'coherent'`), from the evolution on the drive-pair chain (Poisson sum of sectors for `'coherent'`). `g` scalar or array. |
| `taylor_moment(g, n0, n_m=1, drive='fock', observable='n1', order=16)` | The same as `chain_moment` from the exact Taylor series in $\chi t$ truncated after order `order`: polynomials in $N$, for `'coherent'` averaged exactly over the Poisson drive. Converges for every `g`, but needs `order` $\gg g\, n_0$. |

Layer $0$ of the operators is $a_0 \to a_0(1 - z)/(1 + z)$, $a_{1,2} \to e^g c_{1,2}/(1 + z)$, $z = e^{2g}\hat C/(4N_0)$, with commuting seeds $c_j$ and $\hat X = 4\hat C = 4\sum_j c_j^\dagger c_j \sim \Gamma(n_m, 1)$ in the vacuum. So for vacuum weak fields $\langle N_1\rangle = 4 N_0\, \theta^{-n_m}\, U(n_m + 1, n_m, 1/\theta)$ ($U$: Tricomi's confluent hypergeometric function).

With the loss rate $\gamma$ on every weak mode, layer $0$ keeps this form with $\lambda = 1 - \varepsilon/2$, $e^{g} \to e^{\lambda g}$, $\langle c_j^\dagger c_j\rangle = 1/(4\lambda)$ (amplified Langevin noise) and $a_0 \to a_0\,[\varepsilon/2 + \lambda(1 - z)/(1 + z)]$; then $\langle N_1\rangle = 4\lambda^2 N_0\, \theta^{-n_m} U(n_m + 1, n_m, 1/\theta)$ with $\theta = e^{2\lambda g}/(16\lambda^3 N_0)$.

Layer $l \geq 1$ of a sector moment is

$$N^{d-l}\Big[\sum_{p,m} \kappa_{lpm}\, g^p\, \theta^m G^{(m)}(\theta) + \sum_{K,p} c_{lKp}\, g^p\, (16\lambda^3\theta)^K\Big],\qquad m \leq 2l,$$

with $G$ layer $0$ over $N^d$ ($4 n_m\lambda^2\theta^{-n_m}U(n_m + 1, n_m, 1/\theta)$ for `'n1'`, $F$ for `'a0'`; every $\theta^m G^{(m)}$ is a combination of $U$ functions) and finitely many explicit harmonics $K$. With loss, layer $1$ of `'n1'` also contains $\tfrac12\,\mathbb{E}_X[S(\theta X, g)]$, $X \sim \mathrm{Exp}(1)$, where $S$ is the second-order truncated-Wigner shift of $N_1 + N_2$ along the classical lossy orbit (evaluated numerically). Without loss, layer $1$ of `'n1'` is $G + (g - 1)\,\theta G' + \tfrac14\theta^2 G'' - \tfrac12$ for $n_m = 1$; the error after layer $L$ is of order $N_0^{-L}$ photons (times powers of $\ln N_0$), and $N_0^{-L-1}$ for $\langle a_0\rangle/\alpha$.

```python
>>> from cas_qwm.parametric_multimode.high_depletion import signal_number, drive_amplitude, chain_moment
>>> signal_number(3.0, 400, layers=0)          # exact evolution: 81.37...
80.88...
>>> signal_number(3.0, 400, drive='coherent')
81.37...
>>> drive_amplitude(3.0, 400, layers=3), chain_moment(3.0, 400, drive='coherent', observable='a0')
(0.886854..., 0.886854...)
>>> signal_number(4.0, 100, loss=0.5, layers=0)   # exact density matrix: 40.578
39.69...
>>> signal_number(4.0, 100, loss=0.5)
40.589...
```

### Returns and interference

The signal has successive peaks near $(2m+1)L_0$, where $L_0=\ln(16N_0)/2$. The leading tail of harmonic $n$ from passage $m$ starts at layer $2mn$. A finite set of layers captures only a few terms of the return. Both methods below assume vacuum weak modes and no loss. They take a scalar or array of gains and return the signal number **per mode**.

| Function | Use |
|---|---|
| `spectral_number(g, n0, n_m=1, drive='fock', nodes=24)` | Sum over discrete levels with interference. Use for overlapping peaks. Phase errors accumulate at long times. |
| `passage_number(g, n0, n_m=1, drive='fock', passages=3, nodes=24)` | Add packets $m=0,\ldots,P-1$ with $P=$ `passages` and a mirror term, omitting cross terms. Increase `passages` to include later peaks. |
| `passage_density(m, n_m=1)` | Return $(u,\rho_m)$, the grid and normalized leading delay density, $X=e^{2u}$. |
| `passage_moments(m, K, n_m=1, correction=False)` | Exact seed moments for powers $0$ through $K$. With `correction=True` return the coefficients of $1/N$ alone. |

For a coherent drive, both approximations average sector clocks by Gauss–Charlier quadrature. The spectral sum also averages the two parity branches equally. This approximation is intended for large occupations. For small pumps or to check late phases, compare with `chain_moment`.

```python
>>> import numpy as np
>>> from cas_qwm.parametric_multimode import high_depletion as hd
>>> g = np.array([1, 3, 5]) * np.log(16 * 400) / 2
>>> hd.spectral_number(g, 400).round(4).tolist()
[308.7543, 193.6105, 87.123]
>>> hd.passage_number(g, 400).round(4).tolist()
[308.7543, 193.5369, 87.3182]
>>> bool(np.max(abs(hd.chain_moment(g, 400) - hd.spectral_number(g, 400))) < 1e-7)
True
```

### Exact moments and spectral coefficients

Here $H$ is the chain Hamiltonian divided by the sector gain scale and $\hat p$ counts **all** pairs. A moment polynomial is a dictionary mapping the power of $1/N$ to a `Fraction`. Missing coefficients are zero.

| Function | Result |
|---|---|
| `chain_moments(order, n_m=1)` | List of $\langle 0\vert H^{2j}\vert 0\rangle$ for $j=0,\ldots,J$ with $J=$ `order`. |
| `two_time_moments(order, n_m=1)` | Dictionary indexed by $(a,b)$ for $\langle 0\vert H^a\hat p H^b\vert 0\rangle$ with $a+b$ even and at most `order`. |
| `spectral_coefficients(n_m=1, order=4)` | `shift`, `log_weight`, `phase` and `diagonal` dictionaries. Each key $(k,d)$ denotes the coefficient of $N_{\rm W}^{-k}\omega^d$, with $N_{\rm W}=N+(n_m+1)/2$. |
| `spectral_weights(n_m=1, order=5)` | Log-weight coefficients alone, through order five. |

The chain moments determine the frequency shift and log weight by exact polynomial matching. The phase remainder and diagonal shift use previously derived zero-mode and two-time formulas. The fourth-order phase uses $Q_4=0$ for the additional kernel correction. For one and two mode pairs, fifth-order two-time moments, harmonic layers and the zero mode uniquely give this value within the symmetric even polynomial ansatz of total degree at most six. For other mode counts it remains an assumption. The fifth-order weight does not increase the order of `spectral_number`. The lossless first-layer field formulas are research results in the Chinese notes (§1.6) and have no public operator API.
