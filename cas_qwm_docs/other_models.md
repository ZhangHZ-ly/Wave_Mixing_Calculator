# Other models

Models beyond multimode wave mixing with one strong drive, not used by the web calculator.

## Two strong inputs — `cas_qwm.twm_dual_stimulated`

Single-mode three-wave mixing $H = \hbar\chi(a_1 a_2 a_0^\dagger + a_1^\dagger a_2^\dagger a_0)$ in which **two inputs are strong** and one is weak: sum-frequency generation from a strong signal and idler (weak pump, `weak='p'`), or difference-frequency generation from a strong pump and one strong lower-frequency field (`weak='s'` or `weak='i'`). The leading order is the classical Jacobi elliptic solution; the solver computes the quantum corrections recursively, to any order. The derivation, the check of the first-order formulas of the original notes and the corrections to them are in [docs/dual_stimulated_twm.md](../docs/dual_stimulated_twm.md).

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

## High pump depletion — `cas_qwm.parametric_multimode.high_depletion`

Experimental, not developed further: down-conversion with $\Delta k = 0$ of a drive with a given initial photon number $N_0$ (Fock or coherent) and no drive loss.

- The symbolic part is lossless; the numerical layer functions also take an equal loss rate $\gamma$ of all weak modes.
- This lossy model does not match a usual optical parametric oscillator (continuously pumped in a cavity, with losses of all modes, observed in its steady state), the application it was meant for. So loss is covered up to layer $1$ and only for $n_m = 1$, and the all-order resummation of operators (rather than of $\langle N_1\rangle$) only to layer $0$.

Every term of a solution has the form $c\, g^j e^{k g}$ ($g = \chi t \sqrt{N_0}$) at a perturbative order $o$; it belongs to the *harmonic layer* $L = (o + 1 - k)/2$. Layer $0$ holds the terms $e^{2m g} N_0^{-m}$ of $a_0$ and $e^{(2m+1) g} N_0^{-m}$ of $a_1, a_2$, which are all of the same size when $e^{2g} \sim N_0$; layer $L$ is smaller by $N_0^{-L}$ (up to powers of $g$).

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
| `spectral_number(g, n0, n_m=1, drive='fock', nodes=24)` | $\langle N_1\rangle$ per weak mode for all passages, interference included (no loss, vacuum weak fields), from the spectral form of the drive chain: $n_m\langle N_1\rangle = \sum_{k,l}Q_{kl}\cos[(E_k-E_l)g]$, $E = t\sqrt{N_{\rm W}/N_0}$, levels, to leading order, $\Theta(t_k) = t_k\ln(8N_{\rm W}) - 2\arg\Gamma(\tfrac{n_m+it_k}{2}) = \pi(2k + N\bmod 2)$, $Q_{kl} = (-1)^{k-l}N_{\rm W}\,S(t_k-t_l)\sqrt{W_kW_l/\Theta'_k\Theta'_l} - \delta_{kl}W_k\,n_m/2$, $S(x) = \pi x/\sinh(\pi x/2)$, $W = \tfrac{2\pi}{\Theta'}\,\tfrac{2^{n_m-2}}{\pi\Gamma(n_m)}|\Gamma(\tfrac{n_m+it}{2})|^2e^{(n_m-t^2)/4N}$; levels and weights include their corrections of order $1/N^2$. `g` scalar or array. Error $O(1/N)$ photons, not growing with $g$ (exact chain: $1\times10^{-4}$ photons at $N = 1600$, $5\times10^{-4}$ at $N = 401$); milliseconds. `drive='coherent'`: Poisson average (Gauss–Charlier, `nodes` nodes) over both drive parities ($5\times10^{-4}$ photons at $N_0 = 400$). |
| `echo_dark_port(g, n0, n_m=1)` | Layer $0$ of the dark-port signal $\langle\sum_j N_{1j}\rangle/\delta^2$ of two stages sharing the drive with equal gains $g$ and signal phase $\pi+\delta$ between them ($\delta\ll1$, no loss). |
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
