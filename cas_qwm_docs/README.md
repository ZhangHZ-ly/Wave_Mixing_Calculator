# `cas_qwm` — Python API Reference

**`cas_qwm`** (*Computer Algebra System for Quantum Wave Mixing*) is a SymPy-based library for symbolic calculations with canonical operators in quantum mechanics and quantum optics. It is the engine behind the web calculator described in the [main README](../readme.md).

It provides the following capabilities:

1. **Operator patterns** — products of boson / fermion operators of the same mode are collected into a single object, and boson patterns are rewritten in terms of number operators as far as possible.
2. **Pattern form and perturbative expansion** — any expression is reordered into a unique *pattern form*, enabling equality tests and fast algebra in the non-commutative operator algebra; expressions can be Taylor-expanded up to a given perturbative order, where the order of every symbol / operator is user-defined.
3. **Multimode wave mixing** — Heisenberg-picture solutions of three- and four-wave mixing, solved order by order in the pump depletion, together with an algebra for the resulting multimode operator expressions.
4. **Exact numerical evolution** — evolution of given Fock or coherent input states at any gain and depletion, with symbolic observables and `FockState` inputs / outputs.
5. **Open systems and collective spins** — steady states from the adjoint Lindbladian (the OPO in $1/N_{\rm th}$), and collective spins written in Schwinger bosons.

All examples of this reference were run with SymPy 1.14 from the repository root.

## Contents

- [Installation and import](#installation-and-import) · [Quick start](#quick-start) · [Architecture](#architecture) · [Printing conventions](#printing-conventions) · [Exported names](#exported-names)
- [`cas_qwm.op_pattern`](op_pattern.md): single-mode operator patterns
- [`cas_qwm.pattern_perturb`](pattern_perturb.md): pattern form and perturbative expansion
- [`cas_qwm.parametric_multimode`](wave_mixing.md): wave-mixing solvers, `WMWrapper`, cascaded stages, grouped evaluation, FWM second order
- [`cas_qwm.parametric_multimode.numeric`](fock_numerics.md): exact numerical evolution, Fock states (`FockState`)
- [Other models](other_models.md): two strong inputs, OPO steady state, collective spins, high pump depletion

## Installation and import

`cas_qwm` depends on SymPy; some numerical modules also need NumPy and SciPy:

```bash
pip install sympy==1.14.0
pip install numpy==2.5.5 scipy==1.18.1   # only for the modules below
```

| Module | Also needs |
|---|---|
| `parametric_multimode.grouped_evaluation` | NumPy |
| `parametric_multimode.numeric`, `parametric_multimode.high_depletion` | NumPy, SciPy |

They are loaded on first use, so the rest of the package works without them.

Run Python from the repository root (or add it to `PYTHONPATH`), or copy the package into another environment with `python install_cas_qwm.py <env>` (a venv or conda directory, or its Python executable; run it again to update the copy, `--uninstall` deletes it, `--move` deletes the source package once the copy is checked). Then import from the package:

```python
import cas_qwm
from cas_qwm import BosonPat, BosonNum, FermionPat, redo_mul, pf, PF, PE, TWMSolver
```

The package uses lazy loading ([PEP 562](https://peps.python.org/pep-0562/)): a submodule is only imported when one of its names is first accessed. Importing `cas_qwm.op_pattern` patches SymPy so that powers of `BosonOp` / `FermionOp` become `BosonPat` / `FermionPat` objects, and so that `Dagger` works on sums / integrals with limits.

## Quick start

A tour of the three layers, from operator products to an expectation value of a wave-mixing process:

```python
>>> from sympy.physics.quantum.boson import BosonOp
>>> from sympy.physics.quantum.dagger import Dagger
>>> from cas_qwm import redo_mul, pf, TWMSolver
>>> a = BosonOp('a')
>>> redo_mul(a*Dagger(a)*a)                    # layer 1: one pattern of the mode a
BP(a; 1, 1, 1)
>>> pf(a*Dagger(a)*a)                          # layer 2: its pattern form
a*N_(a)
>>> pf(a*Dagger(a) - Dagger(a)*a)              # equal pattern forms prove identities: [a, a†] = 1
1
>>> s = TWMSolver(dc=True)                     # layer 3: down-conversion
>>> a0, a1, a2 = s.get_sol(0)                  # undepleted pump
>>> (a1.adjoint() @ a1).eval_vacuum(['a_1', 'a_2']).eval_coherent().expr
n_m*sinh(_t*χ*Abs(alpha_0))**2
```

The result is the total signal photon number $n_m \sinh^2 g$, $g = \chi t|\alpha_0|$, for a coherent pump and vacuum signal and idler. The pump depletion at order $1$, against the exact numerical evolution of one mode pair ($|\alpha_0| = 20$, $g = 1$):

```python
>>> from sympy import Rational
>>> from cas_qwm import t_, nlc, nm
>>> from cas_qwm.parametric_multimode import alpha_0
>>> from cas_qwm.parametric_multimode.numeric import Evolution, Layout, observable
>>> a0, a1, a2 = s.get_sol(1)
>>> n0 = (a0.adjoint() @ a0).eval_vacuum(['a_1', 'a_2']).eval_coherent(1).expr
>>> n0
-n_m*sinh(_t*χ*Abs(alpha_0))**2 + Abs(alpha_0)**2
>>> n0.subs({nm: 1, alpha_0: 20, nlc: Rational(1, 100), t_: 5}).evalf()     # 400 - sinh(1)**2
398.618902154458
>>> ops, lay = s.processor.init_ops, Layout(s.processor, (None, 0))
>>> E = Evolution(lay, nlc=0.01, t=5)
>>> E.expect(observable(ops['a_0'].adjoint() @ ops['a_0'], lay), alpha=20).real
398.621368...
```

The difference, $2.5\times10^{-3}$ photons, is of relative order $1/|\alpha_0|^2$, the next order.

## Architecture

The package is organised in three layers; each layer only depends on the ones above it.

| Layer | Module | Content |
|---|---|---|
| 1 | `cas_qwm.op_pattern` | Single-mode operator patterns (`BosonPat`, `FermionPat`), number operators (`BosonNum`), number shifts and commutators. |
| 2 | `cas_qwm.pattern_perturb` | Pattern-form reordering (`pf`), the `PF` algebra, perturbative expansion (`PE`). |
| 3 | `cas_qwm.parametric_multimode` | The `sym_sol_wrapped` subpackage: multimode operators, wave-mixing processors (`WMProcessor`), solvers (`TWMSolver`, `FWMSolver`) and the `WMWrapper` algebra, re-exported by `parametric_multimode` together with the ODE helpers (`TimePolys`, `p2s`, `dsolve_pm1`, `dsolve_pm2`); the `numeric` subpackage for the exact numerical evolution of given states; the experimental `high_depletion` subpackage (loaded on first use). |
| – | `cas_qwm.jacobi`, `cas_qwm.twm_dual_stimulated` | Jacobi functions and the expansion of shifted `PF` coefficients by operator key. `TWMDualSolver` applies them to single-mode three-wave mixing with two strong inputs. |
| – | `cas_qwm.dsolve_lame` | Closed-form Lamé solver in Jacobi or hyperbolic functions, used by `TWMDualSolver` and `SHGSolver`. |
| – | `cas_qwm.shg` | `SHGSolver`: second-harmonic generation from a strong fundamental, the same recursion in hyperbolic functions. |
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

## Exported names

Every name below can be imported directly from `cas_qwm`.

| Module | Names |
|---|---|
| `op_pattern` | `BosonNum`, `BosonPat`, `NumShift`, `apply_num_shift`, `FermionPat`, `UidCommutator`, `extract_modes`, `check_num`, `in_boson_num`, `mul_pattern`, `redo_mul` |
| `pattern_perturb` | `BSC`, `FSC`, `PF`, `pf`, `pf_add`, `PF0`, `PF1`, `PE`, `perturb_rec`, `FockState` |
| `parametric_multimode` (`sym_sol_wrapped`) | `a_p`, `a_s`, `a_i`, `t_`, `nlc`, `pm`, `nm`, `gain`, `g_hat`, `p2s`, `dsolve_pm1`, `dsolve_pm2`, `MultimodeCOP`, `MultimodeNum`, `MultimodeNum2`, `WMProcessor`, `twm_processors`, `fwm_processor`, `vac_pf`, `WMWrapper`, `WMSolver`, `TWMSolver`, `FWMSolver` |
| `parametric_multimode.high_depletion` | `exact_series`, `layer_coefficients`, `layer_cumulants`, `set_layer_cache`, `signal_number`, `drive_number`, `drive_amplitude`, `difference_nrf`, `echo_dark_port`, `echo_fisher`, `chain_moment`, `taylor_moment` (only from `cas_qwm.parametric_multimode.high_depletion`) |
| `parametric_multimode.numeric` | `Evolution`, `Layout`, `observable`, `to_fock` (loaded on first use) |
| `parametric_multimode.grouped_evaluation` | `curves`, `surface`, `Curves`, `Surface`, `U`, `V` (only from this module) |
| `jacobi` | `jacobi_sn`, `jacobi_cn`, `jacobi_dn`, `jacobi_epsilon` |
| `twm_dual_stimulated` | `TWMDualSolver`, `exact_fock_apply` |
| `shg` | `SHGSolver`, `exact_shg_apply` |
| `opo` | `AdjointLindblad`, `stationary_moments`, `OPO` |
| `schwinger` | `Schwinger` |

Further functions (e.g. `pattern_form`, `is_pattern_form`, `bn_simp` in `cas_qwm.pattern_perturb.pattern_form`) can be imported from their submodules.
