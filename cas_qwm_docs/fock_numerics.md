# Numerical and Fock-state Processing

## `cas_qwm.parametric_multimode.numeric`

Numerical evolution of given input states under the Hamiltonians of `TWMSolver` (down-conversion or state transfer) and `FWMSolver`, exact at any gain and depletion. The input can be any superposition of Fock states of the drive and the explicit weak modes (e.g. entangled, or over drive photon numbers), with coherent seeds and a drive in a Fock state $|N\rangle$ or a coherent state $|\alpha\rangle$ on top. The results are expectation values of symbolic operators, photon-number distributions and evolved [`FockState`](#fockstate--cas_qwmpattern_perturb)s. The names below are also exported by `cas_qwm`.

The weak modes are declared by

```python
Layout(processor, mismatch, collective=(), observed=True)
```

| Argument | Weak modes |
|---|---|
| `mismatch` | Sequence of phase mismatches $\Delta k$ by mode index $k$: `mismatch[0]` the degenerate mode `a_1_0`, `mismatch[k]` ($k \ge 1$) the pair `a_1_k`, `a_2_k` (state transfer: `a_0_k`, `a_1_k`); `None` declares no such mode. FWM and state transfer have no degenerate mode: a sequence not starting with `None` starts at $k = 1$. |
| `collective` | `(n_modes, mismatch)` of groups of vacuum pairs, each evaluated as one chain (any number of modes at the cost of one). |
| `observed` | `False`: one mode of the first collective group is the pair `a_1`, `a_2`, as after `assert_mode_number(n, partially=True, observed=False)`. |

The names are those of `assert_mode_number(n, partially=True, observed)`. The single-mode operators `a_1`, `a_2` of the processor act on the degenerate mode, or else on the first pair. In an expression in multimode notation the sums $\sum$ run over all modes; with numbered explicit modes they run over the collective groups (and the pair `a_1`, `a_2` with `observed=False`), and $n_m$ is their number of modes. In state transfer (`TWMSolver(dc=False)`, drive $a_2$) a pair keeps its photon number, so vacuum pairs do not evolve.

The evolution itself is computed by

```python
Evolution(layout, nlc, t, fock=None, seeds=None)
```

`nlc` is $\chi$, `t` the time or an array of times (the results then have a leading time axis). `fock` is the input `FockState` of the drive (`a_0`; state transfer: `a_2`) and declared modes; the declared modes it leaves out are in vacuum (product inputs: `FockState.tensor`), and its drive photons add to the drive of the evaluation. `seeds` puts declared modes in coherent states, e.g. `{'a_1_1': 2.0}`. The operators are those of `TWMSolver.get_sol` and `FWMSolver.sol_expr`. `workers` sets the number of processes for large evaluations (default: half the logical CPUs, at low priority; `1`: none); scripts need no `if __name__ == '__main__'` guard.

| Output | Description |
|---|---|
| `.expect(op, N=0, alpha=None)` | $\langle \text{op}\rangle(t)$ with the drive in $\lvert N\rangle$ or $\lvert \alpha\rangle$. `op = observable(w, layout)` converts a `WMWrapper` `w` built from `processor.init_ops` (multimode products `@`, single-mode products `*`). |
| `.distribution(chain=None, N=0, alpha=None, single=False)` | Probabilities of $0, 1, 2, \dots$ signal photons (state transfer: $a_1$ photons) of a chain (of pairs in all chains if `None`); `single=True`: of one mode of a collective group. |
| `to_fock(evolution, N=0, time=0)` | The evolved state as a `FockState` of the drive and the declared modes (no collective groups or strong coherent seeds). |
| `.edge_weight(N=0)` | An estimate of the numerical error (normally below $10^{-12}$). |

Operators can also be built directly from `K_plus(c)`, `K_minus(c)`, `K_0(c)`, `N_1(c)`, `N_2(c)`, `a_1(c)`, `a_2(c)` of chain `c` and `a_0`, `a_0_dag`, `N_0`; `layout.chains` lists the degenerate mode, the pairs by $k$, the pair `a_1`, `a_2`, then the collective groups. The remaining arguments of `Evolution` (`method`, `cutoff`, `tol`, `seed_nodes`, `max_dim`, `rtol`) and `nodes` of `expect` are numerical settings chosen automatically; they are described in the docstrings.

```python
>>> from cas_qwm import TWMSolver, FockState
>>> from cas_qwm.parametric_multimode.numeric import *
>>> p = TWMSolver().processor
>>> ops = p.init_ops
>>> lay = Layout(p, (None, 0.2), collective=[(20, 0.2)])   # a_1_1, a_2_1 (= a_1, a_2); Σ: 21 modes
>>> E = Evolution(lay, nlc=1e-3, t=15, seeds={'a_1_1': 1.0})
>>> E.expect(observable(ops['a_1'], lay), alpha=100)           # <a_1(t)>, g = 1.5
(0.998083...-1.498262...j)
>>> E.expect(observable(ops['a_1'].adjoint() @ ops['a_1'], lay), alpha=100)   # <Σ N_1(t)>
(50.304252...+0j)
>>> E.distribution(1, alpha=100, single=True)[:3]              # one unseeded mode
array([0.308502..., 0.213338..., 0.147527...])

>>> lay = Layout(p, (None, 0))
>>> psi = FockState(['a_0', 'a_1_1'], [], {(100, 1): 1})        # a_2_1 in vacuum
>>> E = Evolution(lay, nlc=0.02, t=1, fock=psi)
>>> to_fock(E)
FockState(a_0, a_1_1, a_2_1):
    0.961036 |100, 1, 0>
  - 0.268359j |99, 2, 1>
  - 0.064584 |98, 3, 2>
  + 0.0145827j |97, 4, 3>
  ...

>>> lay = Layout(p, (0,))                          # one degenerate mode in (|0> + |1>)/√2
>>> psi = FockState(['a_1_0'], [], {(0,): 2**-0.5, (1,): 2**-0.5})
>>> E = Evolution(lay, nlc=1e-2, t=10, fock=psi)
>>> E.expect(observable(ops['a_1'], lay), N=100)   # <a(t)>, drive |100>, g = 1
(0.769760...+0j)
```

## `FockState` — `cas_qwm.pattern_perturb`

```python
FockState(bs, fs, *states, ket=True, strict=True)
```

A superposition of Fock basis states of the boson modes `bs` and fermion modes `fs` (operators or names), stored as `{(n_b1, ..., n_f1, ...): coefficient}` with the modes sorted by name, like the `PF` keys. `states` are `(basis, coefficient)` pairs or `{basis: coefficient}` dicts; a shorter basis is padded with zeros. With `strict=True`, occupation numbers must be non-negative integers (at most 1 for fermions); symbolic ones are accepted unless they are known to be invalid. Fermion basis states are ordered as $(c_1^\dagger)^{n_1} (c_2^\dagger)^{n_2} \cdots |0\rangle$, which fixes the signs of fermion operators.

| Member | Description |
|---|---|
| `operate(operator)` | Apply an operator (`Expr` or `PF`) to the state; a bra is operated from the right, $\langle\psi\rvert  O = (O^\dagger \lvert \psi\rangle)^\dagger$. The state must contain every mode of the operator. |
| `inner_prod(other)` | Inner product of a bra and a ket; if both are kets (or bras), `other` is flipped first. |
| `tensor(*others)` | Tensor product with states of other modes (a mode in two factors is refused); the fermions of a later factor are created after the earlier ones. |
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
