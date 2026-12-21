# `cas_qwm.parametric_multimode.numeric`

Numerical evolution of given input states under the down-conversion Hamiltonian of `TWMSolver` or the Hamiltonian of `FWMSolver`, exact at any gain and depletion. The drive is in a Fock state $|N\rangle$ or a coherent state $|\alpha\rangle$; the weak modes are in Fock states, superpositions or coherent states. The results are expectation values of symbolic operators, photon-number distributions and evolved [`FockState`](#fockstate--cas_qwmpattern_perturb)s. The names below are also exported by `cas_qwm`.

The weak modes are given as a list of *chains*:

| Chain | Weak modes |
|---|---|
| `pair(n1=0, n2=0, mismatch=0)` | One signal / idler pair with its own input $\lvert n_1, n_2\rangle$ and phase mismatch $\Delta k$. |
| `degenerate(n=0, mismatch=0)` | One degenerate mode (signal = idler) with its input $\lvert n\rangle$. |
| `collective(n_modes, mismatch=0)` | `n_modes` pairs in vacuum with a common $\Delta k$, evaluated together (any number of modes at the cost of one). |

`Layout(processor, chains, observed=True)` names the modes of the explicit chains as `assert_mode_number(n, partially=True, observed)` does: the pairs `a_1_k`, `a_2_k` ($k = 1, 2, \dots$ in their order), a degenerate mode `a_1_0`. The single-mode operators `a_1`, `a_2` of the processor are the degenerate mode, or else the first pair; with `observed=False` they are the first pair itself, which keeps the names `a_1`, `a_2`.

In an expression in multimode notation the sums $\sum$ run over all chains; after `assert_mode_number(n, partially=True, observed)` ($n$ the number of numbered explicit chains) they run over the collective chains, plus the pair `a_1`, `a_2` with `observed=False`, and $n_m$ is their number of modes.

`initial_state(layout, fock=None, seeds=None)` gives the input arguments of `Evolution`: `fock` is a `FockState` of the drive `a_0` and the explicit modes (default: their vacuum), `seeds` puts explicit modes in coherent states, e.g. `{'a_1_1': 2.0}`. Drive photons given in `fock` add to the drive of the evaluation.

The evolution itself is computed by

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

## `FockState` — `cas_qwm.pattern_perturb`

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
