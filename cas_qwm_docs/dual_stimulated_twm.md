# Two strong inputs: conservation laws and the higher-order recursion

The derivation behind `TWMDualSolver` (`cas_qwm/twm_dual_stimulated.py`; API in the "Two strong inputs" section of [other_models.md](other_models.md)): single-mode three-wave mixing with two strong inputs and one weak one, solved to any order by a recursion built from the conservation laws. Notation: $H' = a_s a_i a_p^\dagger + a_s^\dagger a_i^\dagger a_p$, $\dot a = i\chi[H', a]$; in the code, $a_p = a_0$, $a_s = a_1$, $a_i = a_2$.

---

## 1. First order from the conservation laws

Classically, with $u(t) = |A_p(t)|^2$:

- **Manley–Rowe:** $|A_s|^2 = m_s - u$, $|A_i|^2 = m_i - u$.
- **Energy:** $\mathrm{Im}(A_s^*\dot A_s) = -\chi H/2$, which gives the phase velocity $\dot\varphi_s = -\chi H/[2(m_s - u)]$.
- **Cubic first integral:** $\dot u^2 = \chi^2[4u(m_s - u)(m_i - u) - H^2]$. Its solution with $u(0) = 0$, $H = 0$ is $u = m_s\,\mathrm{sn}^2(\chi t\sqrt{m_i}\,|\,m_s/m_i)$, the zeroth order.

To first order in the weak field the roots of the cubic do not move. Only two effects remain:

- a time shift $t_0 = -iF_0/(2\chi m_s m_i)$, with $F = A_sA_iA_p^* - \text{c.c.}$;
- the phase $-\tfrac{\chi H}{2}\int dt/(m_s - u)$.

The first order is classical, since commutators only enter at relative order 2. For a weak pump, with $u = \chi t\sqrt{N_i}$, $m = N_s/N_i$, $S, C, D = \mathrm{sn}, \mathrm{cn}, \mathrm{dn}(u|m)$ and $E = E(u|m) = \int_0^u \mathrm{dn}^2$ (Jacobi epsilon), this gives ($F a_s = H' a_s - 2N_s a_i^\dagger a_p$ turns the time shift into the second terms):

$$a_s(t) = C a_s - \frac{i}{\sqrt{N_i}} S D\, a_i^\dagger a_p - \frac{i H'}{2N_i^{3/2}}\left[\frac{C(u - E)}{m} + \frac{SD - EC}{1-m}\right] a_s,$$

$$a_i(t) = D a_i - \frac{i}{\sqrt{N_i}} S C\, a_s^\dagger a_p - \frac{i H'}{2N_i^{3/2}}\,\frac{ED - SC}{1-m}\, a_i,$$

$$a_p(t) = C D a_p - \frac{i}{\sqrt{N_i}} S\, a_s a_i - \frac{H'}{2N_i^{2}}\,\frac{S(u - E)}{m}\, a_s a_i.$$

The phase integral of $a_s$, $C(t)\int_0^t S^2(1 + 1/C^2)\,d\tau$, diverges as soon as $t$ passes the first zero of $C$ ($u = K(m)$); its finite value is the analytic continuation $\int \mathrm{nc}^2 = [(1-m)u - E + \mathrm{dn}\,\mathrm{sc}]/(1-m)$, which times $C$ is regular and gives the bracket above. The integral of $a_i$ is regular ($D > 0$), with $\int_0^u(\mathrm{sn}^2 + \mathrm{sd}^2) = (E - \mathrm{sn}\,\mathrm{cd})/(1-m)$.

A weak signal (or idler) needs no separate formulas: by the imaginary-modulus transformation, $\mathrm{sd}, \mathrm{cd}, \mathrm{nd}(\sqrt{1+k}\,u\,|\,\tfrac{k}{1+k}) = \sqrt{1+k}\,\mathrm{sn}, \mathrm{cn}, \mathrm{dn}(u\,|\,{-k})$, so it is the weak-pump solution with $m = -N_p/N_i$ and the roles of the fields exchanged. The solver uses this form.

## 2. Higher orders

**The backward equation alone is not a recursion.** In the Heisenberg equation written with $H'$ at $t = 0$ (on the left, a commuting label $h$), the shift $[k]$ ($N_{s,i} \to N_{s,i} + k$, $N_p \to N_p - k$) conserves $M_s = N_s + N_p$ and $M_i = N_i + N_p$ and acts only on $n_p$. Since $H'$ is linear in the weak field, $h \sim L$ multiplies an exact $n_p$-difference, so the equation at relative order $k$ contains the $n_p$-dependent part of order $k+1$.

**The conservation laws close the system.** They are *forward* relations between operators at the same time. From the Heisenberg equations,

$$\ddot a_s = \chi^2(N_p - N_i)(t)\,a_s(t),\qquad \ddot a_p = -\chi^2(N_s + N_i + 1)(t)\,a_p(t).$$

Substituting $N_p(t) = M_s - a_s^\dagger(t)a_s(t)$, $N_i(t) = M_i - N_p(t)$, etc., gives one closed equation per field:

$$\ddot a_s = \chi^2[(2M_s - M_i)\,a_s - 2a_s^\dagger a_s a_s](t),\quad \ddot a_i = \chi^2[(2M_i - M_s)\,a_i - 2a_i^\dagger a_i a_i](t),\quad \ddot a_p = \chi^2[-(M_s + M_i + 1)\,a_p + 2a_p^\dagger a_p a_p](t).$$

Here $M_{s,i}$ are the conserved operators, placed on the left; these equations are equivalent to energy conservation together with Manley–Rowe. Expanding them by orders gives a **triangular recursion**: order $k$ obeys the variational equation of the classical Jacobi solution, with a source equal to the order-$k$ residual of the lower orders. Products are evaluated exactly in pattern form, so the quantum (commutator) corrections enter automatically from relative order 2 on. The backward equation remains a consistency check.

**Structure of the variational equation.** Write $\delta = \sum_K g_K K$ over pattern keys $K$. The term $a_0^2\delta^*$ pairs $K$ with $K' = T^2K^\dagger$, where $T$ is the leading tail. The combinations $P, Q = g_K \pm r\,g_{K'}^*$ decouple into Lamé equations $y'' = (n(n+1)m\,\mathrm{sn}^2 - h)y$:

| field (weak pump) | $P$ | $Q$ |
|---|---|---|
| $a_s$ (cn) | $n=2$, $h = 1+4m$ (solution $\mathrm{sn}\,\mathrm{dn}$) | $n=1$, $h=1$ (solution $\mathrm{cn}$) |
| $a_i$ (dn) | $n=2$, $h = 4+m$ ($\mathrm{sn}\,\mathrm{cn}$) | $n=1$, $h=m$ ($\mathrm{dn}$) |
| $a_p$ (sn) | $n=1$, $h = 1+m$ ($\mathrm{sn}$) | $n=2$, $h=1+m$ ($\mathrm{cn}\,\mathrm{dn}$) |

The second solutions are polynomials in $u$ and $E(u)$ with elliptic coefficients; they are tabulated in closed form. One subtlety: the weak number is $O(1)$. The conjugate partner therefore enters with an *exact* shift, $(K g)^\dagger = K^\dagger g^*(N + e(K))$, so that $g_{K'}^*$ must be taken at $n - e_w(K)$. This shift is invisible at first order but essential from relative order 3.

In the implementation the pairing is the antilinear involution $J[X] = T^2X^\dagger/N_T$ (leading normalization; $\nu(K)\nu(K') = N_T^2$ at leading order, so $J^2 = 1$), evaluated as a `PF` product. The exact shift then comes from `NumShift` automatically. $P = g + J[g]$ and $Q = g - J[g]$ are solved once per pair at a representative key, and $g_{K'} = J[(P - Q)_K/2]$.

**Function class.** The particular solutions only need integrals of elliptic polynomials of the symmetric family $\{\mathrm{sn}^{2k}, \mathrm{sn}^{2k+1}\mathrm{cn}\,\mathrm{dn}\}$, times powers of $u$ and $E$. These reduce to $u$, $E$ and elliptic polynomials. In all cases computed (all fields, weak pump/signal/idler, up to relative order 4) every coefficient lies in $\mathbb Q(m)[n, u, E(u), \mathrm{sn}, \mathrm{cn}, \mathrm{dn}]$. The polynomial dependence on $u$ and $E$ (secular terms) reflects the amplitude-dependent period of the exact solution. This is consistent with the classical general solution, whose derivatives with respect to the modulus stay in this ring (see the closed-form $\partial_m$ formulas in `cas_qwm.jacobi`). The whole recursion is therefore analytic, in the spirit of `dsolve_pm`:
- the six Lamé pairs $(y_1, y_2)$ are explicit formulas, listed in the API documentation;
- the particular solution $y_2\int_0^u y_1 S - y_1\int_0^u y_2 S$ is integrated by recursion, using $\int\mathrm{sn}^{2k+2} = [\mathrm{sn}^{2k-1}\mathrm{cn}\,\mathrm{dn} - (2k-1)\int\mathrm{sn}^{2k-2} + 2k(1+m)\int\mathrm{sn}^{2k}]/((2k+1)m)$ and integration by parts in $u$ and $E$.

A term whose integral is not an elliptic polynomial, such as $\int E\,du = \log\theta_4 + \dots$, would raise an error. Such a term did appear before the weak-number shift above was taken into account, which makes it a useful consistency check.

**Numerical check** against the exact Heisenberg operator, computed in the conserved blocks $(M_s, M_i)$ where $H'$ is tridiagonal (`exact_fock_apply`); error for a weak pump, $a_s$, $u = 3$, $n_p = 2$, $(N_s, N_i) = (N/2, N)$:

| solver order (relative order) | $N$ = 200 | 800 | 3200 |
|---|---|---|---|
| −1 (classical) | 2.1 | 2.2 | 2.2 |
| 0 (first) | 1.0e-1 | 3.8e-2 | 1.7e-2 |
| 1 (second) | 8.1e-2 | 2.1e-2 | 5.3e-3 |
| 2 (third) | 5.6e-3 | 5.8e-4 | 6.8e-5 |

Each order gains $N^{-1/2}$. The same holds for every field and every choice of the weak mode, checked up to solver order 2. For the weak pump, solver order 3 was checked for all three fields as well ($\propto N^{-2}$).

## 3. Phase mismatch (not included)

In the rotating frame, $K = \chi H' - \Delta k N_p$ replaces $H'$ as the conserved energy. The closed equations hold for $b = e^{\mp i\Delta k t/2}a$, with $2M_s - M_i \to 2M_s - M_i - (\Delta k/2\chi)^2$ and an extra initial velocity $\mp i(\Delta k/2)a(0)$. Treating $\Delta k/\chi$ as order 0 fits the recursion, and was checked numerically. But it only covers $|\Delta k| \ll \chi\sqrt L$, where the mismatch is a small perturbation, so it was not kept.

The physically relevant regime is $\Delta k \sim \chi\sqrt L$, where the leading orbit itself changes. Following Armstrong et al. (Phys. Rev. 127, 1918, Secs. V–VI), the intensity is still a Jacobi function: $u(t) = u_2\,\mathrm{sn}^2(\chi t\sqrt{u_3}\,|\,u_2/u_3)$, with $u_{2,3}$ the roots of $4\chi^2(m_s - u)(m_i - u) = \Delta k^2 u$. The field phase, however, becomes an incomplete elliptic integral of the third kind, $\Pi$. Including the mismatch fully would therefore require adding $\Pi$ (and its parameter derivatives) to the ring.
