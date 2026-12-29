# Two strong inputs: conservation laws and the higher-order recursion

The derivation behind `TWMDualSolver` (`cas_qwm/twm_dual_stimulated.py`; API in the "Two strong inputs" section of [other_models.md](other_models.md)): single-mode three-wave mixing with two strong inputs and one weak one, solved recursively using the conservation laws. Notation: $H' = a_s a_i a_p^\dagger + a_s^\dagger a_i^\dagger a_p$, $\dot a = i\chi[H', a]$; in the code, $a_p = a_0$, $a_s = a_1$, $a_i = a_2$.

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

$$\begin{align*}
\ddot a_s &= \chi^2[(2M_s - M_i)\,a_s - 2a_s^\dagger a_s a_s](t),\\
\ddot a_i &= \chi^2[(2M_i - M_s)\,a_i - 2a_i^\dagger a_i a_i](t),\\
\ddot a_p &= \chi^2[-(M_s + M_i + 1)\,a_p + 2a_p^\dagger a_p a_p](t).
\end{align*}$$

Here $M_s,M_i$ are conserved and multiply the field from the left. Use the dimensionless time $u=\chi t\sqrt{L_Y}$ and write the leading solution as $A=T F(u)$, where $T$ is its operator monomial.

**Structure of the variational equation.** Suppose we know all terms below order $k$. Substituting their sum into the field equation gives a known residual. Its negative at order $k$ is the source $S_k$. The unknown correction $X_k$ enters **linearly**. In the cubic term only

$$X_k^\dagger A A + A^\dagger X_k A + A^\dagger A X_k$$

contributes at this order. A second correction in the same product would raise the order.

Write $X_k=\sum_K K g_K(u)$ in pattern form and match the coefficient of each operator key $K$ on both sides. The first product above couples $K$ to just one other key, the normally ordered key of $T^2K^\dagger$. The other products preserve $K$. Thus each pair (or a single self-paired key) gives an independent linear initial-value problem. Normal ordering also shifts the arguments of the coefficients, including the weak occupation, which must be shifted exactly.

With $N_T$ the leading part of $T^\dagger T$, define $J[X]=T^2X^\dagger/N_T$. At the required order $J^2=1$, and the equations have the form

$$X_k''=V X_k+W J[X_k]+S_k.$$

The functions $V,W$ are real. Applying $J$ and taking the sum and difference gives potentials $V\pm W$ and sources $S_k\pm J[S_k]$. Each coefficient of $X_k\pm J[X_k]$ now satisfies a scalar Lamé equation

$$y''-[\nu(\nu+1)m\,s^2-h]y=S,\qquad \nu=1,2.$$

**Solving the scalar equations.** Put $s=\mathrm{sn}(u\mid m)$, $c=\mathrm{cn}(u\mid m)$, $d=\mathrm{dn}(u\mid m)$ and $E(u)=\int_0^u d(v)^2\,dv$. The identities

$$s'=cd,\quad c'=-sd,\quad d'=-msc,\quad E'=d^2,\qquad c^2=1-s^2,\quad d^2=1-ms^2$$

give, for example, $c''=(2ms^2-1)c$. The six potentials encountered here have explicit pairs of solutions in these functions and $u$. With $y_1,y_2$ normalized to initial data $(1,0)$ and $(0,1)$, the correction follows by variation of constants:

$$y(u)=y(0)y_1(u)+y'(0)y_2(u)+\int_0^u [y_2(u)y_1(v)-y_1(u)y_2(v)]S(v)\,dv.$$

For the sources checked through relative order four, powers of $s$ reduce by recurrence and factors of $u,E$ by integration by parts. The solver reports an obstruction if a remaining integral needs another function. Once each pair is solved, adding the two components and dividing by two gives $X_k$, ready for the next order.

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

The physically relevant regime is $\Delta k \sim \chi\sqrt L$, where the leading orbit itself changes. Following Armstrong et al. (Phys. Rev. 127, 1918, Secs. V–VI), the intensity is still a Jacobi function: $u(t) = u_2\,\mathrm{sn}^2(\chi t\sqrt{u_3}\,|\,u_2/u_3)$, with $u_{2,3}$ the roots of $4\chi^2(m_s - u)(m_i - u) = \Delta k^2 u$. The field phase, however, becomes an incomplete elliptic integral of the third kind, $\Pi$. A full treatment of mismatch would therefore also require $\Pi$ and its parameter derivatives.
