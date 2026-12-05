"""Second-order truncated-Wigner shift of <N_1> along the classical orbit of one lossy down-conversion pair."""
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp

_P = 3


def _solve(L, r, extra=None):
    zs = [k for k in range(L.shape[0]) if abs(L[k, k]) < 1e-12]
    rows = [L] + [np.eye(L.shape[1])[k:k + 1] for k in zs]
    return np.linalg.lstsq(np.vstack(rows), np.concatenate([r, np.zeros(len(zs))]), rcond=None)[0]


def _secular(L, rhs):
    n, P = L.shape[0], rhs.shape[0] - 1
    big = np.zeros((n * (P + 1), n * (P + 1)))
    for p in range(P + 1):
        big[p * n:(p + 1) * n, p * n:(p + 1) * n] = L
        if p < P:
            big[p * n:(p + 1) * n, (p + 1) * n:(p + 2) * n] = (p + 1) * np.eye(n)
    zs = [k for k in range(n) if abs(L[k, k]) < 1e-12]
    rows = [big] + [np.eye(n * (P + 1))[k:k + 1] for k in zs]
    sol = np.linalg.lstsq(np.vstack(rows), np.concatenate([rhs.ravel(), np.zeros(len(zs))]), rcond=None)[0]
    return sol.reshape(P + 1, n)


def _series(eps, K):
    lam = 1 - eps / 2
    m = np.arange(K + 2)
    sg = (-1.0) ** m
    uc = np.where(m > 0, -8 * lam**2 * sg * m, 0.0)
    Pc = np.where(m > 0, 2 * lam * sg, 1.0)
    A = 2 * Pc - np.where(m == 0, eps, 0.0)
    iu = np.zeros(K + 2)
    iu[:3] = np.array([1.0, 2.0, 1.0]) / (8 * lam**2)
    v = np.where(m > 0, eps * uc / (2 * eps + 2 * lam * m), 0.0)
    Mi = [np.array([[-4 * Pc[i], 4.0 * (i == 0), 0], [-uc[i] / 2, -2 * Pc[i], 2.0 * (i == 0)], [0, -uc[i], 0]])
          for i in range(K + 2)]
    ph = np.zeros((K + 2, 3))
    for k in range(K + 2):
        r = np.array([eps * iu[k], 0, 0]) + sum(Mi[i] @ ph[k - i] for i in range(1, k + 1))
        ph[k] = _solve(2 * lam * (k - 1) * np.eye(3) - Mi[0], r)
    conv = lambda a, b: np.convolve(a, b)[:K + 1]
    W = conv(v[1:], iu) / 2 + conv(uc[1:], ph[:, 0]) / 2
    uC = conv(uc[1:], ph[:, 1])
    PW = conv(Pc, W)
    Mc = [np.array([[2 * A[i], 4 * uc[i], 0], [-0.5 * (i == 0), A[i], 2 * uc[i]], [0, -1.0 * (i == 0), 0]]) for i in range(K + 1)]
    Mm = [np.array([[A[i], 2 * uc[i]], [-0.5 * (i == 0), 0]]) for i in range(K + 1)]
    C = np.zeros((K + 1, _P + 1, 3))
    Y = np.zeros((K + 1, _P + 1, 2))
    for k in range(K + 1):
        rc = np.zeros((_P + 1, 3))
        rc[0, 0] = eps * uc[k]
        rm = np.zeros((_P + 1, 2))
        rm[0] = [-2 * PW[k] + 2 * uC[k] + eps * (k == 0), W[k] / 2]
        for i in range(1, k + 1):
            rc += C[k - i] @ Mc[i].T
            rm += Y[k - i] @ Mm[i].T
        C[k] = _secular(2 * lam * k * np.eye(3) - Mc[0], rc)
        rm[:, 0] += 2 * C[k][:, 1]
        Y[k] = _secular(2 * lam * k * np.eye(2) - Mm[0], rm)
    return v[:K + 1], ph[:K + 1], C, Y


class OrbitTWA:
    """U_p(t), the coefficient of g^p of the mean shift N_0 δ(n_1 + n_2) at t = θX on the orbit (Taylor series up
    to t0, ODE in ln t beyond)."""

    def __init__(self, eps, t0=0.05, K=24):
        self.eps, self.lam, self.t0 = eps, 1 - eps / 2, t0
        v, ph, C, Y = _series(eps, K)
        pw = t0 ** np.arange(K + 1)
        self.Ucoef = Y[:, :, 0].T
        z0 = [v @ pw] + list(ph.T @ pw / t0) + list((C * pw[:, None, None]).sum(0).ravel()) + list((Y * pw[:, None, None]).sum(0).ravel())
        self.z0 = np.array(z0)
        self.sol, self.tmax = None, t0

    def _rhs(self, tau, z):
        e, lam = self.eps, self.lam
        t = np.exp(tau)
        u = 8 * lam**2 * t / (1 + t)**2
        Pc = lam * (1 - t) / (1 + t) + e / 2
        A = 2 * Pc - e
        v, Psi, Cwp, Cww = z[:4]
        C = z[4:4 + 3 * (_P + 1)].reshape(_P + 1, 3)
        M = z[4 + 3 * (_P + 1):].reshape(_P + 1, 2)
        W = v / (2 * u) + u * Psi / 2
        Cn = np.vstack([C[1:] * np.arange(1, _P + 1)[:, None], np.zeros((1, 3))])
        Mn = np.vstack([M[1:] * np.arange(1, _P + 1)[:, None], np.zeros((1, 2))])
        dC = np.column_stack([2 * A * C[:, 0] + 4 * u * C[:, 1], A * C[:, 1] + 2 * u * C[:, 2] - C[:, 0] / 2, -C[:, 1]]) - Cn
        dC[0, 0] += e * u
        dM = np.column_stack([A * M[:, 0] + 2 * u * M[:, 1] + 2 * C[:, 1], -M[:, 0] / 2]) - Mn
        dM[0] += [-2 * Pc * W + 2 * u * Cwp + e, W / 2]
        head = [-2 * e * v + e * u, -4 * Pc * Psi + 4 * Cwp + e / u, -2 * Pc * Cwp + 2 * Cww - u * Psi / 2, -u * Cwp]
        return np.concatenate([head, dC.ravel(), dM.ravel()]) / (2 * lam)

    def U(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        if t.max() > self.tmax:
            self.tmax = 2 * t.max()
            self.sol = solve_ivp(self._rhs, (np.log(self.t0), np.log(self.tmax)), self.z0, method='DOP853',
                                 rtol=1e-11, atol=1e-13, dense_output=True)
        out = np.zeros((_P + 1, t.size))
        small = t <= self.t0
        out[:, small] = np.array([np.polyval(c[::-1], t[small]) for c in self.Ucoef])
        if (~small).any():
            out[:, ~small] = self.sol.sol(np.log(t[~small]))[4 + 3 * (_P + 1)::2]
        return out


@lru_cache(maxsize=256)
def orbit_twa(eps):
    return OrbitTWA(float(eps))
