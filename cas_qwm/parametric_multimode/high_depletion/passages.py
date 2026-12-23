"""Successive depletion / return passages of down-conversion without loss (vacuum weak modes, n_m pairs): delay
densities of the passages, their sum, and the spectral form valid for all passages (cf. Xing & Ralph,
arXiv:2610.39387, SM C.6–C.10)."""
from functools import lru_cache
from fractions import Fraction as Fr
import numpy as np
from scipy.special import loggamma, digamma

from .exact import _limiting_moments
from .spectrum import spectral_coefficients

__all__ = ['passage_moments', 'passage_density', 'passage_number', 'spectral_number']


def passage_moments(m, K, n_m=1, correction=False):
    """
    Exact [E_m[X^k] for k = 0..K]: moments of the seed X = e^{2u} of passage m (m = 0: first depletion, X ~ Γ(n_m, 1);
    m = 1: first return, ...). Passage m alone gives Σ_k 4 (-1)^{k-1} k E_m[X^k] e^{2ks} (asymptotic, s → -∞).
    correction=True: the coefficients δ_k of the first correction E_m[X^k] + δ_k / N (drive of N photons).
    """
    if m < 0 or K < 0 or n_m < 1 or any(int(x) != x for x in (m, K, n_m)):
        raise ValueError('expected nonnegative m, K and positive n_m')
    # P_{k+1}/P_k = (M-t+2k)^(m+1) (M+t-2k-2)^m for t=i*omega.
    # Keep integer coefficients in ascending degree, even for high seed moments.
    m, K, n_m = int(m), int(K), int(n_m)
    mu = _limiting_moments((2*m+1)*K + 2, n_m)
    if correction:
        lw = spectral_coefficients(n_m, 1)['log_weight']
    poly = [1]
    out = []
    for k in range(K + 1):
        value = Fr(sum(c * mu[j] for j, c in enumerate(poly)))
        if correction:
            # Mean of the two log-weight factors at t and t-2k.
            second = sum(c * (mu[j+2] - 2*k*mu[j+1] + 2*k*k*mu[j])
                         for j, c in enumerate(poly))
            value = lw[1, 0]*value - lw[1, 2]*second
        out.append(value)
        if k < K:
            for a, b, power in ((n_m+2*k, -1, m+1), (n_m-2*k-2, 1, m)):
                for _ in range(power):
                    poly = [a*u + b*v for u, v in zip(poly + [0], [0] + poly)]
    return out


def _spec(m, nw):
    """Spectral data of the drive chain as functions of w: shifted frequency wt(w) and its slope, level remainder
    (levels: Theta = wt ln 8N - 2 arg Γ((m+i wt)/2) + rem), log-weight correction lw, diagonal shift D."""
    co = spectral_coefficients(m)

    def polynomial(name, identity=False):
        c = np.zeros(6)
        if identity:
            c[1] = 1
        for (k, i), v in co[name].items():
            c[i] += float(v) / nw**k
        return np.polynomial.Polynomial(c)

    sh, rem = polynomial('shift', True), polynomial('phase')
    f = dict(sh=sh, dsh=sh.deriv(), rem=rem, drem=rem.deriv(),
             lw=polynomial('log_weight'), D=polynomial('diagonal'),
             a0=float(64 * co['shift'][2, 1]))

    def om(x):
        t = x
        for _ in range(4):
            t = x - (f['sh'](t) - t)
        return t
    f['om'] = om
    return f


@lru_cache(maxsize=16)
def _density(m, n_m, nw=None, n=2 ** 15, du=0.005):
    """Delay-space densities of passage m: leading |h_m|² (nw=None), or with the spectral corrections of a sector
    with Weyl number nw: [ρ, κ] with ρ including weights, level remainder and kernel to 1/N², κ the dispersion term
    (multiplied by g_W / N² in the profile); and the diagonal constant Σ W D."""
    dt = 2 * np.pi / (n * du)
    ts = (np.arange(n) - n // 2) * dt
    a, b = (n_m + 1j * ts) / 2, (n_m - 1j * ts) / 2
    lh = -(2 * m + 1) * 0.5j * ts * np.log(2) + (m + 1) * loggamma(b) - m * loggamma(a)
    alt = (-1.0) ** np.arange(n)
    ft = lambda f: np.fft.ifft(np.exp(lh) * f * alt) * alt
    us = (np.arange(n) - n // 2) * du
    r = np.abs(ft(1)) ** 2
    keep = r > 1e-18 * r.max()
    i0, i1 = np.argmax(keep), n - np.argmax(keep[::-1])
    nrm = r.sum() * du
    if nw is None:
        return us[i0:i1], r[i0:i1] / nrm
    f = _spec(n_m, nw)
    w = f['om'](np.clip(ts, -min(30.0 + 3 * n_m, 0.77 * nw), min(30.0 + 3 * n_m, 0.77 * nw)))
    J = 1 / f['dsh'](w)
    F = J * np.exp(f['lw'](w) / 2 + 1j * (m + 0.5) * f['rem'](w))
    h0, h1, h2 = ft(F), ft(ts * F), ft(ts**2 * F)
    hp = ft(ts * (f['a0'] + 5 * ts**2) / 64 * F)
    rho = (np.abs(h0) ** 2 * (1 - f['a0'] / (64 * nw**2))
           - 5 / (64 * nw**2) * (2 * (np.conj(h0) * h2).real + np.abs(h1) ** 2))
    kap = (np.conj(h0) * hp).imag
    w0 = np.exp(2 * loggamma(a).real - loggamma(n_m)) * 2.0 ** (n_m - 2) / np.pi
    diag = np.sum(w0 * np.exp(f['lw'](w)) * J * f['D'](w)) * dt
    return us[i0:i1], np.array([rho[i0:i1], kap[i0:i1]]) / nrm, diag


def passage_density(m, n_m=1):
    """(u, ρ_m(u)): delay density of passage m, |h_m|², FT[h_m](t) ∝ 2^{-(2m+1)it/2} Γ((n_m-it)/2)^{m+1} / Γ((n_m+it)/2)^m."""
    if m < 0 or n_m < 1 or int(m) != m or int(n_m) != n_m:
        raise ValueError("expected nonnegative m and positive n_m")
    us, r = _density(m, n_m)
    return us.copy(), r.copy()


def _profile(m, n_m, nw, s):
    us, dens, _ = _density(m, n_m, nw)
    du = us[1] - us[0]
    out = np.empty((2, len(s)))
    for i in range(0, len(s), 256):
        se = np.cosh(s[i:i + 256, None] + us[None, :]) ** -2
        out[:, i:i + 256] = (se @ dens.T).T * du
    return out


def _fock(g, n, n0, n_m, passages):
    nw = n + (n_m + 1) / 2
    x = g * np.sqrt(nw / n0)
    tot = np.zeros_like(x)
    for m in range(passages):
        F, K = _profile(m, n_m, nw, x - (2 * m + 1) / 2 * np.log(16 * nw))
        tot += nw * F - 2 * x * K / nw
    F, K = _profile(0, n_m, nw, -x - np.log(16 * nw) / 2)
    return tot + nw * F + 2 * x * K / nw - n_m / 2 + _density(0, n_m, nw)[2]


def _validate(n0, n_m, drive, nodes):
    if drive not in ('fock', 'coherent'):
        raise ValueError("drive must be 'fock' or 'coherent'")
    if not np.isfinite(n0) or n0 <= 0 or (drive == 'fock' and int(n0) != n0):
        raise ValueError('n0 must be positive and integral for Fock input')
    if n_m < 1 or int(n_m) != n_m or nodes < 1 or int(nodes) != nodes:
        raise ValueError('expected positive integer n_m and positive nodes')


def _drive(one, g, n0, drive, nodes):
    if drive == 'fock':
        return one(g, float(n0))
    from cas_qwm.parametric_multimode.numeric.evolution import charlier_nodes
    ns, ws = charlier_nodes(float(n0), int(nodes))
    ns = np.maximum(ns, 1.0)
    return sum(w * one(g, n) for n, w in zip(ns, ws)) / ws.sum()


def passage_number(g, n0, n_m=1, drive='fock', passages=3, nodes=24):
    """
    <N_1> per weak mode summed over the first `passages` passages (no loss, vacuum weak modes, g = χ t √n0):
    n_m <N_1> = N_W Σ_m ∫ ρ_m(u) sech²(s_m + u) du - n_m/2 + n_m e^{-2 g_W}/4 + O(1), g_W = g √(N_W/N),
    s_m = g_W - (2m+1)/2 ln(16 N_W), N_W = N + (n_m+1)/2 for a drive of N photons, with the first correction of the
    amplitudes h_m (exact for passage 0); the e^{-2 g_W} term is the time mirror of passage 0. Interference between
    passages is not included. drive='coherent' (|α|² = n0): average over the Poisson drive
    photon number, each sector with its own clock (Gauss–Charlier quadrature with `nodes` nodes).
    """
    shape = np.shape(g)
    g = np.abs(np.asarray(g, float).ravel())  # real symmetric chain, even signal
    _validate(n0, n_m, drive, nodes)
    if passages < 1 or int(passages) != passages:
        raise ValueError('passages must be positive')
    out = _drive(lambda x, n: _fock(x, n, float(n0), n_m, int(passages)), g, n0, drive, nodes) / n_m
    return out.reshape(shape) if shape else float(out[0])


def _levels(n, n_m, parity):
    nw = n + (n_m + 1) / 2
    lg = np.log(8 * nw)
    tmax = min(30.0 + 3 * n_m, 0.77 * nw)
    f = _spec(n_m, nw)
    sh, dsh = f['sh'], f['dsh']
    th = lambda t: sh(t) * lg - 2 * loggamma((n_m + 1j * sh(t)) / 2).imag + f['rem'](t)
    dth = lambda t: (lg - digamma((n_m + 1j * sh(t)) / 2).real) * dsh(t) + f['drem'](t)
    k = np.arange(np.ceil((th(-tmax) - np.pi * parity) / (2 * np.pi)), np.floor((th(tmax) - np.pi * parity) / (2 * np.pi)) + 1)
    if not k.size:
        return np.empty(0), np.empty((0, 0))
    y = 2 * np.pi * k + np.pi * parity
    t = y / dth(0.0)
    for _ in range(60):
        dt = (th(t) - y) / dth(t)
        t -= dt
        if np.abs(dt).max() < 1e-13:
            break
    T = dth(t)
    w = 2.0 ** (n_m - 2) * np.exp(2 * loggamma((n_m + 1j * sh(t)) / 2).real - loggamma(n_m)) / np.pi
    W = w * 2 * np.pi / T * np.exp(f['lw'](t))
    u = (-1.0) ** k * np.sqrt(W / T)
    d, ds = t[:, None] - t[None, :], sh(t)[:, None] - sh(t)[None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        S = np.where(d == 0, 2 / dsh(t), np.pi * d / np.sinh(np.pi * ds / 2))
    Q = nw * S * np.outer(u, u) - np.diag(W * (n_m / 2 - f['D'](t)))
    return t, Q


def _spectral(g, n, n0, n_m, parity):
    t, Q = _levels(n, n_m, parity)
    E = t * np.sqrt((n + (n_m + 1) / 2) / n0)
    out = np.empty(len(g))
    for i in range(0, len(g), 64):
        ph = np.exp(-1j * np.outer(g[i:i + 64], E))
        out[i:i + 64] = np.einsum('gi,ij,gj->g', ph, Q, ph.conj()).real
    return out


def spectral_number(g, n0, n_m=1, drive='fock', nodes=24):
    """
    <N_1> per weak mode for all passages, interference included (no loss, vacuum weak modes, g = χ t √n0), from the
    spectral form of the drive chain: n_m <N_1> = Σ_{k,l} Q_kl cos((E_k - E_l) g), E = t √(N_W/n0), leading levels
    t ln(8 N_W) - 2 arg Γ((n_m+it)/2) = π(2k + N mod 2), Q_kl = (-1)^{k-l} N_W S(t_k - t_l) √(W_k W_l / Θ'_k Θ'_l)
    - δ_kl W_k n_m/2, S(x) = πx / sinh(πx/2), W = (2π/Θ') 2^{n_m-2} |Γ((n_m+it)/2)|² e^{(n_m-t²)/4N} / (π Γ(n_m)).
    Fourth-order phase and weight, assuming no extra fourth-order kernel factor (notes §4.6). drive='coherent': Poisson average over both drive parities.
    """
    shape = np.shape(g)
    g = np.abs(np.asarray(g, float).ravel())  # real symmetric chain, even signal
    _validate(n0, n_m, drive, nodes)
    if drive == 'fock':
        out = _spectral(g, int(round(float(n0))), float(n0), n_m, int(round(float(n0))) % 2)
    else:
        out = _drive(lambda x, n: (_spectral(x, n, float(n0), n_m, 0) + _spectral(x, n, float(n0), n_m, 1)) / 2,
                     g, n0, drive, nodes)
    out = out / n_m
    return out.reshape(shape) if shape else float(out[0])
