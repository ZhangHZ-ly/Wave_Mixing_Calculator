"""Successive depletion / return passages of down-conversion without loss (vacuum weak modes, n_m pairs): delay
densities of the passages, their sum, and the spectral form valid for all passages (cf. Xing & Ralph,
arXiv:2610.39387, SM C.6–C.10)."""
from functools import lru_cache
from fractions import Fraction as Fr
import numpy as np
from sympy.core.function import expand
from sympy.core.numbers import Rational
from sympy.core.symbol import symbols
from sympy.functions.combinatorial.factorials import factorial, rf
from sympy.functions.elementary.hyperbolic import sech
from sympy.polys.polytools import Poly
from sympy.series.series import series
from scipy.special import loggamma, digamma

__all__ = ['passage_moments', 'passage_density', 'passage_number', 'spectral_number']


def passage_moments(m, K, n_m=1, correction=False):
    """
    Exact [E_m[X^k] for k = 0..K]: moments of the seed X = e^{2u} of passage m (m = 0: first depletion, X ~ Γ(n_m, 1);
    m = 1: first return, ...). Passage m alone gives Σ_k 4 (-1)^{k-1} k E_m[X^k] e^{2ks} (asymptotic, s → -∞).
    correction=True: the coefficients δ_k of the first correction E_m[X^k] + δ_k / N (drive of N photons).
    """
    t, s = symbols('tau s')
    a, b = (n_m + t) / 2, (n_m - t) / 2
    mom = Poly(series(sech(s) ** n_m, s, 0, 2 * K * (2 * m + 1) + 6).removeO(), s)
    mu = lambda n: mom.coeff_monomial(s ** n) * factorial(n)
    out = []
    for k in range(K + 1):
        P = 2 ** ((2 * m + 1) * k) * rf(b, k) ** (m + 1) * rf(a - k, k) ** m
        if correction:
            P = P * (2 * n_m + t**2 + (t - 2 * k) ** 2) / 8
        P = Poly(expand(P), t)
        v = Rational(sum(c * mu(e[0]) for e, c in P.terms()))
        out.append(Fr(int(v.p), int(v.q)))
    return out


@lru_cache(maxsize=None)
def _density(m, n_m, n=2 ** 15, du=0.005):
    dt = 2 * np.pi / (n * du)
    ts = (np.arange(n) - n // 2) * dt
    a, b = (n_m + 1j * ts) / 2, (n_m - 1j * ts) / 2
    lh = -(2 * m + 1) * 0.5j * ts * np.log(2) + (m + 1) * loggamma(b) - m * loggamma(a)
    alt = (-1.0) ** np.arange(n)
    hs = [np.fft.ifft(np.exp(lh) * f * alt) * alt for f in (1, -ts**2)]
    us = (np.arange(n) - n // 2) * du
    r = np.abs(hs[0]) ** 2
    keep = r > 1e-18 * r.max()
    i0, i1 = np.argmax(keep), n - np.argmax(keep[::-1])
    nrm = r.sum() * du
    sig = (n_m * r + (np.conj(hs[0]) * hs[1]).real) / nrm
    return us[i0:i1], r[i0:i1] / nrm, sig[i0:i1]


def passage_density(m, n_m=1):
    """(u, ρ_m(u)): delay density of passage m, |h_m|², FT[h_m](t) ∝ 2^{-(2m+1)it/2} Γ((n_m-it)/2)^{m+1} / Γ((n_m+it)/2)^m."""
    us, r, _ = _density(m, n_m)
    return us.copy(), r.copy()


def _profile(m, n_m, s):
    us, r, sig = _density(m, n_m)
    du = us[1] - us[0]
    out = np.empty((2, len(s)))
    for i in range(0, len(s), 256):
        se = np.cosh(s[i:i + 256, None] + us[None, :]) ** -2
        out[0, i:i + 256] = se @ r * du
        out[1, i:i + 256] = se @ sig * du
    return out


def _fock(g, n, n0, n_m, passages):
    nw = n + (n_m + 1) / 2
    x = g * np.sqrt(nw / n0)
    tot = np.zeros_like(x)
    for m in range(passages):
        F, Fs = _profile(m, n_m, x - (2 * m + 1) / 2 * np.log(16 * nw))
        tot += nw * (F + Fs / (4 * n))
    return tot - n_m / 2 + n_m / 4 * np.exp(-2 * x)


def _drive(one, g, n0, drive, nodes):
    if drive == 'fock':
        return one(g, float(n0))
    from ..numeric.evolution import charlier_nodes
    ns, ws = charlier_nodes(float(n0), nodes)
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
    g = np.atleast_1d(np.asarray(g, float))
    out = _drive(lambda x, n: _fock(x, n, float(n0), n_m, passages), g, n0, drive, nodes) / n_m
    return float(out[0]) if out.size == 1 else out


def _levels(n, n_m, parity):
    nw = n + (n_m + 1) / 2
    lg = np.log(8 * nw)
    tmax = min(30.0 + 3 * n_m, 0.77 * nw)
    a0, b0, b2 = 3 * n_m**2 - 6 * n_m - 4, (44 + 30 * n_m - 15 * n_m**2) / 192, -17 / 96
    sh = lambda t: t + t * (a0 + 5 * t**2) / (64 * nw**2)
    th = lambda t: sh(t) * lg - 2 * loggamma((n_m + 1j * sh(t)) / 2).imag + t * (b0 + b2 * t**2) / nw**2
    dth = lambda t: ((lg - digamma((n_m + 1j * sh(t)) / 2).real) * (1 + (a0 + 15 * t**2) / (64 * nw**2))
                     + (b0 + 3 * b2 * t**2) / nw**2)
    k = np.arange(np.ceil((th(-tmax) - np.pi * parity) / (2 * np.pi)), np.floor((th(tmax) - np.pi * parity) / (2 * np.pi)) + 1)
    y = 2 * np.pi * k + np.pi * parity
    t = y / dth(0.0)
    for _ in range(60):
        dt = (th(t) - y) / dth(t)
        t -= dt
        if np.abs(dt).max() < 1e-13:
            break
    T = dth(t)
    w = 2.0 ** (n_m - 2) * np.exp(2 * loggamma((n_m + 1j * sh(t)) / 2).real - loggamma(n_m)) / np.pi
    W = w * 2 * np.pi / T * np.exp((n_m - t**2) / (4 * nw) + (n_m - 1) * ((n_m + 1) / 16 - 5 * t**2 / 64) / nw**2)
    u = (-1.0) ** k * np.sqrt(W / T)
    d = t[:, None] - t[None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        S = np.where(d == 0, 2.0, np.pi * d / np.sinh(np.pi * d / 2))
    Q = nw * S * np.outer(u, u) - np.diag(W) * n_m / 2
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
    Levels and weights include their 1/N² corrections. Error O(1/N) photons at any g for a drive of N photons. drive='coherent': Poisson average over both drive parities.
    """
    g = np.atleast_1d(np.asarray(g, float))
    if drive == 'fock':
        out = _spectral(g, int(round(float(n0))), float(n0), n_m, int(round(float(n0))) % 2)
    else:
        out = _drive(lambda x, n: (_spectral(x, n, float(n0), n_m, 0) + _spectral(x, n, float(n0), n_m, 1)) / 2,
                     g, n0, drive, nodes)
    out = out / n_m
    return float(out[0]) if out.size == 1 else out
