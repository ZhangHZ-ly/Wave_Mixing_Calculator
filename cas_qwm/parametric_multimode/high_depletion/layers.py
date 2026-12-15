import os
import pickle
from fractions import Fraction as Fr
from functools import lru_cache
from math import ceil, factorial, prod
from pathlib import Path
import mpmath
import numpy as np
from sympy.core.singleton import S
from sympy.core.numbers import I, Rational, oo
from sympy.core.symbol import Dummy
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.miscellaneous import sqrt
from sympy.physics.quantum.dagger import Dagger
from sympy.series.limits import limit
from ...wm_variables import a_p, a_s, a_i, t_, nlc
from ...pattern_perturb import PF
from ...pattern_perturb.pattern_form import _vpk
from ..sym_sol_wrapped.wm_solver import twm_processors
from ..sym_sol_wrapped.wm_wrapper import WMWrapper
from .moments import moment_series
from .orbit_twa import orbit_twa, _series as _twa_series

__all__ = ['TWMLeadingLayer', 'layer_coefficients', 'set_layer_cache', 'signal_number', 'drive_number',
           'difference_nrf', 'echo_dark_port', 'echo_fisher']


class TWMLeadingLayer:
    """
    Leading harmonic layer of multimode down-conversion (Δk = 0, no loss): the terms
    e^{2m g} N_0^{-m} of the drive and e^{(2m+1) g} N_0^{-m} of the weak fields
    (g = χ t √N_0), summed over all perturbative orders.

    `coeffs(m)`: their coefficients (a_0, a_1, a_2). In closed form, with E = e^g,
    (_, c_1, c_2) = coeffs(0) and z = E² Ĉ / (4 N_0), Ĉ = `C_hat` = Σ c_1† c_1:
    a_0 → a_0 (1 - z) / (1 + z), a_1 → E c_1 / (1 + z), a_2 → E c_2 / (1 + z).
    """

    def __init__(self):
        p = self.processor = twm_processors[True]
        r = p.nd**Rational(-1, 2)
        self._rn = WMWrapper(p, {(None,): PF({_vpk: r})})
        self._u = WMWrapper(p, {(None,): PF({((a_p,), ()): r})})
        half = {(None,): PF({_vpk: S.Half})}
        mix = {(None,): PF({((a_p,), ()): -I * r / 2})}
        self._c = [(p.init_ops['a_0'],
                    WMWrapper(p, {a_s: half, Dagger(a_i): mix}),
                    WMWrapper(p, {a_i: half, Dagger(a_s): mix}))]
        c1 = self._c[0][1]
        self.C_hat = (c1.adjoint() @ c1).apply(p.n_simp)

    def coeffs(self, m: int) -> tuple:
        """Coefficients (a_0, a_1, a_2) of e^{2m g}, e^{(2m+1) g}, e^{(2m+1) g}."""
        p = self.processor
        while len(self._c) <= m:
            n = len(self._c)
            Y, X, U = map(list, zip(*self._c))
            y = (self._rn @ p.d_add(*(X[q] @ U[n - 1 - q] for q in range(n)))) * (-I / (2 * n))
            y = y.expand(2 * n - 1).apply(p.n_simp)
            Y.append(y)
            r1 = (self._rn @ p.d_add(*(Y[k] @ U[n - k].adjoint() for k in range(1, n + 1)))) * (-I)
            r2 = (self._rn @ p.d_add(*(X[n - k].adjoint() @ Y[k] for k in range(1, n + 1)))) * (-I)
            c = S.One / (4 * n * (n + 1))
            x = ((r1 * (2 * n + 1) - I * (self._u @ r2.adjoint())) * c).expand(2 * n)
            u = ((r2 * (2 * n + 1) - I * (self._u @ r1.adjoint())) * c).expand(2 * n)
            self._c.append((y, x.apply(p.n_simp), u.apply(p.n_simp)))
        return self._c[m]

    def sol(self, mode: int, m_max: int) -> WMWrapper:
        """The leading layer of mode `mode` (0, 1, 2) summed up to m = m_max, as a function of t."""
        p = self.processor
        gc = nlc * sqrt(p.nd)
        k0 = 0 if mode == 0 else 1
        return p.d_add(*(self.coeffs(m)[mode].apply(
            lambda t, k=2 * m + k0: t * exp(k * gc * t_)) for m in range(m_max + 1)))

    def n_series(self, k_max: int) -> list:
        """
        Coefficients n_k of <N_1> = Σ_k n_k e^{(2k+2) g} N_0^{-k} (one weak mode, vacuum weak
        fields, coherent drive with N_0 → ∞), k = 0, ..., k_max.
        """
        p = self.processor
        al = Dummy('alpha', positive=True)
        out = []
        for k in range(k_max + 1):
            X = [self.coeffs(m)[1] for m in range(k + 1)]
            w = p.d_add(*(X[q].adjoint() * X[k - q] for q in range(k + 1)))
            v = w.eval_vacuum([a_s, a_i]).eval_coherent(4 * k + 4, al)
            e = v.as_scalar if v.as_scalar is not None else v.expr
            out.append(limit(e * al**(2 * k), al, oo))
        return out


_cache = {'dir': Path(__file__).resolve().parents[3] / 'cache' / 'high_depletion',
          'workers': max(min((os.cpu_count() or 2) // 2, 8), 1)}
_GRID = 40
_VERSION = 1


def set_layer_cache(path=None, workers=None):
    """Directory of the cached layer coefficients (`False`: memory only) and processes used to compute them."""
    if path is not None:
        _cache['dir'] = Path(path) if path else None
    if workers is not None:
        _cache['workers'] = max(int(workers), 1)


class _Poly:
    def __init__(self, ks, vs):
        n = len(ks)
        A = [[Fr(k) ** i for i in range(n)] + [v] for k, v in zip(ks, vs)]
        for i in range(n):
            piv = next(r for r in range(i, n) if A[r][i])
            A[i], A[piv] = A[piv], A[i]
            for r in range(n):
                if r != i and A[r][i]:
                    f = A[r][i] / A[i][i]
                    A[r] = [x - f * y for x, y in zip(A[r], A[i])]
        self.c = [A[i][n] / A[i][i] for i in range(n)]

    def __call__(self, k):
        return sum(c * Fr(k) ** i for i, c in enumerate(self.c))


def _falling(P):
    vals = [P(k) for k in range(len(P.c))]
    out = []
    for m in range(len(vals)):
        out.append(vals[0] / factorial(m))
        vals = [b - a for a, b in zip(vals, vals[1:])]
    return out


def _fit(eps, n_m, L):
    lam = 1 - eps / 2
    J = 3 * L + 2 if L <= 2 else 4 * L + 1
    fs = moment_series(eps, J, L, n_m, _cache['workers'])
    a = {K: fs[K - 1][(2 * lam * K, 0)] for K in range(1, J + 2)}
    for K, v in a.items():
        assert v * (16 * lam**3) ** K == 4 * lam**2 * (-1) ** (K - 1) * K * prod(range(n_m, n_m + K))
    twa = {}
    if eps:
        if n_m != 1:
            raise NotImplementedError('the lossy layer 1 is derived for one mode pair')
        Y = _twa_series(float(eps), J + 1)[3][:, :, 0]
        twa = {(K, p): Fr(Y[K, p] * factorial(K) / 2 / float(16 * lam**3) ** K) for K in range(J + 1) for p in range(Y.shape[1])}
    tol = 0 if not eps else Fr(1, 10**9)
    poly, explicit = {}, {}
    for l in range(1, L + 1):
        Kmax = J + 1 - l
        R = {}
        for K in range(1 - l, Kmax + 1):
            f = fs[K - 1 + l]
            ps = {p for (e, p) in f if e == 2 * lam * K} | ({p for (k, p) in twa if k == K} if l == 1 else set())
            R[K] = {p: f.get((2 * lam * K, p), Fr(0)) - (twa.get((K, p), 0) if l == 1 else 0) for p in ps}
        pmax = max([p for K in R for p in R[K]] + [0])
        r = {K: {p: R[K].get(p, Fr(0)) / a[K] for p in range(pmax + 1)} for K in range(1, Kmax + 1)}
        scale = max([abs(v) for d in r.values() for v in d.values()] + [1])
        found = None
        for K0 in range(1, Kmax - 2 * l):
            ks = list(range(K0, Kmax + 1))
            polys, ok = {}, True
            for p in range(pmax + 1):
                deg = 2 * l if p <= 2 * l else -1
                if deg < 0:
                    ok = all(abs(r[k][p]) <= tol * scale for k in ks)
                else:
                    P = _Poly(ks[:deg + 1], [r[k][p] for k in ks[:deg + 1]])
                    ok = all(abs(P(k) - r[k][p]) <= tol * scale for k in ks[deg + 1:])
                    polys[p] = P
                if not ok:
                    break
            if ok:
                found = K0, polys
                break
        if found is None:
            raise ArithmeticError(f'no polynomial structure found in layer {l}')
        K0, polys = found
        for p, P in polys.items():
            for m, c in enumerate(_falling(P)):
                if abs(c) > tol * scale:
                    poly[(l, p, m)] = float(c)
        for K in range(1 - l, K0):
            for p in range(pmax + 1):
                v = R[K].get(p, Fr(0)) - (a[K] * polys[p](K) if K >= 1 and p in polys else 0)
                if abs(v) > tol * scale:
                    explicit[(l, K, p)] = float(v)
        for j in range(min(L, J) + 1):
            for (e, p) in fs[j]:
                x = e / (2 * lam)
                if x.denominator != 1 and ceil(j + 1 - x) <= L:
                    raise ArithmeticError('non-harmonic exponent in a kept layer')
    return {'poly': poly, 'explicit': explicit}


def _cached_fit(eps, n_m, L):
    name = f'v{_VERSION}_eps{eps.numerator}_{eps.denominator}_m{n_m}_L{L}.pkl'
    d = _cache['dir']
    if d is not None and (d / name).exists():
        with open(d / name, 'rb') as f:
            return pickle.load(f)
    out = _fit(eps, n_m, L)
    if d is not None:
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, 'wb') as f:
            pickle.dump(out, f)
    return out


@lru_cache(maxsize=None)
def _grid_fit(k, n_m, L):
    return _cached_fit(Fr(k, _GRID), n_m, L)


def layer_coefficients(loss=0, n_m=1, layers=2) -> dict:
    """
    Coefficients of layers 1, ..., `layers` of <Σ_j N_1j> from a Fock drive (computed from the exact 1/N_0 series
    on first use and cached): {'poly': {(l, p, m): κ}, 'explicit': {(l, K, p): c}}; layer l contributes
    N_0^{1-l} [Σ κ g^p θ^m G^{(m)}(θ) + Σ c g^p (16 λ³ θ)^K] (plus the orbit term with loss). With loss the
    coefficients are interpolated in ε from the grid ε = k/40.
    """
    if layers > (1 if loss else 4):
        raise NotImplementedError('layers above 4 (1 with loss) are not implemented')
    x = float(loss) * _GRID
    if abs(x - round(x)) < 1e-12:
        return _grid_fit(int(round(x)), n_m, layers)
    k0 = min(max(int(np.floor(x)) - 2, 0), int(1.9 * _GRID) - 5)
    ks = list(range(k0, k0 + 6))
    fits = [_grid_fit(k, n_m, layers) for k in ks]
    w = [np.prod([(x - kk) / (k - kk) for kk in ks if kk != k]) for k in ks]
    out = {}
    for part in ('poly', 'explicit'):
        keys = set().union(*(f[part] for f in fits))
        out[part] = {key: float(sum(wi * f[part].get(key, 0.0) for wi, f in zip(w, fits))) for key in keys}
    return out


def _theta(g, n0, loss):
    lam = 1 - mpmath.mpf(loss) / 2
    return lam, mpmath.exp(2 * lam * mpmath.mpf(g)) / (16 * lam**3 * mpmath.mpf(n0))


def _gamma_mean(n, m, n_m, th):
    return mpmath.rf(n_m, n) * th**(-n_m - n) * mpmath.hyperu(n_m + n, n_m + n + 1 - m, 1 / th)


def _shape_derivative(m, n_m, lam, th):
    return (4 * lam**2 * (-1)**m * mpmath.factorial(m) * th**m
            * (_gamma_mean(m, m + 1, n_m, th) - (m + 1) * _gamma_mean(m, m + 2, n_m, th)))


def _fock_signal(g, n, n_m, loss, layers, nq=100):
    lam, th = _theta(g, n, loss)
    out = 4 * lam**2 * n * th**(-n_m) * mpmath.hyperu(n_m + 1, n_m, 1 / th) * n_m
    if layers:
        co = layer_coefficients(loss, n_m, layers)
        ds = {}
        for (l, p, m), c in co['poly'].items():
            if m not in ds:
                ds[m] = _shape_derivative(m, n_m, lam, th)
            out += n**(1 - l) * c * g**p * ds[m]
        for (l, K, p), c in co['explicit'].items():
            out += n**(1 - l) * c * g**p * (16 * lam**3 * th)**K
        if loss:
            x, w = np.polynomial.laguerre.laggauss(nq)
            eu = orbit_twa(round(float(loss), 15)).U(float(th) * x) @ w
            out += sum(g**p * eu[p] for p in range(len(eu))) / 2
    return out / n_m


def _drive_average(one, n0, loss, nodes):
    from ..numeric.evolution import charlier_nodes
    ns, ws = charlier_nodes(float(n0), nodes)
    ns = np.maximum(ns, 1.0)
    if loss:
        keep = float(loss) * np.sqrt(float(n0) / ns) < 1.5
        ns, ws = ns[keep], ws[keep]
    return float(sum(w * one(mpmath.mpf(n)) for n, w in zip(ns, ws)) / ws.sum())


def signal_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24):
    """
    <N_1> per weak mode (vacuum weak fields, n_m mode pairs, drive of n0 photons, g = χ t √n0) summed over the
    harmonic layers 0, ..., `layers` (default 2 without loss, up to 4; 1 with loss). Layer 0 is
    4 λ² N_0 θ^{-n_m} U(n_m + 1, n_m, 1/θ), θ = e^{2λg} / (16 λ³ N_0); `loss`: ε = γ / (χ √N_0), γ the
    intensity loss rate of every weak mode, λ = 1 - ε/2 (layers >= 1 with loss only for n_m = 1).
    drive='coherent' (|α|² = n0): the average over the Poisson drive photon number (Gauss-Charlier quadrature with
    `nodes` nodes; with loss, nodes with ε √(n0/n) >= 1.5 are left out).
    """
    if layers is None:
        layers = 1 if loss else 2
    g, n0 = mpmath.mpf(g), mpmath.mpf(n0)
    one = lambda n: _fock_signal(g * mpmath.sqrt(n / n0), n, n_m, loss * mpmath.sqrt(n0 / n), layers)
    if drive == 'fock':
        return float(one(n0))
    return _drive_average(one, n0, loss, nodes)


def drive_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24):
    """<N_0> = N_0 - n_m [<N_1> + ε ∫_0^g <N_1> dg'] (exact balance), with <N_1> from `signal_number`."""
    s = lambda x: signal_number(x, n0, n_m, drive, loss, layers, nodes)
    integral = mpmath.quad(s, [0, g]) if loss else 0
    return float(n0 - n_m * (s(g) + loss * integral))


def difference_nrf(g, n0, n_m=1, loss=0, efficiency=1, layers=None):
    """
    Noise reduction factor Var(N_1j - N_2j) / <N_1j + N_2j> of one pair, from the exact relation
    d Var / dg = ε (<N_1j + N_2j> - 2 Var) with <N_1j> from `signal_number`;
    `efficiency`: detection efficiency η, NRF → η NRF + 1 - η.
    """
    eps, g = mpmath.mpf(loss), mpmath.mpf(g)
    sig = lambda x: 2 * signal_number(x, n0, n_m, loss=loss, layers=layers)
    var = eps * mpmath.quad(lambda x: mpmath.exp(-2 * eps * (g - x)) * sig(x), [0, g]) if eps else 0
    return float(efficiency * var / sig(g) + 1 - efficiency)


def echo_dark_port(g, n0, n_m=1):
    """
    Dark-port signal <Σ_j N_1j> / δ² of two stages sharing the drive, equal gains g, signal phase
    π + δ between them (δ << 1, no loss), layer 0: <X F'(X)²> with F(X) = 4 N_0 θ X / (1 + θ X)²,
    X ~ Γ(n_m, 1), θ = e^{2g} / (16 N_0).
    """
    th = mpmath.exp(2 * mpmath.mpf(g)) / (16 * mpmath.mpf(n0))
    s = sum(c * th**n * _gamma_mean(n + 1, 6, n_m, th) for n, c in enumerate((1, -2, 1)))
    return float(16 * mpmath.mpf(n0)**2 * th**2 * s)


def echo_fisher(g, n0, n_m=1):
    """Quantum Fisher information of the phase δ of the same scheme, layer 0: 4 Var N_1(g)."""
    th = mpmath.exp(2 * mpmath.mpf(g)) / (16 * mpmath.mpf(n0))
    m2 = 16 * mpmath.mpf(n0)**2 * th**2 * _gamma_mean(2, 4, n_m, th)
    m1 = 4 * mpmath.mpf(n0) * th * _gamma_mean(1, 2, n_m, th)
    return float(4 * (m2 - m1**2))
