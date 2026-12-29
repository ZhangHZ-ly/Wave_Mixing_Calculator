"""Harmonic layers of Fock-sector moments (from the exact 1/N_0 series of `moments`), their cumulants, and the
moments they give for Fock and coherent drives."""
import os
import pickle
from tempfile import NamedTemporaryFile
from fractions import Fraction as Fr
from functools import lru_cache
from math import ceil, factorial, prod
from pathlib import Path
import mpmath
import numpy as np
from sympy.core.symbol import Symbol
from sympy.polys.domains import QQ
from sympy.polys.rings import ring
from .moments import moment_series
from .orbit_twa import orbit_twa, _series as _twa_series

__all__ = ['exact_series', 'layer_coefficients', 'layer_cumulants', 'set_layer_cache', 'signal_number',
           'drive_number', 'drive_amplitude', 'difference_nrf', 'echo_dark_port', 'echo_fisher']


def _default_dir():
    root = Path(__file__).resolve().parents[3]
    if root.name not in ('site-packages', 'dist-packages'):
        return root / 'cache' / 'high_depletion'
    user = os.environ.get('LOCALAPPDATA' if os.name == 'nt' else 'XDG_CACHE_HOME')
    return (Path(user) if user else Path.home() / '.cache') / 'cas_qwm' / 'high_depletion'


_cache = {'dir': _default_dir(),
          'workers': max(min((os.cpu_count() or 2) // 2, 8), 1)}
_GRID = 40
_VERSION = 2
_OBS = ('n1', 'a0')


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


def _lead(n_m, observable, K):
    if observable == 'n1':
        return Fr(4 * (-1) ** (K - 1) * K * prod(range(n_m, n_m + K)), 16 ** K)
    return Fr(1) if K == 0 else Fr(2 * (-1) ** K * prod(range(n_m, n_m + K)), 16 ** K)


def _fit(eps, n_m, L, observable='n1'):
    lam = 1 - eps / 2
    d = 1 if observable == 'n1' else 0
    J = (3 * L + 2 if L <= 2 else 4 * L + 1) + 1 - d
    fs = moment_series(eps, J, L, n_m, _cache['workers'], observable)
    a = {K: fs[K - d][(2 * lam * K, 0)] for K in range(d, J + d + 1)}
    for K, v in a.items():
        assert v * lam ** (3 * K - 2 * d) == _lead(n_m, observable, K)
    twa = {}
    if eps:
        if n_m != 1:
            raise NotImplementedError('the lossy layer 1 is derived for one mode pair')
        Y = _twa_series(float(eps), J + 1)[3][:, :, 0]
        twa = {(K, p): Fr(Y[K, p] * factorial(K) / 2 / float(16 * lam**3) ** K) for K in range(J + 1) for p in range(Y.shape[1])}
    tol = 0 if not eps else Fr(1, 10**9)
    num = float if eps else (lambda v: v)
    poly, explicit = {}, {}
    for l in range(1, L + 1):
        Kmax = J + d - l
        R = {}
        for K in range(d - l, Kmax + 1):
            f = fs[K - d + l]
            ps = {p for (e, p) in f if e == 2 * lam * K} | ({p for (k, p) in twa if k == K} if l == 1 else set())
            R[K] = {p: f.get((2 * lam * K, p), Fr(0)) - (twa.get((K, p), 0) if l == 1 else 0) for p in ps}
        pmax = max([p for K in R for p in R[K]] + [0])
        r = {K: {p: R[K].get(p, Fr(0)) / a[K] for p in range(pmax + 1)} for K in range(d, Kmax + 1)}
        scale = max([abs(v) for x in r.values() for v in x.values()] + [1])
        found = None
        for K0 in range(d, Kmax - 2 * l):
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
                    poly[(l, p, m)] = num(c)
        for K in range(d - l, K0):
            for p in range(pmax + 1):
                v = R[K].get(p, Fr(0)) - (a[K] * polys[p](K) if K >= d and p in polys else 0)
                if abs(v) > tol * scale:
                    explicit[(l, K, p)] = num(v)
        for j in range(min(L, J) + 1):
            for (e, p) in fs[j]:
                x = e / (2 * lam)
                if x.denominator != 1 and ceil(j + d - x) <= L:
                    raise ArithmeticError('non-harmonic exponent in a kept layer')
    return {'poly': poly, 'explicit': explicit}


def _load(path):
    try:
        with path.open('rb') as f:
            return pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError):
        return None


def _save(path, value):
    # Publish a complete file even when multiple workers compute the same entry.
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            pickle.dump(value, f)
        tmp.replace(path)
    except OSError:
        pass  # A cache write is optional, e.g. a Windows reader holds the file.
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _cached_fit(eps, n_m, L, observable='n1'):
    name = f'v{_VERSION}_{observable}_eps{eps.numerator}_{eps.denominator}_m{n_m}_L{L}.pkl'
    d = _cache['dir']
    if d is not None and (cached := _load(d / name)) is not None:
        return cached
    out = _fit(eps, n_m, L, observable)
    if d is not None:
        _save(d / name, out)
    return out


@lru_cache(maxsize=None)
def _grid_fit(k, n_m, L, observable='n1'):
    return _cached_fit(Fr(k, _GRID), n_m, L, observable)


def layer_coefficients(loss=0, n_m=1, layers=2, observable='n1') -> dict:
    """
    Coefficients of layers 1, ..., `layers` (up to 4; 1 with loss) of a Fock-sector moment, computed from the exact
    1/N_0 series on first use and cached: {'poly': {(l, p, m): κ}, 'explicit': {(l, K, p): c}}. `observable`='n1':
    <Σ_j N_1j>, layer l is N_0^{1-l} [Σ κ g^p θ^m G^{(m)}(θ) + Σ c g^p (16 λ³ θ)^K] (plus the orbit term with loss),
    with loss interpolated in ε from the grid ε = k/40; 'a0' (no loss): the sector amplitude f_N of `moment_series`,
    layer l is N_0^{-l} [Σ κ g^p θ^m F^{(m)}(θ) + Σ c g^p (16 θ)^K].
    """
    if observable not in _OBS:
        raise ValueError(f'observable must be one of {_OBS}')
    if layers > (1 if loss else 4) or (loss and observable != 'n1'):
        raise NotImplementedError('layers above 4 (with loss: above 1, or another observable than n1) are not implemented')
    x = float(loss) * _GRID
    if abs(x - round(x)) < 1e-12:
        co = _grid_fit(int(round(x)), n_m, layers, observable)
        return {part: {k: float(v) for k, v in co[part].items()} for part in co}
    k0 = min(max(int(np.floor(x)) - 2, 0), int(1.9 * _GRID) - 5)
    ks = list(range(k0, k0 + 6))
    fits = [_grid_fit(k, n_m, layers) for k in ks]
    w = [np.prod([(x - kk) / (k - kk) for kk in ks if kk != k]) for k in ks]
    out = {}
    for part in ('poly', 'explicit'):
        keys = set().union(*(f[part] for f in fits))
        out[part] = {key: float(sum(wi * float(f[part].get(key, 0.0)) for wi, f in zip(w, fits))) for key in keys}
    return out


def layer_cumulants(layers=2, observable='n1') -> list:
    """
    [c_1, ..., c_layers] (no loss) as sympy polynomials in n, g and n_m: ln(1 + Σ_l N_0^{-l} P_l) = Σ_l N_0^{-l} c_l
    at the harmonic θ^n, P_l the polynomial part of layer l (κ terms with θ^m G^{(m)} → n(n-1)...(n-m+1)).
    c_l has total degree <= l + 1 in (n, n_m); it is interpolated from n_m = 1, ..., l + 2 and checked on n_m = l + 3.
    """
    R, e, n, g, M = ring('e,n,g,M', QQ)

    def trunc(p):
        return R({k: v for k, v in p.items() if k[0] <= layers})

    def log1p(u):
        out, term = R.zero, R.one
        for k in range(1, layers + 1):
            term = trunc(term * u)
            out += term * QQ((-1) ** (k + 1), k)
        return out

    def cum(m):
        co = _grid_fit(0, m, layers, observable)['poly']
        P = R.zero
        for (l, p, k), v in co.items():
            ff = R.one
            for i in range(k):
                ff *= n - i
            P += e**l * g**p * ff * QQ(v.numerator, v.denominator)
        return log1p(P)

    ms = list(range(1, layers + 4))
    vals = {m: cum(m) for m in ms}
    out = []
    for l in range(1, layers + 1):
        pts = ms[:l + 2]
        part = lambda m: R({k: v for k, v in vals[m].items() if k[0] == l})
        c = R.zero
        for m in pts:
            w = R.one
            for o in pts:
                if o != m:
                    w *= (M - o) * QQ(1, m - o)
            c += part(m) * w
        for m in ms[l + 2:]:
            if c.subs(M, m) != part(m):
                raise ArithmeticError(f'c_{l} is not a polynomial of degree {l + 1} in n_m')
        out.append(c.as_expr(Symbol('e'), Symbol('n'), Symbol('g'), Symbol('n_m')).subs(Symbol('e'), 1))
    return out


_series = {}


def exact_series(J, n_m=1, loss=0, observable='n1') -> list:
    """
    The exact coefficients [f_0, ..., f_J] of a Fock-sector moment Σ_j N_0^{-j} f_j(g) (vacuum weak modes,
    g = χ t √N_0), each f_j = {(e, p): c} for the terms c g^p e^{e g}; `observable` as in `moment_series` ('n1':
    <Σ_j N_1j>; 'a0': the sector amplitude f_N), `loss` = ε rational ('n1', n_m = 1). Cached.
    """
    eps = Fr(loss) if isinstance(loss, (int, Fr)) else Fr(str(loss))
    key = (eps, n_m, observable)
    if key in _series and len(_series[key]) > J:
        return _series[key][:J + 1]
    d = _cache['dir']
    tag = f'v{_VERSION}_series_{observable}_eps{eps.numerator}_{eps.denominator}_m{n_m}_J'
    if d is not None and d.exists():
        for f in d.glob(tag + '*.pkl'):
            if int(f.stem[len(tag):]) >= J and (cached := _load(f)) is not None:
                _series[key] = cached
                return cached[:J + 1]
    out = moment_series(eps, J, J, n_m, _cache['workers'], observable)
    _series[key] = out
    if d is not None:
        _save(d / f'{tag}{J}.pkl', out)
    return out


def _theta(g, n0, loss):
    lam = 1 - mpmath.mpf(loss) / 2
    return lam, mpmath.exp(2 * lam * mpmath.mpf(g)) / (16 * lam**3 * mpmath.mpf(n0))


def _gamma_mean(n, m, n_m, th):
    return mpmath.rf(n_m, n) * th**(-n_m - n) * mpmath.hyperu(n_m + n, n_m + n + 1 - m, 1 / th)


def _shape_derivative(m, n_m, lam, th):
    return (4 * lam**2 * (-1)**m * mpmath.factorial(m) * th**m
            * (_gamma_mean(m, m + 1, n_m, th) - (m + 1) * _gamma_mean(m, m + 2, n_m, th)))


def _amplitude_derivative(m, n_m, th):
    if m == 0:
        return 2 * _gamma_mean(0, 1, n_m, th) - 1
    return 2 * (-1)**m * mpmath.factorial(m) * th**m * _gamma_mean(m, m + 1, n_m, th)


def _sector(g, n, n_m, loss, layers, observable='n1', nq=100):
    lam, th = _theta(g, n, loss)
    if observable == 'n1':
        out, d, shape = 4 * lam**2 * n * th**(-n_m) * mpmath.hyperu(n_m + 1, n_m, 1 / th) * n_m, 1, _shape_derivative
    else:
        out, d, shape = _amplitude_derivative(0, n_m, th), 0, lambda m, n_m, lam, th: _amplitude_derivative(m, n_m, th)
    if layers:
        co = layer_coefficients(loss, n_m, layers, observable)
        ds = {}
        for (l, p, m), c in co['poly'].items():
            if m not in ds:
                ds[m] = shape(m, n_m, lam, th)
            out += n**(d - l) * c * g**p * ds[m]
        for (l, K, p), c in co['explicit'].items():
            out += n**(d - l) * c * g**p * (16 * lam**3 * th)**K
        if loss:
            x, w = np.polynomial.laguerre.laggauss(nq)
            eu = orbit_twa(round(float(loss), 15)).U(float(th) * x) @ w
            out += sum(g**p * eu[p] for p in range(len(eu))) / 2
    return out / n_m if observable == 'n1' else out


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
    First depletion only. For later lossless returns use spectral_number or chain_moment.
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
    one = lambda n: _sector(g * mpmath.sqrt(n / n0), n, n_m, loss * mpmath.sqrt(n0 / n), layers)
    if drive == 'fock':
        return float(one(n0))
    return _drive_average(one, n0, loss, nodes)


def drive_number(g, n0, n_m=1, drive='fock', loss=0, layers=None, nodes=24):
    """<N_0> = N_0 - n_m [<N_1> + ε ∫_0^g <N_1> dg'] (exact balance), with <N_1> from `signal_number`."""
    s = lambda x: signal_number(x, n0, n_m, drive, loss, layers, nodes)
    integral = mpmath.quad(s, [0, g]) if loss else 0
    return float(n0 - n_m * (s(g) + loss * integral))


def drive_amplitude(g, n0, n_m=1, layers=None, nodes=24):
    """
    <a_0>/α for a coherent drive |α>, |α|² = n0 (vacuum weak fields, n_m mode pairs, no loss), summed over the layers
    0, ..., `layers` (default 2, up to 4) of the sector amplitude and averaged over the Poisson drive photon number
    (Gauss–Charlier quadrature with `nodes` nodes). Layer 0 is <(1 - θX)/(1 + θX)>, X ~ Γ(n_m, 1).
    """
    if layers is None:
        layers = 2
    g, n0 = mpmath.mpf(g), mpmath.mpf(n0)
    return _drive_average(lambda n: _sector(g * mpmath.sqrt(n / n0), n, n_m, 0, layers, 'a0'), n0, 0, nodes)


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
