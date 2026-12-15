"""Borel–Padé summation of the exact 1/N_0 series of <N_1> (cf. Xing & Ralph, arXiv:2610.39387, SM B.3–B.4)."""
import pickle
from fractions import Fraction as Fr
import mpmath
from .moments import moment_series
from .layers import _cache, _VERSION, _drive_average

__all__ = ['borel_pade', 'signal_series', 'signal_number_bp']


def _trim(c):
    c = list(c)
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def _pade(b, L, M):
    while M:
        try:
            p, q = mpmath.pade(b[:L + M + 1], L, M)
            return _trim(p), _trim(q)
        except (ZeroDivisionError, TypeError):
            M -= 1
    return _trim(b[:L + 1]), [mpmath.mpf(1)]


def _divmod(p, q):
    p = list(p)
    A = [mpmath.mpf(0)] * max(len(p) - len(q) + 1, 0)
    for k in range(len(p) - len(q), -1, -1):
        c = p[k + len(q) - 1] / q[-1]
        A[k] = c
        for i, qi in enumerate(q):
            p[k + i] -= c * qi
    return A, p[:len(q) - 1]


def _poly(c, s):
    return mpmath.polyval(c[::-1], s) if c else 0


def _is_real(z, tol):
    return abs(mpmath.im(z)) <= tol * max(abs(z), 1)


def _stieltjes(b, s, tol):
    if s == 1:
        if _is_real(b, tol) and mpmath.re(b) < 0:
            return -mpmath.exp(b) * mpmath.ei(-mpmath.re(b))
        return mpmath.exp(b) * mpmath.e1(b)
    if _is_real(b, tol) and mpmath.re(b) < 0:
        return mpmath.re(mpmath.meijerg([[0], []], [[0] * (s + 1), []], mpmath.mpc(mpmath.re(b), 0)))
    return mpmath.meijerg([[0], []], [[0] * (s + 1), []], b)


def _laplace_ray(p, q, x, angle):
    out = []
    for sgn in (1, -1):
        w = mpmath.expjpi(sgn * angle / mpmath.pi)
        f = lambda r: mpmath.exp(-r * w) * _poly(p, x * r * w) / _poly(q, x * r * w) * w
        out.append(mpmath.quad(f, [0, 1, 10, mpmath.inf]))
    return (out[0] + out[1]) / 2


def borel_pade(coeffs, x, L=None, M=None, gevrey=1, dps=30):
    """
    Borel–Padé sum of Σ_n coeffs[n] x^n (x > 0): the Padé approximant [L/M] (L + M <= len(coeffs) - 1; default
    L + M = len(coeffs) - 1, M = L or L + 1) of the Borel transform B(s) = Σ_n coeffs[n] s^n / (n!)^gevrey, then
    ∫_0^∞ K(u) B(x u) du, K the density of a product of `gevrey` independent unit exponentials (K = e^{-u} for
    gevrey = 1), in closed form by partial fractions (exponential integrals; Meijer G for gevrey > 1). Poles of
    the approximant on the positive axis are taken as principal values. mpmath at `dps` digits.
    """
    with mpmath.workdps(dps):
        a = [mpmath.mpmathify(c) for c in coeffs]
        n = len(a) - 1
        if M is None:
            M = (n + 1) // 2 if L is None else n - L
        if L is None:
            L = n - M
        if L < 0 or M < 0 or L + M > n:
            raise ValueError('need L, M >= 0 and L + M <= len(coeffs) - 1')
        x = mpmath.mpmathify(x)
        if x == 0:
            return +a[0]
        b = [c / mpmath.factorial(k) ** gevrey for k, c in enumerate(a[:L + M + 1])]
        p, q = _pade(b, L, M)
        tol = mpmath.mpf(10) ** (5 - dps)
        real = all(_is_real(c, tol) for c in a)
        roots = []
        if len(q) > 1:
            try:
                roots = mpmath.polyroots(q[::-1], maxsteps=200, extraprec=2 * dps)
            except mpmath.libmp.NoConvergence:
                if gevrey != 1:
                    raise
                out = _laplace_ray(p, q, x, mpmath.mpf('0.05'))
                return mpmath.re(out) if real else out
        A, R = _divmod(p, q)
        out = sum(c * mpmath.factorial(k) ** gevrey * x**k for k, c in enumerate(A))
        dq = [k * c for k, c in enumerate(q)][1:]
        for r in roots:
            out += _poly(R, r) / _poly(dq, r) / x * _stieltjes(-r / x, gevrey, tol)
        return mpmath.re(out) if real else out


_series = {}


def _eps(loss):
    return Fr(loss) if isinstance(loss, (int, Fr)) else Fr(str(loss))


def signal_series(J, n_m=1, loss=0) -> list:
    """
    The exact coefficients [f_0, ..., f_J] of <Σ_j N_1j> = Σ_j N_0^{-j} f_j(g) (Fock drive, vacuum weak modes,
    g = χ t √N_0), each f_j = {(e, p): c} for the terms c g^p e^{e g}; `loss` = ε (rational; n_m = 1 with loss).
    Computed by `moment_series` on first use (without loss seconds up to J ≈ 12, with loss minutes from J ≈ 8 on)
    and cached with the layer coefficients.
    """
    eps = _eps(loss)
    key = (eps, n_m)
    if key in _series and len(_series[key]) > J:
        return _series[key][:J + 1]
    d = _cache['dir']
    tag = f'v{_VERSION}_series_eps{eps.numerator}_{eps.denominator}_m{n_m}_J'
    if d is not None and d.exists():
        for f in d.glob(tag + '*.pkl'):
            if int(f.stem[len(tag):]) >= J:
                with open(f, 'rb') as fh:
                    _series[key] = pickle.load(fh)
                return _series[key][:J + 1]
    out = moment_series(eps, J, J, n_m, _cache['workers'])
    _series[key] = out
    if d is not None:
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f'{tag}{J}.pkl', 'wb') as fh:
            pickle.dump(out, fh)
    return out


def _values(fs, g):
    q = lambda r: mpmath.mpf(r.numerator) / r.denominator
    return [sum(q(c) * g**p * mpmath.exp(q(e) * g) for (e, p), c in f.items()) for f in fs]


def signal_number_bp(g, n0, n_m=1, drive='fock', loss=0, order=10, L=None, M=None, nodes=24, dps=None):
    """
    <N_1> per weak mode as `signal_number`, from the Borel–Padé sum (`borel_pade`, [L/M]) of the exact series
    `signal_series(order, n_m, loss)` in 1/N_0 at fixed g, instead of the layers; valid through the first
    depletion. `dps` defaults to 30 + 6 order (the series cancels strongly past the depletion peak). drive='coherent': the Poisson average as in `signal_number` (only without loss).
    """
    if loss and drive != 'fock':
        raise NotImplementedError('the coherent drive average needs the series at every ε; use loss=0')
    fs = signal_series(order, n_m, loss)
    dps = dps or 30 + 6 * order
    with mpmath.workdps(dps):
        g, n0 = mpmath.mpf(g), mpmath.mpf(n0)

        def one(n):
            return borel_pade(_values(fs, g * mpmath.sqrt(n / n0)), 1 / n, L, M, dps=dps) / n_m
        if drive == 'fock':
            return float(one(n0))
        return _drive_average(one, n0, 0, nodes)
