"""Exact references for down-conversion from a Fock or coherent drive with vacuum weak modes (no loss): evolution on
the drive-pair chain and its exact truncated Taylor series."""
from fractions import Fraction as Fr
from functools import lru_cache
from math import comb, factorial
import mpmath
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.stats import poisson
from sympy.functions.combinatorial.numbers import stirling
from sympy.polys.domains import QQ
from sympy.polys.rings import ring

__all__ = ['chain_moment', 'taylor_moment', 'chain_moments', 'two_time_moments']

_OBS = ('n1', 'a0')


def _sectors(n0, drive):
    if drive == 'fock':
        return np.array([int(n0)]), np.ones(1)
    w = 10 * np.sqrt(n0) + 10
    ns = np.arange(max(int(n0 - w), 0), int(n0 + w) + 1)
    ps = poisson.pmf(ns, n0)
    return ns, ps / ps.sum()


def _evolve(n, n_m, taus):
    p = np.arange(n)
    e, V = eigh_tridiagonal(np.zeros(n + 1), np.sqrt((n - p) * (p + 1.0) * (p + n_m)))
    return V @ (np.exp(-1j * np.outer(e, taus)) * V[0][:, None])


def chain_moment(g, n0, n_m=1, drive='fock', observable='n1'):
    """
    Exact <N_1> per weak mode ('n1') or <a_0>/α ('a0') at g = χ t √n0 (scalar or array), n_m mode pairs, from the
    evolution on the drive-pair chain |N - p>|p>: drive='fock' the sector N = n0 ('a0': the sector amplitude
    <N| e^{iHt} a_0 e^{-iHt} |N + 1> / sqrt(N + 1), <a_0> itself is 0), 'coherent' the Poisson sum over sectors
    (|α|² = n0).
    """
    if observable not in _OBS:
        raise ValueError(f'observable must be one of {_OBS}')
    gs = np.atleast_1d(np.asarray(g, dtype=float))
    taus = gs / np.sqrt(n0)
    ns, ws = _sectors(n0, drive)
    out = np.zeros(len(gs))
    nxt = None
    for n, w in zip(ns, ws):
        psi = _evolve(int(n), n_m, taus) if nxt is None else nxt
        if observable == 'n1':
            out += w * (np.arange(n + 1) @ np.abs(psi) ** 2) / n_m
        else:
            nxt = _evolve(int(n) + 1, n_m, taus)
            q = np.arange(n + 1)
            out += w * np.real(np.sum(np.conj(psi) * nxt[:-1] * np.sqrt(1 - q / (n + 1.0))[:, None], axis=0))
            if drive == 'fock':
                nxt = None
    return out if np.ndim(g) else float(out[0])


def _walk(order, n_m, N, shift=0):
    """Left and right powers of the unscaled chain in dual bases."""
    R = N.ring
    w = lambda p: (N + shift - p) * (p + 1) * (p + n_m)
    cols, rows = [[R.one]], [[R.one]]
    for _ in range(order):
        v, u = cols[-1], rows[-1]
        nv, nu = [R.zero] * (len(v) + 1), [R.zero] * (len(u) + 1)
        for q, c in enumerate(v):
            nv[q + 1] += w(q) * c
            if q:
                nv[q - 1] += c
        for q, c in enumerate(u):
            nu[q + 1] += c
            if q:
                nu[q - 1] += w(q - 1) * c
        cols.append(nv)
        rows.append(nu)
    return cols, rows

def _limiting_moments(order, n_m):
    """Vacuum moments of iH at 1/N=0, using only integer paths."""
    v = [1]
    moments = []
    for j in range(order + 1):
        moments.append((-1)**(j//2) * v[0])
        w = [0] * (len(v) + 1)
        for q, c in enumerate(v):
            w[q+1] += c
            if q:
                w[q-1] += q * (q-1+n_m) * c
        v = w
    return moments


def _normalized(poly, degree):
    # Divide an even path of length 2d by N**d and index by powers of 1/N.
    return {degree - j: Fr(int(v.numerator), int(v.denominator)) for (j,), v in poly.items()}


def chain_moments(order, n_m=1):
    """List of <0|H^(2j)|0>, j=0..order, as {power of 1/N: Fraction}. H is scaled by sqrt(N)."""
    if order < 0 or n_m < 1:
        raise ValueError('order must be nonnegative and n_m positive')
    _, N = ring('N', QQ)
    cols, _ = _walk(2 * order, n_m, N)
    return [_normalized(cols[2*j][0], j) for j in range(order + 1)]


def two_time_moments(order, n_m=1):
    """{(a,b): {j: coefficient of N^(-j)}} for <0|H^a p H^b|0>, a+b <= order.
    p counts all pairs. Odd total degrees vanish and are omitted. H is scaled by sqrt(N).
    """
    if order < 0 or n_m < 1:
        raise ValueError('order must be nonnegative and n_m positive')
    R, N = ring('N', QQ)
    cols, rows = _walk(order, n_m, N)
    out = {}
    for r in range(0, order + 1, 2):
        for a in range(r // 2 + 1):
            b = r - a
            p = sum((q * u * v for q, (u, v) in enumerate(zip(rows[a], cols[b])) if q), R.zero)
            out[a, b] = _normalized(p, r // 2)
            if a != b:
                out[b, a] = out[a, b].copy()
    return out


@lru_cache(maxsize=None)
def _taylor(order, n_m):
    R, N = ring('N', QQ)

    cN, rN = _walk(order, n_m, N)
    c1, _ = _walk(order, n_m, N, 1)
    out = {'n1': [], 'a0': []}
    for r in range(0, order + 1, 2):
        sn, sa = R.zero, R.zero
        for a in range(r + 1):
            b, u = r - a, rN[a]
            f = comb(r, a) * (-1) ** b
            sn += f * sum((u[q] * q * cN[b][q] for q in range(min(len(u), len(cN[b])))), R.zero)
            s0 = sum((u[q] * c1[b][q] for q in range(min(len(u), len(c1[b])))), R.zero)
            s1 = sum((u[q] * q * c1[b][q] for q in range(min(len(u), len(c1[b])))), R.zero)
            sa += f * (s0 - s1.exquo(N + 1))
        c = QQ((-1) ** (r // 2), factorial(r))
        out['n1'].append(sn * c * QQ(1, n_m))
        out['a0'].append(sa * c)
    return {k: [{e[0]: Fr(int(v.numerator), int(v.denominator)) for e, v in P.items()} for P in ps] for k, ps in out.items()}


def _touchard(P):
    out = {}
    for k, c in P.items():
        for j in range(k + 1):
            out[j] = out.get(j, 0) + c * int(stirling(k, j))
    return out


def taylor_moment(g, n0, n_m=1, drive='fock', observable='n1', order=16):
    """
    The same moment as `chain_moment` from its exact Taylor series in τ = χ t = g / √n0 truncated after τ^order:
    per sector path sums on the chain (polynomials in N), for drive='coherent' averaged with E[N^k] = Σ_j S(k, j) n0^j.
    Converges for every g, but needs order >> g n0 terms.
    """
    if observable not in _OBS:
        raise ValueError(f'observable must be one of {_OBS}')
    cs = _taylor(order + order % 2, n_m)[observable]
    if drive != 'fock':
        cs = [_touchard(P) for P in cs]
    with mpmath.workdps(30 + order):
        x = mpmath.mpf(n0)
        vals = [sum(mpmath.mpf(c.numerator) / c.denominator * x ** k for k, c in P.items()) for P in cs]

        def one(gv):
            t2 = (mpmath.mpf(gv) / mpmath.sqrt(x)) ** 2
            return float(sum(v * t2 ** i for i, v in enumerate(vals) if 2 * i <= order))
        return np.array([one(v) for v in np.atleast_1d(g)]) if np.ndim(g) else one(g)
