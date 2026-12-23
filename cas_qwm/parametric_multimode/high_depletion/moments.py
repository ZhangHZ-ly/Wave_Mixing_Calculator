"""Exact 1/N_0 expansion of Fock-sector moments of down-conversion from |N_0> with vacuum weak modes, by a moment
solver on a closed operator algebra: without loss the chain algebra p^a B_k of the drive-pair chain (B_k = S_+^k,
k >= 0; W^|k|, k < 0; W = (p + 1)(p + n_m) S_-, generator S_+ - (1 - p/N_0) W), with loss y^a n_1^b n_2^c T_k
(y = N_0 - n_0, T_k = a_0^k a_1†^k a_2†^k / N_0^{|k|/2}; <N_1> only, one pair)."""
from fractions import Fraction as Fr
from math import factorial, comb
import numpy as np
from sympy.core.function import expand
from sympy.core.numbers import Rational
from sympy.core.symbol import symbols
from sympy.polys.domains import QQ
from sympy.polys.polytools import Poly
from sympy.polys.matrices import DomainMatrix

__all__ = ['moment_series']

_y, _n1, _n2, _u, _p = symbols('y n1 n2 u p')


def _basis(D):
    out = []
    for d in range(D + 1):
        for k in range(-d, d + 1):
            r = d - abs(k)
            out += [(k, a, b, r - a - b) for a in range(r + 1) for b in range(r + 1 - a)]
    return out


def _shift(P, j):
    return P.subs({_y: _y - j, _n1: _n1 - j, _n2: _n2 - j}, simultaneous=True)


def _generator(eps, n_m):
    h = Rational(n_m - 1, 2)
    up = (1 - _u * (_y - 1)) * (_n1 * _n2 + h * (_n1 + _n2))
    dn = (1 - _u * _y) * ((_n1 + 1) * (_n2 + 1) + h * (_n1 + _n2 + 2))

    def act(k, P):
        out = {}

        def add(kk, Q):
            out[kk] = out.get(kk, 0) + Q
        for j, c in ((1, -1), (-1, 1)):
            Q = _shift(P, j)
            if j == 1:
                add(k + 1, c * (Q if k >= 0 else Q * up))
                add(k + 1, -c * (P if k >= 0 else P * _shift(dn, k + 1)))
            else:
                add(k - 1, c * (Q if k <= 0 else Q * dn))
                add(k - 1, -c * (P if k <= 0 else P * _shift(up, k - 1)))
        if eps:
            kp = max(k, 0)
            add(k, eps * (P.subs(_n1, _n1 - 1) * (_n1 - kp) - P * (_n1 - Rational(k, 2))))
            add(k, eps * (P.subs(_n2, _n2 - 1) * (_n2 - kp) - P * (_n2 - Rational(k, 2))))
        return out
    return act


def _matrices(D, eps, n_m):
    act = _generator(Rational(eps.numerator, eps.denominator), n_m)
    A0, A1 = {}, {}
    for b in _basis(D):
        k, a, bb, c = b
        if bb > c:
            continue
        r0, r1 = {}, {}
        for kk, Q in act(k, _y**a * _n1**bb * _n2**c).items():
            for (ea, eb, ec, eu), co in Poly(expand(Q), _y, _n1, _n2, _u).terms():
                tgt = r1 if eu else r0
                tgt[(kk, ea, eb, ec)] = tgt.get((kk, ea, eb, ec), 0) + Fr(int(co.p), int(co.q))
        A0[b] = {g: v for g, v in r0.items() if v}
        A1[b] = {g: v for g, v in r1.items() if v}
    return A0, A1


def _int(a, r):
    if a == 0:
        return {(Fr(0), r + 1): Fr(1, r + 1)}
    c = Fr((-1) ** r * factorial(r)) / a ** (r + 1)
    out = {(Fr(0), 0): -c}
    for q in range(r + 1):
        out[(a, q)] = c * (-a) ** q / factorial(q)
    return out


def _conv(nu, mu, q, r):
    out = {}
    for s in range(q + 1):
        c = comb(q, s) * (-1) ** s
        for (e, p), v in _int(mu - nu, r + s).items():
            out[(e + nu, p + q - s)] = out.get((e + nu, p + q - s), 0) + c * v
    return out


def _dm(rows, shape=None):
    rows = [[QQ(v.numerator, v.denominator) for v in r] for r in rows]
    return DomainMatrix(rows, shape or (len(rows), len(rows[0])), QQ)


def _fr(m):
    return [[Fr(int(v.numerator), int(v.denominator)) for v in r] for r in m.to_list()]


def _gen_kernel(S, m):
    n = S.shape[1]
    K = S.nullspace()
    while K.shape[0] < m:
        ns = S.hstack(-K.transpose()).nullspace()
        V, piv = ns.extract(list(range(ns.shape[0])), list(range(n))).rref()
        if len(piv) <= K.shape[0]:
            raise ArithmeticError('wrong eigenvalue multiplicity')
        K = V.extract(list(range(len(piv))), list(range(n)))
    if K.shape[0] != m:
        raise ArithmeticError('wrong eigenvalue multiplicity')
    return K


class _Block:
    def __init__(self, C, eigs):
        n = len(C)
        M = _dm(C, (n, n))
        cols, self.blocks = [], []
        for nu, mult in eigs:
            S = M - DomainMatrix.eye(n, QQ) * QQ(nu.numerator, nu.denominator)
            start = len(cols)
            cols += _fr(_gen_kernel(S, mult))
            self.blocks.append((nu, start, len(cols)))
        V = _dm([[c[i] for c in cols] for i in range(n)], (n, n))
        Vi = V.inv()
        Ct = _fr(Vi * M * V)
        self.V, self.Vi = _fr(V), _fr(Vi)
        self.N = [[[Ct[i][j] - (nu if i == j else 0) for j in range(a, b)] for i in range(a, b)]
                  for nu, a, b in self.blocks]
        self.emax = max(nu for nu, _ in eigs)

    @staticmethod
    def _mv(A, x):
        return [sum(a * b for a, b in zip(row, x) if a and b) for row in A]

    def solve(self, x0, src):
        n = len(self.V)
        out = {}

        def acc(key, a, w, c):
            cur = out.setdefault(key, [Fr(0)] * n)
            for i, v in enumerate(w):
                if v:
                    cur[a + i] += c * v
        z0 = self._mv(self.Vi, x0)
        zs = {key: self._mv(self.Vi, v) for key, v in src.items()}
        for (nu, a, b), Nb in zip(self.blocks, self.N):
            w = z0[a:b]
            for q in range(b - a + 1):
                if not any(w):
                    break
                acc((nu, q), a, w, Fr(1, factorial(q)))
                w = self._mv(Nb, w)
            for (mu, r), v in zs.items():
                w, q = v[a:b], 0
                while any(w) and q <= b - a:
                    for key, c in _conv(nu, mu, q, r).items():
                        acc(key, a, w, c / factorial(q))
                    w = self._mv(Nb, w)
                    q += 1
        return {key: self._mv(self.V, z) for key, z in out.items() if any(z)}


def _eigs(C, eps, d):
    ev = np.linalg.eigvals(np.array([[float(v) for v in row] for row in C])).real
    cand = sorted({2 * a - eps * b for a in range(-d, d + 1) for b in range(2 * d + 1)})
    cf = np.array([float(c) for c in cand])
    vals = {}
    for e in ev:
        c = cand[int(np.argmin(abs(cf - e)))]
        vals[c] = vals.get(c, 0) + 1
    return sorted(vals.items())


def _make_block(C, eps, d):
    return _Block(C, _eigs(C, eps, d))


def _chain_matrices(D, n_m, mismatch):
    s = lambda x: x * (x + n_m - 1)
    t = lambda x: (x + 1) * (x + n_m)
    A0, A1 = {}, {}
    for d in range(D + 1):
        for k in range(-d, d + 1):
            a = d - abs(k)
            f = _p ** a
            sub = lambda x: f.subs(_p, x)
            ow = f * (s(_p - k + 1) if k > 0 else 1)
            wo = sub(_p + 1) * (t(_p) if k > 0 else 1)
            out = {k + 1: sub(_p - 1) * (1 if k >= 0 else s(_p)) - f * (1 if k >= 0 else t(_p - k - 1)),
                   k - 1: ow - wo + _u * (_p * wo - (_p - k) * ow + (ow if mismatch else 0))}
            r0, r1 = {}, {}
            for kk, Q in out.items():
                for (ea, eu), co in Poly(expand(Q), _p, _u).terms():
                    tgt = r1 if eu else r0
                    tgt[(kk, ea)] = tgt.get((kk, ea), 0) + Fr(int(co.p), int(co.q))
            A0[(k, a)] = {g: v for g, v in r0.items() if v}
            A1[(k, a)] = {g: v for g, v in r1.items() if v}
    return A0, A1


def _chain_series(J, keep, n_m, observable):
    obs = (0, 1) if observable == 'n1' else (0, 0)
    D = J + obs[1]
    A0, A1 = _chain_matrices(D, n_m, observable == 'a0')
    deg = lambda b: abs(b[0]) + b[1]
    by = [[(k, d - abs(k)) for k in range(-d, d + 1)] for d in range(D + 1)]
    pos = {b: (d, i) for d in range(D + 1) for i, b in enumerate(by[d])}
    blocks = []
    for d in range(D + 1):
        C = [[Fr(0)] * len(by[d]) for _ in by[d]]
        for b in by[d]:
            for g, v in A0[b].items():
                if deg(g) == d:
                    C[pos[b][1]][pos[g][1]] += v
        blocks.append(_Block(C, [(Fr(2 * j), 1) for j in range(-d, d + 1)]))
    return _propagate(J, keep, D, by, pos, A0, A1, blocks, (0, 0), obs, 0)


def _propagate(J, keep, D, by, pos, A0, A1, blocks, vac, obs, eps):
    m = []
    for j in range(J + 1):
        cur = []
        for d in range(D - j + 1):
            src = {}
            for b in by[d]:
                i = pos[b][1]
                for A, mm in ((A0, cur), (A1, m[j - 1] if j else None)):
                    if mm is None:
                        continue
                    for g, v in A[b].items():
                        dg, ig = pos[g]
                        if A is A0 and dg == d:
                            continue
                        for key, vec in mm[dg].items():
                            if vec[ig]:
                                src.setdefault(key, [Fr(0)] * len(by[d]))[i] += v * vec[ig]
            x0 = [Fr(1 if (j == 0 and b == vac) else 0) for b in by[d]]
            if j > keep:
                th = (2 - eps) * (d + j - keep)
                assert blocks[d].emax < th
                src = {k: v for k, v in src.items() if k[0] >= th}
                cur.append({k: v for k, v in blocks[d].solve(x0, src).items() if k[0] >= th})
            else:
                cur.append(blocks[d].solve(x0, src))
        m.append(cur)
    d1, i1 = pos[obs]
    return [{key: vec[i1] for key, vec in m[j][d1].items() if vec[i1]} for j in range(J + 1)]


def moment_series(eps, J, keep, n_m=1, workers=1, observable='n1'):
    """
    [f_j], <O> = Σ_j N_0^{-j} f_j(g) in the sector N_0, f_j = {(exponent, power of g): coeff}, exact for rational
    ε = `eps` (weak-mode loss; only `observable`='n1' and n_m = 1). `observable`: 'n1' (<N_1> summed over the n_m
    signal modes) or 'a0' (f_N = <N_0| e^{iHt} a_0 e^{-iHt} |N_0 + 1> / sqrt(N_0 + 1) with g = χ t sqrt(N_0)). From
    order keep + 1 on only the layers 0, ..., keep are kept. `workers` > 1 builds the degree blocks in parallel
    processes (with loss only).
    """
    eps = Fr(eps)
    if eps and (n_m != 1 or observable != 'n1'):
        raise ValueError('with loss the moment algebra closes only for <N_1> of one pair')
    if not eps:
        return _chain_series(J, keep, n_m, observable)
    D = J + 1
    A0, A1 = _matrices(D, eps, n_m)
    deg = lambda b: abs(b[0]) + sum(b[1:])
    by = [[b for b in _basis(D) if deg(b) == d and b[2] <= b[3]] for d in range(D + 1)]
    pos = {b: (deg(b), i) for d in range(D + 1) for i, b in enumerate(by[d])}
    pos.update({(k, a, c, bb): pos[(k, a, bb, c)] for (k, a, bb, c) in list(pos)})
    Cs = []
    for d in range(D + 1):
        C = [[Fr(0)] * len(by[d]) for _ in by[d]]
        for b in by[d]:
            for g, v in A0[b].items():
                if deg(g) == d:
                    C[pos[b][1]][pos[g][1]] += v
        Cs.append(C)
    import multiprocessing as mp
    if workers > 1 and D > 3 and not mp.current_process().daemon:
        from ..numeric.evolution import _pool
        args = [(Cs[d], eps, d) for d in range(D, -1, -1)]
        blocks = _pool(min(workers, D + 1)).starmap(_make_block, args, chunksize=1)[::-1]
    else:
        blocks = [_make_block(C, eps, d) for d, C in enumerate(Cs)]
    return _propagate(J, keep, D, by, pos, A0, A1, blocks, (0, 0, 0, 0), (0, 0, 1, 0), eps)
