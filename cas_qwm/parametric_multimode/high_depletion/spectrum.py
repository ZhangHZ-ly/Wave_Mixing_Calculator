"""Spectral data of the lossless drive chain. See the Chinese notes, sections 4.2, 4.5 and 4.6."""
from fractions import Fraction as Fr
from functools import lru_cache
from math import comb
from sympy import Matrix, QQ
from sympy.polys.rings import ring

from .exact import chain_moments


@lru_cache(maxsize=32)
def _match(n_m, order):
    # z=1/N_W, x=shifted frequency. Integrate against the limiting spectral measure.
    R, z, x = ring('z,x', QQ)
    J = 7
    moments = chain_moments(J + order, n_m)
    mu = [QQ(m[0]) for m in moments]
    alpha = QQ(n_m + 1, 2)
    shift, weight = {}, {}

    for k in range(1, order + 1):
        def cut(p):
            return R.from_dict({e: v for e, v in p.items() if e[0] <= k})

        # Inverse of x=w+z²P1(w)+z⁴P2(w) through the already determined orders.
        w = x
        for _ in range(2):
            w = x - sum((cut(z**r * w**i) * v for (r, i), v in shift.items()), R.zero)
        logw = sum((cut(z**r * w**i) * v for (r, i), v in weight.items()), R.zero)
        expw = R.one
        for i in range(k, 0, -1):
            expw = R.one + cut(expw * logw) * QQ(1, i)
        body = cut(w.diff(x) * expw)
        w2 = cut(w * w)
        even = range(0, k + 2, 2)
        odd = range(1, k + 2, 2) if k % 2 == 0 else ()
        rows, rhs = [], []
        for j in range(J + 1):
            # H_W = sqrt(N/N_W) H. Convert each exact moment to the Weyl clock.
            target = sum(QQ(c) * comb(j-r, k-r) * (-alpha)**(k-r)
                         for r, c in moments[j].items() if r <= k)
            known = sum(v * mu[d//2] for (r, d), v in body.items() if r == k)
            # At this order a shift x^i contributes -d/dx (x^(2j+i)).
            rows.append([mu[j+i//2] for i in even] +
                        [-(2*j+i)*mu[j+(i-1)//2] for i in odd])
            rhs.append(target - known)
            body = cut(body * w2)
        # Solve the overdetermined system exactly, including the redundant moments.
        sol, free = Matrix(rows).gauss_jordan_solve(Matrix(rhs))
        if free.rows:
            raise ArithmeticError('spectral moment constraints are underdetermined')
        weight.update({(k, i): QQ.convert(v) for i, v in zip(even, sol)})
        shift.update({(k, i): QQ.convert(v) for i, v in zip(odd, sol[len(even):])})
    return tuple({key: Fr(int(v.numerator), int(v.denominator)) for key, v in data.items()}
                 for data in (shift, weight))


def spectral_weights(n_m=1, order=5):
    """Log-weight coefficients through order five. This does not determine the order-five kernel."""
    if not 1 <= order <= 5 or int(order) != order or int(n_m) != n_m or n_m < 1:
        raise ValueError('expected integer order 1..5 and positive integer n_m')
    return _match(int(n_m), int(order))[1].copy()


def spectral_coefficients(n_m=1, order=4):
    """Exact coefficients {(inverse Weyl order, frequency power): Fraction}.
    Shift and log weight are matched to chain moments. Phase remainder and
    diagonal shift use the zero-mode and two-time results of §4.5–4.6 (Q4=0).
    """
    if not 1 <= order <= 4 or int(order) != order:
        raise ValueError('order must be between 1 and 4')
    m = int(n_m)
    if m < 1 or m != n_m:
        raise ValueError('n_m must be a positive integer')
    shift, weight = _match(m, int(order))
    phase = {(2, 1): Fr(44+30*m-15*m*m, 192), (2, 3): Fr(-17, 96),
             (4, 1): Fr(-(5835*m**4-23340*m**3-40140*m*m+126960*m+105664), 491520),
             (4, 3): Fr(9874+4182*m-2091*m*m, 24576), (4, 5): Fr(-17527, 163840)}
    diag = {(1, 0): Fr(m*(m-2), 16), (1, 2): Fr(3, 16),
            (3, 0): Fr(9*m*(m+2)*(m-2)*(m-4), 2048),
            (3, 2): Fr(9*(9*m*m-18*m-22), 1024), (3, 4): Fr(225, 2048)}
    return {name: {key: v for key, v in data.items() if key[0] <= order}
            for name, data in zip(('shift', 'log_weight', 'phase', 'diagonal'), (shift, weight, phase, diag))}
