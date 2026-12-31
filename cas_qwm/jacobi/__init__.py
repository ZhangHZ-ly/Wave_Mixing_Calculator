"""
Jacobi elliptic functions and the elliptic-polynomial algebra built on them.

- jacobi: SymPy functions jacobi_sn, jacobi_cn, jacobi_dn, jacobi_epsilon with closed-form
  derivatives in both arguments and mpmath evaluation.
- elliptic_algebra: EllipticTail coefficients and their expansion by pattern key.
The Lamé solver is in ../dsolve_lame.py. twm_dual_stimulated applies them to three-wave mixing with two strong inputs.
"""
from .jacobi import jacobi_sn, jacobi_cn, jacobi_dn, jacobi_epsilon
from . import elliptic_algebra
from .elliptic_algebra import EllipticTail, EllipticAlgebra, EllipticExpansion

__all__ = ['jacobi_sn', 'jacobi_cn', 'jacobi_dn', 'jacobi_epsilon', 'elliptic_algebra',
           'EllipticTail', 'EllipticAlgebra', 'EllipticExpansion']
