"""
Collective spins in Schwinger bosons: the spin operators of sympy.physics.quantum.spin as two-mode boson
expressions, and Dicke / spin-coherent states as FockState. With the modes chosen as wave-mixing modes the
spin models become wave-mixing problems, e.g. Tavis–Cummings g(a J+ + a† J-) with Schwinger(a_p, a_i) and
cavity a_s is the three-wave-mixing Hamiltonian, the fully inverted state |j, j> the Fock pump |2j>.
"""
from sympy.core.function import expand
from sympy.core.numbers import I
from sympy.core.symbol import Symbol
from sympy.core.sympify import sympify
from sympy.functions.combinatorial.factorials import binomial
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.miscellaneous import sqrt
from sympy.functions.elementary.trigonometric import cos, sin
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.dagger import Dagger
from sympy.physics.quantum.spin import SpinOpBase, J2Op, JminusOp, JplusOp, JxOp, JyOp, JzOp
from .pattern_perturb import FockState

__all__ = ['Schwinger']


class Schwinger:
    """Spin `name` in the boson modes `up` (b) and `down` (c), BosonOps or names:
    J+ = b†c, J- = c†b, Jz = (N_b - N_c)/2, j = (N_b + N_c)/2."""

    def __init__(self, up='b', down='c', name='J'):
        self.b = up if isinstance(up, BosonOp) else BosonOp(up)
        self.c = down if isinstance(down, BosonOp) else BosonOp(down)
        self.name = Symbol(name) if isinstance(name, str) else name
        b, c = self.b, self.c
        jp, jm = Dagger(b) * c, Dagger(c) * b
        jj = (Dagger(b) * b + Dagger(c) * c) / 2
        self.ops = {JplusOp: jp, JminusOp: jm, JzOp: (Dagger(b) * b - Dagger(c) * c) / 2,
                    JxOp: (jp + jm) / 2, JyOp: (jp - jm) / (2 * I), J2Op: expand(jj * (jj + 1))}

    def __getattr__(self, item):
        key = {'jp': JplusOp, 'jm': JminusOp, 'jz': JzOp, 'jx': JxOp, 'jy': JyOp, 'j2': J2Op}.get(item)
        if key is None:
            raise AttributeError(item)
        return self.ops[key]

    def __call__(self, expr):
        """`expr` with its spin operators of this name (Jx, Jy, Jz, J+, J-, J²) replaced by boson expressions."""
        expr = sympify(expr)
        rep = {a: self.ops[type(a)] for a in expr.atoms(SpinOpBase)
               if type(a) in self.ops and a.args[0] == self.name}
        return expand(expr.xreplace(rep))

    def _state(self, amps):
        swap = str(self.c.name) < str(self.b.name)
        return FockState([self.b, self.c], [], {(k[::-1] if swap else k): v for k, v in amps.items()})

    def dicke(self, j, m):
        """|j, m> = |j + m>_b |j - m>_c."""
        j, m = sympify(j), sympify(m)
        return self._state({(j + m, j - m): 1})

    def coherent(self, j, theta, phi=0):
        """Spin-coherent state along (θ, φ): <J> = j (sin θ cos φ, sin θ sin φ, cos θ)."""
        n = int(2 * sympify(j))
        cs, sn = cos(sympify(theta) / 2), exp(I * phi) * sin(sympify(theta) / 2)
        return self._state({(k, n - k): sqrt(binomial(n, k)) * cs**k * sn**(n - k) for k in range(n + 1)})
