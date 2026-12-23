"""Weak-field ladders of the exact numerical evolution."""
from dataclasses import dataclass

__all__ = []


@dataclass(frozen=True)
class Chain:
    """
    A group of weak modes with a common phase mismatch, evolving on su(1,1) ladders |k, m> of
    pair excitations m, raised by K_+ = Σ a_1† a_2† (a_1†² / 2 for a degenerate mode), with
    K_0 = Σ(1 + N_1 + N_2) / 2 = k + m; the groups are coupled only through the drive.

    kind: 'collective' (n vacuum pairs summed over, k = n / 2, n any positive real), 'pair' (one
    signal/idler pair) or 'degenerate' (one degenerate mode); made by Layout. In state transfer a pair is (a_0, a_1) on an su(2) ladder of
    its a_1 photons, raised by a_1† a_0, and vacuum pairs do not evolve.
    """
    kind: str
    mismatch: float = 0.0
    n: float = 1

    @property
    def explicit(self):
        return self.kind != 'collective'

    def sector(self, occ, fc=False):
        """(k, m, d) of a Fock input: N_1 = m + d_1, N_2 = m + d_2 (N = 2 m + d_1 if degenerate);
        state transfer (fc): m = N_1, d = (N_0 + N_1, 0), k = -d_1 / 2."""
        if self.kind == 'collective':
            return (0, 0, (0, 0)) if fc else (self.n / 2, 0, (0, 0))
        if fc:
            if self.kind != 'pair':
                raise ValueError('State transfer has no degenerate mode')
            return -(occ[0] + occ[1]) / 2, occ[1], (occ[0] + occ[1], 0)
        if self.kind == 'pair':
            m = min(occ)
            return (1 + abs(occ[0] - occ[1])) / 2, m, (occ[0] - m, occ[1] - m)
        return 0.25 + 0.5 * (occ % 2), occ // 2, (occ % 2, occ % 2)
