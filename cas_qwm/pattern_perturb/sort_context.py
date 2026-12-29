"""Bosonic and fermionic sorting contexts and their reordering caches."""
from __future__ import annotations

import threading
from sortedcontainers import SortedDict
from sympy.concrete.expr_with_limits import ExprWithLimits
from sympy.core.add import Add
from sympy.core.expr import Expr
from sympy.core.function import Function
from sympy.core.mul import Mul
from sympy.core.power import Pow
from sympy.core.singleton import S
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.commutator import Commutator
from sympy.physics.quantum.anticommutator import AntiCommutator

from ..op_pattern.boson_pattern import BosonPat, BosonNum, NumShift
from ..op_pattern.fermion_pattern import FermionPat, m1_base, UidCommutator
from ..op_pattern.tools import mul_pattern, extract_modes

__all__ = ['BSC', 'FSC']

_k_cache = dict()
def _key(a):
    if isinstance(a, (BosonPat, FermionPat)):
        na = a.name
        if na is None:
            return ()
        if (k := _k_cache.get(na)) is None:
            k = _k_cache[na] = na.sort_key()
        return k
    return None

class _Local(threading.local):
    # remainders to drop from the cache of the current reordering (per thread)
    def __init__(self):
        self.rem_to_del = {}


_local = _Local()


def _rem_cache_update(cache, new):
    if cache is new:
        return
    for b in new:
        if b in cache:
            if b in _local.rem_to_del:
                for n in _local.rem_to_del[b]:
                    cache[b].pop(n, None)
                del _local.rem_to_del[b]
            cache[b].update(new[b])
        else:
            cache[b] = dict(new[b]) if isinstance(new[b], dict) else new[b]
    for b in _local.rem_to_del:
        for n in _local.rem_to_del[b]:
            cache[b].pop(n, None)
    _local.rem_to_del.clear()

class BSC:
    """
    Sort context for a tuple/list of BosonPats or number-operator functions
    """
    __slots__ = ('pats', 'result', 'tail', 'remainder',
                 '_rem_cache', 'pat_sorted', 'tail_pat', 'remainder_pat')

    def __init__(self, pats):
        if not pats:
            self.result = self.pat_sorted = tuple(pats)
            self.tail = self.tail_pat = S.One
            self.remainder = self.remainder_pat = S.Zero
        elif len(pats) == 1:
            if isinstance(pats[0], BosonPat):
                self.pat_sorted = tuple(pats)
                self.tail_pat = S.One
            else:
                self.result = self.pat_sorted = ()
                self.tail = self.tail_pat = pats[0]
                self._rem_cache = dict()
            self.remainder = self.remainder_pat = S.Zero
        else:
            self.pats = tuple(pats)
            self._rem_cache = dict()

    def expr(self) -> Expr:
        if hasattr(self, 'pats'):
            return Mul(*self.pats[0], *self.pats[1])
        return Mul(*self.result[0], self.tail)

    def sort_ind_pat(self):
        if not hasattr(self, 'pat_sorted'):
            sd = SortedDict()
            tail = []
            for a in reversed(self.pats):
                k = _key(a)
                if k in sd:
                    new = mul_pattern(a, sd[k])[0]
                    sd[k] = new
                elif k is not None:
                    sd[k] = a
                if k is None:
                    tail.append(NumShift(a, 1, sd.values()).doit(deep=False))
            self.pat_sorted = tuple(sd.values())
            self.tail_pat = Mul(*reversed(tail))
        return self.pat_sorted, self.tail_pat
    def result_ind(self):
        if not hasattr(self, 'result'):
            if not hasattr(self, 'pat_sorted'):
                self.sort_ind_pat()
            result, new_tail = [], []
            for p in self.pat_sorted:
                a, t = p.num_repr()
                if a is not S.One:
                    result.append(a)
                if t is not S.One:
                    new_tail.append(t)
            self.result = tuple(result)
            self.tail = Mul(*new_tail, self.tail_pat)
        return self.result, self.tail
    def merge_ind(self, R):
        L = self.result_ind()[0]
        l, r = len(L), len(R)
        i = j = 0
        new = []
        tail = [NumShift(self.tail, 1, R).doit(deep=False)]
        while i < l and j < r:
            if _key(L[i]) < _key(R[j]):
                new.append(L[i])
                i += 1
            elif _key(L[i]) > _key(R[j]):
                new.append(R[j])
                j += 1
            else:
                a, n = mul_pattern(L[i], R[j])[0].num_repr()
                if a is not S.One:
                    new.append(a)
                if n is not S.One:
                    tail.append(n)
                i += 1
                j += 1
        return (*new, *L[i:], *R[j:]), Mul(*reversed(tail))

    def _b_rem(self, e_N: Expr, b: BosonOp) -> Expr:
        """
        Calculates the remainder after reordering
        e_N\\*b into b\\*NumShift(e_N, b).

        The per-thread _local.rem_to_del may change,
        so please do not forget the corresponding cache management.
        """
        if e_N.is_commutative:
            return S.Zero
        if e_N in self._rem_cache.get(b, ()):
            if b in _local.rem_to_del:
                _local.rem_to_del[b].add(e_N)
            else:
                _local.rem_to_del[b] = {e_N}
            return self._rem_cache[b][e_N]
        if isinstance(e_N, NumShift):
            f_rem = self._b_rem(e_N.function, b)
            return NumShift(f_rem, e_N.direction, e_N.shift, scan_dict=False)
        if isinstance(e_N, ExprWithLimits):
            return e_N.func(self._b_rem(e_N.function, b), *e_N.limits)
        if isinstance(e_N, Add):
            return Add(*[self._b_rem(arg, b) for arg in e_N.args])
        if isinstance(e_N, Mul):
            prev, rem = 0, []
            for i, arg in enumerate(e_N.args):
                modes = extract_modes(arg)[0]
                if b in modes:
                    if i != prev:
                        rem.append(Mul(*e_N.args[:prev],
                                    Commutator(Mul(*e_N.args[prev:i]), b),
                                    *e_N.args[i+1:]))
                    prev = i + 1
                    new = self._b_rem(arg, b)
                    if new is not S.Zero:
                        rem.append(Mul(*e_N.args[:i], new, *e_N.args[prev:]))
            if prev != len(e_N.args):
                rem.append(Mul(*e_N.args[:prev],
                           Commutator(Mul(*e_N.args[prev:]), b)))
            return Add(*rem)
        if isinstance(e_N, (BosonNum, Pow, Function)):
            modes = extract_modes(e_N)[0]
            if b in modes:
                return S.Zero
        return Commutator(e_N, b)
    def merge_rem_pat(self, R, reserve_unshifted=False):
        """
        Merges a new tuple/list of sorted BosonPat
        to the right side of the sorted result
        and calculates the total remainder.

        The per-thread _local.rem_to_del may change,
        so please do not forget the corresponding cache management.

        The parameter 'reserve_unshifted' is
        for avoiding removal of cache about the tail itself,
        which is essential for the treatment of integer powers.
        """
        L, T, rd = self.sort_rem_pat()
        new = []
        rem = []
        if rd is not S.Zero:
            rem.append(Mul(rd, *R))
        if T is S.One:
            tail = []
        elif T.is_commutative:
            tail = [T]
        else:
            rrt = []
            tail = [NumShift(T, 1, R).doit(deep=False)]
            for n, b in enumerate(R):
                bb = BosonOp(b.name)
                rn = self._b_rem(T, bb)
                if bb in self._rem_cache:
                    self._rem_cache[bb].update({tail[0]: NumShift(rn, 1, R).doit(deep=False)})
                    if bb in _local.rem_to_del:
                        _local.rem_to_del[bb].discard(tail[0])
                        if reserve_unshifted:
                            _local.rem_to_del[bb].discard(T)
                if rn is not S.Zero:
                    # T has already crossed R[:n] when it reaches this mode.
                    if n:
                        rn = NumShift(rn, 1, R[:n]).doit(deep=False)
                    rrt.append(Mul(*R[:n], rn.xreplace({bb: b}), *R[n+1:]))
            if rrt:
                rem.append(Mul(*L, Add(*rrt), evaluate=(len(rrt)==1)))
            del rrt
        l, r = len(L), len(R)
        i = j = 0
        while i < l and j < r:
            # Move the smaller right block across the entire left suffix
            # before combining equal modes, e.g. b (a† b†) with a < b.
            start = j
            while j < r and _key(R[j]) < _key(L[i]):
                j += 1
            if start < j:
                c = Commutator(Mul(*L[i:], evaluate=False),
                               Mul(*R[start:j], evaluate=False))
                rem.append(Mul(*new, c, *R[j:], *tail))
                new.extend(R[start:j])
            if j < r and _key(L[i]) == _key(R[j]):
                if i + 1 < l:
                    c = Commutator(Mul(*L[i+1:], evaluate=False), R[j])
                    rem.append(Mul(*new, L[i], c, *R[j+1:], *tail))
                new.append(mul_pattern(L[i], R[j])[0])
                j += 1
            else:
                new.append(L[i])
            i += 1
        return (*new, *L[i:], *R[j:]), Mul(*reversed(tail)), Add(*rem)
    def sort_rem_pat(self):
        if not hasattr(self, 'remainder_pat'):
            mid = len(self.pats)//2
            L = BSC(tuple(self.pats[:mid]))
            R = BSC(tuple(self.pats[mid:]))
            lsp, ltp, lrp = L.sort_rem_pat()
            rsp, rtp, rrp = R.sort_rem_pat()
            self.pat_sorted, t, rem = L.merge_rem_pat(rsp)
            _rem_cache_update(self._rem_cache, getattr(R, '_rem_cache', ()))
            self.tail_pat = t * rtp
            self.remainder_pat = Add(Mul(rem, rtp),
                            Mul(Mul(*lsp, ltp) + lrp, rrp))
        return self.pat_sorted, self.tail_pat, self.remainder_pat
    def result_rem(self):
        if not hasattr(self, 'remainder'):
            ps, tp, rp = self.sort_rem_pat()
            new = []
            tail = []
            rem = []
            for i, p in enumerate(ps):
                a, n = p.num_repr()
                if a is not S.One:
                    new.append(a)
                if n is not S.One:
                    rem.append(Mul(*new,
                                   Commutator(n, Mul(*ps[i+1:], evaluate=False)),
                                   *tail))
                    tail.append(n)
            self.result = tuple(new)
            self.tail = Mul(*tail, tp)
            self.remainder = Mul(Add(*rem), tp) + rp
        elif not hasattr(self, 'result'):
            return *self.result_ind(), self.remainder
        return self.result, self.tail, self.remainder

class FSC:
    """
    Sort context for a tuple/list of FermionPats
    """
    __slots__ = ('pats', 'result', 'tail', 'remainder')

    def __init__(self, pats):
        if not pats:
            if pats is None:
                self.result = None
                self.tail = S.Zero
            else:
                self.result = tuple(pats)
                self.tail = S.One
            self.remainder = S.Zero
        else:
            if len(pats) == 1:
                self.result = tuple(pats)
                self.tail = S.One
                self.remainder = S.Zero
            else:
                self.pats = tuple(pats)

    def expr(self) -> Expr:
        if hasattr(self, 'pats'):
            return Mul(*self.pats[0], *self.pats[1])
        if not self.result:
            return self.tail
        return Mul(*self.result[0], self.tail)

    def result_ind(self):
        if not hasattr(self, 'result'):
            mid = len(self.pats)//2
            L = FSC(tuple(self.pats[:mid]))
            R = FSC(tuple(self.pats[mid:]))
            ls, _ = L.result_ind()
            rs, rt = R.result_ind()
            if ls is None:
                self.result = None
                self.tail = S.Zero
            elif R.result is None:
                self.result = None
                self.tail = S.Zero
            else:
                self.result, t = L.merge_ind(rs)
                self.tail = S.Zero if self.result is None else Pow(S.NegativeOne, m1_base(t) + m1_base(rt))
        return self.result, self.tail
    def merge_ind(self, R):
        L = self.result_ind()[0]
        if L is None or R is None:
            return None, S.Zero
        l, r = len(L), len(R)
        l_args = [S.Zero] * (l + 1)
        for i in range(l - 1, -1, -1):
            l_args[i] = l_args[i + 1] + m1_base(L[i].comm_symm)
        i = j = 0
        new = []
        tail_args = [m1_base(self.tail)]
        while i < l and j < r:
            if _key(L[i]) < _key(R[j]):
                new.append(L[i])
                i += 1
            elif _key(L[i]) > _key(R[j]):
                tail_args.append(l_args[i] * m1_base(R[j].comm_symm))
                new.append(R[j])
                j += 1
            else:
                fp = mul_pattern(L[i], R[j])[0]
                if fp is S.Zero:
                    return None, S.Zero
                tail_args.append(l_args[i + 1] * m1_base(R[j].comm_symm))
                new.append(fp)
                i += 1
                j += 1
        return (*new, *L[i:], *R[j:]), Pow(S.NegativeOne, Add(*tail_args))

    def merge_rem(self, R):
        L, T, r = self.result_rem()
        if R is None:
            return None, S.Zero, S.Zero
        if L is None:
            return None, S.Zero, Mul(r, *R)
        new = []
        rem = []
        if r is not S.Zero:
            rem.append(Mul(r, *R))
        if T is S.One:
            tail = []
        else:
            tail = [T]
        l, r = len(L), len(R)
        i = j = j_prev = 0
        def sign(c):
            if isinstance(c, AntiCommutator):
                tail.append(S.NegativeOne)
            elif isinstance(c, UidCommutator):
                tail.append(c.comm_sign)
        def record():
            c = UidCommutator(Mul(*L[i:], evaluate=False),
                            Mul(*R[j_prev:j], evaluate=False))
            rem.append(Mul(*tail, *new[:j_prev-j], c,
                        *R[j:]))
            sign(c)
        while i < l and j < r:
            if _key(L[i]) < _key(R[j]):
                if j_prev != j:
                    record()
                    j_prev =j
                new.append(L[i])
                i += 1
            elif _key(L[i]) > _key(R[j]):
                new.append(R[j])
                j += 1
            else:
                if j_prev != j:
                    record()
                prod = mul_pattern(L[i], R[j])[0]
                c = UidCommutator(Mul(*L[i+1:], evaluate=False), R[j])
                rem.append(Mul(*tail, *new, L[i], c, *R[j+1:]))
                sign(c)
                if prod == 0:
                    return None, S.Zero, Add(*rem)
                new.append(prod)
                i += 1
                j += 1
                j_prev = j
        if j_prev != j:
            record()
        return (*new, *L[i:], *R[j:]), Mul(*reversed(tail)), Add(*rem)
    def result_rem(self):
        if not hasattr(self, 'remainder'):
            mid = len(self.pats)//2
            L = FSC(tuple(self.pats[:mid]))
            R = FSC(tuple(self.pats[mid:]))
            ls, lt, lr = L.result_rem()
            rs, rt, rr = R.result_rem()
            self.result, t, rem = L.merge_rem(rs)
            self.tail = S.Zero if self.result is None else Pow(S.NegativeOne, m1_base(t) + m1_base(rt))
            # A nilpotent main product can still have a nonzero remainder.
            left = lr if ls is None else Add(Mul(*ls, lt), lr)
            self.remainder = Add(Mul(rem, rt), Mul(left, rr))
        return self.result, self.tail, self.remainder


def clear_cache():
    _k_cache.clear()
    _local.rem_to_del.clear()
