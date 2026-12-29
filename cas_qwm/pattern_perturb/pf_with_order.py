"""Finite perturbation series with pattern forms as coefficients."""
from collections import defaultdict
from sympy.core.singleton import S
from sympy.core.sympify import sympify

from .pattern_form import PF, PF0, pf_add


class OPF:
    """An expansion through an absolute order under one PE.

    OPF(pe, {order: PF, ...}, order) takes already grouped terms. Use
    pe.expand_pf(value, order, with_order=True) to expand an arbitrary PF or expression first.
    Missing orders through the cutoff are zero. Higher orders are unknown.
    """
    _is_opf = True

    def __init__(self, pe, dict_repr, order):
        self._pe, self._revision = pe, pe._revision
        self.order = sympify(order)
        if self.order.is_finite is not True or not self.order.is_number:
            raise ValueError('Expected a finite perturbation order')
        self.dict_repr = {sympify(o): p for o, p in dict_repr.items()
                          if o <= self.order and (p.table or p.npf)}
        self.lo = min(self.dict_repr, default=S.Infinity)

    @property
    def pe(self):
        if self._revision != self._pe._revision:
            raise ValueError('Order rules changed. Expand the original expression again.')
        return self._pe

    @classmethod
    def from_val(cls, val, pe, order):
        if isinstance(val, cls):
            if val.pe is not pe:
                raise ValueError('OPFs must use the same perturbation expander')
            return val.expand(order)
        parts = val if isinstance(val, dict) else pe._ordered_terms(PF.from_val(val), None, order)
        return cls(pe, parts, order)

    def __eq__(self, other):
        return (isinstance(other, OPF) and self.pe is other.pe and self.order == other.order
                and self.dict_repr == other.dict_repr)

    def __bool__(self):
        return bool(self.dict_repr)

    def __getitem__(self, order):
        if order > self.order:
            raise IndexError('Order beyond the accuracy of this expansion')
        return self.dict_repr.get(order, PF0)

    def __repr__(self):
        return f'OPF({self.dict_repr}, order={self.order})'

    @property
    def rel_order(self):
        return self.order - self.lo

    def pf(self):
        return pf_add(*self.dict_repr.values())

    def expr(self):
        return self.pf().expr()

    def with_order(self, order):
        """Changing to a higher cutoff explicitly fills new orders with zero."""
        return self if order == self.order else OPF(self.pe, self.dict_repr, order)

    def expand(self, order, with_order=False):
        result = self.with_order(min(order, self.order))
        if with_order:
            return ((result[o], o) for o in sorted(result.dict_repr))
        return result

    def _collect(self, groups, order):
        terms = defaultdict(list)
        for group in groups:
            for o, p in group.items():
                if o <= order:
                    terms[o].append(p)
        return OPF(self.pe, {o: self.pe._sum_pf(*ps) for o, ps in terms.items()}, order)

    @classmethod
    def sum(cls, *terms):
        """Merge series at their common accuracy in one pass."""
        series = [t for t in terms if isinstance(t, cls)]
        if not series:
            return pf_add(*terms)
        first = series[0]
        cap = min(t.order for t in series)
        if any(t.pe is not first.pe for t in series):
            raise ValueError('OPFs must use the same perturbation expander')
        groups = (t.dict_repr if isinstance(t, cls) else first.pe.by_order(t, cap) for t in terms)
        return first._collect(groups, cap)

    def adjoint(self):
        # Reordering the conjugate can shift its number-operator coefficients.
        return self._collect((self.pe._ordered_terms(p.adjoint(), None, self.order)
                              for p in self.dict_repr.values()), self.order)

    __invert__ = adjoint
    _eval_adjoint = adjoint

    def __neg__(self):
        return OPF(self.pe, {o: -p for o, p in self.dict_repr.items()}, self.order)

    def __add__(self, other):
        return self.sum(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def _mul(self, other, reverse=False, adjoint=False, order=S.Infinity):
        if isinstance(other, OPF):
            other = self.pe.expand_pf(other, other.order, with_order=True)
            if not self and not other:
                return OPF(self.pe, {}, min(self.order, other.order, self.order + other.order))
            cap = min(order, self.order + other.lo, other.order + self.lo)
        else:
            raw = PF.from_val(other)
            lo = self.pe.lo_order_pf(raw)
            if lo is S.Infinity:
                return OPF(self.pe, {}, self.order)
            cap = min(order, self.order + lo)
            if not self:
                return OPF(self.pe, {}, cap)
            other = self.pe.expand_pf(raw, cap - self.lo, with_order=True)
        left, right = (other, self) if reverse else (self, other)
        factors = left.dict_repr.items()
        if adjoint:
            factors = ((i, p.adjoint()) for i, p in factors)
        return self._collect((self.pe._ordered_terms(a, b, cap)
                              for i, a in factors
                              for j, b in right.dict_repr.items() if i + j <= cap), cap)

    def adjoint_mul(self, other):
        """Multiply after taking the adjoint, expanding both shifts together."""
        return self._mul(other, adjoint=True)

    def __mul__(self, other):
        return self._mul(other)

    def __rmul__(self, other):
        return self._mul(other, True)

    def __pow__(self, power):
        power = sympify(power)
        if not (power.is_Integer and power >= 0):
            return self.pe.expand_func_pf(lambda x: x**power, None, self)
        if not power:
            return self.pe.expand_pf(1, max(0, self.order), with_order=True)
        if power == 1:
            return self
        half = self ** (power // 2)
        square = half * half
        return square * self if power % 2 else square

    def __truediv__(self, other):
        if isinstance(other, OPF):
            return self * (other ** -1)
        denominator = PF.from_val(other).as_scalar
        if denominator is None:
            raise ValueError('Expected a scalar or number-operator denominator')
        return self * (S.One / denominator)

    def __rtruediv__(self, other):
        return other * (self ** -1)
