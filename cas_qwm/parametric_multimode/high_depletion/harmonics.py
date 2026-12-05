from collections import defaultdict
from sympy.core.singleton import S
from sympy.core.mul import Mul
from sympy.core.symbol import Dummy
from sympy.core.function import expand
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.miscellaneous import sqrt
from sympy.simplify.powsimp import powsimp
from ...wm_variables import t_, nlc
from ..sym_sol_wrapped.wm_wrapper import WMWrapper

__all__ = ['harmonic_terms', 'harmonic_layers']

_g = Dummy('g')


def harmonic_terms(expr, gc) -> dict:
    """
    Coefficients of an expression in t_ as a sum of g^j e^{k g} (g = gc t_):
    {(k, j): coefficient}.
    """
    e = powsimp(expand(S(expr).subs(t_, _g / gc).rewrite(exp)))
    out = defaultdict(lambda: S.Zero)
    for term in (e.args if e.is_Add else (e,)):
        k, j, c = S.Zero, 0, []
        for f in Mul.make_args(term):
            if f.func is exp and f.args[0].has(_g):
                k += expand(f.args[0] / _g)
            elif f == _g:
                j += 1
            elif f.is_Pow and f.base == _g:
                j += int(f.exp)
            else:
                c.append(f)
        out[(k, j)] += Mul(*c)
    return {kj: v for kj, v in out.items() if v != 0}


def harmonic_layers(w: WMWrapper, order=None) -> dict:
    """
    Splits a down-conversion solution (Δk = 0) into harmonic layers: the term of perturbative
    order o with the factor g^j e^{k g}, g = χ t √N_0, belongs to layer (o + 1 - k) / 2.
    Returns {layer: {(k, j): WMWrapper of the coefficients}}, up to `order` (default: w.order).
    """
    order = w.order if order is None else S(order)
    if order is S.Infinity:
        raise ValueError('A finite order is required')
    p = w.processor
    gc = nlc * sqrt(p.nd)
    parts = defaultdict(lambda: defaultdict(list))
    for term, o in w.expand(order, with_order=True):
        tails = [t for leaf in term._leaves() for t in leaf.table.values()]
        found = set().union(*(harmonic_terms(t, gc) for t in tails))
        for k, j in found:
            c = term.apply(lambda t, kj=(k, j): p.n_simp(harmonic_terms(t, gc).get(kj, S.Zero)))
            if c:
                parts[(o + 1 - k) / 2][(k, j)].append(c)
    return {L: {kj: p.d_add(*ws) for kj, ws in sorted(d.items(), key=lambda x: (-x[0][0], x[0][1]))}
            for L, d in sorted(parts.items())}
