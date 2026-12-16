"""Expansion of commutative expressions whose objects are substituted by WMWrappers (WMProcessor.expand_subs)."""
from sympy.core.add import Add
from sympy.core.expr import Expr
from sympy.core.function import Function
from sympy.core.mul import Mul
from sympy.core.numbers import Integer, Rational
from sympy.core.singleton import S
from sympy.core.sorting import default_sort_key
from sympy.core.symbol import Dummy
from sympy.polys.polyerrors import PolynomialError
from sympy.polys.polytools import Poly
from sympy.printing.pycode import SymPyPrinter
from sympy.utilities.lambdify import lambdify
from ...pattern_perturb import PF, PF1
from ...pattern_perturb.pattern_form import _vpk


class _ExactPrinter(SymPyPrinter):
    """
    lambdify printer keeping numbers exact: the default prints rationals as Python
    float divisions and I as 1j, which would break the order homogeneity of the handle.
    """
    def _print_Integer(self, expr):
        return f'Integer({expr.p})'

    def _print_Rational(self, expr):
        return f'Rational({expr.p}, {expr.q})'

    _print_Half = _print_Rational
    _print_One = _print_Zero = _print_NegativeOne = _print_Integer

    def _print_ImaginaryUnit(self, expr):
        return 'I'

    def _print_Pi(self, expr):
        return 'pi'

    def _print_Exp1(self, expr):
        return 'E'


_LAMBDIFY_PRINTER = _ExactPrinter({'fully_qualified_modules': False, 'inline': True,
                                   'allow_unknown_functions': True, 'user_functions': {}})
_LAMBDIFY_MODULES = [{'Integer': Integer, 'Rational': Rational}, 'sympy']


class SubsExpander:
    """Expands expressions of one processor with the objects of `subs` replaced by their WMWrappers."""

    def __init__(self, p, subs: dict, leading: dict = None):
        """`leading`: cache of `leading` by object, kept by a caller substituting the same values repeatedly."""
        from .wm_wrapper import WMWrapper
        self.p = p
        self.subs = {k: WMWrapper.from_val(v, p) for k, v in subs.items()}
        self.types = tuple({type(k) for k in self.subs})
        self.lead = {} if leading is None else leading

    def found(self, e: Expr) -> list:
        if not self.types:
            return []
        return sorted((x for x in e.atoms(*self.types) if x in self.subs), key=default_sort_key)

    def leading(self, x):
        """(whether the leading part of the value of x is a scalar / number-operator PF, its order)."""
        if x not in self.lead:
            lead, m = self.subs[x].leading()
            self.lead[x] = lead is not None and lead.as_scalar is not None, (m if lead is not None else S.Zero)
        return self.lead[x]

    def has_nonscalar(self, e: Expr) -> bool:
        return any(not self.leading(a)[0] for a in self.found(e))

    def func(self, expr: Expr, atoms: dict, order):
        """
        Lambdifies expr in the dummies of `atoms` ({dummy: object}, scalar-leading values) into a
        handle and expands it around the values by expand_func_d.
        """
        from .wm_wrapper import WMWrapper
        p = self.p
        xs = tuple(sorted(expr.free_symbols & set(atoms), key=default_sort_key))
        if not xs:
            return WMWrapper(p, PF({_vpk: expr.xreplace(atoms)}))
        others = tuple(sorted(expr.free_symbols - set(xs), key=default_sort_key))
        f = lambdify((*xs, *others), expr, modules=_LAMBDIFY_MODULES,
                     printer=_LAMBDIFY_PRINTER, dummify=True)
        handle = lambda *args: f(*args, *others)
        return p.expand_func_d(handle, order, *(self.subs[atoms[x]] for x in xs))

    def expand(self, e: Expr, order):
        """
        Expands e up to the absolute order `order`. The substituted objects whose values have a
        scalar leading part enter a lambdified handle of expand_func_d; the others are multiplied
        out where they appear polynomially. Otherwise e is decomposed (see `structural`).
        """
        from .wm_wrapper import WMWrapper
        p = self.p
        atoms = self.found(e)
        if not atoms:
            return WMWrapper(p, PF({_vpk: e}))
        func_atoms, poly_atoms = {}, {}
        for x in atoms:
            (func_atoms if self.leading(x)[0] else poly_atoms)[Dummy()] = x
        expr = e.xreplace({x: d for d, x in (*func_atoms.items(), *poly_atoms.items())})
        if not poly_atoms:
            return self.func(expr, func_atoms, order)
        ys = tuple(poly_atoms)
        try:
            terms = Poly(expr, *ys).terms()
        except PolynomialError:
            return self.structural(e, order)
        parts = []
        for monom, coeff in terms:
            w_mon = WMWrapper(p, PF1)
            mon_o = S.Zero
            for y, m in zip(ys, monom):
                if m:
                    w_mon = w_mon @ (self.subs[poly_atoms[y]] ** m)
                    mon_o += m * self.leading(poly_atoms[y])[1]
            parts.append(self.func(coeff, func_atoms, order - mon_o) @ w_mon)
        return p.d_add(*parts)

    def structural(self, x: Expr, order):
        """
        Expands an expression that is not polynomial in the objects without scalar leading parts,
        node by node up to the absolute order `order`:
        - sums and products are expanded term / factor-wise (the factors free of such objects are
          kept together in one handle);
        - positive integer powers are multiplied out;
        - other powers are expanded by expand_func_d, which requires the leading part of the
          expanded base to be a scalar / number-operator expression;
        - functions are expanded by expand_func_d around their expanded arguments.
        """
        p = self.p
        lo = lambda e: p.pe.leading_order(e)[1]
        if x.is_Add:
            return p.d_add(*(self.expand(a, order) for a in x.args))
        if x.is_Mul:
            plain = [f for f in x.args if not self.has_nonscalar(f)]
            factors = ([Mul(*plain)] if plain else []) + [f for f in x.args if self.has_nonscalar(f)]
            los = [lo(f) for f in factors]
            w = None
            for j, f in enumerate(factors):
                # each factor is needed up to the order left by the other factors
                wf = self.expand(f, order - Add(*los[:j], *los[j + 1:]))
                w = wf if w is None else (w @ wf).expand(order - Add(*los[j + 1:]))
            return w
        if x.is_Pow:
            b, e = x.args
            if self.found(e):
                raise ValueError(f'exponents containing substituted objects are not supported: {x}')
            lb = lo(b)
            if e.is_Integer and e > 0:
                wb = self.expand(b, order - (e - 1) * lb)
                w = wb
                for k in range(2, int(e) + 1):
                    w = (w @ wb).expand(order - (e - k) * lb)
                return w
            wb = self.expand(b, order - lo(x) + lb)
            lead, _ = wb.leading()
            if lead is None or lead.as_scalar is None:
                raise ValueError(f'{x}: the leading part of the base is not a scalar or number-operator '
                                 f'expression, so the power cannot be expanded')
            return p.expand_func_d(lambda y: y ** e, order, wb)
        if isinstance(x, Function):
            lx = lo(x)
            args = [self.expand(a, order - lx + lo(a)) for a in x.args]
            try:
                return p.expand_func_d(lambda *ys: x.func(*ys), order, *args)
            except ValueError as err:
                raise ValueError(f'{x}: {err}') from None
        raise ValueError(f'{x} is not supported')
