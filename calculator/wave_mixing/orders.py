"""Perturbative orders of Tab 3 inputs: exact order texts and the order analysis of an input."""
from __future__ import annotations
import ast
import re

from typing import Any, Dict, List, Optional, Tuple

from cas_qwm.wm_variables import nlc
from sympy.core.singleton import S
from sympy.core.sympify import SympifyError
from sympy.functions.elementary.integers import ceiling

from ..common import DAGGER_ALIASES, ELEMENTARY_FUNCS, RATIONAL_TRANSFORMS, SAFE_GLOBALS, safe_parse

from .entries import (
    AMPLITUDES, EVOLVED_KEYS, FWM_SOLVER, INITIAL_KEYS, drive_alpha, entry_key, get_wm_solver, is_custom_op,
)

# functions of the Tab 3 input (other names before '(' multiply, except SymPy functions)
_INPUT_FUNCS = frozenset((*ELEMENTARY_FUNCS, *DAGGER_ALIASES, 'N_', 'BosonNum', 'Pat', 'pattern',
                          'BP', 'BosonPat', 'FP', 'FermionPat', 'diff', 'Derivative'))


def _const_value(node):
    """Exact value of a numeric constant expression node (e.g. -1/2, (1+2)/3), or None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return as_order(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _const_value(node.operand)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else v)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _const_value(node.left), _const_value(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b if b != 0 else None
    return None


def as_order(x):
    """
    A perturbative order parsed as an exact SymPy number: fractions and decimals both become
    Rationals ('1/2', '0.5' and 0.5 all give 1/2), so that no float enters the order algebra.
    """
    try:
        v = safe_parse(str(x), {}, RATIONAL_TRANSFORMS)
    except ValueError:
        v = None
    if v is None or not v.is_Number:
        raise ValueError(f"Invalid perturbative order: {x!r}")
    return v


def order_text(x) -> str:
    """
    Text of an exact perturbative order, as exchanged with the frontend (e.g. '-2', '1/2'):
    orders are stored as text there, so that fractions stay exact.
    """
    return str(as_order(x))



def analyze_expression_terms(
    expr_str: str,
    target_order,
    entries: Optional[Dict[str, Any]] = None,
    process: str = 'twm_dc',
) -> Tuple[Any, List[Dict[str, Any]], Any]:
    """
    Analyzes an expression across each additive term to determine required
    evolved operator order and identify any saved named expressions with
    insufficient perturbation order; `entries` are the table entries by name (see table_entries).
    Returns (evolved order, insufficient items, function order); the function order is the
    truncation order needed by functions / powers / divisors of evolved operators (-1 if none).
    Both orders are None if the input is not fully analysable (e.g. diff).
    """
    is_dc = process != 'twm_fc'
    # base orders of the process (FWM: χ of order 2, TWM: 1; the drive of order -1 in both)
    wm_p = get_wm_solver(process).processor
    strong_lo = wm_p.base_orders[wm_p.nd.name]
    nlc_lo = wm_p.base_orders[nlc]
    strong_idx = 0 if is_dc else 2

    def _order(d):
        try:
            return as_order(d.get('order') or 0)
        except (ValueError, TypeError, SympifyError):
            return S.Zero

    def _info(kind, d):
        """(category 'exact' | 'evolved' | 'named', leading order, saved-expression definition, strong)"""
        if kind == 'named':
            return 'named', as_order(d.get('leading_order') or 0), d, False
        key = d['key'] if kind == 'preset' else entry_key(kind, d)
        evolved = key in EVOLVED_KEYS or (key is None and kind == 'operator' and d.get('type') != 'preset'
                                          and not is_custom_op(d))
        mode = EVOLVED_KEYS.get(key, INITIAL_KEYS.get(key))
        if evolved and key is None:
            mode = int(d.get('mode_index') or 0)
        if mode is not None:
            strong = mode == strong_idx
            return 'evolved' if evolved else 'exact', strong_lo if strong else S.Zero, None, strong
        if key == 'nlc':
            return 'exact', nlc_lo, None, False
        if key in AMPLITUDES:
            return 'exact', strong_lo if key == drive_alpha(process) else S.Zero, None, False
        # custom symbols and boson modes of their orders (fermions and the other presets of order 0)
        custom = key is None and (kind == 'symbol' or (kind == 'operator' and d.get('type') != 'preset'
                                                       and d.get('kind', 'boson') == 'boson'))
        return 'exact', _order(d) if custom else S.Zero, None, False

    infos = {n: _info(*e) for n, e in (entries or {}).items()}
    evolved_names = {n for n, i in infos.items() if i[0] == 'evolved'}
    strong_names = {n for n, i in infos.items() if i[3]}

    def _terms_lo(expr_node, mult) -> Tuple[bool, Any, str, Any]:
        min_lo, has_evolved, evolved_ref = None, False, None
        for t in expand_additive_products(expr_node):
            t_lo = S.Zero
            for fn, sm in t:
                _, lo, cat, ref = get_factor_info(fn)
                t_lo += lo * sm
                if cat == 'evolved':
                    has_evolved, evolved_ref = True, ref
            min_lo = t_lo if min_lo is None else min(min_lo, t_lo)
        lo = (S.Zero if min_lo is None else min_lo) * mult
        return (False, lo, 'evolved', evolved_ref) if has_evolved else (True, lo, 'exact', None)

    def get_factor_info(node) -> Tuple[bool, Any, str, Any]:
        if isinstance(node, ast.Constant):
            return True, S.Zero, 'exact', None
        if isinstance(node, ast.Name):
            cat, lo, ne, _ = infos.get(node.id, ('exact', S.Zero, None, False))
            if cat == 'named':
                return False, lo, 'named', ne
            return cat != 'evolved', lo, cat, node.id
        if isinstance(node, ast.UnaryOp):
            return get_factor_info(node.operand)
        if isinstance(node, ast.Call):
            func_name = node.func.id if isinstance(node.func, ast.Name) else ''
            if func_name in ('diff', 'Derivative') and node.args and _has_evolved(node):
                unmodeled[0] = True  # the order of a derivative is not tracked
            if func_name in (*DAGGER_ALIASES, 'diff', 'Derivative') and node.args:
                return get_factor_info(node.args[0])
            if func_name in ('N_', 'BosonNum') and node.args:
                # the number operator of the mode at t = 0: twice the order of the mode
                arg = node.args[0]
                arg_name = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else (arg.id if isinstance(arg, ast.Name) else '')
                cat, lo, _, _ = infos.get(arg_name, ('exact', S.Zero, None, False))
                return True, 2 * lo if cat != 'named' else S.Zero, 'exact', None
            if func_name in ELEMENTARY_FUNCS and node.args:
                # leading order of f(x0): half the argument's for sqrt, the argument's for
                # sin / sinh / tanh of a small argument, else 0
                is_ex, lo, cat, ref = _terms_lo(node.args[0], S.One)
                if func_name == 'sqrt':
                    flo = lo / 2
                elif func_name in ('sin', 'sinh', 'tanh') and lo > 0:
                    flo = lo
                else:
                    flo = S.Zero
                return is_ex, flo, cat, ref
            if _has_evolved(node):
                unmodeled[0] = True
            return True, S.Zero, 'exact', None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp_val = _const_value(node.right)
            if exp_val is None:
                exp_val = S.One

            if isinstance(node.left, ast.BinOp) and not isinstance(node.left.op, ast.Pow):
                return _terms_lo(node.left, exp_val)
            base_exact, base_lo, cat, ref = get_factor_info(node.left)
            return base_exact, base_lo * exp_val, cat, ref
        if isinstance(node, ast.BinOp) and _has_evolved(node):
            # composite factor left unexpanded
            unmodeled[0] = True
            return _terms_lo(node, S.One)
        return True, S.Zero, 'exact', None

    def _has_evolved(node) -> bool:
        return any(isinstance(n, ast.Name) and n.id in evolved_names for n in ast.walk(node))

    unmodeled = [False]  # the input contains evolved operators the analysis does not model

    def expand_additive_products(node) -> List[List[Tuple[Any, int]]]:
        if isinstance(node, ast.Expression):
            return expand_additive_products(node.body)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return expand_additive_products(node.left) + expand_additive_products(node.right)
        if isinstance(node, ast.UnaryOp):
            return expand_additive_products(node.operand)
        if isinstance(node, ast.Call):
            func_name = node.func.id if isinstance(node.func, ast.Name) else ''
            if func_name in DAGGER_ALIASES and len(node.args) == 1:
                inner_terms = expand_additive_products(node.args[0])
                if len(inner_terms) > 1 or (len(inner_terms) == 1 and len(inner_terms[0]) > 1):
                    return inner_terms
            if func_name in ('Pat', 'pattern') and node.args:
                # a pattern: the product of the operator's and its adjoint's powers
                args = node.args[1:]
                if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, bool):
                    args = args[1:]
                exps = [_const_value(a) for a in args] or [S.One]
                if all(e is not None and e.is_Integer and e >= 0 for e in exps):
                    return [[(node.args[0], 1)] * int(sum(exps))]
                if _has_evolved(node):
                    unmodeled[0] = True
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.MatMult)):
            left_terms = expand_additive_products(node.left)
            right_terms = expand_additive_products(node.right)
            if len(left_terms) * len(right_terms) <= 64:
                return [lt + rt for lt in left_terms for rt in right_terms]
            return [[(node.left, 1), (node.right, 1)]]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left_terms = expand_additive_products(node.left)
            right_terms = expand_additive_products(node.right)
            if len(right_terms) == 1 and len(left_terms) <= 64:
                neg_right = [(n, -s) for n, s in right_terms[0]]
                return [lt + neg_right for lt in left_terms]
            return [lt + [(node.right, -1)] for lt in left_terms]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 1 < node.right.value <= 16:
                k = int(node.right.value)
                base_terms = expand_additive_products(node.left)
                if len(base_terms) == 1:
                    if len(base_terms[0]) > 1:
                        return [base_terms[0] * k]
                    is_ex, _, _, _ = get_factor_info(node.left)
                    if not is_ex:
                        return [[(node.left, 1)] * k]
                elif len(base_terms) ** k <= 64:
                    acc: List[List[Tuple[Any, int]]] = [[]]
                    for _ in range(k):
                        acc = [a + b for a in acc for b in base_terms]
                    return acc
        return [[(node, 1)]]

    try:
        s = expr_str.replace('^', '**')
        # a name before '(' multiplies unless it is a function (implicit multiplication)
        defined = set(infos)

        def _callable(name: str) -> bool:
            if name in _INPUT_FUNCS:
                return True
            return name not in defined and callable(SAFE_GLOBALS.get(name))

        s = re.sub(r'\b([A-Za-z_]\w*)(\s*)\(',
                   lambda m: m.group(0) if _callable(m.group(1)) else m.group(1) + '*(', s)
        s = re.sub(r'\)\s*(?=[A-Za-z0-9_(])', ')*', s)
        s = re.sub(r'(\d)\s*(?=[A-Za-z_(])', r'\1*', s)
        s = re.sub(r'([A-Za-z0-9_])\s+(?=[A-Za-z0-9_])', r'\1*', s)
        tree = ast.parse(s, mode='eval')
        expanded_terms = expand_additive_products(tree)
    except Exception:
        return None, [], None

    def _expanded_base(node, sign_mult):
        """
        (base node, base leading order) of a factor expanded by expand_func_d (a divisor,
        a non-integer or negative power, or an elementary function), else None.
        """
        lo = get_factor_info(node)[1]
        if sign_mult < 0:
            return node, lo
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            e = _const_value(node.right)
            if e is not None and e.is_Integer and e >= 0:
                return None
            e = S.One if e is None else e  # as in get_factor_info
            return (node.left, lo / e) if e != 0 else None
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ELEMENTARY_FUNCS and node.args):
            return node.args[0], _terms_lo(node.args[0], S.One)[1]
        return None

    is_fwm = process == 'fwm'
    # FWM: the highest orders the evolved operators reach (in the solution of order 1: pump 2,
    # weak fields 1)
    if is_fwm:
        fwm_top = FWM_SOLVER.get_sol(FWM_SOLVER.orders[-1])
        fwm_caps = (fwm_top[0].order, fwm_top[1].order)
    max_evolved_needed = -1
    max_func_needed = -1
    insufficient_items: List[Dict[str, Any]] = []
    seen_warnings = set()

    def _require(terms, target) -> None:
        """
        Records what the terms need for the accuracy `target`: each factor needs target minus
        the leading orders of the others; an expanded factor keeps the relative accuracy of its
        base, which is required recursively.
        """
        nonlocal max_evolved_needed, max_func_needed
        for raw_factors in terms:
            parsed_factors = []
            total_lo_sum = S.Zero
            has_estimated = False

            for f_node, sign_mult in raw_factors:
                is_exact, lo, cat, ref = get_factor_info(f_node)
                eff_lo = lo * sign_mult
                total_lo_sum += eff_lo
                if not is_exact:
                    has_estimated = True
                parsed_factors.append((f_node, sign_mult, is_exact, eff_lo, cat, ref))

            if not has_estimated:
                continue

            for f_node, sign_mult, is_exact, eff_lo, cat, ref in parsed_factors:
                if is_exact:
                    continue
                other_lo_sum = total_lo_sum - eff_lo
                req_order_raw = target - other_lo_sum
                req_order = ceiling(req_order_raw)

                if cat == 'evolved':
                    base = _expanded_base(f_node, sign_mult)
                    if base is not None:
                        base_node, base_lo = base
                        max_func_needed = max(max_func_needed, req_order)
                        _require(expand_additive_products(base_node), base_lo + req_order_raw - eff_lo)
                        continue

                warning = None
                if cat == 'evolved':
                    if is_fwm:
                        # the FWM solution of the required order (get_sol takes the highest
                        # solution not above it); the evolved operators are capped at the orders
                        # of the last one
                        needed_for_op = req_order
                        cap = fwm_caps[0 if ref in strong_names else 1]
                        if req_order > cap:
                            warning = (str(ref), 'evolved_op', cap)
                    elif ref in strong_names:
                        needed_for_op = -1 if req_order <= 0 else (req_order if req_order % 2 == 1 else req_order - 1)
                    else:
                        needed_for_op = -1 if req_order < 0 else (req_order if req_order % 2 == 0 else req_order - 1)
                    max_evolved_needed = max(max_evolved_needed, needed_for_op)
                elif cat == 'named':
                    rec_order = ref.get('order')
                    if rec_order is not None and as_order(rec_order) < req_order_raw:
                        warning = (ref.get('name', ''), 'named_expr', rec_order)

                if warning is not None:
                    name, kind, rec_order = warning
                    key = (kind, name, rec_order, req_order)
                    if key not in seen_warnings:
                        seen_warnings.add(key)
                        insufficient_items.append({
                            'name': name,
                            'kind': kind,
                            'order': rec_order,
                            'required_order': req_order,
                        })

    _require(expanded_terms, as_order(target_order))
    if unmodeled[0]:
        return None, insufficient_items, None

    return max_evolved_needed, insufficient_items, max_func_needed


def insufficient_orders(text: str, order: int, entries: Dict[str, Any], process: str) -> List[Dict[str, str]]:
    """
    Saved expressions (and four-wave-mixing evolved operators) in `text` whose recorded (capped)
    order is below what its terms need for the accuracy `order`: [{name, kind ('named_expr' |
    'evolved_op'), order, required_order}], with the largest requirement of each (`entries`: see
    table_entries).
    """
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for it in analyze_expression_terms(text, order, entries, process)[1]:
        prev = found.get((it['kind'], it['name']))
        if prev is None or prev['required_order'] < it['required_order']:
            found[(it['kind'], it['name'])] = it
    return [{**it, 'order': order_text(it['order']), 'required_order': order_text(it['required_order'])}
            for it in found.values()]

