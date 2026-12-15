"""
Parsing of Tab 3 inputs: the solvers, the order analysis of an input, the input checks against
the saved expressions and the evaluation context (WMEvalContext, build_context, parse_input).
"""
from __future__ import annotations
import ast
import io
import re
import tokenize

from dataclasses import dataclass, field
from functools import partial
from operator import matmul, mul
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cas_qwm.op_pattern import BosonNum, BosonPat, FermionPat
from cas_qwm.pattern_perturb.pattern_form import _vpk
from cas_qwm.parametric_multimode import FWMSolver, MultimodeNum, TWMSolver, WMSolver, WMWrapper
from cas_qwm.parametric_multimode.sym_sol_wrapped.wm_processor import _tdz
from cas_qwm.wm_variables import alpha_0, alpha_2, betas, gain, t_, nlc, pm, nm
from cas_qwm.pattern_perturb import PF, PF1
from sympy.core.function import diff
from sympy.core.numbers import I
from sympy.core.singleton import S
from sympy.core.symbol import Dummy, Symbol
from sympy.core.sympify import SympifyError, sympify
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.integers import ceiling
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.dagger import Dagger
from sympy.physics.quantum.fermion import FermionOp

from ..common import (
    CONSTANTS,
    DAGGER_ALIASES,
    ELEMENTARY_FUNCS,
    NUMBER_TRANSFORMS,
    RATIONAL_TRANSFORMS,
    RESERVED_NAMES,
    SAFE_GLOBALS,
    WM_TRANSFORMS,
    check_displays,
    latex_key,
    safe_parse,
    symbol_assumptions,
    symbol_display,
    symbol_object,
    validated_name,
)

# names of the preset objects of the Tab 3 input that are not table entries, besides the reserved names
PRESET_NAMES = frozenset({'t', 'g', 'n_m', 'a_0', 'a_1', 'a_2', 'diff', 'Derivative'})

# Cached TWMSolver instances indexed by [dc][mismatch]
TWM_SOLVERS = (
    (TWMSolver(False, False), TWMSolver(False, True)),
    (TWMSolver(True, False), TWMSolver(True, True)),
)
FWM_SOLVER = FWMSolver()


def get_wm_solver(process: str = 'twm_dc', mismatch: bool = False) -> WMSolver:
    if process == 'fwm':
        return FWM_SOLVER
    return TWM_SOLVERS[1 if process == 'twm_dc' else 0][1 if mismatch else 0]


def effective_degenerate(single_mode: bool, degenerate: bool, process: str) -> bool:
    """The degenerate single mode is a preset of single-mode down-conversion only."""
    return bool(single_mode and degenerate and process == 'twm_dc')


_NLC_NAMES = ('nlc', 'chi', r'\chi', 'χ')
# coherent amplitudes of the assertions (built-in table symbols of Tab 3): alpha_j of the drive,
# beta_j of a seeded weak mode j
AMPLITUDES = {'alpha_0': alpha_0, 'alpha_2': alpha_2, **{b.name: b for b in betas}}
# LaTeX keys of the preset symbols of Tab 3 -> their names
_PRESET_DISPLAYS = (('t', t_, 't'), ('g', gain, 'g'), ('n_m', nm, 'n_m'), ('nlc', nlc, 'χ'), ('pm', pm, 'Δk'))
PRESET_LATEX = {latex_key(d): n for n, _, d in _PRESET_DISPLAYS} | {latex_key(k): k for k in AMPLITUDES}


def builtin_symbol_key(sym_def: Dict[str, Any]) -> Optional[str]:
    """'nlc', 'pm' or the amplitude name of a built-in Tab 3 table symbol (by its key or name), else None."""
    key = sym_def.get('builtin_key') or (sym_def.get('name') or '').strip()
    return key if key in ('nlc', 'pm', *AMPLITUDES) else None


def table_symbol(sym_def: Dict[str, Any]) -> Symbol:
    """Symbol object of a Tab 3 table symbol: χ / Δk, an amplitude (with its assumptions) or a custom symbol."""
    key = builtin_symbol_key(sym_def)
    if key in ('nlc', 'pm'):
        return nlc if key == 'nlc' else pm
    if key:
        return Symbol(key, **symbol_assumptions(sym_def))
    return symbol_object(sym_def)


def _drive_alpha(process: str) -> str:
    return 'alpha_2' if process == 'twm_fc' else 'alpha_0'
# functions of the Tab 3 input (other names before '(' multiply, except SymPy functions)
_INPUT_FUNCS = frozenset((*ELEMENTARY_FUNCS, *DAGGER_ALIASES, 'N_', 'BosonNum', 'Pat', 'pattern',
                          'BP', 'BosonPat', 'FP', 'FermionPat', 'MMN', 'MMN2', 'diff', 'Derivative'))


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


def _is_custom_op(d: Dict[str, Any]) -> bool:
    return d.get('type') == 'operator' or ('kind' in d and 'mode_index' not in d)


def analyze_expression_terms(
    expr_str: str,
    target_order,
    symbols: Optional[List[Dict[str, Any]]] = None,
    operators: Optional[List[Dict[str, Any]]] = None,
    named_expressions: Optional[List[Dict[str, Any]]] = None,
    process: str = 'twm_dc',
) -> Tuple[Any, List[Dict[str, Any]], Any]:
    """
    Analyzes an expression across each additive term to determine required
    evolved operator order and identify any saved named expressions with
    insufficient perturbation order.
    Returns (evolved order, insufficient items, function order); the function order is the
    truncation order needed by functions / powers / divisors of evolved operators (-1 if none).
    Both orders are None if the input is not fully analysable (e.g. diff).
    """
    is_dc = process != 'twm_fc'
    # base orders of the process (FWM: χ of order 2, TWM: 1; the drive of order -1 in both)
    wm_p = get_wm_solver(process).processor
    strong_lo = wm_p.base_orders[wm_p.nd.name]
    strong_nd_lo = 2 * strong_lo
    nlc_lo = wm_p.base_orders[nlc]

    strong_mode_idx = 0 if is_dc else 2
    strong_names = {'a_p', 'a_0'} if is_dc else {'a_i', 'a_2'}
    evolved_names = {'a_p', 'a_s', 'a_i'}

    if operators:
        for op in operators:
            name = (op.get('name') or '').strip()
            mode_idx = int(op.get('mode_index', 0))
            if mode_idx == strong_mode_idx and name:
                strong_names.add(name)
            if op.get('type') == 'evolved_op' and name:
                evolved_names.add(name)

    named_map = {
        (ne.get('name') or '').strip(): ne
        for ne in (named_expressions or ())
        if (ne.get('name') or '').strip()
    }

    # orders are kept exact (SymPy numbers) throughout the analysis; the amplitudes have fixed orders
    amp_lo = lambda key: strong_lo if key == _drive_alpha(process) else S.Zero
    sym_orders: Dict[str, Any] = {k: amp_lo(k) for k in AMPLITUDES}
    if symbols:
        for s_def in symbols:
            name = (s_def.get('name') or '').strip()
            key = builtin_symbol_key(s_def)
            if name:
                if name in _NLC_NAMES or key == 'nlc':
                    sym_orders[name] = nlc_lo
                elif key in AMPLITUDES:
                    sym_orders[name] = amp_lo(key)
                else:
                    try:
                        sym_orders[name] = as_order(s_def.get('order') or 0)
                    except (ValueError, TypeError, SympifyError):
                        sym_orders[name] = S.Zero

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
            name = node.id
            if name in named_map:
                ne = named_map[name]
                return False, as_order(ne.get('leading_order') or 0), 'named', ne
            if name in evolved_names:
                lo = strong_lo if name in strong_names else S.Zero
                return False, lo, 'evolved', name
            if name in sym_orders:
                return True, sym_orders[name], 'exact', name
            if name in _NLC_NAMES:
                return True, nlc_lo, 'exact', name
            lo = strong_lo if name in strong_names else S.Zero
            return True, lo, 'exact', name
        if isinstance(node, ast.UnaryOp):
            return get_factor_info(node.operand)
        if isinstance(node, ast.Call):
            func_name = node.func.id if isinstance(node.func, ast.Name) else ''
            if func_name in ('diff', 'Derivative') and node.args and _has_evolved(node):
                unmodeled[0] = True  # the order of a derivative is not tracked
            if func_name in (*DAGGER_ALIASES, 'diff', 'Derivative') and node.args:
                return get_factor_info(node.args[0])
            if func_name in ('N_', 'BosonNum') and node.args:
                arg = node.args[0]
                arg_name = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else (arg.id if isinstance(arg, ast.Name) else '')
                lo = strong_nd_lo if arg_name in strong_names else S.Zero
                return True, lo, 'exact', None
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
        defined = {*named_map, *sym_orders, *evolved_names, *strong_names,
                   *((op.get('name') or '').strip() for op in (operators or ()))}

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


def insufficient_orders(text: str, order: int, symbols: List[Dict[str, Any]], operators: List[Dict[str, Any]],
                        named_expressions: List[Dict[str, Any]], process: str) -> List[Dict[str, str]]:
    """
    Saved expressions (and four-wave-mixing evolved operators) in `text` whose recorded (capped)
    order is below what its terms need for the accuracy `order`: [{name, kind ('named_expr' |
    'evolved_op'), order, required_order}], with the largest requirement of each.
    """
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for it in analyze_expression_terms(text, order, symbols, operators, named_expressions, process)[1]:
        prev = found.get((it['kind'], it['name']))
        if prev is None or prev['required_order'] < it['required_order']:
            found[(it['kind'], it['name'])] = it
    return [{**it, 'order': order_text(it['order']), 'required_order': order_text(it['required_order'])}
            for it in found.values()]


def validate_input_identifiers(expr_str: str, local_dict: dict):
    """
    Validates identifiers in expr_str. Variable names concatenated without spaces (e.g. a_sa_i)
    are recognized as a single overall long variable name (containing two or more underscores).
    """
    if not expr_str or not expr_str.strip():
        return
    try:
        toks = list(tokenize.tokenize(io.BytesIO(expr_str.encode('utf-8')).readline))
    except Exception:
        return
    for tok in toks:
        if tok.type == tokenize.NAME:
            name = tok.string
            if name.count('_') >= 2 and name not in local_dict and name not in RESERVED_NAMES:
                raise ValueError(
                    f"Invalid input: undefined compound identifier '{name}'. To multiply, separate the "
                    f"variables with a space / '@' (multimode product) or '*' (single-mode product)."
                )


def get_evolved_sol(s: WMSolver, evolved_order: int) -> tuple:
    """
    Evolved (a_p, a_s, a_i) solution wrappers used for expression evaluation,
    including the FWM self-phase modulation (see FWMSolver.sol_expr).
    """
    sol = s.get_sol(evolved_order)
    if isinstance(s, FWMSolver) and evolved_order >= 0:
        spm_w = WMWrapper(s.processor, {(None,): PF({((), ()): exp(-I * nlc * s.nd * t_)})})
        sol = (sol[0] @ spm_w, spm_w @ sol[1], spm_w @ sol[2])
    return sol


PROCESS_LABELS = {'twm_dc': 'Down-conversion', 'twm_fc': 'State Transfer', 'fwm': 'Four-Wave Mixing'}


def mentions(text: str, name: Optional[str]) -> bool:
    return bool(name) and re.search(rf'\b{re.escape(name)}\b', text) is not None


def referenced_expressions(text: str, named_expressions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {ne['id']: ne for ne in named_expressions}
    stack = [ne['id'] for ne in named_expressions if mentions(text, ne.get('name'))]
    found: Dict[str, Dict[str, Any]] = {}
    while stack:
        def_id = stack.pop()
        if def_id in found or def_id not in by_id:
            continue
        found[def_id] = by_id[def_id]
        stack.extend((by_id[def_id].get('refs') or {}).values())
    return list(found.values())


def _label(ne: Dict[str, Any]) -> str:
    return ne.get('name') or ne.get('source_input') or ne['id']


def condition_conflicts(text: str, named_expressions: List[Dict[str, Any]], process: str,
                        single_mode: bool, degenerate: bool) -> List[Dict[str, str]]:
    """
    Saved expressions referenced (also through other saved expressions) by `text` that were
    created under presets incompatible with the current ones: another mixing process (if they
    contain default operators), single-mode processing in a multimode calculation, or the other
    single-mode degeneracy. Returns [{name, reason}].
    """
    degenerate = effective_degenerate(single_mode, degenerate, process)
    label = lambda p: PROCESS_LABELS.get(p, p)
    deg_label = lambda d: 'Degenerate' if d else 'Non-degenerate'
    out = []
    for ne in referenced_expressions(text, named_expressions):
        p = ne.get('process')
        if ne.get('has_default_ops') and p and p != process:
            out.append({'name': _label(ne), 'reason': f'created under {label(p)}, incompatible with '
                                                      f'current preset ({label(process)})'})
        if ne.get('single_mode'):
            if not single_mode:
                out.append({'name': _label(ne), 'reason': 'created under Single Mode, incompatible '
                                                          'with current Multimode preset'})
            elif bool(ne.get('degenerate')) != degenerate:
                out.append({'name': _label(ne), 'reason': (
                    f'created under {deg_label(ne.get("degenerate"))} Single Mode, incompatible with '
                    f'current {deg_label(degenerate)} Single Mode preset')})
    return out


@dataclass
class WMEvalContext:
    """Parsed Tab 3 expression (val) together with the evaluation settings it was parsed under."""
    val: Optional[WMWrapper]
    solver: WMSolver
    sol: tuple
    evolved_order: int
    disp_subs: Dict[Any, Any]
    local_dict: Dict[str, Any]
    proc: str
    mismatch: bool
    single_mode: bool
    symbols: List[Dict[str, Any]] = field(default_factory=list)
    degenerate: bool = False
    # symbol definitions by id, also the hidden ones (bound only in the saved expressions referencing them)
    symbol_defs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # warnings for the user (e.g. saved expressions rebuilt below their order)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_dc(self) -> bool:
        return self.proc != 'twm_fc'


def build_context(
    targets: Sequence[Tuple[str, Any]],
    symbols: List[Dict[str, Any]],
    operators: List[Dict[str, Any]],
    mm_operators: List[Dict[str, Any]],
    named_expressions: List[Dict[str, Any]],
    process: str = 'twm_dc',
    mismatch: bool = False,
    single_mode: bool = False,
    degenerate: bool = False,
) -> WMEvalContext:
    """
    Evaluation context of Tab 3 inputs, without a parsed value (see parse_input): the solver with
    the evolved operators of the order the `targets` [(input text, accuracy order)] need, and the
    namespace of the presets and table definitions (the saved expressions are bound by the caller).
    With `degenerate` (the effective flag, see effective_degenerate), every object is converted to
    the degenerate single mode (signal = idler = a_1), so that all products are exact single-mode
    products of the degenerate process.
    """
    mismatch = bool(mismatch)
    _sm = (lambda w: w.assert_mode_number(degenerate=True)) if degenerate else (lambda w: w)
    s = get_wm_solver(process, mismatch=mismatch)
    p = s.processor

    # an analysis that is not complete falls back to its target order
    evolved_order, func_order = -1, -1
    for src, target in targets:
        ev, _, fn = analyze_expression_terms(src, target, symbols, operators, named_expressions, process)
        if ev is None:
            ev = fn = ceiling(target)
        evolved_order, func_order = max(evolved_order, ev), max(func_order, fn)
    # truncation order of functions / powers of inexact operator expressions
    func_order = max(evolved_order, func_order)
    p.func_order = func_order
    sol = tuple(_sm(w) for w in get_evolved_sol(s, evolved_order))

    init_ops = ({k: _sm(w) for k, w in p.init_ops.items()} if degenerate else p.init_ops)
    # degenerate: the converted evolved operators and their adjoints, as (annihilation wrapper,
    # is_annihilation) pairs, so that patterns of them are recognized
    deg_evolved = ([pair for w in sol for pair in ((w, True), (w.adjoint(), False))]
                   if degenerate else [])

    op_mode_map = {
        'a_0': 'a_0', 'a_p': 'a_0',
        'a_1': 'a_1', 'a_s': 'a_1',
        'a_2': 'a_2', 'a_i': 'a_2',
    }
    mode_kind_map = {k: 'boson' for k in op_mode_map}

    # custom orders keyed by the objects (boson modes as operators; fermions are of order 0)
    custom_orders = {}
    for item_def in (*symbols, *operators):
        name = (item_def.get('name') or '').strip()
        if not name or item_def.get('order') is None or item_def.get('builtin_key'):
            continue
        if item_def in symbols:
            if builtin_symbol_key(item_def):
                continue
            obj = symbol_object(item_def)
        elif _is_custom_op(item_def) and item_def.get('kind', 'boson') == 'boson':
            obj = BosonOp(name)
        else:
            continue
        try:
            custom_orders[obj] = as_order(item_def['order'])
        except Exception:
            pass
    if custom_orders:
        p.pe.update(custom_orders)

    def _resolve_mode_name(item) -> str:
        if isinstance(item, WMWrapper):
            for idx, ew in enumerate(sol):
                if item is ew:
                    return f'a_{idx}'
            for k in ('a_0', 'a_1', 'a_2'):
                if item is init_ops[k]:
                    return k
            if item.b_left is not None and len(item.dict_repr) == 1:
                name = str(next(iter(item.dict_repr)).name)
            else:
                name = str(item.expr)
        else:
            name = str(getattr(item, 'name', item))
        return op_mode_map.get(name, name)

    def _unwrap_scalar(x):
        if isinstance(x, WMWrapper):
            sc = x.as_scalar
            return sc if sc is not None else x.expr
        return sympify(x)

    def _raw_args(args) -> list:
        return [a if isinstance(a, bool) else _unwrap_scalar(a) for a in args]

    def _split_pat_args(args):
        """Split pattern arguments into (explicit leading annihilation flag or None, exponents)."""
        exps = _raw_args(args)
        explicit_ann = exps.pop(0) if (exps and isinstance(exps[0], bool)) else None
        return explicit_ann, (exps or [1])

    def _make_boson_num(item):
        return _sm(WMWrapper.from_val(BosonNum(_resolve_mode_name(item)), p))

    def _make_mmn(name, disp=0):
        return _sm(WMWrapper.from_val(MultimodeNum(_resolve_mode_name(name), _unwrap_scalar(disp)), p))

    def _make_mmn2(disp=0):
        d_val = _unwrap_scalar(disp)
        val = p.mmn2 + d_val * nm if d_val != 0 else p.mmn2
        return _sm(WMWrapper.from_val(val, p))

    def _make_pat(item, *args):
        explicit_ann, exps = _split_pat_args(args)

        # Multimode canonical operator A (or its adjoint)
        is_A = isinstance(item, WMWrapper) and (item is init_ops['A'] or item == init_ops['A'])
        is_dagA = (isinstance(item, WMWrapper) and item.b_left is None
                   and list(item.dict_repr.keys()) == [(False, 1)]
                   and item.dict_repr[(False, 1)].table == {_vpk: S.One})
        if degenerate and isinstance(item, WMWrapper) and not (is_A or is_dagA):
            is_dagA = item == init_ops['A'].adjoint()
        if is_A or is_dagA:
            is_ann = is_A if explicit_ann is None else explicit_ann
            int_exps = [int(sympify(e)) for e in exps]
            if any(e < 0 for e in int_exps):
                raise ValueError("Pattern exponents must be non-negative integers.")
            return _sm(WMWrapper(p, {_tdz(is_ann, int_exps): PF1}))

        def _alternate(op_ann, is_a, product):
            is_a = is_a if explicit_ann is None else bool(explicit_ann)
            res = WMWrapper(p, PF1)
            for e in exps:
                res = product(res, (op_ann if is_a else op_ann.adjoint()) ** int(sympify(e)))
                is_a = not is_a
            return res

        # Degenerate single mode: patterns of the converted evolved operators (single-mode products)
        deg_match = (next(((w, ann) for w, ann in deg_evolved if item is w or item == w), None)
                     if degenerate and isinstance(item, WMWrapper) else None)
        if deg_match is not None:
            w, ann = deg_match
            return _alternate(w if ann else w.adjoint(), ann, mul)

        # Evolved / multimode wrapped operators: alternate the operator and its adjoint
        if isinstance(item, WMWrapper) and (item.b_left is not None or set(item.dict_repr.keys()) != {(None,)}):
            if item.b_left is not None and len(item.dict_repr) == 1:
                b_first = next(iter(item.dict_repr))
                return _alternate(item if b_first.is_annihilation else item.adjoint(),
                                  bool(b_first.is_annihilation), matmul)
            return _alternate(item, True, matmul)

        # Plain single-mode field operators
        if isinstance(item, WMWrapper):
            pf_item = item.dict_repr.get((None,), PF1)
            if pf_item.table:
                bs, fs = next(iter(pf_item.table.keys()))
                op = bs[0] if bs else fs[0]
            else:
                op = item.expr
        else:
            op = item

        if isinstance(op, Dagger):
            inner, is_ann = op.args[0], False
        else:
            inner, is_ann = op, op.is_annihilation
        if explicit_ann is not None:
            is_ann = explicit_ann

        name = str(inner.name)
        name = op_mode_map.get(name, name)
        is_fermion = (mode_kind_map.get(name) == 'fermion') or isinstance(inner, (FermionOp, FermionPat))
        if is_fermion:
            return WMWrapper.from_val(FermionPat(name, is_ann, *exps), p)

        bp = BosonPat(name, is_ann, *exps)
        a_op, tail = bp.num_repr()
        b_key = (a_op,) if a_op is not S.One else ()
        return _sm(WMWrapper(p, PF({(b_key, ()): tail})))

    def _make_op_pat(pat_cls, item, *args):
        return _sm(WMWrapper.from_val(pat_cls(_resolve_mode_name(item), *_raw_args(args)), p))

    def _wrap_fn(fn):
        def _inner(item):
            if isinstance(item, WMWrapper):
                sc = item.as_scalar
                if sc is not None:
                    res = WMWrapper(p, PF({_vpk: sympify(fn(sc))}))
                    if not item.is_exact and res:
                        acc = res.lo + item.rel_order  # relative accuracy is kept
                        if acc.is_number and acc.is_finite:
                            res = res.with_order(acc)
                    return res
                if item.b_left is None:
                    # power handles (e.g. sqrt) follow the power rules of WMWrapper
                    x = Dummy()
                    fx = sympify(fn(x))
                    if fx.is_Pow and fx.base == x:
                        return item ** fx.exp
                    return p.expand_func_d(fn, func_order, item)
            raw_item = item.expr if isinstance(item, WMWrapper) else item
            return WMWrapper.from_val(fn(sympify(raw_item)), p)
        return _inner

    def _diff_fn(expr, *args, **kwargs):
        if isinstance(expr, WMWrapper):
            return expr.diff(*args, gc=s.gc, **kwargs)
        return diff(expr, *args, **kwargs)

    def wrap(v):
        return WMWrapper.from_val(v, p)

    w_g_internal = WMWrapper(p, PF({_vpk: s.gc * t_}))
    w_g_internal._is_g = True
    w_g_internal._gc = s.gc

    w_t = wrap(t_)
    w_t._is_t = True

    pm_internal = s.pm if process == 'fwm' else (pm if mismatch else S.Zero)

    local_dict: Dict[str, Any] = {
        **{k: wrap(v) for k, v in CONSTANTS.items()},
        **{k: _wrap_fn(fn) for k, fn in ELEMENTARY_FUNCS.items()},
        **dict.fromkeys(DAGGER_ALIASES, lambda item: wrap(item).adjoint()),
        **dict.fromkeys(('N_', 'BosonNum'), _make_boson_num),
        **dict.fromkeys(('Pat', 'pattern'), _make_pat),
        **dict.fromkeys(('BP', 'BosonPat'), partial(_make_op_pat, BosonPat)),
        **dict.fromkeys(('FP', 'FermionPat'), partial(_make_op_pat, FermionPat)),
        'MMN': _make_mmn,
        'MMN2': _make_mmn2,
        't': w_t,
        'g': w_g_internal,
        **dict.fromkeys(('diff', 'Derivative'), _diff_fn),
        'nlc': wrap(nlc),
        'pm': wrap(pm_internal),
        **{k: wrap(v) for k, v in AMPLITUDES.items()},
        'n_m': wrap(S.Half if degenerate else (S.One if single_mode else nm)),
        **{k: init_ops[k] for k in ('a_0', 'a_1', 'a_2', 'A', 'N_t')},
        'a_p': sol[0],
        'a_s': sol[1],
        'a_i': sol[2],
    }

    disp_subs: Dict[Any, Any] = {}

    # the names of one symbol object are bound to it; hidden symbols (left the table but referenced
    # by saved expressions) are bound only in those (see eval._bind_saved)
    for sym_def in symbols:
        s_name = validated_name(sym_def, 'symbol')
        obj = table_symbol(sym_def)
        if not sym_def.get('hidden'):
            local_dict[s_name] = wrap(pm_internal if obj == pm else obj)
        d_name = symbol_display(sym_def)
        if latex_key(d_name) != latex_key(str(obj)):
            disp_subs[obj] = Symbol(d_name)
    amps = {builtin_symbol_key(d) for d in symbols}
    check_displays([(table_symbol(d), symbol_display(d), d['name']) for d in symbols]
                   + [(o, d, n) for n, o, d in _PRESET_DISPLAYS]
                   + [(a, k, k) for k, a in AMPLITUDES.items() if k not in amps])

    for op_def in operators:
        op_name = validated_name(op_def, 'operator')
        d_name = (op_def.get('display_name') or '').strip()

        if _is_custom_op(op_def):
            kind = op_def.get('kind', 'boson')
            mode_kind_map[op_name] = kind
            op_mode_map[op_name] = op_name
            local_dict[op_name] = wrap(BosonOp(op_name) if kind == 'boson' else FermionOp(op_name))
            if d_name and d_name != op_name:
                disp_subs[Symbol(op_name)] = Symbol(d_name)
        else:
            mode_idx = int(op_def.get('mode_index', 0))
            if 0 <= mode_idx <= 2:
                default_mode_name = f'a_{mode_idx}'
                local_dict[op_name] = sol[mode_idx]
                op_mode_map[op_name] = default_mode_name
                mode_kind_map[op_name] = 'boson'
                mode_kind_map[default_mode_name] = 'boson'
                if d_name and d_name != default_mode_name:
                    disp_subs[Symbol(default_mode_name)] = Symbol(d_name)

    for mm_def in mm_operators:
        mm_name = validated_name(mm_def, 'multimode operator')
        local_dict[mm_name] = init_ops['A'] if mm_def.get('mm_kind', 'COP') == 'COP' else init_ops['N_t']

    ctx = WMEvalContext(
        val=None, solver=s, sol=sol, evolved_order=evolved_order, disp_subs=disp_subs, local_dict=local_dict,
        proc=process, mismatch=mismatch, single_mode=single_mode, degenerate=degenerate,
        symbols=[d for d in symbols if not d.get('hidden')], symbol_defs={d['id']: d for d in symbols if d.get('id')},
    )
    # the coherent amplitude of the drive is of the drive's order (as the coherent assertion sets it)
    p.pe.update({coherent_alpha(ctx): p.base_orders[p.nd.name]})
    return ctx


def parse_input(text: str, ctx: WMEvalContext, scope: Optional[Dict[str, Any]] = None) -> WMWrapper:
    """WMWrapper of an input text in the namespace of ctx (or `scope`)."""
    scope = ctx.local_dict if scope is None else scope
    validate_input_identifiers(text, scope)
    return WMWrapper.from_val(safe_parse(text, scope, WM_TRANSFORMS), ctx.solver.processor)


def _amplitude(ctx: WMEvalContext, key: str) -> Symbol:
    for sym_def in ctx.symbols:
        if builtin_symbol_key(sym_def) == key:
            return table_symbol(sym_def)
    return AMPLITUDES[key]


def coherent_alpha(ctx: WMEvalContext) -> Symbol:
    """
    Coherent amplitude symbol of the strong driving field (alpha_0 for dc, alpha_2 for fc): that of
    the built-in table symbol (with its assumptions), else the plain symbol.
    """
    return _amplitude(ctx, _drive_alpha(ctx.proc))


def seed_amplitudes(ctx: WMEvalContext) -> Tuple[Symbol, Symbol, Symbol]:
    """Coherent amplitudes (beta_0, beta_1, beta_2) of seeded weak modes, as coherent_alpha."""
    return tuple(_amplitude(ctx, b.name) for b in betas)


def parse_number(text: str):
    """Exact SymPy number of a text such as 0.5, pi/2, 1+2i or 3j."""
    try:
        v = safe_parse(re.sub(r'(?<=[\d.])\s*([ij])\b', r'*\1', text.strip()),
                       {**CONSTANTS, 'j': I}, NUMBER_TRANSFORMS)
        z = complex(v.evalf())
    except (TypeError, ValueError, SyntaxError, AttributeError, SympifyError) as e:
        raise ValueError(f'"{text}" is not a number') from e
    if z != z or abs(z) == float('inf'):
        raise ValueError(f'"{text}" is not finite')
    return v
