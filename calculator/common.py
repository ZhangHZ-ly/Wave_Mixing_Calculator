from __future__ import annotations
import ast
import io
import keyword
import math
import tokenize
from collections import OrderedDict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from uuid import uuid4
from typing import Any, Dict, List, Tuple

import re
import sympy
from cas_qwm.op_pattern import BosonPat, FermionPat
from sympy.core.basic import Basic
from sympy.core.expr import Expr
from sympy.core.function import Function
from sympy.core.numbers import E, Float, I, pi
from sympy.core.parameters import evaluate
from sympy.core.symbol import Dummy, Symbol
from sympy.functions.elementary.complexes import Abs
from sympy.functions.elementary.exponential import exp
from sympy.functions.elementary.hyperbolic import cosh, sinh, tanh
from sympy.functions.elementary.miscellaneous import Max, Min, cbrt, root, sqrt
from sympy.functions.elementary.trigonometric import cos, sin
from sympy.physics.quantum.dagger import Dagger
from sympy.physics.quantum.fermion import FermionOp
from sympy.printing.latex import latex
from sympy.printing.pretty.pretty_symbology import greek_unicode
from tokenize import NUMBER, NAME, OP
from sympy.parsing.sympy_parser import (
    convert_xor,
    eval_expr,
    function_exponentiation,
    implicit_application,
    implicit_multiplication,
    rationalize,
    standard_transformations,
    stringify_expr,
)


def split_scientific_variable(tokens, local_dict, global_dict):
    """
    Pre-pass to separate number followed by a variable starting with e/E (e.g. '2e1' -> 2 * e1)
    when e1 is a registered variable in local_dict, preventing Python tokenizer from treating
    it as scientific notation float.
    """
    result = []
    for tok in tokens:
        if tok[0] == NUMBER:
            m = re.match(r'^(\d+)([eE]\d+)$', tok[1])
            if m and (m.group(2) in local_dict or m.group(2).lower() in local_dict):
                num_part, var_part = m.group(1), m.group(2)
                result.append((NUMBER, num_part))
                result.append((NAME, var_part))
                continue
        result.append(tok)
    return result


def _build_transforms(multiplication) -> tuple:
    return (split_scientific_variable,) + standard_transformations + (
        multiplication,
        implicit_application,
        function_exponentiation,
        convert_xor,
    )


TRANSFORMS = _build_transforms(implicit_multiplication)


def implicit_matmul(tokens, local_dict, global_dict):
    """Implicitly inserts '@' (multimode multiplication) between adjacent factors while preserving explicit '*'."""
    masked = [(OP, '\x00') if tok == (OP, '*') else tok for tok in tokens]
    return [
        (OP, '@') if tok == (OP, '*') else (OP, '*') if tok == (OP, '\x00') else tok
        for tok in implicit_multiplication(masked, local_dict, global_dict)
    ]


WM_TRANSFORMS = _build_transforms(implicit_matmul)
NUMBER_TRANSFORMS = standard_transformations + (convert_xor,)
RATIONAL_TRANSFORMS = standard_transformations + (rationalize, convert_xor)

# SymPy names visible to the input: its expression classes and constants (no Python built-ins)
SAFE_GLOBALS: Dict[str, Any] = {
    n: o for n, o in vars(sympy).items()
    if not n.startswith('_') and (isinstance(o, Basic) or (isinstance(o, type) and issubclass(o, Basic)))
}
SAFE_GLOBALS.update(sqrt=sqrt, root=root, cbrt=cbrt, abs=Abs, max=Max, min=Min, __builtins__={})

# srepr names: SymPy expression classes and constants (pi, I, ...)
_SREPR_CLASSES = {n: o for n, o in SAFE_GLOBALS.items() if isinstance(o, type)}
_SREPR_CONSTANTS = {n: o for n, o in SAFE_GLOBALS.items() if isinstance(o, Basic)}
_NAMED = (Symbol, Dummy, Function, Float)  # classes taking a string (a name, a decimal)


def read_srepr(text: str, classes: Dict[str, type] = None, kind: type = Expr) -> Basic:
    """
    Object of type `kind` from its srepr, building SymPy objects only (and those of `classes`, by
    name); no other code runs, so text from outside is safe.
    """
    known = {**_SREPR_CLASSES, **(classes or {})}

    def build(n, named=False):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, bool) or (
                isinstance(n, ast.Constant) and named and isinstance(n.value, str)):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
            return -build(n.operand)
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(build(e) for e in n.elts)
        if isinstance(n, ast.Name) and n.id in _SREPR_CONSTANTS:
            return _SREPR_CONSTANTS[n.id]
        if isinstance(n, ast.Call) and all(k.arg for k in n.keywords):
            f = n.func
            if isinstance(f, ast.Name):
                f = known.get(f.id)
                if f is None:
                    raise ValueError
            else:
                f = build(f)
                if not (isinstance(f, type) and issubclass(f, Basic)):
                    raise ValueError
            nm = f in _NAMED
            return f(*(build(a, nm and i == 0) for i, a in enumerate(n.args)),
                     **{k.arg: build(k.value) for k in n.keywords})
        raise ValueError

    try:
        with evaluate(False):
            res = build(ast.parse(text, mode='eval').body)
    except (SyntaxError, ValueError, TypeError) as e:
        raise ValueError('Invalid stored expression') from e
    if not isinstance(res, kind):
        raise ValueError('Invalid stored expression')
    return res

_AST_OK = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.keyword, ast.Name, ast.Load, ast.Constant,
           ast.Tuple, ast.List, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult, ast.USub, ast.UAdd)
_LITERALS = ('Integer', 'Rational', 'Float')
_MAX_DIGITS = 10000  # of a power of numbers
_MAX_ARG = 5  # log10 of the numbers taken by SymPy functions (factorial, binomial, ...)


def _log_mag(node) -> Any:
    """log10 of the magnitude of a number literal node (as generated by auto_number), else None."""
    try:
        vals = [abs(Decimal(str(a.value))) for a in node.args]
    except (InvalidOperation, ValueError):
        return None
    logs = [-math.inf if v == 0 else float(v.log10()) for v in vals]
    return logs[0] if len(logs) == 1 else logs[0] - logs[1]


def _pow_mag(lb, le):
    if lb is None or le is None or lb == -math.inf:
        return None
    if lb == 0:
        return 0.0
    mag = (math.inf if le > 300 else 10 ** le) * abs(lb)
    if mag > _MAX_DIGITS:
        raise ValueError('Number too large: a power of numbers beyond 10^%d is not accepted.' % _MAX_DIGITS)
    return mag


def _check_node(node, local_dict) -> Any:
    """Validates a node of the generated code; log10 of its magnitude if it is a constant number, else None."""
    if not isinstance(node, _AST_OK):
        raise ValueError(f'Unsupported syntax in the input ({type(node).__name__}).')
    if isinstance(node, ast.Expression):
        return _check_node(node.body, local_dict)
    if isinstance(node, ast.Name):
        if node.id.startswith('__'):
            raise ValueError(f"Unsupported name '{node.id}'.")
        return None
    if isinstance(node, (ast.Tuple, ast.List)):
        for e in node.elts:
            _check_node(e, local_dict)
        return None
    if isinstance(node, ast.UnaryOp):
        return _check_node(node.operand, local_dict)
    if isinstance(node, ast.BinOp):
        a, b = _check_node(node.left, local_dict), _check_node(node.right, local_dict)
        if isinstance(node.op, ast.Pow):
            return _pow_mag(a, b)
        if a is None or b is None:
            return None
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return max(a, b) + math.log10(2)
        if isinstance(node.op, ast.Div):
            return None if b == -math.inf else a - b
        return a + b
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError('Unsupported syntax in the input (call of an expression).')
        _check_node(node.func, local_dict)
        name = node.func.id
        if (name in _LITERALS and node.args and not node.keywords
                and all(isinstance(a, ast.Constant) and not isinstance(a.value, bool) for a in node.args)):
            return _log_mag(node)
        mags = [_check_node(a, local_dict) for a in node.args]
        mags += [_check_node(k.value, local_dict) for k in node.keywords]
        if name in ('Pow', 'pow') and len(node.args) == 2:
            return _pow_mag(*mags[:2])
        if name not in local_dict and name not in ('Integer', 'Rational'):
            if any(m is not None and m > _MAX_ARG for m in mags):
                raise ValueError(f'Number too large: {name} does not accept numbers beyond 10^{_MAX_ARG}.')
        return None
    return None


def safe_parse(text: str, local_dict: Dict[str, Any], transformations: tuple):
    """
    parse_expr of an input text restricted to expressions: names, calls, numbers and arithmetic,
    evaluated without Python built-ins; ValueError for anything else, for names neither in local_dict
    nor SymPy's (no symbols are created), for SymPy functions used as variables or for huge number powers.
    """
    text = text.strip()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING or tok.type == getattr(tokenize, 'FSTRING_START', None):
                raise ValueError('Text in quotes is not accepted in the input.')
    except tokenize.TokenError:
        pass
    code = stringify_expr(text, local_dict, SAFE_GLOBALS, transformations)
    try:
        tree = ast.parse(code, mode='eval')
    except SyntaxError as e:
        raise ValueError(f'Invalid syntax: {text}') from e
    undefined = list(dict.fromkeys(n.args[0].value for n in sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
         and n.func.id in ('Symbol', 'Function') and n.args and isinstance(n.args[0], ast.Constant)
         and isinstance(n.args[0].value, str)), key=lambda n: n.col_offset)))
    if undefined:
        names = ', '.join(f"'{n}'" for n in undefined)
        raise ValueError(f"Undefined name{'s' if len(undefined) > 1 else ''} {names}: "
                         f"define {'them' if len(undefined) > 1 else 'it'} in the table first.")
    # a SymPy function name used as a value: a variable of that name not defined in the table
    callees = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    clashes = list(dict.fromkeys(n.id for n in sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in callees
         and n.id not in local_dict and isinstance(SAFE_GLOBALS.get(n.id), type)), key=lambda n: n.col_offset)))
    if clashes:
        names = ', '.join(f"'{n}'" for n in clashes)
        raise ValueError(f"{names} {'are SymPy functions' if len(clashes) > 1 else 'is a SymPy function'}, "
                         f"not {'variables' if len(clashes) > 1 else 'a variable'}: call "
                         f"{'them' if len(clashes) > 1 else 'it'} with arguments, or define "
                         f"{'symbols' if len(clashes) > 1 else 'a symbol'} of that name in the table.")
    _check_node(tree, local_dict)
    return eval_expr(code, local_dict, SAFE_GLOBALS)

# Constants of expression input
CONSTANTS = {'i': I, 'I': I, 'pi': pi, 'PI': pi, 'e': E}

# Elementary functions exposed to expression input (wrapped per-workspace before use)
ELEMENTARY_FUNCS = {
    'exp': exp, 'sin': sin, 'cos': cos,
    'sinh': sinh, 'cosh': cosh, 'tanh': tanh,
    'sqrt': sqrt,
}
DAGGER_ALIASES = ('dag', 'Dagger', 'dagger')


def pf_operator(p):
    """The operator (or adjoint) a PF of a single operator stands for."""
    if p.table:
        bs, fs = next(iter(p.table))
        if bs or fs:
            return bs[0] if bs else fs[0]
    return p.expr()


def single_mode_pat(op, args, kinds: Dict[str, str], rename: Dict[str, str] = None):
    """
    Pat(op, [is_ann,] e1, e2, ...) of a single-mode operator op or its adjoint (args: the parsed
    arguments after op): a FermionPat for fermion modes (kinds: {mode name: kind}), else a BosonPat.
    """
    inner, is_ann = (op.args[0], False) if isinstance(op, Dagger) else (op, bool(getattr(op, 'is_annihilation', True)))
    exps = list(args)
    if exps and isinstance(exps[0], bool):
        is_ann = exps.pop(0)
    name = str(getattr(inner, 'name', inner))
    name = (rename or {}).get(name, name)
    fermion = kinds.get(name) == 'fermion' or isinstance(inner, (FermionOp, FermionPat))
    return (FermionPat if fermion else BosonPat)(name, is_ann, *(exps or [1]))

RESERVED_NAMES = {
    # Constants
    'i', 'I', 'pi', 'PI', 'e', 'E',
    # Elementary functions
    'exp', 'sin', 'cos', 'tan', 'cot', 'sec', 'csc',
    'sinh', 'cosh', 'tanh', 'coth',
    'asin', 'acos', 'atan', 'asinh', 'acosh', 'atanh',
    'sqrt', 'log', 'ln',
    # Quantum macros / operators
    'dag', 'Dagger', 'dagger', 'BosonNum', 'N_', 'BP', 'FP',
    'BosonPat', 'FermionPat', 'Pat', 'pattern',
}


def is_valid_variable_name(name: str, presets=()) -> Tuple[bool, str]:
    """
    Validate whether name conforms to Python identifier rules and does not conflict with keywords,
    built-in functions/constants or the `presets` (names of preset objects of a tab).
    """
    if not name or not isinstance(name, str):
        return False, "Identifier cannot be empty."
    name = name.strip()
    if not name.isidentifier():
        return False, f"'{name}' is not a valid Python identifier."
    if keyword.iskeyword(name):
        return False, f"'{name}' is a reserved Python keyword."
    if name in RESERVED_NAMES:
        return False, f"'{name}' conflicts with a built-in constant or mathematical function ({name})."
    if name in presets:
        return False, f"'{name}' conflicts with a preset object."
    return True, ""


def validated_name(defn: Dict[str, Any], label: str) -> str:
    """Return the stripped 'name' of a definition dict, raising ValueError if it is not a valid identifier."""
    name = (defn.get('name') or '').strip()
    valid, err_msg = is_valid_variable_name(name)
    if not valid:
        raise ValueError(f"Invalid {label} identifier: {err_msg}")
    return name


def order_by_refs(named_expressions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Order the saved-expression definitions so that each follows the definitions it references
    (`refs`: name in its source input -> definition id). A definition only references definitions
    that existed when it was saved, so the references are acyclic.
    """
    by_id = {ne['id']: ne for ne in named_expressions}
    ordered: List[Dict[str, Any]] = []
    visited = set()

    def visit(def_id: str) -> None:
        if def_id in visited or def_id not in by_id:
            return
        visited.add(def_id)
        for ref_id in by_id[def_id].get('refs', {}).values():
            visit(ref_id)
        ordered.append(by_id[def_id])

    for def_id in by_id:
        visit(def_id)
    return ordered


def symbol_assumptions(defn: Dict[str, Any]) -> Dict[str, bool]:
    """Map the (mutually prioritized) assumption flags of a symbol definition to sympy Symbol kwargs."""
    for flag, key in (('is_positive', 'positive'), ('is_nonnegative', 'nonnegative'),
                      ('is_integer', 'integer'), ('is_real', 'real')):
        if defn.get(flag):
            return {key: True}
    return {}


def object_name(defn: Dict[str, Any]) -> str:
    """
    Name of the object of a custom table entry: its object id (shared by its names and saved objects),
    else its name, followed by its order if that is not 0 (an object keeps one order).
    """
    if (obj_id := (defn.get('obj_id') or '').strip()):
        return obj_id
    name = (defn.get('name') or '').strip()
    try:
        order = Fraction(str(defn.get('order') or 0).strip())
    except (ValueError, ZeroDivisionError):
        return name
    return f"{name}_o{str(order).replace('-', 'm').replace('/', '_')}" if order else name


def symbol_object(defn: Dict[str, Any]) -> Symbol:
    """Symbol of a custom table symbol: named by its object name, with its assumptions."""
    return Symbol(object_name(defn), **symbol_assumptions(defn))


def symbol_display(defn: Dict[str, Any]) -> str:
    """Display text (LaTeX) of a table symbol: its display name, else its name."""
    return (defn.get('display_name') or '').strip() or (defn.get('name') or '').strip()


_GREEK = {c: f'\\{n} ' for n, c in greek_unicode.items()}


def latex_key(text: str) -> str:
    """Normalized LaTeX of a symbol's display text (alpha_0, \\alpha_{0} and α_0 give the same key)."""
    text = ''.join(_GREEK.get(c, c) for c in (text or '').strip())
    try:
        return ''.join(latex(Symbol(text)).split())
    except Exception:
        return ''.join(text.split())


def check_displays(entries) -> None:
    """
    Raises ValueError if two different objects of `entries` [(object, display text, name)] are
    displayed alike (the same LaTeX must be the same symbol or operator).
    """
    seen: Dict[str, Tuple[Any, str]] = {}
    for obj, text, name in entries:
        key = latex_key(text)
        prev = seen.setdefault(key, (obj, name))
        if prev[0] != obj:
            raise ValueError(f"'{prev[1]}' and '{name}' are displayed alike ({text}) but are different objects: "
                             f"entries of the same LaTeX must be identifiers of one symbol or operator.")


def display_latex(expr, subs: Dict[Any, Any]) -> str:
    """LaTeX of an expression shown with its display names (as it is if the substitution fails)."""
    try:
        expr = expr.subs(subs) if subs else expr
    except Exception:
        pass
    return latex(expr)


# prefix of the result ids of this process (the worker index of a multi-process server, e.g. '2.')
RESULT_TAG = ''


def lru_put(store: OrderedDict, key, value, cap: int):
    """Puts `value` under `key` as the most recent entry of `store`, the least recent dropped beyond `cap`; returns it."""
    store.pop(key, None)
    store[key] = value
    while len(store) > cap:
        store.popitem(last=False)
    return value


def keep_result(store: OrderedDict, value, cap: int = 256) -> str:
    """Keeps `value` under a new random id (the least recently kept dropped beyond `cap`) and returns the id."""
    rid = RESULT_TAG + uuid4().hex
    lru_put(store, rid, value, cap)
    return rid
