"""Table entries of Tab 3: the solvers, the preset objects and their keys, entries by name and id."""
from __future__ import annotations
from typing import Any, Dict, List, Optional

from cas_qwm.parametric_multimode import FWMSolver, TWMSolver, WMSolver
from cas_qwm.wm_variables import alpha_0, alpha_2, betas, gain, t_, nlc, pm, nm
from sympy.core.symbol import Symbol

from ..common import latex_key, symbol_object

# names of the preset objects of the Tab 3 input that table entries cannot take, besides the reserved names
PRESET_NAMES = frozenset({'diff', 'Derivative'})

# Cached TWMSolver instances indexed by [dc][mismatch]
TWM_SOLVERS = (
    (TWMSolver(False, False), TWMSolver(False, True)),
    (TWMSolver(True, False), TWMSolver(True, True)),
)
FWM_SOLVER = FWMSolver()
SOLVERS = (*TWM_SOLVERS[0], *TWM_SOLVERS[1], FWM_SOLVER)


def get_wm_solver(process: str = 'twm_dc', mismatch: bool = False) -> WMSolver:
    if process == 'fwm':
        return FWM_SOLVER
    return TWM_SOLVERS[1 if process == 'twm_dc' else 0][1 if mismatch else 0]


def effective_degenerate(single_mode: bool, degenerate: bool, process: str) -> bool:
    """The degenerate single mode is a preset of single-mode down-conversion only."""
    return bool(single_mode and degenerate and process == 'twm_dc')


# coherent amplitudes of the assertions (built-in table symbols of Tab 3): alpha_j of the drive,
# beta_j of a seeded weak mode j
AMPLITUDES = {'alpha_0': alpha_0, 'alpha_2': alpha_2, **{b.name: b for b in betas}}
INITIAL_KEYS = {'a_0': 0, 'a_1': 1, 'a_2': 2}
EVOLVED_KEYS = {'a_p': 0, 'a_s': 1, 'a_i': 2}
# keys of the preset objects of Tab 3; table entries name them by their key (`builtin_key` of a
# symbol, `key` of an operator or multimode operator), and a key no entry has is its own name
PRESET_KEYS = ('t', 'g', 'n_m', 'nlc', 'pm', *INITIAL_KEYS, *EVOLVED_KEYS, *AMPLITUDES)
# LaTeX keys of the preset symbols and initial operators of Tab 3 -> their keys
_PRESET_DISPLAYS = (('t', t_, 't'), ('g', gain, 'g'), ('n_m', nm, 'n_m'), ('nlc', nlc, 'χ'), ('pm', pm, 'Δk'))
PRESET_LATEX = {latex_key(d): n for n, _, d in _PRESET_DISPLAYS} | {latex_key(k): k for k in (*AMPLITUDES, *INITIAL_KEYS)}


def builtin_symbol_key(sym_def: Dict[str, Any]) -> Optional[str]:
    """'nlc', 'pm' or the amplitude name of a built-in Tab 3 table symbol (by its key or name), else None."""
    key = sym_def['builtin_key'] if 'builtin_key' in sym_def else (sym_def.get('name') or '').strip()
    return key if key in ('nlc', 'pm', *AMPLITUDES) else None


def table_symbol(sym_def: Dict[str, Any]) -> Symbol:
    """Symbol object of a Tab 3 table symbol: χ, Δk, an amplitude or a custom symbol."""
    key = builtin_symbol_key(sym_def)
    if key:
        return nlc if key == 'nlc' else pm if key == 'pm' else AMPLITUDES[key]
    return symbol_object(sym_def)


def entry_key(kind: str, d: Dict[str, Any]) -> Optional[str]:
    """Preset key of a table entry (kind, definition), else None."""
    if kind == 'symbol':
        return builtin_symbol_key(d)
    key = d.get('key') if kind in ('operator', 'mm') else None
    return key if key in PRESET_KEYS else None


def table_entries(symbols, operators, named_expressions):
    """
    Table entries of Tab 3 as (kind, definition), kind 'symbol' | 'operator' | 'named':
    (by name, by id). Entries without a name or `hidden` are found by their id only; the preset
    keys no entry has are names of the presets themselves (kind 'preset').
    """
    by_name, by_id, keys = {}, {}, set()
    for kind, defs in (('symbol', symbols), ('operator', operators), ('named', named_expressions)):
        for d in defs or ():
            e = (kind, d)
            keys.add(entry_key(*e))
            if d.get('id'):
                by_id[d['id']] = e
            name = (d.get('name') or '').strip()
            if name and not d.get('hidden'):
                by_name[name] = e
    return {**{k: ('preset', {'key': k}) for k in PRESET_KEYS if k not in keys}, **by_name}, by_id


def operator_names(entries: Dict[str, Any]) -> List[str]:
    """Names of the operators among entries by name (custom, initial and evolved operators)."""
    def is_op(kind, d):
        key = d['key'] if kind == 'preset' else entry_key(kind, d)
        return key in (*INITIAL_KEYS, *EVOLVED_KEYS) or (key is None and kind == 'operator')
    return [n for n, e in entries.items() if is_op(*e)]


def saved_entries(ne: Dict[str, Any], by_id: Dict[str, Any], entries: Dict[str, Any]) -> Dict[str, Any]:
    """
    Entries by name of the source input of a saved expression: the entries it referred to when saved
    (`refs`: name -> id), over the presets by their keys (as in sources saved before the presets had
    entries) and the current `entries` by name.
    """
    return {**entries, **{k: ('preset', {'key': k}) for k in PRESET_KEYS},
            **{n: by_id[r] for n, r in (ne.get('refs') or {}).items() if r in by_id}}


def drive_alpha(process: str) -> str:
    return 'alpha_2' if process == 'twm_fc' else 'alpha_0'

def is_custom_op(d: Dict[str, Any]) -> bool:
    return d.get('type') == 'operator' or ('kind' in d and 'mode_index' not in d)

