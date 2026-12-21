"""Checks of a Tab 3 input against the saved expressions it references and the current presets."""
from __future__ import annotations
import re
from typing import Any, Dict, Iterable, List, Optional

from .entries import effective_degenerate, table_entries, operator_names
from .orders import insufficient_orders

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


def assertion_key(cfg: Dict[str, Any], single_mode: bool) -> Optional[tuple]:
    weak_vac = not (cfg.get('seed_mode') is not None and single_mode)
    key = (bool(cfg.get('coherent_drive')), weak_vac and bool(cfg.get('vacuum_signal')),
           weak_vac and bool(cfg.get('vacuum_other_weak')))
    return key if any(key) else None


def assertion_conflicts(text: str, named_expressions: List[Dict[str, Any]],
                        operator_names: Iterable[str], process: str) -> List[Dict[str, Any]]:
    """
    Asserted expressions entered in `text` together with content under no assertions (operators,
    saved expressions of operators) or with asserted expressions of another configuration.
    Seeding is not compared: expressions asserted only by seeding count as unasserted ones.
    Returns [{name, kind}] of all the mixed items ([] if there is no such mixing), kind 'asserted'
    (with its `assertion` configuration, `process` and `single_mode`), 'seeded' (seeding only),
    'saved' (a saved expression of operators without assertions) or 'operator'.
    """
    named = [ne for ne in named_expressions if mentions(text, ne.get('name'))]
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for ne in named:
        cfg = ne.get('assertion')
        if cfg:
            sm = bool(ne.get('single_mode'))
            key = assertion_key(cfg, sm)
            entry = ({'name': ne['name'], 'kind': 'asserted', 'assertion': cfg,
                      'process': ne.get('process') or process, 'single_mode': sm}
                     if key else {'name': ne['name'], 'kind': 'seeded'})
            groups.setdefault(key, []).append(entry)
        elif ne.get('has_default_ops'):
            groups.setdefault(None, []).append({'name': ne['name'], 'kind': 'saved'})
    named_names = {ne['name'] for ne in named}
    for name in dict.fromkeys(('N_', *operator_names)):
        if name not in named_names and mentions(text, name):
            groups.setdefault(None, []).append({'name': name, 'kind': 'operator'})
    if len(groups) > 1 and any(k is not None for k in groups):
        return [e for entries in groups.values() for e in entries]
    return []


def check_input(text: str, order: int, process: str, single_mode: bool, degenerate: bool,
                symbols, operators, named_expressions) -> Dict[str, Any]:
    """Pre-calculation checks of a Tab 3 input: condition conflicts, assertion conflicts, insufficient orders."""
    entries = table_entries(symbols, operators, named_expressions)[0]
    return {
        'condition_conflicts': condition_conflicts(text, named_expressions, process, single_mode, degenerate),
        'assertion_conflicts': assertion_conflicts(text, named_expressions, operator_names(entries), process),
        'insufficient_orders': insufficient_orders(text, order, entries, process),
    }
