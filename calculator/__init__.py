from __future__ import annotations

from typing import List, Tuple

from .common import is_valid_variable_name, latex_key
from .single_mode import eval_single_mode
from .pf_expr import PF_VARIABLES, PRESET_NAMES as _PF_PRESETS, eval_pattern_form, save_pf_result
from .wave_mixing import *
from .wave_mixing import __all__ as _wm_all
from .wave_mixing.entries import PRESET_LATEX as _WM_PRESET_LATEX, PRESET_NAMES as _WM_PRESETS

__all__ = ['eval_single_mode', 'eval_pattern_form', 'save_pf_result', 'PF_VARIABLES', 'name_errors', 'latex_keys', *_wm_all]


def name_errors(names: List[str], workspace: str) -> List[str]:
    """Error text ('' if none) of each name as the identifier of a new table entry of the workspace ('tab2' / 'tab3')."""
    presets = _WM_PRESETS if workspace == 'tab3' else _PF_PRESETS
    return [is_valid_variable_name(n, presets)[1] for n in names]


def latex_keys(texts: List[str], workspace: str) -> Tuple[List[str], List[str]]:
    """
    (LaTeX keys of display texts (alike displays have the same key), the key of the preset symbol or
    operator of the workspace displayed alike ('' if none)).
    """
    keys = [latex_key(t) for t in texts]
    presets = _WM_PRESET_LATEX if workspace == 'tab3' else {}
    return keys, [presets.get(k, '') for k in keys]
