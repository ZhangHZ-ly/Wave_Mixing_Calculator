from importlib import import_module
from ..wm_variables import *
from ..dsolve_pm import *
from .sym_sol_wrapped import *
from ..wm_variables import __all__ as _wv_all
from ..dsolve_pm import __all__ as _dp_all
from .sym_sol_wrapped import __all__ as _ssw_all

__all__ = _wv_all + _dp_all + _ssw_all

_NUMERIC = ['Chain', 'collective', 'pair', 'degenerate', 'Evolution', 'Layout', 'observable', 'initial_state',
            'to_fock']
__all__ += _NUMERIC
_LAZY = ('numeric', 'high_depletion')


def __getattr__(name):
    if name in _LAZY:
        return import_module(f'{__name__}.{name}')
    if name in _NUMERIC:
        return getattr(import_module(__name__ + '.numeric'), name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
