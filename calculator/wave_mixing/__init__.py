"""Tab 3 (wave-mixing evolution): parsing, evaluation, kept results, cascaded stages, assertions and plots."""
from .parsing import TWM_SOLVERS, FWM_SOLVER, condition_conflicts, insufficient_orders
from .transforms import assertion_conflicts
from .eval import ASSERTION_KEYS, cascade_config, eval_wave_mixing
from .results import WM_VARIABLES, save_result_variable, exp_latex
from .plots import plot_parameters, plot_data, section_data, figure, combine, render, title_svg

__all__ = [
    'condition_conflicts', 'assertion_conflicts', 'insufficient_orders',
    'TWM_SOLVERS', 'FWM_SOLVER', 'ASSERTION_KEYS', 'cascade_config',
    'eval_wave_mixing', 'WM_VARIABLES', 'save_result_variable', 'exp_latex',
    'plot_parameters', 'plot_data', 'section_data', 'figure', 'combine', 'render', 'title_svg',
]
