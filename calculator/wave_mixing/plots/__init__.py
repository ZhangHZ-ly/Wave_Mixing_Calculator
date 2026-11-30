"""Tab 3 plots: plot data (parsing, sampling, variable roles) and figures (styles, combining, rendering)."""
from .data import plot_parameters, plot_data, section_data
from .processing import figure, combine, render, title_svg

__all__ = ['plot_parameters', 'plot_data', 'section_data', 'figure', 'combine', 'render', 'title_svg']
