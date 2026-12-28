"""
Figures of Tab 3 plots: plot specifications made from data results (styles, labels, legends),
their combination and rendering by matplotlib (subplots are composed of the rendered SVGs);
matplotlib is imported on the first rendering.
"""
from __future__ import annotations
import base64
import io
import re
import threading
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np

from cas_qwm.parametric_multimode.grouped_evaluation import _pack, _unpack

__all__ = ['figure', 'combine', 'render', 'title_svg', 'PALETTE', 'LIMITS']

# blue, red, green, gray, yellow, purple of similar lightness
PALETTE = ['#4585C2', '#C9635C', '#66985E', '#868686', '#C59A45', '#906EAD']
# markers (discrete x) and line styles (ranged x) of the style dimension
MARKERS = [dict(marker='o', markersize=4), dict(marker='s', markersize=5.5, markerfacecolor='none'),
           dict(marker='x', markersize=6)]
LINES = ['-', '--', '-.']
LIMITS = {'color': len(PALETTE), 'style': len(LINES)}
_DIM_TEXT = {'color': 'colors', 'style': 'line styles / markers'}
_COMP = {'re': r'\mathrm{Re}\,#', 'im': r'\mathrm{Im}\,#', 'abs': '|#|', 'arg': r'\arg\,#'}
_COMP_TEXT = {'re': 'Re', 'im': 'Im', 'abs': 'abs', 'arg': 'arg'}
_TAKE = {'re': np.real, 'im': np.imag, 'abs': np.abs, 'arg': np.angle}
_EXP = r'$\langle\cdot\rangle$'
# matplotlib (its rcParams and mathtext parser) is used by one thread at a time
_MPL = threading.Lock()
# Keep Computer Modern math intact in browsers without the fonts installed.
_PLOT_RC = {'mathtext.fontset': 'cm', 'svg.fonttype': 'path', 'font.size': 10}


@lru_cache(maxsize=None)
def _mathtext():
    from matplotlib.mathtext import MathTextParser
    return MathTextParser('path')


def _list(a) -> list:
    return _pack(np.asarray(a, float), 6)['re']


def _auto(comp: Optional[str], real: bool) -> str:
    return comp if comp in _COMP else ('re' if real else 'abs')


def _wrap(label: str, comp: str) -> str:
    m = re.fullmatch(r'\$([^$]*)\$', label)
    return f"${_COMP[comp].replace('#', m.group(1))}$" if m else f'{_COMP_TEXT[comp]} ({label})'


def _fmt(z: complex) -> str:
    return f'{z.real:.4g}' if not z.imag else f'{z.real:.3g}{z.imag:+.3g}i'


def _name(p: Dict[str, Any]) -> str:
    return p['label'] or f"${p['latex']}$"


def _param(p: Dict[str, Any]):
    """(label, coordinates, legend texts) of a parameter under its component treatment."""
    z = _unpack(p['values'])
    real = not np.any(z.imag)
    explicit = p.get('component') in _COMP
    comp = _auto(p.get('component'), real)
    label = _name(p) if comp == 're' and real else _wrap(_name(p), comp)
    texts = [_fmt(complex(_TAKE[comp](v))) if explicit else _fmt(complex(v)) for v in z]
    return label, _TAKE[comp](z), texts


def _axis(p: Dict[str, Any]) -> str:
    return _name(p) if p.get('axis') is None else _wrap(_name(p), p['axis'])


def _polar(r: str, phi: str, fn: str) -> str:
    mr, mp = (re.fullmatch(r'\$([^$]*)\$', x) for x in (r, phi))
    return f'${mr.group(1)}\\,\\{fn} {mp.group(1)}$' if mr and mp else f'{r} {fn}({phi})'


def figure(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Plot specification of plot data (data.plot_data / section_data), with styles, labels, legends and
    the component of the plotted values.
    """
    opts, ps = data['options'], data['params']
    at = {p['role']: p for p in ps}
    comp = _auto(opts.get('component'), data['is_real'])
    take = _TAKE[comp]
    ylabel = (opts.get('ytitle') or '').strip() or (_EXP if comp == 're' and data['is_real'] else _wrap(_EXP, comp))
    spec = {
        'kind': data['kind'],
        'component': comp,
        'title': (opts.get('title') or '').strip() or data['source'],
        'subtitle': opts.get('subtitle') or ', '.join(f'{_name(p)} = {_param(p)[2][0]}' for p in ps if p['role'] == 'fixed'),
    }
    if data['kind'] == '3d':
        srf, frame = data['surface'], data['frame']
        u, v = _unpack(srf['u']).real, _unpack(srf['v']).real
        if frame in ('reim', 'absarg'):
            p = at['plane']
            parts = ('re', 'im') if frame == 'reim' else ('abs', 'arg')
            coords = [{'key': f"{p['key']}:{c}", 'label': _wrap(_name(p), c)} for c in parts]
            xl, yl = _wrap(_name(p), 're'), _wrap(_name(p), 'im')
        else:
            pu, pv = (at['radius'], at['angle']) if frame == 'polar' else (at['x'], at['y'])
            coords = [{'key': q['key'], 'label': _axis(q)} for q in (pu, pv)]
            xl, yl = ((_polar(coords[0]['label'], coords[1]['label'], f) for f in ('cos', 'sin'))
                      if frame == 'polar' else (c['label'] for c in coords))
        if srf['polar']:
            uu, vv = np.meshgrid(u, v)
            x, y = [_list(r) for r in uu * np.cos(vv)], [_list(r) for r in uu * np.sin(vv)]
        else:
            x, y = _list(u), _list(v)
        spec.update(xlabel=xl, ylabel=yl, zlabel=ylabel, x=x, y=y, coords=coords,
                    z=[_list(r) for r in take(_unpack(srf['values']))], view={'elev': 30, 'azim': -60},
                    surface={k: srf[k] for k in ('u', 'v', 'function', 'polar')})
        return spec
    cv = _unpack(data['curves']['values'])
    dims = [d for d in ('color', 'style') if d in at]
    legends = []
    for d in dims:
        label, _, texts = _param(at[d])
        if len(texts) > LIMITS[d]:
            raise ValueError(f'At most {LIMITS[d]} values for the {d} parameter {label}')
        legends.append({'dim': d, 'title': label, 'entries': texts, 'key': at[d]['key']})
    spec.update(
        xlabel=_axis(at['x']), ylabel=ylabel, x=_list(_unpack(data['curves']['x']).real), xkey=at['x']['key'],
        points=at['x']['kind'] == 'discrete', legends=legends,
        series=[{'y': _list(take(cv[idx])), 'axis': 0,
                 **{d: (idx[dims.index(d)] if d in dims else None) for d in ('color', 'style')}}
                for idx in np.ndindex(cv.shape[:-1])],
    )
    return spec


def combine(specs: List[Dict[str, Any]], title: str = '', legend_title: str = '', dual_y: bool = False,
            ylabel: str = '', check: bool = False) -> Dict[str, Any]:
    """
    One 2D plot of the curves of several 2D plots, each with at most one legend and the same x
    variable and legend values, told apart by the next unused legend dimension (the original
    titles as its legend). check: only {dim, limit, ylabels_differ, dual} of the combination.
    """
    if len(specs) < 2:
        raise ValueError('Select at least two plots to combine')
    if any(s['kind'] != '2d' for s in specs):
        raise ValueError('Only 2D plots can be combined')
    if any(len(s['legends']) > 1 for s in specs):
        raise ValueError('Only plots with at most one legend can be combined')
    s0 = specs[0]
    sig = lambda s: (s['xkey'], s['points'], len(s['x']), [(l['key'], l['entries']) for l in s['legends']])
    if any(sig(s) != sig(s0) or not np.allclose(np.array(s['x'], float), np.array(s0['x'], float),
                                                 equal_nan=True) for s in specs[1:]):
        raise ValueError('The combined plots need the same x variable and range, and the same legend values')
    dim = 'style' if s0['legends'] else 'color'
    if len(specs) > LIMITS[dim]:
        raise ValueError(f'At most {LIMITS[dim]} plots can be combined by {_DIM_TEXT[dim]}')
    dual = dual_y and len(specs) == 2
    differ = len({s['ylabel'] for s in specs}) > 1
    if check:
        return {'dim': dim, 'limit': LIMITS[dim], 'ylabels_differ': differ, 'dual': len(specs) == 2}
    if not title.strip() or not legend_title.strip():
        raise ValueError('Enter the plot title and the legend title of the combined plot')
    if differ and not dual and not ylabel.strip():
        raise ValueError('The y-axis labels differ: enter a common y-axis label')
    subtitles = {s['subtitle'] for s in specs}
    return {
        **{k: s0[k] for k in ('kind', 'xlabel', 'x', 'xkey', 'points')},
        'title': title.strip(),
        'subtitle': subtitles.pop() if len(subtitles) == 1 else '',
        'ylabel': s0['ylabel'] if dual or not differ else ylabel.strip(),
        **({'ylabel2': specs[1]['ylabel']} if dual else {}),
        'legends': s0['legends'] + [{'dim': dim, 'title': legend_title.strip(),
                                     'entries': [s['title'] for s in specs], 'key': None}],
        'series': [{**c, dim: i, 'axis': i if dual else 0} for i, s in enumerate(specs) for c in s['series']],
    }


def _safe(text: str) -> str:
    # MathText uses one dollar sign on each side, even for display math.
    text = re.sub(r'\$\$([^$]+)\$\$', r'$\1$', text)
    try:
        for part in re.findall(r'\$[^$]*\$', text):
            _mathtext().parse(part)
        return text
    except ValueError:
        return text.replace('$', '')


def _style(points: bool, k: Optional[int]) -> Dict[str, Any]:
    k = k or 0
    return {'linestyle': 'none', **MARKERS[k]} if points else {'linestyle': LINES[k]}


def _draw2d(fig, s: Dict[str, Any]):
    from matplotlib.lines import Line2D
    ax = fig.add_subplot()
    axes = [ax, ax.twinx()] if s.get('ylabel2') else [ax]
    x = np.array(s['x'], dtype=float)
    colors = [set(), set()]
    for c in s['series']:
        color = PALETTE[c['color'] or 0]
        colors[c['axis']].add(color)
        axes[c['axis']].plot(x, np.array(c['y'], dtype=float), color=color, **_style(s['points'], c['style']))
    ax.set_xlabel(_safe(s['xlabel']))
    for a, label, cs in zip(axes, (s['ylabel'], s.get('ylabel2')), colors):
        a.set_ylabel(_safe(label))
        if len(axes) > 1 and len(cs) == 1:
            a.yaxis.label.set_color(next(iter(cs)))
            a.tick_params(axis='y', colors=next(iter(cs)))
    ax.grid(alpha=0.3)
    handles, labels = [], []
    for lg in s['legends']:
        if len(s['legends']) > 1:
            handles.append(Line2D([], [], linestyle='none'))
            labels.append(_safe(lg['title']))
        for j, text in enumerate(lg['entries']):
            kw = ({'color': PALETTE[j], **_style(s['points'], None)} if lg['dim'] == 'color'
                  else {'color': '#555555', **_style(s['points'], j)})
            handles.append(Line2D([], [], **kw))
            labels.append(_safe(text))
    if handles:
        fig.legend(handles, labels, loc='outside right upper', fontsize=8, title_fontsize=8,
                   title=_safe(s['legends'][0]['title']) if len(s['legends']) == 1 else None)
    return ax


def _draw3d(fig, s: Dict[str, Any], rasterize: bool):
    ax = fig.add_subplot(projection='3d')
    X, Y = np.array(s['x'], dtype=float), np.array(s['y'], dtype=float)
    if X.ndim == 1:
        X, Y = np.meshgrid(X, Y)
    surf = ax.plot_surface(X, Y, np.array(s['z'], dtype=float), cmap='viridis', linewidth=0,
                           antialiased=True, rasterized=rasterize)
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1)
    view = s.get('view') or {}
    ax.view_init(elev=view.get('elev', 30), azim=view.get('azim', -60))
    ax.set_xlabel(_safe(s['xlabel']))
    ax.set_ylabel(_safe(s['ylabel']))
    ax.set_zlabel(_safe(s['zlabel']), labelpad=12)
    return ax


def render(spec: Dict[str, Any], fmt: str = 'svg', rasterize: bool = False) -> str:
    """SVG text, or a base64 PNG, of a plot specification (rasterize: 3D surfaces in an SVG)."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    with _MPL, rc_context(_PLOT_RC):
        fig = Figure(figsize=(6.4, 4.8), layout='constrained')
        ax = _draw3d(fig, spec, rasterize) if spec['kind'] == '3d' else _draw2d(fig, spec)
        ax.set_title(_safe(spec['title'] + (f"\n{spec['subtitle']}" if spec.get('subtitle') else '')), fontsize=9)
        buf = io.BytesIO()
        fig.savefig(buf, format='svg' if fmt == 'svg' else 'png', dpi=100)
    out = buf.getvalue()
    return out.decode('utf-8') if fmt == 'svg' else base64.b64encode(out).decode('ascii')


def title_svg(text: str, size: float = 12) -> str:
    """SVG text of a figure title alone ($...$ as LaTeX), cropped to the text."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    with _MPL, rc_context(_PLOT_RC):
        fig = Figure(figsize=(1, 0.3))
        fig.text(0.5, 0.5, _safe(text), ha='center', va='center', fontsize=size)
        buf = io.BytesIO()
        fig.savefig(buf, format='svg', bbox_inches='tight', pad_inches=0.04, transparent=True)
    return buf.getvalue().decode('utf-8')
