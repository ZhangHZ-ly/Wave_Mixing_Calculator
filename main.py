from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from calculator import (
    eval_single_mode,
    eval_pattern_form,
    eval_wave_mixing,
    save_latest_pf_variable,
    save_latest_variable,
    exp_latex,
    TWM_SOLVERS,
    FWM_SOLVER,
    condition_conflicts,
    assertion_conflicts,
    insufficient_orders,
    ASSERTION_KEYS,
    cascade_config,
    plot_parameters,
    plot_data,
    section_data,
    figure,
    combine,
    render,
    title_svg,
)

app = FastAPI(title="Quantum Operator Calculator")

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class SingleModeRequest(BaseModel):
    type: str  # 'boson' or 'fermion'
    name: str = ""
    first_op: str  # 'annihilation' or 'creation'
    exponents: str = ""
    action: str  # 'original', 'patform', 'normal_order'


class SymbolDef(BaseModel):
    name: str
    display_name: Optional[str] = None
    is_real: bool = False
    is_integer: bool = False
    is_nonnegative: bool = False
    is_positive: bool = False
    builtin_key: Optional[str] = None
    # exact text such as '1/2' (parsed as a Rational by the backend)
    order: str = '0'


class OperatorDef(BaseModel):
    type: Optional[str] = 'evolved_op'
    kind: str = "boson"  # 'boson' or 'fermion'
    name: str
    display_name: Optional[str] = None
    mode_index: Optional[int] = 0
    # exact text such as '1/2' (parsed as a Rational by the backend)
    order: str = '0'


class MMOperatorDef(BaseModel):
    name: str
    mm_kind: str = "COP"  # 'COP' (MultimodeCOP) or 'Num2' (MultimodeNum2)


class NamedExprDef(BaseModel):
    # definition of a saved expression; `name` is None for a definition no longer in the table
    # but still referenced by others
    id: str
    name: Optional[str] = None
    source_input: Optional[str] = None
    # name in the source input -> id of the definition it referred to when saved
    refs: Dict[str, str] = {}
    # orders as exact text (e.g. '1/2')
    order: Optional[str] = None
    leading_order: Optional[str] = None
    # assertion configuration of an asserted expression, applied again when rebuilt
    assertion: Optional[Dict[str, Any]] = None
    # presets the expression was created under (for the condition checks)
    process: Optional[str] = None
    single_mode: bool = False
    degenerate: bool = False
    has_default_ops: bool = False


class SaveVarRequest(BaseModel):
    workspace: str  # 'tab2', 'tab3', 'tab3_assert' (under assertions) or 'tab3_plot' (Plot Output expression)
    id: str


class PatternFormRequest(BaseModel):
    text: str
    symbols: List[SymbolDef] = []
    operators: List[OperatorDef] = []
    named_expressions: List[NamedExprDef] = []
    use_rem: bool = False
    expand: bool = False


Process = Literal['twm_dc', 'twm_fc', 'fwm']


class WaveMixingRequest(BaseModel):
    text: str
    process: Process = 'twm_dc'
    mismatch: bool = False
    order: int = 1
    use_gain: bool = False
    single_mode: bool = False
    # degenerate signal / idler (effective only with single_mode in down-conversion)
    degenerate: bool = False
    symbols: List[SymbolDef] = []
    operators: List[OperatorDef] = []
    mm_operators: List[MMOperatorDef] = []
    named_expressions: List[NamedExprDef] = []
    # cascaded stage: the further evolution time (None: no cascade) and the phases (phi_0, phi_1,
    # phi_2) of the input operators (real numbers or symbols, '' for 0)
    cascade_symbol: Optional[str] = None
    cascade_phases: List[str] = ['', '', '']


class AssertionRequest(WaveMixingRequest):
    coherent_drive: bool = False
    vacuum_signal: bool = False
    vacuum_other_weak: bool = False
    # coherent seeding of a separate weak mode (None: no seeding); see WMWrapper.seeded_separate:
    # down-conversion 1 (signal) / 0 (degenerate), state transfer 1 (signal) / 0 (pump)
    seed_mode: Optional[int] = None
    # whether the coupled mode is in vacuum (else in its coherent state)
    seed_vac_c: bool = True
    # whether the single-mode weak-field operators are the seeded modes (multimode processing)
    seed_observed: bool = False


class AssertExpRequest(BaseModel):
    use_gain: bool = False
    workspace: Literal['tab3_assert', 'tab3_plot'] = 'tab3_assert'


@app.get("/")
def index():
    html_path = Path(__file__).parent / "index.html"
    has_local_katex = (Path(__file__).parent / "static" / "katex" / "katex.min.js").exists()
    if has_local_katex:
        return FileResponse(html_path)

    # Auto-fallback: if local static/katex is not installed, seamlessly serve with jsDelivr CDN
    content = html_path.read_text(encoding="utf-8")
    cdn_base = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
    content = content.replace("/static/katex", cdn_base)
    return HTMLResponse(content)


# Chrome DevTools probes this path for a workspace configuration; answer with no content instead of 404
@app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
def chrome_devtools_probe():
    return Response(status_code=204)


@app.post("/api/single_mode")
def api_single_mode(req: SingleModeRequest):
    try:
        latex_str, is_herm, note = eval_single_mode(
            req.type, req.name, req.first_op, req.exponents, req.action
        )
        return {
            "latex": latex_str,
            "is_hermitian": is_herm,
            "note": note
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/pattern_form")
def api_pattern_form(req: PatternFormRequest):
    try:
        use_rem = req.use_rem
        latex_str, rem_latex = eval_pattern_form(
            req.text,
            [s.model_dump() for s in req.symbols],
            [op.model_dump() for op in req.operators],
            [ne.model_dump() for ne in req.named_expressions],
            use_rem=use_rem,
            expand=req.expand,
        )
        return {
            "latex": latex_str,
            "remainder_latex": rem_latex,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _wm_fields(req: WaveMixingRequest) -> Dict[str, Any]:
    return {'text': req.text, 'order': req.order, 'process': req.process, 'mismatch': req.mismatch,
            'single_mode': req.single_mode, 'degenerate': req.degenerate,
            'symbols': [s.model_dump() for s in req.symbols],
            'operators': [op.model_dump() for op in req.operators],
            'mm_operators': [mm.model_dump() for mm in req.mm_operators],
            'named_expressions': [ne.model_dump() for ne in req.named_expressions]}


def _wave_mixing(req: WaveMixingRequest, workspace: str, assertions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        return eval_wave_mixing(**_wm_fields(req), use_gain=req.use_gain, assertions=assertions,
                                cascade=cascade_config(req.cascade_symbol, req.cascade_phases), workspace=workspace)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/wave_mixing")
def api_wave_mixing(req: WaveMixingRequest):
    return _wave_mixing(req, 'tab3')


@app.post("/api/wave_mixing/assert")
def api_wave_mixing_assert(req: AssertionRequest):
    return _wave_mixing(req, 'tab3_assert', {k: getattr(req, k) for k in ASSERTION_KEYS})


@app.post("/api/wave_mixing/check")
def api_wave_mixing_check(req: WaveMixingRequest):
    try:
        f = _wm_fields(req)
        named = f['named_expressions']
        ops = [op.name for op in req.operators] + [mm.name for mm in req.mm_operators]
        return {
            "condition_conflicts": condition_conflicts(
                req.text, named, req.process, req.single_mode, req.degenerate),
            "assertion_conflicts": assertion_conflicts(req.text, named, ops, req.process),
            "insufficient_orders": insufficient_orders(
                req.text, req.order, f['symbols'], f['operators'], named, req.process),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/wave_mixing/assert/exp")
def api_wave_mixing_assert_exp(req: AssertExpRequest):
    try:
        return {"latex": exp_latex(req.use_gain, req.workspace)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/variable/save")
def api_save_variable(req: SaveVarRequest):
    try:
        if req.workspace in ('tab3', 'tab3_assert', 'tab3_plot'):
            save_latest_variable(req.workspace, req.id)
        else:
            save_latest_pf_variable(req.id)
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class PlotParam(BaseModel):
    key: str
    value: str = ''  # a value, discrete values, a range a~b / a-b, or blank
    label: str = ''  # axis / legend title ($...$ as LaTeX), blank: the parameter
    # treatment of complex values: 'auto', 're', 'im', 'abs', 'arg', or 'reim' (a range of complex
    # corners: the rectangle, or a line of constant Re / Im) / 'absarg' (a range of moduli: the disk,
    # or one modulus: the circle)
    component: str = 'auto'


class PlotRequest(AssertionRequest):
    params: List[PlotParam] = []  # in table order, which sets the plot roles
    component: str = 'auto'  # treatment of a complex expectation value
    title: str = ''
    ytitle: str = ''


class RenderRequest(BaseModel):
    spec: Dict[str, Any]
    format: str = 'svg'  # 'svg' or 'png'
    rasterize: bool = False


class TitleRequest(BaseModel):
    text: str
    size: float = 12


class SectionRequest(BaseModel):
    spec: Dict[str, Any]  # a 3D plot specification
    start: str = ''  # "x, y" ends of a line (Cartesian surface)
    end: str = ''
    angle: str = ''  # angle of a line through the origin (polar surface)


class CombineRequest(BaseModel):
    specs: List[Dict[str, Any]]
    title: str = ''
    legend_title: str = ''
    dual_y: bool = False
    ylabel: str = ''
    check: bool = False


def _plot_req(req: PlotRequest) -> Dict[str, Any]:
    keys = ('use_gain', 'seed_mode', 'seed_vac_c', 'seed_observed', 'cascade_symbol', 'cascade_phases')
    return {**_wm_fields(req), **{k: getattr(req, k) for k in keys}}


def _rendered(spec: Dict[str, Any], fmt: str, rasterize: bool = False) -> Dict[str, Any]:
    return {'format': fmt, 'image': render(spec, fmt, rasterize)}


@app.post("/api/wave_mixing/plot/params")
def api_plot_params(req: PlotRequest):
    try:
        return plot_parameters(_plot_req(req))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/wave_mixing/plot")
def api_plot(req: PlotRequest):
    try:
        data = plot_data(_plot_req(req), [p.model_dump() for p in req.params],
                         {'component': req.component, 'title': req.title, 'ytitle': req.ytitle})
        if data['kind'] == 'expr':
            return data
        spec = figure(data)
        return {'kind': data['kind'], 'spec': spec, 'is_real': data['is_real'], 'component': spec['component'],
                **_rendered(spec, 'png' if data['kind'] == '3d' else 'svg')}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/plot/render")
def api_plot_render(req: RenderRequest):
    try:
        return _rendered(req.spec, req.format, req.rasterize)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/plot/title")
def api_plot_title(req: TitleRequest):
    try:
        return {'image': title_svg(req.text, req.size)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/plot/section")
def api_plot_section(req: SectionRequest):
    try:
        data = section_data(req.spec, req.start, req.end, req.angle)
        spec = figure(data)
        return {'spec': spec, 'is_real': data['is_real'], **_rendered(spec, 'svg')}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/plot/combine")
def api_plot_combine(req: CombineRequest):
    try:
        res = combine(req.specs, req.title, req.legend_title, req.dual_y, req.ylabel, req.check)
        return res if req.check else {'spec': res, **_rendered(res, 'svg')}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class ResetPERequest(BaseModel):
    clear: bool = False  # True: drop all custom orders; False: only restore the base mode orders


@app.post("/api/wave_mixing/reset")
def api_wave_mixing_reset(req: Optional[ResetPERequest] = None):
    clear = bool(req and req.clear)
    try:
        for p in {s.processor for pair in TWM_SOLVERS for s in pair} | {FWM_SOLVER.processor}:
            p._init_pe(clear=clear)
        msg = "WM processor PE reset to defaults" if clear else "WM processor base mode orders restored"
        return {"status": "success", "message": msg, "clear": clear}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
