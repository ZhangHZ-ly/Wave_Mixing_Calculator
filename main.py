import atexit
import os
import re
import threading
import time
import traceback
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from calculator import (
    eval_single_mode,
    eval_pattern_form,
    eval_wave_mixing,
    save_pf_result,
    save_result_variable,
    exp_latex,
    PF_VARIABLES,
    WM_VARIABLES,
    check_input,
    pack_wm,
    ASSERTION_KEYS,
    cascade_config,
    plot_parameters,
    plot_data,
    section_data,
    figure,
    combine,
    render,
    title_svg,
    name_errors,
    latex_keys,
)
import build_docs
from calculator import common
from calculator.stored import StoredMissing, collect_stored, pack
from calculator.simp_store import open_store
from cas_qwm.parametric_multimode import pe_scope
from cas_qwm.pattern_perturb import set_simp_store

app = FastAPI(title="Quantum Operator Calculator")

# worker of a multi-process server: its index tags the result ids
if os.environ.get('CALC_WORKER'):
    common.RESULT_TAG = os.environ['CALC_WORKER'] + '.'
    # the dispatcher holds the stdin pipe: exit when it is gone
    def _orphaned():
        while os.read(0, 4096):
            pass
        os._exit(0)
    threading.Thread(target=_orphaned, daemon=True).start()
# bn_simp results shared with the other workers (and kept across restarts)
_store = open_store(os.environ.get('CALC_CACHE'))
if _store is not None:
    set_simp_store(_store)
    atexit.register(_store.close)

# the page and its files are checked for changes on every load (not taken from the browser cache)
NO_CACHE = {'Cache-Control': 'no-cache'}


class RevalidatedFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
build_docs.ensure_built()
app.mount("/static", RevalidatedFiles(directory=static_dir), name="static")

# idle time (s) after which the saved expressions of a client are dropped
CLIENT_TTL = 24 * 3600
_last_seen: Dict[str, float] = {}


def _client_ids(ids) -> List[str]:
    return [i.split(':', 1)[-1] for i in ids]


def _calc(f):
    # computations run concurrently (interleaved by the GIL), each in its own PE scope; errors are
    # answered with status 400 (their text as the detail), saved expressions the browser has to send
    # (stored objects) are asked for with status 409, and those rebuilt from their source inputs are
    # returned with the result ('stored': {id: stored object})
    @wraps(f)
    def run(*args, **kwargs):
        try:
            rebuilt = collect_stored()
            with pe_scope():
                res = f(*args, **kwargs)
            if rebuilt and isinstance(res, dict):
                res['stored'] = dict(zip(_client_ids(rebuilt), rebuilt.values()))
            return res
        except HTTPException:
            raise
        except StoredMissing as e:
            raise HTTPException(status_code=409, detail={'missing': _client_ids(e.ids)})
        except MemoryError:
            raise HTTPException(status_code=400, detail='Out of memory: the calculation exceeds the memory '
                                                        'allowed for one server process.')
        except Exception as e:
            root = e
            while root.__context__ is not None:
                root = root.__context__
            if not isinstance(root, (ValueError, SyntaxError)):
                traceback.print_exc()
            raise HTTPException(status_code=400, detail=str(e))
        finally:
            if _store is not None:
                _store.flush()
    return run


def _client(x_client_id: str = Header('local')) -> str:
    """Id of the browser (frontend) sending the request; API calls without it share 'local'."""
    if not re.fullmatch(r'[\w-]{1,64}', x_client_id):
        raise HTTPException(status_code=400, detail='Invalid client id')
    return x_client_id


def _drop(store: Dict[str, Any], prefix: str, keep=frozenset()):
    for k in [k for k in list(store) if k.startswith(prefix) and k not in keep]:
        store.pop(k, None)


def _entries(defs: List[BaseModel], client: str) -> List[Dict[str, Any]]:
    """Table entries with ids in the namespace of the client (as the references of the saved expressions)."""
    return [{**d.model_dump(), 'id': f'{client}:{d.id}' if d.id else None} for d in defs]


def _scoped(named: List[BaseModel], client: str, store: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Saved-expression definitions with ids in the namespace of the client; the client's kept values
    not among them (unreachable from its table) are dropped, as are all values of idle clients.
    """
    now = time.monotonic()
    for c in [c for c, t in list(_last_seen.items()) if now - t > CLIENT_TTL and c != client]:
        _last_seen.pop(c, None)
        _drop(WM_VARIABLES, f'{c}:')
        _drop(PF_VARIABLES, f'{c}:')
    _last_seen[client] = now
    pre = f'{client}:'
    out = [{**ne.model_dump(), 'id': pre + ne.id, 'refs': {k: pre + v for k, v in ne.refs.items()}} for ne in named]
    _drop(store, pre, {ne['id'] for ne in out})
    return out


class SingleModeRequest(BaseModel):
    type: str  # 'boson' or 'fermion'
    name: str = ""
    first_op: str  # 'annihilation' or 'creation'
    exponents: str = ""
    action: str  # 'original', 'patform', 'normal_order'


class SymbolDef(BaseModel):
    # id of the table entry; `hidden` for a symbol no longer in the table but referenced by saved expressions
    id: Optional[str] = None
    hidden: bool = False
    # symbol object shared by the names (table entries) of one symbol
    obj_id: Optional[str] = None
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
    # id of the table entry; `hidden` for an entry without identifier or no longer in the table
    # (found only by the saved expressions referencing it)
    id: Optional[str] = None
    hidden: bool = False
    type: Optional[str] = 'evolved_op'  # 'operator' (custom), 'evolved_op' or 'preset'
    kind: str = "boson"  # 'boson' or 'fermion'
    name: str = ''
    # operator object of a custom operator (default: its name)
    obj_id: Optional[str] = None
    display_name: Optional[str] = None
    mode_index: Optional[int] = 0
    # preset object named by the entry ('t', 'g', 'n_m', 'a_0', 'a_1', 'a_2', 'a_p', 'a_s', 'a_i')
    key: Optional[str] = None
    # exact text such as '1/2' (parsed as a Rational by the backend)
    order: str = '0'


class NamedExprDef(BaseModel):
    # definition of a saved expression; `name` is None for a definition no longer in the table
    # but still referenced by others
    id: str
    name: Optional[str] = None
    source_input: Optional[str] = None
    # name in the source input -> id of the table entry it referred to when saved
    refs: Dict[str, str] = {}
    # stored object kept by the browser (sent when the backend asks for it), and whether there is one
    stored: Optional[str] = None
    has_stored: bool = False
    # orders as exact text (e.g. '1/2')
    order: Optional[str] = None
    leading_order: Optional[str] = None
    # assertion configuration of an asserted expression, applied again when rebuilt
    assertion: Optional[Dict[str, Any]] = None
    # cascaded stage {symbol, phases, order} of an expression without assertions, applied again when rebuilt
    cascade: Optional[Dict[str, Any]] = None
    # presets the expression was created under (for the condition checks)
    process: Optional[str] = None
    single_mode: bool = False
    degenerate: bool = False
    has_default_ops: bool = False


class SaveVarRequest(BaseModel):
    result_id: str  # of a Tab 2 or Tab 3 result
    id: str  # definition id of the saved expression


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
    result_id: str
    use_gain: bool = False


@app.get("/")
def index():
    html_path = Path(__file__).parent / "index.html"
    has_local_katex = (Path(__file__).parent / "static" / "katex" / "katex.min.js").exists()
    if has_local_katex:
        return FileResponse(html_path, headers=NO_CACHE)

    # Auto-fallback: if local static/katex is not installed, seamlessly serve with jsDelivr CDN
    content = html_path.read_text(encoding="utf-8")
    cdn_base = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
    content = content.replace("/static/katex", cdn_base)
    return HTMLResponse(content, headers=NO_CACHE)


# Chrome DevTools probes this path for a workspace configuration; answer with no content instead of 404
@app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
def chrome_devtools_probe():
    return Response(status_code=204)


@app.post("/api/single_mode")
@_calc
def api_single_mode(req: SingleModeRequest):
    return eval_single_mode(req.type, req.name, req.first_op, req.exponents, req.action)


@app.post("/api/pattern_form")
@_calc
def api_pattern_form(req: PatternFormRequest, client: str = Depends(_client)):
    latex_str, rem_latex, result_id = eval_pattern_form(
        req.text, _entries(req.symbols, client), _entries(req.operators, client),
        _scoped(req.named_expressions, client, PF_VARIABLES), use_rem=req.use_rem, expand=req.expand)
    return {"latex": latex_str, "remainder_latex": rem_latex, "result_id": result_id}


def _wm_fields(req: WaveMixingRequest, client: str) -> Dict[str, Any]:
    return {'text': req.text, 'order': req.order, 'process': req.process, 'mismatch': req.mismatch,
            'single_mode': req.single_mode, 'degenerate': req.degenerate,
            'symbols': _entries(req.symbols, client),
            'operators': _entries(req.operators, client),
            'named_expressions': _scoped(req.named_expressions, client, WM_VARIABLES)}


def _wave_mixing(req: WaveMixingRequest, client: str, assertions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return eval_wave_mixing(**_wm_fields(req, client), use_gain=req.use_gain, assertions=assertions,
                            cascade=cascade_config(req.cascade_symbol, req.cascade_phases))


@app.post("/api/wave_mixing")
@_calc
def api_wave_mixing(req: WaveMixingRequest, client: str = Depends(_client)):
    return _wave_mixing(req, client)


@app.post("/api/wave_mixing/assert")
@_calc
def api_wave_mixing_assert(req: AssertionRequest, client: str = Depends(_client)):
    return _wave_mixing(req, client, {k: getattr(req, k) for k in ASSERTION_KEYS})


@app.post("/api/wave_mixing/check")
@_calc
def api_wave_mixing_check(req: WaveMixingRequest, client: str = Depends(_client)):
    fields = _wm_fields(req, client)
    fields.pop('mismatch')
    return check_input(**fields)


@app.post("/api/wave_mixing/assert/exp")
@_calc
def api_wave_mixing_assert_exp(req: AssertExpRequest):
    return {"latex": exp_latex(req.result_id, req.use_gain)}


@app.post("/api/variable/save")
@_calc
def api_save_variable(req: SaveVarRequest, client: str = Depends(_client)):
    # a result no longer kept is rebuilt from its source input when next used
    def_id = f'{client}:{req.id}'
    wm = save_result_variable(req.result_id, def_id)
    saved = wm if wm is not None else save_pf_result(req.result_id, def_id)
    if saved is None:
        return {"status": "expired"}
    try:
        stored = pack_wm(wm) if wm is not None else pack(saved)
    except ValueError:
        stored = None
    return {"status": "ok", "stored": stored}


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


def _plot_req(req: PlotRequest, client: str) -> Dict[str, Any]:
    keys = ('use_gain', 'seed_mode', 'seed_vac_c', 'seed_observed', 'cascade_symbol', 'cascade_phases')
    return {**_wm_fields(req, client), **{k: getattr(req, k) for k in keys}}


def _rendered(spec: Dict[str, Any], fmt: str, rasterize: bool = False) -> Dict[str, Any]:
    return {'format': fmt, 'image': render(spec, fmt, rasterize)}


@app.post("/api/wave_mixing/plot/params")
@_calc
def api_plot_params(req: PlotRequest, client: str = Depends(_client)):
    return plot_parameters(_plot_req(req, client))


@app.post("/api/wave_mixing/plot")
@_calc
def api_plot(req: PlotRequest, client: str = Depends(_client)):
    data = plot_data(_plot_req(req, client), [p.model_dump() for p in req.params],
                     {'component': req.component, 'title': req.title, 'ytitle': req.ytitle})
    if data['kind'] == 'expr':
        return data
    spec = figure(data)
    return {'kind': data['kind'], 'spec': spec, 'is_real': data['is_real'], 'component': spec['component'],
            **_rendered(spec, 'png' if data['kind'] == '3d' else 'svg')}


@app.post("/api/plot/render")
@_calc
def api_plot_render(req: RenderRequest):
    return _rendered(req.spec, req.format, req.rasterize)


@app.post("/api/plot/title")
@_calc
def api_plot_title(req: TitleRequest):
    return {'image': title_svg(req.text, req.size)}


@app.post("/api/plot/section")
@_calc
def api_plot_section(req: SectionRequest):
    data = section_data(req.spec, req.start, req.end, req.angle)
    spec = figure(data)
    return {'spec': spec, 'is_real': data['is_real'], **_rendered(spec, 'svg')}


@app.post("/api/plot/combine")
@_calc
def api_plot_combine(req: CombineRequest):
    res = combine(req.specs, req.title, req.legend_title, req.dual_y, req.ylabel, req.check)
    return res if req.check else {'spec': res, **_rendered(res, 'svg')}


class ClearRequest(BaseModel):
    workspace: Literal['tab2', 'tab3'] = 'tab3'
    keep: List[str] = []  # ids of the saved expressions kept


class NamesRequest(BaseModel):
    names: List[str] = Field(default=[], max_length=64)
    latex: List[str] = Field(default=[], max_length=64)  # display texts of symbols
    workspace: Literal['tab2', 'tab3'] = 'tab2'


@app.post("/api/names/check")
def api_check_names(req: NamesRequest):
    # errors ('' if none) of the names as identifiers of new table entries; LaTeX keys of the display
    # texts, with the preset symbol each one belongs to ('' if none)
    keys, presets = latex_keys(req.latex, req.workspace)
    return {"errors": name_errors(req.names, req.workspace), "latex_keys": keys, "latex_presets": presets}


@app.post("/api/variables/clear")
@_calc
def api_clear_variables(req: ClearRequest, client: str = Depends(_client)):
    pre = f'{client}:'
    _drop(PF_VARIABLES if req.workspace == 'tab2' else WM_VARIABLES, pre, {pre + k for k in req.keep})
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    # inherited by the reloaded server process (the hash seed fixed for the bn_simp store)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    os.environ.setdefault('CALC_CACHE', str(Path(__file__).parent / 'cache' / 'bn_simp.sqlite'))
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
