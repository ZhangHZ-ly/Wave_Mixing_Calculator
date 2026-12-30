// ====================================================
// tab3_wm/plot.js - Tab 3 Plot Output
// ====================================================
// The expectation value of the last main calculation under coherent drive + multimode vacuum
// (+ the seeding option shared with the assertions), calculated or plotted for assigned parameter values.

let plotUseGain = false;
let plotParams = null;     // {symbols: [{id, key, latex, real}], latex, key: request key}
let plotCurrent = null;    // {spec, info} of the shown plot
let plotDisplay = 'none';  // 'none' (no result yet) | 'plot' | 'subplot' | 'static' | 'expr'
let plotStatic = '';       // SVG of a shown subplot object
let plotCombine = null;    // {objects, check} of the open combination dialog
let plotExprResult = null; // shown expression; with `savable`, saved to the table as an asserted expression
let plotResultGain = false, plotResultForm = '', plotResultLatex = '';
const plotSelected = new Set();

function loadPlotStore(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
}

function savePlotStore(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    showToast('Browser storage is full: delete some plot objects or subplot cells.', 5000);
    return false;
  }
}

// plots keep their data (3D: with the view), subplots their SVG
let plotObjects = loadPlotStore('qc_plot_objects', []).filter(o => o && (o.spec || o.svg));
// the layout and the cells (their SVGs, saved only when the cells change) of the subplot
let plotSubplot = { cells: [], width: 10, height: 0, rows: 0, cols: 0, gap: 0.1, title: '', titleSvg: '', labels: false,
  ...loadPlotStore('qc_plot_subplot', {}) };
plotSubplot.cells = (loadPlotStore('qc_plot_subplot_cells', null) ?? plotSubplot.cells ?? []).filter(c => c && c.svg);
if (localStorage.getItem('qc_plot_subplot_cells') === null) saveSubplot(true);

function saveSubplot(cells = false) {
  const { cells: list, ...layout } = plotSubplot;
  return savePlotStore('qc_plot_subplot', layout) && (!cells || savePlotStore('qc_plot_subplot_cells', list));
}
// values of the time and gain sets; titles, complex treatments and table order, by parameter display
const plotAssignments = { t: {}, g: {}, names: {}, comps: {}, order: [], ...loadPlotStore('qc_plot_assignments', {}) };

const plotAssignSet = () => plotAssignments[plotUseGain ? 'g' : 't'];
const savePlotAssignments = () => savePlotStore('qc_plot_assignments', plotAssignments);
const COMPONENT_TEXT = { auto: 'Auto', re: 'Re', im: 'Im', abs: '|·|', arg: 'arg' };
// treatments of a complex parameter; Re/Im and amp/arg take a range over the complex plane (3D surface)
// Re/Im: a range of complex corners (the rectangle, or a line of constant Re / Im);
// abs/arg: a range of moduli (the disk) or one modulus (the circle)
const PARAM_COMPONENTS = { auto: 'Auto', re: 'Re', im: 'Im', abs: 'abs', arg: 'arg', reim: 'Re/Im', absarg: 'abs/arg' };

// Text with its $...$ parts as KaTeX
function texHtml(text) {
  return String(text || '').split(/(\$[^$]*\$)/).map(p => (p.length > 1 && p[0] === '$' && p.endsWith('$')
    ? katexInline(p.slice(1, -1)) : escapeHtml(p))).join('');
}

// The seeding row is one object, shown in the assertions or the plot subtab
function onPlotSubTab(subTabId) {
  const row = document.getElementById('assert-seed-row');
  const slot = document.getElementById(subTabId === 'wm-sub-plot' ? 'plot-seed-slot' : 'assert-seed-slot');
  if (row && slot && row.parentElement !== slot) slot.appendChild(row);
  if (subTabId !== 'wm-sub-plot') return;
  updateSeedControls();
  updatePlotSource();
  renderPlotObjects();
  if (plotSource() && (!plotParams || plotParams.key !== plotRequestKey())) return loadPlotParams();
}

function plotSource() {
  return cachedWmResult?.ctx ? cachedWmResult : null;
}

function plotPresetTag(r) {
  const { ctx } = r;
  return `${PROCESS_LABELS[ctx.curProcess] || ctx.curProcess} | order=${ctx.orderVal}`
    + `${ctx.isSingleMode ? ' | single-mode' : ''}${ctx.cascade ? ' | cascaded' : ''}`;
}

function updatePlotSource() {
  const el = document.getElementById('plot-source');
  const r = plotSource();
  if (!el || !r) return;
  el.innerHTML = `Source: <code>${escapeHtml(r.sourceInput)}</code> <span class="badge badge-gray">${escapeHtml(plotPresetTag(r))}</span>`;
}

const plotSeed = () => readWmSeed(plotSource().ctx.isSingleMode);

// Request of the expectation value: the last calculation, its presets and the seeding option
function plotRequest(extra = {}) {
  const r = plotSource();
  if (!r) throw new Error('Calculate an expression in the main area first.');
  return buildWmRequest(r.sourceInput, r.ctx, plotUseGain, { ...(plotSeed() || {}), ...extra });
}

function plotRequestKey() {
  try {
    return JSON.stringify(plotRequest());
  } catch {
    return null;
  }
}

async function loadPlotParams() {
  const box = document.getElementById('plot-params');
  if (!box) return;
  box.classList.remove('error');
  try {
    await ensureCascadeSymbol(plotSource()?.ctx.cascade);
    const req = plotRequest();
    box.innerHTML = '<span class="form-tip">Evaluating the expectation value...</span>';
    const data = await postJson('/api/wave_mixing/plot/params', req, 'Parameter evaluation failed');
    const pos = l => { const i = plotAssignments.order.indexOf(l); return i < 0 ? Infinity : i; };
    data.symbols.forEach((s, i) => { s.id = s.key; s.rank = i; });
    data.symbols.sort((a, b) => (pos(a.latex) - pos(b.latex)) || (a.rank - b.rank));
    plotParams = { ...data, key: JSON.stringify(req) };
    renderPlotParams();
  } catch (err) {
    plotParams = null;
    showOutputError(box, err.message);
    updatePlotRoles();
  }
}

function renderPlotParams() {
  const box = document.getElementById('plot-params');
  if (!box || !plotParams) return;
  const set = plotAssignSet();
  const attrs = s => `data-key="${escapeHtml(s.key)}" data-label="${escapeHtml(s.latex)}" spellcheck="false" autocomplete="off"`;
  const comp = s => (s.real ? '<span class="form-tip">-</span>' : `<select class="plot-comp" ${attrs(s)} onchange="onPlotParamEdit(this, 'comps')">${
    Object.entries(PARAM_COMPONENTS).map(([k, t]) => `<option value="${k}"${(plotAssignments.comps[s.latex] || 'auto') === k ? ' selected' : ''}>${t}</option>`).join('')}</select>`);
  const rows = plotParams.symbols.map(s => `
    <tr data-id="${escapeHtml(s.id)}">
      <td class="plot-drag" title="Drag to reorder: the order sets the roles">⠿</td>
      <td>${katexInline(s.latex)}</td>
      <td><input type="text" class="plot-value" ${attrs(s)} value="${escapeHtml(set[s.latex] ?? '')}" oninput="onPlotParamEdit(this)"></td>
      <td><input type="text" class="plot-label" ${attrs(s)} value="${escapeHtml(plotAssignments.names[s.latex] ?? '')}" oninput="onPlotParamEdit(this, 'names')"></td>
      <td>${comp(s)}</td>
      <td class="plot-role"></td>
    </tr>`).join('');
  box.innerHTML = `
    <div class="plot-expect">${katexInline(`\\langle\\cdot\\rangle = ${plotParams.latex}`)}</div>
    ${plotParams.symbols.length ? `<div class="table-responsive"><table class="custom-table plot-param-table">
      <thead><tr><th style="width: 28px;"></th><th style="width: 110px;">Parameter</th><th>Values</th>
      <th style="width: 24%;">Axis / legend title</th><th style="width: 110px;">Complex values</th><th style="width: 140px;">Role</th></tr></thead>
      <tbody>${rows}</tbody></table></div>` : '<span class="form-tip">The expectation value has no parameters.</span>'}`;
  box.querySelectorAll('tbody tr').forEach(tr => makeRowDraggable(tr, 'plot'));
  updatePlotRoles();
}

// Values go to the time / gain set; titles and complex treatments are shared
function onPlotParamEdit(el, store) {
  (store ? plotAssignments[store] : plotAssignSet())[el.dataset.label] = el.value;
  savePlotAssignments();
  updatePlotRoles();
}

function onPlotParamsReordered() {
  const labels = plotParams.symbols.map(s => s.latex);
  plotAssignments.order = [...labels, ...plotAssignments.order.filter(l => !labels.includes(l))];
  savePlotAssignments();
  renderPlotParams();
}

// {kind: 'blank' | 'single' | 'discrete' | 'range', n} of an assignment text (as parsed by the backend)
function plotValueKind(text) {
  const s = text.trim();
  if (!s) return { kind: 'blank', n: 0 };
  if (/[~;]/.test(s)) return { kind: 'range', n: 2, ends: s.split(/[~;]/).map(parseComplex) };
  const n = s.split(/[,\s]+/).filter(Boolean).length;
  return { kind: n > 1 ? 'discrete' : 'single', n };
}

// Recognize common phase endpoints locally so a real interval stays one-dimensional.
function parseComplex(text) {
  const s = text.replace(/\s+/g, '');
  const num = '(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?';
  const phase = s.match(new RegExp(`^([+-]?)(?:(${num})\\*?)?pi(?:/(${num}))?$`));
  if (phase) {
    const value = (phase[1] === '-' ? -1 : 1) * (phase[2] ?? 1) * Math.PI / (phase[3] ?? 1);
    return Number.isFinite(value) ? [value, 0] : null;
  }
  let m = s.match(new RegExp(`^([+-]?)(${num})?\\*?[ij]$`));
  if (m) return [0, (m[1] === '-' ? -1 : 1) * (m[2] ? parseFloat(m[2]) : 1)];
  m = s.match(new RegExp(`^([+-]?${num})(?:([+-])(${num})?\\*?[ij])?$`));
  if (!m) return null;
  return [parseFloat(m[1]), m[2] ? (m[2] === '-' ? -1 : 1) * (m[3] ? parseFloat(m[3]) : 1) : 0];
}

// The kind of an input under the complex treatment of its parameter: an abs/arg modulus is a range
// (the circle); 'plane' marks a range over the complex plane (abs/arg, or Re/Im with both parts varying)
function plotTreatedKind(v, comp) {
  if (comp === 'absarg' && v.kind === 'single') return { ...v, kind: 'range' };
  if (v.kind !== 'range') return v;
  const [a, b] = v.ends || [];
  const plane = comp === 'absarg' || (comp === 'reim' && !(a && b && (a[0] === b[0] || a[1] === b[1])));
  return { ...v, plane };
}

// Plot kind ('expr' | '2d' | '3d'), roles and validity of the parameter inputs in table order
function plotInputState() {
  const comps = [...document.querySelectorAll('#plot-params tbody tr')].map(tr => tr.querySelector('.plot-comp')?.value);
  const texts = [...document.querySelectorAll('#plot-params .plot-value')].map(el => el.value);
  return plotRoles(texts, comps, texts.map((_, i) => !!plotParams?.symbols[i]?.angle), plotParams?.limits);
}

// The same for the value texts, complex treatments and angle flags of the parameters, and the
// largest numbers of colors and line styles
function plotRoles(texts, comps, angles, limits) {
  const vals = texts.map((t, i) => plotTreatedKind(plotValueKind(t), comps[i]));
  const angle = i => angles[i];
  const at = k => vals.flatMap((v, i) => (v.kind === k ? [i] : []));
  const rng = at('range'), dis = at('discrete'), blank = at('blank');
  const roles = vals.map(v => (v.kind === 'single' ? 'fixed' : ''));
  const bad = new Set();
  let kind = 'expr';
  if (!rng.length && !dis.length) {
    blank.forEach(i => { roles[i] = 'free'; });
  } else {
    const plane = rng.find(i => vals[i].plane);
    if (plane !== undefined && rng.length === 1 && !dis.length) {
      kind = '3d';
      roles[plane] = `x, y axes (${PARAM_COMPONENTS[comps[plane]]}${comps[plane] === 'absarg' ? ', polar' : ''})`;
    } else if (plane === undefined && rng.length === 2 && !dis.length) {
      kind = '3d';
      const a = rng.find(angle);
      if (a === undefined) {
        roles[rng[0]] = 'x axis';
        roles[rng[1]] = 'y axis';
      } else {
        rng.forEach(i => { roles[i] = i === a ? 'angle (polar)' : 'radius (polar)'; });
      }
    } else if (plane === undefined && rng.length <= 1 && rng.length + dis.length <= 3) {
      kind = '2d';
      [...rng, ...dis].forEach((i, j) => {
        roles[i] = ['x axis', 'color', rng.length ? 'line style' : 'marker'][j];
        const lim = limits[j === 1 ? 'color' : 'style'];
        if (j && vals[i].n > lim) {
          roles[i] += ` (max ${lim})`;
          bad.add(i);
        }
      });
    } else {
      kind = '';
      [...rng, ...dis].forEach(i => { roles[i] = 'too many'; bad.add(i); });
    }
    blank.forEach(i => { roles[i] = 'missing'; bad.add(i); });
  }
  return { kind, roles, bad, ok: !bad.size };
}

function updatePlotRoles() {
  const st = plotInputState();
  document.querySelectorAll('#plot-params .plot-role').forEach((cell, i) => {
    cell.textContent = st.roles[i];
    cell.classList.toggle('plot-role-bad', st.bad.has(i));
  });
  const btn = document.getElementById('plot-run-btn');
  if (btn) btn.disabled = !st.ok;
  document.getElementById('plot-run-wrap')?.classList.toggle('invalid', !st.ok);
  return st;
}

function togglePlotGain() {
  plotUseGain = !plotUseGain;
  const btn = document.getElementById('plot-gain-toggle-btn');
  if (btn) btn.textContent = plotUseGain ? 'Parameters in terms of time' : 'Parameters in terms of gain';
  if (plotSource()) loadPlotParams();
}

function readPlotParams() {
  return [...document.querySelectorAll('#plot-params tbody tr')].map(tr => ({
    key: tr.querySelector('.plot-value').dataset.key,
    value: tr.querySelector('.plot-value').value,
    label: tr.querySelector('.plot-label').value,
    component: tr.querySelector('.plot-comp')?.value || 'auto'
  }));
}

const plotFieldValue = id => (document.getElementById(id)?.value || '').trim();

// Generation details of a plot object
function plotInfo(res, st) {
  const r = plotSource();
  const seed = plotSeed();
  return {
    source: r.sourceInput,
    presets: plotPresetTag(r),
    seed: seed ? wmSeedText(seed, r.ctx.curProcess) : '',
    form: plotUseGain ? 'gain' : 'time',
    latex: plotParams.latex,
    params: readPlotParams().map((p, i) => ({
      ...p, latex: plotParams.symbols[i].latex, role: st.roles[i],
      component: plotParams.symbols[i].real ? '' : PARAM_COMPONENTS[p.component]
    })),
    output: `${COMPONENT_TEXT[res.component]}${res.is_real ? '' : ' of a complex value'}`,
    title: plotFieldValue('plot-title'),
    ytitle: plotFieldValue('plot-ytitle')
  };
}

async function runPlot() {
  try {
    if (!plotParams || plotParams.key !== plotRequestKey()) {
      await loadPlotParams();
      if (!plotParams || !plotInputState().ok) return;
    }
    const st = plotInputState();
    const req = plotRequest({
      params: readPlotParams(),
      component: document.getElementById('plot-component')?.value || 'auto',
      title: plotFieldValue('plot-title'),
      ytitle: plotFieldValue('plot-ytitle')
    });
    const pending = st.kind === 'expr' ? 'Calculating...' : 'Plotting...';
    setPlotTag(pending, 'badge-warning');
    setPlotView('none', `<span class="form-tip">${pending}</span>`);
    const res = await postJson('/api/wave_mixing/plot', req, 'Plot failed');
    if (res.kind === 'expr') {
      showPlotExpr(res);
      return;
    }
    showPlotImage({ spec: res.spec, info: plotInfo(res, st) }, res.format, res.image);
    const kind = res.kind === '3d' ? '3D surface (drag to rotate)' : (res.spec.points ? '2D points' : '2D curves');
    setPlotTag(`${kind} | ${COMPONENT_TEXT[res.component]}${res.is_real ? '' : ' of a complex value'}`
      + ` | ${plotUseGain ? 'gain' : 'time'}`, 'badge-success');
  } catch (err) {
    showOutputError(setPlotView('none'), err.message);
    setPlotTag('Failed', 'badge-gray');
  }
}

// The shown result: `mode` ('none' while there is none, 'expr', 'plot', 'static' for a subplot object,
// 'subplot'), the content `html` of the view, and the plot, expression or SVG of the result
function setPlotView(mode, html, { current = null, expr = null, svg = '' } = {}) {
  plotDisplay = mode;
  plotCurrent = current;
  plotExprResult = expr;
  plotStatic = svg;
  const view = document.getElementById('plot-view');
  view.classList.remove('error');
  if (html !== undefined) view.innerHTML = html;
  document.getElementById('plot-subplot-controls').hidden = mode !== 'subplot';
  updateSectionControls();
  updatePlotFooter();
  return view;
}

function showPlotExpr(res) {
  plotResultGain = plotUseGain;
  plotResultForm = '';
  setPlotView('expr', undefined, { expr: { ...res, sourceInput: plotSource().sourceInput } });
  showPlotExprLatex();
}

// The shown expression: time or gain, in a display form; one form only if not savable
async function showPlotExprLatex() {
  const r = plotExprResult, useGain = plotResultGain, resForm = plotResultForm;
  const view = document.getElementById('plot-view');
  try {
    const latex = r.savable ? await resultLatex(r, useGain, resForm) : r.latex;
    if (r !== plotExprResult || useGain !== plotResultGain || resForm !== plotResultForm) return;  // superseded
    plotResultLatex = latex;
    view.classList.remove('error');
    view.innerHTML = '<div class="plot-expr"></div>';
    const approx = r.numeric && !/^[-+\d.e\s]+$/.test(latex) ? ` \\approx ${r.numeric}` : '';
    renderMath(`\\langle\\cdot\\rangle = ${latex}${approx}`, view.firstChild);
    const form = r.savable ? plotResultGain : plotUseGain;
    setPlotTag(`Expression${r.numeric ? ' | numeric' : ''} | ${form ? 'gain' : 'time'}${formTagText(plotResultForm)}`,
      'badge-success');
  } catch (err) {
    showToast(err.message, 3000);
  }
}

function togglePlotResultGain() {
  plotResultGain = !plotResultGain;
  updatePlotFooter();
  showPlotExprLatex();
}

function togglePlotResultForm(form) {
  plotResultForm = plotResultForm === form ? '' : form;
  updatePlotFooter();
  showPlotExprLatex();
}

const setPlotTag = (text, cls) => setBadge('plot-tag', text, cls);

// Image of a plot specification rendered on the server (without the surface function, not needed)
async function renderPlotSpec(spec, format, rasterize = false) {
  return (await postJson('/api/plot/render', { spec: { ...spec, surface: undefined }, format, rasterize },
    'Rendering failed')).image;
}

function showPlotImage(current, format, image) {
  if (format === 'svg') {
    setPlotView('plot', image, { current });
    return;
  }
  const view = setPlotView('plot', `<img class="plot-rotatable" alt="3D surface" draggable="false" src="data:image/png;base64,${image}">`, { current });
  bindPlotRotation(view.firstChild);
}

// Drag to rotate a 3D surface: each step is rendered again on the server, the latest one pending
let plotRotateBusy = false, plotRotatePending = false;

function bindPlotRotation(img) {
  let start = null;
  img.onpointerdown = e => {
    start = { x: e.clientX, y: e.clientY, elev: 30, azim: -60, ...plotCurrent.spec.view };
    img.setPointerCapture(e.pointerId);
    e.preventDefault();
  };
  img.onpointermove = e => {
    if (!start) return;
    plotCurrent.spec.view = {
      azim: start.azim - (e.clientX - start.x) * 0.5,
      elev: Math.max(-90, Math.min(90, start.elev + (e.clientY - start.y) * 0.5))
    };
    rotatePlot();
  };
  img.onpointerup = img.onpointercancel = () => { start = null; };
}

async function rotatePlot() {
  if (plotRotateBusy) {
    plotRotatePending = true;
    return;
  }
  plotRotateBusy = true;
  try {
    do {
      plotRotatePending = false;
      const cur = plotCurrent;
      const image = await renderPlotSpec(cur.spec, 'png');
      const img = document.querySelector('#plot-view img.plot-rotatable');
      if (cur === plotCurrent && plotDisplay === 'plot' && img) img.src = `data:image/png;base64,${image}`;
    } while (plotRotatePending);
  } catch (err) {
    showToast(err.message, 3000);
  } finally {
    plotRotateBusy = false;
  }
}

// ---------------- Sections of 3D plots ----------------

// Line between two points (Cartesian surface) or through the origin at an angle (polar surface)
function updateSectionControls() {
  const box = document.getElementById('plot-section-controls');
  if (!box) return;
  const spec = plotDisplay === 'plot' && plotCurrent ? plotCurrent.spec : null;
  box.hidden = !(spec && spec.kind === '3d' && spec.surface);
  if (box.hidden) return;
  const polar = spec.surface.polar;
  const [cu, cv] = spec.coords;
  document.getElementById('plot-section-line').hidden = polar;
  document.getElementById('plot-section-polar').hidden = !polar;
  document.getElementById('plot-section-coords').innerHTML = `(${texHtml(cu.label)}, ${texHtml(cv.label)})`;
  document.getElementById('plot-section-angle-name').innerHTML = texHtml(cv.label);
}

async function runPlotSection() {
  const cur = plotCurrent;
  if (!cur || cur.spec.kind !== '3d') return;
  const polar = cur.spec.surface.polar;
  const field = id => plotFieldValue(id);
  try {
    const res = await postJson('/api/plot/section', {
      spec: cur.spec, start: field('plot-section-start'), end: field('plot-section-end'), angle: field('plot-section-angle')
    }, 'Section failed');
    const section = polar ? `${cur.spec.coords[1].label} = ${field('plot-section-angle')}`
      : `(${field('plot-section-start')}) to (${field('plot-section-end')})`;
    showPlotImage({ spec: res.spec, info: { ...(cur.info || {}), section } }, 'svg', res.image);
    setPlotTag(`Section of a 3D surface | ${polar ? 'at an angle' : 'line'}`, 'badge-success');
  } catch (err) {
    showToast(err.message, 4000);
  }
}

// ---------------- Plot objects ----------------

// Result actions, shown once there is a result: those of the assertion result for an expression (the
// time / gain and display forms and saving to the table only with a savable one), else those of a figure
function updatePlotFooter() {
  const footer = document.getElementById('plot-footer');
  if (!footer) return;
  const expr = plotDisplay === 'expr';
  footer.hidden = plotDisplay === 'none';
  document.getElementById('plot-expr-actions').hidden = !expr;
  document.getElementById('plot-figure-actions').hidden = expr;
  if (!expr || !plotExprResult) return;
  const { savable, note } = plotExprResult;
  setFormButtons('plot-result', plotResultForm, plotExprResult);
  const set = (id, text, title) => {
    const btn = document.getElementById(id);
    if (text) btn.textContent = text;
    btn.disabled = !savable;
    btn.title = savable ? title : note;
  };
  set('plot-result-gain-btn', plotResultGain ? 'Display in terms of time' : 'Display in terms of gain', 'Switch between the time and gain forms');
  set('plot-result-sum-btn', '', 'Switch between powers and multiple angles of the functions');
  set('plot-result-exp-btn', '', 'Rewrite the functions as exponentials');
  set('plot-table-btn', 'Save to Table', 'Save the expression to the Tab 3 table as an asserted expression');
}

function savePlotObject() {
  const nameEl = document.getElementById('plot-object-name');
  const name = (nameEl?.value || '').trim() || `Plot ${plotObjects.length + 1}`;
  let obj;
  if (plotDisplay === 'subplot' && plotSubplot.cells.length) {
    const { width, height, rows, cols, gap, title, labels, cells } = plotSubplot;
    obj = { kind: 'subplot', svg: composeSubplotSvg(),
      info: { width, height, rows, cols, gap, title, labels,
        cells: cells.map(c => ({ name: c.name, colspan: c.colspan, rowspan: c.rowspan })) } };
  } else if (plotDisplay === 'plot' && plotCurrent) {
    obj = deepClone(plotCurrent);
  } else {
    showToast('Plot an expression or show the subplot first.', 2500);
    return;
  }
  plotObjects.push({ id: Date.now().toString(36), name, ...obj });
  if (!savePlotStore('qc_plot_objects', plotObjects)) {
    plotObjects.pop();
    return;
  }
  if (nameEl) nameEl.value = '';
  renderPlotObjects();
  showToast(`Saved plot object "${name}".`, 1800);
}

function plotTypeText(o) {
  const s = o.spec;
  if (o.kind === 'subplot') return 'Subplot';
  if (s.kind === '3d') return '3D surface';
  return `${o.info?.combined ? 'Combined ' : ''}2D ${s.points ? 'points' : 'curves'}`;
}

function plotVarsHtml(o) {
  const s = o.spec;
  if (o.kind === 'subplot') return `${o.info?.cells?.length ?? o.n ?? ''} cells`;
  const parts = [`x: ${texHtml(s.xlabel)}`];
  if (s.kind === '3d') parts.push(`y: ${texHtml(s.ylabel)}`);
  (s.legends || []).forEach(l => parts.push(`${l.dim === 'color' ? 'color' : (s.points ? 'marker' : 'line style')}: ${texHtml(l.title)}`));
  return parts.join(', ');
}

function renderPlotObjects() {
  const body = document.getElementById('plotObjectsBody');
  if (!body) return;
  [...plotSelected].forEach(id => { if (!plotObjects.some(o => o.id === id)) plotSelected.delete(id); });
  const btn = document.getElementById('plot-combine-btn');
  if (btn) {
    btn.textContent = `Combine Selected (${plotSelected.size})`;
    btn.disabled = plotSelected.size < 2;
  }
  if (!plotObjects.length) {
    body.innerHTML = '<tr><td colspan="5" class="col-center form-tip">No saved plot objects.</td></tr>';
    return;
  }
  body.innerHTML = plotObjects.map(o => `
    <tr data-id="${o.id}" onclick="onPlotObjectClick(event, '${o.id}')" title="Click for the details">
      <td class="col-center"><input type="checkbox" ${plotSelected.has(o.id) ? 'checked' : ''}
          onchange="selectPlotObject('${o.id}', this.checked)" title="Select for a combined plot"></td>
      <td class="plot-object-name">${escapeHtml(o.name)}</td>
      <td>${plotTypeText(o)}</td>
      <td>${plotVarsHtml(o)}</td>
      <td class="col-center">
        <div class="btn-group plot-actions">
          <button class="btn btn-secondary btn-sm" onclick="showPlotObject('${o.id}')">Show</button>
          <button class="btn btn-secondary btn-sm" onclick="addPlotObjectToSubplot('${o.id}')">Add to subplot</button>
          <button class="btn btn-secondary btn-sm" onclick="renamePlotObject('${o.id}')">Rename</button>
          <button class="btn btn-danger btn-sm" onclick="deletePlotObject('${o.id}')">Delete</button>
        </div>
      </td>
    </tr>`).join('');
}

function selectPlotObject(id, on) {
  if (on) plotSelected.add(id);
  else plotSelected.delete(id);
  renderPlotObjects();
}

function onPlotObjectClick(e, id) {
  if (e.target.closest('button, input, select, a')) return;
  showPlotObjectInfo(id);
}

function renamePlotObject(id) {
  const o = plotObjects.find(x => x.id === id);
  const cell = document.querySelector(`#plotObjectsBody tr[data-id="${id}"] .plot-object-name`);
  if (!o || !cell) return;
  cell.innerHTML = `<input type="text" class="plot-name-input" value="${escapeHtml(o.name)}" spellcheck="false" autocomplete="off">`;
  const input = cell.firstChild;
  let done = false;
  const finish = save => {
    if (done) return;
    done = true;
    if (save && input.value.trim()) {
      o.name = input.value.trim();
      savePlotStore('qc_plot_objects', plotObjects);
    }
    renderPlotObjects();
  };
  input.onkeydown = e => {
    if (e.key === 'Enter') finish(true);
    else if (e.key === 'Escape') finish(false);
  };
  input.onblur = () => finish(true);
  input.focus();
  input.select();
}

async function showPlotObject(id) {
  const o = plotObjects.find(x => x.id === id);
  if (!o) return;
  if (o.kind === 'subplot') {
    setPlotView('static', o.svg, { svg: o.svg });
    setPlotTag(`Subplot object "${o.name}"`, 'badge-gray');
    return;
  }
  try {
    const fmt = o.spec.kind === '3d' ? 'png' : 'svg';
    const image = await renderPlotSpec(o.spec, fmt, true);
    showPlotImage(deepClone({ spec: o.spec, info: o.info }), fmt, image);
    setPlotTag(`Plot object "${o.name}"${fmt === 'png' ? ' (drag to rotate)' : ''}`, 'badge-gray');
  } catch (err) {
    showToast(err.message, 3000);
  }
}

// The SVG of the object (a 3D surface rasterized at its view) becomes a subplot cell
async function addPlotObjectToSubplot(id) {
  const o = plotObjects.find(x => x.id === id);
  if (!o) return;
  try {
    const svg = o.kind === 'subplot' ? o.svg : await renderPlotSpec(o.spec, 'svg', true);
    plotSubplot.cells.push({ name: o.name, svg, colspan: 1, rowspan: 1 });
    if (!saveSubplot(true)) {
      plotSubplot.cells.pop();
      return;
    }
    showSubplot();
  } catch (err) {
    showToast(err.message, 3000);
  }
}

function deletePlotObject(id) {
  plotObjects = plotObjects.filter(x => x.id !== id);
  savePlotStore('qc_plot_objects', plotObjects);
  renderPlotObjects();
}

// ---------------- Details ----------------

function plotSourceInfoHtml(i) {
  const row = (k, v) => (v ? `<dt>${k}</dt><dd>${v}</dd>` : '');
  const params = (i.params || []).map(p => `<tr><td>${katexInline(p.latex)}</td><td><code>${escapeHtml(p.value)}</code></td>
    <td>${escapeHtml(p.role)}</td><td>${texHtml(p.label)}</td><td>${escapeHtml(p.component || '-')}</td></tr>`).join('');
  return `<dl class="plot-info">
      ${row('Main input', `<code>${escapeHtml(i.source)}</code>`)}
      ${row('Presets', escapeHtml(i.presets))}
      ${row('Seeding', escapeHtml(i.seed || 'none'))}
      ${row('Parameters', `in terms of ${i.form}`)}
      ${row('Output', escapeHtml(i.output))}
      ${row('Title', texHtml(i.title))}
      ${row('Y-axis label', texHtml(i.ytitle))}
      ${row('Section', texHtml(i.section))}
    </dl>
    <div class="plot-info-expr">${katexInline(`\\langle\\cdot\\rangle = ${i.latex}`)}</div>
    ${params ? `<table class="custom-table plot-info-table"><thead><tr><th>Parameter</th><th>Value</th><th>Role</th>
      <th>Title</th><th>Complex</th></tr></thead><tbody>${params}</tbody></table>` : ''}`;
}

function plotInfoHtml(o) {
  const i = o.info || {};
  if (o.kind === 'subplot') {
    const cells = (i.cells || []).map((c, k) => `<tr><td class="col-center">${k + 1}</td><td>${escapeHtml(c.name)}</td>
      <td>${c.colspan || 1}</td><td>${c.rowspan || 1}</td></tr>`).join('');
    return `<dl class="plot-info"><dt>Figure</dt><dd>${i.width ?? '-'} × ${i.height || 'auto'} in,
      grid ${i.rows || 'auto'} × ${i.cols || 'auto'}, gap ${i.gap ?? 0} in${i.labels ? ', cell labels' : ''}</dd>
      ${i.title ? `<dt>Title</dt><dd>${texHtml(i.title)}</dd>` : ''}</dl>
      <table class="custom-table plot-info-table"><thead><tr><th>#</th><th>Plot object</th><th>Column span</th>
      <th>Row span</th></tr></thead><tbody>${cells}</tbody></table>`;
  }
  if (i.combined) {
    return `<dl class="plot-info">
        <dt>Plot title</dt><dd>${texHtml(i.title)}</dd>
        <dt>Legend title</dt><dd>${texHtml(i.legend)}</dd>
        <dt>Y axis</dt><dd>${i.dual ? 'dual' : texHtml(o.spec.ylabel)}</dd>
      </dl>${i.combined.map(c => `<h4 class="plot-info-head">${escapeHtml(c.name)}</h4>${plotSourceInfoHtml(c.info || {})}`).join('')}`;
  }
  return plotSourceInfoHtml(i);
}

function showPlotObjectInfo(id) {
  const o = plotObjects.find(x => x.id === id);
  if (!o) return;
  document.getElementById('plotInfoModalTitle').textContent = `${o.name} (${plotTypeText(o)})`;
  document.getElementById('plotInfoBody').innerHTML = plotInfoHtml(o);
  openModal('plotInfoModal');
}

// ---------------- Combined plot ----------------

async function openPlotCombine() {
  const objects = plotObjects.filter(o => plotSelected.has(o.id));
  try {
    const check = await postJson('/api/plot/combine', { specs: objects.map(o => o.spec || { kind: 'subplot' }), check: true }, 'Combination failed');
    plotCombine = { objects, check };
  } catch (err) {
    showToast(err.message, 4000);
    return;
  }
  for (const id of ['plot-combine-title', 'plot-combine-legend', 'plot-combine-ytitle']) document.getElementById(id).value = '';
  document.getElementById('plot-combine-dual').checked = false;
  document.getElementById('plot-combine-dual-group').hidden = !plotCombine.check.dual;
  document.getElementById('plot-combine-error').textContent = '';
  document.getElementById('plot-combine-note').textContent = `${objects.length} plots, told apart by `
    + `${plotCombine.check.dim === 'color' ? 'color' : 'line style / marker'} (at most ${plotCombine.check.limit}); `
    + 'their titles become the legend entries.';
  updatePlotCombineY();
  openModal('plotCombineModal');
}

function updatePlotCombineY() {
  document.getElementById('plot-combine-y-group').hidden = !plotCombine
    || !plotCombine.check.ylabels_differ || isChecked('plot-combine-dual');
}

async function runPlotCombine() {
  const err = document.getElementById('plot-combine-error');
  const title = plotFieldValue('plot-combine-title'), legend = plotFieldValue('plot-combine-legend');
  const dual = isChecked('plot-combine-dual'), ylabel = plotFieldValue('plot-combine-ytitle');
  if (!title || !legend) {
    err.textContent = 'Enter the plot title and the legend title.';
    return;
  }
  if (!document.getElementById('plot-combine-y-group').hidden && !ylabel) {
    err.textContent = 'The y-axis labels differ: enter a common y-axis label.';
    return;
  }
  try {
    const { objects } = plotCombine;
    const res = await postJson('/api/plot/combine', {
      specs: objects.map(o => o.spec || { kind: 'subplot' }), title, legend_title: legend, dual_y: dual, ylabel
    }, 'Combination failed');
    closeModal('plotCombineModal');
    showPlotImage({
      spec: res.spec,
      info: { combined: objects.map(o => ({ name: o.name, info: o.info })), title, legend, dual, ylabel }
    }, 'svg', res.image);
    setPlotTag(`Combined plot | ${objects.length} plots${dual ? ' | dual y axis' : ''}`, 'badge-success');
  } catch (e) {
    err.textContent = e.message;
  }
}

// ---------------- Subplot ----------------

// Cells placed row by row on a grid of `cols` columns, each spanning colspan x rowspan cells
function subplotLayout(sp) {
  const n = sp.cells.length;
  const cols = Math.max(1, sp.cols || Math.ceil(Math.sqrt(n)));
  const taken = new Set();
  const free = (r, c, rs, cs) => {
    for (let i = r; i < r + rs; i++) for (let j = c; j < c + cs; j++) if (taken.has(`${i},${j}`)) return false;
    return true;
  };
  const places = sp.cells.map(cell => {
    const cs = Math.min(Math.max(1, cell.colspan || 1), cols), rs = Math.max(1, cell.rowspan || 1);
    let pos = 0, r, c;
    for (;; pos++) {
      r = Math.floor(pos / cols);
      c = pos % cols;
      if (c + cs <= cols && free(r, c, rs, cs)) break;
    }
    for (let i = r; i < r + rs; i++) for (let j = c; j < c + cs; j++) taken.add(`${i},${j}`);
    return { r, c, rs, cs, cell };
  });
  const rows = Math.max(sp.rows || 0, ...places.map(p => p.r + p.rs), 1);
  return { cols, rows, places };
}

// {w, h, vb, inner} of an SVG text, parsed once
const svgPartsCache = new Map();

function svgParts(svg) {
  let parts = svgPartsCache.get(svg);
  if (!parts) {
    const root = new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement;
    const w = parseFloat(root.getAttribute('width')), h = parseFloat(root.getAttribute('height'));
    const ser = new XMLSerializer();
    parts = { w, h, vb: root.getAttribute('viewBox') || `0 0 ${w} ${h}`,
      inner: [...root.childNodes].map(nd => ser.serializeToString(nd)).join('') };
    svgPartsCache.set(svg, parts);
  }
  return parts;
}

// The SVG of a cell as a nested <svg> fitted into the box (x, y, w, h)
function nestSvg(svg, x, y, w, h) {
  const { vb, inner } = svgParts(svg);
  return `<svg x="${x}" y="${y}" width="${w}" height="${h}" viewBox="${vb}" preserveAspectRatio="xMidYMid meet">${inner}</svg>`;
}

const cellLabel = i => (i < 26 ? `(${String.fromCharCode(97 + i)})` : `(${i + 1})`);

// Cells of (cw x ch) pt separated by `gap`, below the title (rendered on the server), each row with a band of
// height L above it for the cell labels; sizes in inches, 72 pt each
function composeSubplotSvg(sp = plotSubplot) {
  if (!sp.cells.length) return '';
  const used = new Set([sp.titleSvg, ...sp.cells.map(c => c.svg)]);
  for (const k of svgPartsCache.keys()) if (!used.has(k)) svgPartsCache.delete(k);
  const { cols, rows, places } = subplotLayout(sp);
  const W = sp.width * 72, gap = (sp.gap || 0) * 72, L = sp.labels ? 16 : 0;
  let title = sp.title && sp.titleSvg ? svgParts(sp.titleSvg) : null;
  if (title && title.w > W) title = { w: W, h: title.h * W / title.w };  // a long title is scaled down
  const T = title ? title.h + gap : 0;
  const cw = Math.max(W - gap * (cols - 1), cols) / cols;
  const GH = sp.height ? Math.max(sp.height * 72 - T, rows * (L + 1)) : (cw * 0.75 + L) * rows + gap * (rows - 1);
  const ch = Math.max(GH - gap * (rows - 1) - L * rows, rows) / rows;
  const parts = places.map((p, i) => {
    const x = p.c * (cw + gap), y = T + p.r * (ch + gap + L) + L;
    const label = L ? `<text x="${x + 2}" y="${y - 4}" font-family="DejaVu Sans, Arial, sans-serif" `
      + `font-size="12">${cellLabel(i)}</text>` : '';
    return nestSvg(p.cell.svg, x, y, p.cs * cw + (p.cs - 1) * gap, p.rs * ch + (p.rs - 1) * (gap + L)) + label;
  });
  if (title) parts.unshift(nestSvg(sp.titleSvg, (W - title.w) / 2, 0, title.w, title.h));
  const H = T + GH;
  return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" `
    + `width="${W}pt" height="${H}pt" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/>${parts.join('')}</svg>`;
}

function showSubplot() {
  const view = setPlotView('subplot');
  for (const k of ['width', 'height', 'rows', 'cols', 'gap', 'title']) {
    const el = document.getElementById(`subplot-${k}`);
    if (el && el !== document.activeElement) el.value = plotSubplot[k];
  }
  document.getElementById('subplot-labels').checked = !!plotSubplot.labels;
  renderSubplotCells();
  if (!plotSubplot.cells.length) {
    view.innerHTML = '<span class="form-tip">The subplot is empty: add saved plot objects to it.</span>';
    setPlotTag('Subplot (empty)', 'badge-gray');
    return;
  }
  const { cols, rows } = subplotLayout(plotSubplot);
  view.innerHTML = composeSubplotSvg();
  setPlotTag(`Subplot | ${plotSubplot.cells.length} cells on ${rows} × ${cols}`, 'badge-success');
}

function renderSubplotCells() {
  const body = document.getElementById('subplotCellsBody');
  if (!body) return;
  const n = plotSubplot.cells.length;
  body.innerHTML = plotSubplot.cells.map((c, i) => `
    <tr>
      <td class="col-center">${i + 1}</td>
      <td>${escapeHtml(c.name)}</td>
      <td><input type="number" min="1" step="1" value="${c.colspan || 1}" onchange="setSubplotCell(${i}, 'colspan', this.value)"></td>
      <td><input type="number" min="1" step="1" value="${c.rowspan || 1}" onchange="setSubplotCell(${i}, 'rowspan', this.value)"></td>
      <td class="col-center">
        <div class="btn-group plot-actions">
          <button class="btn btn-secondary btn-sm" ${i ? '' : 'disabled'} onclick="moveSubplotCell(${i}, -1)">↑</button>
          <button class="btn btn-secondary btn-sm" ${i < n - 1 ? '' : 'disabled'} onclick="moveSubplotCell(${i}, 1)">↓</button>
          <button class="btn btn-danger btn-sm" onclick="removeSubplotCell(${i})">✕</button>
        </div>
      </td>
    </tr>`).join('');
}

function updateSubplot(cells = false) {
  saveSubplot(cells);
  showSubplot();
}

function onSubplotSizeChange() {
  for (const k of ['width', 'height', 'rows', 'cols', 'gap']) {
    const v = parseFloat(document.getElementById(`subplot-${k}`)?.value);
    if (!isNaN(v) && v >= 0) plotSubplot[k] = k === 'width' ? Math.max(v, 1) : ['rows', 'cols'].includes(k) ? Math.round(v) : v;
  }
  plotSubplot.labels = document.getElementById('subplot-labels').checked;
  updateSubplot();
}

async function onSubplotTitleChange() {
  const title = plotFieldValue('subplot-title');
  try {
    plotSubplot.titleSvg = title ? (await postJson('/api/plot/title', { text: title }, 'Title rendering failed')).image : '';
    plotSubplot.title = title;
  } catch (err) {
    showToast(err.message, 3000);
  }
  updateSubplot();
}

function setSubplotCell(i, key, value) {
  const v = parseInt(value);
  if (!isNaN(v) && v >= 1) plotSubplot.cells[i][key] = v;
  updateSubplot(true);
}

function moveSubplotCell(i, d) {
  const cells = plotSubplot.cells;
  [cells[i], cells[i + d]] = [cells[i + d], cells[i]];
  updateSubplot(true);
}

function removeSubplotCell(i) {
  plotSubplot.cells.splice(i, 1);
  updateSubplot(true);
}

function clearSubplot() {
  plotSubplot.cells = [];
  updateSubplot(true);
}

async function downloadPlotSvg() {
  try {
    let svg = '';
    if (plotDisplay === 'subplot') svg = composeSubplotSvg();
    else if (plotDisplay === 'static') svg = plotStatic;
    else if (plotDisplay === 'plot' && plotCurrent) {
      const shown = document.querySelector('#plot-view > svg');
      svg = plotCurrent.spec.kind === '3d' || !shown ? await renderPlotSpec(plotCurrent.spec, 'svg', true)
        : new XMLSerializer().serializeToString(shown);
    }
    if (!svg) {
      showToast('Nothing to download yet.', 2000);
      return;
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
    a.download = plotDisplay === 'plot' ? 'plot.svg' : 'subplot.svg';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (err) {
    showToast(err.message, 3000);
  }
}

// a change of the seeding option while the plot subtab is open reloads the parameters
document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('assert-seed-row')?.addEventListener('change', () => {
    if (document.getElementById('wm-sub-plot')?.classList.contains('active') && plotSource()) loadPlotParams();
  }, true);
});
