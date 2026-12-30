// ====================================================
// tab3_wm/general.js - Tab 3 presets, cascaded system, input checks and the main calculation
// ====================================================

function wmMismatchLabel(curProcess, isMismatch) {
  if (isMismatch) return 'Arbitrary Phase Mismatch';
  return curProcess === 'fwm' ? 'SPM Compensated (Δk = 2χN₀)' : 'Phase Matched (Δk = 0)';
}

function onWmProcessChange() {
  const curProcess = getWmProcess();
  const mismatchSelect = document.getElementById('wm-mismatch');
  if (mismatchSelect) {
    const optFalse = mismatchSelect.querySelector('option[value="false"]');
    const optTrue = mismatchSelect.querySelector('option[value="true"]');
    if (optFalse) optFalse.textContent = wmMismatchLabel(curProcess, false);
    if (optTrue) optTrue.textContent = wmMismatchLabel(curProcess, true);
  }
  onWmPresetChange();
}

function onWmPresetChange() {
  // the degeneracy select of single-mode processing only exists for down-conversion
  const degSelect = document.getElementById('wm-sm-degeneracy');
  if (degSelect) degSelect.hidden = getWmProcess() !== 'twm_dc';
  renderWorkspaceTable('tab3');
  if (activeEditItem && activeWorkspace === 'tab3') {
    const isOpen = id => document.getElementById(id)?.classList.contains('active');
    const symBody = document.getElementById('sym-details-body');
    const opBody = document.getElementById('op-details-body');
    const renBody = document.getElementById('rename-details-body');
    if (activeEditItem.type === 'symbol' && symBody && isOpen('symbolModal')) {
      renderItemDetailsTable(activeEditItem, symBody, activeWorkspace);
    } else if ((activeEditItem.type === 'operator' || activeEditItem.type === 'evolved_op') && opBody && isOpen('operatorModal')) {
      renderItemDetailsTable(activeEditItem, opBody, activeWorkspace);
    } else if (renBody && isOpen('renameModal')) {
      renderItemDetailsTable(activeEditItem, renBody, activeWorkspace);
    }
  }
  updateWmModeTag();
  updateAssertLabels();
}

function updateWmModeTag() {
  const tag = document.getElementById('wm-mode-tag');
  if (!tag) return;
  const curProcess = getWmProcess();
  const procText = { twm_fc: 'Frequency Conversion / State Transfer', fwm: 'Four-Wave Mixing' }[curProcess] || 'Down-conversion';
  const mismatchText = wmMismatchLabel(curProcess, getWmMismatch());
  setFormButtons('wm', wmForm, cachedWmResult);
  const gainText = (wmUseGain ? 'gain (g)' : 'time (t)') + formTagText(wmForm);
  const cascadeSym = getWmCascadeSymbol();
  let cascadeText = '';
  if (cascadeSym !== null) {
    const phases = getWmCascadePhases();
    const phaseText = phases.some(ph => ph !== '0') ? `, φ = (${phases.join(', ')})` : '';
    cascadeText = ` | cascaded (+${cascadeSym || '?'}${phaseText})`;
  }
  tag.textContent = `${procText} | ${mismatchText} | order=${getWmOrderValue()} | ${gainText} | ${wmModeText()}${cascadeText}`;
}

// ----------------------------------------------------
// Cascaded system: evolve the result for a further time
// ----------------------------------------------------
// Trimmed cascade time if the cascaded system is enabled, else null
function getWmCascadeSymbol() {
  const chk = document.getElementById('wm-cascade');
  if (!chk || !chk.checked) return null;
  // An empty box falls back to the preset time identifier.
  return (document.getElementById('wm-cascade-symbol')?.value || '').trim() || presetName('t') || 't';
}

// The cascade time box is always editable; it only takes effect while the checkbox is ticked
function onWmCascadeToggle(focus = true) {
  const input = document.getElementById('wm-cascade-symbol');
  if (input) {
    input.classList.remove('invalid');
    if (focus && isChecked('wm-cascade')) input.focus();
  }
  updateWmModeTag();
}

// Input handler of the cascade time / phase boxes (el: the edited box, default the time box)
function onWmCascadeSymbolInput(el) {
  (el || document.getElementById('wm-cascade-symbol'))?.classList.remove('invalid');
  updateWmModeTag();
}

// Trimmed phases (phi_0, phi_1, phi_2) of the cascaded system; empty boxes fall back to '0'
function getWmCascadePhases() {
  return [0, 1, 2].map(k => (document.getElementById(`wm-cascade-phi-${k}`)?.value || '').trim() || '0');
}

// The cascaded system { name, phases: [{ text }] } if enabled, else undefined; the backend
// validates the time and the phases
function readWmCascade() {
  const name = getWmCascadeSymbol();
  if (name === null) return undefined;
  return { name, phases: getWmCascadePhases().map(text => ({ text })) };
}

// Creates the symbols of the cascaded system missing from the table (name = display text): a
// nonnegative commutative symbol for the cascade time, real commutative symbols for the phases that
// the backend accepts as new identifiers (the others are numbers, or left for the backend to report);
// a name displayed as an existing symbol becomes another identifier of it
async function ensureCascadeSymbol(cascade) {
  if (!cascade) return;
  const specs = [];
  const seen = new Set(wmTableItems.map(x => x.name));
  const add = (name, nonnegative, notes) => {
    if (seen.has(name)) return;
    seen.add(name);
    specs.push({ name, displayName: name, isReal: !nonnegative, isInteger: false, isNonnegative: nonnegative,
                 isPositive: false, order: '0', notes });
  };
  if (cascade.name !== (presetName('t') || 't')) add(cascade.name, true, 'Further evolution time of the cascaded system');
  cascade.phases.forEach((ph, k) => add(ph.text, false, `Phase of a_${k} in the cascaded system`));
  if (!specs.length) return;
  const { rows } = await newObjectRows('tab3', specs, true);
  const created = [];
  for (const { row, alias } of rows) {
    if (wmTableItems.some(x => x.name === row.name)) continue;
    wmTableItems.push(row);
    created.push(alias ? `'${row.name}' (another identifier of '${alias.name || alias.preset}')`
      : `${row.isNonnegative ? 'nonnegative' : 'real'} '${row.name}'`);
  }
  if (!created.length) return;
  saveWmTableItemsToStorage();
  renderWorkspaceTable('tab3');
  showToast(`Created commutative symbol${created.length > 1 ? 's' : ''} ${created.join(', ')} for the cascaded system.`);
}


// ----------------------------------------------------
// TAB 3: Wave Mixing (WM) Operator Evolution
// ----------------------------------------------------
let wmUseGain = false;
let wmForm = '';  // display form of the result: '' (as calculated) | 'sum' (product-to-sum)

// LaTeX of a cached time/gain result in the requested representation
function pickResultLatex(result, useGain) {
  return useGain ? (result.latex_g || result.latex) : (result.latex_t || result.latex);
}

// LaTeX of a result in the time or gain form and in a display form ('' as calculated, 'sum'
// product-to-sum, 'exp' exponentials), fetched once from the backend by the result id
async function resultLatex(r, useGain, form) {
  if (!form) return pickResultLatex(r, useGain);
  const key = `latex_${useGain ? 'g' : 't'}_${form}`;
  if (!r[key]) {
    r[key] = (await postJson('/api/wave_mixing/form', { result_id: r.result_id, form, use_gain: useGain }, 'Conversion failed')).latex;
  }
  return r[key];
}

const formTagText = form => ({ sum: ', product-to-sum', exp: ', exponentials' }[form] || '');

// Labels of the display-form buttons (`<prefix>-sum-btn`, and `<prefix>-exp-btn` if present), named
// after the functions of the shown result, else of the selected process
function setFormButtons(prefix, form, result) {
  const funcs = ((result && result.process) || getWmProcess()) === 'twm_fc' ? 'trigonometric' : 'hyperbolic';
  const sum = document.getElementById(`${prefix}-sum-btn`);
  if (sum) sum.textContent = `${form === 'sum' ? 'Expand multiples' : 'Product-to-sum'} in ${funcs} functions`;
  const exp = document.getElementById(`${prefix}-exp-btn`);
  if (exp) exp.textContent = form === 'exp' ? 'Display without exponentials' : 'Display in exponentials';
}

function setGainToggleLabel(btnId, useGain) {
  const btn = document.getElementById(btnId);
  if (btn) btn.textContent = useGain ? 'Display in terms of time' : 'Display in terms of gain';
}

function toggleWmGainDisplay() {
  wmUseGain = !wmUseGain;
  setGainToggleLabel('wm-gain-toggle-btn', wmUseGain);
  onWmPresetChange();
  if (cachedWmResult) showWmResult();
}

function toggleWmSumDisplay() {
  wmForm = wmForm ? '' : 'sum';
  updateWmModeTag();
  if (cachedWmResult) showWmResult();
}

async function showWmResult() {
  const output = document.getElementById('wm-output');
  const r = cachedWmResult, useGain = wmUseGain, form = wmForm;
  try {
    const latex = await resultLatex(r, useGain, form);
    if (r !== cachedWmResult || useGain !== wmUseGain || form !== wmForm) return;  // superseded
    currentWmLatex = latex;
    showOutputLatex(output, latex);
  } catch (err) {
    showOutputError(output, err.message);
  }
}

let conditionWarningDefaults = null;

// Warning of conflicts [{name, reason}]; optional `intro` / `title` replace the modal's default lead
// sentence and title. Resolves whether to continue
function confirmConditionWarning(conflictList, currentPresetSummary, warningDesc, intro = null, title = null) {
  const introEl = document.getElementById('warn-condition-intro');
  const titleEl = document.getElementById('warn-condition-title');
  if (!conditionWarningDefaults) {
    conditionWarningDefaults = { intro: introEl?.innerHTML, title: titleEl?.textContent };
  }
  if (introEl) {
    if (intro) introEl.textContent = intro;
    else introEl.innerHTML = conditionWarningDefaults.intro;
  }
  if (titleEl) titleEl.textContent = title || conditionWarningDefaults.title;
  const curEl = document.getElementById('warn-current-condition');
  const listEl = document.getElementById('warn-condition-list');
  const descEl = document.getElementById('warn-condition-desc');

  if (curEl) curEl.textContent = currentPresetSummary;
  if (descEl && warningDesc) descEl.textContent = warningDesc;
  if (listEl) {
    listEl.innerHTML = conflictList.map(itemInfo =>
      `<div style="margin-bottom: 0.35rem; color: #991b1b;">` +
      `&bull; <strong>${escapeHtml(itemInfo.name)}</strong>: ${escapeHtml(itemInfo.reason)}` +
      `</div>`
    ).join('');
  }
  return awaitModal('conditionWarningModal');
}

// Warning of saved expressions (or FWM evolved operators) below the order their terms need
// ([{name, kind, order, required_order}] of the backend check). Resolves whether to continue
function confirmOrderWarning(items, targetOrder) {
  document.getElementById('warn-target-order').textContent = targetOrder;
  document.getElementById('warn-var-list').innerHTML = items.map(item => {
    const status = item.kind === 'evolved_op' ? ' (FWM evolved operator): capped at' : ': recorded at';
    return (
      `<div style="margin-bottom: 0.35rem; color: #92400e;">` +
      `&bull; <strong>${escapeHtml(item.name)}</strong>${status} <strong>Order ${item.order}</strong> ` +
      `(effective requirement in term is <strong>Order ${item.required_order}</strong>, overall target is <strong>Order ${targetOrder}</strong>)` +
      `</div>`
    );
  }).join('');
  return awaitModal('orderWarningModal');
}

// ----------------------------------------------------
// Shared Tab 3 calculation flow (evolution & assertions)
// ----------------------------------------------------

// Read and cache the Tab 3 expression input; returns null (with an error shown) if empty
function readWmSourceInput(output) {
  const input = document.getElementById('wm-input').value.trim();
  output.classList.remove('error');
  if (!input) {
    showOutputError(output, 'Please enter a wave-mixing expression to calculate!');
    return null;
  }
  localStorage.setItem('qc_tab3_source_input', input);
  return input;
}

// Snapshot the current calculation presets; returns null (with an error shown) if the order is invalid
function readWmPresets(output) {
  const orderVal = parseInt(document.getElementById('wm-order').value);
  if (isNaN(orderVal)) {
    showOutputError(output, 'Please enter a valid retained order (integer)!');
    return null;
  }
  return {
    curProcess: getWmProcess(), isMismatch: getWmMismatch(), orderVal,
    isSingleMode: getWmSingleMode(), isDegenerate: getWmDegenerate()
  };
}

// Ask the user to confirm the backend checks: preset-condition conflicts and mixed assertions of
// referenced saved expressions, and insufficient accuracy orders. Returns false if the user cancelled.
async function confirmWmWarnings(input, ctx, output) {
  let checks;
  try {
    checks = await postJson('/api/wave_mixing/check', buildWmRequest(input, ctx, false), 'Condition check failed');
  } catch (err) {
    showOutputError(output, err.message);
    return false;
  }
  const procLabel = PROCESS_LABELS[ctx.curProcess] || ctx.curProcess;
  const degText = ctx.isSingleMode && ctx.curProcess === 'twm_dc' ? `, degenerate=${ctx.isDegenerate ? 'True' : 'False'}` : '';
  const presetSummary = `process=${procLabel}, single_mode=${ctx.isSingleMode ? 'True' : 'False'}${degText}`;
  const warnings = [
    ['condition', checks.condition_conflicts, list => confirmConditionWarning(list, presetSummary,
      'Referenced variable(s) were created under presets mathematically incompatible with current calculation settings. Continuing may yield inconsistent results.')],
    ['assertion', checks.assertion_conflicts.map(e => ({ name: e.name, reason: assertionMixReason(e) })), list => confirmConditionWarning(list, '',
      'An asserted expression is an expectation value under its own input states. Combining it with operators or expressions under other (or no) assertions may yield inconsistent results.',
      'The input combines asserted expression(s) with content under different (or no) assertions:',
      'Assertion Inconsistency Warning')],
    ['order', checks.insufficient_orders, list => confirmOrderWarning(list, ctx.orderVal)]
  ];
  for (const [kind, list, confirmFn] of warnings) {
    if (list.length && exampleRequestSignal) throw new Error(`Example stopped due to a ${kind} conflict. Check the preset variables.`);
    if (list.length && !(await confirmFn(list))) {
      showOutputNote(output, `Calculation cancelled due to ${kind} inconsistency.`);
      return false;
    }
  }
  return true;
}

// Reads the input, the presets and the cascaded system (ctx.cascade) and confirms the warnings;
// returns { input, ctx }, or null with the reason shown
async function prepareWmRun(output) {
  const input = readWmSourceInput(output);
  const ctx = input && readWmPresets(output);
  if (!ctx) return null;
  ctx.cascade = readWmCascade();
  if (!(await confirmWmWarnings(input, ctx, output))) return null;
  await ensureCascadeSymbol(ctx.cascade);
  return { input, ctx };
}

// Cascaded stage {symbol, phases} of the backend, or null
function cascadeConfig(cascade) {
  return cascade ? { symbol: cascade.name, phases: cascade.phases.map(ph => ph.text) } : null;
}

function buildWmRequest(input, ctx, useGain, extra = {}) {
  const { symbols, operators, namedExprs } = extractWorkspaceDefinitions('tab3');
  const cascade = cascadeConfig(ctx.cascade);
  return {
    text: input,
    process: ctx.curProcess,
    mismatch: ctx.isMismatch,
    order: ctx.orderVal,
    use_gain: useGain,
    single_mode: ctx.isSingleMode,
    degenerate: ctx.isDegenerate,
    symbols,
    operators,
    named_expressions: namedExprs,
    ...(cascade ? { cascade_symbol: cascade.symbol, cascade_phases: cascade.phases } : {}),
    ...extra
  };
}

// The result order follows the product rule (sum of the leading orders + the smallest relative
// accuracy of the factors), so referenced variables of insufficient order lower it below the preset
// Lowered-order notice and backend warnings (shown longer)
function notifyLoweredOrder(ctx, resOrder, warnings = []) {
  const msgs = [];
  if (isOrder(resOrder) && orderValue(resOrder) < ctx.orderVal) {
    msgs.push(`Result accurate up to order ${resOrder} (below the preset order ${ctx.orderVal}).`);
  }
  msgs.push(...(warnings || []));
  if (msgs.length) showToast(msgs.join('\n'), warnings && warnings.length ? 8000 : 2200);
}

// Lazily record a longer TWM solver solution length (drives the evolved-operator accuracy in the table)
function updateCachedSolLen(ctx, solLen) {
  if (ctx.curProcess === 'fwm' || typeof solLen !== 'number') return;
  const solverKey = `${ctx.curProcess}_${ctx.isMismatch}`;
  if (solLen > (cachedSolverSolLens[solverKey] || 1)) {
    cachedSolverSolLens[solverKey] = solLen;
    localStorage.setItem('qc_wm_solver_sol_lens', JSON.stringify(cachedSolverSolLens));
    renderWorkspaceTable('tab3');
  }
}

async function runWm() {
  const output = document.getElementById('wm-output');
  onWmPresetChange();
  const run = await prepareWmRun(output);
  if (!run) return;
  const { input, ctx } = run;
  showOutputNote(output, 'Calculating wave-mixing evolution...');

  try {
    const data = await postJson('/api/wave_mixing', buildWmRequest(input, ctx, wmUseGain), 'Wave-mixing calculation failed');
    cachedWmResult = data;
    data.sourceInput = input;
    data.ctx = { ...ctx };  // replayed by Plot Output

    updateCachedSolLen(ctx, data.sol_len);
    notifyLoweredOrder(ctx, data.order, data.warnings);
    await showWmResult();
    updateWmModeTag();
  } catch (err) {
    showOutputError(output, err.message);
  }
}

function switchWmSubTab(subTabId) {
  document.querySelectorAll('.subtab-btn').forEach(btn => btn.classList.remove('active'));
  document.querySelectorAll('.subtab-panel').forEach(panel => panel.classList.remove('active'));

  const target = document.getElementById(subTabId);
  if (target) target.classList.add('active');

  const btnId = { 'wm-sub-defined': 'subtab-btn-defined', 'wm-sub-assertions': 'subtab-btn-assertions',
                  'wm-sub-plot': 'subtab-btn-plot' }[subTabId];
  const btn = btnId && document.getElementById(btnId);
  if (btn) btn.classList.add('active');
  sessionStorage.setItem('qc_wm_subtab', subTabId);
  const pending = onPlotSubTab(subTabId);
  if (subTabId === 'wm-sub-assertions') updateAssertLabels();
  return pending;
}
