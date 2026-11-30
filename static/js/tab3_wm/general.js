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
  renderWmTable();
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
  const gainText = wmUseGain ? 'gain (g)' : 'time (t)';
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
// Preset objects of the Tab 3 expression input (besides RESERVED_NAMES); only the time 't'
// may be reused as the further evolution time
const WM_PRESET_NAMES = new Set([
  't', 'g', 'nlc', 'pm', 'n_m', 'diff', 'Derivative',
  'a_0', 'a_1', 'a_2', 'a_p', 'a_s', 'a_i', 'A', 'N_t'
]);

// Trimmed cascade time if the cascaded system is enabled, else null
function getWmCascadeSymbol() {
  const chk = document.getElementById('wm-cascade');
  if (!chk || !chk.checked) return null;
  // An empty box falls back to the default 't' (shown as placeholder)
  return (document.getElementById('wm-cascade-symbol')?.value || '').trim() || 't';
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

// A user symbol is real if any of its (real-implying) assumptions is set
function isRealSymbolItem(item) {
  return !!(item.isReal || item.isInteger || item.isNonnegative || item.isPositive);
}

// A name of the cascaded system: { item } (a custom commutative symbol, or undefined for a new
// name), or { error } if it is taken by another table item or a preset object
function cascadeNameCheck(name, label, hint = '') {
  const item = wmTableItems.find(x => x.name === name);
  if (item && (item.type !== 'symbol' || isBuiltinSymbol(item))) {
    const kind = isBuiltinSymbol(item) ? 'built-in parameter' : (ITEM_TYPE_LABELS[item.type] || item.type);
    return { error: `${label}: '${name}' conflicts with the ${kind} '${name}'.${hint}` };
  }
  if (!item && WM_PRESET_NAMES.has(name)) return { error: `${label}: '${name}' conflicts with a preset object.${hint}` };
  return { item };
}

// Validates a phase of the cascaded system: a real numeric expression (digits, operators and pi),
// a real custom commutative symbol, or a new identifier (created as a real symbol).
// Returns { error, isNew }.
function validateCascadePhase(text, k) {
  const label = `Cascaded system: phase φ_${k}`;
  if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(text) && text !== 'pi') {
    const check = validateVariableName(text);
    if (!check.valid) return { error: `${label}: ${check.error}` };
    const { error, item } = cascadeNameCheck(text, label);
    if (error) return { error };
    if (item && !isRealSymbolItem(item)) {
      return { error: `${label}: symbol '${text}' must be real (set it as real, integer, nonnegative or positive).` };
    }
    return { error: '', isNew: !item };
  }
  if (/^[0-9.+\-*/()\s]*$/.test(text.replace(/\bpi\b/g, ''))) return { error: '', isNew: false };
  return { error: `${label}: '${text}' must be a real number (e.g. pi/2) or a real symbol.` };
}

// Validates the cascade time: 't', a custom commutative symbol, or a new identifier.
// Returns { error, isNew }.
function validateCascadeSymbol(name) {
  if (!name) return { error: 'Please enter the further evolution time of the cascaded system (e.g. t_c).' };
  if (name === 't') return { error: '', isNew: false };
  const check = validateVariableName(name);
  if (!check.valid) return { error: `Cascaded system: ${check.error}` };
  const { error, item } = cascadeNameCheck(name, 'Cascaded system', " Use 't', a custom commutative symbol, or a new name.");
  return error ? { error } : { error: '', isNew: !item };
}

// Reads and validates the cascaded system; returns undefined if it is disabled,
// null (with an error shown) if invalid, or { name, isNew, phases: [{ text, isNew }] }
function readWmCascade(output) {
  const name = getWmCascadeSymbol();
  if (name === null) return undefined;
  const { error, isNew } = validateCascadeSymbol(name);
  if (error) {
    document.getElementById('wm-cascade-symbol')?.classList.add('invalid');
    showOutputError(output, error);
    return null;
  }
  const phases = [];
  for (const [k, text] of getWmCascadePhases().entries()) {
    const res = validateCascadePhase(text, k);
    if (res.error) {
      document.getElementById(`wm-cascade-phi-${k}`)?.classList.add('invalid');
      showOutputError(output, res.error);
      return null;
    }
    phases.push({ text, isNew: res.isNew });
  }
  return { name, isNew, phases };
}

// Creates the new symbols of the cascaded system (name = display text): a nonnegative
// commutative symbol for a new cascade time and real commutative symbols for new phases
function ensureCascadeSymbol(cascade) {
  if (!cascade) return;
  const created = [];
  const add = (name, nonnegative, notes) => {
    if (wmTableItems.some(x => x.name === name)) return;
    wmTableItems.push({
      id: `${Date.now()}_${created.length}`,
      type: 'symbol',
      name,
      displayName: name,
      isReal: !nonnegative,
      isInteger: false,
      isNonnegative: nonnegative,
      isPositive: false,
      order: '0',
      notes
    });
    created.push(`${nonnegative ? 'nonnegative' : 'real'} '${name}'`);
  };
  if (cascade.isNew) add(cascade.name, true, 'Further evolution time of the cascaded system');
  cascade.phases.forEach((ph, k) => {
    if (ph.isNew) add(ph.text, false, `Phase of a_${k} in the cascaded system`);
  });
  if (!created.length) return;
  saveWmTableItemsToStorage();
  renderWmTable();
  showToast(`Created commutative symbol${created.length > 1 ? 's' : ''} ${created.join(', ')} for the cascaded system.`);
}


// ----------------------------------------------------
// TAB 3: Wave Mixing (WM) Operator Evolution
// ----------------------------------------------------
let wmUseGain = false;

// LaTeX of a cached time/gain result in the requested representation
function pickResultLatex(result, useGain) {
  return useGain ? (result.latex_g || result.latex) : (result.latex_t || result.latex);
}

// LaTeX of a result in the time or gain form, optionally with exponentials (fetched once from the
// backend workspace holding the result)
async function resultLatex(r, useGain, useExp, workspace) {
  if (!useExp) return pickResultLatex(r, useGain);
  const key = useGain ? 'latex_g_exp' : 'latex_t_exp';
  if (!r[key]) {
    r[key] = (await postJson('/api/wave_mixing/assert/exp', { use_gain: useGain, workspace }, 'Exponential form failed')).latex;
  }
  return r[key];
}

function showOutputLatex(output, latex) {
  output.innerHTML = '';
  output.classList.remove('error');
  renderMath(latex, output);
}

function showOutputError(output, msg) {
  output.classList.add('error');
  output.textContent = msg;
}

function showOutputNote(output, text) {
  output.classList.remove('error');
  output.innerHTML = `<span style="color: var(--text-secondary);">${escapeHtml(text)}</span>`;
}

function setGainToggleLabel(btnId, useGain) {
  const btn = document.getElementById(btnId);
  if (btn) btn.textContent = useGain ? 'Display in terms of time' : 'Display in terms of gain';
}

function toggleWmGainDisplay() {
  wmUseGain = !wmUseGain;
  setGainToggleLabel('wm-gain-toggle-btn', wmUseGain);
  onWmPresetChange();
  if (cachedWmResult) {
    currentWmLatex = pickResultLatex(cachedWmResult, wmUseGain);
    showOutputLatex(document.getElementById('wm-output'), currentWmLatex);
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
  ctx.cascade = readWmCascade(output);
  if (ctx.cascade === null || !(await confirmWmWarnings(input, ctx, output))) return null;
  ensureCascadeSymbol(ctx.cascade);
  return { input, ctx };
}

// Cascaded stage {symbol, phases} of the backend, or null
function cascadeConfig(cascade) {
  return cascade ? { symbol: cascade.name, phases: cascade.phases.map(ph => ph.text) } : null;
}

function buildWmRequest(input, ctx, useGain, extra = {}) {
  const { symbols, operators, mmOperators, namedExprs } = extractWorkspaceDefinitions('tab3');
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
    mm_operators: mmOperators,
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
    renderWmTable();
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
    currentWmLatex = pickResultLatex(data, wmUseGain);
    showOutputLatex(output, currentWmLatex);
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
  onPlotSubTab(subTabId);
  if (subTabId === 'wm-sub-assertions') updateAssertLabels();
}
