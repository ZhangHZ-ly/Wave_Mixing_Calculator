// ====================================================
// tab3_wm/assertions.js - Tab 3 input-state assertions and the coherent seeding row
// ====================================================
let assertUseGain = false;
let assertForm = '';  // display form of the result: '' (as calculated) | 'sum' (product-to-sum) | 'exp'
let currentAssertLatex = '';
let cachedAssertResult = null;

const ASSERT_CHECKBOX_IDS = ['assert-coherent-drive', 'assert-vac-signal', 'assert-vac-other', 'assert-seed', 'assert-seed-observed'];

const SUB_DIGITS = '₀₁₂';

// Choices of the coherent seeding row ("Coherent seeding in separate [1], coupled with [2]") for a
// process: [1] the seeded mode (value: the seed_mode of the request), locked to the signal in
// down-conversion and four-wave mixing; [2] the coupled mode for the seeded mode `mode`
function wmSeedChoices(proc, mode) {
  const locked = proc !== 'twm_fc';
  const signal = { value: '1', label: 'signal', tex: '|\\beta_1\\rangle' };
  const seeded = locked ? [signal] : [signal, { value: '0', label: 'pump', tex: '|\\beta_0\\rangle' }];
  const k = locked ? 2 : 1 - Number(mode);  // index of the coupled mode
  const coupled = [
    { value: 'coherent', label: 'another coherent state', tex: `|\\beta_${k}\\rangle` },
    { value: 'vacuum', label: 'vacuum', tex: `|0\\rangle_${k}` }
  ];
  if (proc === 'twm_dc') coupled.push({ value: 'itself', label: 'itself (degenerate)' });
  return { locked, seeded, coupled };
}

// Fills a (hidden) select with the given options, keeping the current value when it is still
// offered, and renders its KaTeX dropdown
function fillSelect(el, options, fallback, locked = false) {
  if (!el) return;
  const prev = el.value;
  el.innerHTML = options.map(o => `<option value="${o.value}">${escapeHtml(o.label)}</option>`).join('');
  el.value = options.some(o => o.value === prev) ? prev : fallback;
  el.disabled = locked;
  renderTexSelect(el, options);
}

// Option content: its label followed by the state in KaTeX
function texOptionHtml(o) {
  return o.tex ? `${escapeHtml(o.label)} ${katexInline(o.tex)}` : escapeHtml(o.label);
}

// Native options cannot show KaTeX: the hidden select keeps the value, and a dropdown right after
// it shows the options; picking one sets the select and fires its change event
function renderTexSelect(el, options) {
  let box = el.nextElementSibling;
  if (!box || !box.classList.contains('tex-select')) {
    box = document.createElement('div');
    box.className = 'dropdown tex-select';
    box.innerHTML = '<button type="button" class="tex-select-btn"></button><div class="dropdown-content"></div>';
    el.after(box);
    box.firstChild.setAttribute('aria-label', el.getAttribute('aria-label') || '');
    box.firstChild.onclick = () => {
      const open = !box.classList.contains('open');
      closeDropdowns();
      box.classList.toggle('open', open);
    };
  }
  const btn = box.firstChild;
  btn.disabled = el.disabled;
  btn.innerHTML = texOptionHtml(options.find(o => o.value === el.value) || options[0]);
  const menu = box.lastChild;
  menu.innerHTML = options.map(o => `<button type="button" data-value="${o.value}">${texOptionHtml(o)}</button>`).join('');
  menu.querySelectorAll('button').forEach(b => {
    b.onclick = () => {
      closeDropdowns();
      if (el.value === b.dataset.value) return;
      el.value = b.dataset.value;
      el.dispatchEvent(new Event('change'));
    };
  });
}

// Seeding assertion of the request ({seed_mode, seed_vac_c, seed_observed}), or null when off
function readWmSeed(singleMode = getWmSingleMode()) {
  if (!isChecked('assert-seed')) return null;
  const proc = getWmProcess();
  const coupled = document.getElementById('assert-seed-coupled')?.value || 'vacuum';
  let mode = 1;
  if (proc === 'twm_fc') mode = Number(document.getElementById('assert-seed-mode')?.value || 1);
  else if (proc === 'twm_dc' && coupled === 'itself') mode = 0;
  return {
    seed_mode: mode,
    seed_vac_c: coupled !== 'coherent',
    seed_observed: !singleMode && isChecked('assert-seed-observed')
  };
}

// Short text of the seeded states for the mode tag, e.g. 'seed |β₁⟩ + |0⟩₂'
function wmSeedText(seedReq, proc = getWmProcess()) {
  if (!seedReq) return '';
  const obs = seedReq.seed_observed ? ' (observed)' : '';
  if (proc === 'twm_dc' && seedReq.seed_mode === 0) return `seed |β₁⟩ (degenerate)${obs}`;
  const j = proc === 'twm_fc' ? seedReq.seed_mode : 1;
  const k = proc === 'twm_fc' ? 1 - j : 2;
  const other = seedReq.seed_vac_c ? `|0⟩${SUB_DIGITS[k]}` : `|β${SUB_DIGITS[k]}⟩`;
  return `seed |β${SUB_DIGITS[j]}⟩ + ${other}${obs}`;
}

function updateAssertLabels() {
  const isDc = getWmDc();
  const labels = {
    'assert-coherent-drive-label': `${isDc ? 'Pump' : 'Idler'} input is in coherent state ${katexInline(`|\\alpha_${isDc ? '0' : '2'}\\rangle`)}`,
    'assert-vac-signal-label': `Signal input is in vacuum state ${katexInline('|0\\rangle_1')}`,
    'assert-vac-other-label': `${isDc ? 'Idler' : 'Pump'} input is in vacuum state ${katexInline(`|0\\rangle_${isDc ? '2' : '0'}`)}`
  };
  for (const [id, html] of Object.entries(labels)) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = html;
  }
  updateSeedControls();
  updateAssertModeTag();
}

// Options and visibility of the seeding controls for the current process / processing mode. The
// selects stay editable whether or not seeding is ticked; only a seeded mode fixed by the process
// locks [1]
function updateSeedControls() {
  const row = document.getElementById('assert-seed-row');
  if (!row) return;
  const proc = getWmProcess();
  const on = isChecked('assert-seed');
  const singleMode = getWmSingleMode();
  const degenerateSm = singleMode && getWmDegenerate() && proc === 'twm_dc';

  const modeSel = document.getElementById('assert-seed-mode');
  const coupledSel = document.getElementById('assert-seed-coupled');
  let choices = wmSeedChoices(proc, modeSel?.value || '1');
  fillSelect(modeSel, choices.seeded, '1', choices.locked);
  choices = wmSeedChoices(proc, modeSel?.value || '1');  // coupled options follow the seeded mode
  fillSelect(coupledSel, choices.coupled, 'vacuum');

  const observedGroup = document.getElementById('assert-seed-observed-group');
  if (observedGroup) observedGroup.hidden = !on || singleMode;

  // in single-mode processing the weak modes themselves are seeded: their vacuum assertions are void
  for (const id of ['assert-vac-signal', 'assert-vac-other']) {
    const el = document.getElementById(id);
    if (el) {
      el.disabled = on && singleMode;
      el.closest('label')?.classList.toggle('is-disabled', on && singleMode);
    }
  }
  const note = document.getElementById('assert-seed-note');
  if (note) {
    let text = '';
    if (on && degenerateSm) {
      text = 'Degenerate single-mode processing: the degenerate mode itself is in |β₁⟩ (the coupled mode and the vacuum assertions are not used).';
    } else if (on && singleMode && coupledSel?.value === 'itself') {
      text = 'A degenerate seed requires multimode or degenerate single-mode processing.';
    } else if (on && singleMode) {
      text = 'Single-mode processing: the weak modes themselves are in the seeded states (the vacuum assertions are not used).';
    } else if (on) {
      text = 'The seeded mode is split from the multimode sums (the rest keeps n_m); the vacuum assertions apply to the other modes.';
    }
    note.textContent = text;
  }
}

function updateAssertModeTag() {
  setFormButtons('assert', assertForm, cachedAssertResult);
  const curProcess = getWmProcess();
  const isMismatch = getWmMismatch();
  const orderVal = getWmOrderValue();
  const chkDrive = isChecked('assert-coherent-drive');
  const conds = assertionConds(readWmAssertions(), curProcess, getWmSingleMode());

  if (conds.length === 0) {
    setBadge('assert-mode-tag', cachedAssertResult ? 'Assertions Cleared' : 'No assertions selected', 'badge-gray');
    return;
  }

  const condStr = '[' + conds.join(', ') + ']';
  const procText = PROCESS_LABELS[curProcess] || 'Down-conversion';

  if (cachedAssertResult) {
    const rel = isMismatch ? '≠' : '=';
    const mismatchText = (curProcess === 'fwm')
      ? `Δk ${rel} 2χ${chkDrive ? '|α₀|²' : 'N₀'}`
      : `Δk ${rel} 0`;
    const gainText = (assertUseGain ? 'gain (g)' : 'time (t)') + formTagText(assertForm);
    const modeText = cachedAssertResult.single_mode === undefined ? wmModeText()
      : wmModeText(cachedAssertResult.single_mode, cachedAssertResult.degenerate === true);
    setBadge('assert-mode-tag', `${condStr} | ${procText} | ${mismatchText} | order=${orderVal} | ${gainText} | ${modeText}`, 'badge-success');
  } else {
    setBadge('assert-mode-tag', `Pending: ${condStr} | ${procText} | order=${orderVal}`, 'badge-warning');
  }
}

// Assertion fields of a request from the assertion controls
function readWmAssertions() {
  return {
    coherent_drive: isChecked('assert-coherent-drive'),
    vacuum_signal: isChecked('assert-vac-signal'),
    vacuum_other_weak: isChecked('assert-vac-other'),
    ...(readWmSeed() || {})
  };
}

// Input states of an assertion configuration, e.g. ['|α₀⟩', '|0⟩₁'] (seeding in single-mode
// processing voids the weak-field vacua)
function assertionConds(cfg, proc, singleMode) {
  const isDc = proc !== 'twm_fc';
  const seeded = cfg.seed_mode !== null && cfg.seed_mode !== undefined;
  const weakVac = !(seeded && singleMode);
  const conds = [];
  if (cfg.coherent_drive) conds.push(isDc ? '|α₀⟩' : '|α₂⟩');
  if (cfg.vacuum_signal && weakVac) conds.push('|0⟩₁');
  if (cfg.vacuum_other_weak && weakVac) conds.push(isDc ? '|0⟩₂' : '|0⟩₀');
  if (seeded) conds.push(wmSeedText(cfg, proc));
  return conds;
}

// Reason of an item of the backend check of mixed assertions ({name, kind, assertion, process, single_mode})
function assertionMixReason(e) {
  if (e.kind === 'asserted') return `asserted expression [${assertionConds(e.assertion, e.process, e.single_mode).join(', ')}]`;
  return { seeded: 'seeded expression without other assertions', saved: 'saved expression without assertions',
    operator: 'operator without assertions' }[e.kind];
}

async function showAssertResult() {
  const output = document.getElementById('assert-output');
  const r = cachedAssertResult, useGain = assertUseGain, form = assertForm;
  try {
    const latex = await resultLatex(r, useGain, form);
    if (r !== cachedAssertResult || useGain !== assertUseGain || form !== assertForm) return;  // superseded
    currentAssertLatex = latex;
    showOutputLatex(output, latex);
  } catch (err) {
    showOutputError(output, err.message);
  }
}

function toggleAssertGainDisplay() {
  assertUseGain = !assertUseGain;
  setGainToggleLabel('assert-gain-toggle-btn', assertUseGain);
  updateAssertModeTag();
  if (cachedAssertResult) showAssertResult();
}

// Switches the display form ('sum' or 'exp') on, or back to the result as calculated
function toggleAssertForm(form) {
  assertForm = assertForm === form ? '' : form;
  updateAssertModeTag();
  if (cachedAssertResult) showAssertResult();
}

function clearWmAssertions() {
  for (const id of ASSERT_CHECKBOX_IDS) {
    const el = document.getElementById(id);
    if (el) el.checked = false;
  }

  cachedAssertResult = null;
  currentAssertLatex = '';

  const output = document.getElementById('assert-output');
  if (output) {
    output.classList.remove('error');
    output.innerHTML = '<span style="color: var(--text-secondary); font-size: 0.95rem;">Select assertions above and click Calculate under Assertions...</span>';
  }
  updateSeedControls();
  updateAssertModeTag();
}

async function runWmAssertions() {
  const output = document.getElementById('assert-output');
  const assertions = readWmAssertions();
  if (!assertions.coherent_drive && !assertions.vacuum_signal && !assertions.vacuum_other_weak
      && assertions.seed_mode === undefined) {
    showOutputError(output, 'Please select at least one assertion condition (e.g. coherent drive, vacuum signal, vacuum idler/pump, or a seeded mode pair)!');
    return;
  }
  const run = await prepareWmRun(output);
  if (!run) return;
  const { input, ctx } = run;
  showOutputNote(output, 'Calculating expression under assertions...');

  try {
    const data = await postJson('/api/wave_mixing/assert', buildWmRequest(input, ctx, assertUseGain, assertions), 'Assertion calculation failed');
    cachedAssertResult = data;
    data.sourceInput = input;
    // saved with an asserted expression, replayed when it is rebuilt
    data.assertion = { ...assertions, order: ctx.orderVal, cascade: cascadeConfig(ctx.cascade) };

    updateCachedSolLen(ctx, data.sol_len);
    notifyLoweredOrder(ctx, data.order, data.warnings);

    await showAssertResult();
    updateAssertModeTag();
  } catch (err) {
    showOutputError(output, err.message);
  }
}
