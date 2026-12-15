// ====================================================
// state.js - Global State & Data Models
// ====================================================
// Random id of this browser, sent with every request: the backend keeps its saved expressions apart
const CLIENT_ID = localStorage.getItem('qc_client_id') || (() => {
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
  localStorage.setItem('qc_client_id', id);
  return id;
})();
const JSON_HEADERS = { 'Content-Type': 'application/json', 'X-Client-Id': CLIENT_ID };

// Global State
let currentSingleModeLatex = '';
let currentPfLatex = '';
let currentPfRemainderLatex = '';
// Source input of the last successful Tab 2 calculation (saved with its result)
let currentPfSourceInput = '';
let currentPfResultId = '';
let currentWmLatex = '';

// Cached multi-representation results (time and parametric gain)
let cachedWmResult = null;

// Cached WM solver lengths for lazy accuracy update in Tab 3 table: { "twm_dc_false": 1, ... }
let cachedSolverSolLens = JSON.parse(
  localStorage.getItem('qc_wm_solver_sol_lens') || '{}'
);

// Active workspace for shared modals ('tab2' or 'tab3')
let activeWorkspace = 'tab2';
let activeEditItem = null;

const PROCESS_LABELS = {
  twm_dc: 'Down-conversion',
  twm_fc: 'State Transfer',
  fwm: 'Four-Wave Mixing'
};

// Mixing process a saved item was created under
function itemProcess(item, fallback = null) {
  return item.process || fallback;
}

// Whether a saved expression (transitively) references the default wave-mixing operators
function itemHasDefaultOps(item) {
  return item.hasDefaultOps === true;
}

// Built-in parametric symbols (nlc, pm, the coherent amplitudes) have fixed orders
function isBuiltinSymbol(item) {
  return !!item.builtinKey || ['nlc', 'pm'].includes(item.name);
}

// Coherent amplitudes of the Tab 3 assertions (built-in symbols): drive alpha_j, seeded weak mode beta_j
const WM_AMPLITUDE_ROWS = [
  ['alpha_0', '\\alpha_0', 'Coherent amplitude of the drive a_0 (down-conversion, four-wave mixing)'],
  ['alpha_2', '\\alpha_2', 'Coherent amplitude of the drive a_2 (state transfer)'],
  ['beta_0', '\\beta_0', 'Coherent amplitude of a seeded mode a_0 (state transfer)'],
  ['beta_1', '\\beta_1', 'Coherent amplitude of a seeded mode a_1'],
  ['beta_2', '\\beta_2', 'Coherent amplitude of a seeded mode a_2 (down-conversion, four-wave mixing)']
].map(([key, disp, notes], k) => ({
  id: `c${8 + k}`, type: 'symbol', builtinKey: key, objId: key, name: key, displayName: disp,
  isReal: false, isInteger: false, isNonnegative: false, isPositive: false, notes
}));

function isPmItem(item) {
  return item.builtinKey === 'pm' || (item.type === 'symbol' && item.name === 'pm');
}

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

// Default interactive table entries for Tab 2
const DEFAULT_TABLE_ITEMS = [
  { id: '1', type: 'operator', kind: 'boson', name: 'a', displayName: 'a', notes: 'Default boson mode' },
  { id: '2', type: 'operator', kind: 'fermion', name: 'c', displayName: 'c', notes: 'Default fermion mode' },
  { id: '3', type: 'symbol', name: 'x', displayName: 'x', isReal: true, isInteger: false, isNonnegative: false, isPositive: false, notes: 'Default real parameter' }
];

// Default interactive table entries for Tab 3 (from parametric.py)
const DEFAULT_WM_TABLE_ITEMS = [
  { id: 'c1', type: 'symbol', builtinKey: 'nlc', objId: 'nlc', name: 'nlc', displayName: '\\chi', isReal: true, isInteger: false, isNonnegative: true, isPositive: false, notes: 'Nonlinear coupling coefficient' },
  { id: 'c2', type: 'symbol', builtinKey: 'pm', objId: 'pm', name: 'pm', displayName: '\\Delta k', isReal: true, isInteger: false, isNonnegative: false, isPositive: false, notes: 'Phase mismatch' },
  { id: 'c3', type: 'evolved_op', modeIndex: 0, name: 'a_p', displayName: 'a_0', notes: 'Evolved pump operator at time t' },
  { id: 'c4', type: 'evolved_op', modeIndex: 1, name: 'a_s', displayName: 'a_1', notes: 'Evolved signal operator at time t' },
  { id: 'c5', type: 'evolved_op', modeIndex: 2, name: 'a_i', displayName: 'a_2', notes: 'Evolved idler operator at time t' },
  { id: 'c6', type: 'mm_op', mmKind: 'COP', name: 'A', displayName: '', notes: 'Multimode canonical operator (MultimodeCOP)' },
  { id: 'c7', type: 'mm_op', mmKind: 'Num2', name: 'N_t', displayName: '', notes: 'Multimode number operator (MultimodeNum2)' },
  ...WM_AMPLITUDE_ROWS
];

// Built-in tables of the saved-expression definitions ({ id: entry }), independent of the display
// order: a definition overwritten or deleted in the table is kept while another definition
// references it (`refs`: name in its source input -> id of the definition it referred to); so is a
// symbol they reference (sent to the backend as hidden, bound only in those definitions)
let tableDefs = JSON.parse(localStorage.getItem('qc_table_defs_en') || '{}');
let wmTableDefs = JSON.parse(localStorage.getItem('qc_wm_table_defs_en') || '{}');

function getWorkspaceDefs(ws) {
  return (ws === 'tab3') ? wmTableDefs : tableDefs;
}

// Definitions of the table's saved expressions together with the definitions (saved expressions,
// symbols) they reference (transitively); referenced table entries in their current state
function reachableDefs(items, defs) {
  const byId = Object.fromEntries(items.map(x => [x.id, x]));
  const out = {};
  for (const item of items) {
    if (item.type === 'named_expr') out[item.id] = deepClone(item);
  }
  const stack = Object.values(out).flatMap(e => Object.values(e.refs || {}));
  while (stack.length) {
    const id = stack.pop();
    const def = byId[id] ? deepClone(byId[id]) : defs[id];
    if (out[id] || !def || !['named_expr', 'symbol'].includes(def.type)) continue;
    out[id] = def;
    stack.push(...Object.values(def.refs || {}));
  }
  return out;
}

// Table entries referenced by a source input: { name: entry id }
function namedRefs(source, items) {
  const names = new Set(source.match(/[A-Za-z_]\w*/g));
  return Object.fromEntries(items.filter(x => names.has(x.name)).map(x => [x.name, x.id]));
}

// Names a saved expression referenced whose table entries were since renamed, deleted or overwritten
function removedRefs(item, items) {
  return Object.entries(item.refs || {}).filter(([name, id]) => items.find(x => x.id === id)?.name !== name)
    .map(([name]) => name);
}

// Symbol objects: the table rows of one symbol (its names) share `objId` (the backend's symbol
// object) and its LaTeX, assumptions and order; `latexKey`, the backend's normalized LaTeX, finds
// the object of a LaTeX (one object per LaTeX)
const SYMBOL_OBJECT_FIELDS = ['displayName', 'latexKey', 'isReal', 'isInteger', 'isNonnegative', 'isPositive', 'order'];

// Symbol rows of a workspace's table and the hidden symbols (left the table, still referenced)
function symbolEntries(ws) {
  const isWm = ws === 'tab3';
  const items = isWm ? wmTableItems : tableItems;
  const ids = new Set(items.map(x => x.id));
  const hidden = Object.values(isWm ? wmTableDefs : tableDefs).filter(d => d.type === 'symbol' && !ids.has(d.id));
  return [...items.filter(x => x.type === 'symbol'), ...hidden];
}

// A symbol row of the object of a LaTeX key (other than `exceptObjId`), or null
function findSymbolObject(ws, key, exceptObjId = null) {
  return symbolEntries(ws).find(x => x.latexKey === key && x.objId !== exceptObjId) || null;
}

// Fields of a symbol row taken over by another name of its object
function symbolObjectFields(row) {
  const out = { objId: row.objId, builtinKey: row.builtinKey };
  for (const f of SYMBOL_OBJECT_FIELDS) out[f] = row[f];
  if (!out.builtinKey) delete out.builtinKey;
  return out;
}

// Sets fields of a symbol object on all its rows (and hidden definitions)
function updateSymbolObject(ws, objId, fields) {
  for (const row of symbolEntries(ws)) {
    if (row.objId === objId) Object.assign(row, fields);
  }
}

// Backend check of new names and symbol display texts of a workspace:
// { errors (per name, '' if valid), keys (LaTeX keys per text), presets (preset symbol of each key, '' if none) }
async function checkSymbols(ws, names, latex = []) {
  try {
    const data = await postJson('/api/names/check',
      { names, latex, workspace: ws === 'tab3' ? 'tab3' : 'tab2' }, 'Name check failed');
    return { errors: data.errors, keys: data.latex_keys, presets: data.latex_presets };
  } catch (e) {
    return { errors: names.map(() => e.message), keys: null, presets: null, failure: e.message };
  }
}

// Rows for new symbols [{ name, displayName, flags, order, notes }] of a workspace (not added): a
// display whose LaTeX belongs to a symbol object makes the row another name of it (with its LaTeX,
// assumptions and order). Returns { rows: [{ row, alias }], error (and the name of the spec at fault) };
// with `skipInvalid`, the specs the backend refuses are left out instead
async function newSymbolRows(ws, specs, skipInvalid = false) {
  const chk = await checkSymbols(ws, specs.map(s => s.name), specs.map(s => s.displayName || s.name));
  if (chk.failure) return { rows: [], error: chk.failure };
  const rows = [];
  for (const [k, spec] of specs.entries()) {
    if (chk.errors[k]) {
      if (skipInvalid) continue;
      return { rows: [], error: chk.errors[k], name: spec.name };
    }
    const id = `${Date.now()}_${k}`;
    const key = chk.keys[k];
    const other = findSymbolObject(ws, key) || rows.map(r => r.row).find(r => r.latexKey === key) || null;
    if (!other && chk.presets[k]) {
      if (skipInvalid) continue;
      return { rows: [], name: spec.name,
        error: `'${spec.displayName || spec.name}' is displayed as the preset symbol '${chk.presets[k]}'.` };
    }
    const row = { ...spec, id, type: 'symbol', displayName: spec.displayName || spec.name };
    Object.assign(row, other ? symbolObjectFields(other) : { objId: `s${id}`, latexKey: key });
    rows.push({ row, alias: other });
  }
  return { rows, error: '' };
}

// Gives every symbol row of the tables (and hidden definitions) its object id, display and LaTeX key
async function syncSymbolKeys() {
  for (const ws of ['tab2', 'tab3']) {
    const rows = symbolEntries(ws);
    rows.forEach(r => {
      if (!r.objId) r.objId = r.builtinKey || `s${r.id}`;
      if (!r.displayName) r.displayName = r.name;
    });
    const missing = rows.filter(r => !r.latexKey);
    for (let i = 0; i < missing.length; i += 64) {
      const part = missing.slice(i, i + 64);
      const chk = await checkSymbols(ws, [], part.map(r => r.displayName));
      if (chk.keys) part.forEach((r, k) => { r.latexKey = chk.keys[k]; });
    }
    if (ws === 'tab3') saveWmTableItemsToStorage(); else saveTableItemsToStorage();
  }
}

// Built-in amplitude rows missing from the Tab 3 table (a custom symbol of the name becomes the built-in one)
function insertWmAmplitudeRows() {
  for (const def of WM_AMPLITUDE_ROWS) {
    if (wmTableItems.some(x => x.builtinKey === def.builtinKey)) continue;
    const row = wmTableItems.find(x => x.name === def.name && x.type === 'symbol');
    if (row) Object.assign(row, { builtinKey: def.builtinKey, objId: def.objId, latexKey: undefined });
    else if (!wmTableItems.some(x => x.name === def.name)) wmTableItems.push(deepClone(def));
  }
}

let tableItems = JSON.parse(localStorage.getItem('qc_table_items_en') || 'null');
if (!tableItems || !tableItems.length) {
  tableItems = deepClone(DEFAULT_TABLE_ITEMS);
  saveTableItemsToStorage();
}

let wmTableItems = JSON.parse(
  localStorage.getItem('qc_wm_table_items_en') || 'null'
);
if (!wmTableItems || !wmTableItems.length) {
  wmTableItems = deepClone(DEFAULT_WM_TABLE_ITEMS);
  saveWmTableItemsToStorage();
}

// Unified definition extractor for backend evaluation endpoints
function extractWorkspaceDefinitions(ws) {
  const isWm = (ws === 'tab3');
  const items = isWm ? wmTableItems : tableItems;

  // symbols that left the table but are referenced by saved expressions first, so that a table
  // symbol of the same name takes precedence
  const inTable = new Set(items.map(x => x.id));
  const hidden = Object.values(getWorkspaceDefs(ws)).filter(d => d.type === 'symbol' && !inTable.has(d.id));
  const symbols = [...hidden, ...items.filter(x => x.type === 'symbol')].map(s => ({
    id: s.id,
    hidden: !inTable.has(s.id),
    obj_id: s.objId || null,
    name: s.name,
    display_name: s.displayName || s.name,
    is_real: !!s.isReal,
    is_integer: !!s.isInteger,
    is_nonnegative: !!s.isNonnegative,
    is_positive: !!s.isPositive,
    order: orderText(s.order),
    builtin_key: s.builtinKey || null
  }));

  const operators = items.filter(x => x.type === 'operator' || x.type === 'evolved_op').map(op => {
    if (op.type === 'operator') {
      return {
        type: 'operator',
        kind: op.kind || 'boson',
        name: op.name,
        display_name: op.displayName || op.name,
        order: orderText(op.order)
      };
    } else {
      return {
        type: 'evolved_op',
        kind: 'boson',
        name: op.name,
        display_name: op.displayName || op.name,
        mode_index: op.modeIndex
      };
    }
  });

  const mmOperators = isWm ? items.filter(x => x.type === 'mm_op').map(mm => ({
    name: mm.name,
    mm_kind: mm.mmKind
  })) : [];

  // all definitions of the built-in table; only those in the table carry their name
  const visible = Object.fromEntries(items.filter(x => x.type === 'named_expr').map(x => [x.id, x]));
  const namedExprs = Object.values({ ...getWorkspaceDefs(ws), ...visible }).filter(ne => ne.type === 'named_expr').map(ne => ({
    id: ne.id,
    name: visible[ne.id] ? ne.name : null,
    source_input: ne.sourceInput,
    refs: ne.refs || {},
    order: orderText(ne.order, null),
    leading_order: orderText(ne.leadingOrder),
    assertion: ne.assertion || null,
    cascade: ne.cascade || null,
    process: ne.process || null,
    single_mode: ne.single_mode === true,
    degenerate: ne.degenerate === true,
    has_default_ops: itemHasDefaultOps(ne)
  }));

  return { symbols, operators, mmOperators, namedExprs };
}

// Perturbative orders are stored and exchanged with the backend as exact text ('-2', '1/2'),
// which the backend parses as SymPy numbers (Rationals), so that fractions stay exact.

// Normalized order text of an input (integer, decimal or fraction), or null if invalid
function parseOrderInput(text) {
  const s = String(text ?? '').replace(/\s+/g, '');
  if (s === '') return '0';
  const frac = s.match(/^([+-]?\d+)\/(\d+)$/);
  if (frac) {
    const p = parseInt(frac[1], 10), q = parseInt(frac[2], 10);
    if (q === 0) return null;
    return p % q === 0 ? String(p / q) : s;
  }
  if (/^[+-]?(\d+\.?\d*|\.\d+)$/.test(s)) {
    const v = parseFloat(s);
    return Number.isInteger(v) ? String(v) : s;
  }
  return null;
}

// Whether a stored value is an order
function isOrder(order) {
  return typeof order === 'string' && order !== '';
}

// Numeric value of a stored order, for the client-side checks and comparisons
function orderValue(order) {
  if (!isOrder(order)) return 0;
  const frac = order.match(/^([+-]?\d+)\/(\d+)$/);
  if (frac) return parseInt(frac[1], 10) / parseInt(frac[2], 10);
  const v = parseFloat(order);
  return isNaN(v) ? 0 : v;
}

// Text of a stored order (as sent to the backend / shown in the tables); `fallback` if absent
function orderText(order, fallback = '0') {
  return isOrder(order) ? String(order) : fallback;
}

// Raw value of the retained-order input (string), or 1 if the input is absent
function getWmOrderValue() {
  const el = document.getElementById('wm-order');
  return el ? el.value : 1;
}

// Perturbative order of the nonlinear coupling χ: 1 for TWM, 2 for FWM (so that the parametric
// gain χ a_0^n is of order 0 with the driving field of order -1 in both)
function wmNlcOrder(proc) {
  return proc === 'fwm' ? 2 : 1;
}

// Highest orders reached by the FWM evolved operators (solution of order 1: the pump is
// accurate up to order 2, the weak fields up to order 1)
const FWM_EVOLVED_CAPS = { strong: 2, weak: 1 };

function getWmProcess() {
  const el = document.getElementById('wm-process');
  return el ? el.value : 'twm_dc';
}

function getWmMismatch() {
  const el = document.getElementById('wm-mismatch');
  return el ? (el.value === 'true') : false;
}

function getWmDc() {
  return getWmProcess() !== 'twm_fc';
}

function getWmSingleMode() {
  const el = document.getElementById('wm-single-mode');
  return el ? el.checked : false;
}

// Degeneracy selected for single-mode processing (shown for down-conversion only), whether ticked or not
function getWmDegeneracySelected() {
  const el = document.getElementById('wm-sm-degeneracy');
  return !!el && el.value === 'degenerate';
}

// Effective degenerate single-mode processing: single-mode ticked, down-conversion, 'degenerate' selected
function getWmDegenerate() {
  return getWmSingleMode() && getWmProcess() === 'twm_dc' && getWmDegeneracySelected();
}

// Label of the current multi/single-mode preset
function wmModeText(isSingleMode = getWmSingleMode(), isDegenerate = getWmDegenerate()) {
  if (!isSingleMode) return 'multimode';
  return isDegenerate ? 'single-mode (degenerate)' : 'single-mode';
}

// Row arrays of the tables (also the drag-sorted Plot Output parameters) and their saving
const WORKSPACE_TABLES = {
  tab2: { items: () => tableItems, save: () => { saveTableItemsToStorage(); renderWorkspaceTable('tab2'); } },
  tab3: { items: () => wmTableItems, save: () => { saveWmTableItemsToStorage(); renderWorkspaceTable('tab3'); } },
  plot: { items: () => (plotParams ? plotParams.symbols : []), save: () => onPlotParamsReordered() }
};

function getWorkspaceArray(ws) {
  return (WORKSPACE_TABLES[ws] || WORKSPACE_TABLES.tab2).items();
}

function saveWorkspaceToStorage(ws) {
  (WORKSPACE_TABLES[ws] || WORKSPACE_TABLES.tab2).save();
}

// Drops the saved expressions the backend keeps for this browser's Tab 2 / Tab 3 table
async function clearSavedVariables(ws) {
  try {
    const res = await fetch('/api/variables/clear', {
      method: 'POST',
      headers: JSON_HEADERS,
      body: JSON.stringify({ workspace: ws })
    });
    if (!res.ok) throw new Error('Clearing failed');
  } catch (e) {
    console.error('Failed to clear the saved expressions:', e);
  }
}

async function resetTableDefaults(ws) {
  if (ws === 'tab3') {
    if (!confirm('Reset Tab 3 table to default parametric symbols and operators?')) return;
    let defaults = deepClone(DEFAULT_WM_TABLE_ITEMS);
    if (!getWmMismatch()) {
      defaults = defaults.filter(x => x.builtinKey !== 'pm' && x.name !== 'pm');
    }
    wmTableItems = defaults;
    saveWmTableItemsToStorage();
    renderWorkspaceTable('tab3');
    await clearSavedVariables('tab3');
    await syncSymbolKeys();
    showToast('Tab 3 table reset to defaults.');
  } else {
    if (!confirm('Reset Tab 2 table to default symbols and operators?')) return;
    tableItems = deepClone(DEFAULT_TABLE_ITEMS);
    saveTableItemsToStorage();
    renderWorkspaceTable('tab2');
    await clearSavedVariables('tab2');
    await syncSymbolKeys();
    showToast('Tab 2 table reset to defaults.');
  }
}

let currentConflictOccupyingItem = null;
let currentConflictBaseOpName = '';

function getSuggestedUniqueName(baseName) {
  let candidate = `${baseName}_saved`;
  let counter = 1;
  while (wmTableItems.some(x => x.name === candidate)) {
    candidate = `${baseName}_saved_${counter}`;
    counter++;
  }
  return candidate;
}

const ITEM_TYPE_LABELS = {
  named_expr: 'Custom Saved Expression',
  symbol: 'Commutative Symbol',
  evolved_op: 'Evolved Operator',
  operator: 'Quantum Operator',
  mm_op: 'Multimode Operator'
};

function formatConflictItemDetails(item) {
  const typeText = ITEM_TYPE_LABELS[item.type] || item.type;

  let lines = [];
  lines.push(`<div><strong>Name:</strong> <code>${escapeHtml(item.name)}</code> &nbsp; <span class="badge badge-info">${typeText}</span></div>`);
  if (item.order !== undefined && item.order !== null && item.order !== '') {
    lines.push(`<div><strong>Accuracy Order:</strong> ${item.order}</div>`);
  }
  const leadOrd = [item.leadingOrder, item.order].find(isOrder) ?? null;
  if (leadOrd !== null) {
    lines.push(`<div><strong>Leading Order:</strong> ${leadOrd}</div>`);
  }
  if (item.notes) {
    lines.push(`<div><strong>Notes:</strong> ${escapeHtml(item.notes)}</div>`);
  }
  const expr = item.latex_t || item.latex_g || item.latex;
  if (expr) {
    const preview = expr.length > 90 ? expr.substring(0, 90) + '...' : expr;
    lines.push(`<div><strong>Definition:</strong> <code style="white-space: pre-wrap; word-break: break-all;">${escapeHtml(preview)}</code></div>`);
  }
  return lines.join('');
}

function promptRestoreConflict(baseOp, occupyingItem, entityType = 'base operator') {
  currentConflictOccupyingItem = occupyingItem;
  currentConflictBaseOpName = baseOp.name;

  const titleEl = document.getElementById('restore-conflict-title');
  if (titleEl) titleEl.textContent = entityType === 'parameter' ? 'Parameter Restore Conflict' : 'Base Operator Restore Conflict';
  const typeEl = document.getElementById('restore-conflict-entity-type');
  if (typeEl) typeEl.textContent = entityType;

  document.getElementById('restore-conflict-op-name').textContent = baseOp.name;
  document.getElementById('restore-conflict-item-details').innerHTML = formatConflictItemDetails(occupyingItem);

  const input = document.getElementById('restore-conflict-new-name');
  input.value = getSuggestedUniqueName(baseOp.name);

  const errDiv = document.getElementById('restore-conflict-error');
  errDiv.textContent = '';
  errDiv.style.display = 'none';

  setTimeout(() => {
    input.focus();
    input.select();
  }, 50);
  return awaitModal('restoreConflictModal');
}

async function handleRestoreRenameClick() {
  const newName = document.getElementById('restore-conflict-new-name').value.trim();

  let error = await nameError(newName, 'tab3');
  if (!currentConflictOccupyingItem) return;
  if (!error && newName === currentConflictBaseOpName) {
    error = `Identifier cannot be '${currentConflictBaseOpName}' because that is the name of the item being restored.`;
  }
  if (!error && wmTableItems.some(x => x.id !== currentConflictOccupyingItem.id && x.name === newName)) {
    error = `Identifier '${newName}' already exists in the table. Please choose a different name.`;
  }

  if (error) {
    const errDiv = document.getElementById('restore-conflict-error');
    errDiv.textContent = error;
    errDiv.style.display = 'block';
    return;
  }
  resolveRestoreConflict('rename', newName);
}

// Apply a 'delete' / 'rename' resolution to the item occupying a restored name ('cancel' is a no-op)
function applyConflictResolution(resolution, occupyingItem) {
  if (resolution.action === 'delete') {
    const delIdx = wmTableItems.findIndex(x => x.id === occupyingItem.id);
    if (delIdx !== -1) wmTableItems.splice(delIdx, 1);
  } else if (resolution.action === 'rename') {
    occupyingItem.name = resolution.newName;
  }
}

function resolveRestoreConflict(action, newName) {
  currentConflictOccupyingItem = null;
  currentConflictBaseOpName = '';
  resolveModal('restoreConflictModal', { action, newName });
}

function insertPmIntoWmTable(defaultPm) {
  if (wmTableItems.some(x => x.builtinKey === 'pm' || x.name === defaultPm.name)) return;
  const nlcIdx = wmTableItems.findIndex(x => x.builtinKey === 'nlc' || x.name === 'nlc');
  wmTableItems.splice(nlcIdx + 1, 0, deepClone(defaultPm)); // nlcIdx === -1 inserts at the front
}

// Remove the phase-mismatch parameter from the Tab 3 table; returns whether it was present
function removePmFromWmTable() {
  const pmIdx = wmTableItems.findIndex(isPmItem);
  if (pmIdx === -1) return false;
  wmTableItems.splice(pmIdx, 1);
  return true;
}

async function onWmMismatchChange() {
  const mismatchSelect = document.getElementById('wm-mismatch');

  if (getWmMismatch()) {
    const defaultPm = DEFAULT_WM_TABLE_ITEMS.find(x => x.builtinKey === 'pm');
    const occupyingItem = wmTableItems.find(x => x.name === defaultPm.name);
    if (occupyingItem && (occupyingItem.builtinKey === 'pm' || (occupyingItem.type === 'symbol' && occupyingItem.displayName === defaultPm.displayName))) {
      occupyingItem.builtinKey = 'pm';
    } else {
      if (occupyingItem) {
        const resolution = await promptRestoreConflict(defaultPm, occupyingItem, 'parameter');
        if (resolution.action === 'cancel') {
          mismatchSelect.value = 'false';
          onWmPresetChange();
          return;
        }
        applyConflictResolution(resolution, occupyingItem);
      }
      insertPmIntoWmTable(defaultPm);
    }
    showToast("Phase Mismatched: 'pm' (Δk) added to variables table.");
  } else if (removePmFromWmTable()) {
    showToast("Phase Matched: 'pm' removed from variables table.");
  }

  saveWmTableItemsToStorage();
  onWmPresetChange();
}

async function restoreBaseOperators(ws) {
  activeWorkspace = ws || 'tab3';
  const baseEvolvedOps = DEFAULT_WM_TABLE_ITEMS.filter(x => x.type === 'evolved_op');
  let restoredCount = 0;

  for (const baseOp of baseEvolvedOps) {
    // Check if an item in wmTableItems currently occupies baseOp.name
    const occupyingItem = wmTableItems.find(x => x.name === baseOp.name);

    if (occupyingItem) {
      // If it is already the evolved_op for this modeIndex, no conflict
      if (occupyingItem.type === 'evolved_op' && occupyingItem.modeIndex === baseOp.modeIndex) {
        if (occupyingItem.displayName !== baseOp.displayName) {
          occupyingItem.displayName = baseOp.displayName;
          restoredCount++;
        }
        continue;
      }

      // It is occupied by a different item (custom expression, symbol, or another evolved_op)
      const resolution = await promptRestoreConflict(baseOp, occupyingItem, 'base operator');
      // User cancelled restoring this base operator, skip it
      if (resolution.action === 'cancel') continue;
      applyConflictResolution(resolution, occupyingItem);
    }

    // Now baseOp.name is free.
    // Check if the evolved operator for this modeIndex exists under another name:
    const opIdx = wmTableItems.findIndex(
      x => x.type === 'evolved_op' && x.modeIndex === baseOp.modeIndex
    );

    if (opIdx === -1) {
      // Operator was previously deleted, recreate it from baseOp
      wmTableItems.push(deepClone(baseOp));
      restoredCount++;
    } else {
      // Operator was previously renamed or modified, restore its canonical name and displayName
      const cur = wmTableItems[opIdx];
      if (cur.name !== baseOp.name || cur.displayName !== baseOp.displayName) {
        cur.name = baseOp.name;
        cur.displayName = baseOp.displayName;
        restoredCount++;
      }
    }
  }

  saveWmTableItemsToStorage();
  renderWorkspaceTable('tab3');
  if (restoredCount > 0) {
    showToast(`Base operator solutions restored (${restoredCount} updated/recovered).`);
  } else {
    showToast(`All base operator solutions (a_p, a_s, a_i) are already present.`);
  }
}


// Errors ('' if valid) of names as identifiers of new table entries of a workspace, from the backend
async function nameErrors(names, ws) {
  return (await checkSymbols(ws, names)).errors;
}

async function nameError(name, ws) {
  return (await nameErrors([name], ws))[0];
}


// LocalStorage Persistence Helpers
function saveTableItemsToStorage() {
  tableDefs = reachableDefs(tableItems, tableDefs);
  localStorage.setItem('qc_table_items_en', JSON.stringify(tableItems));
  localStorage.setItem('qc_table_defs_en', JSON.stringify(tableDefs));
}

function saveWmTableItemsToStorage() {
  wmTableDefs = reachableDefs(wmTableItems, wmTableDefs);
  localStorage.setItem('qc_wm_table_items_en', JSON.stringify(wmTableItems));
  localStorage.setItem('qc_wm_table_defs_en', JSON.stringify(wmTableDefs));
}

