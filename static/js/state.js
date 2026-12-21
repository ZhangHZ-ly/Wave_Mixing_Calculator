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
let currentSingleMode = { latex: '' };  // last Tab 1 result: latex and pat (Tab 2 import)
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

// Conflicts of a Tab 3 entry with the current preset: its process (if it has the default modes), single mode, degeneracy
function presetConflicts(item) {
  const sm = getWmSingleMode(), itemSm = item.single_mode === true, itemProc = itemProcess(item);
  return {
    process: itemProc !== null && itemProc !== getWmProcess() && itemHasDefaultOps(item) ? itemProc : null,
    singleMode: itemSm && !sm,
    degeneracy: itemSm && sm && (item.degenerate === true) !== getWmDegenerate(),
  };
}

// Built-in parametric symbols (nlc, pm, the coherent amplitudes) and their other names have fixed orders
function isBuiltinSymbol(item) {
  return !!item.builtinKey;
}

// Coherent amplitudes of the Tab 3 assertions (built-in symbols): drive alpha_j, seeded weak mode beta_j
const WM_AMPLITUDE_ROWS = [
  ['alpha_0', '\\alpha_0', 'Coherent amplitude of the drive a_0 (down-conversion, four-wave mixing)'],
  ['alpha_2', '\\alpha_2', 'Coherent amplitude of the drive a_2 (state transfer)'],
  ['beta_0', '\\beta_0', 'Coherent amplitude of a seeded mode a_0 (state transfer)'],
  ['beta_1', '\\beta_1', 'Coherent amplitude of a seeded mode a_1'],
  ['beta_2', '\\beta_2', 'Coherent amplitude of a seeded mode a_2 (down-conversion, four-wave mixing)']
].map(([key, disp, notes], k) => ({
  id: `c${8 + k}`, type: 'symbol', preset: key, builtinKey: key, objId: key, name: key, displayName: disp,
  isReal: false, isInteger: false, isNonnegative: false, isPositive: false, notes
}));


function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

// Default interactive table entries for Tab 2
const DEFAULT_TABLE_ITEMS = [
  { id: '1', type: 'operator', kind: 'boson', objId: 'o1', name: 'a', displayName: 'a', notes: 'Default boson mode' },
  { id: '2', type: 'operator', kind: 'fermion', objId: 'o2', name: 'c', displayName: 'c', notes: 'Default fermion mode' },
  { id: '3', type: 'symbol', name: 'x', displayName: 'x', isReal: true, isInteger: false, isNonnegative: false, isPositive: false, notes: 'Default real parameter' }
];

// Default entries of Tab 3: the preset variables (`preset`: their key), some of them out of the table
// (`offTab`: listed only under Preset Variables)
const DEFAULT_WM_TABLE_ITEMS = [
  { id: 'c1', type: 'symbol', preset: 'nlc', builtinKey: 'nlc', objId: 'nlc', name: 'nlc', displayName: '\\chi', isReal: true, isInteger: false, isNonnegative: true, isPositive: false, notes: 'Nonlinear coupling coefficient' },
  { id: 'c2', type: 'symbol', preset: 'pm', builtinKey: 'pm', objId: 'pm', name: 'pm', displayName: '\\Delta k', isReal: true, isInteger: false, isNonnegative: false, isPositive: false, notes: 'Phase mismatch', offTab: true },
  { id: 'c3', type: 'evolved_op', preset: 'a_p', modeIndex: 0, name: 'a_p', displayName: 'a_0', notes: 'Evolved pump operator at time t' },
  { id: 'c4', type: 'evolved_op', preset: 'a_s', modeIndex: 1, name: 'a_s', displayName: 'a_1', notes: 'Evolved signal operator at time t' },
  { id: 'c5', type: 'evolved_op', preset: 'a_i', modeIndex: 2, name: 'a_i', displayName: 'a_2', notes: 'Evolved idler operator at time t' },
  ...WM_AMPLITUDE_ROWS,
  ...[['t', 't', 'Evolution time'], ['g', 'g', 'Parametric gain'], ['n_m', 'n_m', 'Number of mode pairs']].map(([key, disp, notes], k) => (
    { id: `c${13 + k}`, type: 'preset', preset: key, name: key, displayName: disp, notes, offTab: true })),
  ...['pump', 'signal', 'idler'].map((field, k) => (
    { id: `c${16 + k}`, type: 'preset', preset: `a_${k}`, modeIndex: k, name: `a_${k}`, displayName: `a_${k}`, notes: `Input ${field} operator at t = 0`, offTab: true }))
];

// Categories of the preset variables (by their keys), as listed under Preset Variables
const WM_PRESET_GROUPS = [
  ['Basic Symbols', ['t', 'g', 'n_m', 'nlc', 'pm']],
  ['Initial Operators', ['a_0', 'a_1', 'a_2']],
  ['Evolving Operators', ['a_p', 'a_s', 'a_i']],
  ['Assertion Symbols', ['alpha_0', 'alpha_2', 'beta_0', 'beta_1', 'beta_2']]
];

function presetRow(key) {
  return wmTableItems.find(x => x.preset === key) || null;
}

// Current identifier of a preset variable ('' if another entry has taken it)
function presetName(key) {
  return presetRow(key)?.name ?? key;
}

// Gives up `name` for the entry `keepId`: a further identifier of a preset or of a symbol / operator with
// another named row is removed, any other entry holding the name keeps its row with an empty identifier
function vacateName(arr, name, keepId) {
  for (let i = arr.length - 1; i >= 0; i--) {
    const x = arr[i];
    if (!name || x.name !== name || x.id === keepId) continue;
    const alias = !!x.aliasOf || (!x.preset && OBJECT_FIELDS[x.type]
      && arr.some(y => y !== x && y.type === x.type && y.objId === x.objId && y.name));
    if (alias) arr.splice(i, 1);
    else x.name = '';
  }
}

// Built-in tables of the saved-expression definitions ({ id: entry }), independent of the display
// order: a definition overwritten or deleted in the table is kept while another definition
// references it (`refs`: name in its source input -> id of the entry it referred to); so is any
// other entry they reference (sent to the backend as hidden, found only by those definitions)
let tableDefs = JSON.parse(localStorage.getItem('qc_table_defs_en') || '{}');
let wmTableDefs = JSON.parse(localStorage.getItem('qc_wm_table_defs_en') || '{}');

function getWorkspaceDefs(ws) {
  return (ws === 'tab3') ? wmTableDefs : tableDefs;
}

// Definitions of the table's saved expressions together with the entries they reference
// (transitively); referenced table entries in their current state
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
    if (out[id] || !def) continue;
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

// Stored objects of the saved expressions (from the backend, by definition id): sent back when the
// backend no longer holds an expression, which is then rebuilt from it instead of its source input
const STORED_PREFIX = 'qc_obj_';

function storedObject(id) {
  return localStorage.getItem(STORED_PREFIX + id);
}

function keepStoredObjects(map) {
  for (const [id, text] of Object.entries(map || {})) {
    try {
      localStorage.setItem(STORED_PREFIX + id, text);
    } catch (e) {
      console.error('Storage full: the stored object of a saved expression is not kept.', e);
    }
  }
}

// Drops the stored objects of the definitions no table references any more
function pruneStoredObjects() {
  const ids = new Set([tableItems, wmTableItems, Object.values(tableDefs), Object.values(wmTableDefs)]
    .flatMap(arr => arr.filter(x => x.type === 'named_expr').map(x => x.id)));
  for (let i = localStorage.length - 1; i >= 0; i--) {
    const key = localStorage.key(i);
    if (key && key.startsWith(STORED_PREFIX) && !ids.has(key.slice(STORED_PREFIX.length))) localStorage.removeItem(key);
  }
}

// Base objects (symbols and operators): the table rows of one object (its identifiers) share `objId`
// (the backend's object) and its fields; `latexKey`, the backend's normalized LaTeX, finds the object
// of a LaTeX (one object per LaTeX)
const SYMBOL_FLAG_KEYS = ['isReal', 'isInteger', 'isNonnegative', 'isPositive'];
const OBJECT_FIELDS = {
  symbol: ['displayName', 'latexKey', ...SYMBOL_FLAG_KEYS, 'order'],
  operator: ['displayName', 'latexKey', 'kind', 'order'],
};

// 'symbol' or 'operator' of a base object or preset row, else null
function objectType(row) {
  if (row.type === 'preset') return row.modeIndex !== undefined ? 'operator' : 'symbol';
  return OBJECT_FIELDS[row.type] ? row.type : null;
}

function objectLabel(row) {
  return objectType(row) === 'operator' ? `${row.kind || 'boson'} operator` : 'symbol';
}

// Whether a new row of `type` (an operator of `kind`) can be another identifier of the object of `row`
function canJoin(type, kind, row) {
  return objectType(row) === type && (type !== 'operator' || (row.kind || 'boson') === kind);
}

function latexTakenMessage(disp, row) {
  return `The LaTeX '${disp}' is that of the ${objectLabel(row)} '${row.name || row.preset || row.aliasOf}'.`;
}

// Symbol and operator rows of a workspace's table and the hidden ones (left the table, still referenced)
function objectEntries(ws) {
  const isWm = ws === 'tab3';
  const items = isWm ? wmTableItems : tableItems;
  const ids = new Set(items.map(x => x.id));
  const hidden = Object.values(isWm ? wmTableDefs : tableDefs).filter(d => OBJECT_FIELDS[d.type] && !ids.has(d.id));
  return [...items.filter(x => OBJECT_FIELDS[x.type]), ...hidden];
}

// Fields of a row taken over by another identifier of its object
function objectFields(row) {
  const out = { objId: row.objId };
  for (const f of ['builtinKey', ...OBJECT_FIELDS[row.type]]) if (row[f] !== undefined) out[f] = row[f];
  return out;
}

// Backend object names of the custom objects: `_<class>_<n>`, the class set by the type, assumptions or
// kind and (Tab 3) order, `n` counted per workspace and class and never reused, so that the objects of
// different browsers created alike are the same backend object (sharing its cached results)
const OBJ_SEQ_KEY = 'qc_obj_seq';

function objectClass(ws, type, row) {
  let cls = type === 'operator' ? ((row.kind || 'boson') === 'boson' ? 'bos' : 'fer')
    : row.isPositive ? 'pos' : row.isNonnegative ? 'nn' : row.isInteger ? 'int' : row.isReal ? 're' : 'c';
  const order = ws === 'tab3' && !(type === 'operator' && cls === 'fer') ? orderText(row.order) : '0';
  if (order !== '0') cls += `_o${order.replace(/-/g, 'm').replace(/\W/g, '_')}`;
  return cls;
}

function allocObjId(ws, cls) {
  const seq = JSON.parse(localStorage.getItem(OBJ_SEQ_KEY) || '{}');
  const own = seq[ws] || (seq[ws] = {});
  const re = new RegExp(`^_${cls}_(\\d+)$`);
  const used = objectEntries(ws).map(r => +(re.exec(r.objId || '') || [0, 0])[1]);
  const n = Math.max(own[cls] || 0, ...used) + 1;
  own[cls] = n;
  localStorage.setItem(OBJ_SEQ_KEY, JSON.stringify(seq));
  return `_${cls}_${n}`;
}

// Identifiers of the saved expressions (table rows and kept definitions) referring to the entries `ids`
function savedUsers(ws, ids) {
  const items = getWorkspaceArray(ws);
  const defs = { ...getWorkspaceDefs(ws), ...Object.fromEntries(items.map(x => [x.id, x])) };
  return Object.values(defs).filter(d => d.type === 'named_expr' && Object.values(d.refs || {}).some(id => ids.has(id)))
    .map(d => (items.find(x => x.id === d.id)?.name ? `'${d.name}'` : 'an unnamed one'));
}

// Message refusing a change other than the identifier and notes of an entry used by saved expressions ('' if unused)
function usedEntryMessage(ws, row) {
  const ids = new Set(row.objId ? objectEntries(ws).filter(r => r.objId === row.objId).map(r => r.id) : [row.id]);
  const users = [...new Set(savedUsers(ws, ids))];
  return users.length ? `'${row.name || row.displayName}' is used by the saved expression${users.length > 1 ? 's' : ''} ${users.join(', ')}: `
    + 'only its identifier and notes can be changed.' : '';
}

// Row of a further identifier of a preset without symbol row (t, g, n_m, the initial operators)
function presetAliasRow(preset, name, id, notes) {
  const row = { id, type: 'preset', aliasOf: preset.preset, name, displayName: preset.displayName, notes: notes || preset.notes };
  if (preset.modeIndex !== undefined) row.modeIndex = preset.modeIndex;
  return row;
}

// Row (or preset row) of the object displayed by the LaTeX key `key` or as the preset `presetKey`,
// other than the object `exceptObjId`, or null
function objectOf(ws, key, presetKey, exceptObjId = null) {
  const preset = presetKey && ws === 'tab3' ? presetRow(presetKey) : null;
  return objectEntries(ws).find(x => x.latexKey === key && x.objId !== exceptObjId)
    || (preset && !(exceptObjId && preset.objId === exceptObjId) ? preset : null);
}

// Sets fields of an object on all its rows (and hidden definitions); undefined fields are removed
function updateObject(ws, objId, fields) {
  for (const row of objectEntries(ws)) {
    if (row.objId !== objId) continue;
    for (const [k, v] of Object.entries(fields)) {
      if (v === undefined) delete row[k];
      else row[k] = v;
    }
  }
}

// Backend check of new names and display texts of a workspace:
// { errors (per name, '' if valid), keys (LaTeX keys per text), presets (preset of each key, '' if none) }
async function checkSymbols(ws, names, latex = []) {
  try {
    const data = await postJson('/api/names/check',
      { names, latex, workspace: ws === 'tab3' ? 'tab3' : 'tab2' }, 'Name check failed');
    return { errors: data.errors, keys: data.latex_keys, presets: data.latex_presets };
  } catch (e) {
    return { errors: names.map(() => e.message), keys: null, presets: null, failure: e.message };
  }
}

// Rows for new symbols and operators [{ type ('symbol' default), name, displayName, flags or kind,
// order, notes }] of a workspace (not added): a display whose LaTeX belongs to an object or preset of
// the same type (and kind) makes the row another identifier of it (with its fields). Returns
// { rows: [{ row, alias }], error (and the name of the spec at fault) }; with `skipInvalid`, the
// specs refused are left out instead
async function newObjectRows(ws, specs, skipInvalid = false) {
  const chk = await checkSymbols(ws, specs.map(s => s.name), specs.map(s => s.displayName || s.name));
  if (chk.failure) return { rows: [], error: chk.failure };
  const rows = [];
  for (const [k, spec] of specs.entries()) {
    const type = spec.type || 'symbol';
    const disp = spec.displayName || spec.name;
    const id = `${Date.now()}_${k}`;
    const key = chk.keys[k];
    const other = rows.map(r => r.row).find(r => r.latexKey === key) || objectOf(ws, key, chk.presets[k]);
    const error = chk.errors[k] || (other && !canJoin(type, spec.kind || 'boson', other) ? latexTakenMessage(disp, other) : '');
    if (error) {
      if (skipInvalid) continue;
      return { rows: [], error, name: spec.name };
    }
    if (other?.type === 'preset') {
      rows.push({ row: presetAliasRow(other, spec.name, id, spec.notes), alias: other });
      continue;
    }
    const row = { ...spec, id, type, displayName: disp };
    Object.assign(row, other ? objectFields(other) : { objId: allocObjId(ws, objectClass(ws, type, row)), latexKey: key });
    rows.push({ row, alias: other });
  }
  return { rows, error: '' };
}

// Gives every symbol and operator row of the tables (and hidden definitions) its object id, display and LaTeX key
async function syncObjectKeys() {
  for (const ws of ['tab2', 'tab3']) {
    const rows = objectEntries(ws);
    rows.forEach(r => {
      if (!r.objId) r.objId = r.builtinKey || allocObjId(ws, objectClass(ws, r.type, r));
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

// Marks the preset rows of tables saved before the presets had their key, and adds the missing presets
// out of the table (with an empty identifier if their name is taken)
function ensureWmPresets() {
  const free = x => !x.preset;
  for (const def of DEFAULT_WM_TABLE_ITEMS) {
    const own = presetRow(def.preset);
    if (own) {
      // the presets keep their general definitions
      if (def.builtinKey) for (const f of SYMBOL_FLAG_KEYS) own[f] = def[f];
      continue;
    }
    let row = wmTableItems.find(x => free(x) && x.id === def.id && x.type === def.type);
    if (!row && def.type === 'evolved_op') row = wmTableItems.find(x => free(x) && x.type === 'evolved_op' && x.modeIndex === def.modeIndex);
    if (!row && def.builtinKey) {
      row = wmTableItems.find(x => free(x) && x.type === 'symbol' && x.name === def.name && (!x.builtinKey || x.builtinKey === def.builtinKey))
        || wmTableItems.find(x => free(x) && x.builtinKey === def.builtinKey);
      if (row && !row.builtinKey) Object.assign(row, { builtinKey: def.builtinKey, objId: def.objId, latexKey: undefined });
    }
    if (row) {
      row.preset = def.preset;
      if (def.builtinKey) for (const f of SYMBOL_FLAG_KEYS) row[f] = def[f];
      continue;
    }
    row = { ...deepClone(def), offTab: true };
    if (wmTableItems.some(x => x.name === def.name)) row.name = '';
    wmTableItems.push(row);
  }
}

let tableItems = JSON.parse(localStorage.getItem('qc_table_items_en') || 'null');
if (!tableItems || !tableItems.length) tableItems = deepClone(DEFAULT_TABLE_ITEMS);
let wmTableItems = JSON.parse(localStorage.getItem('qc_wm_table_items_en') || 'null');
if (!wmTableItems || !wmTableItems.length) wmTableItems = deepClone(DEFAULT_WM_TABLE_ITEMS);
// the multimode presets A, N_t of former tables are no longer entries
wmTableItems = wmTableItems.filter(x => x.type !== 'mm_op');
for (const [id, d] of Object.entries(wmTableDefs)) if (d.type === 'mm_op') delete wmTableDefs[id];
ensureWmPresets();
saveTableItemsToStorage();
saveWmTableItemsToStorage();

// Custom operators of tables saved before the operators had their object ids: the backend drops
// the expressions it holds with the former operator objects
for (const ws of ['tab2', 'tab3']) {
  const rows = [...(ws === 'tab3' ? wmTableItems : tableItems), ...Object.values(getWorkspaceDefs(ws))]
    .filter(x => x.type === 'operator' && !x.objId);
  rows.forEach(x => { x.objId = `o${x.id}`; });
  if (rows.length) {
    saveWorkspaceToStorageOnly(ws);
    clearSavedVariables(ws);
  }
}

// Definitions of a workspace's entries for the backend: the table entries and those left the table
// but referenced by saved expressions (`hidden`, also the entries without identifier: found only by
// the saved expressions referencing them, by id)
function extractWorkspaceDefinitions(ws) {
  const isWm = (ws === 'tab3');
  const items = isWm ? wmTableItems : tableItems;
  const inTable = new Set(items.map(x => x.id));
  // entries left the table first, so that a table entry of the same name takes precedence
  const entries = [...Object.values(getWorkspaceDefs(ws)).filter(d => !inTable.has(d.id)), ...items];
  const head = x => ({ id: x.id, hidden: !inTable.has(x.id) || !x.name });

  const symbols = entries.filter(x => x.type === 'symbol').map(s => ({
    ...head(s),
    obj_id: s.objId || null,
    name: s.name || `_${String(s.id).replace(/\W/g, '_')}`,
    display_name: s.displayName || s.name,
    is_real: !!s.isReal,
    is_integer: !!s.isInteger,
    is_nonnegative: !!s.isNonnegative,
    is_positive: !!s.isPositive,
    order: orderText(s.order),
    builtin_key: s.builtinKey || null
  }));

  const operators = entries.filter(x => ['operator', 'evolved_op', 'preset'].includes(x.type)).map(op => {
    const base = { ...head(op), type: op.type, name: op.name || '' };
    if (op.type === 'operator') {
      const kind = op.kind || 'boson';
      return { ...base, kind, obj_id: op.objId || null, display_name: op.displayName || op.name,
        order: kind === 'boson' ? orderText(op.order) : '0' };
    }
    return { ...base, key: op.preset || op.aliasOf || null, mode_index: op.type === 'evolved_op' ? op.modeIndex : null,
      display_name: op.displayName || op.name };
  });

  // all definitions of the built-in table; only those in the table carry their name
  const visible = Object.fromEntries(items.filter(x => x.type === 'named_expr' && x.name).map(x => [x.id, x]));
  const namedExprs = Object.values({ ...getWorkspaceDefs(ws), ...visible }).filter(ne => ne.type === 'named_expr').map(ne => ({
    id: ne.id,
    name: visible[ne.id] ? ne.name : null,
    source_input: ne.sourceInput,
    refs: ne.refs || {},
    has_stored: storedObject(ne.id) !== null,
    order: orderText(ne.order, null),
    leading_order: orderText(ne.leadingOrder),
    assertion: ne.assertion || null,
    cascade: ne.cascade || null,
    process: ne.process || null,
    single_mode: ne.single_mode === true,
    degenerate: ne.degenerate === true,
    has_default_ops: itemHasDefaultOps(ne)
  }));

  return { symbols, operators, namedExprs };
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

// Drops the saved expressions the backend keeps for this browser's Tab 2 / Tab 3 table, except the
// definitions `keep` (also called while the page loads, before ui.js: plain fetch)
async function clearSavedVariables(ws, keep = []) {
  try {
    const res = await fetch('/api/variables/clear', { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ workspace: ws, keep }) });
    if (!res.ok) throw new Error('Clearing failed');
  } catch (e) {
    console.error('Failed to clear the saved expressions:', e);
  }
}

async function resetTableDefaults(ws) {
  const isWm = ws === 'tab3', tab = isWm ? 'Tab 3' : 'Tab 2';
  if (!confirm(`Reset the ${tab} table to its default entries?`)) return;
  if (isWm) {
    wmTableItems = deepClone(DEFAULT_WM_TABLE_ITEMS);
    presetRow('pm').offTab = !getWmMismatch();
  } else {
    tableItems = deepClone(DEFAULT_TABLE_ITEMS);
  }
  saveWorkspaceToStorage(ws);
  await clearSavedVariables(ws);
  await syncObjectKeys();
  showToast(`${tab} table reset to defaults.`);
}

// The phase mismatch Δk is shown in the table while the phase mismatch is arbitrary
function onWmMismatchChange() {
  const pmRow = presetRow('pm');
  const show = getWmMismatch();
  if (pmRow && !!pmRow.offTab === show) {
    pmRow.offTab = !show;
    showToast(show ? 'Phase mismatch: Δk shown in the table.' : 'Phase matched: Δk hidden from the table.');
  }
  saveWmTableItemsToStorage();
  onWmPresetChange();
}

// Gives every preset variable its default identifier, taken (after confirmation) from any other entry holding it
function restoreDefaultNames() {
  ensureWmPresets();
  const changed = DEFAULT_WM_TABLE_ITEMS.filter(def => presetRow(def.preset).name !== def.name);
  const taken = changed.map(def => def.name).filter(n => wmTableItems.some(x => x.name === n));
  if (taken.length && !confirm(`The identifiers ${taken.map(n => `'${n}'`).join(', ')} are used by other entries, which will lose them. Continue?`)) return;
  for (const def of changed) {
    const row = presetRow(def.preset);
    vacateName(wmTableItems, def.name, row.id);
    row.name = def.name;
  }
  saveWorkspaceToStorage('tab3');
  showToast(changed.length ? `Default identifiers restored (${changed.length}).` : 'All preset variables have their default identifiers.');
}


// Errors ('' if valid) of names as identifiers of new table entries of a workspace, from the backend
async function nameErrors(names, ws) {
  return (await checkSymbols(ws, names)).errors;
}

async function nameError(name, ws) {
  return (await nameErrors([name], ws))[0];
}


// LocalStorage Persistence Helpers
// Ids of the saved-expression definitions of a definition table
function namedDefIds(defs) {
  return Object.values(defs).filter(d => d.type === 'named_expr').map(d => d.id);
}

// The backend drops at once the saved expressions whose definitions left the table and are no longer referenced
function pruneSavedVariables(ws, before, defs) {
  const keep = namedDefIds(defs), kept = new Set(keep);
  if (before.some(id => !kept.has(id))) clearSavedVariables(ws, keep);
}

function saveTableItemsToStorage() {
  const before = namedDefIds(tableDefs);
  tableDefs = reachableDefs(tableItems, tableDefs);
  pruneSavedVariables('tab2', before, tableDefs);
  localStorage.setItem('qc_table_items_en', JSON.stringify(tableItems));
  localStorage.setItem('qc_table_defs_en', JSON.stringify(tableDefs));
  pruneStoredObjects();
}

function saveWmTableItemsToStorage() {
  const before = namedDefIds(wmTableDefs);
  wmTableDefs = reachableDefs(wmTableItems, wmTableDefs);
  pruneSavedVariables('tab3', before, wmTableDefs);
  localStorage.setItem('qc_wm_table_items_en', JSON.stringify(wmTableItems));
  localStorage.setItem('qc_wm_table_defs_en', JSON.stringify(wmTableDefs));
  pruneStoredObjects();
}

function saveWorkspaceToStorageOnly(ws) {
  if (ws === 'tab3') saveWmTableItemsToStorage(); else saveTableItemsToStorage();
}

