// ====================================================
// tables.js - Table Rendering Engine & Interactive Modals
// ====================================================
function renderWorkspaceTable(ws) {
  const isWm = (ws === 'tab3');
  const tbody = document.getElementById(isWm ? 'wmTableBody' : 'symbolTableBody');
  if (!tbody) return;
  tbody.innerHTML = '';

  const items = isWm ? wmTableItems : tableItems;
  const inputId = isWm ? 'wm-input' : 'pf-input';
  if (isWm) renderPresetTable();
  const shown = items.filter(x => !x.offTab);

  if (!shown.length) {
    const emptyMsg = isWm
      ? 'No entries shown. Open "Preset Variables" to show a preset or use "Add Variable" to create an entry.'
      : 'No defined symbols or operators. Click "Add Variable" in the top-right to create one.';
    tbody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-secondary);">${emptyMsg}</td></tr>`;
    return;
  }

  const curProcess = getWmProcess();
  const orderVal = parseInt(getWmOrderValue());
  const isDegenerate = getWmDegenerate();

  // Tab 2 badges span the full cell width
  const badge = (cls, text, full = !isWm) => `<span class="badge ${cls}${full ? ' badge-full' : ''}">${text}</span>`;
  const sameAs = (others, label) => (others.length ? `\nSame ${label} as: ${others.map(x => x.name).join(', ')}` : '');
  const sameObject = item => items.filter(x => x.type === item.type && x.objId && x.objId === item.objId && x.id !== item.id);

  shown.forEach(item => {
    const tr = document.createElement('tr');
    tr.dataset.id = item.id;

    const isPm = item.builtinKey === 'pm' || item.name === 'pm';
    let typeBadge = '';
    let attrOrDef = '';
    let dispCell = `<td><span class="cell-text">${escapeHtml(item.displayName || item.name)}</span></td>`;
    let notesStr = item.notes ? escapeHtml(item.notes) : '<span style="color: var(--text-secondary);">&ndash;</span>';

    if (item.type === 'symbol') {
      typeBadge = badge('badge-info', 'Commutative Symbol');
      if (isPm) {
        attrOrDef = 'Phase mismatch parameter (Real)';
        notesStr = item.notes ? escapeHtml(item.notes) : 'Phase mismatch parameter (&Delta;k)';
      } else if (item.builtinKey === 'nlc' || item.name === 'nlc') {
        attrOrDef = 'Nonlinear coupling coefficient (χ): Non-negative, Real';
      } else {
        const attrs = [];
        if (item.isReal) attrs.push('Real');
        if (item.isInteger) attrs.push('Integer');
        if (item.isNonnegative) attrs.push('Non-negative');
        if (item.isPositive) attrs.push('Positive');
        attrOrDef = attrs.length ? attrs.join(', ') : 'Complex';
        if (item.builtinKey) attrOrDef = `Coherent amplitude (built-in, fixed order): ${attrOrDef}`;
        attrOrDef += sameAs(sameObject(item), 'symbol');
      }
    } else if (item.type === 'operator') {
      const isBoson = item.kind === 'boson';
      const kindName = isBoson ? 'Boson' : 'Fermion';
      typeBadge = badge(isBoson ? 'badge-success' : 'badge-warning', `${kindName} ${isWm ? 'Mode' : 'Operator'}`);
      attrOrDef = `${isWm ? 'Custom' : 'Single'} ${kindName} Mode`;
      attrOrDef += sameAs(sameObject(item), 'operator');
    } else if (item.type === 'preset') {
      const isOp = item.modeIndex !== undefined;
      typeBadge = badge(isOp ? 'badge-success' : 'badge-info', isOp ? 'Initial Operator' : 'Commutative Symbol', false);
      attrOrDef = item.notes;
      const key = item.preset || item.aliasOf;
      attrOrDef += sameAs(items.filter(x => x.id !== item.id && x.name && (x.preset === key || x.aliasOf === key)), isOp ? 'operator' : 'symbol');
    } else if (item.type === 'evolved_op') {
      typeBadge = badge('badge-success', 'Evolved Operator', false);
      const modeLabels = ['Pump (mode 0)', 'Signal (mode 1)', 'Idler (mode 2)'];
      attrOrDef = `${modeLabels[item.modeIndex] || 'Boson Mode'} at t`;
    } else if (item.type === 'named_expr') {
      typeBadge = item.assertion ? badge('badge-asserted', 'Asserted Expression') : badge('badge-gray', 'Saved Expression');
      dispCell = `<td style="text-align: center; color: var(--text-secondary);"><span class="cell-text">&ndash;</span></td>`;

      if (isWm) {
        attrOrDef = item.assertion
          ? `[Asserted: ${assertionConds(item.assertion, itemProcess(item, curProcess), item.single_mode === true).join(', ')}]\n${item.sourceInput}`
          : item.sourceInput;
        if (item.cascade) attrOrDef = `[Cascaded: further time ${item.cascade.symbol}]\n` + attrOrDef;

        const { process: itemProc, singleMode: isSmMismatch, degeneracy: isDegMismatch } = presetConflicts(item);
        if (itemProc || isSmMismatch || isDegMismatch) {
          tr.classList.add('row-danger');
          if (itemProc) {
            const itemProcLabel = PROCESS_LABELS[itemProc] || itemProc;
            const curProcLabel = PROCESS_LABELS[curProcess] || curProcess;
            typeBadge += ` <span class="badge badge-danger" title="Created under ${itemProcLabel}, incompatible with current preset!">process conflict</span>`;
            attrOrDef = `[WARNING: Mixing Process Inconsistency]\nCreated under ${itemProcLabel}, but current mixing process is ${curProcLabel}.\n\n` + attrOrDef;
          }
          if (isSmMismatch) {
            typeBadge += ` <span class="badge badge-danger" title="Created under Single Mode, incompatible with current Multimode preset!">single-mode conflict</span>`;
            attrOrDef = `[WARNING: Single Mode Inconsistency]\nCreated under Single Mode (n_m=1), but current preset is Multimode.\n\n` + attrOrDef;
          }
          if (isDegMismatch) {
            const itemDeg = item.degenerate === true;
            const lbl = d => (d ? 'Degenerate' : 'Non-degenerate');
            typeBadge += ` <span class="badge badge-danger" title="Created under ${lbl(itemDeg)} Single Mode, incompatible with the current ${lbl(isDegenerate)} Single Mode preset!">degeneracy conflict</span>`;
            attrOrDef = `[WARNING: Single-Mode Degeneracy Inconsistency]\nCreated under ${lbl(itemDeg)} Single Mode, but current preset is ${lbl(isDegenerate)} Single Mode.\n\n` + attrOrDef;
          }
        } else if (isOrder(item.order) && !isNaN(orderVal) && orderValue(item.order) < orderVal) {
          tr.classList.add('row-warning');
        }
      } else {
        attrOrDef = item.sourceInput;
      }
    }

    let rowNote = item.notes || (isPm ? 'Phase mismatch parameter (Δk)' : '');
    // identifiers of the saved expression renamed, deleted or overwritten in the table since
    const removed = item.type === 'named_expr' ? removedRefs(item, items)
      .map(n => `The original identifier of "${n}" has been removed`) : [];
    if (removed.length) {
      const html = removed.map(m => `<span class="cell-removed-ref">${escapeHtml(m)}</span>`).join('<br>');
      notesStr = item.notes ? `${escapeHtml(item.notes)}<br>${html}` : html;
      rowNote = [item.notes, ...removed].filter(Boolean).join('\n');
    }
    if (!item.name) rowNote = [rowNote, 'The identifier has been given to another entry.'].filter(Boolean).join('\n');
    const hint = item.preset ? 'click to view details or rename' : (isWm ? 'click to view details or edit' : 'click to edit');
    attachRowTooltip(tr, attrOrDef, `${hint}\nright-click for more options`, rowNote);
    const removeBtn = item.preset
      ? `<button class="btn btn-secondary btn-sm" title="Hide this preset variable from the table (shown again from Preset Variables)" onclick="setPresetInTab('${item.id}', false)">Hide</button>`
      : `<button class="btn btn-secondary btn-sm" style="color:var(--danger);" title="Delete this entry from the table" onclick="deleteItem('${item.id}', '${ws}')">Delete</button>`;

    tr.innerHTML = `
      <td class="cell-center">${typeBadge}</td>
      <td><span class="cell-text"><strong>${escapeHtml(item.name)}</strong></span></td>
      ${dispCell}
      <td><span class="cell-text">${notesStr}</span></td>
      <td class="cell-center">
        <div class="btn-group" style="justify-content: center; gap: 0.35rem; flex-wrap: nowrap;">
          <button class="btn btn-secondary btn-sm" title="Insert identifier into expression input at cursor position" onclick="insertIntoInput('${inputId}', '${escapeHtml(item.name)}')"${item.name ? '' : ' disabled'}>Insert</button>
          ${removeBtn}
        </div>
      </td>
    `;

    makeRowDraggable(tr, ws);

    tr.addEventListener('click', (e) => {
      if (e.target.closest('button, input, select, .badge-editable')) return;
      if (didDragRow) return;
      const selection = window.getSelection();
      if (selection && selection.toString().trim().length > 0) return;
      editItem(item.id, ws);
    });

    tr.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      showContextMenu(e, item, ws);
    });

    tbody.appendChild(tr);
  });
}

function insertIntoInput(inputId, str) {
  const input = document.getElementById(inputId);
  const pos = input.selectionStart || input.value.length;
  input.value = input.value.substring(0, pos) + str + input.value.substring(pos);
  input.focus();
  input.selectionStart = input.selectionEnd = pos + str.length;
}

const ITEM_DETAIL_TYPE_LABELS = {
  symbol: 'Commutative Symbol',
  named_expr: 'Saved Expression (Named Variable)'
};

function renderItemDetailsTable(item, tbodyEl, ws) {
  if (!tbodyEl || !item) return;
  tbodyEl.innerHTML = '';

  const curProcess = getWmProcess();
  const curDc = getWmDc();
  const curSingleMode = getWmSingleMode();
  const curDegenerate = getWmDegenerate();
  const conflicts = presetConflicts(item);
  const curOrderRaw = parseInt(getWmOrderValue());
  const curOrder = isNaN(curOrderRaw) ? 1 : curOrderRaw;
  const curMismatch = getWmMismatch();

  const ANY_BADGE = '<span class="badge badge-gray">any</span> <span class="details-note"></span>';
  const EXACT_BADGE = '<span class="badge badge-gray">any</span> <span class="details-note">(Exact)</span>';
  const AUTO_NOTE = ' <span class="details-note">(auto-update)</span>';
  const editableOrderBadge = (leadOrd) =>
    `<span class="badge badge-gray badge-editable" title="Click text or badge to edit leading order" onclick="startLeadingOrderInlineEdit(event, '${item.id}', '${ws}')">${leadOrd} <span class="details-note" style="margin-left: 4px; font-size: 0.75rem;">✏️</span></span>`;
  const itemOrder = orderText(item.order);
  // initial / evolved operators: the driving mode is of order -1
  const isDrive = item.modeIndex === (curDc ? 0 : 2);
  const modeLeadingOrder = `<span class="badge badge-gray">${isDrive ? -1 : 0}</span> <span class="details-note">${isDrive ? '(Strong driving mode)' : '(Weak signal/idler mode)'}</span>`;

  const rows = [];
  function addRow(label, htmlVal) {
    rows.push(`
      <tr>
        <td style="padding: 6px 10px; background: #f8fafc; width: 140px; font-weight: 600; color: #475569; border-bottom: 1px solid #e2e8f0; white-space: nowrap;">${label}</td>
        <td style="padding: 6px 10px; border-bottom: 1px solid #e2e8f0; color: var(--text-primary);">${htmlVal}</td>
      </tr>
    `);
  }

  // 1. Object Type / Class
  let typeDesc = item.assertion ? 'Asserted Expression (Named Variable)' : (ITEM_DETAIL_TYPE_LABELS[item.type] || '');
  if (item.type === 'operator') typeDesc = item.kind === 'boson' ? 'Boson Field Operator' : 'Fermion Field Operator';
  else if (item.type === 'preset') typeDesc = item.modeIndex !== undefined ? 'Initial Operator (t = 0)' : 'Commutative Symbol';
  else if (item.type === 'evolved_op') typeDesc = (curProcess === 'fwm') ? 'Evolved Operator (Four-Wave Mixing)' : 'Evolved Operator (Three-Wave Mixing)';
  addRow('Object Type', `<strong>${escapeHtml(typeDesc)}</strong>`);

  // 2. Preset / Custom Origin
  const isPreset = !!item.preset || !!item.aliasOf || item.type === 'evolved_op' || !!item.builtinKey;
  addRow('Origin', isPreset ? '<span class="badge badge-info">Built-in</span>' : '<span class="badge badge-gray">User-defined</span>');

  if (item.type === 'named_expr' && item.sourceInput) {
    addRow('Source Input', `<code>${escapeHtml(item.sourceInput)}</code>`);
  }

  // read-only assertion configuration of an asserted expression
  if (item.type === 'named_expr' && item.assertion) {
    const cfg = item.assertion;
    const conds = assertionConds(cfg, itemProcess(item, curProcess), item.single_mode === true);
    addRow('Assertions', conds.map(c => `<span class="badge badge-asserted">${escapeHtml(c)}</span>`).join(' ')
      + ` <span class="details-note">(preset order ${escapeHtml(String(cfg.order))}, read-only)</span>`);
    if (cfg.subs && Object.keys(cfg.subs).length) {
      const vals = Object.entries(cfg.subs).map(([k, v]) => `${katex.renderToString(`${(cfg.labels || {})[k] || k} = ${v}`, { throwOnError: false })}`);
      addRow('Assigned Values', `${vals.join(', ')} <span class="details-note">(Output Plot / Evaluation)</span>`);
    }
    if (cfg.cascade) {
      const phases = cfg.cascade.phases.map((ph, k) => `φ${SUB_DIGITS[k]} = ${ph || '0'}`).join(', ');
      addRow('Cascaded System', `<code>${escapeHtml(cfg.cascade.symbol)}</code> <span class="details-note">(${escapeHtml(phases)})</span>`);
    }
  }

  // 3. Accuracy / Order
  if (item.type === 'symbol') {
    addRow('Accuracy (Order)', EXACT_BADGE);
    if (isBuiltinSymbol(item)) {
      const isNlc = item.builtinKey === 'nlc' || item.name === 'nlc';
      addRow('Leading Order', `<span class="badge badge-gray">${isNlc ? wmNlcOrder(curProcess) : 0}</span> <span class="details-note">(Built-in)</span>`);
    } else {
      addRow('Leading Order', editableOrderBadge(itemOrder));
    }
  } else if (item.type === 'operator') {
    addRow('Accuracy (Order)', EXACT_BADGE);
    addRow('Leading Order', item.kind === 'boson'
      ? editableOrderBadge(itemOrder)
      : `<span class="badge badge-gray">${itemOrder}</span> <span class="details-note">(Exact Fermion)</span>`);
  } else if (item.type === 'evolved_op') {
    if (curProcess === 'fwm') {
      // the FWM solution of order 1 is the highest available: pump up to order 2, weak fields up to 1
      const evolvedAccuracy = isDrive ? FWM_EVOLVED_CAPS.strong : FWM_EVOLVED_CAPS.weak;
      const accCls = evolvedAccuracy < curOrder ? 'badge-warning' : 'badge-success';
      addRow('Accuracy (Order)', `<span class="badge ${accCls}">${evolvedAccuracy}</span> <span class="details-note">(auto-update (maximum ${evolvedAccuracy}))</span>`);
    } else {
      const curSolLen = cachedSolverSolLens[`${curProcess}_${curMismatch}`] || 1;
      addRow('Accuracy (Order)', `<span class="badge badge-info">${curSolLen - isDrive - 1}</span>${AUTO_NOTE}`);
    }
    addRow('Leading Order', modeLeadingOrder);
  } else if (item.type === 'preset') {
    addRow('Accuracy (Order)', EXACT_BADGE);
    addRow('Leading Order', item.modeIndex === undefined
      ? '<span class="badge badge-gray">0</span> <span class="details-note">(Built-in)</span>' : modeLeadingOrder);
  } else if (item.type === 'named_expr') {
    if (isOrder(item.order)) {
      addRow('Accuracy (Order)', orderValue(item.order) < curOrder
        ? `<span class="badge badge-warning">${item.order}</span> <span class="details-note">(preset ${curOrder})</span>`
        : `<span class="badge badge-success">${item.order}</span>`);
    } else {
      addRow('Accuracy (Order)', '<span class="badge badge-gray">N/A</span>');
    }
    const leadOrd = orderText(item.leadingOrder);
    addRow('Leading Order', `<span class="badge badge-gray">${leadOrd}</span>`);
  }

  // 4. Mixing Type Attribute
  if (item.type === 'named_expr') {
    if (!itemHasDefaultOps(item)) {
      addRow('Mixing Type', ANY_BADGE);
    } else {
      const itemProc = itemProcess(item, curProcess);
      addRow('Mixing Type', `<span class="badge ${conflicts.process ? 'badge-danger' : 'badge-success'}">${PROCESS_LABELS[itemProc] || itemProc}</span>`);
    }
  } else if (item.type === 'evolved_op') {
    addRow('Mixing Type', `<span class="badge badge-info">${PROCESS_LABELS[curProcess] || curProcess}</span>${AUTO_NOTE}`);
  } else {
    addRow('Mixing Type', ANY_BADGE);
  }

  // 5. Single-Mode Attribute
  const smLabelOf = (isSm, isDeg = false) => (isSm
    ? (isDeg ? 'Degenerate Single-Mode (n_m = 1/2)' : 'Single-Mode (n_m = 1)') : 'Multimode');
  if (item.type === 'named_expr') {
    const isSm = (item.single_mode === true);
    const isDeg = isSm && (item.degenerate === true);
    const smLabel = smLabelOf(isSm, isDeg);
    let smBadge;
    if (conflicts.singleMode || conflicts.degeneracy) {
      smBadge = `<span class="badge badge-danger">${smLabel}</span>`;
    } else if (!isSm && curSingleMode) {
      smBadge = `<span class="badge badge-info">${smLabel}</span> <span class="details-note">(auto-convertible)</span>`;
    } else {
      smBadge = `<span class="badge badge-success">${smLabel}</span>`;
    }
    addRow('Multi/Single Mode', smBadge);
  } else if (item.type === 'evolved_op' || (item.type === 'preset' && item.modeIndex !== undefined)) {
    addRow('Multi/Single Mode', `<span class="badge badge-info">${smLabelOf(curSingleMode, curDegenerate)}</span>${AUTO_NOTE}`);
  } else {
    addRow('Multi/Single Mode', ANY_BADGE);
  }

  tbodyEl.innerHTML = rows.join('');
}

function startLeadingOrderInlineEdit(event, itemId, ws) {
  event.stopPropagation();
  const badgeEl = event.currentTarget;
  if (!badgeEl || badgeEl.tagName === 'INPUT' || badgeEl.querySelector('input')) return;

  const item = getWorkspaceArray(ws).find(x => x.id === itemId);
  if (!item) return;

  const editContainer = document.createElement('span');
  editContainer.style.cssText = 'display: inline-flex; align-items: center; gap: 6px;';

  const input = document.createElement('input');
  // text input: fractions such as 1/2 are kept exact
  input.type = 'text';
  input.inputMode = 'decimal';
  input.placeholder = 'e.g. 1/2';
  input.value = orderText(item.order);
  input.style.cssText = 'width: 70px; padding: 2px 8px; font-size: 0.85rem; font-weight: 600; '
    + 'border: 1px solid var(--primary-color); border-radius: 4px; outline: none; '
    + 'box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.2); background: #fff;';

  const hint = document.createElement('span');
  hint.className = 'details-note';
  hint.textContent = '↵ Enter save / Esc cancel';

  editContainer.appendChild(input);
  editContainer.appendChild(hint);

  let committed = false;

  // an invalid order keeps the input open on Enter and is discarded on blur
  function finish(save, onBlur = false) {
    if (committed) return;
    const parsed = save ? parseOrderInput(input.value) : null;
    if (save && parsed === null) {
      showToast(INVALID_ORDER);
      if (!onBlur) return;
      save = false;
    }
    committed = true;
    if (save) {
      item.order = parsed;

      // Keep the open modal's order input in sync
      if (activeEditItem && activeEditItem.id === item.id) {
        for (const id of ['sym-order', 'op-order']) {
          const el = document.getElementById(id);
          if (el) el.value = item.order;
        }
      }
      saveWorkspaceToStorage(ws); // also re-renders the table
    }
    const detailsBody = document.getElementById(item.type === 'symbol' ? 'sym-details-body' : 'op-details-body');
    if (detailsBody) renderItemDetailsTable(item, detailsBody, ws);
  }

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === 'Escape') {
      e.preventDefault();
      finish(e.key === 'Enter');
    }
  });
  input.addEventListener('blur', () => finish(true, true));

  badgeEl.replaceWith(editContainer);
  input.focus();
  input.select();
}

function onOpKindChanged() {
  const kind = document.getElementById('op-kind')?.value;
  if (!activeEditItem && activeWorkspace === 'tab2') {
    const name = document.getElementById('op-var-name');
    if (name.value === (kind === 'boson' ? 'c' : 'a')) name.value = kind === 'boson' ? 'a' : 'c';
  }
  const opOrderGroup = document.getElementById('op-order-group');
  if (opOrderGroup) {
    opOrderGroup.style.display = (kind === 'boson' && activeWorkspace === 'tab3') ? 'flex' : 'none';
  }
}

// Show the read-only details table of the edited item in a modal (Tab 3 only)
function toggleDetailsGroup(groupId, bodyId, show) {
  const group = document.getElementById(groupId);
  const body = document.getElementById(bodyId);
  if (!group || !body) return;
  group.style.display = show ? 'block' : 'none';
  if (show) renderItemDetailsTable(activeEditItem, body, activeWorkspace);
}

// Show/hide a modal's leading-order input group and initialise its value (also when hidden, so that
// no stale text from a previous edit is read on save)
function toggleOrderGroup(groupId, inputId, show, value) {
  const group = document.getElementById(groupId);
  if (!group) return;
  group.style.display = show ? 'flex' : 'none';
  const input = document.getElementById(inputId);
  if (input) input.value = value;
}

const SYMBOL_FLAG_FIELDS = { isReal: 'sym-real', isInteger: 'sym-integer', isNonnegative: 'sym-nonnegative', isPositive: 'sym-positive' };

function openSymbolModal(itemId, ws) {
  activeWorkspace = ws || 'tab2';
  closeDropdowns();
  const isWm = (activeWorkspace === 'tab3');
  const item = itemId ? getWorkspaceArray(activeWorkspace).find(x => x.id === itemId) : null;
  if (itemId && !item) return;
  activeEditItem = item;

  document.getElementById('symbolModalTitle').textContent = item ? 'Edit Commutative Symbol: ' + item.name : 'New Commutative Symbol';
  document.getElementById('sym-name').value = item ? item.name : '';
  document.getElementById('sym-disp').value = item ? (item.displayName || item.name) : '';
  for (const [key, id] of Object.entries(SYMBOL_FLAG_FIELDS)) {
    document.getElementById(id).checked = !!(item && item[key]);
  }
  document.getElementById('sym-notes').value = (item && item.notes) || '';

  const showOrder = isWm && !(item && isBuiltinSymbol(item));
  toggleOrderGroup('sym-order-group', 'sym-order', showOrder, orderText(item && item.order));
  toggleDetailsGroup('sym-details-group', 'sym-details-body', !!item && isWm);
  document.getElementById('symbolModal').classList.add('active');
}

// Index of another entry already named `name` (other than the edited item), or -1
function findDuplicateIndex(arr, name) {
  return arr.findIndex(x => x.name === name && (!activeEditItem || x.id !== activeEditItem.id));
}

// Adds a new entry at the place of the entry holding its name (index dupIndex), else at the end
function insertEntry(arr, row, dupIndex) {
  arr.splice(dupIndex !== -1 ? dupIndex : arr.length, 0, row);
  vacateName(arr, row.name, row.id);
}

// Updates the edited entry with fields, else adds fields as a new entry (see insertEntry); returns the entry
function putEntry(arr, edited, fields, dupIndex) {
  if (!edited) {
    insertEntry(arr, fields, dupIndex);
    return fields;
  }
  Object.assign(edited, fields);
  vacateName(arr, edited.name, edited.id);
  return edited;
}

const INVALID_ORDER = 'Invalid order: enter an integer, a decimal or a fraction such as 1/2.';

// Leading order from a modal's order input when shown, else the current one (edited in place in the
// details table); null (alerted) if invalid
function readModalOrder(inputId, shown, current) {
  const el = document.getElementById(inputId);
  const order = el && shown ? parseOrderInput(el.value) : orderText(current);
  if (order === null) alert(INVALID_ORDER);
  return order;
}

function confirmOverwrite(name, tabName = '') {
  return confirm(`Identifier '${name}' is already used in the ${tabName ? tabName + ' ' : ''}table. Give it to this entry? The other entry loses it.`);
}

// Renames a table entry; an entry holding the name gives it up after confirmation. Returns whether renamed
async function renameEntry(ws, item, newName) {
  if (newName === item.name) return true;
  const err = await nameError(newName, ws);
  if (err) {
    alert(err);
    return false;
  }
  const arr = getWorkspaceArray(ws);
  if (arr.some(x => x.name === newName && x.id !== item.id) && !confirmOverwrite(newName)) return false;
  vacateName(arr, newName, item.id);
  item.name = newName;
  return true;
}

async function saveSymbol() {
  const name = document.getElementById('sym-name').value.trim();
  const disp = document.getElementById('sym-disp').value.trim() || name;
  const flags = {};
  for (const [key, id] of Object.entries(SYMBOL_FLAG_FIELDS)) {
    flags[key] = document.getElementById(id).checked;
  }
  const notes = document.getElementById('sym-notes').value.trim();
  const isWm = (activeWorkspace === 'tab3');
  const edited = activeEditItem;
  const symOrder = readModalOrder('sym-order', isWm, edited && edited.order);
  if (symOrder === null) return;

  const builtinKey = edited && edited.builtinKey;
  const own = { objId: builtinKey || (edited && edited.objId) || null, ...flags };
  if (builtinKey) own.builtinKey = builtinKey;
  if (isWm) own.order = edited && isBuiltinSymbol(edited) ? orderText(edited.order) : symOrder;
  if (await saveObjectRow(activeWorkspace, 'symbol', null, name, disp, notes, own)) closeModal('symbolModal');
}

// Saves the symbol / operator row of a modal (`own`: the fields of a new object or of the edited
// one): a new row with the LaTeX of an object or preset of the same type (and kind) becomes another
// identifier of it, an edited row cannot take the LaTeX of another object. Returns whether it was saved
async function saveObjectRow(ws, type, kind, name, disp, notes, own) {
  const edited = activeEditItem;
  const chk = await checkSymbols(ws, [name], [disp]);
  if (chk.errors[0]) {
    alert(chk.errors[0]);
    return false;
  }
  const other = objectOf(ws, chk.keys[0], chk.presets[0], edited ? edited.objId : null);
  if (other && (edited || !canJoin(type, kind, other))) {
    alert(latexTakenMessage(disp, other));
    return false;
  }
  if (edited) {
    const norm = (f, v) => (SYMBOL_FLAG_KEYS.includes(f) ? !!v : f === 'order' ? orderText(v) : f === 'kind' ? v || 'boson' : v || '');
    const next = { displayName: disp, ...own };
    const changed = OBJECT_FIELDS[type].some(f => f in next && norm(f, next[f]) !== norm(f, edited[f]));
    const msg = changed && usedEntryMessage(ws, edited);
    if (msg) {
      alert(msg);
      return false;
    }
  }
  const arr = getWorkspaceArray(ws);
  const dupIndex = findDuplicateIndex(arr, name);
  if (dupIndex !== -1 && !confirmOverwrite(name)) return false;
  const id = String(Date.now());
  const oldClass = edited && !edited.builtinKey ? objectClass(ws, type, edited) : null;
  if (other?.type === 'preset') {
    insertEntry(arr, presetAliasRow(other, name, id, notes), dupIndex);
  } else {
    const fields = other ? objectFields(other) : { displayName: disp, latexKey: chk.keys[0], ...own };
    const row = putEntry(arr, edited, edited ? { name, notes, ...fields } : { id, type, name, notes, ...fields }, dupIndex);
    const cls = row.builtinKey ? null : objectClass(ws, type, row);
    if (!other && (!row.objId || (oldClass && cls !== oldClass))) {
      const objId = allocObjId(ws, cls);
      if (row.objId) updateObject(ws, row.objId, { objId });
      row.objId = objId;
    }
    if (!other) updateObject(ws, row.objId, Object.fromEntries(OBJECT_FIELDS[type].map(f => [f, fields[f]])));
  }
  saveWorkspaceToStorage(ws);
  if (other) {
    const isWm = ws === 'tab3';
    const taken = type === 'symbol' ? `; it takes its assumptions${isWm ? ' and order' : ''}` : isWm ? '; it takes its order' : '';
    showToast(`'${name}' is another identifier of the ${other.type === 'preset' ? 'preset ' : ''}${objectLabel(other)} `
      + `'${other.name || other.preset}' (the same LaTeX)${other.type === 'preset' ? '' : taken}.`, 5000);
  }
  return true;
}

function openOperatorModal(defaultKind, itemId, ws) {
  activeWorkspace = ws || 'tab2';
  closeDropdowns();
  const isWm = (activeWorkspace === 'tab3');
  const item = itemId ? getWorkspaceArray(activeWorkspace).find(x => x.id === itemId) : null;
  if (itemId && !item) return;
  activeEditItem = item;

  const isEvolved = !!item && item.type === 'evolved_op';
  const kind = item ? (item.kind || 'boson') : (defaultKind || 'boson');

  let title;
  if (item) title = (isEvolved ? 'Edit Evolved Operator: ' : 'Edit Field Operator: ') + item.name;
  else if (!isWm) title = 'New Boson / Fermion Mode';
  else title = kind === 'boson' ? 'New Boson Operator' : 'New Fermion Operator';
  document.getElementById('operatorModalTitle').textContent = title;

  document.getElementById('op-kind-group').style.display = isEvolved ? 'none' : 'flex';
  if (!isEvolved) document.getElementById('op-kind').value = kind;
  toggleOrderGroup('op-order-group', 'op-order', !isEvolved && isWm && kind === 'boson',
    orderText(item && item.order));

  document.getElementById('op-var-name').value = item ? item.name : (kind === 'boson' ? 'a' : 'c');
  document.getElementById('op-disp').value = item ? (item.displayName || item.name) : '';
  document.getElementById('op-notes').value = (item && item.notes) || '';

  toggleDetailsGroup('op-details-group', 'op-details-body', !!item && isWm);
  document.getElementById('operatorModal').classList.add('active');
}

async function saveOperator() {
  const kind = document.getElementById('op-kind').value;
  const name = document.getElementById('op-var-name').value.trim();
  const disp = document.getElementById('op-disp').value.trim() || name;
  const notes = document.getElementById('op-notes').value.trim();
  const ws = activeWorkspace;
  const edited = activeEditItem;
  const isEvolved = !!edited && edited.type === 'evolved_op';
  const hasOrder = ws === 'tab3' && kind === 'boson' && !isEvolved;
  const opOrder = readModalOrder('op-order', hasOrder, hasOrder && edited ? edited.order : null);
  if (opOrder === null) return;

  if (!isEvolved) {
    const own = { objId: edited ? edited.objId : null, kind, order: hasOrder ? opOrder : undefined };
    if (await saveObjectRow(ws, 'operator', kind, name, disp, notes, own)) closeModal('operatorModal');
    return;
  }
  const nameErr = await nameError(name, ws);
  if (nameErr) {
    alert(nameErr);
    return;
  }
  const msg = disp !== (edited.displayName || edited.name) && usedEntryMessage(ws, edited);
  if (msg) {
    alert(msg);
    return;
  }
  const arr = getWorkspaceArray(ws);
  const dupIndex = findDuplicateIndex(arr, name);
  if (dupIndex !== -1 && !confirmOverwrite(name)) return;
  putEntry(arr, edited, { name, displayName: disp, notes }, dupIndex);
  saveWorkspaceToStorage(ws);
  closeModal('operatorModal');
}

// Render a saved formula preview inside a modal. With time/gain forms (latexT / latexG) a t/g tab
// switcher (`${tabPrefix}-tab-group`, `-tab-t`, `-tab-g`) is shown; otherwise a single formula
// (plus optional remainder) is rendered.
function renderModalFormulaWithTabs(containerEl, tabPrefix, { latexT = null, latexG = null, singleLatex = null, resLatex = null, defaultTab = 't' } = {}) {
  if (!containerEl) return;
  const tabGroupEl = document.getElementById(`${tabPrefix}-tab-group`);
  const tabTBtn = document.getElementById(`${tabPrefix}-tab-t`);
  const tabGBtn = document.getElementById(`${tabPrefix}-tab-g`);

  if (latexT || latexG) {
    if (tabGroupEl) tabGroupEl.style.display = 'flex';

    function showTab(mode) {
      if (tabTBtn) tabTBtn.classList.toggle('active', mode !== 'g');
      if (tabGBtn) tabGBtn.classList.toggle('active', mode === 'g');
      containerEl.innerHTML = '';
      const mathEl = document.createElement('div');
      renderMath((mode === 'g' && latexG) ? latexG : (latexT || latexG || ''), mathEl);
      containerEl.appendChild(mathEl);
    }

    if (tabTBtn) tabTBtn.onclick = () => showTab('t');
    if (tabGBtn) tabGBtn.onclick = () => showTab('g');

    showTab(defaultTab === 'g' && latexG ? 'g' : (latexT ? 't' : 'g'));
    return;
  }

  if (tabGroupEl) tabGroupEl.style.display = 'none';
  containerEl.innerHTML = '';

  if (!singleLatex) {
    containerEl.innerHTML = '<span style="color: var(--text-secondary); font-size: 0.85rem;">No LaTeX preview available</span>';
    return;
  }

  const mathEl = document.createElement('div');
  renderMath(singleLatex, mathEl);
  containerEl.appendChild(mathEl);

  if (resLatex) {
    const resBlock = document.createElement('div');
    resBlock.style.cssText = 'border-top: 1px dashed #cbd5e1; margin-top: 0.45rem; padding-top: 0.45rem;';
    resBlock.innerHTML = '<div style="font-size: 0.75rem; font-weight: 600; color: #475569; margin-bottom: 0.2rem;">Remainder:</div>';
    const mathRes = document.createElement('div');
    renderMath(resLatex, mathRes);
    resBlock.appendChild(mathRes);
    containerEl.appendChild(resBlock);
  }
}

// Tab 3 results saved to the table, by the workspace of the save dialog: the latest result and its
// displayed form; asserted ones keep their configuration
const WM_SAVE_SOURCES = {
  tab3: {
    result: () => (currentWmLatex ? cachedWmResult : null), gain: () => wmUseGain, form: () => wmForm,
    title: 'Save Answer Area Expression (Tab 3)',
    missing: 'Answer area has no evaluated wave-mixing result! Please enter an expression and compute it first.'
  },
  assert: {
    result: () => cachedAssertResult, gain: () => assertUseGain, form: () => assertForm, asserted: true,
    title: 'Save Asserted Expression (Tab 3)', missing: 'No asserted result to save! Please calculate under assertions first.'
  },
  plot: {
    result: () => (plotExprResult?.savable ? plotExprResult : null), gain: () => plotResultGain, form: () => plotResultForm,
    asserted: true, title: 'Save Asserted Expression (Tab 3)',
    missing: 'No asserted result to save! Please calculate under assertions first.'
  }
};

// [time, gain] LaTeX of a result in the shown display form, as saved to the table
const savedLatex = (r, form) => ['latex_t', 'latex_g'].map(k => r[form ? `${k}_${form}` : k]);

async function openSaveAnswerModal(ws) {
  activeWorkspace = ws || 'tab2';
  closeDropdowns();
  const orderInfo = document.getElementById('wm-save-order-info');
  const orderInput = document.getElementById('wm-order');
  const wm = WM_SAVE_SOURCES[activeWorkspace];
  const wmResult = wm && wm.result();

  let title, preview;
  if (activeWorkspace === 'tab1') {
    if (!currentSingleMode.latex) {
      alert('Answer area has no evaluated single-mode result! Please compute an expression first.');
      return;
    }
    title = 'Import Single-Mode Result to Tab 2 as PF';
    preview = { singleLatex: currentSingleMode.latex };
  } else if (wm) {
    if (!wmResult) {
      alert(wm.missing);
      return;
    }
    const form = wm.form();
    if (form) {
      try {
        await Promise.all([false, true].map(g => resultLatex(wmResult, g, form)));
      } catch (err) {
        alert(err.message);
        return;
      }
    }
    title = wm.title;
    const [latexT, latexG] = savedLatex(wmResult, form);
    preview = { latexT, latexG, defaultTab: wm.gain() ? 'g' : 't' };
  } else {
    if (!currentPfLatex) {
      alert('Answer area has no evaluated PF result! Please enter an expression and compute it first.');
      return;
    }
    title = 'Save Answer Area PF as Variable (Tab 2)';
    preview = { singleLatex: currentPfLatex, resLatex: currentPfRemainderLatex || null };
  }

  document.getElementById('saveAnswerModalTitle').textContent = title;
  document.getElementById('ne-name').value = '';
  document.getElementById('ne-notes').value = '';

  if (!wm) {
    if (orderInfo) orderInfo.style.display = 'none';
  } else if (orderInfo && orderInput) {
    orderInfo.style.display = 'block';
    const { leading_order: leadingOrd, process: curProc, single_mode: isSingleMode, degenerate: isDeg } = wmResult;
    const procLabel = PROCESS_LABELS[curProc] || curProc;
    const modeLabel = isSingleMode ? (isDeg ? 'Degenerate Single Mode' : 'Single Mode') : 'Multimode';
    // accuracy order of the result (from the product rule; may fall below the preset when
    // referenced variables of insufficient order were used)
    const presetOrd = parseInt(orderInput.value);
    const resOrd = wmResult.order;
    const lowered = !isNaN(presetOrd) && orderValue(resOrd) < presetOrd ? ` (below preset ${presetOrd})` : '';
    document.getElementById('wm-save-order-val').textContent = `${resOrd}${lowered} (Leading Order: ${leadingOrd}) | ${procLabel} | ${modeLabel}`;
  }

  renderModalFormulaWithTabs(document.getElementById('ne-expr-preview'), 'save', preview);
  document.getElementById('saveAnswerModal').classList.add('active');
}

// Inserts a named expression of a new definition id; an entry holding the name gives it up after
// confirmation. Returns the entry, or null if the user declined.
function upsertNamedItem(arr, name, fields, tabName = '') {
  const dupIndex = arr.findIndex(x => x.name === name);
  if (dupIndex !== -1 && !confirmOverwrite(name, tabName)) return null;
  const entry = { id: String(Date.now()), type: 'named_expr', name, displayName: '', ...fields };
  insertEntry(arr, entry, dupIndex);
  showToast(`Expression saved as variable '${name}'${tabName ? ` in ${tabName}` : ''}.`);
  return entry;
}

// Saves a result whose input is the identifier of a table entry as a further identifier of that entry
// (symbol, operator, preset or saved expression). Returns whether saved
function saveIdentifier(ws, target, name, notes) {
  const arr = getWorkspaceArray(ws);
  if (target.name === name) {
    alert(`'${name}' is already the identifier of this entry.`);
    return false;
  }
  const dupIndex = arr.findIndex(x => x.name === name);
  if (dupIndex !== -1 && !confirmOverwrite(name)) return false;
  const id = String(Date.now());
  let row;
  if (target.type === 'named_expr') {
    row = { ...deepClone(target), id, name, notes };
    const stored = storedObject(target.id);
    if (stored) keepStoredObjects({ [id]: stored });
  } else if (target.type === 'preset' || target.type === 'evolved_op') {
    row = presetAliasRow(target.aliasOf ? presetRow(target.aliasOf) : target, name, id, notes);
  } else {
    row = { id, type: target.type, name, notes, ...objectFields(target) };
  }
  insertEntry(arr, row, dupIndex);
  saveWorkspaceToStorage(ws);
  showToast(`'${name}' is another identifier of '${target.name}'.`);
  return true;
}

async function saveAnswerExpression() {
  const name = document.getElementById('ne-name').value.trim();
  const notes = document.getElementById('ne-notes').value.trim();

  const nameErr = await nameError(name, WM_SAVE_SOURCES[activeWorkspace] ? 'tab3' : 'tab2');
  if (nameErr) {
    alert(nameErr);
    return;
  }

  if (activeWorkspace === 'tab1') {
    // the product as the backend built it; its operator and unknown exponents (nonnegative
    // integers) missing from the Tab 2 table are created
    const { source: smSource, operator: opName, kind: type, unknowns } = currentSingleMode.pat;
    const missing = n => !tableItems.some(x => x.name === n);
    const specs = [
      ...(missing(opName) ? [{ type: 'operator', kind: type, name: opName, displayName: opName, notes: '' }] : []),
      ...unknowns.filter(missing).map(n => ({ name: n, displayName: n, isReal: false, isInteger: true,
        isNonnegative: true, isPositive: false, notes: 'Exponent of a single-mode result' }))];
    const res = await newObjectRows('tab2', specs);
    if (res.error) {
      alert(`Cannot import '${res.name || opName}' to the Tab 2 table: ${res.error}`);
      return;
    }
    const created = res.rows.map(r => r.row);
    const entry = upsertNamedItem(tableItems, name, {
      sourceInput: smSource,
      refs: namedRefs(smSource, [...tableItems, ...created]),
      latex: currentSingleMode.latex,
      notes: notes
    }, 'Tab 2');
    if (!entry) return;
    tableItems.push(...created);

    saveWorkspaceToStorage('tab2');
    closeModal('saveAnswerModal');
    return;
  }

  const wm = WM_SAVE_SOURCES[activeWorkspace];
  const ws = wm ? 'tab3' : activeWorkspace;
  const arr = getWorkspaceArray(ws);
  // an input that is the identifier of an entry (not asserted, no cascaded stage) gives it a further identifier
  const res = wm && wm.result();
  const source = ((wm ? res.sourceInput : currentPfSourceInput) || '').trim();
  const target = (!wm || (!wm.asserted && !res.ctx?.cascade)) && source && arr.find(x => x.name === source);
  if (target) {
    if (saveIdentifier(ws, target, name, notes)) closeModal('saveAnswerModal');
    return;
  }
  let entry, resultId;
  if (wm) {
    const r = wm.result();
    const [latexT, latexG] = savedLatex(r, wm.form());
    resultId = r.result_id;
    // the cascaded stage of a result without assertions is kept with it (with the preset order)
    const ownCascade = !wm.asserted && r.ctx && r.ctx.cascade
      ? { ...cascadeConfig(r.ctx.cascade), order: r.ctx.orderVal } : null;
    const cascade = wm.asserted ? (r.assertion && r.assertion.cascade) : ownCascade;
    entry = upsertNamedItem(arr, name, {
      ...(wm.asserted ? { assertion: r.assertion } : {}),
      ...(ownCascade ? { cascade: ownCascade } : {}),
      sourceInput: r.sourceInput,
      // with the symbols of the cascaded stage, rebuilt with the assertions
      refs: namedRefs([r.sourceInput, ...(cascade ? [cascade.symbol, ...cascade.phases] : [])].join(' '), arr),
      latex_t: latexT,
      latex_g: latexG,
      order: r.order,
      leadingOrder: r.leading_order,
      process: r.process,
      single_mode: r.single_mode,
      degenerate: r.degenerate,
      hasDefaultOps: !!r.has_default_ops,
      notes: notes
    });
  } else {
    resultId = currentPfResultId;
    entry = upsertNamedItem(arr, name, {
      sourceInput: currentPfSourceInput,
      refs: namedRefs(currentPfSourceInput, arr),
      latex: currentPfLatex,
      remainder_latex: currentPfRemainderLatex || null,
      notes: notes
    });
  }
  if (!entry) return;

  // The backend keeps the evaluated object under the new definition id; the browser its stored object
  try {
    const res = await postJson('/api/variable/save', { result_id: resultId, id: entry.id }, 'Saving failed');
    if (res.stored) keepStoredObjects({ [entry.id]: res.stored });
  } catch (_) {}

  saveWorkspaceToStorage(ws);
  closeModal('saveAnswerModal');
}

function openRenameModal(itemId, ws) {
  activeWorkspace = ws || 'tab2';
  const item = getWorkspaceArray(activeWorkspace).find(x => x.id === itemId);
  if (!item) return;
  activeEditItem = item;
  document.getElementById('rename-input').value = item.name;
  const notesEl = document.getElementById('rename-notes');
  notesEl.value = item.notes || '';
  notesEl.readOnly = !!item.preset;

  const srcGroup = document.getElementById('rename-source-group');
  const srcInput = document.getElementById('rename-source-input');
  if (srcGroup && srcInput) {
    if (activeWorkspace !== 'tab3' && item.type === 'named_expr') {
      srcGroup.style.display = 'block';
      srcInput.value = item.sourceInput;
    } else {
      srcGroup.style.display = 'none';
      srcInput.value = '';
    }
  }

  const defGroup = document.getElementById('rename-def-group');
  const defPreview = document.getElementById('rename-def-preview');
  if (defGroup && defPreview) {
    const isNamed = item.type === 'named_expr';
    defGroup.style.display = isNamed ? 'block' : 'none';
    if (isNamed) {
      renderModalFormulaWithTabs(defPreview, 'rename', {
        latexT: item.latex_t,
        latexG: item.latex_g,
        singleLatex: item.latex || '',
        resLatex: item.remainder_latex || null
      });
    }
  }

  const title = document.getElementById('renameModalTitle');
  if (title) {
    title.textContent = item.preset ? 'Preset Variable' : (item.type === 'named_expr' ? 'View Definition & Edit Expression' : 'Edit Identifier & Notes');
  }

  toggleDetailsGroup('rename-details-group', 'rename-details-body', activeWorkspace === 'tab3');
  document.getElementById('renameModal').classList.add('active');
}

async function applyRename() {
  const item = activeEditItem, ws = activeWorkspace;
  if (!item) return;
  const newName = document.getElementById('rename-input').value.trim();
  const newNotes = document.getElementById('rename-notes').value.trim();
  if (!await renameEntry(ws, item, newName)) return;
  if (!item.preset) item.notes = newNotes;
  saveWorkspaceToStorage(ws);
  closeModal('renameModal');
}

function editItem(id, ws) {
  hideRowTooltip();
  activeWorkspace = ws || 'tab2';
  const item = getWorkspaceArray(activeWorkspace).find(x => x.id === id);
  if (!item) return;
  if (item.preset) {
    openRenameModal(id, activeWorkspace);
  } else if (item.type === 'symbol') {
    openSymbolModal(id, activeWorkspace);
  } else if (item.type === 'operator' || item.type === 'evolved_op') {
    openOperatorModal(null, id, activeWorkspace);
  } else {
    openRenameModal(id, activeWorkspace);
  }
}

function deleteItem(id, ws) {
  activeWorkspace = ws || 'tab2';
  const isWm = (activeWorkspace === 'tab3');
  const item = getWorkspaceArray(activeWorkspace).find(x => x.id === id);
  if (!item) return;
  if (item.preset) {
    setPresetInTab(id, false);
    return;
  }

  if (isWm) {
    wmTableItems = wmTableItems.filter(x => x.id !== id);
  } else {
    tableItems = tableItems.filter(x => x.id !== id);
  }
  saveWorkspaceToStorage(activeWorkspace);
  showToast(`'${item.name}' deleted.`);
}

// ----------------------------------------------------
// Preset Variables of Tab 3
// ----------------------------------------------------
const collapsedPresetGroups = new Set();

function openPresetModal() {
  renderPresetTable();
  openModal('presetModal');
}

function setPresetInTab(id, show) {
  const item = wmTableItems.find(x => x.id === id);
  if (!item) return;
  item.offTab = !show;
  saveWorkspaceToStorage('tab3');
}

function renderPresetTable() {
  const body = document.getElementById('presetTableBody');
  if (!body) return;
  body.innerHTML = '';
  for (const [group, keys] of WM_PRESET_GROUPS) {
    const collapsed = collapsedPresetGroups.has(group);
    const head = document.createElement('tr');
    head.className = 'preset-group-row';
    head.innerHTML = `<td colspan="4"><button type="button" class="preset-group-toggle" aria-expanded="${!collapsed}">`
      + `<span class="preset-caret">${collapsed ? '▸' : '▾'}</span>${group}</button></td>`;
    head.querySelector('button').onclick = () => {
      if (collapsed) collapsedPresetGroups.delete(group);
      else collapsedPresetGroups.add(group);
      renderPresetTable();
    };
    body.appendChild(head);
    if (collapsed) continue;

    for (const item of keys.map(presetRow).filter(Boolean)) {
      const tr = document.createElement('tr');
      tr.className = 'preset-row';
      tr.innerHTML = `
        <td class="preset-name"><span class="cell-text"><strong>${escapeHtml(item.name)}</strong></span></td>
        <td><span class="cell-text">${item.displayName ? katexInline(item.displayName) : '&ndash;'}</span></td>
        <td><span class="cell-text">${escapeHtml(item.notes || '')}</span></td>
        <td class="cell-center">
          <div class="btn-group" style="justify-content: center; gap: 0.35rem; flex-wrap: nowrap;">
            <button class="btn btn-secondary btn-sm" title="Insert identifier into expression input at cursor position"${item.name ? '' : ' disabled'}>Insert</button>
            <button class="btn btn-secondary btn-sm">${item.offTab ? 'Show in Tab' : 'Hide in Tab'}</button>
          </div>
        </td>`;
      const [insertBtn, tabBtn] = tr.querySelectorAll('button');
      insertBtn.onclick = () => insertIntoInput('wm-input', item.name);
      tabBtn.onclick = () => setPresetInTab(item.id, !!item.offTab);

      // a double click on the identifier renames in place instead of opening the details
      let clickTimer = null;
      tr.addEventListener('click', (e) => {
        if (e.target.closest('button, input')) return;
        clearTimeout(clickTimer);
        clickTimer = setTimeout(() => editItem(item.id, 'tab3'), 250);
      });
      tr.querySelector('.preset-name').addEventListener('dblclick', (e) => {
        clearTimeout(clickTimer);
        startPresetInlineRename(e.currentTarget, item);
      });
      attachRowTooltip(tr, '', 'click to view details or rename\ndouble-click the identifier to rename', item.name ? '' : 'The identifier has been given to another entry.');
      body.appendChild(tr);
    }
  }
}

function startPresetInlineRename(td, item) {
  if (td.querySelector('input')) return;
  hideRowTooltip();
  window.getSelection()?.removeAllRanges();
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'inline-rename-input';
  input.spellcheck = false;
  input.value = item.name;
  td.replaceChildren(input);
  input.focus();
  input.select();

  let done = false;
  async function finish(save) {
    if (done) return;
    done = true;
    const name = input.value.trim();
    if (save && name && await renameEntry('tab3', item, name)) saveWorkspaceToStorage('tab3');
    else renderPresetTable();
  }
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === 'Escape') {
      e.preventDefault();
      finish(e.key === 'Enter');
    }
  });
  input.addEventListener('blur', () => finish(true));
}
