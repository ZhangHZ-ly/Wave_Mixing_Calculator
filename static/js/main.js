// ====================================================
// main.js - Application Initialization & MathJax Setup
// ====================================================
function renderStaticMath(root = document.body) {
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(root, {
      delimiters: [
        {left: '$$', right: '$$', display: true},
        {left: '\\(', right: '\\)', display: false}
      ],
      ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
      throwOnError: false
    });
  } else if (typeof katex !== 'undefined') {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, null, false);
    const nodesToReplace = [];
    let node;
    while ((node = walker.nextNode())) {
      if (node.parentElement && ['SCRIPT', 'STYLE', 'TEXTAREA', 'CODE', 'PRE', 'OPTION'].includes(node.parentElement.tagName)) continue;
      if (node.nodeValue && node.nodeValue.includes('\\(') && node.nodeValue.includes('\\)')) {
        nodesToReplace.push(node);
      }
    }
    for (const textNode of nodesToReplace) {
      const parent = textNode.parentNode;
      if (!parent) continue;
      const parts = textNode.nodeValue.split(/(\\\([\s\S]*?\\\))/g);
      const frag = document.createDocumentFragment();
      for (const part of parts) {
        if (part.startsWith('\\(') && part.endsWith('\\)')) {
          const math = part.slice(2, -2).trim();
          const span = document.createElement('span');
          try {
            span.innerHTML = katex.renderToString(math, { displayMode: false, throwOnError: false });
          } catch (e) {
            span.textContent = part;
          }
          frag.appendChild(span);
        } else if (part) {
          frag.appendChild(document.createTextNode(part));
        }
      }
      parent.replaceChild(frag, textNode);
    }
  }
}


// Initialization
document.addEventListener('DOMContentLoaded', () => {
  renderWorkspaceTable('tab2');
  if (!getWmMismatch()) removePmFromWmTable();
  insertWmAmplitudeRows();
  saveWmTableItemsToStorage();
  renderWorkspaceTable('tab3');
  syncSymbolKeys().then(() => { renderWorkspaceTable('tab2'); renderWorkspaceTable('tab3'); });
  onModeTypeChange();
  onWmCascadeToggle(false);
  onWmProcessChange();
  updateAssertLabels();
  renderStaticMath();

  // Restore & persist the input drafts of Tab 2 and Tab 3
  const sourceInputs = [
    { id: 'pf-input', key: 'qc_tab2_source_input' },
    { id: 'wm-input', key: 'qc_tab3_source_input' }
  ];
  for (const { id, key } of sourceInputs) {
    const inputEl = document.getElementById(id);
    if (!inputEl) continue;
    const cached = localStorage.getItem(key);
    if (cached && !inputEl.value) inputEl.value = cached;
    inputEl.addEventListener('input', () => {
      const v = inputEl.value.trim();
      if (v) localStorage.setItem(key, v);
    });
  }

  // Restore the Tab 2 "Expand output" option
  const pfExpandEl = document.getElementById('pf-expand');
  if (pfExpandEl) pfExpandEl.checked = localStorage.getItem('qc_tab2_expand') === '1';

  // Live-preview the edited item's leading order in its details table from the modal order inputs.
  // The item itself is only updated on Save (saveSymbol / saveOperator read the input), so Cancel discards the edit.
  const orderInputs = [
    { id: 'sym-order', detailsId: 'sym-details-body', isEditable: item => !isBuiltinSymbol(item) },
    { id: 'op-order', detailsId: 'op-details-body', isEditable: item => item.type === 'operator' && item.kind === 'boson' }
  ];
  for (const { id, detailsId, isEditable } of orderInputs) {
    const inputEl = document.getElementById(id);
    if (!inputEl) continue;
    inputEl.addEventListener('input', () => {
      if (!activeEditItem || !isEditable(activeEditItem)) return;
      const val = parseOrderInput(inputEl.value);
      if (val === null) return;
      const detailsBody = document.getElementById(detailsId);
      if (detailsBody) renderItemDetailsTable({ ...activeEditItem, order: val }, detailsBody, activeWorkspace);
    });
  }
});
