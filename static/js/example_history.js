// Each step owns its edits. Undoing a step restores the original DOM nodes
// (including their event handlers) without rerunning earlier calculations.
function exampleCheckpoint(tab) {
  const fields = [...document.querySelectorAll('input, textarea, select')]
    .map(el => [el, el.value, el.checked]);
  const scroll = [...document.querySelectorAll('.modal-body, .output-content, .table-responsive')]
    .map(el => [el, el.scrollLeft, el.scrollTop]);
  const page = [scrollX, scrollY];
  const storage = new Map();
  for (const store of [localStorage, sessionStorage]) {
    const entries = Object.keys(store).filter(key => key.startsWith('qc_'));
    storage.set(store, new Map(entries.map(key => [key, store.getItem(key)])));
  }

  const workspace = activeWorkspace;
  const pf = [currentPfLatex, currentPfSourceInput, currentPfResultId, currentPfRemainderLatex];
  const wm = [cachedWmResult, currentWmLatex, cachedAssertResult, currentAssertLatex,
    wmUseGain, assertUseGain, wmForm, assertForm, plotUseGain, plotParams, plotCurrent,
    plotDisplay, plotStatic, plotExprResult, plotResultGain, plotResultForm, plotResultLatex];
  const tables = tab === 'tab-wm' ? structuredClone([wmTableItems, wmTableDefs, cachedSolverSolLens])
    : tab === 'tab-pf' ? structuredClone([tableItems, tableDefs]) : null;
  const plots = tab === 'tab-wm' && {
    objects: plotObjects.slice(), subplot: { ...plotSubplot, cells: plotSubplot.cells.slice() },
    assignments: structuredClone(plotAssignments), selected: [...plotSelected],
    svgKeys: new Set(svgPartsCache.keys())
  };
  const records = [];
  const observer = new MutationObserver(changes => records.push(...changes));
  observer.observe(document.body, { subtree: true, childList: true, attributes: true,
    attributeOldValue: true, characterData: true, characterDataOldValue: true });

  // Freeze the journal before showing the explanation and waiting for input.
  return function finishStep() {
    records.push(...observer.takeRecords());
    observer.disconnect();
    const writes = [];
    for (const [store, before] of storage) {
      for (const key of new Set([...before.keys(), ...Object.keys(store)])) {
        if (!key.startsWith('qc_')) continue;
        const old = before.get(key) ?? null, value = store.getItem(key);
        if (old !== value) writes.push({ store, key, old, value });
      }
    }
    return function undo() {
      for (const change of records.reverse()) {
        const { target, type, attributeName, oldValue } = change;
        if (target.closest?.('.example-tour, #toast')) continue;
        if (type === 'attributes') {
          if (oldValue === null) target.removeAttribute(attributeName);
          else target.setAttribute(attributeName, oldValue);
        } else if (type === 'characterData') {
          target.data = oldValue;
        } else {
          for (const node of change.addedNodes) if (node.parentNode === target) node.remove();
          for (const node of change.removedNodes) target.insertBefore(node, change.nextSibling);
        }
      }
      for (const [el, value, checked] of fields) {
        if (el.value !== value) el.value = value;
        if (checked !== undefined) el.checked = checked;
      }
      // Do not overwrite a newer edit made in another browser tab.
      for (const { store, key, old, value } of writes) {
        if (store.getItem(key) !== value) continue;
        if (old === null) store.removeItem(key);
        else store.setItem(key, old);
      }
      activeWorkspace = workspace;
      if (tab === 'tab-pf') {
        [tableItems, tableDefs] = tables;
        [currentPfLatex, currentPfSourceInput, currentPfResultId, currentPfRemainderLatex] = pf;
      }
      if (tab === 'tab-wm') {
        [wmTableItems, wmTableDefs, cachedSolverSolLens] = tables;
        [cachedWmResult, currentWmLatex, cachedAssertResult, currentAssertLatex,
          wmUseGain, assertUseGain, wmForm, assertForm, plotUseGain, plotParams, plotCurrent,
          plotDisplay, plotStatic, plotExprResult, plotResultGain, plotResultForm, plotResultLatex] = wm;
        plotObjects = plots.objects;
        plotSubplot = plots.subplot;
        Object.assign(plotAssignments, plots.assignments);
        plotSelected.clear();
        for (const id of plots.selected) plotSelected.add(id);
        for (const key of svgPartsCache.keys()) if (!plots.svgKeys.has(key)) svgPartsCache.delete(key);
      }
      for (const [el, x, y] of scroll) el.scrollTo(x, y);
      window.scrollTo(...page);
    };
  };
}
