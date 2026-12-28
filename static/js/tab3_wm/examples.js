// These steps use the same solvers, saved definitions and plot controls as the page.
function wmExamples() {
  const field = id => document.getElementById(id);
  const variable = base => exampleName(base, wmTableItems);
  const signal = presetName('a_s'), pump = presetName('a_p');
  const depletion = variable('dN_p'), phi = variable('phi'), eta = variable('eta');
  const nc = variable('Nc'), ns = variable('Ns');
  const signalNumber = `dag(${signal}) ${signal}`;
  const pumpChange = `dag(${pump}) ${pump} - N_(${pump})`;
  const wmControls = ['#wm-input', '#wm-calculate', '#wm-output'];
  const orderControls = ['#wm-order', ...wmControls];
  const assertion = ['#assert-calculate', '#assert-output'];
  const inputs = () => field('assert-coherent-drive').parentElement.parentElement;

  function setup(process, order, source) {
    switchWmSubTab('wm-sub-defined');
    field('wm-single-mode').checked = field('wm-cascade').checked = false;
    field('wm-sm-degeneracy').value = 'nondegenerate';
    field('wm-cascade-symbol').value = presetName('t');
    for (let i = 0; i < 3; i++) field('wm-cascade-phi-' + i).value = '0';
    field('wm-process').value = process;
    field('wm-mismatch').value = 'false';
    field('wm-order').value = order;
    field('wm-input').value = source;
    wmUseGain = assertUseGain = true;
    assertUseExp = false;
    setGainToggleLabel('wm-gain-toggle-btn', true);
    setGainToggleLabel('assert-gain-toggle-btn', true);
    field('assert-exp-toggle-btn').textContent = 'Display in exponentials';
    clearWmAssertions();
    onWmCascadeToggle(false);
    onWmProcessChange();
  }

  function vacuum() {
    switchWmSubTab('wm-sub-assertions');
    for (const id of ASSERT_CHECKBOX_IDS.slice(0, 3)) field(id).checked = true;
    updateAssertModeTag();
  }

  async function evolve(source, order) {
    if (source !== undefined) field('wm-input').value = source;
    if (order !== undefined) field('wm-order').value = order;
    const before = cachedWmResult;
    await runWm();
    if (before === cachedWmResult) throw new Error(field('wm-output').innerText);
  }

  async function average() {
    const before = cachedAssertResult;
    await runWmAssertions();
    if (before === cachedAssertResult) throw new Error(field('assert-output').innerText);
  }

  function saveSteps(name, workspace, message) {
    return [
      [['#ne-name', '#ne-expr-preview', '#saveAnswerModal .modal-footer .btn-success'], message, () => {
        openSaveAnswerModal(workspace);
        field('ne-name').value = name;
      }],
      [() => exampleRow(name, 'tab3'), `"${name}" can now be used in a new expression. Click its row after the tour to inspect the saved definition.`, async () => {
        await saveAnswerExpression();
        switchWmSubTab('wm-sub-defined');
      }]
    ];
  }

  const background = {
    title: 'Background', finalAction: 'wm-calculate',
    meaning: String.raw`An optical parametric amplifier (OPA) converts a pump photon into a signal-idler pair.
      For phase-matched amplification with an undepleted pump of phase factor \(e^{i\phi_0}=a_0/\sqrt{N_0}\), the signal becomes
      \(a_s(t)=a_1\cosh g-i e^{i\phi_0}a_2^\dagger\sinh g\), where \(g=\chi t\sqrt{N_0}\).
      The calculator keeps the pump operator and counts the strong field as order \(-1\), weak fields as \(0\) and the three-wave coupling as \(+1\). A cutoff keeps contributions up to that order.`,
    instructions: `Change <ui>Retained Order</ui> to see where pump depletion first affects the signal.
      Use <ui>Preset Variables</ui> to distinguish input and evolved fields, then compare amplification with <ui>Frequency Conversion / State Transfer</ui> at arbitrary mismatch.`,
    steps: [
      [orderControls, String.raw`At order \(0\) the phase-matched OPA amplifies the signal \(a_1\) and mixes in the idler creation operator \(a_2^\dagger\).`, async () => {
        setup('twm_dc', 0, signal);
        await evolve();
      }],
      ['#wm-order', String.raw`"Retained Order" truncates the excitation hierarchy. The pump starts at order \(-1\) and both weak fields at order \(0\).`],
      [orderControls, String.raw`At order \(-1\), the input signal \(a_1\) lies above the cutoff. The zero result comes from truncation, regardless of the input state.`, () => evolve(presetName('a_1'), -1)],
      [orderControls, String.raw`At order \(1\) the pump has a correction, but the evolved signal \(a_s(t)\) still has its order-\(0\) form.`, () => evolve(signal, 1)],
      [orderControls, String.raw`At order \(2\) pump depletion feeds back into \(a_s(t)\). The mode sums account for other pairs sharing the pump.`, () => evolve(signal, 2)],
      ['#wm-sub-defined [onclick="openPresetModal()"]', 'Open "Preset Variables" to check how the symbols in the solution map to identifiers.'],
      ['#presetModal .modal-body', 'The input fields refer to time zero. Evolved fields carry the selected process and order, even when their displayed mode indices match.', openPresetModal],
      [['#wm-process', '#wm-mismatch', '#wm-order'], String.raw`Switch to frequency conversion at order \(0\) and retain the mismatch \(\Delta k\) as a symbolic parameter.`, () => {
        closeModal('presetModal');
        field('wm-process').value = 'twm_fc';
        field('wm-mismatch').value = 'true';
        field('wm-order').value = 0;
        onWmProcessChange();
      }],
      [wmControls, String.raw`Mode \(2\) now drives oscillatory transfer. The sine and cosine terms depend on the phase mismatch \(\Delta k\).`, () => evolve(signal)]
    ]
  };

  const balance = {
    title: 'Photon balance in FWM', finalAction: 'assert-calculate',
    meaning: String.raw`Four-wave mixing consumes two pump photons per signal-idler pair.
      With a coherent pump and both weak inputs in vacuum, \(\langle\Delta N_p\rangle=n_m(1-\cosh 2g)=-2n_m\sinh^2 g\).
      One signal mode carries \(\sinh^2 g\) photons on average. The factor of two counts the two pump photons, and \(n_m\) counts the pairs.`,
    instructions: `Save the evolved pump change as <code>${depletion}</code>. Use <ui>Input State Assertions</ui> to compare it with the mean photon number of one signal mode.
      The <code>*</code> product selects one mode within a multimode calculation. <ui>Single-mode</ui> instead changes the entire calculation to one pair.`,
    steps: [
      [['#wm-process', '#wm-mismatch', '#wm-order'], String.raw`Use compensated four-wave mixing at order \(1\) to retain the first pump-depletion term.`, () => setup('fwm', 1, pumpChange)],
      [wmControls, String.raw`Subtract the input photon number from the evolved one to obtain \(\Delta N_p=N_p(t)-N_p(0)\).`, () => evolve()],
      ['#wm-output + .output-footer .btn-success', 'Use "Save to Table" before averaging so the same operator can be evaluated under different settings.'],
      ...saveSteps(depletion, 'tab3', 'Name the pump change and save the operator, including its multimode sums.'),
      [['#subtab-btn-assertions', inputs], 'Select the first three assertions for a coherent pump, signal vacuum and idler vacuum. Leave seeding off.', () => {
        field('wm-input').value = depletion;
        vacuum();
      }],
      [assertion, String.raw`"Calculate under Assertions" gives \(n_m(1-\cosh 2g)\). Its negative sign indicates a loss of pump photons.`, average],
      ['#wm-input', String.raw`Use "*" to select one signal mode. With vacuum input, its output photon number equals its change.`, el => {
        el.value = `dag(${signal})*${signal}`;
      }],
      [assertion, String.raw`One signal mode gains \(\sinh^2 g\) photons on average. Multiplying by \(2n_m\) gives the pump loss across all pairs.`, average],
      [['#wm-single-mode', '#wm-input'], 'Enable "Single-mode" and reuse the saved pump operator to restrict the entire evolution to one pair.', () => {
        field('wm-single-mode').checked = true;
        field('wm-input').value = depletion;
        onWmPresetChange();
      }],
      [wmControls, 'Recalculate the saved operator. The sums over mode pairs have disappeared.', () => evolve()],
      [assertion, String.raw`With the same assertions, one pair gives \(1-\cosh 2g\). The multimode factor \(n_m\) is gone.`, average]
    ]
  };
  // Equal stages with vacuum weak inputs give Nc = 2 Ns (1 + Ns)(1 + cos(phi)).
  const intensity = `${eta}*${nc} + (1-${eta})*${ns}`;
  const contrast = `2*${eta}*(1+${ns})/(1+${eta}*(1+2*${ns}))`;
  const titles = ['Signal vs phase', 'Fringe visibility', 'Signal vs transmission and phase'];
  async function configurePlot(i) {
    plotUseGain = true;
    field('plot-gain-toggle-btn').textContent = 'Parameters in terms of time';
    await switchWmSubTab('wm-sub-plot');
    if (!plotParams) throw new Error(field('plot-params').innerText);
    const values = { g: '0.8' };
    for (const s of plotParams.symbols) {
      const phase = s.latex.includes('phi');
      const value = values[s.key] ?? (phase ? '0~2*pi'
        : (i === 0 ? '0.7' : '0~1'));
      plotAssignments.g[s.latex] = value;
      plotAssignments.names[s.latex] = values[s.key] ? '' : phase ? 'Phase (rad)' : 'Transmission';
      plotAssignments.comps[s.latex] = 'auto';
    }
    plotParams.symbols.sort((a, b) => Number(plotAssignments.g[b.latex].includes('~')) - Number(plotAssignments.g[a.latex].includes('~')));
    field('plot-title').value = titles[i];
    field('plot-ytitle').value = i === 1 ? 'Visibility' : 'Mean signal photons';
    field('plot-component').value = 'auto';
    onPlotParamsReordered();
  }

  async function drawPlot() {
    await runPlot();
    if (plotDisplay !== 'plot') throw new Error(field('plot-view').innerText);
  }

  function saveFigure() {
    const size = plotObjects.length;
    savePlotObject();
    if (plotObjects.length === size) throw new Error('Could not save the plot object.');
  }

  async function repeatPlot(i, expression) {
    await evolve(expression);
    await configurePlot(i);
    await drawPlot();
    field('plot-object-name').value = titles[i];
    saveFigure();
  }

  const interferometer = {
    title: 'SU(1,1) interferometer',
    meaning: String.raw`Two identical undepleted OPAs interfere through their relative pump phase. For equal signal and idler intensity transmission \(\eta\), vacuum enters through both loss ports.
      At order 0 the mean signal is \(I=\eta N_c+(1-\eta)N_s\), with \(N_c\) the lossless cascade and \(N_s\) the second amplifier alone.
      Visibility is \((I_{\max}-I_{\min})/(I_{\max}+I_{\min})\).`,
    instructions: `Save both means, plot a phase scan, then plot visibility against transmission and map intensity over both transmission and phase. Stack the three plots in one column.
      For lossy cascaded systems beyond order 0, use the <code>cas_qwm</code> API described in <a href="/static/cas_qwm.html#cascaded-stages--cascade" target="_blank" rel="noopener">Cascaded stages</a>.`,
    steps: [
      [['#tab-wm .wm-input-options', '#wm-input'], String.raw`Enable "Single-mode" and cascade two identical phase-matched amplifiers at order \(0\). Use equal interaction times and vary the intermediate pump phase \(\phi\).`, () => {
        setup('twm_dc', 0, signalNumber);
        field('wm-single-mode').checked = true;
        onWmPresetChange();
        field('wm-cascade').checked = true;
        field('wm-cascade-phi-0').value = phi;
        onWmCascadeToggle(false);
      }],
      [[inputs, '#assert-calculate', '#assert-output'], 'Average the total signal for a coherent pump and vacuum weak inputs. The phase-dependent terms produce interference.', async () => {
        vacuum();
        await average();
      }],
      ...saveSteps(nc, 'assert', `Save the lossless two-stage expectation as "${nc}" using "Save to Table" below the assertion result.`),
      [() => field('wm-cascade').closest('.wm-option'), 'Turn off "Cascaded system" to model a second amplifier receiving vacuum at zero transmission.', () => {
        field('wm-cascade').checked = false;
        onWmCascadeToggle(false);
      }],
      [() => exampleRow(ns, 'tab3'), `Reapply the same assertions and save the single-stage mean as "${ns}" using "Save to Table".`, async () => {
        vacuum();
        await average();
        openSaveAnswerModal('assert');
        field('ne-name').value = ns;
        await saveAnswerExpression();
        switchWmSubTab('wm-sub-defined');
      }],
      ['#addWmDropdown > button', 'Use "Add Variable" to introduce a nonnegative symbol for the common intensity transmission.'],
      [() => exampleRow(eta, 'tab3'), `Use "${eta}" between 0 and 1 for both weak fields. The pump is transmitted without loss.`, async () => {
        const { rows, error } = await newObjectRows('tab3', [{ name: eta, isReal: true, isNonnegative: true, order: '0', notes: 'Weak-field transmission' }]);
        if (error) throw new Error(error);
        wmTableItems.push(rows[0].row);
        saveWorkspaceToStorage('tab3');
      }],
      [wmControls, String.raw`Calculate \(I=\eta N_c+(1-\eta)N_s\) before switching to "Output Plot / Evaluation".`, () => evolve(intensity)],
      ['#plot-params', String.raw`Set \(g=0.8\) and \(\eta=0.7\). Enter "0~2*pi" to sweep the phase from \(0\) to \(2\pi\).`, () => configurePlot(0)],
      [['#plot-run-btn', '#plot-view'], String.raw`"Plot / Calculate" shows a maximum at \(\phi=0\) and a minimum at \(\phi=\pi\). Loss keeps the minimum above zero.`, drawPlot],
      [['#plot-object-name', '#plot-save-btn'], 'Name the curve and use "Save Plot Object" to keep it for the subplot.', () => {
        field('plot-object-name').value = titles[0];
      }],
      [() => field('plotObjectsBody').lastElementChild, 'The saved plot appears in the object table. "Add to subplot" inserts a copy into the grid.', saveFigure],
      ['#plot-view', String.raw`Calculate visibility from the extrema at \(0\) and \(\pi\), sweep \(\eta\) from 0 to 1 and save the curve. Visibility reaches unity at full transmission.`, () => repeatPlot(1, contrast)],
      ['#plot-view', String.raw`Return to \(I\), sweep both \(\eta\) and \(\phi\) and save the 3D surface. Its height shows the mean signal photon number at each transmission and phase.`, () => repeatPlot(2, intensity)],
      ['#plotObjectsTable', 'Use "Add to subplot" on the three saved plots in order, starting with the phase scan.'],
      ['#plot-subplot-controls', 'Set three rows and one column. The cells follow the order in which the plots were added.', async () => {
        const figures = plotObjects.slice(-3);
        // Keep an existing layout as a saved subplot before starting a fresh grid.
        if (plotSubplot.cells.length) {
          showSubplot();
          field('plot-object-name').value = plotSubplot.title || 'Previous subplot';
          const size = plotObjects.length;
          savePlotObject();
          if (plotObjects.length === size) throw new Error('Could not preserve the previous subplot.');
        }
        plotSubplot = { cells: [], width: 7, height: 12, rows: 3, cols: 1, gap: 0.2, title: '', titleSvg: '', labels: true };
        for (const figure of figures) {
          exampleRequestSignal.throwIfAborted();
          await addPlotObjectToSubplot(figure.id);
        }
        if (plotSubplot.cells.length !== 3) throw new Error('Could not assemble the subplot.');
      }],
      ['#plot-view', 'The combined figure shows the phase scan, visibility curve and intensity surface from top to bottom. Exit to download the SVG or edit the layout.', showSubplot]
    ]
  };
  return [background, balance, interferometer];
}
