// ====================================================
// tab2_pf.js - PF (Pattern Form) Logic
// ====================================================
// ----------------------------------------------------
// TAB 2: Run Pattern Form
// ----------------------------------------------------
async function runPf(useRem) {
  const input = document.getElementById('pf-input').value.trim();
  const output = document.getElementById('pf-output');
  const remainderContainer = document.getElementById('pf-remainder-container');
  const remainderOutput = document.getElementById('pf-remainder-output');

  if (!input) {
    showOutputError(output, 'Please enter a quantum expression to calculate!');
    return;
  }

  localStorage.setItem('qc_tab2_source_input', input);

  const expand = !!document.getElementById('pf-expand')?.checked;

  showOutputNote(output, 'Calculating PF...');

  const { symbols, operators, namedExprs } = extractWorkspaceDefinitions('tab2');

  try {
    const data = await postJson('/api/pattern_form', {
      text: input,
      symbols,
      operators,
      named_expressions: namedExprs,
      use_rem: useRem,
      expand
    }, 'Calculation failed');

    currentPfLatex = data.latex;
    currentPfSourceInput = input;
    currentPfResultId = data.result_id;
    showOutputLatex(output, data.latex);

    const remLatex = data.remainder_latex;
    if (useRem && remLatex !== null && remLatex !== undefined) {
      currentPfRemainderLatex = remLatex;
      remainderContainer.style.display = 'block';
      remainderOutput.innerHTML = '';
      renderMath(remLatex, remainderOutput);
    } else {
      remainderContainer.style.display = 'none';
      currentPfRemainderLatex = '';
    }
    return true;
  } catch (err) {
    showOutputError(output, err.message);
    remainderContainer.style.display = 'none';
  }
}
