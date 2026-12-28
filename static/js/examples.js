// Each step applies its changes before the corresponding control is highlighted.
function singleExample(title, type, name, powers, meaning) {
  const product = type === 'boson' ? String.raw`a(a^\dagger)^2a` : String.raw`cc^\dagger c`;
  const action = type === 'boson' ? 'Rewrite to PatForm' : 'Simplify';
  return {
    title, meaning, action: ['sm-btn-original', 'sm-btn-pf', 'sm-btn-normal'],
    instructions: `Set <ui>Mode Type</ui> to <ui>${type === 'boson' ? 'Boson' : 'Fermion'}</ui>, enter <code>${name}</code> as the <ui>Operator Name</ui> and choose <ui>Annihilation</ui> for <ui>First Operator</ui>.
      Enter <code>${powers}</code> in <ui>Exponent Sequence</ui>. Click <ui>Original Expression</ui> to see the product as entered,
      <ui>${action}</ui> to ${type === 'boson' ? 'rewrite it in pattern form' : 'simplify it using fermion rules'},
      or <ui>Normal Order</ui> to move creation operators to the left.`,
    steps: [
      ['#sm-mode-settings', `Choose a mode type, name the operator and set which operator comes first.`, () => {
        document.getElementById('sm-type').value = type;
        document.getElementById('sm-name').value = name;
        document.getElementById('sm-first-op').value = 'annihilation';
        onModeTypeChange();
      }],
      ['#sm-exponents', String.raw`Enter alternating powers of annihilation and creation operators to form \(${product}\).`, el => el.value = powers]
    ]
  };
}

// Avoid taking an identifier or a display name already used in the workspace.
function exampleName(base, items = tableItems) {
  let name = base;
  for (let i = 2; items.some(row => row.name === name || row.displayName === name); i++) {
    name = base + '_' + i;
  }
  return name;
}

function exampleRow(name, ws = 'tab2') {
  const row = getWorkspaceArray(ws).find(item => item.name === name);
  if (!row) throw new Error(`Could not save ${name} in Defined Expressions.`);
  return document.querySelector(`#${ws === 'tab3' ? 'wmTable' : 'symbolTable'} tr[data-id="${CSS.escape(row.id)}"]`);
}

function openExampleMenu() {
  document.getElementById('addDropdown').classList.add('open');
}

function modeExample() {
  const mode = exampleName('b');
  const source = `${mode} * cos(x * N_(${mode})) * dag(a) * dag(${mode})`;
  return {
    title: 'Non-independent modes', action: 'pf-remainder',
    meaning: String.raw`Creating a photon in mode \(${mode}\) shifts the cosine's argument from \(xn\) to \(x(n+1)\).
      The main result treats the modes as independent. The remainder keeps the commutators that arise when reordering the operators.`,
    instructions: `Under <ui>Add Variable</ui>, choose <ui>New Boson / Fermion Mode</ui> and create a <ui>Boson Operator</ui> named <code>${mode}</code>.
      Enter <code>${source}</code> and click <ui>Calculate with Remainder</ui>.
      The tour adds the mode to your table. Use <ui>Delete</ui> on its row to remove it later.`,
    steps: [
      [['#addDropdown > button', '#pf-add-mode'], 'Choose "New Boson / Fermion Mode" under "Add Variable" to define a second mode.', openExampleMenu],
      ['#op-mode-fields', 'Choose the operator type and give the new mode a unique identifier.', () => {
        openOperatorModal('boson', null, 'tab2');
        document.getElementById('op-var-name').value = mode;
      }],
      ['#operatorModal .modal-footer .btn-primary', 'Click "Save" to add the mode to the table.'],
      [() => exampleRow(mode), 'The operator is ready to use. Click "Delete" on its row when you no longer need it.', saveOperator],
      ['#pf-input', String.raw`Combine the two modes with a function of the number operator, then check the remainder for commutators such as \([${mode},a^\dagger]\).`, el => el.value = source]
    ]
  };
}

function savedQuadratureExample() {
  const name = exampleName('q');
  const difference = `2N_(a) - dag(${name}) * ${name}`;
  const calculation = ['#pf-input', '#pf-calculate', '#pf-output'];
  async function calculate(source) {
    document.getElementById('pf-input').value = source;
    if (!await runPf(false)) throw new Error('Could not calculate the example. Check the definition of boson a.');
  }
  return {
    title: 'Save and expand', action: 'pf-calculate',
    meaning: String.raw`The field quadrature \(${name}=a+a^\dagger\) is Hermitian, so \(${name}^\dagger ${name}\) is its square.
      The cross terms add up to \(1+2\hat N_a\). Subtracting the square from \(2\hat N_a\) leaves \(-1-(a^\dagger)^2-a^2\).`,
    instructions: `Click <ui>Calculate</ui> for <code>a + dag(a)</code>. Save the result as <code>${name}</code> with <ui>Save to Table</ui>
      or <ui>Add Variable</ui> → <ui>Save Answer Area Expression</ui>.
      The tour adds this variable to <ui>Defined Expressions</ui>. Compare <code>${difference}</code> before and after turning on <ui>Expand output</ui>.`,
    steps: [
      [calculation, String.raw`Click "Calculate" to display the field quadrature \(a+a^\dagger\) in "PF Result".`, () => {
        document.getElementById('pf-expand').checked = false;
        return calculate('a + dag(a)');
      }],
      ['#pf-save', `Click "Save to Table" to reuse this quadrature in later calculations.`],
      [['#addDropdown > button', '#pf-save-alternative'], 'You can also open the same save dialog through "Add Variable" → "Save Answer Area Expression".', openExampleMenu, 'alternative'],
      ['#ne-name', `Enter the name ("Variable Identifier") of the saved expression.`, el => {
        openSaveAnswerModal('tab2');
        el.value = name;
      }],
      ['#saveAnswerModal .modal-footer .btn-success', 'Click "Save" to add this expression to "Defined Expressions".'],
      [() => exampleRow(name), 'Use the saved name in later expressions. Click the row to review the definition or use "Delete" to remove it.', saveAnswerExpression],
      [calculation, String.raw`Reuse the saved quadrature in \(2\hat N_a-${name}^\dagger ${name}\) and inspect the grouped terms.`,
        () => calculate(difference)],
      ['#tab-pf .wm-option-label', String.raw`Turn on "Expand output" and recalculate to cancel the terms proportional to \(\hat N_a\).`, el => {
        el.querySelector('input').checked = true;
      }]
    ]
  };
}

function exampleCatalog() {
  return {
    'tab-single': [
      singleExample('Boson pattern', 'boson', 'a', '1, 2, 1',
        String.raw`The product \(a(a^\dagger)^2a\) preserves photon number. On a state with \(n\) photons it gives a factor of \(n(n+1)\).`),
      singleExample('Fermion product', 'fermion', 'c', '1, 1, 1',
        String.raw`The product \(cc^\dagger c\) reduces to \(c\) because \(c^2=0\) and \(cc^\dagger+c^\dagger c=1\).`)
    ],
    'tab-pf': [
      {
        title: 'Operator arithmetics', action: 'pf-calculate',
        meaning: String.raw`For a fermion, \(c^2=(c^\dagger)^2=0\). The cross terms add up to \(x(cc^\dagger+c^\dagger c)=x\).`,
        instructions: 'Enter <code>(x*c + dag(c))**2</code> with the default fermion c and real variable x, then click <ui>Calculate</ui>.',
        steps: [
          ['#pf-input', String.raw`Use the operators from "Defined Expressions" to square a combination of \(c\) and \(c^\dagger\).`, el => el.value = '(x*c + dag(c))**2']
        ]
      },
      modeExample(),
      savedQuadratureExample()
    ],
    'tab-wm': wmExamples()
  };
}

function openExamples(initialTab = document.querySelector('.panel.active').id, initialIndex = 0) {
  const catalog = exampleCatalog();
  const tabs = document.getElementById('example-tabs');
  const list = document.getElementById('example-list');
  const details = document.getElementById('example-details');

  function select(button) {
    for (const sibling of button.parentElement.children) {
      sibling.classList.toggle('active', sibling === button);
      sibling.setAttribute('aria-pressed', sibling === button);
    }
  }

  function showExample(tab, example, button) {
    select(button);
    details.innerHTML = `<h3>${example.title}</h3><p>${example.meaning}</p>
      <h4>Page Operations</h4><p>${example.instructions}</p>
      <div class="btn-group">
        <button class="btn btn-primary">Run this example on the page</button>
        <button class="btn btn-secondary">Introduction</button>
        <button class="btn btn-secondary">Tab Guidance</button>
      </div>`;
    renderStaticMath(details);
    const [, intro, guide] = details.querySelectorAll('button');
    intro.onclick = () => { closeModal('examplesModal'); openHelp('intro'); };
    guide.onclick = () => { closeModal('examplesModal'); openHelp('guide', tab); };
    details.querySelector('button').onclick = event => {
      // The page's outside-click handler would close a menu opened by the first step.
      event.stopPropagation();
      startExample(tab, example);
    };
    details.scrollTop = 0;
  }

  tabs.replaceChildren();
  for (const [tab, label] of HELP_SETS.guide.tabs) {
    const top = document.createElement('button');
    top.className = 'modal-tab-btn help-tab-btn';
    top.textContent = label;
    top.onclick = () => {
      select(top);
      list.replaceChildren();
      for (const example of catalog[tab]) {
        const button = document.createElement('button');
        button.className = 'modal-tab-btn';
        button.textContent = example.title;
        button.onclick = () => showExample(tab, example, button);
        list.append(button);
      }
      (list.children[initialIndex] || list.firstElementChild).click();
      initialIndex = 0;
    };
    tabs.append(top);
    if (tab === initialTab) top.classList.add('active');
  }
  openModal('examplesModal');
  const active = tabs.querySelector('.active');
  active.click();
  active.focus();
}

function startExample(tab, { steps, action, finalAction }) {
  closeModal('examplesModal');
  document.activeElement?.blur();
  const originalScroll = [scrollX, scrollY];
  const buttons = [action || finalAction || []].flat().map(id => document.getElementById(id));
  const pages = steps.slice();
  if (action) pages.push([() => buttons.length > 1 ? buttons[0].parentElement : buttons[0]]);
  const last = pages.length - 1;
  const overlay = document.createElement('div');
  overlay.className = 'example-tour';
  document.getElementById(tab).classList.add('example-running');
  overlay.innerHTML = `<svg width="100%" height="100%" aria-hidden="true">
    <mask id="tour-mask"><rect width="100%" height="100%" fill="white"/><g fill="black"></g></mask>
    <rect width="100%" height="100%" fill="#081022" opacity=".68" mask="url(#tour-mask)"/>
    <g class="tour-rings" fill="none" stroke="#93c5fd" stroke-width="2"></g>
  </svg><div class="tour-tip" role="status"><strong></strong><p></p><small></small>
    <div class="tour-keys">
      <span>Jump to the beginning:</span><span><kbd>,</kbd> / <kbd>Home</kbd></span>
      <span>Last step:</span><span><kbd>←</kbd> / <kbd>↑</kbd> / <kbd>PgUp</kbd></span>
      <span>Next step:</span><span><kbd>Click / →</kbd> / <kbd>↓</kbd> / <kbd>PgDn</kbd></span>
      <span>Jump to the end:</span><span><kbd>.</kbd> / <kbd>End</kbd></span>
      <span>Quit example:</span><span><kbd>Esc</kbd></span>
    </div></div>`;
  document.body.append(overlay);
  const holes = overlay.querySelector('mask g');
  const rings = overlay.querySelector('.tour-rings');
  const tip = overlay.querySelector('.tour-tip');
  const listeners = new AbortController();
  const options = { signal: listeners.signal, capture: true };
  let total = 0;
  const numbers = pages.map(step => step[3] === 'alternative' ? total : ++total);
  let targets = [];

  function position(center = false) {
    if (!targets.length) return;
    const rects = [];
    for (const el of targets) {
      const r = el.getBoundingClientRect();
      const labels = [...(el.labels || [])].filter(label =>
        !label.matches('.wm-input-header > label') && label.getClientRects().length);
      if (labels.length) {
        // Keep unrelated controls in the same header (e.g. Expand output) dimmed.
        const bounds = [r];
        for (const label of labels) bounds.push(label.getBoundingClientRect());
        const x = Math.min(...bounds.map(b => b.left)), y = Math.min(...bounds.map(b => b.top));
        rects.push(new DOMRect(x, y, Math.max(...bounds.map(b => b.right)) - x,
          Math.max(...bounds.map(b => b.bottom)) - y));
        continue;
      }
      const table = el.closest('.table-responsive');
      if (!table) {
        rects.push(r);
        continue;
      }
      const viewport = table.getBoundingClientRect();
      const x = Math.max(r.left, viewport.left);
      rects.push(new DOMRect(x, r.top, Math.max(0, Math.min(r.right, viewport.right) - x), r.height));
    }
    const left = Math.min(...rects.map(r => r.left));
    const top = Math.min(...rects.map(r => r.top));
    const bottom = Math.max(...rects.map(r => r.bottom));
    if (center === true && !targets[0].closest('.modal-overlay')) {
      const offset = Math.min(top - 10, (top + bottom + tip.offsetHeight + 14 - innerHeight) / 2);
      window.scrollBy({ top: offset, behavior: 'instant' });
      return position();
    }
    const boxes = rects.map(r => `<rect x="${r.left - 4}" y="${r.top - 4}"
      width="${r.width + 8}" height="${r.height + 8}" rx="7"/>`).join('');
    holes.innerHTML = boxes;
    rings.innerHTML = boxes;
    for (const ring of rings.children) ring.classList.add('tour-spot');
    tip.style.left = Math.max(8, Math.min(left, innerWidth - tip.offsetWidth - 12)) + 'px';
    const y = bottom + tip.offsetHeight + 24 <= innerHeight ? bottom + 14 :
      (top > tip.offsetHeight + 20 ? top - tip.offsetHeight - 14 : innerHeight - tip.offsetHeight - 8);
    tip.style.top = Math.max(6, y) + 'px';
  }


  const history = [];
  let index = -1, destination = 0, busy = false, cancelled = false;
  const controller = new AbortController();
  const resolve = item => typeof item === 'function' ? item() : document.querySelector(item);

  function display() {
    const [selector, message, , variant] = pages[index];
    targets = [selector].flat().map(resolve);
    overlay.classList.toggle('order-comparison', targets.some(el => el.id === 'wm-order') &&
      targets.some(el => el.id === 'wm-output'));
    overlay.classList.toggle('assertion-comparison', targets.some(el => el.id === 'assert-output') &&
      targets.some(el => el.querySelector('#assert-coherent-drive')));
    const final = index === last;
    if (final) for (const button of buttons) button.classList.add('example-action');
    const choices = buttons.map(button => '"' + button.textContent.trim() + '"').join(' or ');
    tip.querySelector('strong').textContent = `Step ${numbers[index]} of ${total}` +
      (variant === 'alternative' ? ' (Alternative)' : '');
    const description = tip.querySelector('p');
    description.textContent = message || `Click ${choices} to run this example.`;
    renderStaticMath(description);
    tip.querySelector('small').textContent = '';
    targets[0].scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' });
    position(true);
  }

  function rewind(to) {
    const defs = () => tab === 'tab-pf' ? tableDefs : wmTableDefs;
    const before = namedDefIds(defs());
    while (index > to) {
      history.pop()();
      index--;
    }
    if (tab !== 'tab-single') pruneSavedVariables(tab === 'tab-pf' ? 'tab2' : 'tab3', before, defs());
    document.getElementById('toast').classList.remove('show');
  }

  function exit(restore = false) {
    listeners.abort();
    exampleRequestSignal = undefined;
    for (const button of buttons) button.classList.remove('example-action');
    if (restore) rewind(-1);
    document.getElementById(tab).classList.remove('example-running');
    overlay.remove();
    if (restore) window.scrollTo(...originalScroll);
    history.length = 0;
  }

  async function go(to) {
    destination = Math.max(0, Math.min(last, to));
    if (busy) return;
    if (to > last && index === last) return exit();
    if (destination === index) return;
    busy = true;
    targets = [];
    for (const button of buttons) button.classList.remove('example-action');
    try {
      while (!cancelled && index !== destination) {
        if (destination < index) {
          rewind(destination);
          break;
        }
        const [selector, , apply] = pages[index + 1];
        const finish = exampleCheckpoint(tab);
        exampleRequestSignal = controller.signal;
        try {
          if (index === -1) switchTab(tab);
          const pending = apply?.(typeof selector === 'string' ? resolve(selector) : null);
          if (pending instanceof Promise) {
            overlay.classList.add('preparing');
            tip.querySelector('small').textContent = 'Preparing step ' + numbers[index + 1] + ' of ' + total + '… Esc to cancel.';
            await pending;
          }
        } finally {
          exampleRequestSignal = undefined;
          history.push(finish());
          index++;
        }
      }
      overlay.classList.remove('preparing');
      if (cancelled) exit(true);
      else display();
    } catch (error) {
      exit(true);
      if (!cancelled) showToast(error.message, 6000);
    } finally {
      busy = false;
    }
  }

  function hasSelection() {
    const el = document.activeElement;
    return !window.getSelection().isCollapsed ||
      (el.matches('input, textarea') && el.selectionStart !== el.selectionEnd);
  }

  // Keep native selection, scrolling and copying. Block all edits and page commands.
  for (const type of ['beforeinput', 'dragstart', 'drop', 'contextmenu', 'auxclick', 'dblclick', 'submit']) {
    window.addEventListener(type, event => {
      event.stopImmediatePropagation();
      event.preventDefault();
    }, options);
  }
  window.addEventListener('mousedown', event => {
    event.stopImmediatePropagation();
    if (event.target.closest('button, select, input:not([type="text"]), a')) event.preventDefault();
  }, options);
  window.addEventListener('keydown', event => {
    event.stopImmediatePropagation();
    if (event.key === 'Escape') {
      event.preventDefault();
      cancelled = true;
      controller.abort();
      if (!busy) exit(true);
      return;
    }
    if (event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    if (event.repeat) return;
    switch (event.key) {
      case ',': case '<': case 'Home': go(0); break;
      case '.': case '>': case 'End': go(index === last ? last + 1 : last); break;
      case 'ArrowLeft': case 'ArrowUp': case 'PageUp': go(index - 1); break;
      case 'ArrowRight': case 'ArrowDown': case 'PageDown': go(index + 1); break;
    }
  }, options);
  window.addEventListener('click', event => {
    if (!busy && index === last && buttons.some(button => button.contains(event.target))) {
      exit();
      return;
    }
    event.stopImmediatePropagation();
    event.preventDefault();
    if (!busy && !hasSelection() && event.button === 0) go(index + 1);
  }, options);
  window.addEventListener('resize', position, options);
  window.addEventListener('scroll', position, options);
  go(0);
}
