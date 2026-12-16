# Quantum Operator Algebra Calculator

A browser-based calculator for symbolic quantum-optical operator algebra, built on top of **`cas_qwm`** (*Computer Algebra System for Quantum Wave Mixing*), a SymPy-based library developed in this repository.

The calculator lets you:

- reorder products of bosonic / fermionic operators of a single mode (pattern form, number-operator form, normal order);
- process arbitrary multi-mode quantum expressions into a unique **pattern form** (canonical operators on the left, functions of number operators on the right), optionally keeping the commutator remainder between non-independent modes;
- compute the **Heisenberg-picture evolution** of operator expressions in multimode parametric **wave-mixing** processes (three-wave down-conversion, three-wave frequency conversion / state transfer, four-wave mixing) as a perturbative series in the pump depletion, with or without phase mismatch, and evaluate them under input-state assertions (coherent pump, vacuum signal / idler).

All results are rendered with KaTeX and can be copied as LaTeX.

> **Python API:** the `cas_qwm` library is documented in **[cas_qwm_documentation.md](cas_qwm_documentation.md)**. Beyond the web interface it offers Fock states (`FockState`), the solvers' Hamiltonians with their BCH series, results over an explicit number of modes (`WMWrapper.assert_mode_number`, optionally with a phase mismatch per mode), and the exact numerical evolution of given Fock or coherent input states (`cas_qwm.parametric_multimode.numeric`).

---

## Contents

1. [Project structure](#project-structure)
2. [Installation](#installation)
3. [Running the calculator](#running-the-calculator)
4. [Web interface guide](#web-interface-guide)
   - [Expression syntax (shared by all tabs)](#expression-syntax-shared-by-all-tabs)
   - [Tab 1 — Single Mode](#tab-1--single-mode)
   - [Tab 2 — Quantum Expression](#tab-2--quantum-expression)
   - [Tab 3 — WM Evolution](#tab-3--wm-evolution)
   - [The variable tables](#the-variable-tables)
5. [HTTP API (for scripting)](#http-api-for-scripting)
6. [Troubleshooting](#troubleshooting)

---

## Project structure

```
Calc/
├── cas_qwm/                 # Core symbolic library (see cas_qwm_documentation.md)
│   ├── op_pattern/          #   Layer 1: operator patterns (BosonPat, FermionPat, BosonNum, ...)
│   ├── pattern_perturb/     #   Layer 2: pattern form (PF, pf) and perturbative expansion (PE)
│   ├── parametric_multimode/#   Layer 3: multimode wave-mixing processors and solvers
│   │   ├── sym_sol_wrapped/ #     Multimode operators, WMProcessor, WMWrapper, TWM/FWM solvers, cascaded stages (fwm_sol_2.py: experimental FWM second order)
│   │   ├── numeric/         #     Exact numerical evolution of given input states
│   │   ├── grouped_evaluation.py # Values of expressions over parameter grids (plots)
│   │   └── high_depletion/  #     Experimental, not continued: harmonic resummation of the TWM solutions at high pump depletion
│   ├── jacobi/              #   Jacobi elliptic functions and their polynomial algebra
│   ├── twm_dual_stimulated.py#  Three-wave mixing with two strong inputs
│   ├── opo.py               #   Adjoint Lindbladian on normally ordered symbols, OPO steady state in 1/N_th
│   ├── schwinger.py         #   Collective spins in Schwinger bosons (operators and states)
│   ├── dsolve_pm.py         #   ODE solvers for polynomial × (hyperbolic) trigonometric sources
│   └── wm_variables.py      #   Shared symbols: a_0, a_1, a_2, t, χ, Δk, n_m, g
├── calculator/              # Backend glue between the web UI and cas_qwm
│   ├── common.py            #   Input parsing shared by the tabs (accepted syntax), result ids
│   ├── single_mode.py       #   Tab 1
│   ├── pf_expr.py           #   Tab 2
│   ├── simp_store.py        #   Store of intermediate simplifications kept across server restarts
│   └── wave_mixing/         #   Tab 3
│       ├── parsing.py       #     Solvers, input parsing, order and condition checks
│       ├── eval.py          #     Evaluation, saved expressions rebuilt from their inputs
│       ├── results.py       #     Kept results, saved expressions, exponential form
│       ├── transforms.py    #     Time / gain form, assertions (input states)
│       ├── cascaded.py      #     Cascaded stage of the tab (time symbol, phases)
│       └── plots/           #     Plot Output: data.py (values, parameter roles, sections),
│                            #     processing.py (figures, combined plots, styles, rendering)
├── static/                  # Front-end assets (style.css; optional local KaTeX)
│   └── js/                  #   main.js (start-up), state.js (state, storage), tables.js (variable tables),
│                            #   ui.js (shared widgets), tab1_single.js, tab2_pf.js,
│                            #   tab3_wm/ (general.js: presets, checks, calculation; assertions.js; plot.js)
├── index.html               # Single-page web interface
├── main.py                  # FastAPI server
├── setup_offline.py         # Downloads KaTeX (and optionally pip wheels) for offline use
└── requirements.txt         # Pinned Python dependencies
```

---

## Installation

### Requirements

- **Python ≥ 3.10** (developed and tested with Python 3.12)
- A modern web browser (Chrome, Edge, Firefox, Safari)

The Python dependencies are SymPy (`sympy==1.14.0`, with `mpmath`) for the symbolic engine, NumPy and SciPy for the numerical evaluation (exact numerical evolution, Plot Output), matplotlib for the plots, and FastAPI + Uvicorn for the web server. Exact versions are pinned in [requirements.txt](requirements.txt).

### 1. Get the code

```bash
git clone https://github.com/ZhangHZ-ly/Wave_Mixing_Calculator.git
cd Wave_Mixing_Calculator
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

If you only want to use the `cas_qwm` library from Python (without the web interface), `pip install sympy==1.14.0` is sufficient for the symbolic layers; the `cas_qwm.parametric_multimode.numeric` subpackage (exact numerical evolution) also needs `numpy==2.5.5` and `scipy==1.18.1`, and `cas_qwm.parametric_multimode.grouped_evaluation` needs `numpy`. Import the library from the repository root (or add the repository root to `PYTHONPATH`).

### 4. (Optional) Offline setup

By default the page loads KaTeX (the math renderer) from the jsDelivr CDN. To run the calculator on a machine without internet access, download KaTeX into `static/katex/` once while you are online:

```bash
python setup_offline.py
```

To also prepare the Python packages for an air-gapped machine, download the wheels on a connected machine:

```bash
python setup_offline.py --wheels
```

then copy the whole folder (including `wheels/`) to the target machine and install from it:

```bash
pip install --no-index --find-links=./wheels -r requirements.txt
```

The server automatically uses the local `static/katex/` copy when it exists and falls back to the CDN otherwise.

---

## Running the calculator

From the repository root:

```bash
python main.py
```

and open **<http://127.0.0.1:8000>** in your browser.

`python main.py` starts Uvicorn with auto-reload (convenient while editing the code). For a non-reloading server, or to choose another host / port:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

> The first calculation of a given wave-mixing preset (and each higher retained order) solves the perturbative equations symbolically and may take from several seconds to minutes. Solutions are cached in the server process, so subsequent calculations with the same preset are fast. Restarting the server clears this cache. Intermediate simplifications are also kept in `cache/bn_simp.sqlite` (by `python main.py`), which survives restarts and is emptied when `cas_qwm` or SymPy change.

**Shared server.** To serve several users from one machine (e.g. a lab computer):

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

and open `http://<server-address>:8000` in each browser. Each browser keeps its own tables and gets its own id, so the saved expressions of different users stay apart; calculations of different users run concurrently in the server process, interleaved (a short one is not held up by a long one). To keep the intermediate simplifications across restarts as `python main.py` does, set `PYTHONHASHSEED=0` and `CALC_CACHE=cache/bn_simp.sqlite` before starting it. There is no authentication, so expose the server only on a trusted network.

---

## Web interface guide

The page has three tabs, from the most elementary to the most specialised:

| Tab | Purpose |
|---|---|
| **Single Mode** | Reorder a product of operators of one boson / fermion mode. |
| **Quantum Expression** | Bring any multi-mode expression to pattern form; build up named expressions. |
| **WM Evolution** | Heisenberg evolution of expressions in wave-mixing processes; input-state assertions. |

Every result area offers **Copy LaTeX**. Hovering over a result or table row shows additional details.

### Expression syntax (shared by all tabs)

Expressions are typed as plain text and parsed by SymPy with implicit multiplication enabled.

| Input | Meaning |
|---|---|
| `a b`, `2x`, `x a` | Implicit multiplication (a space or juxtaposition multiplies). |
| `*`, `/`, `+`, `-` | Usual arithmetic. |
| `**` or `^` | Power, e.g. `a**2` or `a^2`. |
| `dag(a)` (also `Dagger(a)`, `dagger(a)`) | Hermitian adjoint $a^\dagger$. Works on whole expressions, e.g. `dag(x a + a^2)`. |
| `N_(a)` (also `BosonNum(a)`) | Number operator $\hat N_a = a^\dagger a$ of a boson mode. |
| `Pat(a, e1, e2, ...)` (also `pattern`) | Operator pattern $a^{e_1}(a^\dagger)^{e_2}a^{e_3}\cdots$. If the first argument is `dag(a)`, the pattern starts with $a^\dagger$. Exponents may be symbols. |
| `BP(a, is_annihilation, e1, ...)`, `FP(c, is_annihilation, e1, ...)` | Explicit boson / fermion pattern (`BosonPat` / `FermionPat`), e.g. `BP(a, True, 2, 2)` $=a^2(a^\dagger)^2$. |
| `exp`, `sin`, `cos`, `sinh`, `cosh`, `tanh`, `sqrt` | Elementary functions; they may take operator arguments, e.g. `cos(N_(a))`. |
| `diff(expr, x)` | Derivative with respect to a commutative symbol. |
| `i` or `I`, `pi` (also `PI`), `e` | Imaginary unit, $\pi$, Euler's number. |

Identifiers you define must be valid Python names (letters, digits, underscores; not starting with a digit) and must not clash with the reserved names above (`i`, `e`, `pi`, `exp`, `dag`, `N_`, `Pat`, `BP`, `FP`, `MMN`, …) or the preset objects of the tab (`diff`, `Derivative`, `Pow`; in Tab 3 also `t`, `g`, `n_m`, `a_0`, `a_1`, `a_2`). The backend checks every new name. Names containing digits or underscores, such as `a1` or `b_1`, are never split into several symbols.

Every other name must be defined in the tab's table: an undefined name is reported as an error (e.g. *Undefined name 'x'*), not taken as a new symbol. A SymPy function name used as a variable (e.g. `gamma*x`, where `gamma` is not in the table) is reported too; defining a symbol of that name in the table makes it a variable. Inputs are evaluated as expressions only: names, function calls, numbers and arithmetic. Quoted text, attribute access (`x.y`) and other Python syntax are rejected, and only SymPy's mathematical functions and constants are available besides the names above. Powers of numbers with more than $10^4$ digits, and numbers beyond $10^5$ given to SymPy functions such as `factorial`, are also rejected.

**Symbols and their LaTeX.** A symbol is one object, which may have several names (table rows): symbols of the same LaTeX (display name) are the same object, so `alpha_0`, `\alpha_0` and `α_0` all denote one symbol. A new row whose LaTeX already belongs to a symbol becomes another name of it and takes its assumptions (and order); editing the LaTeX, assumptions or order of a row changes all names of its symbol, and a symbol cannot take the LaTeX of another one or of a preset symbol (e.g. $t$, $g$, $n_m$ in Tab 3).

A saved expression keeps the definitions it was saved with: when a symbol it uses is deleted from the table, the symbol is kept out of sight for that expression only (other inputs report it as undefined), so the expression can still be rebuilt. An identifier the expression used that was renamed, deleted or overwritten since is noted in its row: *The original identifier of "x" has been removed*. *Reset Defaults* drops the kept definitions together with the saved expressions.

### Tab 1 — Single Mode

Reorders a single-mode operator product $\;c_1^{e_1}\, c_2^{e_2}\, c_3^{e_3}\cdots$ where the operators alternate between annihilation and creation. See corresponding `cas_qwm` documentations [here](cas_qwm_documentation.md#layer-1--cas_qwmop_pattern).

1. **Particle Type** — *Boson* or *Fermion*.
2. **Operator Name** — e.g. `a`, `c`, `b_1`.
3. **First Operator** — whether the left-most factor is an *Annihilation* or a *Creation* operator; the following factors alternate.
4. **Exponent Sequence** — e.g. `1, 2, 1` means $a\,(a^\dagger)^2 a$. Exponents may be symbolic (e.g. `1, n_1, 2`); any character other than letters, digits and underscores acts as a separator.
5. Choose an action:
   - **Original Expression** — show the product as entered;
   - **Rewrite to PatForm** — the pattern form: a power of $a$ or $a^\dagger$ on the left times a function of $\hat N$ (for bosons), or the collapsed form among $0, 1, c, c^\dagger, c^\dagger c, c c^\dagger$ (for fermions);
   - **Normal Order** — all creation operators to the left.

   The result panel also states whether the result is Hermitian.
6. **Import to Tab 2 as PF** saves the result as a named variable in the Tab 2 table, so it can be reused in further expressions. The operator and the exponent letters missing from the Tab 2 table are added to it (the letters as nonnegative integer symbols).

*Example:* boson `a`, first operator *Annihilation*, exponents `1, 2, 1` → PatForm $(1+\hat N)\hat N$, normal order $2a^\dagger a + (a^\dagger)^2 a^2$.

### Tab 2 — Quantum Expression

Brings an arbitrary expression of commutative symbols and boson / fermion operators to **pattern form**: a sum of terms, each being a product of canonical-operator powers (one per mode, on the left) and a function of number operators (on the right). The pattern form is unique, so two expressions are equal if and only if their pattern forms coincide. See corresponding `cas_qwm` documentations [here](cas_qwm_documentation.md#pf--pattern-form).

1. Make sure every symbol and operator you use is defined in the **Defined Expressions** table below the input (by default: boson `a`, fermion `c`, real symbol `x`). Add new ones with **Add / Create ▼** → *New Commutative Symbol*, *New Boson Operator / Mode*, *New Fermion Operator / Mode*.
2. Type the expression in **Expression Input**, e.g. `(x*a + dag(a))**2` or `Pat(a, 1, 2) + H` with a saved variable `H`.
3. Click
   - **Calculate** — assumes that different modes are mutually independent (all commute);
   - **Calculate with Remainder** — keeps track of the commutators generated between different modes while reordering, and shows them in a separate **remainder** panel (e.g. terms like $[a, b^\dagger]$). Use this when your modes are not independent. The remainder itself cannot be saved as a variable.
   
   Tick **Expand output** (next to the input label) to multiply out products and integer powers in the number-operator coefficients of the result and of the remainder. Terms that cancel then vanish, e.g. $1-(1+\hat N)+\hat N \to 0$. Function arguments such as $\cos(1+\hat N)$ are left as they are. The option is remembered by the browser.
4. **Save to Table as PF** stores the result (in expanded form if *Expand output* was ticked) under a name (e.g. `H`) for later inputs such as `H^3`.

*Example:* with real `x`, `(x*a + dag(a))**2` → $x^2 a^2 + x(1+\hat N) + x\hat N + (a^\dagger)^2$.

### Tab 3 — WM Evolution

Computes the time evolution $O(t)$ of operator expressions in a multimode parametric wave-mixing process, expressed in terms of the input ($t=0$) operators, as a perturbative series in the depletion of the strong driving field. See corresponding `cas_qwm` documentations [here](cas_qwm_documentation.md#twmsolver--fwmsolver).

#### Physical model and notation

Three field groups take part: mode 0 (pump, high frequency) and modes 1, 2 (signal and idler). Each weak field is in general **multimode**: the evolution couples every signal mode to its partner idler mode, and multimode sums are shown as $\sum_\text{modes}(\cdots)$. The symbol $n_m$ denotes the number of mode pairs.

| Preset | Strong (driving) field | Hamiltonian structure |
|---|---|---|
| **Down-conversion** (TWM) | pump $a_0$ | $a_0 \to a_1 + a_2$ |
| **Frequency Conversion / State Transfer** (TWM) | idler $a_2$ | $a_0 \leftrightarrow a_1$, driven by $a_2$ |
| **Four-Wave Mixing** | pump $a_0$ (degenerate) | $2a_0 \to a_1 + a_2$, including self- and cross-phase modulation |

In the three-wave-mixing case the Heisenberg equations are
$\dot a_0 = -i\chi\, a_1 a_2\, e^{-i\Delta k t}$,
$\dot a_1 = -i\chi\, a_0 a_2^\dagger\, e^{i\Delta k t}$,
$\dot a_2 = -i\chi\, a_1^\dagger a_0\, e^{i\Delta k t}$.

#### Step 1 — Process presets

Configure these **before** evaluating an expression:

- **Mixing Process Type** — *Down-conversion*, *Frequency Conversion / State Transfer*, or *Four-Wave Mixing*.
- **Phase-Matching Condition** — *Phase Matched* ($\Delta k = 0$; for FWM: *SPM Compensated*, $\Delta k = 2\chi \hat N_0$) or *Arbitrary Phase Mismatch* (keeps $\Delta k$ as a symbol).
- **Retained Order** — the perturbative order kept in the result. The strong field is of order $-1$, the weak fields of order $0$, and $\chi$ of order $1$ (TWM) or $2$ (FWM): order $0$ is the undepleted-pump approximation, order $1$ adds the first pump-depletion correction. A result can be accurate to a lower order than the preset (e.g. when it uses a saved variable of a lower order); its actual order is reported and saved with it. The four-wave-mixing solutions reach order $2$ for the pump and $1$ for the weak fields, so e.g. $\hat N_0(t)$ at preset order $2$ is accurate to order $1$.

#### Step 2 — Enter the expression

In addition to the general syntax, the following objects are predefined in this tab:

| Name | Meaning |
|---|---|
| `a_p`, `a_s`, `a_i` | **Evolved** pump, signal, idler operators at time $t$ (displayed as $a_0, a_1, a_2$). |
| `a_0`, `a_1`, `a_2` | **Input** operators at $t = 0$. |
| `A` | Multimode canonical operator at $t=0$: $\sum_\text{modes} a_1 a_2$ (down-conversion) or $\sum_\text{modes} a_1 a_2^\dagger$ (state transfer). |
| `N_t` | Multimode number operator at $t=0$: $\sum_\text{modes}(1 + \hat N_1 + \hat N_2)$ (down-conversion) or its state-transfer counterpart. |
| `MMN(a_s)` | Multimode number operator $\sum_\text{modes} \hat N_1$; `MMN(a_s, d)` adds a shift $d$ per mode. |
| `MMN2(d)` | `N_t` shifted by $d\,n_m$. |
| `nlc`, `pm` | Nonlinear coupling $\chi$ and phase mismatch $\Delta k$. |
| `alpha_0`, `alpha_2`, `beta_0`, `beta_1`, `beta_2` | Coherent amplitudes of the assertions: $\alpha_0$ / $\alpha_2$ of the drive (down-conversion and four-wave mixing / state transfer), $\beta_j$ of a seeded mode $a_j$. Built-in table rows of fixed order (the drive amplitude of the drive's order, the others of order 0) whose assumptions can be set, e.g. a positive $\alpha_0$. |
| `t`, `g` | Time and parametric gain. |
| `n_m` | Number of mode pairs. |

**Multiplication rule.** Implicit multiplication (a space, e.g. `dag(a_s) a_s`) is the **multimode product**: paired weak-field operators are summed over all modes, giving e.g. $\sum_\text{modes}\hat N_1(t)$. An explicit `*` (e.g. `dag(a_s)*a_s`) is the **single-mode product**, i.e. the observable of one signal mode. Ticking **Single-mode processing** replaces all multimode operators with single-mode ones ($n_m = 1$). For down-conversion, the select between *Single-mode* and *processing* chooses **non-degenerate** (default) or **degenerate** processing; it takes effect only while the box is ticked. Degenerate processing merges signal and idler into one mode $a_1$ ($H = \chi(a_0^\dagger a_1^2 + a_0 a_1^{\dagger 2})/2$): both products then act on this mode, either vacuum assertion puts it in vacuum, and a cascaded stage uses the phase $\varphi_1$ only.

Examples:

- `dag(a_p) a_p - N_(a_p)` — pump depletion $\hat N_0(t) - \hat N_0(0)$ (`N_(·)` of an evolved operator is the number operator of the corresponding input mode);
- `dag(a_s) a_s` — total signal photon number at time $t$;
- `dag(a_s)*a_s` — photon number of a single signal mode;
- `a_s a_i` — two-mode correlation $\sum_\text{modes} a_1(t)a_2(t)$.

**Cascaded system.** Tick *Cascaded system: time* to let the calculated expression evolve through a second, identical wave-mixing stage for a further time $t_c$. Along the light path this stage comes first: the input operators of the expression (of the stage of time $t$) become the output operators of the stage of time $t_c$. The time box defaults to `t` (the same duration as the expression's stage); you can replace it with the name of a new or existing custom commutative symbol, e.g. `t_c`. The phase boxes $\varphi_0, \varphi_1, \varphi_2$ (default 0) give each field a phase between the stages, $a_k \to e^{i\varphi_k} a_k(t_c)$; the multimode operators take the phases of their two fields. A phase is a real number (e.g. `pi/2`), a real custom symbol, or a new name (created as a real symbol; a name whose LaTeX is that of an existing symbol becomes another name of it). New names are added to the Tab 3 table before the calculation (Plot Output adds them again if they were deleted since). The boxes can be edited at any time, but they only take effect while the checkbox is ticked. An empty time box means `t`, an empty phase box 0.

#### Step 3 — Calculate and read the result

Click **Calculate Evolution**. The result is shown as a function of time $t$; **Display in terms of gain** rewrites it in terms of the parametric gain operator $\hat g$ (e.g. $\hat g = \chi t\sqrt{\hat N_0}$ for phase-matched down-conversion), which usually gives a much more compact form. Click again to switch back to time.

**Save to Table** stores the result (in its time or gain form) as a named variable that can be reused in later Tab 3 expressions — for example, save `dag(a_s) a_s` as `Ns` and then compute `Ns^2 - Ns`. The variable is recorded with the order its result actually reaches; when this is below the preset (see Step 1), a notice is shown after the calculation and the save dialog marks it. A result of a cascaded system is saved with its cascaded stage, applied again if the backend has to rebuild it.

Before calculating, the page checks your expression against the presets and warns you when

- a referenced variable was computed with a **lower retained order** than the current preset (*Force Continue* proceeds anyway; the result then carries the order it actually reaches, which is shown and saved instead of the preset order), or
- a referenced variable was computed under a **different mixing process** or **single-mode setting** (including degenerate vs. non-degenerate single mode) (results would be mathematically inconsistent).

#### Step 4 — Input State Assertions

Switch to the **Input State Assertions** sub-tab to evaluate the expression for specific input states at $t=0$. Tick any combination of

- *Pump input is in coherent state* $|\alpha_0\rangle$ (state transfer: *Idler*, $|\alpha_2\rangle$),
- *Signal input is in vacuum state* $|0\rangle_1$,
- *Idler input is in vacuum state* $|0\rangle_2$ (state transfer: *Pump*, $|0\rangle_0$),

and click **Calculate under Assertions**. With all three ticked, the result is the expectation value; with only some ticked, it is a partial expectation value that remains an operator in the other modes. The gain display uses the scalar gain $g$ (e.g. $g = \chi t|\alpha_0|$).

*Example:* down-conversion, phase matched, order $0$, input `dag(a_s) a_s`, all three assertions → $n_m \sinh^2(\chi t|\alpha_0|) = n_m\sinh^2 g$.

**Coherent seeding.** Tick *Coherent seeding in separate* [mode], *coupled with* [mode] to put one separate weak mode in a coherent state $|\beta_j\rangle$, whose amplitude carries the index of its mode. In down-conversion and four-wave mixing, the seeded mode is always the signal, $|\beta_1\rangle$. It can be coupled with another coherent state $|\beta_2\rangle$ of the idler, with the vacuum $|0\rangle_2$, or (down-conversion only) with *itself (degenerate)*: a degenerate mode where signal and idler coincide. In state transfer, the seeded mode is either the signal $|\beta_1\rangle$ or the pump $|\beta_0\rangle$, coupled with the other one in a coherent state or in vacuum. The seeded modes are of order 0 like the other weak modes, so they are averaged exactly rather than perturbatively:

- *Multimode processing*: the seeded modes are taken out of every multimode sum, and the rest of the sum keeps the mode count $n_m$ (rather than $n_m - 1$); the vacuum assertions apply to the other modes. Once seeding is ticked, a further checkbox chooses whether the single-mode weak-field operators of the expression (e.g. `a_s`) are the seeded mode itself or another, unseeded mode. A degenerate seed can only be observed through single operators such as `a_s`, not through single-mode products of signal and idler.
- *Single-mode processing*: the weak modes themselves are in the seeded states, and their vacuum assertions are not used. With degenerate single-mode processing, the degenerate mode is in $|\beta_1\rangle$; a degenerate seed requires multimode or degenerate single-mode processing.

*Example:* as above, with the signal seeded in $|\beta_1\rangle$ → $n_m\sinh^2 g + \sinh^2 g + |\beta_1|^2\cosh^2 g$; the middle term is the vacuum noise of the seeded pair (the rest of the sum keeps $n_m$).

Results evaluated under assertions are expectation values. Besides **Display in terms of gain** and **Copy LaTeX**, the output area offers:

- **Display in exponentials**: the displayed result rewritten with exponentials (`rewrite(exp)`, then expanded). In terms of gain, the gain form itself is rewritten, i.e. $t$ is converted to $g$ before the rewriting. Click again to switch back.
- **Save to Table**: saves the result to the Tab 3 table as an **Asserted Expression** (its own badge), together with its assertion configuration: the asserted input states, the preset order and the cascaded stage, if any. Clicking the row shows this configuration read-only. If the backend no longer holds the value (e.g. after a restart), it rebuilds it from the source input and applies the same assertions again, with the symbols it was saved with (also those of its cascaded stage).

An asserted expression can be referenced in later Tab 3 inputs like any saved expression. When an input combines an asserted expression with content under no assertions (e.g. `a_s`, or saved expressions of operators) or with an asserted expression of another configuration, an *Assertion Inconsistency Warning* lists the mixed items before the calculation; you can cancel or force continue. Seeding is not compared, so an expression asserted only by seeding is treated like an unasserted one. Under the Single Mode preset, a seeded expression saved under Multimode keeps only its seeded modes (the multimode rest and $n_m$ are set to zero); a degenerate seed is evaluated again from its source input in degenerate single-mode processing. The seed's degeneracy must match that of the preset, otherwise the calculation stops with an error.

#### Step 5 — Plot Output

The **Plot Output** sub-tab calculates or plots the expectation value of the last calculation in the main area (its input and presets, including a cascaded stage) with the drive in a coherent state and the multimode weak fields in vacuum. The coherent seeding row is the same as in the assertions, and its choice applies to both. Expressions with custom boson or fermion modes are not accepted.

The parameters of the expectation value are listed in a table: each has its values, an axis / legend title (`$...$` as LaTeX; blank: the parameter) and, if it is not known to be real, the treatment of complex values: Auto, Re, Im, abs or arg on an axis (Auto: Re of real values, abs otherwise) and in a legend (Auto: the full values), or Re/Im and abs/arg for ranges in the complex plane. The values are

- blank;
- a value, e.g. `0.5`, `pi/2` or `1+0.5i`;
- discrete values separated by commas or spaces, e.g. `1, 5 10`;
- a range `a~b` (or `a;b`), e.g. `0~2`. The ends may be complex, e.g. `-1-i ~ 1+i`: the parameter runs along the segment between them, or, treated by Re/Im, over the rectangle with these corners (a line when their real or imaginary parts are equal). Treated by abs/arg, the range is the modulus (real, e.g. `0~2`) and the argument runs over $0$ to $2\pi$; a single positive value is a modulus, with the argument $0$ to $2\pi$ as the variable.

**Plot / Calculate** gives, by the kinds of the values:

- single values and blanks only: the expectation value with the single values substituted (and its number when no blank is left);
- up to three discrete or ranged parameters, at most one of them ranged, and single values for the others: a 2D plot. The ranged parameter, or else the first discrete one, is the x axis (curves for a range, points for discrete values); the next discrete parameters are drawn by color (at most 6 values: blue, red, green, gray, yellow, purple) and by line style (solid, dashed, dash-dot) or marker (dot, open square, cross), at most 3 values;
- two ranged parameters, or one ranged parameter over the complex plane (a surface over its real and imaginary parts), and single values for the others: a 3D surface, which can be rotated by dragging. A cascade phase is drawn as the angle of polar coordinates, with the other parameter as the radius (of two phases, the first one is the angle).

A 3D plot keeps its expectation value as a function of the two variables. **Plot Section** below it draws, as a 2D plot, the values on the line between two points (`x, y`, or a complex number for the Re/Im plane) within the plotted range, or, for polar coordinates, on the line through the origin at a given angle (the values at the angle $+\pi$ at negative radii).

The roles follow the order of the table, which can be changed by dragging the rows; the role column shows them. For other inputs the button is disabled, and hovering over it lists the legal input formats. The y-axis and titles can be entered next to the button (`$...$` as LaTeX; blank: the expectation value and the main input). **Parameters in terms of gain** switches between the time and the gain form, each keeping its own values. A complex expectation value is plotted by the selected **Complex output treatment** (Re, Im, abs or arg; by default Re for real values, abs otherwise).

The actions below the result appear once it is shown. An expression has those of the assertion result: **Display in terms of gain**, **Display in exponentials**, **Copy LaTeX** and **Save to Table**, which saves it as an asserted expression with the Plot Output assertions and the assigned values (applied again when it is rebuilt). The time / gain switch, the exponentials and saving need the drive amplitude, the coupling and the time (gain) left unassigned; otherwise the expression is shown in the form of the parameters only. A plot or subplot has **Save Plot Object** and **Download SVG**.

**Save Plot Object** keeps the shown plot, with its data (and the view of a surface), or the shown subplot in the plot-object table under a name, in the browser. Each object can be shown again, added to the subplot, renamed or deleted; clicking its row shows the details of its generation (main input, presets, seeding, expectation value and parameter values). **Show Subplot** displays the subplot: the added objects become vector images (surfaces at their saved view), placed on a grid whose figure size (in inches, as in matplotlib), rows, columns and cell spans can be set, with a gap between the cells, an optional figure title (`$...$` as LaTeX) and optional cell labels (a), (b), … above the cells. A subplot saved as an object can be added to another subplot. **Download SVG** saves the shown figure. **Show Subplot**, **Clear Subplot** and **Combine Selected** are above the table.

**Combine Selected** draws the 2D plots selected in the table in one plot. They need at most one legend each and the same x parameter, range and legend values; their curves are told apart by the next unused legend dimension (color, or else line style / marker, which also limits their number), with the original plot titles as the legend entries. The plot title and the legend title are entered for the combination. Two plots can share a dual y axis; otherwise differing y-axis labels need a common one.

#### Example — loss between the cascaded stages

Tab 3 has no loss input. A loss between the stages, where each field $a_k$ meets a vacuum mode $v_k$ at a beam splitter of transmission $\eta_k$, $a_k \to \sqrt{\eta_k}\,a_k + \sqrt{1-\eta_k}\,v_k$, can be composed from results at order 0, where the evolution is linear in the weak fields:

- **Weak fields, equal transmission $\eta$.** For an observable $O$ quadratic in the weak operators (photon numbers, correlations, quadrature variances; no linear terms), $\langle O\rangle = \eta\,\langle O\rangle_\text{cascaded} + (1-\eta)\,\langle O\rangle_\text{single}$, where the second term is the vacuum entering at the loss and evolving through the expression's stage alone. For down-conversion, phase matched, order 0:
  1. enter `dag(a_s) a_s`, tick *Cascaded system* with the time `t_c`, calculate under the assertions coherent pump, vacuum signal and idler, and save the result as `Nc`;
  2. untick *Cascaded system*, calculate under the same assertions and save the result as `Ns`;
  3. add a custom symbol `eta` and calculate `eta*Nc + (1 - eta)*Ns`.
- **Drive, transmission $\eta_0$.** At order 0 the drive enters the expression's stage only through its gain $g = \chi t\sqrt{\hat N}$ ($\hat N$ the drive number; three-wave mixing, phase matched), so its loss turns the time $t$ of that stage into $\sqrt{\eta_0}\,t$, while $t_c$ stays. In Plot Output, give `t` the value $\sqrt{\eta_0}$ times the stage length.
- **General case** (different transmissions, any expression). Write the result of the expression's stage in normal order in its input operators, with the multimode sums split (e.g. $\sum(1+\hat N_1+\hat N_2) = n_m + \sum\hat N_1 + \sum\hat N_2$), and insert the beam-splitter relation: averaged over the vacuum modes, every normally ordered term containing a $v_k$ vanishes, so each term only gains $\eta_k^{(p_k+q_k)/2}$, where $p_k$ and $q_k$ are its numbers of creation and annihilation operators of the weak field $k$ (e.g. $\sum\hat N_1 \to \eta_1\sum\hat N_1$, $\sum a_1 a_2 \to \sqrt{\eta_1\eta_2}\sum a_1 a_2$; constants are unchanged). Enter the rescaled expression in the input operators (`a_1`, `a_2`, `MMN(a_s)`, `A`, ...), with the drive loss as above, and calculate it with the cascaded stage. For equal transmissions and a quadratic observable, this gives the first item.

**Higher orders (`cas_qwm` API).** Beyond order 0, the functions of the drive number are not only rescaled but averaged over the binomial thinning of its photons. `PE.loss_pf` applies a loss to a pattern form at a given order, and `cascade` (in `cas_qwm.parametric_multimode`) evolves an expression through a preceding stage (see [Cascaded stages](cas_qwm_documentation.md#cascaded-stages--cascade)):

```python
from sympy import Symbol
from cas_qwm import TWMSolver, WMWrapper
from cas_qwm.parametric_multimode import cascade

s, order = TWMSolver(dc=True), 1
a = s.get_sol(order)                                  # a_0(t), a_1(t), a_2(t): the expression's stage
w = (a[1].adjoint() * a[1]).assert_mode_number()      # photon number of one signal mode, in that stage's inputs
eta = {f'a_{k}': Symbol(f'eta_{k}', positive=True) for k in range(3)}
w = WMWrapper(s.processor, {k: s.pe.loss_pf(v, eta, order) for k, v in w.dict_repr.items()})
res = cascade(w, s, order, t=Symbol('t_c', positive=True))   # loss, then a preceding stage of time t_c
```

### The variable tables

Tabs 2 and 3 each have a **Defined Expressions** table holding the symbols, operators and saved expressions available to the input:

- **Click** a row to edit it (identifier, LaTeX display text, notes, mathematical assumptions such as *Real*, *Integer*, *Non-negative*, *Positive*). In Tab 3, the detail view also shows each item's **leading order** and the **accuracy (order)** it was computed with; the leading order of custom symbols and boson modes is editable, as an integer, a decimal or a fraction such as `1/2` (kept exact).
- **Right-click** a row for *Edit*, *Insert into Input* (inserts the identifier at the cursor) and *Delete*.
- **Add / Create ▼** adds new symbols, modes, or saves the current answer.
- **Reset Defaults** restores the default table of the tab (removing your own entries); in Tab 3, **Restore Base Solutions** only re-adds or un-renames the evolved operators `a_p`, `a_s`, `a_i`, and asks you to rename or delete any variable that currently occupies one of these names.

The **Display Text (LaTeX)** of an item only changes how it is rendered (e.g. identifier `omega`, display `\omega_0`).

Table contents are stored in your browser's local storage, so they survive page reloads and server restarts. Clearing the browser's site data resets them.

---

## HTTP API (for scripting)

The web page talks to the FastAPI backend through JSON endpoints, which can also be called directly. Interactive documentation of all request / response schemas is generated automatically at **<http://127.0.0.1:8000/docs>** while the server is running.

| Endpoint | Purpose |
|---|---|
| `POST /api/single_mode` | Tab 1 calculation. |
| `POST /api/pattern_form` | Tab 2 calculation (`use_rem` for the remainder mode). |
| `POST /api/wave_mixing` | Tab 3 evolution of an expression. Besides `text`, `process`, `mismatch`, `order` and `use_gain`, it accepts `single_mode` and `degenerate` (effective only together with `single_mode` in down-conversion), and the cascaded stage `cascade_symbol` (the further evolution time; omitted: no cascade) with `cascade_phases` (the phases of the input operators); symbols among them must be listed in `symbols`. A symbol in `symbols` may carry its table `id` (the value of saved expressions' `refs`), `hidden` (bound only in the saved expressions referencing it) and `obj_id`, shared by the names of one symbol object; different symbols displayed alike are refused. The response `order` is the accuracy order the result actually reaches; `has_default_ops` tells whether the default modes remain. |
| `POST /api/wave_mixing/assert` | Tab 3 evaluation under input-state assertions: `coherent_drive`, `vacuum_signal`, `vacuum_other_weak`, and the coherent seeding `seed_mode` (omitted: no seeding; down-conversion `1` signal / `0` degenerate, state transfer `1` signal / `0` pump, ignored for four-wave mixing), `seed_vac_c` (coupled mode in vacuum, else coherent) and `seed_observed`, besides the fields of `/api/wave_mixing`. |
| `POST /api/wave_mixing/check` | Pre-calculation checks of a Tab 3 request: `condition_conflicts` (referenced saved expressions created under another process or single-mode setting: `{name, reason}`), `assertion_conflicts` (asserted expressions mixed with unasserted content or another assertion configuration: `{name, kind}`, with `kind` `asserted` (and its `assertion`, `process` and `single_mode`), `seeded`, `saved` or `operator`; the frontend writes the reasons), and `insufficient_orders` (saved expressions, or four-wave-mixing evolved operators, recorded below the order their terms need: `{name, kind, order, required_order}`). |
| `POST /api/wave_mixing/plot/params` | Parameters (`symbols`: `{key, latex, real, angle}`), LaTeX and the largest numbers of colors and line styles (`limits`) of the Plot Output expectation value: the fields of `/api/wave_mixing/assert`, with the assertions fixed to coherent drive and vacuum. |
| `POST /api/wave_mixing/plot` | The same request with `params` (`[{key, value, label, component}]` in table order), `component` (`auto`, `re`, `im`, `abs`, `arg`), `title` and `ytitle`: the expression (`kind: expr`, `latex`, `numeric`; with `savable`, also `result_id`, `latex_t`, `latex_g` and the `assertion` configuration, else a `note`), or the plot specification `spec` and image (`svg`, or `png` for a surface). |
| `POST /api/plot/render` | Image of a plot specification (`spec`, with the view of a surface) as `svg` or `png`; `rasterize` for surfaces in SVG. |
| `POST /api/plot/title` | SVG of a figure title alone (`text`, `$...$` as LaTeX; font `size` in pt), cropped to the text: the title of a subplot. |
| `POST /api/plot/section` | 2D section of a 3D plot specification `spec`: the line from `start` to `end` (`"x, y"`), or at `angle` for polar coordinates; returns the plot specification `spec` and an SVG. |
| `POST /api/plot/combine` | Combined 2D plot of `specs` with `title`, `legend_title`, `dual_y` and `ylabel`; with `check`, only its legend dimension, limit and whether the y-axis labels differ. |
| `POST /api/wave_mixing/assert/exp` | Exponential form (LaTeX) of a Tab 3 result (`result_id`); `use_gain` for the gain form. |
| `POST /api/variable/save` | Save a Tab 2 / Tab 3 result (`result_id`) as the saved expression of definition `id`; `status` is `expired` if the result is no longer kept (it is then rebuilt from its source input when used). Named expressions sent with a request may carry the `assertion` configuration of an asserted expression, or the `cascade` stage (`{symbol, phases, order}`) of a cascaded result without assertions, which is applied again when it is rebuilt. |
| `POST /api/names/check` | Errors (`errors`, `''` for a valid name) of `names` as identifiers of new table entries of `workspace` (`tab2` / `tab3`): invalid identifiers, reserved names and preset objects. For the symbol display texts `latex`: their normalized LaTeX (`latex_keys`; alike displays give the same key) and the preset symbol displayed alike (`latex_presets`, `''` if none). |
| `POST /api/variables/clear` | Drop the saved expressions kept for the Tab 2 or Tab 3 table (`workspace`: `tab2` / `tab3`; used by *Reset Defaults*). |

Calculation responses of Tab 2 and Tab 3 carry a `result_id` (the last 256 results are kept). Saved expressions are kept per client, given by the `X-Client-Id` header (requests without it share the client `local`); a request keeps only those of the client among its `named_expressions` (the others are rebuilt from their source inputs when needed), and a client idle for a day loses them. Custom orders apply only to the request that sends them.

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/wave_mixing \
     -H "Content-Type: application/json" \
     -d '{"text": "dag(a_s) a_s", "process": "twm_dc", "mismatch": false, "order": 0, "use_gain": true}'
```

For anything beyond the web workflow, use the `cas_qwm` library directly — see **[cas_qwm_documentation.md](cas_qwm_documentation.md)**.

---

## Troubleshooting

| Symptom | Remedy |
|---|---|
| Formulas are shown as raw LaTeX | KaTeX could not be loaded. Check the internet connection, or run `python setup_offline.py` once. |
| A calculation seems to hang | Higher retained orders ($\ge 2$) and phase-mismatched presets take considerably longer the first time; wait for the solver, or lower the order. |
| *"… is not defined"* / parsing error | Every symbol and operator must be defined in the tab's table. Check for typos and for reserved names. |
| Order or condition warning dialog | A referenced saved variable was computed with a lower order or under a different preset. Recompute it under the current preset, or choose *Force Continue* (the result then reaches a lower order, which is reported and saved). |
| Result order below the preset | A factor limits the accuracy of a product: a saved variable of a lower order, or (four-wave mixing) the highest order the solutions apply to. |
| Port 8000 is in use | Start the server on another port: `uvicorn main:app --port 8001`. |
