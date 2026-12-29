# Quantum Operator Algebra Calculator

A browser-based calculator for symbolic quantum-optical operator algebra, built on top of **`cas_qwm`** (*Computer Algebra System for Quantum Wave Mixing*), a SymPy-based library developed in this repository.

The calculator lets you:

- reorder products of bosonic / fermionic operators of a single mode (pattern form, number-operator form, normal order);
- process arbitrary multi-mode quantum expressions into a unique **pattern form** (canonical operators on the left, functions of number operators on the right), optionally keeping the commutator remainder between non-independent modes;
- compute the **Heisenberg-picture evolution** of operator expressions in multimode parametric **wave-mixing** processes (three-wave down-conversion, three-wave frequency conversion / state transfer, four-wave mixing) as a perturbative series in the pump depletion, with or without phase mismatch, and evaluate them under input-state assertions (coherent pump, vacuum signal / idler).

All results are rendered with KaTeX and can be copied as LaTeX. How to use the page is explained in the page itself (**Documentation & Examples**); this file covers installing and running it.

> **Python API:** the `cas_qwm` library is documented in **[cas_qwm_docs/](cas_qwm_docs/README.md)** (one file per layer or model), also served by the calculator as a web page at `/static/cas_qwm.html` (built from it when the server starts). Beyond the web interface it offers Fock states (`FockState`), the solvers' Hamiltonians with their BCH series, results over an explicit number of modes (`WMWrapper.assert_mode_number`, optionally with a phase mismatch per mode), and the exact numerical evolution of given Fock or coherent input states (`cas_qwm.parametric_multimode.numeric`).

---

## Contents

1. [Installation](#installation)
2. [Running the calculator](#running-the-calculator)
3. [Using the calculator](#using-the-calculator)
4. [Architecture](#architecture)
5. [Troubleshooting](#troubleshooting)

---

## Installation

### Requirements

- **Python ≥ 3.10** (developed and tested with Python 3.12)
- A modern web browser (Chrome, Edge, Firefox, Safari)

The Python dependencies are SymPy (`sympy==1.14.0`, with `mpmath`) for the symbolic engine, NumPy and matplotlib for Plot Output, and FastAPI + Uvicorn for the web server. Exact versions are pinned in [requirements.txt](requirements.txt).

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

`requirements.txt` also includes SciPy, which the web page does not use but some numerical modules of `cas_qwm` do. To use only the library, see its [installation notes](cas_qwm_docs/README.md#installation-and-import).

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

> The first calculation of a given wave-mixing preset (and each higher retained order) solves the perturbative equations symbolically and may take from several seconds to minutes. Solutions are cached in the server process, so subsequent calculations with the same preset are fast. Restarting the server clears this cache. Intermediate simplifications are also kept in `cache/bn_simp.sqlite` (by `python main.py`), which survives restarts and is emptied when `cas_qwm` or SymPy change. The server checks the sources of the imported package, including after `install_cas_qwm.py --move`. OPF coefficients use the same simplification store. Ordered products, derivatives and elliptic tail IDs stay local to each process.

To serve several users from one machine (e.g. a lab computer) as a shared server:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

and open `http://<server-address>:8000` in each browser. Each browser keeps its own tables and gets its own id, so the saved expressions of different users stay apart; calculations of different users run concurrently in the server process, interleaved (a short one is not held up by a long one). To keep the intermediate simplifications across restarts as `python main.py` does, set `PYTHONHASHSEED=0` and `CALC_CACHE=cache/bn_simp.sqlite` before starting it. There is no authentication, so expose the server only on a trusted network.

For heavier use, `serve.py` runs several server processes behind one address:

```bash
python serve.py --host 0.0.0.0 --port 8000 --workers 4
```

Each client address gets a worker process of its own (shared only when there are more addresses than workers), which keeps its saved expressions; while it is busy, its requests may also use idle workers that no address owns. The workers share the intermediate simplifications in `cache/bn_simp.sqlite`. `--workers` defaults to half the logical CPUs, `--max-memory` limits the memory of one worker (MB, default 1024; a calculation beyond it fails and the worker is restarted), and `--max-body` the size of a request (MB, default 10).

---

## Using the calculator

The guide to the web interface (expression syntax, the three tabs, the variable tables) and its examples are in the page itself: **Documentation & Examples** at the top right opens them, and hovering over a control or a table row shows what it does. The guide is kept in [static/help.html](static/help.html).

Scripts can also call the JSON endpoints of the server directly; they are described in [http_api.md](http_api.md).

---

## Architecture

A request runs input → parsing → computation → output:

- **Input**: the page (`static/js`) reads the controls and sends the request with the table definitions.
- **Parsing**: the server (`main.py`) passes it to `calculator`, which parses the text against the table entries and saved expressions.
- **Computation**: `calculator` calls `cas_qwm`, or rebuilds saved expressions from the stored objects the browser sends.
- **Output**: the page renders the result.
- **Storage**: lives in the browser (`localStorage`): the tables, and the stored objects of the saved expressions as returned by the server. New symbols are checked (and named) by `calculator` before the page stores them.
- **Plots**: take the same path, with `cas_qwm.parametric_multimode.grouped_evaluation` as the computation.
- **Documentation**: `static/help.html`, opened by `ui.js`.

| Layer | Single Mode | Quantum Expression | WM Evolution | Assertions | Plot Output | Tables & saved expressions | Help |
|---|---|---|---|---|---|---|---|
| **Input** (`static/js`) | `runSingleMode` | `runPf` | `runWm`, `buildWmRequest` | `runWmAssertions`, `readWmAssertions` | `runPlot`, `plotRoles`, `runPlotSection`, `runPlotCombine` | `saveSymbol`, `saveOperator`, `renameEntry`, `extractWorkspaceDefinitions`, `postJson` | `openHelp` |
| **HTTP** (`main.py`) | `/api/single_mode` | `/api/pattern_form` | `/api/wave_mixing`, `/api/wave_mixing/check` | `/api/wave_mixing/assert`, `/api/wave_mixing/assert/exp` | `/api/wave_mixing/plot/params`, `/api/wave_mixing/plot`, `/api/plot/{render, title, section, combine}` | `/api/names/check`, `/api/variable/save`, `/api/variables/clear` | `/static/help.html` |
| **Parsing** (`calculator`) | `eval_single_mode` | `eval_pattern_form`, `single_mode_pat` | `eval_wave_mixing` (`build_context`, `parse_input`), `check_input` | `apply_assertions` | `plot_parameters`, `plot_data`, `section_data`, `figure`, `combine`, `render` | `name_errors`, `latex_keys`, `save_pf_result`, `save_result_variable`, `stored.pack` / `unpack` | – |
| **Computation** (`cas_qwm`) | `BosonPat`, `FermionPat`, `to_normal_order` | `pf`, `PF` | `TWMSolver` / `FWMSolver.get_sol`, `t_to_g`, `WMWrapper`, `cascade` | `WMWrapper.eval_coherent`, `eval_vacuum`, `seeded_separate`, `assert_mode_number` | `grouped_evaluation.curves`, `surface` | – | – |
| **Output** (`static/js`) | `showOutputLatex`, `setBadge` | `showOutputLatex` | `showOutputLatex`, `pickResultLatex` | `showAssertResult` | `renderPlotSpec`, `showPlotImage`, `composeSubplotSvg` | `renderWorkspaceTable`, `renderPresetTable` | `showHelp` |
| **Storage** (`localStorage`) | – | `saveWorkspaceToStorage` | `saveWorkspaceToStorage` | the asserted expressions' configuration | `savePlotStore` (plot objects, subplot) | `reachableDefs`, `keepStoredObjects`, `pruneStoredObjects` | – |

The server keeps only caches: results by `result_id` and the saved expressions of each client (rebuilt from the stored objects when missing), and the solver solutions and simplifications (`cache/bn_simp.sqlite`). Tests follow the same layers: `cas_qwm` branches, the HTTP endpoints by area, the JS layer in Node, and one or two browser flows per area.

---

## Troubleshooting

| Symptom | Remedy |
|---|---|
| Formulas are shown as raw LaTeX | KaTeX could not be loaded. Check the internet connection, or run `python setup_offline.py` once. |
| A calculation seems to hang | Higher retained orders ($\ge 2$) and phase-mismatched presets take considerably longer the first time; wait for the solver, or lower the order. |
| Port 8000 is in use | Start the server on another port: `uvicorn main:app --port 8001`. |
