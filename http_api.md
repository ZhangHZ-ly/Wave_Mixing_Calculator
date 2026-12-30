# HTTP API of the calculator server

The web page talks to the FastAPI backend through JSON endpoints, which can also be called directly. Interactive documentation of all request / response schemas is generated automatically at **<http://127.0.0.1:8000/docs>** while the server is running.

| Endpoint | Purpose |
|---|---|
| `POST /api/single_mode` | Tab 1 calculation: `latex`, `is_hermitian`, `note`, and `pat` (`source`: the product as a Tab 2 input, `operator`, `kind`, `unknowns`: its unknown exponents). |
| `POST /api/pattern_form` | Tab 2 calculation (`use_rem` for the remainder mode). |
| `POST /api/wave_mixing` | Tab 3 evolution of an expression. Besides `text`, `process`, `mismatch`, `order` and `use_gain`, it accepts `single_mode` and `degenerate` (effective only together with `single_mode` in down-conversion), and the cascaded stage `cascade_symbol` (the further evolution time; omitted: no cascade) with `cascade_phases` (the phases of the input operators); symbols among them must be listed in `symbols`. Table entries: see below. The response `order` is the accuracy order the result actually reaches; `has_default_ops` tells whether the default modes remain. |
| `POST /api/wave_mixing/assert` | Tab 3 evaluation under input-state assertions: `coherent_drive`, `vacuum_signal`, `vacuum_other_weak`, and the coherent seeding `seed_mode` (omitted: no seeding; down-conversion `1` signal / `0` degenerate, state transfer `1` signal / `0` pump, ignored for four-wave mixing), `seed_vac_c` (coupled mode in vacuum, else coherent) and `seed_observed`, besides the fields of `/api/wave_mixing`. |
| `POST /api/wave_mixing/check` | Pre-calculation checks of a Tab 3 request: `condition_conflicts` (referenced saved expressions created under another process or single-mode setting: `{name, reason}`), `assertion_conflicts` (asserted expressions mixed with unasserted content or another assertion configuration: `{name, kind}`, with `kind` `asserted` (and its `assertion`, `process` and `single_mode`), `seeded`, `saved` or `operator`; the frontend writes the reasons), and `insufficient_orders` (saved expressions, or four-wave-mixing evolved operators, recorded below the order their terms need: `{name, kind, order, required_order}`). |
| `POST /api/wave_mixing/plot/params` | Parameters (`symbols`: `{key, latex, real, angle}`), LaTeX and the largest numbers of colors and line styles (`limits`) of the Plot Output expectation value: the fields of `/api/wave_mixing/assert`, with the assertions fixed to coherent drive and vacuum. |
| `POST /api/wave_mixing/plot` | The same request with `params` (`[{key, value, label, component}]` in table order), `component` (`auto`, `re`, `im`, `abs`, `arg`), `title` and `ytitle`: the expression (`kind: expr`, `latex`, `numeric`; with `savable`, also `result_id`, `latex_t`, `latex_g` and the `assertion` configuration, else a `note`), or the plot specification `spec` and image (`svg`, or `png` for a surface). |
| `POST /api/plot/render` | Image of a plot specification (`spec`, with the view of a surface) as `svg` or `png`; `rasterize` for surfaces in SVG. |
| `POST /api/plot/title` | SVG of a figure title alone (`text`, `$...$` as LaTeX; font `size` in pt), cropped to the text: the title of a subplot. |
| `POST /api/plot/section` | 2D section of a 3D plot specification `spec`: the line from `start` to `end` (`"x, y"`), or at `angle` for polar coordinates; returns the plot specification `spec` and an SVG. |
| `POST /api/plot/combine` | Combined 2D plot of `specs` with `title`, `legend_title`, `dual_y` and `ylabel`; with `check`, only its legend dimension, limit and whether the y-axis labels differ. |
| `POST /api/wave_mixing/form` | Another display form (LaTeX) of a Tab 3 result (`result_id`): `form` `sum` (product-to-sum of the hyperbolic / trigonometric functions) or `exp` (exponentials); `use_gain` for the gain form. |
| `POST /api/variable/save` | Save a Tab 2 / Tab 3 result (`result_id`) as the saved expression of definition `id`; returns its `stored` object (see below), or `status: expired` if the result is no longer kept. |
| `POST /api/names/check` | Errors (`errors`, `''` for a valid name) of `names` as identifiers of new table entries of `workspace` (`tab2` / `tab3`): invalid identifiers, reserved names and preset objects. For the display texts `latex` of symbols and operators: their normalized LaTeX (`latex_keys`; alike displays give the same key) and the key of the preset symbol or initial operator displayed alike (`latex_presets`, `''` if none). |
| `POST /api/variables/clear` | Drop the saved expressions kept for the Tab 2 or Tab 3 table (`workspace`: `tab2` / `tab3`), except the definition ids in `keep` (*Reset Defaults* keeps none; a table change keeps those still referenced). |

Calculation responses of Tab 2 and Tab 3 carry a `result_id` (the last 256 results are kept). Custom orders apply only to the request that sends them.

### Table entries

- Each entry of `symbols` and `operators` may carry its table `id` (the value of the saved expressions' `refs`) and `hidden` (no name: found only through `refs`).
- `obj_id` names the object of a custom symbol (shared by the names of one symbol) or custom operator (default: its name, with its order appended if not 0). An object keeps one order for all requests of a server process (until it has not been used for over 2000 other objects): an entry of another order needs another `obj_id`. Different objects (symbols or operators) displayed alike are refused.
- Preset objects are named by the entries carrying their key: `builtin_key` of a symbol (`nlc`, `pm`, the coherent amplitudes, which keep their general definitions), `key` of an operator (`t`, `g`, `n_m` and `a_0`–`a_2` with `"type": "preset"`; `a_p`, `a_s`, `a_i` with `"type": "evolved_op"`). A key no entry carries is its own name.
- Custom boson operators (`"type": "operator"`) take their `order`; fermions are of order 0.

### Saved expressions

- Kept per client, given by the `X-Client-Id` header (requests without it share the client `local`). A request keeps only those of the client among its `named_expressions`; a client idle for a day loses them.
- An expression the server does not hold is rebuilt from its `stored` object, else from its `source_input`, whose names are bound to the entries of `refs` (name → entry id), with its `assertion` configuration or `cascade` stage (`{symbol, phases, order}`) applied again.
- With `has_stored` but no `stored` object, the server answers status 409 with `detail: {"missing": [ids]}`; the request is then sent again with those objects. Expressions rebuilt from their source inputs are returned as `stored: {id: object}` with the result.

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/wave_mixing \
     -H "Content-Type: application/json" \
     -d '{"text": "dag(a_s) a_s", "process": "twm_dc", "mismatch": false, "order": 0, "use_gain": true}'
```

For anything beyond the web workflow, use the `cas_qwm` library directly — see **[cas_qwm_docs/](cas_qwm_docs/README.md)**. Installing and starting the server: [readme.md](readme.md).
