# mintfig — Visual Briefing & Figure QA Instructions

Use `mintfig` whenever five or more result numbers should become a chart, plot, graph or table image in Python (benchmarks, ablations, comparisons, trends, distributions, CSV/experiment outputs), before sharing a Matplotlib/Seaborn figure, script or Jupyter notebook, or to build a publication-ready journal plate. Not for debugging output (test timings, logs, stack traces) or non-Python charts.

## Escalation Rules

- **1–3 scalar numbers or routine coding tasks** (edits, bug fixes, tests, git, stack traces, configs) → reply in prose. Do **not** plot.
- **Inline word-sized sparklines, intervals, or terminal/PR text tables** → use `mintchip` (or the `mint_chip` MCP tool).
- **5+ numbers, comparisons, trends, distributions, multi-panel arguments, animated movie figures (live charts, or paired with rotating 3D structures via `mintmatter`), Matplotlib audits, interactive HTML/MCP App views, or journal plates** → use `mintfig`.

## MCP Tools (`uvx --from "mintfig[chip]" mintfig mcp`)

This extension wires the `mintfig` MCP server automatically. Prefer these tools when working directly from data, specs, or existing plot files — they return a verified PNG, a 72-column terminal dot-matrix summary, computed `facts`, a `ship` verdict, and an interactive `ui://mintfig/figure` MCP App view:

- **`mint_explain`** — Render a message-first 1–4 panel figure from a JSON spec (`takeaway`, `panels`, optional `kicker`, `subtitle`, `source`, `style`, `palette`, `width`, `density`, `layout`, `color_names`, `strict`).
- **`mint_check`** — Runs the `.py` script or `.ipynb` notebook you name and audits its figures; it executes that file's code in a subprocess with a timeout and closed stdin, with your user's permissions, and is not a sandbox. Audits it against its plotted data and reading-width legibility (`path`, optional `claim`, `width`, and `python` — a Python interpreter to use when the script needs the project's packages). Other file types and unknown arguments are errors. Returns rendered PNG preview(s), structured defects, and `fix_hint`s. Fix issues with `blocks_ship` until `ship` is `true` (max 2 rounds); optional `strict_claims: true` makes a `claim_number_mismatch` block.
- **`mint_plot_file`** — Auto-infer and render a figure straight from CSV, TSV, JSON, hyperfine, pytest-benchmark, or JUnit files (`path`, optional `takeaway`, `kind`, `style`, `palette`).
- **`mint_card`** — Build a PR or release KPI summary card with bold tiles, deltas, inline sparklines, and an optional companion panel (`takeaway`, `metrics`, optional `panel`, `style`).
- **`mint_edit`** — Round-trip edit an existing `mintfig` PNG (with embedded spec) or JSON spec without regenerating raw data (`figure`, optional `takeaway`, `style`, `palette`, `highlight`, `drop_panel`, `width`, `out`, `write_spec`).
- **`mint_diff`** — Noise-gated before/after benchmark diff from two JSON/CSV/hyperfine/pytest-benchmark runs (`base`, `head`, optional `metric`, `higher_is_better`, `takeaway`, `fail_on_regression`, `style`, `width`, `out`).
- **`mint_chip`** — Render an inline `mintchip` micro-graphic or shared-scale terminal/Markdown table (`kind`, optional `args`, `kwargs`, `matrix`, `theme`, `format`; supports `matrix=True`, `theme="mint_dark"` out of the box).

## CLI & Python Workflows

Drop to the CLI or Python when transforming large DataFrames/NumPy arrays, iterating inside a terminal, or building manuscript plates:

- **Terminal & zero-script CLI:**
  - `mintfig plot data.csv --matrix --style obsidian` — 2×4 Unicode dot-matrix + 24-bit ANSI chart directly in the terminal.
  - `mintfig check plot.py --claim "..."` — audit an existing Matplotlib script or `.ipynb` notebook (exit `0` ship, `1` fix, `2` error; unsupported files exit `2` with a fix hint, JSON under `--json`). CLI colour is off when stdout is not a terminal.
  - `mintfig demo` — 15-second terminal showcase (`--html showcase.html` for all 6 surfaces).
  - `mintfig doctor` — report detected harness/surface, graphics protocol, `mintchip`, skills, hooks, and MCP config status.
- **Python API:**
  - Use `mint.explain(takeaway, *panels)`, `mint.table(rows)`, `mint.card(...)`, and `mint.check(fig, "claim")`.
  - Use `mintfig.surface.detect_surface()` when choosing delivery formats programmatically, or `fig.save("fig.html", compact=True)` for lean inline Antigravity HTML embeds (never hand-write SVG).
  - For journal plates (`nature`, `science`, `cell`, `pnas`, `neurips`), build a `mint.Plate(...)` and validate with `mintfig run plot.py --journal nature --bundle out/ --json` (needs `pip install "mintfig[pub]"`).

## Non-Negotiable Quality Rules

1. **Takeaway first:** State the conclusion and its key number in the headline; verify every stated number against computed `facts`.
2. **Name uncertainty:** Always pass `error_label=` / `band_label=` when drawing intervals or bands.
3. **Respect the ship gate:** Only deliver figures with `ship: true` (no overlaps, clipped text, truncated bar baselines, or text under 11 px at reading width). Fix issues with `blocks_ship` first. On claims, a `claim_number_mismatch` is a warning naming the true value: write that number or remove the claim, and do not hedge to silence it (it blocks `ship` only with `strict_claims=True`). `claim_number_unverified` means not checked, so cite numbers the figure plots when you can, and name the item each number is about.
4. **Emphasis:** `emphasis_inferred` in the summary means items named in the takeaway were highlighted; pass `highlight=` (or `highlight=[]`) to override.
