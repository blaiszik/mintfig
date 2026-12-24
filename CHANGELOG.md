# Changelog

All notable changes to `mintfig` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once 1.0 is reached.

## [0.8.0] - 2026-12-24

### Added
- **Journal plates in one call (`mint.compose`, `mintfig compose`, `mint_compose` MCP tool):** Takes the finding and the data, and returns a finished figure at the journal's exact width. The layout is solved, every condition keeps one colour across panels, and the legend is drafted with the tests, intervals and n that were used.
- **Sixteen panel forms:** `groups` (raincloud), `lines`, `bars`, `scatter`, `dose`, `survival`, `forest`, `ridges`, `stack`, `embedding`, `volcano`, `heatmap`, `dotplot`, `field`, `surface` (rendered 3-D) and `schematic` (26 vector pictograms). Statistics are computed in NumPy and tested against reference values.
- **Data files as panels:** `mint.compose("Finding", "assay.csv", "scan.cif")` picks the form from the columns, and passes lab files to mintmatter. `mint.*` panels and all `matter.*` kinds can join a plate.
- **Blueprints:** `mintfig compose --blueprint omics --into fig1/` writes a finished plate and its data files to overwrite (omics, clinical, microbiology, imaging, materials, ml).
- **Five looks:** `atlas`, `ember`, `lagoon`, `orchid` and `mineral`, with colours tested for separation in normal, deuteranope and protanope vision.
- **Interactive guide ([journal plates](https://blaiszik.github.io/mintfig/plates/)):** Seven plates with legends that light up their panels, a slider against a converted chat figure, five looks, three journal widths and every form. `gallery/plates_page.py` redraws it.
- **`mint.recompose`:** Edits a plate from its PNG alone. **`Composition.review()`** gives a measured design critique, and **`save_page()`** sets the plate at true size on a page with its legend.
- **Animated star atlas (`gallery/iconic/motion/`):** The Gaia poster now traces a 4 Gyr PARSEC model, and has an animation that sorts the sky into it, as a GIF and an HTML page.

### Fixed
- **False `text_overlaps` on slanted labels:** Neighbouring 35° or 45° tick labels were compared by their upright boxes, which always overlap. The check now uses the rectangle each string covers.

## [0.7.0] - 2026-12-21

### Added
- **Poster cards (`mint.poster`, `mintfig poster`, `mint_poster` MCP tool):** Frames one to four panels as a square, portrait or landscape card with a headline, numbered takeaways and a footer. `Explanation.to_poster()` and `save_poster()` turn an existing figure into one, and the `swiss` theme is made for it.
- **Journal specs:** `aas`, `mnras` and `aip`, plus a `social` canvas.
- **AI evaluation files:** Readers for Inspect AI, lm-eval, vLLM benchmark, Hugging Face Trainer and per-item JSONL output, with Wilson intervals for pass rates.
- **AI engineering gallery (`gallery/ai_engineering_showcase.py`):** Seven figures on public benchmark data, vendored with sources and hashes.
- **Panel options:** Tie bands and an aside column in `compare`; unconnected points, whiskers and `fit_from` in `trend`; dumbbells in `change`; earlier-versus-current frontiers in `relate`; paired counts in `forest`.
- **Audit and diff cards:** Before-and-after audit cards, an evaluation audit, and a ledger of paired flips.
- **Iconic forms (`mint.iconic`):** `stripes`, `starfield`, `strata`, `relay`, `coil` and `mechanism`, registered as extension panel kinds, with computed facts, claim-checked quantities, collision-avoiding labels and named colour ramps.
- **Iconic gallery (`gallery/iconic_showcase.py`):** Ten posters on real data from Epoch AI, ARC Prize, ESA Gaia, USGS and OMol25, vendored with a manifest of sources, licences and hashes.
- **`mint.poster(strict_claims=)`:** The poster headline is now audited against panel data as in `mint.explain`, and the setting survives the JSON spec. Non-blocking notes are in `summary()["advisories"]`.
- **`fieldnotes` theme:** Warm paper, an old-style serif and handwritten notes (`Theme.hand_family`, `mintfig.style.hand_text`). Font files placed in `assets/fonts/` are registered automatically.
- **`mint.poster(panel_titles=False)`:** Drops the title above a hero panel that the headline already describes.

### Removed
- **Climate gallery examples:** `masterpiece_3_climate` is gone, and the Nature-versus-Science journal switch now uses synthetic imaging data.
- **Climate benchmark tasks:** `figure-bench` v0.1 drops two public-test tasks and now has 98. Published scores are re-aggregated from the original grades of the remaining tasks, with nothing rerun. One climate script also leaves the preflight eval corpus.

### Changed
- **Poster layout:** Headlines take the largest size that fits, charts fill the free height, and long sources wrap in the footer. Numbers stay on the same line as their units.

### Fixed
- **Struck-text check:** A line with a deliberate NaN gap no longer counts as crossing text inside the gap.

## [0.6.0] - 2026-12-03

### Added
- **Tamper-resistant `mint` configuration (`mintfig.config`, `mintfig config`, `mint_config` MCP tool):** Pure TOML preferences (`~/.config/mint/config.toml` and project `mint.toml` / `[tool.mint]`) supporting favorite style presets, themes, palettes, journals, molecule/crystal styles, and animation defaults. Hardened with strict allowlist schema validation (no arbitrary `rcParams` or free-form text), `O_NOFOLLOW` symlink rejection, 64 KiB cap, world-writable rejection, owner UID verification, and atomic `0o600` writes.
- **Persistent figure memory (`mintfig.memory`, `mintfig memory`, `mint_memory` MCP tool):** Automatically records recently rendered figures, cards, and animations with their styling configurations, ship verdicts, working directory, and output paths in a bounded, tamper-hardened JSONL store (`~/.config/mint/memory.jsonl`) for instant agent/user recall.
- **New surface themes (`ink_paper` & `starlight`):** Added `ink_paper` (aliases `ink`, `drafting`, `graphless`) for crisp technical ink on smooth cotton paper without gridlines, and `starlight` (aliases `celestial`, `constellation`, `luminous`) for glowing luminous ink on deep celestial midnight.
- **Plotly & editorial scorecard enhancements:** Duck-typed Plotly `go.Figure` / `MatterVizWidget` auditing (`_plotly_check.py`) and editorial effort-trajectory/scorecard layouts (`mint.relate`, `mint.table`).

## [0.5.1] - 2026-11-29

### Fixed
- **Cross-platform text wrapping under FreeType hinting (`_Measurer.width_pt`):** Measure text using the wider of 720 dpi (vector/print) and 150 dpi (canvas/preflight) metrics so Liberation Sans (Linux), Arial (Windows), and DejaVu Sans never overflow the right margin on narrow journal columns.
- **Mathtext measure-line vertical spacing (`layout.py`):** Reserve extra vertical height for panel measure lines containing mathtext super/subscripts so wrapped lines do not overlap on Matplotlib 3.10.

## [0.5.0] - 2026-11-29

### Added
- **Extension panel API (`register_kind`, `registered_kinds`) & `mintfig.panels` entry points:** Third-party packages (such as `mintmatter`) can register namespaced panel kinds (`ns.kind`) that round-trip through JSON specs, PNG metadata, `mint.load`, `mint.edit`, `mint.pub.to_publication`, `Explanation.bundle`, and the MCP server.
- **MCP tool plugin API (`register_tool`) & `mintfig.mcp` entry points:** Installed packages can register additional tools into `mintfig mcp` with isolated loading and rollback on failure; disable via `MINTFIG_MCP_PLUGINS=0` or `MCPServer(plugins=False)`.
- **Extension quantity claim checking (`Panel.quantities`):** Extension panels can expose structured computed/supplied quantities that `mintfig.epistemic` checks against headline claims, including unit conversions (`eV`/`meV`, `V`/`mV`, `Å`/`nm`, `per`-phrase compound units), scientific notation, and item disambiguation.
- **Verified chemistry & physics journal specs:** Added canonical `acs`, `wiley`, `rsc`, and `aps` entries to `mintfig.specs.JOURNALS` (verified against publisher guidelines with `source_url` and `last_verified`), refreshed `science` and `science_advances` specs, and added `JournalSpec.panel_label_style` (`"plain"` vs `"paren"` for `(a)`/`(A)` tags) honored across `explain`, `Plate.label_panels`, and bundle captions.

### Changed
- **`mint.edit` target & extension pass-through:** Added `target=` to `mint.edit()` and preserved extension panel specs unchanged for edits a builder does not accept.
- **Extension-aware bundle captions:** Extension panels handle their own fills and sample-size notes without triggering spurious inferred uncertainty-band wording; captions render mathtext sub/superscripts as clean Unicode.

## [0.4.0] - 2026-11-28

### Behaviour changes
Upgrading from 0.3.x? These change what existing code and agent setups see; [docs/upgrading.md](docs/upgrading.md) has the details.
- In `mint.check` and `mint.explain`, the takeaway check now reports a contradicted number (`claim_number_mismatch`, with the closest true value) and numbers it could not check (`claim_number_unverified`); neither blocks `ship` by default; `strict_claims=True` / `MINTFIG_STRICT_CLAIMS=1` / `--strict-claims` make a contradiction block. A mismatch is reported only for a number tied to a named item whose quantity the figure plots; hedged numbers are judged with a looser tolerance. See [docs/claim-check.md](docs/claim-check.md) for measured rates.
- With no `highlight=` or `baseline=`, a one-colour panel takes its emphasis from the items the takeaway names, reported as `summary["emphasis_inferred"]`; pass `highlight=` (or `highlight=[]`) to override.
- The `PostToolUse` hook no longer executes edited files and does not fire on Bash. After a Write/Edit/MultiEdit/NotebookEdit of a `.py`/`.ipynb` file that imports Matplotlib or seaborn it suggests `mintfig check <file>`. Existing installs become suggest-only on upgrade; reinstall with `mintfig hook --install` (plus `--global` if installed globally) to pick up the new matcher. Automatic checking is opt-in: `mintfig hook --install --auto-run` plus `MINTFIG_HOOK_AUTORUN=1`.
- CLI colour is off when stdout is not a terminal (`FORCE_COLOR=1` keeps it).
- `mintfig check` on a missing or unsupported file exits `2` with a fix hint, or a JSON error object under `--json`.

### Security
- The PostToolUse hook no longer executes edited files. By default it suggests `mintfig check <file>` after an edit of a Matplotlib/seaborn file and runs nothing (0.3.4 and 0.3.5 could run a script after a read-only command, or a just-edited file that passed a denylist gate). Existing installs become suggest-only on upgrade.
- Automatic checking is opt-in (`mintfig hook --install --auto-run` plus `MINTFIG_HOOK_AUTORUN=1`). It executes the file's code with the user's permissions, in an isolated subprocess with a timeout, on the exact bytes that were checked; a filter only skips obvious non-plot scripts. `--bash`/`MINTFIG_HOOK_BASH=1` now require it.
- `mint_check` declares that it executes code; every MCP tool carries annotations; `python` must be a real Python interpreter; `out` paths are limited to figure/document suffixes, never overwrite a different file type, and do not create folders outside the working or temp directory.
- Checked scripts are killed with their whole process group on timeout; captured output, reports and previews are size-capped; a script is never re-run after a failure.
- Hook installs are atomic and replace only mintfig's own entry; `hook --status` and `doctor` show the installed mode. Codex hooks now go to `~/.codex/hooks.json` (the old sidecar was never read).
- MCP `mint_check` accepts only `.py`/`.ipynb`, runs the named file in a subprocess with a timeout, survives `sys.exit`, stray stdout, `input()` and infinite loops, and rejects unknown arguments.

### Changed
- `mint.check` and `mint.explain` share one claim-matching rule, and every issue carries `blocks_ship`.
- Terminal `--matrix` charts use a distinct glyph and line texture per series, colours readable on dark and light terminals, visible median marks, integer ticks and bold best cells.
- Text artists carry their resolved font, so drawing outside `save()` no longer clips or overprints the headline; dot plots use tight axis limits instead of a zero baseline; the `mint_explain` MCP image renders inside its theme.
- README rewritten for first-time readers, with a real quickstart output and benchmark figures led by first-submit rates. The CLI cheat sheet, form table, themes, publication specs, agent wiring and upgrade notes moved to `docs/cli.md`, `docs/forms.md`, `docs/themes.md`, `docs/publication.md`, `docs/agents.md` and `docs/upgrading.md`.
- Skill trigger description split from `mintchip` by output surface (image versus inline text) and given everyday words (chart, graph, DataFrame, Seaborn, Jupyter); the agent docs explain `blocks_ship`, `claim_number_mismatch`, `emphasis_inferred` and the new hook behaviour.

### Fixed
- Working Claude Code plugin install command; the hero figure is labelled synthetic with computed intervals; README and terminal-doc Python snippets run under test.
- Removed the unverified `npx skills add` install line from `llms.txt`.

## [0.3.5] - 2026-11-28

### Added
- **Expanded MCP server (`mintfig mcp`):** added `mint_edit` (surgical edits on saved PNGs/specs) and `mint_diff` (noise-gated benchmark diffs) tools, attached base64 PNG previews to `mint_check` responses for multimodal agents, exposed `layout`, `density`, `color_names`, and `strict` on `mint_explain`, and added `--no-chip` to `mintfig mcp --install` / `--print-config`.
- **Wilkinson/Heckbert nice rounded ticks in terminal dot-matrix charts (`terminal.py`):** `_nice_bounds()` snaps y/x axis bounds cleanly for `trend`, `relate`, `change`, and `distribution` charts while honoring `zero=True` and `log=True`.
- **CLI `forest` & auto-takeaway parity (`cli.py`):** added `--kind forest` (with CI/error column auto-detection and `--error`/`--error-lo`/`--error-hi`) to `mintfig plot` and `mintfig watch`, plus `--takeaway auto` and automatic takeaway derivation for `--text`, `--markdown`, and `--matrix`.
- **Actionable, zero-clutter `mintfig doctor`:** uses an ephemeral temporary directory by default (persisting samples only with `--out DIR`), reports installed agent skills and `PostToolUse` hooks, and prints `pip install "mintfig[chip]"` when `mintchip` is absent.
- **`mint` / `mint_dark` CSS bridge sync (`_chip_bridge.py`):** synced `[data-mc-scheme="mint"]`/`[data-mf-scheme="mint"]`/`[data-mf-scheme="prism"]` and `[data-mc-scheme="mint_dark"]`/`[data-mf-scheme="pine"]`/`[data-mf-scheme="obsidian"]` custom properties with `mintchip`.

### Changed
- **Unified `--matrix` / `mode="matrix"` terminal dot-matrix interface:** removed `--braille` CLI flags and `mode="braille"` in favor of `--matrix` and `mode="matrix"`, renamed surface token `terminal_braille` → `terminal_matrix`, and switched `mintfig demo` and `mintfig watch` default dark theme to `obsidian`.
- **Out-of-the-box `uvx` MCP registration:** updated `MCP_SERVER_ENTRY`, `gemini-extension.json`, and `plugins/claude-code/.mcp.json` to `uvx --from mintfig[chip] mintfig mcp` so `mint_chip` works automatically in isolated `uvx` environments.
- **Launch readiness & packaging:** bumped PyPI classifier to `Development Status :: 4 - Beta`, refreshed package description and GitHub Pages documentation URL, removed internal planning scratch files from the repository root, and fixed changelog chronology.

### Fixed
- **MCP server schemas & `forest` plotting (`mcp_server.py`):** dynamically derive `style` and `palette` enums from `THEMES` and `EXPLAIN_PALETTES` (eliminating nonexistent `okabe`/`editorial`/`vibrant` palette names), added `mint`/`mint_dark` themes and `matrix` parameter to `mint_chip`, enriched `panels` JSON schema with `kind` enum and per-kind hints, and fixed `_build_panel_from_rows(..., kind="forest")` CI column handling.
- **`mintfig demo` `mintchip` table (`demo.py`):** passed valid 3-tuple `(estimate, lo, hi)` CIs and `(before, after)` deltas (with `None` for the baseline row) using `matrix=` and `theme="mint_dark"`.

## [0.3.4] - 2026-11-28

### Added
- **Five promoted flagship surface themes (`style=`):** `prism` (aliases `npg`, `npg_clean`), `folio` (alias `npg_editorial`), `nordic`, `obsidian` (alias `pine_obsidian`), and `monograph` (alias `ivory`) — promoted to the top of `THEMES` and verified for grayscale separation (`>= 0.05`), deuteranopia/protanopia CVD distance (`>= 0.12`), and WCAG AA contrast (`>= 4.5:1`).
- **Intuitive `--matrix` CLI flag & `mode="matrix"` API:** added `--matrix` across `explain`, `show`, `plot`, `diff`, and `watch`, plus `mode="matrix"` on `Explanation.to_text()`, `Explanation.show()`, and `show_in_terminal()` for 2×4 Unicode dot-matrix terminal charts.
- **Flagship pure-white 3-panel hero, matching 116-column 3-panel dot-matrix counterpart, and Remotion showcase video/GIF (`gallery/make_repo_header.py`, `promo/demo-video/src/BrailleVideo.tsx`).**

### Changed
- **24-bit ANSI translucent CI ribbons in terminal dot-matrix plots (`terminal.py`):** Separated foreground, background, and band layers in `BrailleCanvas` so shaded 95% confidence bands render smoothly without corrupting line colors, with a non-colliding monochrome stipple fallback when `color=False`.
- **1:1 cross-surface color alignment (`terminal.py`):** Locked `baseline=` series in terminal `trend`, `ecdf`, `swarm`, and scorecard tables to neutral ink (`#E8F1EE` on dark themes) and added per-entity `row_colors` to terminal tables.
- **Cleaner booktabs `mint.table` styling (`_table.py`):** Removed noisy full-row colored background washes in favor of slim left accent stripes and contrast-safe entity-colored row labels.
- **ECDF guide-label fidelity (`_explain/distribution.py`):** Labeled horizontal `p50`/`p95` guides directly on the dashed lines, omitted crowded `p99` guides within 3% of `100%`, and replaced arbitrary-y right-margin labels with a compact `Curve (p95)` key.

## [0.3.1–0.3.3] - 2026-11-27

### Added
- **Wild Matplotlib & Seaborn artist extraction in `mint.check`:**
  - `QuadMesh` (`sns.heatmap`, `ax.pcolormesh`) value extraction, min/max/ratio facts, claim candidates, and colormap checks.
  - Colorbar axes exclusion so colorbars never trigger bogus `axis_unlabelled` errors or phantom panels.
  - Contiguous-edge histogram detection (`ax.hist`, `sns.histplot`) extracting bin count, total count, peak bin center/range, and median estimate.
  - `PolyCollection` envelope extraction (`ax.fill_between`, `sns.lineplot` CI bands) while preserving `interval_unlabelled` checks.
  - Boxplot and violinplot cluster detection (`ax.boxplot`, `sns.boxplot`, `ax.violinplot`) extracting per-group median/IQR/whisker facts without misreading geometry as data lines.
- **Cross-environment `uvx` / `--python` and Jupyter notebook checking:**
  - `mintfig check plot.py --python <path>` with automatic project `.venv` / `VIRTUAL_ENV` / `CONDA_PREFIX` detection so `uvx mintfig check plot.py` runs seamlessly against project-local packages (`pandas`, `seaborn`, `scipy`).
  - Zero-dependency `.ipynb` support via `mintfig check analysis.ipynb` and `check_notebook()`.
- **Wild-50 verification corpus (`evals/check_bench/`):** 50 deterministic Matplotlib/Seaborn test cases verifying `< 2%` false-positive rate and `> 90%` defect catch rate.
- **Global skill installation & full bundle printing:**
  - `mintfig skill --install --global` auto-detecting `~/.claude`, `~/.codex`, `~/.gemini`, and `~/.cursor`, plus `--target all` and `mintfig skill --print --all`.
- **Automatic agent `PostToolUse` hooks (`mintfig hook`):**
  - `mintfig hook --install`, `--uninstall`, `--status`, and `mintfig hook run` silently auditing agent-written Matplotlib scripts on write/edit/run and emitting `fix_hint` feedback only when `ship` is `false`.
- **Claude Code plugin package (`plugins/claude-code/`):** ready-to-install plugin bundle with synced `SKILL.md` + `references/`, `PostToolUse` hook config, and `/mintfig:check` command.
- **40-prompt skill trigger evaluation (`evals/trigger_eval/`):** 20 positive and 20 negative realistic prompts (none mentioning `mintfig`) with deterministic offline rubric scoring, `--live` CLI adapter (`claude`, `codex`, `gemini`), and pytest suite (`tests/test_trigger_eval.py`).
- **3-column README opener & comparison generator (`gallery/make_readme_comparison.py`):** side-by-side comparison of agent text-only, default agent Matplotlib (`ship: false`), and `mintfig` (`ship: true`) on identical ablation data, plus wedge-first adoption ordering (`mint.check` + `mintfig hook` alongside `mint.explain`).
- **Zero-rewrite Matplotlib upgrades (`src/mintfig/byo.py`, `gallery/byo_matplotlib_examples.py`):**
  - `mint.style(style="mintfig", *, palette=None, width="chat", accent=None)` leak-free context manager applying chat-readable sizing (>=11 px display text), CVD-safe palette cycles, despining, and `viridis` default cmap.
  - `mint.explain(takeaway, fig_or_ax, ...)` accepting plain Matplotlib/Seaborn `Figure`, `Axes`, or `SubFigure` objects directly as panels with `mint.check` facts, `ship` propagation, HTML, terminal, and `mint.brief` support.
  - Zero-dependency IPython/Jupyter magic (`%load_ext mintfig`, `%mintfig_check on|off|status`, `mint.byo.auto_check()`).
- **Opt-in legends & pie/donut charts (Workstream A):**
  - `mint.share(..., kind="bars" | "pie" | "donut")` (sorted bars remain default; pie/donut opt-in for <=5 parts with non-blocking `pie_close_slices` advisory when adjacent slices are within 5 pp).
  - Opt-in `legend=True` on `mint.trend`, `mint.relate`, and grouped `mint.compare` with frameless top legends (direct labels remain default).
- **SWE dev-tool ingestors, `mintfig diff`, and terminal/Markdown-first CLI (`src/mintfig/ingest.py`, `src/mintfig/diff.py`):**
  - Zero-dep parsers wired into `load_table_file`/`inspect_data`/`mintfig plot`: `hyperfine` JSON, `pytest-benchmark` JSON, `go test -bench` & `cargo bench` logs, GitHub Actions CI timings, Chrome Trace/OTEL spans, `k6` summaries, `esbuild`/`vite` metafiles, and LLM eval tables.
  - `mintfig diff base head` (`--out`, `--text`, `--markdown`, `--json`, `--fail-on-regression PCT`) with interval-overlap noise suppression (`within_noise`).
  - `--text` and `--markdown` stdout flags on `mintfig plot` (no PNG file needed).
- **GitHub PR cards, reusable GitHub Action, & 1.0 Stability Policy (`src/mintfig/pr_card.py`, `.github/actions/mintfig-check/`, `docs/STABILITY_POLICY.md`):**
  - `save_pr_card()` emitting light+dark PNGs with native GitHub `<picture>` markup and collapsible `<details>` facts/reproduce block, plus `format_check_pr_comment()`.
  - Reusable composite GitHub Action at `.github/actions/mintfig-check/action.yml` + manual example workflow.
  - SemVer & deprecation contract documented in `docs/STABILITY_POLICY.md`.

### Changed
- **False-positive hardening in `mint.check` / `epistemic.py`:** ignores non-metric model/precision tokens (`GPT-5`, `Llama-3.1`, `8B`, `FP16`, `INT4`, `v2.3`, `ResNet-50`), sample/design counts (`5 seeds`, `3 replicates`, `top-5`, `p < 0.05`, `95% CI`), and calendar years (`1990`–`2035`), while supporting common unit-scale conversions (`0.08` <-> `8%` <-> `8 points`, `0.08 s` <-> `80 ms`, `1500` <-> `1.5k`).
- **Sharpened `SKILL.md` and `AGENTS_SNIPPET.md` trigger criteria:** explicitly specifies both when to trigger (5+ numbers, comparisons/trends/distributions, plain Matplotlib/notebook checks, journal plates) and when NOT to trigger (routine code edits, refactors, bug fixes, tests, git, stack traces, config/Docker, 1–3 scalar numbers), while keeping the chat section under the 12 kB context budget.

## [0.3.0] - 2026-11-26

### Added
- **`mint.check(fig, claim)` and `mintfig check plot.py`:** audits any plain Matplotlib figure against its own plotted artist data and measures text legibility at reading width (`chat`, `narrow`, `slide`) with concrete `fix_hint`s and a `ship` gate.
- **Presentation & delivery layer:**
  - `summary["deliver"]` (`markdown`, `caption`, `text`, `html`), `fig.show()`, `fig.to_text()`, `fig.to_html()`, and `mintfig doctor`.
  - Entity-coloured names in titles (`color_names=True`), automatic delta brackets (`show_delta="auto"`), and `density="compact"`.
  - `mint.table` in-cell graphics (`bars=`, `interval=`, `spark=`).
  - `mint.brief(...)` multi-figure HTML and Markdown briefings with thumbnail overviews and collapsible data blocks.
  - `mint.Session` for consistent entity colours across multi-turn conversations and `mint.edit()` / `mint.load()` round-tripping from PNG-embedded specs.
  - Responsive HTML export (container queries for 360 px / 450 px / full width, light/dark mode, hover readouts, click-to-copy citations).
- **Progressive `SKILL.md`:** trimmed chat-figure core under 12 kB with modular `references/{science,recipes,publication}.md` files.
- **Plain-Matplotlib baseline in `evals/figure_bench/`:** `--arm matplotlib` and `--arm matplotlib-plain` with arm-neutral `savefig` auditing (`neutral.py`) and blind reader evaluation.

### Changed (Breaking)
- Streamlined top-level `mintfig` namespace to agent-facing entry points only (no legacy aliases; moved symbols raise an informative `AttributeError`):
  - Publication helpers → `mint.pub.*` (`mint.Plate` and `mint.figure` remain at top level).
  - Surface themes and palettes → `mint.themes`.
  - Audit utilities → `mint.audit`.
  - Skill installer helpers → `mint.skill`.
  - `explain_from_spec` → `mint.load`; `render_html`/`render_terminal`/`show_in_terminal` → `fig.to_html()`/`fig.to_text()`/`fig.show()`.
- Moved `pypdf` to optional extra `mintfig[pub]`.

## [0.2.1] - 2026-11-24

### Changed
- Renamed PyPI distribution and import package to `mintfig` (`import mintfig as mint`).
- Switched README gallery image links to absolute GitHub raw URLs for PyPI rendering.

## [0.2.0] - 2026-11-24

### Added
- **Message-first `mint.explain` API and 13 panel forms:** `compare`, `trend`, `change`, `distribution`, `histogram`, `relate`, `share`, `matrix`, `table`, `waterfall`, `timeline`, `flow`, and `custom` escape hatch.
- **Computed epistemic facts & audit-gated shipping (`summary["ship"]`):** rankings, gaps vs `baseline=`, interval overlap, `P(A > B)`, slopes, crossings, and lenient auto-adjustment mode (`strict=False`, `with mint.lenient():`).
- **7 surface themes & 6 CVD-tested palettes:** `mintfig`, `editorial`, `paper`, `bold`, `dark`, `mono`, `sketch`; `default`, `okabe_ito`, `tol`, `earth`, `ocean`, `berry`.
- **Zero-script CLI:** `mintfig inspect`, `mintfig plot`, `mintfig explain`, `mintfig edit`, `mintfig show`.
- **Publication plates & bundles (`mint.Plate`, `mintfig run --bundle`):** versioned specs for *Nature*, *Science*, *Science Advances*, *Cell*, PNAS, NeurIPS, and `screen`; 14-rule preflight QA; Tufte primitives (`direct_labels`, `range_frame`, `ghost_context`, `slopegraph`, `tufte_boxplot`, `sparkline`); CVD/grayscale proof sheets and reproducible bundles.
- **Bundled coding-agent skill installer:** `mintfig skill --install` supporting Claude Code, Antigravity, Cursor, Codex, `AGENTS.md`, and `CLAUDE.md`.
