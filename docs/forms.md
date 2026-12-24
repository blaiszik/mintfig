# Pick the form by the question

Each panel of `mint.explain` is one form, chosen by the question the reader is asking. Every form draws bars from zero, labels series directly, keeps text horizontal, asks you to name any interval, and computes `facts` you can check the takeaway against. The full argument list is in [`SKILL.md`](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/SKILL.md); every form with code is in the [gallery](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md).

| Form | Question and key options | Example |
| :--- | :--- | :---: |
| `mint.compare` | Size and intervals: sorted bars from zero, or dots and whiskers with `error=` / `inner_error=`; `n=`, `baseline=`, delta brackets (`show_delta="auto"`). | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/compare_intervals.png" width="360" alt="mint.compare with 95% CIs and baseline"> |
| `mint.trend` | Change over time, dose or scale: direct end labels, ISO dates, `events=`, `band=`, raw `points=`, `fit=`, `log=` / `log_x=`, `facet=True`. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/trend_dates_events.png" width="360" alt="mint.trend with ISO dates and events"> |
| `mint.change` | Before and after: paired slopegraph with inline deltas. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain/benchmark_gains.png" width="360" alt="mint.change paired slopegraph"> |
| `mint.distribution` | Raw observations and tails: dot strips, a beeswarm (`mode="swarm"`, dots nudged sideways so none overlap), quantile dotplots (`mode="quantile"`) and empirical cumulative distribution curves (`mode="ecdf"`), with a column of medians. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/distribution_swarm.png" width="360" alt="mint.distribution beeswarm with tabular median column"> |
| `mint.histogram` | Binned shape: single or stacked shared-axis histograms with median and share-above-reference facts. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/histogram_bimodal.png" width="360" alt="mint.histogram bimodal latency distribution"> |
| `mint.relate` | Two continuous measures: grouped scatter, `fit=True` least-squares lines with 95% slope CIs, `frontier=True` Pareto front, `regions=`, `callouts=`. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/relate_groups_fit.png" width="360" alt="mint.relate grouped scatter with linear fits"> |
| `mint.share` | Part of a whole: sorted percentage bars, folding the tail past `top=` into "Other (n)". | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain/build_time.png" width="360" alt="mint.share build time breakdown"> |
| `mint.matrix` | Two categorical axes: annotated heatmaps, `diverging=True`, confusion matrices with `normalize="row"` and `show_counts=True`, `triangle="lower"`. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_workflows/05_corr_matrix_triangle.png" width="360" alt="mint.matrix lower-triangle correlation matrix"> |
| `mint.forest` | Effect sizes and meta-analysis: markers sized by `sqrt(n)`, CI whiskers against a null line, pooled summary diamond, aligned `est [lo, hi]` and `n` columns. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/forest_ab_meta.png" width="360" alt="mint.forest effect-size plot with pooled diamond"> |
| `mint.table` | Exact lookups: ruled tables (top, header and bottom rules only) with in-cell `bars=`, `interval=` whiskers, `spark=` sparklines, `bold_best=`, and `.to_markdown()`. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/table_graphics_scorecard.png" width="360" alt="mint.table scorecard with in-cell CI whiskers, bars, and sparklines"> |
| `mint.card` | PR and release KPI cards: metric tiles, deltas and sparklines above an optional panel; exports light/dark `<picture>` pairs or `--terminal`. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_release/pr_card_light.png" width="360" alt="mint.card PR KPI summary card"> |
| `mint.waterfall` / `timeline` / `flow` | Agent workflows: attribution bridges, parallel execution spans and cohort attrition funnels. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_workflows/01_ablation_waterfall.png" width="360" alt="mint.waterfall ablation attribution bridge"> |
| `mint.explain` | Multi-panel arguments: two to four panels sharing one colour per entity, entity names coloured in the headline, and the spec embedded in the PNG for later edits. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain/checkout_story.png" width="360" alt="mint.explain four-panel regression story"> |

## Iconic forms

Six extension forms under `mint.iconic`, built for `mint.poster(...)`. Each has a silhouette readers remember and reports facts the headline is checked against.

| Form | Question it answers | Example |
| :--- | :--- | :---: |
| `mint.iconic.stripes` | How did many things climb one scale? Optional `threshold=`, censored medians by `cohorts=`. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/iconic/01_benchmark_fuses.png" width="360" alt="Benchmark rows brightening as scores rise"> |
| `mint.iconic.starfield` | What is the leading edge, or the shape, of a dense cloud? `record=`, `fit_from=`, `color_by=`; `equal=True` for maps. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/iconic/05_star_atlas.png" width="360" alt="40,000 stars forming the Hertzsprung-Russell diagram"> |
| `mint.iconic.strata` | How far did a cost-quality frontier move in each period? `budget=` reads one price. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/iconic/03_frontier_tide.png" width="360" alt="Frontier bands by period with a one-dollar line"> |
| `mint.iconic.relay` | Who held the record, and for how long? At most four holders. | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/iconic/04_lead_relay.png" width="360" alt="Skyline of model records coloured by lab"> |
| `mint.iconic.coil` | How is a yearly cycle changing? One turn a year; `highlight=`, `label_years=`. | — |
| `mint.iconic.mechanism` | What are the parts of a system, and how large is each? | <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/iconic/09_inside_gpt2.png" width="360" alt="Hand-drawn sketch of GPT-2 small with parts to scale"> |

## Keynote boards

`mint.bento(tiles)` draws a board of rounded tiles, one fact or one small chart in each: `stat`, `title`, `text`, `chip`, `bars`, `columns`, `line`, `ring`, `gauge`, `waffle`, `blocks`, and `draw` for your own Matplotlib. Three looks: `style="keynote"`, `"sheet"` and `"dashboard"`. Tiles pack themselves, text is sized to its tile, and the board is audited at slide width. Fields are listed in the [recipes](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/references/recipes.md).

<img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/bento/04_one_call.png" width="640" alt="Dark keynote board of tiles about earthquakes in 2026">

## Emphasis

`highlight=` (up to three items) draws those in colour and the rest in grey; `baseline=` draws a control in ink. When a one-colour panel gets neither, mintfig reads emphasis from the takeaway: items it names are highlighted, and a reference named after "vs" or "over" (or called "baseline" or "control") is drawn in ink. The summary reports this under `emphasis_inferred`; pass `highlight=` yourself, or `highlight=[]` for no emphasis, to override it.

## Delivery and round-tripping

- From the shell: `mintfig plot data.csv --kind auto --takeaway auto --out fig.png` (see [the CLI reference](cli.md)).
- `fig.show()` picks the surface: inline in notebooks, image protocols in Kitty, iTerm2, WezTerm and Ghostty (with tmux passthrough), otherwise dot-matrix or plain text. `mintfig doctor` reports what it detected.
- `fig.save("fig.html")` writes a light/dark SVG with hover values and click-to-cite; `summary["deliver"]` holds ready-made Markdown, caption, text and HTML.
- `mint.brief(...)` combines prose and figures, `mint.Session` keeps an entity's colour across turns, and `mint.edit("fig.png", ...)` revises a saved PNG from its embedded spec without the original data.
- Existing Matplotlib code upgrades in place: wrap it in `with mint.style(width="chat"):`, or pass a Matplotlib or seaborn `Figure` or `Axes` to `mint.explain(takeaway, fig)`.

## Design rules applied automatically

Assertion-evidence headlines (Alley & Neeley 2005); position and length encodings from zero (Cleveland & McGill 1984); at most four series, small multiples beyond that (Cowan 2001; Tufte 1983); direct horizontal labels (Mayer); raw observations and named intervals (Weissgerber et al. 2015; Cumming et al. 2007); one colour per entity across panels (Qu & Hullman 2018); colour-blind, greyscale and WCAG 4.5:1 contrast checks (Machado et al. 2009); an 11 px floor for displayed text; and table sparklines and whiskers (Tufte 2006; Few 2006).
