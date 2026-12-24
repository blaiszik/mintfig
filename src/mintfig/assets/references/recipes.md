# mintfig: recipes

Worked code to copy from. `rows` is a `list[dict]` or a DataFrame; each section stands alone, so jump to the one you need.

- [Tidy rows and tables](#tidy-rows-and-tables)
- [Model-release charts](#model-release-charts)
- [Intervals, deltas, regions and fits](#intervals-deltas-regions-and-fits)
- [Waterfall, timeline and flow](#waterfall-timeline-and-flow)
- [Iconic forms: one memorable silhouette](#iconic-forms-one-memorable-silhouette)
- [Editing a saved figure](#editing-a-saved-figure)
- [Several figures: sessions and briefs](#several-figures-sessions-and-briefs)
- [Animated and movie figures](#animated-and-movie-figures)
- [HTML and terminal output](#html-and-terminal-output)

## Tidy rows and tables

```python
mint.compare(rows, name="model", value="score", error=("ci_lo", "ci_hi"), error_label="95% CI", n="n")
mint.trend("step", "variant", y="val_acc", data=rows, x_label="Training step", label="Accuracy")
mint.distribution(rows, group="condition", value="ic50", log=True, label="IC50", unit="µM")
mint.matrix(rows, rows="model", cols="benchmark", value="score", label="Pass rate", unit="%")
mint.relate("cost", "score", data=rows, names="model", groups="family", log_x=True,
          x_label="Cost ($/M tokens)", y_label="Score (%)")

# A scorecard with mixed units and the best value per column in bold
mint.table(
    rows,
    columns=["Model", "GPQA", "SWE-bench", "Cost"],
    units={"GPQA": "%", "SWE-bench": "%", "Cost": "$/M"},
    bold_best={"GPQA": "max", "SWE-bench": "max", "Cost": "min"},
    highlight="New Model",
    baseline="Prev Gen",
    sort="-GPQA",
    title="New Model leads reasoning and coding at half the cost",
)

# Each unit as % of its own median before an event, against an untreated control
wide = df.pivot(index="time", columns="unit_id", values="value")
rel = wide / df[df.time < t_event].groupby("unit_id").value.median() * 100
mint.trend(rel.index, rel, baseline="untreated", events={t_event: "event"},
         label="Value vs own median before", unit="%")
```

## Model-release charts

Pair these with `width="slide"`, `style="paper"` or `"dark"`, and `accent="#D97757"` for wide hero graphics.

```python
# Grouped benchmarks
mint.compare(
    {"GPQA": {"New": 86.4, "Prev": 77.1, "Peer": 83.2}, "SWE": {"New": 74.2, "Prev": 58.6, "Peer": 71.0}},
    highlight="New", baseline="Prev", label="Accuracy", unit="%", title="Head-to-head benchmarks",
)
# Extended-thinking boost stacked on the base score
mint.compare(
    {"New": 76.0, "Prev": 64.0, "Peer": 74.0},
    boost={"New": 10.4, "Prev": 6.2, "Peer": 8.0}, boost_label="Extended thinking",
    highlight="New", baseline="Prev", label="AIME accuracy", unit="%",
)
# Cost-performance Pareto frontier
mint.relate(
    "cost", "score", data=rows, names="model", groups="family", highlight="NewFamily",
    frontier=True, label_all=True, connect_groups=True, log_x=True,
    x_label="Cost ($/M tokens)", y_label="Score (%)", unit="%",
)
```

## Showcase patterns on real benchmark data

Seven worked figures live in `gallery/ai_engineering/` (one short module each, data vendored with a
manifest). The calls below are the reusable part; compute every headline number from the same data
you plot and keep `strict_claims=True`.

```python
# Interval ladder: shade the leader's interval, mark who sits inside it, one quiet value column.
# Name the interval for what it is: a Wilson CI, or "worst to best of five runs" for a run range.
mint.compare(
    scores, error=run_ranges, error_label="worst to best of five runs",
    tie=True, tie_label="leader's range of runs",
    aside=cost_per_task, aside_label="Cost / task", aside_fmt="${:,.0f}",
    hollow=open_weight_names, hollow_label="open weights",   # optional: one named category
    label="Score, mean of five runs", unit="%", zero=False, show_delta=False,
)
# Cost-quality frontier, then and now: label only what the claim needs, ring the headline points
mint.relate(
    cost, score, names=names, log_x=True, frontier=True,
    frontier_before=released_before_cutoff, frontier_labels=("End of 2025", "Now"),
    label_points=["Top of frontier", "First point from another lab"],
    highlight=[best_under_budget_now, best_under_budget_then],
    x_reference=(1.0, "$1 a task"),
    x_label="Cost per task (USD, log scale)", y_label="Score (%)", unit="%",
)
# Frontier trend with a fit: record-setters as the subject, the fit over the honest period only
mint.trend(
    release_dates, {"Record at release": records, "Other models": others},
    band=interval_by_series, band_label="credible interval", highlight="Record at release",
    connect=False, fit="linear", fit_from="2024-01-01", end_values=False,
    point_labels={"2026-11-09": "Newest record-setter"}, label="Capability index",
)
# Log trend with a doubling fit: dated items, whiskers, duration ticks, a few named landmarks
mint.trend(
    release_dates, {"Record at release": records, "Other models": others},
    band=ci_by_series, band_label="95% CI", highlight="Record at release",
    connect=False, log=True, fit="log", y_ticks="duration", end_values=False,
    point_labels={"2025-02-24": "Claude 3.7 Sonnet"}, label="50% time horizon", unit="min",
)
# Effort ladder: one dumbbell per item from the low to the top setting, the cost multiple beside it
mint.change(
    score_at_low, score_at_top, labels=("Low", "Top level"), dumbbell=True,
    aside=cost_multiple, aside_label="Cost multiple", aside_fmt="{:.1f}×",
    label="Score", unit="%",
)
# Ratio forest from per-item records, with a count pair per row and a pooled row
mint.forest(
    ratio_by_run, error=bootstrap_ci, error_label="bootstrap 95% CI",
    reference=(1.0, "same cost"), n=resolved_and_unresolved_counts, n_label="Resolved / not",
    pooled={"label": "Median of 11 runs", "value": 1.69, "lo": 1.45, "hi": 1.78},
    label="Unresolved ÷ resolved median cost", unit="×", fmt=".2f",
)
```

```python
# Audit before/after: the offending chart, the verdict that blocks it, and the replacement
from mintfig.audit import bar_inflation, before_after

blown = bar_inflation(ax)                      # drawn vs true bar ratio on a cut axis
report = mint.check(bad_fig, strict_claims=True)
fixed = mint.explain("The top four all sit inside the leader's range of runs",
                     mint.compare(scores, error=run_ranges, tie=True, label="Score", unit="%"))
card = before_after(
    bad_fig, report, fixed,
    takeaway=f"A cut axis draws a 7.6-point gap as bars {blown['drawn_ratio']:.1f}× taller",
    quantities=[{"name": "taller", "value": blown["drawn_ratio"], "how": "ratio"}],
)

# Paired flip ledger: two runs on the same items; the library writes the headline
from mintfig.diff import diff_runs

result = diff_runs(
    {"model": "Model A", "items": {"issue-1": 1, "issue-2": 0}},   # item id -> passed
    {"model": "Model B", "items": {"issue-1": 0, "issue-2": 1}},
    noun="issues", metric_label="Resolved",
)
result.explanation.save("paired_flips.png")    # opposed bars, net change, exact McNemar p
```

## Intervals, deltas, regions and fits

```python
# Countable quantile dotplot against a control and a target
mint.distribution(
    {"treated": treated_samples, "control": control_samples},
    mode="quantile", quantiles=20, baseline="control", reference=(50, "target"),
    highlight="treated", label="Response", unit="%", title="90% of treated runs clear target",
)
# Nested 50% / 95% intervals with deltas against the control
mint.compare(
    {"variant A": 84.2, "variant B": 79.1, "control": 74.9},
    error={"variant A": 3.4, "variant B": 3.1, "control": 2.9},
    inner_error={"variant A": 1.6, "variant B": 1.5, "control": 1.4},
    error_label="50% / 95% CI", baseline="control", show_delta=True,
    highlight="variant A", label="Accuracy", unit="%",
)
# A shaded window and a callout on a time series
mint.trend(
    days, {"service": latency}, x_label="Day", label="p99 latency", unit="ms",
    regions=[(10, 14, "migration window")],
    callouts=[(12, 420, "cache cold-start spike")],
)
# Fitted scaling curves, and a lower-triangle correlation matrix
mint.trend(compute, {"Dense": loss_d, "MoE": loss_m}, log=True, log_x=True, fit=True,
         x_label="Compute (FLOPs)", label="Validation loss")
mint.matrix(corr, rows=metrics, cols=metrics, diverging=True, center=0.0,
          triangle="lower", mask_diagonal=True, title="Metric correlations", label="Pearson r")
```

## Waterfall, timeline and flow

```python
# Delta bridge (ablation gains, cost or latency budgets)
mint.waterfall(
    {"+RAG": 8.0, "+Reranker": 3.4, "+CoT": 2.1, "Quantization": -1.5},
    start=("Base model", 69.0), total_label="Shipped", highlight="+RAG",
    reference=(80.0, "Release target"),
    title="RAG drives 67% of the net gain", label="Benchmark accuracy", unit="%",
)
# Phase spans (CI traces, agent runs, protocols): (name, start, end, group)
mint.timeline(
    [("fetch", 0, 8, "setup"), ("compile", 8, 54, "build"), ("unit tests", 54, 92, "verify"),
     ("integration", 54, 148, "verify"), ("deploy", 148, 160, "release")],
    highlight="integration", reference=(120, "CI SLA"),
    title="Integration tests exceed the 120 s budget", x_label="Elapsed (s)", unit="s",
)
# Attrition with exclusion reasons: (stage, n, reason)
mint.flow(
    [("Screened", 1240), ("Eligible", 912, "missing baseline"),
     ("Enrolled", 780, "declined consent"), ("Completed", 714, "lost to follow-up")],
    highlight="Eligible", title="58% of screened patients complete follow-up",
    label="Cohort size", unit="patients",
)
```

## Keynote boards: many numbers on one slide

`mint.bento` draws a grid of rounded tiles, one fact or one small chart in each. Use it for a launch,
a talk or a results page with six to twelve good numbers; use `mint.explain` when one message matters.

```python
board = mint.bento(
    [
        {"kind": "title", "text": "Release 2.0", "size": [8, 2]},
        {"value": "3.1×", "above": "Up to", "label": "faster cold start", "size": [4, 2]},
        {"kind": "bars", "title": "Every stage got faster", "note": "Seconds, lower is better",
         "values": {"Load": [1.2, 3.4], "Parse": [0.8, 1.9]}, "names": ["2.0", "1.0"], "size": [6, 3]},
        {"kind": "ring", "title": "Tests that pass", "values": {"2.0": 0.98, "1.0": 0.91}, "size": [6, 3]},
    ],
    style="keynote", source="CI run 4121",   # or "sheet", "dashboard"
)
board.save("board.png")                      # also .svg, .pdf, .html
```

| Kind | Fields |
| :--- | :--- |
| `stat` (default) | `value`, `label`, `above`, `accent=True` for the gradient |
| `title`, `text`, `chip` | `text`, `label` |
| `bars` | `values={name: v}` or `{name: [v, comparison]}` with `names=[...]` |
| `columns` | `values={name: v}` in order; the highest is labeled |
| `line` | `x`, `series` (one or two) |
| `ring` | `values={name: share}`, shares from 0 to 1 |
| `gauge` | `value`, `max`, `reference` with `reference_label`, `unit` |
| `waffle` | `value`, `total`: one square per item, up to 400 |
| `blocks` | `values`, `unit`, `per`: isometric piles of counted blocks |
| `draw` | `draw=lambda board, tile: ...` for anything else |

- `size=[columns, rows]` on a 12-column grid. Tiles fill in reading order; `at=[column, row]` pins one.
- Chart tiles take `title` and `note`. Color marks the subject; gray always marks the comparison.
- Compute every value from the data. `board.facts` lists what the tiles say, so check it against the source.
- A `bento_gap` advisory means the sizes leave holes. Text that cannot be read raises with a fix.
- Shell: `mintfig bento --example > spec.json`, then `mintfig bento spec.json --out board.png`.

## Iconic forms: one memorable silhouette

`mint.iconic` holds six forms for figures that should be recognised at a glance. They are ordinary
panels, so facts, claim checks, `mint.load` and `mint.explain` all work; `mint.poster` gives them room.

| Form | Reach for it when | Silhouette |
| :--- | :--- | :--- |
| `mint.iconic.stripes(rows)` | many things climb one scale, or years × months | lit rows, a tick at the threshold |
| `mint.iconic.starfield(x, y)` | hundreds to 40,000 points and a leading edge or a shape | dim cloud, lit record trail |
| `mint.iconic.strata(layers)` | a cost-quality frontier has a history | tide bands, a budget line |
| `mint.iconic.relay(steps, end)` | a record passes between at most four holders | coloured skyline |
| `mint.iconic.coil(points)` | a yearly cycle is changing | one turn a year, the latest lit |
| `mint.iconic.mechanism(stages)` | a system has parts whose sizes matter | a pen sketch, drawn to scale |

```python
panel = mint.iconic.relay(
    [["2024-02-29", "Anthropic", 125.9, "Claude 3 Opus"], ["2024-05-13", "OpenAI", 128.7, "GPT-4o"]],
    end="2024-09-01", label_points=["GPT-4o"], label="Capability index",
)
print(panel.facts)                       # write the headline from these
card = mint.poster("OpenAI took the lead in May 2024", panel, style="monograph",
                   source="Who measured it; retrieved when", strict_claims=True)
card.save("lead.png")
```

- `starfield(equal=True, frame=False, value=...)` draws a map; `stripes(threshold=...)` ticks the moment each row passes.
- For the notebook look, `mint.poster(..., style="fieldnotes", panel_titles=False)` with `mechanism`, or `mm.specimens` for structures.
- One idea, one accent, everything else quiet. Compute each headline number from the plotted rows.
- Test a median or cutoff before printing it; if the number moves with the cutoff, state only what holds.
- Check the newest row of every column you plot. A source can have fresh scores and stale costs.
- `ramp=` is `ember`, `aurora` or `tide` for magnitude, `diverge` for above/below a norm, `stellar` only
  when an axis already shows the same quantity.

## Editing a saved figure

`mint.edit` takes a saved PNG (the spec is embedded), a JSON spec or an `Explanation`, and changes only what you name. `mint.load(path)` returns the figure itself.

```python
mint.edit(
    "ablation.png",
    takeaway="Removing fine-tuning costs 13 points of accuracy, retrieval 8",
    highlight="no fine-tuning",
    drop_panel="b",               # or drop= / keep= item names
    style="dark",
    out="ablation_v2.png",
    write_spec=True,
)
# mintfig edit ablation.png --highlight "no fine-tuning" --drop-panel b --style dark --out ablation_v2.png
```

`mint.auto_panel("data.csv")` picks a form and columns for a file. `mintfig inspect` and `mintfig plot --kind auto` do the same from the shell.

## Several figures: sessions and briefs

```python
session = mint.Session(style="paper", state_path=".mintfig_session.json")
f1 = session.explain("Alpha-3 leads baseline by 9.3 points",
    mint.compare({"Alpha-3": 86.4, "Baseline": 77.1}, highlight="Alpha-3", baseline="Baseline", unit="%"))
# "Alpha-3 (int4)" inherits Alpha-3's colour by prefix match
f2 = session.explain("Quantized Alpha-3 stays within 1.1 points at half the latency",
    mint.compare({"Alpha-3 (int4)": 85.3, "Baseline": 77.1}, highlight="Alpha-3 (int4)", baseline="Baseline", unit="%"))

report = session.brief(
    "Release candidate evaluation",
    subtitle="Synthetic benchmark suite",
    summary=["Alpha-3 leads by 9.3 points", "int4 quantization retains 99% of accuracy"],
)
report.save("eval_brief.html")   # one self-contained page
report.save("eval_brief.md")     # eval_brief.md + eval_brief_figures/fig_01.png ...
```

Outside a session, `mint.brief("Title", "prose", fig1, "## Section", fig2, ...)` mixes prose, headings and figures (or saved PNGs and specs) in order. The CLI equivalent is `mintfig brief f1.png f2.png --title "..." --out report.html`.

## Animated and movie figures

Both `mintfig` and `mintmatter` make it easy to turn progressive time-series charts, parameter sweeps, or synchronized charts + rotating 3D molecules/crystals into smooth, flicker-free movies (`.webp`, `.gif`, `.apng`, `.html`, or `.mp4`/`.webm` with `ffmpeg`):

```python
import numpy as np
from PIL import Image
import mintfig as mint

# Progressive mintfig chart movie (use mintmatter.save_animation when installed for locked-palette GIFs)
frames = []
steps = np.arange(0, 49)
loss = 0.54 + 3.88 * np.exp(-steps / 14.5)
for t in range(4, len(steps), 2):
    fig = mint.explain(
        f"Active learning reaches {loss[t]:.2f} kcal/mol by batch {steps[t]}",
        mint.trend(steps[: t + 1], {"Active learning": loss[: t + 1]}, x_label="Batch", label="MAE", unit="kcal/mol"),
        style="folio",
        width="slide",
    )
    mpl_fig = fig.figure()
    mpl_fig.canvas.draw()
    frames.append(np.ascontiguousarray(np.asarray(mpl_fig.canvas.buffer_rgba())[:, :, :3]))
    fig.close()

# Save true 24-bit animated WebP with Pillow — or use mintmatter.save_animation(frames, "movie.gif", fps=18, palette_mode="global")
pil = [Image.fromarray(f) for f in frames]
pil[0].save("learning_movie.webp", save_all=True, append_images=pil[1:], duration=60, loop=0, quality=92)
```

When `mintmatter` is installed, use `mm.animate_structure("LiCoO2.cif", out="spin.webp", render_style="ink_wash"|"starlight")` for one-call 360° 3D turntables, or combine live `mintfig` / Matplotlib panels with `render_structure_3d(..., fixed_bounds=True, bound_radius=...)` and encode with `mm.save_animation(frames, "movie.webp" | "movie.gif" | "movie.mp4", fps=18, palette_mode="global", bg_hex=...)` (zero palette flicker and zero background drift; see `mintmatter/gallery/plate_l_movies.py`).

## HTML and terminal output

- **HTML:** `fig.save("review.html")` (or `mintfig explain spec.json --out review.html`) writes one self-contained file with no CDN. It switches layouts at 360 px, 450 px and full width, follows the reader's light or dark setting, shows each mark's value, interval and n on hover, and has a `data · svg · spec` line under the figure. Notebooks render it through `_repr_html_()`. For a page holding several figures, use `fig.to_html()` fragments or `mint.brief`.
- **Terminal:** `fig.to_text()` is the plain surface that `deliver["text"]` holds. `fig.to_text(mode="matrix", width="auto")` (or `fig.to_terminal()`) renders high-resolution 2×4 dot-matrix charts with 24-bit ANSI color (`style="obsidian"` for dark terminals), and `mintfig show fig.png` (also a spec or `-`, with `--mode auto|kitty|iterm2|matrix|unicode|ascii` or `--matrix --style obsidian`) draws inline images in Kitty, Ghostty, iTerm2 or WezTerm and falls back to 2×4 dot-matrix, Unicode bars, tables, and sparklines.
