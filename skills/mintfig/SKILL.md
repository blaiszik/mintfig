---
name: mintfig
description: Use when turning 5+ result numbers into a chart, plot, graph, table image, or animated movie figure in Python (pandas/DataFrame, CSV, benchmarks, ablations, trends, distributions, or live evolving charts paired with rotating 3D structures via mintmatter); before sharing a Matplotlib/Seaborn figure, script or Jupyter notebook; or for Nature/Science/Cell/PNAS/NeurIPS plates. For word-sized inline chips or terminal/PR text tables use mintchip. Do NOT use for editing or fixing plotting code itself, non-Python charts, debugging output (test timings, logs, stack traces), or 1–3 scalars.
---

# mintfig: figures that say one thing

Install: `pip install mintfig` (`"mintfig[pub]"` for publication bundles), `mintfig skill --install --global`, `mintfig mcp --install` (MCP + `ui://mintfig/figure` App), `mintfig hook --install`. Try `uvx mintfig demo`.

| Task | Read |
| :--- | :--- |
| Chat figure or table (most tasks) | This file down to "Publication Figures" |
| Intervals, replicates, log axes, units, small n, styles | `references/science.md` |
| Tidy rows, scorecards, `mint.edit`, `Session`, `brief`, movies, HTML/terminal | `references/recipes.md` |
| Journal plate (`mint.compose`) | `references/compose.md` |

## Explain in a Conversation (`mint.explain`)

Plot for 5+ numbers or any comparison, trend, spread, or relationship; use `mint.table` for exact lookups, `mintchip` for inline prose chips or compact terminal/PR tables. Never plot 1–3 scalars or routine code tasks — reply in prose.

**1. Takeaway first.** One sentence with its number ("Removing retrieval costs 8 points of accuracy") becomes the title. One takeaway per figure.

**2. Pick each panel by question.** Every form accepts dicts, arrays, Series, or tidy rows (`list[dict]` / DataFrame).

| Question | Form | Wide or tidy input |
| :--- | :--- | :--- |
| Compare sizes | `mint.compare(values)` | `{name: num}`, `{cat: {s: num}}`, rows (`name=`, `value=`, `group=`) |
| Over order/time | `mint.trend(x, series)` | `(x, {s: [nums]})`, `("x", "s", y="y", data=rows)` |
| Before→after | `mint.change(before, after)` | two `{name: num}`, `("c1", "c2", data=rows, name="item")` |
| Spread of values | `mint.distribution(groups)` | `{g: [obs]}`, rows (`group=`, `value=`); `mint.histogram` for bins |
| Two measures | `mint.relate(x, y, x_label=, y_label=)` | two lists, `("x", "y", data=rows, names=, groups=)` |
| Part of whole | `mint.share(parts)` | `{name: num}`, rows |
| Two categories | `mint.matrix(values, rows=, cols=)` | 2-D array, wide DF, rows (`rows=`, `cols=`, `value=`) |
| Exact lookup | `mint.table(rows)` | `list[dict]`, DataFrame, `{col: [...]}`, 2-D + `columns=` |
| Effect sizes / meta | `mint.forest(data, error=...)` | `{study: est}`, `error={study: (lo, hi)}`, `pooled=`, `n=` |
| PR / release KPI card | `mint.card(takeaway, metrics, panel=...)` | KPI tiles + deltas + sparklines + optional panel |
| Bridge to total | `mint.waterfall(steps)` | `{step: delta}`, rows |
| Phase spans | `mint.timeline(spans)` | `{stage: (start, end)}`, rows |
| Pipeline attrition | `mint.flow(stages)` | `{stage: n}`, `[(stage, n, reason)]` |

**3. Name measures and highlights:** `label=`, `unit=`, `highlight=` (≤3; rest turn grey), `baseline=` (control, drawn in ink), `source=`. Name intervals (`error_label=`, `band_label=`). Unicode units (`µm`, `cm⁻³`, `°C`), never `$...$`.

```python
import mintfig as mint

fig = mint.explain(
    "Removing retrieval costs 8 points of accuracy; removing fine-tuning costs 13",
    mint.compare({"full model": 0.82, "no retrieval": 0.74, "no fine-tuning": 0.69},
               error={"full model": (0.80, 0.84), "no retrieval": (0.71, 0.77),
                      "no fine-tuning": (0.66, 0.72)},
               error_label="95% CI, 5 seeds",
               title="Both losses are outside seed noise", label="Test accuracy",
               highlight=["no retrieval", "no fine-tuning"]),
    mint.trend([0, 500, 1000, 1500, 2000],
             {"full model": [0.02, 0.61, 0.76, 0.80, 0.82],
              "no retrieval": [0.02, 0.52, 0.67, 0.72, 0.74],
              "no fine-tuning": [0.01, 0.44, 0.60, 0.66, 0.69]},
             title="The gap opens in the first 500 steps", label="Validation accuracy",
             x_label="Training step"),
    source="runs/ablation_2026-11 (5 seeds per variant)",
)
summary = fig.save("ablation.png")          # dict; print() shows a compact JSON view
print(summary)
```

Zero-script CLI: `mintfig inspect data.csv` and `mintfig plot data.csv --kind auto --takeaway "..." --out fig.png`.

**4. Check summary, then ship.**
- Read `summary["panels"][i]["facts"]` (ranks, baseline gaps, CI overlap, `P(A > B)`, slopes); takeaway must match them.
- Ship when `summary["ship"]` is `true` (no errors, overlaps, clipping, or text < 11 px); ignore `low_density`. Else apply `fix_hint` (max 2 rounds), issues with `blocks_ship` first.
- Claims: a `claim_number_mismatch` is a warning naming the true value: write that number or remove the claim, and do not hedge to silence it (it blocks `ship` only with `strict_claims=True`). `claim_number_unverified` means not checked, so cite numbers the figure plots when you can, and name the item each number is about.
- `summary["emphasis_inferred"]`: with no `highlight=`/`baseline=`, items the takeaway names were emphasised; pass `highlight=` (or `highlight=[]`) to choose.
- `ExplainError` names its rule/fix; `strict=False` or `with mint.lenient():` auto-adjusts soft limits (`summary["adjustments"]`).
- `print(summary)` is compact; `json.dumps(summary)` holds all keys (`narrative`, `alt_text`, `colors`, `display`).

**5. Deliver for the surface.** `summary["deliver"]` has `markdown`, `caption`, `text` (≤72 cols), and `html`.

| Surface | Render | Send |
| :--- | :--- | :--- |
| Image chat / sidebar | `width="chat"` (700 px) / `"narrow"` (450 px) | `deliver["markdown"]` |
| Artifact / inline HTML | `fig.save("fig.html", compact=True)` | single-SVG HTML (`themechange`); never hand-write SVG |
| Terminal (Ghostty/Kitty/SSH) | `fig.to_text(mode="matrix", width="auto")` | 2×4 dot-matrix + 24-bit ANSI (`NO_COLOR`-safe); `mode="ascii"` for 7-bit |
| PR / release KPI card | `mint.card(takeaway, metrics, panel=...)` | `.save_pair("pr")` or `.to_terminal()` |
| Poster | `mint.poster(takeaway, panel)`, `mint.iconic` | `references/recipes.md` |
| Notebook / Slide | return `fig` / `width="slide"` (1280 px) | inline / PNG |
| Animated / movie figure | frame loop → `mm.save_animation(frames, "movie.webp"\|".gif"\|".mp4")` or Pillow | `references/recipes.md` |

Reply with takeaway, image, and caption — nothing more. Unsure of surface? Use `mintfig.surface.detect_surface()`, `fig.show()`, `mintfig doctor`, `mintfig mcp` (`ui://mintfig/figure`), or `mintfig demo`. Terminal CLI: `mintfig plot|show|diff|watch ... --matrix --style obsidian` and `mintfig card spec.json --terminal`.

### Already drawn with Matplotlib (`mint.check`)

Before sharing any Matplotlib figure, script, or notebook, run `mint.check(fig, "claim", dpi=...)` or `mintfig check plot.py|analysis.ipynb` (exit `0` ship, `1` fix, `2` error or unsupported file; `--python .venv/bin/python` when the script needs the project's packages). Fix what blocks `ship` until it is `true`, and correct any `claim_number_mismatch`. After a plot-script edit the hook (`mintfig hook --install`) runs nothing itself; when it suggests `mintfig check <file>`, run it. MCP `mint_check` executes the `.py`/`.ipynb` you name (in a subprocess with a timeout, not a sandbox), so call it only on files you would run yourself; `python` must be a Python interpreter, and unknown arguments are errors.

### Every argument (unknown args raise `ExplainError`)

```python
mint.explain(takeaway, *panels,
    kicker=None, subtitle=None, source=None, note=None,
    layout=None, colors=None, color_names=True, density="regular",
    style="mintfig",        # prism|folio|nordic|obsidian|monograph|mintfig|mint|pine|botanical|editorial|paper|bold|dark|mono|sketch|ink_paper|starlight|swiss|fieldnotes
    palette=None,           # mint|spearmint|matcha|glacier|mineral|default|okabe_ito|tol|earth|ocean|berry
    accent=None, strict=True, width="chat")  # narrow|chat|slide

# Shared: title=, label=, unit=, highlight= (<=3), fmt= ; baseline= on compare/trend/distribution/table
mint.compare(values, name=None, group=None, value=None, sort=True, zero=True, log=False,
    error=None, inner_error=None, error_label=None, boost=None, boost_label=None,
    show_delta="auto", n=None, reference=None, facet=False, legend=False,
    tie=False, tie_label=None,  # shade leader's interval; mark rows inside
    aside=None, aside_label=None, aside_fmt=None,  # one quiet value column, e.g. cost
    hollow=None, hollow_label=None)  # open marks for one category
mint.trend(x, series=None, y=None, data=None, x_label=None, x_unit=None, log=False, log_x=False,
    zero=False, fit=False, band=None, band_label=None, points=None, points_label=None,
    events=None, regions=None, callouts=None, reference=None, end_values=True, facet=False, legend=False,
    connect=True, point_labels=None, y_ticks=None,  # dots + whiskers; {x: "name"}; "duration"
    fit_from=None)  # fit only points at or after this x
mint.change(before, after, data=None, name=None, labels=("Before", "After"),
    dumbbell=False, aside=None, aside_label=None, aside_fmt=None)  # a row per item + value column
mint.distribution(groups, group=None, value=None, stat="median",
    mode="dots", quantiles=20, bins=None, log=False, reference=None, facet=False)  # dots|swarm|quantile|ecdf
mint.histogram(values, group=None, value=None, bins="auto", stat="median", log=False, reference=None, facet=False)
mint.relate(x, y, x_label=, y_label=, data=None, x_unit=None, names=None, groups=None,
    fit=False, frontier=False, label_all=False, connect_groups=False, outlined_markers=False,
    line_color=None, marker_colors=None, right_label=None, frame=False,
    regions=None, callouts=None, log_x=False, log_y=False, reference=None, facet=False, legend=False,
    label_points=None,  # "frontier" or names: label these, mute the rest
    frontier_before=None, frontier_labels=None,  # earlier vs current frontier
    x_reference=None)  # vertical guide: value or (value, "label")
mint.share(parts, name=None, value=None, top=7, kind="bars")  # bars|pie|donut (<=5)
mint.matrix(values, rows=None, cols=None, value=None, diverging=False, center=0.0,
    normalize=None, show_counts=False, triangle=None, mask_diagonal=False, highlight=None)
mint.forest(data, error=..., error_label=None, reference=0.0, pooled=None, n=None, n_label=None,
    log=False, sort=True)                         # n may hold (n_a, n_b) pairs
mint.table(rows, columns=None, units=None, highlight=None, baseline=None, bold_best=False,
    sort=None, align=None, fmt=None, bars=None, interval=None, interval_label=None, spark=None,
    group_by=None, highlight_col=None, highlight_col_color=None, highlight_col_fill=None,
    row_best=None, row_best_cols=None, row_best_fill=None, sublabel_col=None, grid="booktabs")
mint.waterfall(steps, name=None, value=None, start=None, total_label="Total", show_total=True, reference=None)
mint.timeline(spans, name=None, start=None, end=None, group=None, x_label=None, sort=True, reference=None)
mint.flow(stages, name=None, value=None, reason=None, show_pct=True)
mint.custom(draw_fn, height_mm=48.0, describe="...")
```

### Limits

- **Strict** (`ExplainError`): `compare`/`timeline` ≤ 20, `table` ≤ 25, `change`/`waterfall` ≤ 14, `flow` ≤ 12, `distribution` ≤ 8 groups (≥ 3 obs), `matrix` ≤ 16×12, `table` ≤ 8 cols, `relate(groups=)` ≤ 4 (12 faceted), `trend` ≤ 4 series (12 faceted). Max 3 highlights, 4 colours, 6 panels; `too_tall` > 135 mm.
- `scales_differ`: merge into one `facet=` panel. Revise with `mint.edit("fig.png", ...)`, `mint.Session`, `mint.brief(...)` (`references/recipes.md`).

## Publication Figures

For a paper (Nature, Science, Cell, PNAS and others), call `mint.compose`. It solves the layout at the journal's exact width, keeps one colour per condition across panels, computes P values and intervals from raw data, and drafts the legend. Read `references/compose.md` first.

```python
plate = mint.compose(
    "Losing RpoS thins the biofilm by a third",                 # the finding; opens the legend
    {"kind": "lines", "data": "growth.csv", "x": "hours", "y": "biomass", "group": "strain",
     "y_label": "Biomass", "unit": "OD", "x_unit": "h", "n_of": "cultures", "hero": True},
    {"kind": "groups", "data": "thickness.csv", "group": "strain", "value": "thickness",
     "compare": "Wild type", "y_label": "Thickness", "unit": "µm", "n_of": "fields of view"},
    "dose_response.csv",                                        # a bare file: the form is chosen for you
    control="Wild type", journal="nature", look="atlas")
print(plate.ship, plate.issues, plate.caption)
plate.bundle("fig1/")                                           # PDF, SVG, PNG, legend, checks
```

1. No data in the right shape yet? `mintfig compose --blueprint omics --into fig1/` (also clinical, microbiology, imaging, materials, ml) writes a finished plate and its data files; replace the data.
2. `mintfig compose --kinds` lists the 16 forms and `--kinds groups` one form's arguments. `matter.*` kinds and lab files (CIF, XRD, electrochemistry) work when `mintmatter` is installed.
3. Look at the image. Fix what blocks `ship`, then read `plate.review()`. Edit with `mint.recompose("fig1.png", look="ember", panel={"b": {"log": True}})`.

For your own Matplotlib code, expose `build(journal="nature") -> mint.Plate` and run `mintfig run plot.py --journal nature --bundle out/ --json` (`references/publication.md`). The Tufte helpers `mint.pub.ghost_context`, `mint.pub.slopegraph`, `mint.pub.range_frame` and `mint.pub.direct_labels` are for that code. Never use rainbow or jet colormaps, or `bbox_inches="tight"`.
