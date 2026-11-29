# Terminal Matrix (2×4 Dot-Matrix & 24-bit True-Color)

`mintfig` and [`mintchip`](https://github.com/blaiszik/mintchip) render high-resolution **2×4 Unicode dot-matrix** charts (each cell is a Unicode Braille-pattern character, `U+2800..U+28FF`, so a font without those glyphs shows boxes instead of dots) and **24-bit ANSI true-color** heatmaps directly in any modern terminal (Ghostty, Kitty, iTerm2, WezTerm, Alacritty, tmux, SSH sessions, and CI logs) — with zero inline-image protocol required, nice rounded y-axis ticks, automatic `width="auto"` sizing (clamped `56..132` columns), side-by-side 2-panel composition at `width >= 104`, a distinct legend glyph per series (`●` `■` `▲` `◆` …), and `NO_COLOR` / `FORCE_COLOR` support.

> Every preview below is the real output of the `bash` command in its section, run from the repository root on the JSON spec it names (colour on, as in a TTY); the Python snippet draws the same chart. [`gallery/braille_terminal_gallery.py`](../gallery/braille_terminal_gallery.py) writes those specs and captures. All example data are synthetic. Inspect any raw ANSI capture in your own terminal with `cat gallery/output/terminal/01_trend_ci_band.txt`.

## Quick Reference

| Surface / Task | Python | CLI |
| :--- | :--- | :--- |
| High-res dot-matrix figure | `fig.to_text(mode="matrix", width="auto")` | `mintfig plot data.csv --matrix --style obsidian` |
| Print directly to terminal | `fig.show(mode="matrix")` | `mintfig show gallery/output/terminal/03_relate_pareto_fit.json --matrix --width auto` |
| Render JSON spec in terminal | `mint.load("gallery/output/terminal/03_relate_pareto_fit.json").show(mode="matrix")` | `mintfig explain gallery/output/terminal/03_relate_pareto_fit.json --matrix` |
| Benchmark diff slopegraph | `mint.explain(..., mint.change(...)).show(mode="matrix")` | `mintfig diff base.json head.json --matrix` |
| Live-reloading file monitor | — | `mintfig watch train.csv --matrix --style obsidian` |
| PR / Release KPI card | `mint.card(...).to_terminal(width=82, style="obsidian")` | `mintfig card gallery/output/terminal/07_kpi_summary_card.json --terminal` |
| Inline dot-matrix `mintchip` table | `tbl.text(matrix=True, color=True, theme="mint_dark")` | `mintchip table gallery/output/terminal/08_mintchip_matrix_table.json --matrix --theme mint_dark --format ansi` |

The CLI colours output only when stdout is a TTY; set `FORCE_COLOR=1` to keep colour in a pipe, and `--no-color`, `NO_COLOR=1` or `TERM=dumb` always turn it off. In Python, `fig.to_text()` stays plain unless you pass `color=True`. In monochrome, series are told apart by their glyph and a dashed or dotted texture. Use `mode="ascii"` / `--ascii` for pure 7-bit ASCII logs. In the table, `data.csv`, `base.json` / `head.json` and `train.csv` stand for your own files; the other commands run as written from the repository root.

---

## 1. Training Curves with Shaded 95% CI Bands (`mint.trend`)

Shaded 95% CI bands (`band=`: tinted cells in colour, a stipple without it), nice rounded y-axis ticks, vertical `events=` markers, horizontal `reference=` target line, uppercase editorial `kicker=`, and direct colored end labels in `style="obsidian"`.

![Dot-matrix training curves with stippled 95% CI bands, LR decay event marker, and 0.85 target line](../gallery/output/terminal/01_trend_ci_band.png)

```python
import numpy as np
import mintfig as mint

steps = list(range(0, 2001, 100))
xs = np.asarray(steps, dtype=float)
spearmint = (0.38 + 0.56 * (1.0 - np.exp(-xs / 460.0))).round(3).tolist()
baseline = (0.37 + 0.39 * (1.0 - np.exp(-xs / 520.0))).round(3).tolist()
ci_sp = (0.042 * np.exp(-xs / 1400.0) + 0.014).round(3).tolist()  # band half-widths
ci_base = (0.046 * np.exp(-xs / 1800.0) + 0.018).round(3).tolist()

fig = mint.explain(
    "Spearmint v3 clears the 0.85 target after step 800 with a tight 95% CI",
    mint.trend(
        steps,
        {"Spearmint v3": spearmint, "Baseline": baseline},
        band={"Spearmint v3": ci_sp, "Baseline": ci_base},
        band_label="95% CI (5 seeds)",
        events={800: "LR decay"},
        reference=(0.85, "target"),
        highlight="Spearmint v3",
        title="Validation accuracy across training steps",
        label="Accuracy",
        x_label="Step",
    ),
    kicker="Training Curves",
    style="obsidian",
)
fig.show(mode="matrix", width=84)
```

```bash
mintfig show gallery/output/terminal/01_trend_ci_band.json --matrix --width 84
```

Raw ANSI: [`01_trend_ci_band.txt`](../gallery/output/terminal/01_trend_ci_band.txt)

---

## 2. Wide Side-by-Side 2-Panel Briefing (`mode="ecdf"` + `mode="swarm"`)

At `width >= 104`, two-panel rows (`layout=[["a", "b"]]`) compose side-by-side with an ANSI-aware vertical gutter (`  │  `), pairing cumulative tail curves (`mode="ecdf"`) with deterministic symmetric dot-matrix beeswarm clouds (`mode="swarm"`), white median/IQR overlays, and aligned tabular medians. Narrower terminals automatically stack vertically.

![Wide 116-column side-by-side dot-matrix ECDF and beeswarm latency briefing](../gallery/output/terminal/02_wide_ecdf_and_swarm.png)

```python
import numpy as np
import mintfig as mint

rng = np.random.default_rng(19)  # synthetic latencies, 60 requests per tier
groups = {
    "Cache hit": np.clip(rng.normal(185.0, 28.0, size=60), 105.0, 275.0).round(1).tolist(),
    "Warm miss": np.clip(rng.normal(415.0, 48.0, size=60), 295.0, 545.0).round(1).tolist(),
    "Cold": np.clip(rng.normal(760.0, 82.0, size=60), 560.0, 950.0).round(1).tolist(),
}

fig = mint.explain(
    "Cache hits stay 100% under the 350 ms SLO while cold requests top 750 ms",
    mint.distribution(groups, mode="ecdf", highlight="Cache hit", reference=(350.0, "SLO"),
                      title="Latency ECDF", label="Latency", unit="ms"),
    mint.distribution(groups, mode="swarm", highlight="Cache hit", reference=(350.0, "SLO"),
                      title="Latency beeswarm", label="Latency", unit="ms"),
    layout=[["a", "b"]],
    kicker="Latency Briefing",
    style="obsidian",
)
fig.show(mode="matrix", width=116)
```

```bash
mintfig show gallery/output/terminal/02_wide_ecdf_and_swarm.json --matrix --width 116
```

Raw ANSI: [`02_wide_ecdf_and_swarm.txt`](../gallery/output/terminal/02_wide_ecdf_and_swarm.txt)

---

## 3. Grouped Scatter, OLS Fit & Pareto Frontier (`mint.relate`)

Grouped scatter points with a dashed ordinary-least-squares regression line (`fit=True`), upper-left Pareto staircase hull (`frontier=True`), SLA reference line, and computed `r` / fitted slope summary.

![Dot-matrix grouped scatter plot with OLS regression fit and Pareto frontier envelope](../gallery/output/terminal/03_relate_pareto_fit.png)

```python
import mintfig as mint

latencies = [11, 16, 22, 26, 31, 38, 44, 52, 60, 68, 76, 86]
accuracies = [77.5, 83.4, 80.2, 87.6, 84.1, 90.4, 86.2, 88.9, 92.8, 90.5, 93.1, 94.6]
names = ["Nano", "Mini", "Std-S", "Edge-Pro", "Std-M", "Mid-Pro",
         "Base-L", "Std-L", "Ultra", "Heavy-A", "Heavy-B", "Max"]
tiers = ["Edge", "Edge", "Base", "Edge", "Base", "Edge",
         "Base", "Base", "Cloud", "Base", "Cloud", "Cloud"]

fig = mint.explain(
    "Four models anchor the upper-left accuracy-latency Pareto frontier above SLA",
    mint.relate(
        latencies, accuracies, names=names, groups=tiers,
        fit=True, frontier=True, reference=(85.0, "SLA"), highlight="Edge",
        x_label="p95 Latency", x_unit="ms", y_label="Accuracy", unit="%",
        title="Accuracy vs latency with OLS fit and Pareto envelope",
    ),
    kicker="Pareto Frontier",
    style="obsidian",
)
fig.show(mode="matrix", width=86)
```

```bash
mintfig show gallery/output/terminal/03_relate_pareto_fit.json --matrix --width 86
```

Raw ANSI: [`03_relate_pareto_fit.txt`](../gallery/output/terminal/03_relate_pareto_fit.txt)

---

## 4. Paired Before/After Slopegraph (`mint.change`)

Angled dot-matrix trajectories linking two states (`v2.2` → `v2.3`) with right-hand labels carrying each before → after value and its percentage change.

![Paired before-and-after dot-matrix slopegraph showing service p95 latency drops](../gallery/output/terminal/04_change_slopegraph.png)

```python
import mintfig as mint

fig = mint.explain(
    "Connection pooling cuts Checkout p95 by 35% and Auth by 27% in v2.3",
    mint.change(
        {"Checkout": 520, "Auth": 310, "Billing": 280, "Search": 215, "Catalog": 145},
        {"Checkout": 340, "Auth": 225, "Billing": 205, "Search": 224, "Catalog": 122},
        labels=("v2.2", "v2.3"), highlight=["Checkout", "Auth"],
        title="Service p95 latency before and after v2.3 rollout",
        label="p95 latency", unit="ms",
    ),
    kicker="Release Diff",
    style="obsidian",
)
fig.show(mode="matrix", width=84)
```

```bash
mintfig show gallery/output/terminal/04_change_slopegraph.json --matrix --width 84
```

Raw ANSI: [`04_change_slopegraph.txt`](../gallery/output/terminal/04_change_slopegraph.txt)

---

## 5. A/B Rollout Forest Plot (`mint.forest`)

Dashed vertical null line (`reference=0.0`), dot-matrix 95% CI whiskers and point estimates, rule-separated pooled summary diamond (`◆`), and right-aligned tabular `Est [95% CI]` and `n` columns.

![Dot-matrix A/B rollout forest plot with null line, 95% CI whiskers, pooled diamond, and tabular columns](../gallery/output/terminal/05_forest_ab_rollout.png)

```python
import mintfig as mint

effects = {"US-West": 2.7, "EU-Central": 2.2, "UK-London": 1.9, "APAC": 1.6, "Enterprise": 0.6}
cis = {"US-West": (1.6, 3.8), "EU-Central": (1.1, 3.3), "UK-London": (0.6, 3.2),
       "APAC": (0.2, 3.0), "Enterprise": (-0.6, 1.8)}
sample_sizes = {"US-West": 18400, "EU-Central": 14200, "UK-London": 8800,
                "APAC": 7400, "Enterprise": 5800}

fig = mint.explain(
    "Checkout v3 lifts conversion +2.1 pp pooled across five rollout cohorts",
    mint.forest(
        effects, error=cis, error_label="95% CI", reference=0.0,
        pooled={"label": "Pooled", "value": 2.1, "lo": 1.5, "hi": 2.7, "n": 54600},
        n=sample_sizes, highlight="US-West",
        title="Conversion lift by cohort against zero null",
        label="Conversion lift", unit="pp",
    ),
    kicker="Experiment Rollout",
    style="obsidian",
)
fig.show(mode="matrix", width=90)
```

```bash
mintfig show gallery/output/terminal/05_forest_ab_rollout.json --matrix --width 90
```

Raw ANSI: [`05_forest_ab_rollout.txt`](../gallery/output/terminal/05_forest_ab_rollout.txt)

---

## 6. 24-bit True-Color Confusion Matrix (`mint.matrix`)

True-color ANSI background heatmap (`\x1b[48;2;r;g;bm`) interpolated from the active theme's sequential (or diverging) stops with automatic WCAG `#111111` / `#F8FAFC` foreground contrast, `normalize="row"`, `show_counts=True`, and a box-table fallback when `color=False`.

![24-bit ANSI true-color row-normalized confusion matrix with WCAG cell text and color legend](../gallery/output/terminal/06_matrix_confusion_truecolor.png)

```python
import mintfig as mint

fig = mint.explain(
    "Ticket router hits 86% macro recall; Auth-to-Infra (12%) is the main confusion",
    mint.matrix(
        [[88, 5, 4, 3], [4, 82, 12, 2], [3, 8, 86, 3], [2, 3, 5, 90]],
        rows=["Billing", "Auth", "Infra", "Docs"],
        cols=["Billing", "Auth", "Infra", "Docs"],
        normalize="row", show_counts=True,
        title="Row-normalized confusion matrix (true class vs predicted)",
        label="Predicted share",
    ),
    kicker="Classifier Audit",
    style="obsidian",
)
fig.show(mode="matrix", width=84)
```

```bash
mintfig show gallery/output/terminal/06_matrix_confusion_truecolor.json --matrix --width 84
```

Raw ANSI: [`06_matrix_confusion_truecolor.txt`](../gallery/output/terminal/06_matrix_confusion_truecolor.txt)

---

## 7. PR & Release KPI Summary Card (`mint.card`)

Rounded Unicode KPI tiles (`╭─╮` / `╰─╯`, auto-wrapping when narrow) with semantic green/crimson deltas, a block sparkline inside each tile, and a full attached dot-matrix chart panel underneath.

![Terminal PR KPI summary card with four rounded tiles, dot-matrix sparklines, and daily trend panel](../gallery/output/terminal/07_kpi_summary_card.png)

```python
import mintfig as mint

metrics = [
    {"label": "p99 latency", "value": "248 ms", "delta": "-38%", "good": True,
     "spark": [410, 405, 398, 385, 308, 268, 248], "note": "vs 400 ms base"},
    {"label": "Availability", "value": "99.94%", "delta": "+0.02 pts", "good": True,
     "spark": [99.91, 99.92, 99.92, 99.93, 99.93, 99.94, 99.94], "note": "SLO 99.90%"},
    {"label": "Error rate", "value": "0.06%", "delta": "-0.04 pts", "good": True,
     "spark": [0.11, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06], "note": "5xx + timeouts"},
    {"label": "Peak RSS", "value": "412 MB", "delta": "+18 MB", "good": False,
     "spark": [392, 394, 395, 396, 406, 410, 412], "note": "pool warm-up"},
]
canary = [405, 398, 390, 308, 276, 258, 248]
control = [402, 408, 399, 404, 401, 405, 400]

card = mint.card(
    "PR #418 cuts checkout p99 latency 38% while holding 99.94% availability",
    metrics,
    panel=mint.trend(
        [1, 2, 3, 4, 5, 6, 7],
        {"Canary": canary, "Control": control},
        events={4: "PR #418"}, reference=(300.0, "target"),
        highlight="Canary", title="Daily checkout p99 latency",
        label="p99 latency", unit="ms", x_label="Day",
    ),
    subtitle="Synthetic example · 7-day canary window",
    source="Synthetic data · mintfig gallery",
    style="obsidian",
)
print(card.to_terminal(width=82, color=True, style="obsidian"))
```

```bash
mintfig card gallery/output/terminal/07_kpi_summary_card.json --terminal --width 82
```

Raw ANSI: [`07_kpi_summary_card.txt`](../gallery/output/terminal/07_kpi_summary_card.txt)

---

## 8. Shared-Scale `mintchip` Dot-Matrix Table (`spark`, `hist`, `bullet`, `heat`, `status`)

Companion inline micro-graphics from [`mintchip`](https://github.com/blaiszik/mintchip) with `matrix=True` packing two samples/bins per character cell, full-height uniform-density 24-bit RGB `mint_dark` heat strips, row highlighting, and shared column scales — passing `theme="mint_dark"` directly to `tbl.text(...)`.

![mintchip shared-scale dot-matrix benchmark table in mint_dark with spark, hist, bullet, heat, and status chips](../gallery/output/terminal/08_mintchip_matrix_table.png)

```python
import mintchip as mc  # pip install "mintfig[chip]"

rows = [
    {"service": "checkout", "loss": [1.84, 1.48, 1.15, 0.88, 0.68, 0.54, 0.46, 0.42],
     "latency": [18, 19, 20, 20, 21, 22, 24, 26, 29, 31], "slo": [0.94, 0.90],
     "load": [12, 22, 46, 82, 95, 76, 38, 18], "checks": [148, 0, 2]},
    {"service": "search", "loss": [1.92, 1.65, 1.38, 1.16, 0.98, 0.84, 0.74, 0.68],
     "latency": [22, 24, 25, 27, 28, 31, 34, 38, 42, 46], "slo": [0.84, 0.90],
     "load": [18, 34, 58, 72, 68, 52, 30, 20], "checks": [142, 4, 4]},
    {"service": "payments", "loss": [1.45, 1.24, 1.05, 0.89, 0.76, 0.64, 0.56, 0.51],
     "latency": [16, 17, 18, 19, 19, 20, 22, 23, 25, 28], "slo": [0.97, 0.90],
     "load": [10, 16, 28, 44, 52, 40, 22, 14], "checks": [150, 0, 0]},
    {"service": "worker", "loss": [2.10, 1.88, 1.66, 1.48, 1.32, 1.18, 1.08, 0.98],
     "latency": [28, 30, 32, 35, 39, 44, 48, 53, 58, 64], "slo": [0.68, 0.90],
     "load": [24, 48, 76, 92, 88, 74, 60, 42], "checks": [132, 14, 4]},
]

tbl = mc.table(
    rows,
    {
        "service": {"chip": "text", "header": "Service"},
        "loss": {"chip": "spark", "header": "Loss"},
        "latency": {"chip": "hist", "header": "Latency (ms)", "bins": 8, "unit": "ms"},
        "slo": {"chip": "bullet", "header": "SLO", "ranges": (0.6, 0.85, 1.0)},
        "load": {"chip": "heat", "header": "Load (%)", "unit": "%"},
        "checks": {"chip": "status", "header": "CI checks"},
    },
    title="Synthetic services · shared-scale dot-matrix micro-graphics (mint_dark)",
    highlight=["checkout"],
    baseline="worker",
)
print(tbl.text(matrix=True, color=True, theme="mint_dark", width=124))
```

```bash
mintchip table gallery/output/terminal/08_mintchip_matrix_table.json --matrix --format ansi \
  --theme mint_dark --width 124 \
  --title 'Synthetic services · shared-scale dot-matrix micro-graphics (mint_dark)' \
  --highlight checkout --baseline worker \
  --col service:text:Service --col loss:spark:Loss \
  --col 'latency:hist:Latency (ms)' --set latency.bins=8 --set latency.unit=ms \
  --col slo:bullet:SLO --set slo.ranges=0.6,0.85,1.0 \
  --col 'load:heat:Load (%)' --set load.unit=% \
  --col 'checks:status:CI checks'
```

Raw ANSI: [`08_mintchip_matrix_table.txt`](../gallery/output/terminal/08_mintchip_matrix_table.txt)

---

## Live Terminal Monitoring (`mintfig watch`)

Point it at your own evolving CSV, TSV, JSON, or JSONL log file (training metrics, benchmark runs, latency logs) and it re-renders cleanly on every update; `--once` renders a single frame:

```bash
mintfig watch train_metrics.csv --matrix --style obsidian --interval 1.0 --width auto
mintfig watch bench.jsonl --matrix --kind auto --takeaway "Checkout p99 live monitor" --once
```
