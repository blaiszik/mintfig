# mintfig

[![PyPI](https://img.shields.io/pypi/v/mintfig)](https://pypi.org/project/mintfig/) [![Python](https://img.shields.io/pypi/pyversions/mintfig)](https://pypi.org/project/mintfig/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/blaiszik/mintfig/blob/main/LICENSE)

**Give your coding agent real visual taste — from crisp chat briefings and SSH terminals to publication-ready plates.**

`mintfig` turns Claude Code, Codex, Cursor, Gemini CLI, and Antigravity into an effortless visual partner: it draws headline-first editorial figures (`mint.explain`), renders **2×4 dot-matrix terminal charts** (`--matrix`) over SSH, builds exact-millimetre journal plates and talk slides (`mint.Plate`) without hunting through publisher guidelines, and includes a quick legibility check (`mint.check`) when you already have a Matplotlib script.

![A 20-second loop on synthetic ablation data: an agent's reply as a paragraph of 32 numbers; the same reply with mintchip sparkline and interval chips and a shared-scale table; the mintfig figure headed by its takeaway, hovered and cited; and the same figure spec in a terminal through mintfig show --matrix](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/opener.gif)

<p align="center">
  <a href="https://blaiszik.github.io/mintfig/plates/"><img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/plates/card.jpg" width="100%" alt="A rendered three-dimensional energy surface in orange and purple beside the words: Hand over the finding and the data. Get back a journal plate. Opens the interactive guide to mint.compose"></a>
</p>
<p align="center"><sub>Whole journal figures from one <code>mint.compose</code> call. <a href="https://blaiszik.github.io/mintfig/plates/"><b>Explore seven of them in the interactive guide →</b></a></sub></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/palette_matching/npg_editorial_serif.png" width="100%" alt="Three-panel editorial figure plate (style='folio') on synthetic checkout latency data: log-scale ECDF, deterministic beeswarm raw traces, and a booktabs scorecard table with 95% CI whiskers, p99 bars, and 7-day sparklines">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/terminal/01_trend_ci_band.png" width="82%" alt="2x4 dot-matrix terminal chart of synthetic training curves with translucent 95% confidence bands and a target line rendered via mintfig show --matrix">
</p>
<p align="center"><sub>Top: a three-panel editorial plate from one <code>mint.explain(..., style="folio")</code> call. Bottom: a 2×4 dot-matrix terminal chart (<code>--matrix</code>) with 24-bit colour. <a href="https://github.com/blaiszik/mintfig/blob/main/gallery/README.md">More in the gallery</a>.</sub></p>

[Why `mintfig`?](#why-mintfig) · [Quickstart](#quickstart) · [Explain (`mint.explain`)](#mintexplain-build-a-figure-from-data-and-one-sentence) · [Terminal & Publication](#beyond-chat-figures) · [For Agents](#for-ai-coding-agents) · [Check (`mint.check`)](#mintcheck-sanity-check-a-figure-you-already-have) · **[Journal Plates →](https://blaiszik.github.io/mintfig/plates/)** · **[Live Demo →](https://blaiszik.github.io/mintfig/)** · **[Gallery →](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md)**

---

## Why `mintfig`?

Reading results should feel effortless. Instead of skimming a wall of agent prose or spending an afternoon nudging Matplotlib margins to fit a slide or journal column, `mintfig` delivers clean, publication-grade visuals on the first try — readable at chat width, colour-blind-safe, and ready to drop straight into a team update, meeting deck, or paper.

Pick up as much as you want:

1. **Explain (`mint.explain`):** Turn experiment numbers into crisp 1–4 panel editorial figures from Python, CLI, or MCP — across retina PNG, hover-to-cite HTML, interactive MCP Apps (`ui://mintfig/figure`), and `--matrix` terminal charts.
2. **Compose (`mint.compose`):** Hand over data files and the finding, and get back a finished journal plate: solved layout at the exact column width, one colour per condition, exact P values and intervals, and a drafted legend.
3. **Publish (`mint.Plate`):** Switch straight to exact-millimetre layouts for *Nature*, *Science*, *Cell*, PNAS, or NeurIPS with embedded-font PDFs and CVD/greyscale proof sheets — no publisher spec sheet wrangling required.
4. **Check (`mint.check`):** Already have a Matplotlib or Seaborn script? Run a fast reading-width legibility check and optional `with mint.style(width="chat"):` polish before you share it.

`mintfig` pairs natively with [`mintchip`](https://github.com/blaiszik/mintchip) (inline micro-graphics) and [`mintmatter`](https://github.com/blaiszik/mintmatter) (materials & chemistry figures). Pick the lightest tool that makes your numbers shine:

| What you are reporting | Reach for | Why |
| :--- | :--- | :--- |
| **1–3 bare scalars or routine code** (edits, tests, stack traces) | **Plain prose** | Keep quick updates crisp — no chart needed. |
| **Inline sparklines, intervals, deltas, or compact terminal/PR tables** | **[`mintchip`](https://github.com/blaiszik/mintchip)** (`mint_chip`) | Word-sized micro-graphics inside Markdown, PRs, and SSH with zero dependencies. |
| **Comparisons, trends, distributions, terminal charts, MCP Apps, or journal plates** | **`mintfig`** | Message-first editorial layouts, 15 CVD-safe themes, `--matrix` terminal charts, and exact-mm plates. |
| **Materials & chemistry figures** (CIF, XRD, spectra, electrochemistry, microscopy) | **[`mintmatter`](https://github.com/blaiszik/mintmatter)** | 56 domain panel kinds, built-in scientific file readers, journal presets, and 16:9 talk slides. |

---

## Quickstart

```bash
pip install "mintfig[chip]"            # mintfig + CLI + MCP server + mintchip companion (or: pip install mintfig)
uvx mintfig demo                       # 15-second zero-install terminal showcase
```

### `mint.explain`: build a figure from data and one sentence

`mint.explain(takeaway, *panels)` lays out one to four panels under the conclusion you want the reader to remember — with direct labels, clean spacing, colour-blind-safe themes, and computed `facts` ready to quote. Pick each panel by the question it answers (`mint.compare`, `mint.trend`, `mint.distribution`, and [eleven more](https://github.com/blaiszik/mintfig/blob/main/docs/forms.md)):

```python
import mintfig as mint

fig = mint.explain(
    "High-dose therapy cuts HbA1c by 1.4 points, 1.6 points below placebo",
    mint.compare(
        {"High dose": -1.4, "Standard dose": -0.7, "Low dose": -0.3,
         "Diet only": -0.1, "Placebo": 0.2},
        error={"High dose": (-1.7, -1.1), "Standard dose": (-1.0, -0.4),
               "Low dose": (-0.6, 0.0), "Diet only": (-0.4, 0.2), "Placebo": (-0.1, 0.5)},
        error_label="95% CI",
        n={"High dose": 62, "Standard dose": 60, "Low dose": 58, "Diet only": 55, "Placebo": 61},
        reference=(0, "no change"), baseline="Placebo", highlight="High dose",
        sort="asc", label="Change in HbA1c at 24 weeks", unit="%", fmt="+.1f",
        title="Both active doses stay well below zero",
    ),
    source="synthetic example data",
)
summary = fig.save("hba1c.png")
print(summary["ship"])                  # True
print(summary["panels"][0]["facts"][1])  # lowest: High dose −1.4% (n=62)
```

![mint.compare dot-and-whisker chart of HbA1c change by dose with 95% CIs, sample sizes, a placebo baseline and a no-change reference line](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_forms/compare_intervals.png)

---

## Beyond chat figures

- **Terminal (`--matrix`):** Working over SSH, tmux, or a text-only agent? `--matrix` (`mode="matrix"`) brings your charts straight to the terminal as crisp 2×4 dot-matrix cells with 24-bit colour (and distinct per-series glyphs when colour is off). [Eight terminal examples](https://github.com/blaiszik/mintfig/blob/main/docs/terminal-matrix.md) · [CLI reference](https://github.com/blaiszik/mintfig/blob/main/docs/cli.md).

![A chart drawn in a plain terminal: training curves, one spec as a PNG and as terminal text, a 24-bit colour heatmap, and a scatter switching to --no-color glyphs](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/terminal/matrix_showcase.gif)

- **14 forms & 19 themes:** Zero-based bars, direct labels, and named intervals across compare, trend, change, distribution, histogram, relate, share, matrix, forest, table, card, waterfall, timeline, and flow — paired with 19 CVD/greyscale-verified styles (`style="folio"`, `"obsidian"`, `"prism"`, `"ink_paper"`, `"starlight"`, …) and 11 palettes. [Forms](https://github.com/blaiszik/mintfig/blob/main/docs/forms.md) · [Themes](https://github.com/blaiszik/mintfig/blob/main/docs/themes.md) · [Gallery with code](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md).
- **Iconic posters (`mint.poster` + `mint.iconic`):** Stripes, starfield, strata, relay, coil and mechanism forms for dense real data, with the headline checked against the plotted rows. [Ten worked posters](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md#iconic-posters-on-real-data).
- **Animated & movie figures:** Rasterize progressive `mintfig` frames (or pair live charts with 360° rotating 3D molecules and crystals via [`mintmatter`](https://github.com/blaiszik/mintmatter)) into flicker-free 24-bit `.webp`, locked-global-palette `.gif`, `.apng`, interactive `.html`, or `.mp4` movies (`mm.animate_structure` / `mm.save_animation`). [Movie recipes](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/references/recipes.md#animated-and-movie-figures).
- **Whole journal plates (`mint.compose`):** `mintfig compose --blueprint omics --into fig1/` writes a finished plate with its data files; overwrite the data and run it again. Sixteen forms (raincloud groups, Kaplan–Meier, volcano, clustered heatmaps, micrographs with a scale bar and zoom, 3-D energy surfaces, pictogram schematics and more), five colour looks, and any `mintmatter` panel. [See them live](https://blaiszik.github.io/mintfig/plates/) · [Guide](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/references/compose.md).

  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/compose/materials.png" width="49%" alt="Science-width plate on synthetic data: a rendered 3-D energy surface with a reaction path, a parity plot, stacked spectra, a topography map with a zoomed inset, and a forest plot"> <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/compose/clinical.png" width="49%" alt="Nature-width plate on synthetic data: Kaplan–Meier curves with numbers at risk, a subgroup forest plot, a biomarker time course, best response, and adverse events">
- **Publication plates (`mint.Plate`):** Skip the publisher formatting guide — `mintfig run plot.py --journal nature --bundle out/` locks exact millimetre column widths for *Nature*, *Science*, *Cell*, PNAS, and NeurIPS, embeds fonts in PDFs, and writes CVD/greyscale proof sheets (`pip install "mintfig[pub]"`). [Publication guide](https://github.com/blaiszik/mintfig/blob/main/docs/publication.md).

![The same three-panel figure built for Nature (183 mm) and Science (184 mm) by changing one journal argument](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/nature_vs_science.png)

---

## For AI coding agents

Each integration works on its own; most people start with the skill or MCP server so their agent replies with clean visuals automatically.

- **Skill:** `mintfig skill --install --global` installs `SKILL.md` and three reference guides for Claude Code, Codex, Gemini CLI, and Cursor (plus the `mintchip` skill when installed). Omit `--global` for project-local install.
- **MCP Server + Interactive App (`ui://mintfig/figure`):** `mintfig mcp --install` wires `uvx --from "mintfig[chip]" mintfig mcp` across Claude Code, Claude Desktop, Cursor, Gemini CLI, and Antigravity (or `claude mcp add mintfig -- uvx --from "mintfig[chip]" mintfig mcp`). Exposes 11 tools, among them `mint_explain`, `mint_compose`, `mint_check`, `mint_plot_file`, `mint_card`, `mint_edit`, `mint_diff` and `mint_chip`. *Note: `mint_check` executes the named `.py`/`.ipynb` file in a subprocess with a timeout and your user permissions — it is not a sandbox.*
- **Claude Code Plugin:** `claude plugin install mintfig --marketplace https://github.com/blaiszik/mintfig.git` (or `/plugin marketplace add blaiszik/mintfig` then `/plugin install mintfig@mintfig`), bundling the skill, MCP server, hook, and `/mintfig:check` ([plugin guide](https://github.com/blaiszik/mintfig/blob/main/plugins/claude-code/README.md)).
- **Suggest-only `PostToolUse` Hook:** `mintfig hook --install --global` watches writes/edits of `.py`/`.ipynb` files that import Matplotlib or Seaborn and reminds the agent to run `mintfig check <file>` (runs nothing itself, ignores Bash). Automatic subprocess checking is opt-in via `--auto-run` + `MINTFIG_HOOK_AUTORUN=1`.

Gemini CLI extension and reusable CI PR Action details: **[docs/agents.md](https://github.com/blaiszik/mintfig/blob/main/docs/agents.md)**.

---

## `mint.check`: sanity-check a figure you already have

Already have a Matplotlib or Seaborn script? Wrap it in `with mint.style(width="chat"):` for instant readable typography and colour-blind-safe palettes, and optionally run `mint.check(fig, takeaway)` (or `mintfig check plot.py` / `analysis.ipynb`) to catch tiny labels, truncated bar baselines, unlabelled axes, or obvious number slips before sharing:

```python
import matplotlib.pyplot as plt
import mintfig as mint

fig, ax = plt.subplots(figsize=(12, 4.8))
ax.bar(["full model", "no retrieval", "no fine-tuning"], [0.82, 0.74, 0.69], yerr=0.03)
ax.set_ylim(0.55, 0.88)
ax.set_title("Ablation results")

report = mint.check(fig, "Full model beats no retrieval by 12 points of accuracy")
print("ship:", report["ship"])
for issue in report["issues"]:
    blocks = " (blocks ship)" if issue["blocks_ship"] else ""
    print(f"{issue['rule']}{blocks}: {issue['message']}")
```

```text
ship: False
bar_baseline_nonzero (blocks ship): Bars start at zero but the value axis runs 0.55–0.88, so bar lengths overstate the differences.
claim_number_mismatch: The claim says '12 points', read as a difference, but no difference in the data matches it at its printed precision; the closest is full model vs no retrieval: 0.82 − 0.74 = 8 points.
text_too_small (blocks ship): 11 text(s) under 11 px as read: 'full model' 8.1 px, 'no retrieval' 8.1 px, 'no fine-tuning' 8.1 px. The 2400 px PNG is shown 700 px wide, so text shrinks to 29% of its saved size.
interval_unlabelled: The figure draws error bars or bands but never says what they are.
axis_unlabelled: Axes 0 has numbers on its y axis but no label saying what they measure.
```

With `mint.style(width="chat")` and the labels filled in:

```python
import matplotlib.pyplot as plt
import mintfig as mint

with mint.style(width="chat"):  # chat-readable text sizes, colour-blind-safe colours
    fig, ax = plt.subplots()
    ax.bar(["full model", "no retrieval", "no fine-tuning"], [0.82, 0.74, 0.69], yerr=0.03)
    ax.set_ylabel("Test accuracy (95% CI, 5 seeds)")
    ax.set_title("Full model beats no retrieval by 8 points of accuracy")

report = mint.check(fig, "Full model beats no retrieval by 8 points of accuracy")
print(report["ship"])  # True
```

![The figure this snippet draws: three bars from a zero baseline with error bars, the y axis labelled Test accuracy (95% CI, 5 seeds), titled Full model beats no retrieval by 8 points of accuracy](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/check_fixed.png)

![A 19-second loop: a Matplotlib bar chart whose title claims 12 points where the data show 8, with a truncated axis and 8 px labels; the real mintfig check output for it; the fixed figure passing; the mint.explain version; and the benchmark results on 98 synthetic tasks](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/mintcheck.gif)

*Note on claim checking:* Headline number checking is a best-effort helper — it catches clear mismatches against plotted data (emitting `claim_number_mismatch`; opt-in blocking via `strict_claims=True` or `--strict-claims`) and marks anything it cannot bind as `claim_number_unverified` ([method & rates](https://github.com/blaiszik/mintfig/blob/main/docs/claim-check.md)).

---

## Measured on `figure-bench v0.1`

On `figure-bench v0.1` (98 synthetic tasks, one Claude Sonnet 5.5 run per task and arm), the share of figures free of layout defects on **first submit** was **87%** for `mintfig`, **57%** for Matplotlib + `mint.check` hook, **47%** for prompt-coached Matplotlib, and **31%** for default Matplotlib — all graded by the same five neutral checks (legibility at reading width, no overlaps, not struck by lines, well formed, not clipped).

After check feedback and retries, the two arms that receive feedback reach **100%** (`mintfig`) and **91%** (the hook); coached and default arms get no feedback, so their 55% and 35% final rates are not directly comparable. On the 25 held-out tasks the composite score is 96.1 for `mintfig` against 95.9 for coached Matplotlib, and coached Matplotlib leads on two of the task families. Caveats: tasks are synthetic, one model was tested, runs were measured on `mintfig` 0.3.x, and this project authored both the library and the grader.

![figure-bench v0.1, 98 tasks per arm, Claude Sonnet 5.5: layout-defect-free on first submit 87% mintfig, 57% Matplotlib + mint.check hook, 47% coached Matplotlib, 31% default Matplotlib; after check feedback and retries (mintfig and hook arms only) 100% and 91%](https://raw.githubusercontent.com/blaiszik/mintfig/main/docs/assets/figure_bench/arms_overview.png)

*Green bars: first submit across all four arms (like-for-like). Grey bars: final rates for the two arms with check feedback and retries.*

**[Full report & failure analysis](https://github.com/blaiszik/mintfig/blob/main/docs/figure-bench.md)** · **[Interactive leaderboard →](https://blaiszik.github.io/mintfig/bench/)**

---

## Limitations, related tools & license

`mintfig` targets Python and Matplotlib (including Seaborn). The claim check compares numbers against plotted data — it is a helpful nudge rather than a proof, and roughly half of free-form headline numbers return `claim_number_unverified`. CI runs on Linux and macOS; Windows is untested.

Matplotlib style sheets and SciencePlots change styling; `mintfig` adds layout-aware sizing, direct labelling, terminal output, and optional figure checks. Seaborn is a statistical plotting API `mintfig` pairs with rather than replaces. Plotly targets interactive web apps; `mintfig`'s HTML export is a lean static SVG with hover readouts and click-to-copy citations.

API guarantees follow the [stability policy](https://github.com/blaiszik/mintfig/blob/main/docs/STABILITY_POLICY.md); upgrade notes are in [docs/upgrading.md](https://github.com/blaiszik/mintfig/blob/main/docs/upgrading.md) and [CHANGELOG.md](https://github.com/blaiszik/mintfig/blob/main/CHANGELOG.md). MIT licensed — see [LICENSE](https://github.com/blaiszik/mintfig/blob/main/LICENSE).
