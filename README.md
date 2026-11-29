# mintfig

[![PyPI](https://img.shields.io/pypi/v/mintfig)](https://pypi.org/project/mintfig/) [![Python](https://img.shields.io/pypi/pyversions/mintfig)](https://pypi.org/project/mintfig/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/blaiszik/mintfig/blob/main/LICENSE)

**Give your coding agent visual taste — and a fact-checker.**

`mintfig` turns Claude Code, Codex, Cursor, Gemini CLI, and Antigravity into a verified visual briefing loop: it audits any Matplotlib or Seaborn figure at reading width (`mint.check`), draws message-first editorial figures built to pass (`mint.explain`), renders **2×4 dot-matrix terminal charts** (`--matrix`) over SSH, and locks exact-millimetre journal plates (`mint.Plate`).

![A 20-second loop on synthetic ablation data: an agent's reply as a paragraph of 32 numbers; the same reply with mintchip sparkline and interval chips and a shared-scale table; the mintfig figure headed by its takeaway, hovered and cited; and the same figure spec in a terminal through mintfig show --matrix](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/opener.gif)

<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/terminal/01_trend_ci_band.png" width="49%" alt="2x4 dot-matrix terminal chart of synthetic training curves with translucent 95% confidence bands and a target line rendered via mintfig show --matrix">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/terminal/06_matrix_confusion_truecolor.png" width="49%" alt="24-bit ANSI true-color row-normalized confusion matrix rendered in the terminal via mintfig show --matrix">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_science/dose_response.png" width="49%" alt="Two-panel dose-response figure on synthetic data, headed BX-204 inhibits the kinase near 10 nM, about 100x below the dose that kills cells">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_science/knockout.png" width="49%" alt="Two-panel cell-migration figure on synthetic data, headed knocking out the gene cuts migration distance by about 40%, and the rescue restores it">
</p>
<p align="center"><sub>Top: 2×4 dot-matrix terminal charts (<code>--matrix</code>) with 24-bit colour. Bottom: editorial <code>mint.explain</code> figures from synthetic example data. <a href="https://github.com/blaiszik/mintfig/blob/main/gallery/README.md">More in the gallery</a>.</sub></p>

[Why `mintfig`?](#why-mintfig) · [Quickstart](#quickstart) · [Audit (`mint.check`)](#mintcheck-audit-a-figure-you-already-have) · [Explain (`mint.explain`)](#mintexplain-build-a-figure-from-data-and-one-sentence) · [For Agents](#for-ai-coding-agents) · [Benchmark](#measured-on-figure-bench-v01) · [Terminal & Publication](#beyond-chat-figures) · **[Live Demo →](https://blaiszik.github.io/mintfig/)** · **[Gallery →](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md)**

---

## Why `mintfig`?

Coding agents now generate most quick-look figures, and they rarely see them at the size a human reads them. Text that looked fine in a 12-inch canvas shrinks to 8 px in a 700 px chat column, bar axes quietly start above zero, error bars never say what they measure, and headlines quote numbers the plot does not support. `mintfig` measures those defects on the rendered figure itself, names a concrete fix for each, and returns a single `ship` verdict before anything is sent.

Adopt it progressively without rewriting your codebase:

1. **Audit (`mint.check`):** Drop a zero-rewrite pixel-legibility and claim audit onto any existing Matplotlib/Seaborn script or Jupyter notebook.
2. **Explain (`mint.explain`):** Build verified 1–4 panel message-first figures from Python, CLI, or MCP across retina PNG, hover-to-cite HTML, interactive MCP Apps (`ui://mintfig/figure`), and `--matrix` terminal output.
3. **Publish (`mint.Plate`):** Lock exact journal millimetre geometry (*Nature*, *Science*, *Cell*, PNAS, NeurIPS), embedded-font PDFs, and CVD/greyscale proof sheets.

`mintfig` pairs natively with its zero-dependency companion [`mintchip`](https://github.com/blaiszik/mintchip). Pick the lightest surface that fits the data:

| What you are reporting | Reach for | Why |
| :--- | :--- | :--- |
| **1–3 bare scalars or routine code** (edits, tests, stack traces) | **Plain prose** | Never plot a single number or clutter routine coding replies. |
| **Inline sparklines, intervals, deltas, or compact terminal/PR tables** | **[`mintchip`](https://github.com/blaiszik/mintchip)** (`mint_chip`) | Word-sized micro-graphics inside Markdown, PRs, and SSH with zero dependencies. |
| **5+ numbers, comparisons, trends, Matplotlib audits, MCP Apps, or journal plates** | **`mintfig`** | Reading-width layout engine, computed `facts`, `mint.check` auditing, `--matrix` charts, and exact-mm plates. |

---

## Quickstart

```bash
pip install "mintfig[chip]"            # mintfig + CLI + MCP server + mintchip companion (or: pip install mintfig)
uvx mintfig demo                       # 15-second zero-install terminal showcase
```

This script draws a typical agent Matplotlib bar chart — 12 inches wide, truncated y-axis, unlabelled error bars — and checks it against a takeaway that gets the gap wrong (it is 8 points, not 12):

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

It prints:

```text
ship: False
bar_baseline_nonzero (blocks ship): Bars start at zero but the value axis runs 0.55–0.88, so bar lengths overstate the differences.
claim_number_mismatch: The claim says '12 points', read as a difference, but no difference in the data matches it at its printed precision; the closest is full model vs no retrieval: 0.82 − 0.74 = 8 points.
text_too_small (blocks ship): 11 text(s) under 11 px as read: 'full model' 8.1 px, 'no retrieval' 8.1 px, 'no fine-tuning' 8.1 px. The 2400 px PNG is shown 700 px wide, so text shrinks to 29% of its saved size.
interval_unlabelled: The figure draws error bars or bands but never says what they are.
axis_unlabelled: Axes 0 has numbers on its y axis but no label saying what they measure.
```

Every issue also carries a `fix_hint`.

---

## Two verbs

### `mint.check`: audit a figure you already have

![A 19-second loop: a Matplotlib bar chart whose title claims 12 points where the data show 8, with a truncated axis and 8 px labels; the real mintfig check output for it; the fixed figure passing; the mint.explain version; and the benchmark results on 100 synthetic tasks](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/mintcheck.gif)

`mint.check(fig, takeaway)` reads plotted values back out of any Matplotlib or Seaborn figure (bars, lines, error bars, scatter, heatmaps, histograms, bands, box plots), measures every text artist at reading width (`"chat"` 700 px, `"narrow"` 450 px, `"slide"` 1280 px), and checks the takeaway's numbers against the data. From the shell, `mintfig check plot.py` and `mintfig check analysis.ipynb` exit `0` to ship, `1` to fix, and `2` on error. Wrap existing Matplotlib code in `with mint.style(width="chat"):` to get chat-readable typography and CVD-safe colours with zero rewrite:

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

### `mint.explain`: build a figure from data and one sentence

`mint.explain(takeaway, *panels)` lays out one to four panels under the conclusion you want the reader to remember. Pick each panel by the question it answers (`mint.compare`, `mint.trend`, `mint.distribution`, and [eleven more](https://github.com/blaiszik/mintfig/blob/main/docs/forms.md)), and `fig.save()` returns a structured summary with `ship` and computed `facts`:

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

**How the claim check works.** Both verbs bind numbers in the takeaway to named items and compare them against the plotted data. Contradicted bound numbers emit a `claim_number_mismatch` warning naming the closest true value (default non-blocking; set `strict_claims=True`, `MINTFIG_STRICT_CLAIMS=1`, or `--strict-claims` to block `ship`). Unmatched numbers report `claim_number_unverified` (not checked, not wrong). On 320 headlines written by a separate model, it flagged 45% of wrong numbers, wrongly flagged 2.5% of true ones (4 of 163), let 5% of wrong numbers pass, and left about half unverified ([method & rates](https://github.com/blaiszik/mintfig/blob/main/docs/claim-check.md)).

---

## For AI coding agents

Each integration works independently; most setups start with the skill or MCP server.

- **Skill:** `mintfig skill --install --global` installs `SKILL.md` and three reference guides for Claude Code, Codex, Gemini CLI, and Cursor (plus the `mintchip` skill when installed). Omit `--global` for project-local install.
- **MCP Server + Interactive App (`ui://mintfig/figure`):** `mintfig mcp --install` wires `uvx --from "mintfig[chip]" mintfig mcp` across Claude Code, Claude Desktop, Cursor, Gemini CLI, and Antigravity (or `claude mcp add mintfig -- uvx --from "mintfig[chip]" mintfig mcp`). Exposes 7 tools (`mint_explain`, `mint_check`, `mint_plot_file`, `mint_card`, `mint_edit`, `mint_diff`, `mint_chip`). *Note: `mint_check` executes the named `.py`/`.ipynb` file in a subprocess with a timeout and your user permissions — it is not a sandbox.*
- **Claude Code Plugin:** `claude plugin install mintfig --marketplace https://github.com/blaiszik/mintfig.git` (or `/plugin marketplace add blaiszik/mintfig` then `/plugin install mintfig@mintfig`), bundling the skill, MCP server, hook, and `/mintfig:check` ([plugin guide](https://github.com/blaiszik/mintfig/blob/main/plugins/claude-code/README.md)).
- **Suggest-only `PostToolUse` Hook:** `mintfig hook --install --global` watches writes/edits of `.py`/`.ipynb` files that import Matplotlib or Seaborn and reminds the agent to run `mintfig check <file>` (runs nothing itself, ignores Bash). Automatic subprocess checking is opt-in via `--auto-run` + `MINTFIG_HOOK_AUTORUN=1`.

Gemini CLI extension and reusable CI PR Action details: **[docs/agents.md](https://github.com/blaiszik/mintfig/blob/main/docs/agents.md)**.

---

## Measured on `figure-bench v0.1`

On `figure-bench v0.1` (100 synthetic tasks, one Claude Sonnet 5.5 run per task and arm), the share of figures free of layout defects on **first submit** was **87%** for `mintfig`, **57%** for Matplotlib + `mint.check` hook, **46%** for prompt-coached Matplotlib, and **31%** for default Matplotlib — all graded by the same five neutral checks (legibility at reading width, no overlaps, not struck by lines, well formed, not clipped).

After check feedback and retries, the two arms that receive feedback reach **100%** (`mintfig`) and **91%** (the hook); coached and default arms get no feedback, so their 54% and 35% final rates are not directly comparable. On the 25 held-out tasks the composite score is 96.1 for `mintfig` against 95.9 for coached Matplotlib, and coached Matplotlib leads on two of the task families. Caveats: tasks are synthetic, one model was tested, runs were measured on `mintfig` 0.3.x, and this project authored both the library and the grader.

![figure-bench v0.1, 100 tasks per arm, Claude Sonnet 5.5: layout-defect-free on first submit 87% mintfig, 57% Matplotlib + mint.check hook, 46% coached Matplotlib, 31% default Matplotlib; after check feedback and retries (mintfig and hook arms only) 100% and 91%](https://raw.githubusercontent.com/blaiszik/mintfig/main/docs/assets/figure_bench/arms_overview.png)

*Green bars: first submit across all four arms (like-for-like). Grey bars: final rates for the two arms with check feedback and retries.*

**[Full report & failure analysis](https://github.com/blaiszik/mintfig/blob/main/docs/figure-bench.md)** · **[Interactive leaderboard →](https://blaiszik.github.io/mintfig/bench/)**

---

## Beyond chat figures

- **Terminal (`--matrix`):** Over SSH, tmux, or text-only agents, `--matrix` (`mode="matrix"`) renders charts as 2×4 dot-matrix cells with 24-bit colour and distinct per-series glyphs when colour is off (auto-disabled in pipes). [Eight terminal examples](https://github.com/blaiszik/mintfig/blob/main/docs/terminal-matrix.md) · [CLI reference](https://github.com/blaiszik/mintfig/blob/main/docs/cli.md).

![A chart drawn in a plain terminal: training curves, one spec as a PNG and as terminal text, a 24-bit colour heatmap, and a scatter switching to --no-color glyphs](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/terminal/matrix_showcase.gif)

- **14 forms & 15 themes:** Zero-based bars, direct labels, and named intervals across compare, trend, change, distribution, histogram, relate, share, matrix, forest, table, card, waterfall, timeline, and flow — paired with 15 CVD/greyscale-verified styles (`style="folio"`, `"obsidian"`, `"prism"`, …) and 11 palettes. [Forms](https://github.com/blaiszik/mintfig/blob/main/docs/forms.md) · [Themes](https://github.com/blaiszik/mintfig/blob/main/docs/themes.md) · [Gallery with code](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md).
- **Publication plates (`mint.Plate`):** `mintfig run plot.py --journal nature --bundle out/` locks exact millimetre column widths for *Nature*, *Science*, *Cell*, PNAS, and NeurIPS, embeds fonts in PDFs, and writes CVD/greyscale proof sheets (`pip install "mintfig[pub]"`). [Publication guide](https://github.com/blaiszik/mintfig/blob/main/docs/publication.md).

![The same three-panel climate figure built for Nature (183 mm) and Science (184 mm) by changing one journal argument](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/nature_vs_science.png)

---

## Limitations, related tools & license

`mintfig` targets Python and Matplotlib (including Seaborn). The claim check compares numbers against plotted data — it does not judge causal or logical reasoning, and roughly half of headline numbers return `claim_number_unverified`. CI runs on Linux and macOS; Windows is untested.

Matplotlib style sheets and SciencePlots change styling; `mintfig` also measures the rendered figure and checks its claim (and `mint.check` audits figures styled either way). Seaborn is a statistical plotting API `mintfig` audits rather than replaces. Plotly targets interactive web charts; `mintfig`'s HTML export is a lean static SVG with hover readouts and click-to-copy citations.

API guarantees follow the [stability policy](https://github.com/blaiszik/mintfig/blob/main/docs/STABILITY_POLICY.md); upgrade notes are in [docs/upgrading.md](https://github.com/blaiszik/mintfig/blob/main/docs/upgrading.md) and [CHANGELOG.md](https://github.com/blaiszik/mintfig/blob/main/CHANGELOG.md). MIT licensed — see [LICENSE](https://github.com/blaiszik/mintfig/blob/main/LICENSE).
