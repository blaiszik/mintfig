# mintfig

[![PyPI](https://img.shields.io/pypi/v/mintfig)](https://pypi.org/project/mintfig/) [![Python](https://img.shields.io/pypi/pyversions/mintfig)](https://pypi.org/project/mintfig/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/blaiszik/mintfig/blob/main/LICENSE)

mintfig is a Python library that checks a Matplotlib figure before anyone reads it, and draws figures built to pass that check.

![A 20-second loop on synthetic ablation data: an agent's reply as a paragraph of 32 numbers; the same reply with mintchip sparkline and interval chips and a shared-scale table; the mintfig figure headed by its takeaway, hovered and cited; and the same figure spec in a terminal through mintfig show --matrix](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/opener.gif)

<p align="center">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_workflows/01_ablation_waterfall.png" width="49%" alt="mint.waterfall bridge on a synthetic ablation suite, from a 69.0% base model to an 81.2% shipped candidate, headed retrieval adds +8.2 points while int4 quantization costs only 1.5 points">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_science/descriptor_correlations.png" width="49%" alt="Correlation matrix of five material descriptors on synthetic data, headed density and volume per atom carry the same information (r = −0.81)">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_science/dose_response.png" width="49%" alt="Two-panel dose-response figure on synthetic data, headed BX-204 inhibits the kinase near 10 nM, about 100x below the dose that kills cells">
  <img src="https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_science/knockout.png" width="49%" alt="Two-panel cell-migration figure on synthetic data, headed knocking out the gene cuts migration distance by about 40%, and the rescue restores it">
</p>
<p align="center"><sub>Each drawn by one <code>mint.explain</code> call from synthetic example data. <a href="https://github.com/blaiszik/mintfig/blob/main/gallery/README.md">More in the gallery</a>.</sub></p>

Coding agents now make most quick-look figures, and they rarely see them at the size a reader does. Text that looked fine in a 12-inch figure is 8 pixels tall in a 700-pixel chat column, bar axes start above zero, error bars never say what they are, and headlines quote numbers the plot does not contain. mintfig measures these defects on the figure itself, names a fix for each, and returns a single `ship` verdict an agent can act on before it sends the figure.

[Live demo](https://blaiszik.github.io/mintfig/) · [Gallery](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md) · [How the claim check works](https://github.com/blaiszik/mintfig/blob/main/docs/claim-check.md) · [Benchmark](https://github.com/blaiszik/mintfig/blob/main/docs/figure-bench.md) · [Changelog](https://github.com/blaiszik/mintfig/blob/main/CHANGELOG.md)

## The same data, before and after

![Default Matplotlib render of a five-variant ablation: two panels, small rotated labels, bar axis starting at 0.55, unlabelled error bars](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/matplotlib_default.png)

Default Matplotlib, as an agent typically writes it. `mint.check` says `ship: false`: shown 700 px wide, the text is 8.1 px tall and two tick labels overlap; the bar axis starts at 0.55, so the bars exaggerate the differences; and the error bars never say what they are.

![mintfig render of the same ablation, headed by the takeaway: Removing retrieval costs 8 points of accuracy; removing fine-tuning costs 13](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/mintfig_reply.png)

The same synthetic five-seed ablation drawn with `mint.explain`. The headline states the result, the intervals are named, text is readable at chat width, and the summary says `ship: true`.

## Quickstart

```bash
pip install mintfig
```

This script draws a three-bar version of the default figure above and checks it against a takeaway that names two of the bars and gets their gap wrong (it is 8 points, not 12):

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

Every issue also carries a `fix_hint`. To try the terminal showcase without installing anything, run `uvx mintfig demo`.

## Two verbs

### `mint.check`: audit a figure you already have

![A 19-second loop: a Matplotlib bar chart whose title claims 12 points where the data show 8, with a truncated axis and 8 px labels; the real mintfig check output for it; the fixed figure passing; the mint.explain version; and the benchmark results on 100 synthetic tasks](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/readme_comparison/mintcheck.gif)

`mint.check(fig, takeaway)` reads the plotted values back out of a Matplotlib or seaborn figure (bars, lines, error bars, scatter, heatmaps, histograms, bands, box plots), measures every text at the width it will be read (`width="chat"` is 700 px, `"narrow"` 450 px, `"slide"` 1280 px), and checks the takeaway's numbers against the data. With no takeaway it checks the figure's title. The same audit runs from the shell as `mintfig check plot.py` or `mintfig check analysis.ipynb`, which exit 0 when the figure can ship, 1 when it needs fixes, and 2 on an error such as an unsupported file. Fixing the quickstart figure means readable sizes, an axis from zero, named intervals and the right number:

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

*The figure that snippet draws: still plain Matplotlib, now readable at chat width. [More examples in the gallery](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md).*

### `mint.explain`: build a figure from data and one sentence

`mint.explain(takeaway, *panels)` lays out one to four panels under the sentence you want the reader to take away. You pick each panel by the question it answers (`mint.compare` for sizes, `mint.trend` for change over time, `mint.distribution` for spread, and [eleven more](https://github.com/blaiszik/mintfig/blob/main/docs/forms.md)), and `fig.save()` returns a summary with the `ship` verdict and the computed facts for each panel.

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

**What the claim check does.** Both verbs look for numbers in the takeaway that are tied to named items, such as "full model beats no retrieval by 12 points", and compare them with the same quantity in the plotted data. When the data has that quantity and the number differs, the report gives a `claim_number_mismatch` warning with the closest true value and a fix hint; hedged numbers ("about 5×") are judged the same way with a looser tolerance. By default the warning does not block `ship`; `strict_claims=True` (or `MINTFIG_STRICT_CLAIMS=1`, or `--strict-claims` on the CLI) makes it block. Any other number, such as an overall accuracy the figure does not plot, is reported as `claim_number_unverified`, which means not checked rather than wrong. On 320 headlines written by a different model, the checker flagged 45% of the wrong numbers, wrongly flagged 2.5% of the true ones (4 of 163), let 5% of the wrong numbers pass, and left about half of all numbers unverified ([method and results](https://github.com/blaiszik/mintfig/blob/main/docs/claim-check.md)).

## Agent setup

Each of these is independent; most people start with the skill.

- **Skill.** `mintfig skill --install --global` copies `SKILL.md` and three reference files into the skill folder of each agent it finds in your home directory (`~/.claude/skills/mintfig/`, `~/.codex/skills/mintfig/`, `~/.gemini/skills/mintfig/`, and the Cursor rule `~/.cursor/rules/mintfig.mdc`), plus the [mintchip](https://github.com/blaiszik/mintchip) skill if mintchip is installed. Without `--global` it writes into the current project.
- **MCP server.** `mintfig mcp --install` adds a `mintfig` entry under `mcpServers` in the config files of Claude Code (`~/.claude.json`), Claude Desktop, Cursor, Gemini CLI and Antigravity, creating any that are missing (`--dry-run` shows the plan, `--target` narrows it). For Claude Code alone: `claude mcp add mintfig -- uvx --from "mintfig[chip]" mintfig mcp`. Of its seven tools, `mint_check` runs the script or notebook you name and audits its figures. It executes that file's code in a subprocess with a timeout and closed stdin, with your user's permissions; it is not a sandbox.
- **Claude Code plugin.** `claude plugin install mintfig --marketplace https://github.com/blaiszik/mintfig.git`, or inside Claude Code `/plugin marketplace add blaiszik/mintfig` then `/plugin install mintfig@mintfig`. It bundles the skill, the MCP server, the hook and a `/mintfig:check` command; Claude Code stores the files ([plugin guide](https://github.com/blaiszik/mintfig/blob/main/plugins/claude-code/README.md)).
- **Hook.** `mintfig hook --install --global` adds a `PostToolUse` entry to `~/.claude/settings.json` (plus `~/.cursor/hooks.json` and `~/.codex/hooks.json` when Cursor or Codex is installed). After a Write, Edit, MultiEdit or NotebookEdit of a `.py` or `.ipynb` file that imports Matplotlib or seaborn, it runs nothing: it tells the agent to run `mintfig check <file>` before sharing, so the run goes through the agent's normal permission prompt. Other files and Bash commands get no response. Automatic checking is opt-in: install with `--auto-run` and set `MINTFIG_HOOK_AUTORUN=1`. It then executes the edited file's code with your permissions, in a subprocess with a timeout; a filter only skips obvious non-plot scripts (other imports, file writers, dynamic code) and is not a sandbox.

More detail, including the Gemini CLI extension and the CI pull-request action: [docs/agents.md](https://github.com/blaiszik/mintfig/blob/main/docs/agents.md).

## Evidence

On figure-bench v0.1 (100 synthetic tasks, one Claude Sonnet 5.5 run per task and arm), the share of figures free of text-layout defects on the first submit was 87% for mintfig, 57% for Matplotlib + `mint.check` hook, 46% for prompt-coached Matplotlib and 31% for default Matplotlib. Every arm was graded by the same five checks: text legible at reading width, no overlaps, not struck by lines, well formed, not clipped.

After check feedback and retries, the two arms that see feedback reach 100% (mintfig) and 91% (the hook). The coached and default arms get no feedback, so their 54% and 35% final rates are not comparable with those. On the 25 held-out tasks the composite score is 96.1 for mintfig against 95.9 for coached Matplotlib, and coached Matplotlib leads on two of the task families. The tasks are synthetic, one model was tested, the numbers were measured on mintfig 0.3.x, and this project wrote both the library and the grader.

![figure-bench v0.1, 100 tasks per arm, Claude Sonnet 5.5: layout-defect-free on first submit 87% mintfig, 57% Matplotlib + mint.check hook, 46% coached Matplotlib, 31% default Matplotlib; after check feedback and retries (mintfig and hook arms only) 100% and 91%](https://raw.githubusercontent.com/blaiszik/mintfig/main/docs/assets/figure_bench/arms_overview.png)

*Green bars: every arm's first submit, graded by the same five layout checks (the like-for-like comparison). Grey bars: final rates for the two arms that see check feedback and may retry.*

[Full report and failure analysis](https://github.com/blaiszik/mintfig/blob/main/docs/figure-bench.md) · [Interactive leaderboard](https://blaiszik.github.io/mintfig/bench/)

## Beyond chat figures

**Terminal.** Over SSH, in tmux or in a text-only agent, `--matrix` (or `mode="matrix"`) draws charts as a 2×4 dot matrix in each character cell, with 24-bit colour and a distinct glyph per series. CLI colour switches off automatically when output is piped. [Eight terminal examples](https://github.com/blaiszik/mintfig/blob/main/docs/terminal-matrix.md) · [CLI reference](https://github.com/blaiszik/mintfig/blob/main/docs/cli.md).

![A chart drawn in a plain terminal: training curves, one spec as a PNG and as terminal text, a 24-bit colour heatmap, and a scatter switching to --no-color glyphs](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/terminal/matrix_showcase.gif)

**Forms.** Fourteen forms, each with zero-based bars, direct labels and named intervals by default: compare, trend, change, distribution, histogram, relate, share, matrix, forest, table, card, waterfall, timeline and flow. [Form guide](https://github.com/blaiszik/mintfig/blob/main/docs/forms.md) · [Gallery with code](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md).

**Themes.** Fifteen surface styles (`style="folio"`, `"obsidian"`, …) and eleven palettes checked for colour-blind and greyscale separation; set a repository default with `MINTFIG_STYLE` or `[tool.mintfig]` in `pyproject.toml`. [Themes and palettes](https://github.com/blaiszik/mintfig/blob/main/docs/themes.md).

**Publication.** `mint.Plate` and `mintfig run plot.py --journal nature --bundle out/` lock figures to journal column widths in millimetres for *Nature*, *Science*, *Cell*, PNAS and NeurIPS, embed fonts in the PDF, and write colour-blind and greyscale proof sheets. Needs `pip install "mintfig[pub]"`. [Publication guide](https://github.com/blaiszik/mintfig/blob/main/docs/publication.md).

![The same three-panel climate figure built for Nature (183 mm) and Science (184 mm) by changing one journal argument](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/nature_vs_science.png)

## Limitations and related tools

mintfig works on Python and Matplotlib only (seaborn included, since it draws with Matplotlib). The claim check compares numbers with plotted data; it does not judge whether the reasoning in the sentence is sound, so a correct number in a misleading sentence passes. About half of headline numbers come back unverified rather than checked, and "unverified" means a number was not checked, not that it is right. CI runs on Linux and macOS; Windows is untested.

Matplotlib style sheets and SciencePlots change how a figure looks; mintfig also measures the rendered result and checks its claim, and `mint.check` works on figures styled either way. seaborn is a statistical plotting API that mintfig can audit but does not replace. Plotly makes interactive web charts, which mintfig does not check; mintfig's HTML output is a static SVG with hover values.

[mintchip](https://github.com/blaiszik/mintchip) is the zero-dependency companion for word-sized charts inside text, such as sparklines in a Markdown reply or a PR comment (`pip install "mintfig[chip]"`).

The API, exit codes and JSON fields follow the [stability policy](https://github.com/blaiszik/mintfig/blob/main/docs/STABILITY_POLICY.md); upgrade notes are in [docs/upgrading.md](https://github.com/blaiszik/mintfig/blob/main/docs/upgrading.md). MIT licensed; see [LICENSE](https://github.com/blaiszik/mintfig/blob/main/LICENSE).
