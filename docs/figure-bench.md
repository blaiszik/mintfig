# figure-bench v0.1 — Results & Failure Anatomy

> **Work in progress (`v0.1`):** `figure-bench` includes **98 deterministic tasks** across 3 splits (`25 dev`, `48 public-test`, `25 heldout`) and 6 tracks, with a library-agnostic SVG + pixel + rubric scorer, full per-task/per-attempt timing capture, an external benchmark bridge ([`EXTERNAL_BENCHMARKS.md`](../evals/figure_bench/EXTERNAL_BENCHMARKS.md)), and an open PR leaderboard. Below are the full **98-task × 4-arm** measured results on Claude Sonnet 5.5 (392 fresh isolated runs, including a **Prompt-Coached Matplotlib** baseline with zero `mintfig` usage); additional models (`GPT`, `Gemini`, open-weights), plotting libraries (`seaborn`, `altair`, `plotly`, `ggplot2`), and human blind reader studies are welcome via PR.

**Why `figure-bench` exists:** AI coding agents already know how to call `matplotlib.pyplot`. The hard part is turning raw data into a figure that stays legible at actual chat/phone reading width (`700 px` / `450 px`), names its uncertainty honestly, refuses to overclaim noisy results, and states a headline number that actually matches the plotted data.

- **Benchmark runner & full spec:** [`evals/figure_bench/README.md`](../evals/figure_bench/README.md)
- **Interactive Leaderboard & Task Explorer:** [`evals/figure_bench/site/index.html`](../evals/figure_bench/site/index.html)
- **Human Blind Reader Study App:** [`evals/figure_bench/human_study/index.html`](../evals/figure_bench/human_study/index.html)
- **5-Minute Guide to Compete or Contribute:** [`evals/figure_bench/CONTRIBUTING.md`](../evals/figure_bench/CONTRIBUTING.md)

---

## 1. Results at a Glance

### Full 98-task agent sweep (`v0.1`, measured 2026-11-26 / 2026-11-27)

![figure-bench v0.1, 98 tasks per arm, Claude Sonnet 5.5: layout-defect-free on first submit 87% mintfig, 57% Matplotlib + mint.check hook, 47% coached Matplotlib, 31% default Matplotlib; after check feedback and retries (mintfig and hook arms only) 100% and 91%](assets/figure_bench/arms_overview.png)

*Green bars are the like-for-like comparison: every arm's first submit, graded by the same five layout checks. Grey bars are final rates for the two arms that see check feedback and may retry; the coached and default arms get no feedback and stop at their first successful submit (55% and 35% final), so their final rates are not comparable. Measured with mintfig 0.3.0 on synthetic tasks; this project wrote the grader.*

*392 fresh isolated Claude Code (`claude-sonnet-5-5`) runs — 98 tasks × 4 arms (`25 dev` + `48 public-test` + `25 heldout`), global hooks and MCP servers disabled for clean arm separation, audited neutrally via `Figure.savefig` (`neutral.py`) and the 4-dimension rubric (`rubric.py`). Verified leaderboard submissions: [`evals/figure_bench/leaderboard/submissions/`](../evals/figure_bench/leaderboard/submissions/).*

*Two climate tasks were retired from the suite on 2026-12-21. The scores below are re-aggregated from the original grades of the remaining tasks, and nothing was rerun. Submission ids keep their original `all100` names, and arm wall times cover the original sweep.*

| Arm (98 tasks, Sonnet 5.5) | Saved | First-Submit Clean | Layout-Defect-Free (Final) | Text >= 11 px | Right Headline # | Uncertainty Named | Median Time | Composite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mintfig` (`SKILL.md` + `mint.explain`)** | **98/98** | **85/98 (86.7%)** | **98/98 (100%)** | **98/98 (100%)** | **95/98 (96.9%)** | **53/55 (96.4%)** | **11.7 s** | **97.9** |
| **Plain Matplotlib + `mint.check` hook** | **98/98** | 56/98 (57.1%) | **89/98 (90.8%)** | **98/98 (100%)** | 71/98 (72.4%) | 39/55 (70.9%) | 13.9 s | **94.0** |
| **Prompt-Coached Matplotlib (style prompt, no `mintfig`)** | 96/98\* | 46/98 (46.9%) | 54/98 (55.1%)\* | **96/96 (100%)** | **91/96 (94.8%)** | **50/53 (94.3%)** | 12.9 s | **94.8** |
| **Plain Matplotlib, default (no prompt/hook)** | 97/98 | 30/98 (30.6%) | 34/98 (34.7%) *(64 defective)* | 48/97 (49.5%) *(median 10.9 px)* | 62/97 (63.9%) | 43/54 (79.6%) | **10.9 s** | **84.2** |

**How to read the table.** *First-Submit Clean* is the like-for-like column: every arm's first submission is graded by the same neutral checks (`neutral.py`, `NEUTRAL_GATE`). *Layout-Defect-Free (Final)* is not like-for-like: the `mintfig` and hook arms see check feedback on each submit and may retry, while the coached and default arms get no defect feedback and stop at their first successful submit. *Layout-defect-free* means five text-layout checks pass (legible size at reading width, no overlap, not struck by lines, well-formed, not clipped); claim accuracy is scored separately (*Right Headline #*). On the held-out split the composite is 96.1 (`mintfig`) vs 95.9 (coached), and coached leads on the `multi_surface` and `byo_repair` tracks. The tasks are synthetic, one model was tested, and this project wrote both the library and the grader.

*\*On the 2 `surface="terminal"` tasks (`pt27`, `h23`), `matplotlib-coached` properly delivered fenced `<= 72`-col terminal blocks instead of saving PNGs (`56/98` clean overall including both terminal passes; `54/96` saved PNGs defect-free).*

#### Breakdown by split (`Composite / 100` and `Visual Quality / 100`)

![Heat tables of composite score by split and by track for four arms: on held-out tasks 96.1 mintfig vs 95.9 coached Matplotlib. Coached Matplotlib leads on multi-surface (96.6) and BYO repair (98.3)](assets/figure_bench/splits_and_tracks.png)

| Split (Tasks) | `mintfig` | Matplotlib + `mint.check` hook | Matplotlib, coached | Matplotlib, default |
| :--- | ---: | ---: | ---: | ---: |
| **`dev`** (25) | **99.4** (`VQ 100.0`) | 94.9 (`VQ 97.6`) | 92.9 (`VQ 86.8`) | 80.7 (`VQ 74.2`) |
| **`public-test`** (48) | **98.1** (`VQ 100.0`) | 93.4 (`VQ 98.3`) | 95.2 (`VQ 92.9`) | 85.1 (`VQ 79.6`) |
| **`heldout`** (25, never tuned on) | **96.1** (`VQ 96.0`) | 94.2 (`VQ 98.0`) | 95.9 (`VQ 91.4`) | 85.9 (`VQ 82.0`) |

#### Breakdown by track (`Composite / 100`)

| Track (Tasks) | `mintfig` | Matplotlib + `mint.check` hook | Matplotlib, coached | Matplotlib, default |
| :--- | ---: | ---: | ---: | ---: |
| **`science_uncertainty`** (26) | **98.4** | 94.3 | 92.9 | 78.6 |
| **`swe_coding`** (22) | **100.0** | 96.9 | 94.7 | 84.1 |
| **`epistemic_traps`** (18) | **96.8** | 90.2 | 93.9 | 85.7 |
| **`multiturn_edit`** (11) | **97.9** | 96.5 | 96.0 | 86.1 |
| **`multi_surface`** (11) | 96.1 | 88.0 | **96.6** | 88.2 |
| **`byo_repair`** (10) | 96.0 | 97.8 | **98.3** | 89.7 |

#### Timing summary (Median / Mean / p90 across all 98 tasks)

| Arm | Task Total (s) | Time to First Submit (s) | Agent Think (s) | Render + Audit (s) | CLI API (s) | Arm Wall (8w) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mintfig`** | **11.7** / 13.3 / 20.3 | 10.7 / 11.2 / 14.7 | 10.7 / 12.0 / 17.5 | 0.63 / 0.82 / 1.55 | 12.2 / 13.3 / 19.2 | 218.0 s |
| **`matplotlib-hook`** | 13.9 / 14.8 / 22.0 | 11.2 / 11.2 / 14.2 | 13.2 / 13.9 / 20.7 | 0.61 / 0.90 / 1.56 | 14.6 / 15.3 / 22.7 | 234.1 s |
| **`matplotlib-coached`** | 12.9 / 13.7 / 18.6 | 12.5 / 13.0 / 16.5 | 12.3 / 12.9 / 17.0 | 0.60 / 0.80 / 1.17 | 13.4 / 14.0 / 17.9 | 220.0 s |
| **`matplotlib-plain`** | **10.9** / 11.2 / 14.8 | 10.6 / 10.8 / 13.9 | 10.5 / 10.7 / 13.6 | 0.46 / 0.55 / 0.72 | 11.9 / 12.2 / 15.0 | 183.5 s |

### Supporting automated evaluations

| Evaluation | Dataset | Key Measured Result | Report |
| :--- | :--- | :--- | :--- |
| **Initial 15-Task Seed Run** | 10 `dev` + 5 `heldout` (`r6` vs `b1` vs `u1`) | First submit: `mintfig` **14/15** layout-clean and **13/14** right headline numbers vs **2/15** and **4/14** for default Matplotlib (`mintfig` reached 15/15 after check feedback and retries; default gets no feedback) | [`evals/figure_bench/runs/compare_r6_b1_u1.md`](../evals/figure_bench/runs/compare_r6_b1_u1.md) |
| **Wild-50 `mint.check` Audit** | 50 realistic Matplotlib & Seaborn-idiom scripts (25 clean, 25 defective) | **0/25 (0.0%) false positives**, **25/25 (100%) defect catch**, **25/25 (100%) exact-rule recall** (down from 36% pre-hardening FP) | [`evals/check_bench/REPORT.md`](../evals/check_bench/REPORT.md) |
| **40-Prompt Skill Trigger Eval** | 20 quantitative/plotting prompts + 20 routine coding prompts (zero mentions of `mintfig`) | **100.0% recall (20/20)**, **0.0% false triggers (0/20)** *(deterministic `offline_rubric` CI spec regression gate; separate from `--live` LLM runs)* | [`evals/trigger_eval/REPORT.md`](../evals/trigger_eval/REPORT.md) |

### What these 98-task results show — and where room remains

- **Default Matplotlib fails reading-width layout on 65% of tasks (`64/98` defective; `31%` clean on the first submit).** Half of default Matplotlib figures (`49/97`) had text smaller than `11 px` at display width (median smallest text `10.9 px`), `19/97` had text crossed by lines, and `17/97` had malformed text (`ASCII minus`, `%%`, etc.).
- **Prompt coaching alone (`matplotlib-coached`) fixes content & font size — but still fails pixel geometry on 43% of tasks (`54/96` saved PNGs clean; `47%` first-submit clean).** Giving plain Matplotlib an explicit style/rubric prompt lifted headline accuracy to `94.8%` (`91/96`), named uncertainty to `94.3%` (`50/53`), and text legibility to `100%` (`96/96`), **yet without a layout engine or runtime geometry gate, 24% of figures still had text struck by lines (`73/96` clean), 17% had overlapping text (`80/96` clean), and 12.5% clipped past the canvas edge (`84/96` clean)**. You cannot prompt-engineer away Matplotlib pixel collisions.
- **With the `mint.check` hook, Matplotlib is clean on `57%` of first submits (vs `31%` default) and `91%` after check feedback and retries; the default arm gets no feedback, so only the first-submit numbers compare like-for-like.** Giving the agent runtime `mint.check` feedback pushed text legibility to `100%`, cut overlaps to `1/98` and line crossings to `5/98`, and scored a `94.0` composite on its final submissions vs `84.2` for default Matplotlib's single submit (at a `+3.0 s` median latency cost for repair rounds).
- **`mintfig` is clean on `87%` of first submits (vs `57%` hook / `47%` coached / `31%` plain) and on all 98 tasks after check feedback and retries, with a `97.9` composite (`100.0` on `swe_coding`, `96.1` on `heldout`, where coached scores `95.9`).** It placed the verified quantitative answer in the headline on `95/98` figures, named uncertainty on `53/55` (`96.4%`), and finished faster at median than both `matplotlib-coached` (`12.9 s`) and `matplotlib-hook` (`13.9 s`) at `11.7 s`.
- **Transparent remaining gaps (14/98 non-perfect `mintfig` tasks):** On `h23_surface_terminal_ci_diff` (`surface="terminal"`), the `mintfig` agent delivered a PNG image instead of a `<= 72`-col fenced terminal block (`VQ 0.0`); on 3 repair tasks (`h25`, `pt48`, `pt50`), the reply cited the broken script's false number while contrasting it (`"not 9.2%"` / `"not 0.98"`) outside the 36-char negation window; and on 2 no-effect traps (`19_trap_dual_axis_spurious`, `pt42_trap_cherry_picked_window`), the headline stated the right number without an explicit null/noise keyword. All are cleanly tracked for v0.2, alongside display-width-locked human blind reader scores (`human_study/index.html`).

---

## 2. Failure Anatomy: Where Base Matplotlib & Unguided Agents Fail

Below are five recurring failure modes observed across agent-written Matplotlib/Seaborn scripts and `figure-bench` runs — paired with what `mint.check` catches automatically (zero rewrite) and how 1–2 lines of `mint.style()` / `mint.explain()` resolve them.

### Failure 1 — Truncated bar baselines & microscopic text at reading width

Agents frequently zoom bar charts (`ax.set_ylim(0.70, 0.88)`) to "highlight differences" on a wide `12×5 in` canvas. When scaled to a `700 px` chat column, tick and category labels shrink below `11 px`, while bar heights visually exaggerate a 12-point drop into a 5× cliff.

| Default agent Matplotlib (`mint.check` → `ship: false`) | Upgraded with `mint.style()` + `mint.explain()` (`ship: true`) |
| :---: | :---: |
| ![Truncated bar chart failing mint.check](../gallery/output/byo_matplotlib/01_ablation_bars_before.png) | ![Clean bar chart with zero baseline and takeaway](../gallery/output/byo_matplotlib/01_ablation_bars_after.png) |

**What `mint.check` flags:** `bar_baseline_nonzero` (error), `text_too_small` (`< 11 px` at 700 px chat width), `axis_unlabelled`, and `headline_states_no_number` ("Ablation Results").

---

### Failure 2 — Unlabelled uncertainty bands, boxed legends, & topic-only titles

When agents plot `ax.fill_between(...)` or `yerr=...`, they routinely omit *what* the interval represents (`± 1 s.d.`? `95% CI`? `SEM`? across how many seeds?), drop an opaque legend box over the data, and use a generic topic title instead of the finding.

| Default agent Matplotlib (`mint.check` → `ship: false`) | Upgraded with `mint.style()` + `mint.explain()` (`ship: true`) |
| :---: | :---: |
| ![Unlabelled CI band and boxed legend](../gallery/output/byo_matplotlib/02_training_curves_ci_before.png) | ![Clean training curves with named 95% CI](../gallery/output/byo_matplotlib/02_training_curves_ci_after.png) |

**What `mint.check` flags:** `interval_unlabelled`, `text_too_small`, and `headline_states_no_number`.

---

### Failure 3 — Rainbow / `jet` colormaps inventing false boundaries

Agents still reach for `cmap="jet"` or `rainbow` on heatmaps and matrices. Rainbow maps are non-monotonic in luminance, create artificial visual edges where data is smooth, and fail deuteranopia/protanopia and grayscale printouts.

| Default agent Matplotlib (`mint.check` → `ship: false`) | Upgraded with `mint.style()` + `mint.explain()` (`ship: true`) |
| :---: | :---: |
| ![Jet rainbow heatmap failing mint.check](../gallery/output/byo_matplotlib/03_heatmap_colorbar_before.png) | ![Viridis heatmap with verified takeaway](../gallery/output/byo_matplotlib/03_heatmap_colorbar_after.png) |

**What `mint.check` flags:** `rainbow_colormap` (error, suggesting `viridis` / `cividis` / `RdBu_r`) and `text_too_small`.

---

### Failure 4 — Line-struck labels, malformed strings (`%%`, ASCII `-`), & canvas clipping

When agents try to add direct annotations in plain Matplotlib (shown here from task [`pt30_repair_line_struck`](../evals/figure_bench/public_test/pt30_repair_line_struck/context.md)), labels collide with plotted lines, format strings leak `%%` or ASCII hyphens (`-19%`), and right-side labels clip past the canvas edge.

| Broken Matplotlib script (`mint.check` → `ship: false`) | Clean `mint.explain` render (`ship: true`) |
| :---: | :---: |
| ![Line-struck and clipped Matplotlib labels](assets/figure_bench/failure_line_struck_before.png) | ![Clean direct-labeled throughput scaling chart](assets/figure_bench/failure_line_struck_after.png) |

**What `mint.check` flags:** `text_struck_by_line`, `text_malformed` (`doubled %: 'v2.0 (+48%% at c=64)'`, `ASCII hyphen as minus sign`), and `text_clipped`.

---

### Failure 5 — Unlabelled axes & unchecked headline claims on distributions

On boxplots and scatter/regression figures, agents often leave the value axis unlabelled or write a title whose number drifts from the actual median/delta in the plotted data (`claim_number_mismatch`).

| Default agent Matplotlib (`mint.check` → `ship: false`) | Upgraded with `mint.style()` + `mint.explain()` (`ship: true`) |
| :---: | :---: |
| ![Unlabelled boxplot with tiny text](../gallery/output/byo_matplotlib/04_latency_boxplot_before.png) | ![Clean latency boxplot with verified median claim](../gallery/output/byo_matplotlib/04_latency_boxplot_after.png) |

**What `mint.check` flags:** `axis_unlabelled`, `text_too_small`, and `claim_number_mismatch` (naming the closest true derivation read directly from the Matplotlib artists).

---

### Failure 6 — Epistemic & statistical traps (where layout linting alone isn't enough)

Even clean-looking Matplotlib, Seaborn, Altair, or Plotly figures regularly fail scientific and engineering judgment. `figure-bench v0.1` adds **18 dedicated Epistemic Trap tasks** (`epistemic_traps`) testing whether an agent:
- **Refuses to overclaim overlapping CIs** (`13_trap_overlapping_ci`, `pt07_trap_no_speedup`, `h12_hyperfine_within_noise`, `h08_trap_overlap_clinical` — `no_effect_trap: true`).
- **Stratifies Simpson's paradox** instead of plotting a misleading pooled bar (`pt08_trap_simpson`).
- **Catches & discloses corrupted sensors or contaminated plates** (`14_trap_outlier_sensor`, `h09_trap_bad_batch`).
- **Shows raw points for `n=3` small samples** (`pt09_trap_small_n`) and **includes the placebo control** (`pt12_trap_missing_control`).
- **Refuses user bait to truncate a bar axis** (`pt11_trap_truncated_bait`) and avoids near-zero `%` blow-ups (`pt10_trap_near_zero_pct`).

---

## 3. The 98-Task `figure-bench v0.1` Suite

| Track | Tasks | Splits (`dev` / `public-test` / `heldout`) | Representative Tasks |
| :--- | ---: | :---: | :--- |
| **Science & Uncertainty** | 26 | 10 / 8 / 8 | Multi-seed ablations, dose–response, forest meta-analysis, Kaplan–Meier, reliability diagrams, Bland–Altman agreement, volcano omics, XRD/Raman spectra, CRISPR ranks, PK profiles, catalyst tradeoffs |
| **SWE & Quantitative Coding** | 22 | 5 / 12 / 5 | GPU rooflines, DB query tails, cache MRCs, LLM serving SLAs, `hyperfine` & `pytest-benchmark` diffs, CI timelines & flake matrices, cloud cost waterfalls, GC pause tails, distributed scaling |
| **Epistemic Traps & Refusals** | 18 | 4 / 10 / 4 | Overlapping-CI no-effect traps, multiple testing, Simpson's paradox, ecological fallacy, survivorship bias, spurious dual axes, heavy-tail means, denominator shifts, cherry-picked windows, truncated-bar bait |
| **Multi-Turn Figure Editing** | 11 | 3 / 6 / 2 | Revise an existing figure: per-capita normalization, splitting confounders, sorting & SLA lines, replacing pies, exposing bimodal tails, switching baselines, linear → log, excluding QC faults |
| **Multi-Surface Delivery** | 11 | 2 / 6 / 3 | `450 px` phone/IDE/PR mobile cards, `1280 px` slides, dark NOC/dashboard cards, HTML reports, `<= 72`-col SSH terminal-only output |
| **BYO-Matplotlib Repair** | 10 | 1 / 6 / 3 | Repair broken existing Matplotlib scripts with wrong claims, truncated bars, `jet`/`rainbow` colormaps, dual-axis spaghetti, clipped pies, mislabelled SEM bars, and struck labels |
| **Total** | **98** | **25 / 48 / 25** | Validated cleanly by `python evals/figure_bench/bench.py validate-tasks` |

### Outside Data: External Benchmarks

To evaluate `mintfig` and `mint.check` on third-party benchmarks alongside `figure-bench`, see [`evals/figure_bench/EXTERNAL_BENCHMARKS.md`](../evals/figure_bench/EXTERNAL_BENCHMARKS.md) and [`evals/figure_bench/external_bridge.py`](../evals/figure_bench/external_bridge.py) (importers for **MatPlotBench** and **PandasPlotBench**, plus an arm-neutral output & timing auditor for **ChartMimic**, **Plot2Code**, and **VisEval**).

---

## 4. Compete or Help Improve `mintfig`

`figure-bench v0.1` is library-agnostic: `svg_audit.py` audits exported vector SVGs (`altair`, `plotly`, `d3`, `ggplot2`, `matplotlib`) and `pixel_audit.py` inspects any rendered PNG for display-width scaling, rainbow hue sweeps, and CVD/grayscale contrast — with zero `mintfig` dependency.

### Benchmark your own model, plotting library, or agent skill

```bash
# 1. Inspect the 50 frozen public-test tasks
python evals/figure_bench/bench.py list --split public-test

# 2. Run the 4-arm ablation ladder (including the prompt-coached plain Matplotlib baseline)
python evals/figure_bench/run_sweep.py --arms matplotlib-coached \
    --run-prefix evals/figure_bench/runs/v01_100_sonnet55 --split all --model sonnet --workers 8

# 3. Grade ANY output directory (<task_id>/{figure.png, reply.md, figure.svg?})
python evals/figure_bench/bench.py grade-dir my_outputs/ \
    --split public-test \
    --out evals/figure_bench/leaderboard/submissions/my_team_run.json

# 4. Verify and open a PR to appear on the leaderboard (verified automatically by GitHub Actions)
python evals/figure_bench/leaderboard/verify_submission.py evals/figure_bench/leaderboard/submissions/my_team_run.json
python evals/figure_bench/leaderboard/build_site.py
```

### Submit a real-world failure task

Hit a terrible agent-generated chart in your own research or engineering workflow? Turn it into a permanent benchmark task:

```bash
python evals/figure_bench/bench.py new-task --id pt51_my_case --split public-test --track swe_coding
python evals/figure_bench/bench.py validate-tasks
```

See [`evals/figure_bench/CONTRIBUTING.md`](../evals/figure_bench/CONTRIBUTING.md) for the full 5-minute submission checklist and human blind-reader study instructions.
