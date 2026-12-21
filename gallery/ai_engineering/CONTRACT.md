# AI engineering showcase — figure contract

The first version of this showcase passed every automated gate (`ship: True`, no
overlaps, no claim mismatches) and still read as seven dense dashboards. This
contract is the bar the gates do not measure. It is written so the same rules
transfer to any figure someone else builds with mintfig.

A figure is done when it meets every rule in sections 1–4 and its brief in
section 5, and its rendered PNG has been looked at, at full size and at 600 px
wide.

## 1. Message

1. **One figure, one claim.** The headline is a sentence with a verb that a
   reader could repeat from memory. At most two lines at render width, at most
   two numbers, no parentheses, no second claim joined by a semicolon or dash.
2. **Every headline number is computed** from the plotted data in the figure
   module and interpolated into the string. `strict_claims=True` stays on.
3. **The subtitle is one line** that says what was measured, on how many items,
   and how to read the encoding. It is not a second headline.
4. **Every panel earns its place.** A table that restates the chart beside it is
   cut. Prefer one integrated panel (marks plus the one or two value columns
   that matter) over chart-plus-table. Two panels only when the second shows a
   different quantity that the claim needs.
5. **Like-for-like or labelled.** Rows compared on one axis share harness,
   version and sample. Where they cannot, the difference is encoded or stated.
6. **Uncertainty is drawn** wherever the claim is a comparison: intervals with
   the method and n named once, in the subtitle or panel note.

## 2. Data

1. Every plotted value is read from `data/` through `_common.py`. Figure modules
   contain no hand-typed benchmark number. Derived values (intervals, fits,
   ratios, medians) are computed in the module.
2. The `source=` line comes from `_common.credit(...)`, so it carries the
   dataset credit and retrieval date recorded in `data/MANIFEST.json`.
3. Nothing illustrative or synthetic appears in a figure that claims real data.
   In the audit figure the *chart design* is deliberately bad; its data is real.
4. **Current, or dated.** A figure about the state of models uses a source whose
   newest row is within about two months of the retrieval date. Where the only
   public source is older (per-item records lag leaderboards by months), the
   subtitle or source line says when the newest run was submitted.
5. Model and benchmark names are shown as the source spells them, shortened only
   by dropping a trailing effort tag when every row shares it or when the tag is
   shown elsewhere.

## 3. Craft

1. **Colour means one thing.** One accent hue for the subject of the claim,
   neutrals for context, at most one secondary hue for one named category. A
   coloured word in the headline matches the mark it names. The baseline or
   incumbent is never the heaviest or brightest mark. Red is not used for a
   subject that is winning.
2. **Labels are unambiguous.** The nearest label to any labelled point is its
   own, or a leader line connects them. Label what the claim needs (subjects,
   extremes, the frontier) and leave context points unlabelled. No legend where
   direct labels work.
3. **Axes speak plainly.** Ticks sit at values a reader would name. Units are in
   the axis title. Log axes are obviously log. No raw column names
   (`pass_rate_pct`), no lowercase auto-titles (`overall`, `base`, `head`).
4. **No dead zones.** No empty region larger than about a quarter of a panel.
   Panel aspect follows the data: a five-row ladder is short, a time trend is
   wide.
5. **One typographic voice.** All text is placed by mintfig from the theme. No
   `fig.text`, no second font family, no raster of a mintfig figure pasted into
   another figure at a different scale. Smallest text is at least 7 pt at the
   output size.
6. **Dark variants are designed, not inverted.** Where a dark figure ships, the
   same emphasis order holds as in light.

## 4. Transfer

1. Each figure module is short: data shaping, then one `mint.explain(...)` (or
   one library call for diff and audit). Aim for under 70 lines of figure code.
2. A design move that needs hand-written Matplotlib belongs in the library as an
   option on an existing form, or as a small public helper, with a test. It does
   not live in the gallery module.
3. Each module sets `PATTERN` to the name of the reusable pattern it
   demonstrates and has a docstring that states, in two or three sentences, when
   to use that pattern and what the reader takes from it.
4. Every figure writes a `.spec.json` that round-trips through `mint.load`
   (`_common.save_and_verify` enforces this).

## 5. Figure briefs

Stems are the output filenames under `gallery/output/ai_engineering/`.

| # | Stem | Pattern | Data | Lane |
|---|------|---------|------|------|
| 1 | `01_frontierswe_ladder` | interval ladder | `epoch/frontierswe_external.csv` | A |
| 2 | `02_arc_agi2_frontier_dark` | cost–quality frontier | `epoch/arc_agi_2_external.csv` | A |
| 3 | `03_capability_trend` | frontier trend with fit | `epoch/eci_scores.csv` | B |
| 4 | `04_effort_cost` | effort ladder | `epoch/cursorbench_external.csv` | B |
| 5 | `05_audit_before_after` | audit before/after | FrontierSWE top four | A |
| 6 | `06_eval_pr_card_light`, `_dark` | decision card | FrontierSWE score, run range and cost | A |
| 7 | `07_paired_flip_ledger` | paired flip ledger | SWE-bench per-issue outcomes, two runs | C |

**1 · Interval ladder.** FrontierSWE V2 runs (one harness, maximum reasoning
effort, mean of five runs over 34 tasks) ranked by score in one panel. Each row
is a dot with the best and worst of its five runs drawn as a range; the range is
labelled as a range of runs, never as a confidence interval. Average cost per
task rides along as one quiet value column. Show which models' ranges reach the
leader's. The claim is about who leads and what that costs.

**2 · Cost–quality frontier (dark).** ARC-AGI-2 score against cost per task on a
log axis, rows with both values. The Pareto frontier is the subject: drawn as a
line, its points labelled; every other run is a muted, unlabelled dot. Preferred
story is the frontier's movement between two dates (an earlier frontier in
neutral, the current one in accent) if the data supports a clean statement;
otherwise the current frontier alone. Obsidian theme.

**3 · Frontier trend with fit.** Epoch Capabilities Index against model release
date, with the published 90%-style interval columns (`eci_ci_low`, `eci_ci_high`;
name the level the source states). Models that set a record at release are the
subject; the rest are context. A fit over the record-setters gives the rate of
climb, computed in code, which is the headline number. Check that one straight
line is honest over the whole span before claiming one rate; if the slope
changes, fit and state the recent period. Label about five landmark models,
the newest included.

**4 · Effort ladder.** CursorBench score and cost per task at each model's lowest
and highest reasoning level. The subject is what the top setting buys and what it
costs: points gained, cost multiple. Pick the encoding after looking at the data
(a dumbbell per model with one cost-multiple column is the default candidate);
state how many models and which levels. Handle the rows where a lower level
costs more than a higher one explicitly. Also writes `04_terminal_matrix.txt`
via `exp.to_terminal(width=78, color=False, high_res=True)`.

**5 · Audit before/after.** A plain-Matplotlib bar chart of the real FrontierSWE
top four with a truncated axis and an overclaiming title, the verbatim
`mint.check` verdict that blocks it, and the `mint.explain` replacement. The
inflation factor quoted anywhere is computed from the bad chart's own axis
limits. The composite comes from `mintfig.audit.before_after`, so anyone can
make this card from their own before and after.

**6 · Decision card, light and dark.** The routing decision the data supports:
a model whose score sits inside the leader's run-to-run range at a fraction of
the cost, or a leader that is also cheaper than the runner-up. Two subjects
emphasised, the other rows context. "Within the range of runs" is the strongest
statement the data allows (no per-task records are public), and the card says
range, not significance. No invented PR number. Written with
`exp.save_pr_card`.

**7 · Paired flip ledger.** Claude 4.6 Opus against Claude 4.5 Opus (high),
paired on the same 500 issues, through `mintfig.diff.diff_runs`. These February
2026 SWE-bench runs are the newest public per-issue records (rule 2.4), and the
source line gives the submission month. The discordant
issues are the subject and are drawn, not tabulated; concordant issues are
context. Exact McNemar p and the paired interval are computed by the library.
Runs are named by model everywhere.

## 6. Ownership

Lanes own disjoint files. `_common.py`, `data/`, this contract, the runner
`gallery/ai_engineering_showcase.py`, READMEs, recipes, `themes.py` and
`specs.py` belong to the orchestrator.

| Lane | Gallery modules | Library files | Tests |
|------|-----------------|---------------|-------|
| A | `fig01_frontierswe_ladder.py`, `fig02_arc_frontier.py`, `fig05_audit_before_after.py`, `fig06_pr_card.py` | `_explain/compare.py`, `_explain/compare_grouped.py`, `_explain/relate.py`, `_table.py`, `pr_card.py`, `_audit_card.py` | `tests/test_ai_showcase_a.py`, the figure-5 tests in `tests/test_ai_showcase_c.py` |
| B | `fig03_capability_trend.py`, `fig04_effort_cost.py` | `_explain/trend.py`, `_explain/distribution.py`, `_explain/change.py`, `_explain/forest.py` | `tests/test_ai_showcase_b.py` |
| C | `fig07_paired_flips.py` | `diff.py`, `_eval_audit.py`, `figcheck.py`, `audit.py` | the figure-7 and library tests in `tests/test_ai_showcase_c.py`, `tests/test_ai_engineering.py` |

`_explain/core.py` and `_explain/layout.py` are shared: a lane may add the few
lines needed to register a new option it introduces (re-read the file right
before editing, touch nothing else, list the edit in the report). Any other
change to a shared or orchestrator file is written up as a proposed patch in the
report instead of applied.

## 7. Gate

Automated, per figure: `ship: True`, zero `text_overlaps`, zero
`claim_number_mismatch`, spec round-trip, the lane's test file green.

By eye, per figure, on the rendered PNG:

1. Headline readable and complete at 600 px wide.
2. The claim can be checked against the marks in under ten seconds.
3. Nothing in the figure could be deleted without losing part of the claim.
4. Every label points at exactly one thing.
5. Emphasis order: subject, then comparison, then context.
6. No empty quarter-panel; no cramped panel.
7. Source line names dataset and retrieval date.
8. The module reads as a recipe someone could adapt in five minutes.
