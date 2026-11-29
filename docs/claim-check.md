# How the claim check works

**Policy.** By default the claim check warns and does not block. A number that is *bound
and contradicted* is reported in `issues` as `claim_number_mismatch`: the clause names the
items the number is about, the figure holds that exact quantity for them, and its value
disagrees beyond tolerance. The report gives the closest true value and a fix, as a
`warning` with `blocks_ship: false`, so `ship` and `ok` are unaffected. Every other number
is reported as the advisory `claim_number_unverified`. That covers a number with no
matching quantity, a number not tied to a named item, a number of ambiguous kind, an
aggregate the figure does not plot, and a number in a unit the panel does not use.

**Strict mode** makes a bound contradiction an `error` that blocks `ship`. Turn it on in
any of these ways:

- `strict_claims=True` on `mint.explain`, `mint.check`, `check_script` and `check_notebook`;
- the environment variable `MINTFIG_STRICT_CLAIMS=1`, used whenever the keyword is not given;
- `--strict-claims` on `mintfig check`, `mintfig plot` and `mintfig explain`;
- a `strict_claims` argument on the MCP tools that take a takeaway or claim.

**Why it warns by default.** The pre-agreed condition was that blocking stays the default
only if false blocks on fresh headlines are at most 2%. On the fresh corpus below they were
2.5%:

- 4 of 163 true headlines blocked;
- 45% of the wrong headlines caught;
- about half of the wrong headlines unverified;
- 5% of the wrong headlines passed silently.

Wrong numbers are rare in real headlines (one in the 580-headline benchmark corpus). So a
false block would mostly tell an agent to replace a true number with a wrong "closest"
one. Blocking can become the default again when, on a fresh corpus written by another
model and not used for tuning, false blocks are at most 2%. Getting there means fixing the
documented false-block causes, and reading Matplotlib line series by their legend names so
that more numbers are bound.

Both entry points use the same engine (`mintfig.epistemic`): `mint.explain`, and `mint.check`
on a Matplotlib figure. So a number gets the same verdict and the same message from either.
`mint.explain(takeaway, fig)` reports `mint.check`'s unverified numbers too.

## When a number is bound

The checker first types each number by the words around it: a value, a difference, a ratio,
a percent change, a share or a fraction of the top. It then asks which items the number is
about.

| Kind | Bound when |
|---|---|
| level ("baseline is at 0.95") | the clause names exactly one item. A matrix cell is bound by its row and its column |
| difference, ratio, change | the clause names exactly two items. Or it names one item, and the quantity is that item against the panel's own baseline, its own change over time (with a stated rise or fall), or its ratio to the panel's reference (an odds ratio against 1, a fold change) |
| share | the clause names the parts |
| a figure with no items (one histogram, one heatmap) | the clause names what the figure measures. When items exist but none is named, only the measure's named extreme ("peak cell") is bound |

The number's own words then narrow the bound candidates:

- the statistic it names ("median");
- the quantity it names ("slope", "R²", "net", "pooled"). If no bound quantity is the one named, nothing is bound;
- the position it names ("ends at", "from … to"), or none when it names none;
- the x position it names ("in 2024");
- the axis its measure is on.

The number blocks only when what is left is a single quantity: one label, or one value.
"Cu-Zn reaches 327" on a group with a dozen statistics is not one quantity, so it is
unverified.

A number is not bound when its clause names several items and holds several numbers
("placebo improved as much as treated (14% vs 15%)"), or when it follows "vs" ("1.28 vs
1.01"). Indices, dates, counts, interval bounds, rejected numbers ("not 42%") and
attributive numbers ("the 24 h window") are context, not claims.

`mint.check` reads Matplotlib lines as "line 1", "line 2" rather than by their legend names.
So few numbers on Matplotlib line charts are bound.

## Tolerances (for bound numbers)

| How the number is written | It matches when |
|---|---|
| plain ("0.84", "91.4%", "3x") | it rounds or truncates to the printed digits |
| coarse (a whole number ending in 0, or an integer "k") | within 2% |
| hedged ("about", "~", "roughly", "nearly", "near") | within 25%. An unbound hedged number is always unverified |
| lower bound ("over", "at least", ">") / upper bound ("under", "up to", "<") | one-sided, with 1% for rounding at the bound |
| range ("3–5×") | the low end is a lower bound, the high end an upper bound |
| change with a direction ("cuts", "rises", "+18%") | the quantity has the same sign. "Faster", "better" and "improves" leave it unsigned |

## Measured rates

**Benchmark corpus.** The tracked file is `evals/claim_check/corpus.jsonl.gz`: 580 real
headlines, written by Claude Sonnet 5.5 on 2026-11-26/27 across the mintfig and three
Matplotlib arms. The previously held-out third is a seeded third of the task ids. **It
was looked at** (it was the reason for this policy), so it is no longer an independent
test set. Rates are on rubric-correct headlines.

Under the default, the contradictions counted here are warnings. They block only in strict
mode.

| Rule set | Split | False blocks | Unverified share (headlines with a number) |
|---|---|---:|---:|
| block when no candidate matches (wave 2, before this change) | train | 2 / 301 (0.7%) | 31.9% |
| block when no candidate matches (wave 2, before this change) | previously held out | **22 / 154 (14.3%)** | 24.8% |
| bound and contradicted (now) | train | 0 / 301 | 272 / 342 (79.5%) |
| bound and contradicted (now) | previously held out | 0 / 154 | 136 / 161 (84.5%) |

The 14.3% is the history behind this policy. Under the old rule, a true headline was
blocked whenever the checker could not find its number, and on new headlines that
happened to one in seven. Only one headline in that corpus is wrong ("Treated fell
−15.2%" against a plotted 15.0%). It is on a Matplotlib line chart, so it is now
unverified rather than blocked.

**Fresh corpus, written by a different model.** The tracked file is
`evals/claim_check/fresh_corpus.jsonl.gz`: 320 headlines on 80 figures, written by Codex
gpt-6-luna on 2026-11-28 from the panel data only. It was run once, after the rules were
frozen. Results by variant, with the other model's labels. "Blocked" means reported as
`claim_number_mismatch`, which blocks in strict mode and warns by default.

| Variant | Blocked | Unverified | Passed |
|---|---:|---:|---:|
| true, plain | 4 | 23 | 53 |
| true, derived | 1 | 35 | 44 |
| false, bound | 36 | 38 | 6 |
| false, hedged | 34 | 40 | 6 |

I checked by hand every true headline that blocked and every false one that passed.

- **True headlines that blocked: 1 of the 5 was mislabelled.** "Baseline retention ends at
  67.05%" quotes one cell, but the plotted baseline line ends at 67.7%.
- **True headlines that blocked: the other 4 are real false blocks.**
  - "Pooled treatment success is 57.9%" and the matching pooled difference (two
    headlines): "pooled" names a category the binding does not match, so a computed series
    mean was taken as the quantity.
  - "1,451.4 MB/s": "MB/s" was read as "MB".
  - "Active-account NPS bottoms out at 73.3": "Active-account" does not match the item
    "Active (n=36)", so the pooled minimum was taken.
- **False headlines that passed: 4 of the 12 are true or ambiguous, not wrong.**
  - "Batch 32 reaches 1,039 tokens per second" is in the data.
  - "One observation … roughly 20 kt" holds for an observation of 22.1.
  - Two efficiency headlines name no node count, and they hold at 32 or 8 nodes.
- **False headlines that passed: the other 8 are real misses.**
  - "612 patients" and "about 200 people" were read as counts.
  - "at the largest compute setting" and "at the end" (after the number) were not read as
    positions.
  - "across the series" was matched by the series' minimum against its first point, not
    first against last.
  - "finishes near 50" matched an x position ×100.
  - "1.8" and "about 5 log₂ fold change" were read as context.

With the labels corrected:

| | Blocked | Unverified | Passed |
|---|---:|---:|---:|
| true (163) | 4 (2.5%) | 58 (35.6%) | 101 (62.0%) |
| false (157) | 71 (45.2%) | 78 (49.7%) | 8 (5.1%) |

**The price of this policy.** False numbers that are not bound are reported, not blocked:

- in the fresh corpus, about half of the wrong headlines (78 of 157);
- in the hand-written adversarial cases, 31 of 80 contradicted numbers;
- in the generated tests, 1,080 of 6,300 false numbers, every one from an unbound template.
  Every one of the 5,220 bound perturbations blocks.

The two kinds of report mean different things. A `claim_number_mismatch` warning in
`issues` means a bound number is contradicted. `issues` without one means that no bound
number is contradicted, not that every number was checked, so read the
`claim_number_unverified` advisory too.

## Reproduce

Run `python evals/claim_check/measure.py` for the benchmark corpus. Add `--corpus
evals/claim_check/fresh_corpus.jsonl.gz` for the fresh one. `evals/claim_check/README.md`
gives the record format, so another corpus can be added with `--corpus`.

## Limits

- The benchmark headlines come from one model, on synthetic tasks, and this project wrote
  both the checker and the rubric.
- The fresh corpus is a second model writing headlines from the same panels, and its labels
  contain errors (5 found above).
- The unverified share is high: about four in five benchmark headlines carry at least one
  number the checker cannot tie to a named item.
- The checker cannot tell whether a figure itself plots the right numbers.
