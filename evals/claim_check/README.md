# Claim-check corpus

`measure.py` re-runs the claim checker on JSON-lines corpora and prints false blocks,
misses and the unverified share. Run it as `python evals/claim_check/measure.py
[--corpus FILE ...] [--split NAME|all] [--show block,unverified]`. Files may be gzipped,
and `--corpus` can be repeated.

Each record is one figure:

- `id`, `arm`, `split`: a unique id, the arm, and a split name such as `train`, `heldout`
  or `fresh`.
- `takeaway`: the headline that is checked.
- The data, in one of two forms:
  - `panels`: a list of mintfig panel specs, as in `Explanation.to_spec()["panels"]`.
  - `figure`: what `mint.check` reads from a Matplotlib figure. The keys are `units`,
    `text` (the drawn text), `levels`, `pairs`, `shares`, `other` and `series`.
- `rubric_claim_accuracy` (optional): the figure-bench rubric score.
- `adjudicated` (optional): `true`, `false` or `no_number`. A label in
  `adjudication.json` takes precedence over it.

Files:

- `corpus.jsonl.gz`: 580 figures from the figure-bench runs (Claude Sonnet 5.5,
  2026-11-26/27). `build_corpus.py` rebuilds it from the local runs.
- `fresh_corpus.jsonl.gz`: 320 headlines on 80 figures, written by Codex gpt-6-luna on
  2026-11-28 from the panel data only. There are four variants per figure: `true_plain`,
  `true_derived`, `false_bound` and `false_hedged`. Extra keys:
  - `label`;
  - `variant`;
  - `cited`: each number with its `true_value` and `is_wrong`;
  - `source_split`.

  No rule was changed after it was first measured.
