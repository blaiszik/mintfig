"""Re-run the claim checker on the tracked corpus and compare it with the labels.

For each figure the checker's verdict is ``block`` (a number the data contradicts),
``unverified`` (a number it could not check, nothing contradicted) or ``pass``. Two
labels are compared:

- ``rubric``: the figure-bench rubric's ``claim_accuracy``. It is a per-headline recall
  label: 100 (or 85) when the headline states the task's one key number within the
  task's tolerance, lower when it does not. It says nothing about the other numbers a
  headline states, and a headline with no number at all scores 0.
- ``adjudicated`` (``adjudication.json``): ``true`` (every number agrees with the plot),
  ``false`` (a number the plot contradicts) or ``no_number``. Hand-set for every
  disagreement and every block; any other headline with a number is ``true`` by
  agreement of checker and rubric (``how: agreement``, not hand-checked).

Usage::

    MPLCONFIGDIR=<scratch>/mpl .venv/bin/python evals/claim_check/measure.py
        [--split train|heldout|all] [--show block,unverified,pass] [--json out.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def load_corpus(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _mintfig_issues(rec: dict[str, Any]) -> list[dict[str, Any]]:
    from mintfig._explain.layout import panel_from_spec
    from mintfig.epistemic import audit_epistemic

    panels = {chr(ord("a") + i): panel_from_spec(spec) for i, spec in enumerate(rec["panels"])}
    return audit_epistemic(rec["takeaway"], panels)


def _mpl_issues(rec: dict[str, Any]) -> list[dict[str, Any]]:
    from mintfig import figcheck

    fig = rec["figure"]
    cands = figcheck._Candidates()
    cands.levels = [tuple(x) for x in fig["levels"]]
    cands.pairs = [tuple(x) for x in fig["pairs"]]
    cands.shares = [tuple(x) for x in fig["shares"]]
    cands.other = [tuple(x) for x in fig["other"]]
    cands.series = [(n, list(xs), list(ys)) for n, xs, ys in fig["series"]]
    _report, issues, advisories = figcheck._claim_issues(
        rec["takeaway"], fig["units"], cands, context=fig.get("text", "")
    )
    return [*issues, *advisories]


def verdict(rec: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    if not rec.get("takeaway"):
        return "no takeaway", []
    if "panels" in rec:
        issues = _mintfig_issues(rec)
    elif "figure" in rec:
        issues = _mpl_issues(rec)
    else:
        return "no data", []
    claim = [i for i in issues if str(i.get("rule", "")).startswith("claim_number")]
    # "block": a bound contradiction (claim_number_mismatch). It is a warning by default
    # and blocks ship in strict claims mode; it is counted the same either way.
    if any(i["rule"] == "claim_number_mismatch" for i in claim):
        return "block", claim
    if any(i["rule"] == "claim_number_unverified" for i in claim):
        return "unverified", claim
    return "pass", claim


def has_numbers(rec: dict[str, Any]) -> bool:
    import re

    return bool(re.search(r"\d", rec.get("takeaway") or ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, action="append", default=None,
                    help="corpus file(s) in the record format of README.md; repeat to add more "
                         "(default: corpus.jsonl.gz)")
    ap.add_argument("--adjudication", type=Path, default=HERE / "adjudication.json")
    ap.add_argument("--split", default="all", help="a split name in the records (train, heldout, ...) or all")
    ap.add_argument("--show", default="", help="comma list of verdicts to print: block, unverified, pass")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    show = {s for s in args.show.split(",") if s}
    adjudication = json.loads(args.adjudication.read_text()) if args.adjudication.exists() else {}
    paths = args.corpus or [HERE / "corpus.jsonl.gz"]
    recs = [r for path in paths for r in load_corpus(path) if args.split == "all" or r["split"] == args.split]
    table: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    rows = []
    for rec in recs:
        try:
            v, claim = verdict(rec)
        except Exception as exc:  # noqa: BLE001
            v, claim = f"crash: {type(exc).__name__}: {exc}", []
        if v not in {"block", "unverified", "pass"}:
            continue
        adj = (
            adjudication.get(rec["id"], {}).get("label")
            or rec.get("adjudicated")
            or rec.get("label")  # a corpus written with known answers (fresh_corpus)
            or ("true" if has_numbers(rec) else "no_number")
        )
        rubric_ok = (rec.get("rubric_claim_accuracy") or 0) >= 85
        for key in ((rec["split"], rec["arm"]), (rec["split"], "all arms"), ("all", "all arms")):
            t = table[key]
            t["figures"] += 1
            t["numbered"] += adj != "no_number"
            t["rubric_correct"] += rubric_ok
            t["rubric_correct_blocked"] += rubric_ok and v == "block"
            t["true"] += adj == "true"
            t["true_blocked"] += adj == "true" and v == "block"
            t["false"] += adj == "false"
            t["false_missed"] += adj == "false" and v != "block"
            t["unverified"] += v == "unverified"
            t["block"] += v == "block"
        rows.append({"id": rec["id"], "split": rec["split"], "verdict": v, "adjudicated": adj,
                     "rubric": rec.get("rubric_claim_accuracy"), "takeaway": rec["takeaway"],
                     "issues": [{"rule": i["rule"], "message": i["message"]} for i in claim]})
        if v in show:
            print(f"\n[{v}] {rec['id']}  rubric={rec.get('rubric_claim_accuracy')} adjudicated={adj}")
            print(f"  takeaway: {rec['takeaway']!r}")
            for i in claim:
                print(f"  - {i['rule']}: {i['message'][:300]}")
    print(f"\n{'split':8} {'arm':20} {'figs':>5} {'false blocks / rubric-correct':>30} {'false blocks / true':>20} "
          f"{'misses / false':>15} {'unverified / numbered':>22}")
    for (split, arm), t in sorted(table.items()):
        if args.split != "all" and split == "all":
            continue

        def frac(a: str, b: str, t: Counter[str] = t) -> str:
            return f"{t[a]}/{t[b]} ({100 * t[a] / t[b]:.1f}%)" if t[b] else f"{t[a]}/0"

        print(f"{split:8} {arm:20} {t['figures']:5d} {frac('rubric_correct_blocked', 'rubric_correct'):>30} "
              f"{frac('true_blocked', 'true'):>20} {frac('false_missed', 'false'):>15} {frac('unverified', 'numbered'):>22}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
