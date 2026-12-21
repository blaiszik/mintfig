"""Paired flip ledger: two runs on the same items, compared item by item.

Use it when two models or versions were scored pass/fail on the same items and the
question is whether one is really better. The reader sees how many items each run
wins that the other loses, and whether the net change clears the paired interval
and an exact McNemar test, instead of reading two overlapping marginal rates.

Per-issue records are published months behind leaderboards: these February 2026 runs
are the newest public ones, so the source line carries the submission month.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from mintfig.diff import diff_runs

from ._common import OUT_DIR, SWEBENCH_FILE, credit, save_and_verify, swebench_run

STEM = "07_paired_flip_ledger"
PATTERN = "paired flip ledger"


def _outcomes(run: dict[str, Any]) -> dict[str, Any]:
    """A run as ``{"model": name, "items": {issue id: resolved 0/1}}`` with its effort tag dropped."""
    name = run["name"].removesuffix(f" ({run['reasoning_effort']})")
    return {"model": name, "items": {issue: rec[0] for issue, rec in run["per_issue"].items()}}


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    base = swebench_run("Claude 4.5 Opus")  # the incumbent, high reasoning effort
    head = swebench_run("Claude 4.6 Opus")
    submitted = max(date.fromisoformat(run["run_date"]) for run in (base, head))
    result = diff_runs(
        _outcomes(base),
        _outcomes(head),
        noun="issues",
        metric_label="Resolved",
        source=(
            f"{credit(SWEBENCH_FILE)}; runs submitted {submitted:%B %Y}; "
            f"Claude 4.5 Opus ran at {base['reasoning_effort']} reasoning effort"
        ),
        style="folio",
    )
    exp = result.explanation
    summary = save_and_verify(exp, STEM, out_dir)
    plt.close(exp.fig)
    return {**summary, "paired": result.paired, "takeaway": result.takeaway}
