"""Audit before/after: a misleading launch chart, the check that blocks it, and its fix.

Use it to show a reviewer, or a team, why a chart was rejected and what replaced it:
the offending figure as published, the ``mint.check`` findings in plain words, and
the ``mint.explain`` rebuild beside it. The reader takes away the size of the
distortion, computed from the bad chart's own axis, and the honest reading.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

import mintfig as mint
from mintfig.audit import bar_inflation, before_after

from ._common import OUT_DIR, credit, epoch_rows, save_and_verify

STEM = "05_audit_before_after"
PATTERN = "audit before/after"

DATA = "frontierswe_external.csv"


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    top = sorted(epoch_rows(DATA), key=lambda r: -float(r["Score"]))[:4]
    scores = {r["Name"]: 100 * float(r["Score"]) for r in top}
    spread = {r["Name"]: (100 * float(r["Worst@5"]), 100 * float(r["Best@5"])) for r in top}
    lead, last = top[0]["Name"], top[-1]["Name"]
    gap = round(scores[lead] - scores[last], 1)
    source = credit(f"epoch/{DATA}")

    # The chart as a launch post would draw it: real means, cut axis, no run range.
    with plt.rc_context({"font.size": 11}):
        bad, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
        ax.bar(list(scores), list(scores.values()), color=["#E4572E", "#9AA5B1", "#9AA5B1", "#9AA5B1"])
        ax.set_ylim(5 * math.floor((scores[last] - 1) / 5), 5 * math.ceil(scores[lead] / 5))
        ax.set_ylabel("Score (%)")
        blown = bar_inflation(ax)
        ax.set_title(f"{lead} beats {last} by {blown['drawn_ratio']:.1f}x")
        bad.tight_layout()
    report = mint.check(bad, strict_claims=True)
    assert report.ship is False, report["issues"]

    fixed = mint.explain(
        f"The top four FrontierSWE models sit within {gap} points, all inside the leader's range of runs",
        mint.compare(scores, error=spread, error_label="worst to best of five runs", tie=True,
                     tie_label="leader's range of runs", label="Score, mean of five runs", unit="%",
                     show_delta=False),
        subtitle="Five runs per model on one harness; the band is the leader's range",
        source=source, style="folio", strict_claims=True,
    )  # fmt: skip
    save_and_verify(fixed, "05b_mint_fixed", out_dir)

    card = before_after(
        bad, report, fixed,
        takeaway=f"A cut axis draws a {gap}-point gap as bars {blown['drawn_ratio']:.1f}× taller",
        subtitle=f"FrontierSWE top four, mean of five runs each · "
        f"the launch chart's value axis starts at {blown['axis_min']:g}%",
        quantities=[{"name": "taller", "aliases": ["bars"], "value": blown["drawn_ratio"], "how": "ratio"}],
        source=source, strict_claims=True,
    )  # fmt: skip
    summary = save_and_verify(card, STEM, out_dir)
    bad.savefig(out_dir / "05a_bad_launch_chart.png", dpi=200)
    for fig in (bad, fixed.fig, card.fig):
        plt.close(fig)
    return {**summary, "inflation": blown, "check": dict(report), "gap": gap}
