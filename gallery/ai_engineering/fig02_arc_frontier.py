"""Cost-quality frontier, then and now: how far the best result at each price moved.

Use it when many runs trade quality against cost and the question is what the money
buys today compared with an earlier date. The current Pareto frontier is the subject
(accent line), the earlier frontier is a neutral line, and every other run stays a
muted dot. A guide at the budget and two ringed points, one on each line, carry the
headline; the reader takes away the size of the shift.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

import mintfig as mint

from ._common import OUT_DIR, credit, epoch_rows, save_and_verify

STEM = "02_arc_agi2_frontier_dark"
PATTERN = "cost-quality frontier"

ARC_FILE = "arc_agi_2_external.csv"
CUTOFF = "2025-12-31"  # the earlier frontier: runs released on or before this date
BUDGET = 1.0  # USD per task the headline compares at


def _frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs no cheaper (or equally cheap) run outscores, cheapest first."""
    best, out = -1.0, []
    for p in sorted(points, key=lambda p: (p["cost"], -p["score"])):
        if p["score"] > best:
            out.append(p)
            best = p["score"]
    return out


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    rows = [r for r in epoch_rows(ARC_FILE) if r["Score"] and r["Cost per task"]]
    seen: set[tuple[float, float, str]] = set()
    points = []
    for r in rows:  # a few runs appear twice (same score, cost and date); keep one of each
        key = (round(float(r["Score"]), 6), round(float(r["Cost per task"]), 6), r["Release date"])
        if key not in seen:
            seen.add(key)
            points.append({"name": r["Name"], "cost": float(r["Cost per task"]),
                           "score": 100 * float(r["Score"]), "then": r["Release date"] <= CUTOFF,
                           "org": r["Organization"]})
    then = [p for p in points if p["then"]]
    front = _frontier(points)
    now_pick = max((p for p in points if p["cost"] <= BUDGET), key=lambda p: p["score"])
    then_pick = max((p for p in then if p["cost"] <= BUDGET), key=lambda p: p["score"])
    # Labels the claim needs: the two headline points (ringed), the top of the frontier,
    # and the new frontier points from outside the leading family, where it changes hands.
    lead_org = now_pick["org"]
    handoffs = [p["name"] for p in front if not p["then"] and lead_org not in p["org"]]
    labels = list(dict.fromkeys([front[-1]["name"], *handoffs]))

    exp = mint.explain(
        f"A dollar a task now buys {now_pick['score']:.1f}% on ARC-AGI-2, "
        f"up from {then_pick['score']:.1f}% at the end of 2025",
        mint.relate(
            [p["cost"] for p in points],
            [p["score"] for p in points],
            names=[p["name"] for p in points],
            x_label="Cost per task (USD, log scale)",
            y_label="ARC-AGI-2 score (%)",
            unit="%",
            log_x=True,
            frontier=True,
            frontier_before=[p["then"] for p in points],
            frontier_labels=("End of 2025", "Now"),
            label_points=labels,
            highlight=[now_pick["name"], then_pick["name"]],
            x_reference=(BUDGET, f"${BUDGET:.0f} a task"),
        ),
        subtitle=f"{len(points)} runs with a published cost; each line joins the runs "
        "that no cheaper run outscores",
        note=f"Rows repeated with the same score, cost and date are counted once "
        f"({len(rows) - len(points)} dropped).",
        source=credit(f"epoch/{ARC_FILE}"),
        style="obsidian",
        strict_claims=True,
    )
    summary = save_and_verify(exp, STEM, out_dir)
    plt.close(exp.fig)
    return summary


if __name__ == "__main__":
    build()
