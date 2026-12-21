"""Strata: how far the best quality at each price moved, period by period.

Use it when a cost-quality frontier has a history. Each band is the ground gained in one
period, so the reader sees when the jump happened as well as how large it was.
"""

from __future__ import annotations

import mintfig as mint

from ._common import credit, rows, ship

STEM = "03_frontier_tide"
BUDGET = 1.0
PERIODS = {"Mid 2025": "2025-06-30", "Sep 2025": "2025-09-30", "Dec 2025": "2025-12-31",
           "Mar 2026": "2026-03-31", "Jun 2026": "2026-06-30", "Jul 2026": "2026-07-31"}
# Epoch's open copy has scores, but no costs, for models released after July 2026.


def build() -> dict:
    data = [(r["date"], float(r["cost_usd"]), 100 * float(r["score"]), r["model"]) for r in rows("arc_agi_2.csv")]
    layers, start = {}, ""
    for name, stop in PERIODS.items():
        layers[name] = [[c, s] for d, c, s, _ in data if start < d <= stop]
        start = stop
    assert max(r[0] for r in data) <= PERIODS["Jul 2026"], "newer costs arrived: add a period and redate the headline"
    in_budget = [r for r in data if r[1] <= BUDGET]
    now = max(in_budget, key=lambda r: r[2])
    then = max((r for r in in_budget if r[0] <= PERIODS["Mid 2025"]), key=lambda r: r[2])
    card = mint.poster(
        f"In the year to July 2026, a dollar went from buying {then[2]:.1f}% on ARC-AGI-2 to buying {now[2]:.1f}%",
        mint.iconic.strata(
            layers, log_x=True, ramp="tide", budget=BUDGET, budget_label="$1 a task", y_max=100,
            label_points={now[3]: [now[1], now[2]]}, show_points=False,
            x_label="Cost per task (USD, log scale)", label="Score (%)", unit="%",
        ),
        kicker="ARC-AGI-2 / the price of reasoning",
        subtitle=(
            f"Each band is ground gained since the one before: scores newly within reach at that price or less. "
            f"From {len(data)} runs with a published cost."
        ),
        source=credit("arc_agi_2.csv") + ". Dated by model release. Costs in this source end in July 2026; newer models are not shown.",
        aspect="square", style="ink_paper", strict_claims=True,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
