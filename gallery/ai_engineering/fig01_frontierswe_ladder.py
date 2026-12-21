"""Interval ladder: who leads, which rivals sit inside its spread, and what each costs.

Use it for any leaderboard where each score comes with a spread (repeated runs,
seeds, intervals): rank the rows, draw each spread, shade the leader's and colour
every row whose score falls inside it. The reader takes away which entries the
data cannot separate from the top, and the quiet column beside them says what
each one costs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

import mintfig as mint

from ._common import OUT_DIR, credit, epoch_rows, save_and_verify

STEM = "01_frontierswe_ladder"
PATTERN = "interval ladder"

DATA = "frontierswe_external.csv"
TOP = 10
_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    rows = sorted(epoch_rows(DATA), key=lambda r: -float(r["Score"]))
    top = rows[:TOP]
    score = {r["Name"]: 100 * float(r["Score"]) for r in top}
    spread = {r["Name"]: (100 * float(r["Worst@5"]), 100 * float(r["Best@5"])) for r in top}
    cost = {r["Name"]: float(r["Average cost (USD)"]) for r in top}

    leader = top[0]["Name"]
    lo, hi = spread[leader]
    inside = [name for name in score if name != leader and lo <= score[name] <= hi]
    effort = {r["Name"]: r["Model version"].rsplit("_", 1)[-1] for r in top}  # the source's effort suffix
    below_max = [name for name, level in effort.items() if level not in ("max", "unknown")]
    unrecorded = [name for name, level in effort.items() if level == "unknown"]
    (harness,) = {r["Harness"] for r in rows}  # one harness, so the rows compare like for like
    notes = [f"All runs use the {harness} harness."]
    notes += [f"{r['Name']}: {r['Notes'].split('Site footnote: ')[-1]}" for r in top if r["Notes"]]
    for level in sorted({effort[name] for name in below_max}):
        notes.append(f"{_listed([n for n in below_max if effort[n] == level])} ran at {level} effort, the rest at max.")
    notes += [f"Effort not recorded for {_listed(unrecorded)}."] if unrecorded else []

    exp = mint.explain(
        f"{leader} leads FrontierSWE at ${cost[leader]:,.0f} a task, "
        f"with {_WORDS.get(len(inside), len(inside))} rivals inside its range of runs",
        mint.compare(
            score,
            error=spread,
            error_label="worst to best of five runs",
            tie=True,
            tie_label="leader's range of runs",
            aside=cost,
            aside_label="Cost / task",
            aside_fmt="${:,.0f}",
            label="Score, mean of five runs",
            unit="%",
            zero=False,
            show_delta=False,
        ),
        subtitle=f"Top {TOP} of {len(rows)} models on {_tasks(rows)} tasks; "
        "coloured means sit inside the leader's range",
        note=" ".join(notes),
        source=credit(f"epoch/{DATA}"),
        style="folio",
        strict_claims=True,
    )
    summary = save_and_verify(exp, STEM, out_dir)
    plt.close(exp.fig)
    return summary


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _tasks(rows: list[dict[str, str]]) -> int:
    """The task count, read from the source's own note ("mean@5 across 34 tasks")."""
    note = next(r["Notes"] for r in rows if "across" in r["Notes"])
    return int(note.split("across ")[1].split()[0])


if __name__ == "__main__":
    build()
