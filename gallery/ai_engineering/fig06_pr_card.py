"""Decision card: route to a new model that scores at least as well as the incumbent for far less.

Use it in a pull request that changes a default (model, solver, instance type) on
the strength of an evaluation. One panel shows each candidate's score with its
run-to-run range, so "at least as good" can be checked by eye; the other shows the
cost the switch saves. Light and dark variants go into the PR as one picture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

import mintfig as mint

from ._common import OUT_DIR, credit, epoch_rows, save_and_verify

STEM = "06_eval_pr_card"
PATTERN = "decision card"

DATA = "frontierswe_external.csv"
_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    rows = sorted(epoch_rows(DATA), key=lambda r: -float(r["Score"]))
    score = {r["Name"]: 100 * float(r["Score"]) for r in rows}
    spread = {r["Name"]: (100 * float(r["Worst@5"]), 100 * float(r["Best@5"])) for r in rows}
    cost = {r["Name"]: float(r["Average cost (USD)"]) for r in rows}

    # The pick is the leader; the incumbent is the best model released before it.
    pick = rows[0]
    incumbent = next(r for r in rows if r["Release date"] < pick["Release date"])["Name"]
    lo, hi = spread[pick["Name"]]
    shown = [name for name in score if lo <= score[name] <= hi]  # inside the pick's range
    assert incumbent in shown and cost[pick["Name"]] < cost[incumbent]
    pick = pick["Name"]

    exp = mint.explain(
        f"{pick} edges the incumbent on FrontierSWE at ${cost[pick]:,.0f} a task, "
        f"against ${cost[incumbent]:,.0f} for {incumbent}",
        mint.compare(
            {name: score[name] for name in shown},
            error={name: spread[name] for name in shown},
            error_label="range of runs",
            baseline=incumbent,
            highlight=pick,
            title="Score",
            label="Mean of five runs",
            unit="%",
            zero=False,
            show_delta=False,
        ),
        mint.compare(
            {name: cost[name] for name in shown},
            baseline=incumbent,
            highlight=pick,
            sort=False,
            title="Cost per task",
            label="Average",
            unit="$",  # no "$" in fmt=: the money delta then reads "−$861", not "+$−861"
            show_delta=False,
        ),
        subtitle=f"The {_WORDS[len(shown)]} models whose means fall inside {pick}'s range of five runs",
        note=f"{incumbent} led FrontierSWE until {pick} was released, and its mean lies inside "
        f"{pick}'s range of runs. No per-task records are public, so there is no paired test.",
        source=credit(f"epoch/{DATA}"),
        style="folio",
        strict_claims=True,
    )
    light = save_and_verify(exp, f"{STEM}_light", out_dir)
    dark = mint.load({**exp.to_spec(), "style": "obsidian"})
    save_and_verify(dark, f"{STEM}_dark", out_dir)
    plt.close(dark.fig)
    card = exp.save_pr_card(out_dir, name=STEM, sep="_", light_style="folio", dark_style="obsidian")
    assert card["ship"], card["issues"]
    plt.close(exp.fig)
    return {**light, "pr_card": card["markdown_path"]}


if __name__ == "__main__":
    build()
