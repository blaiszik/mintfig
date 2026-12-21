"""Effort ladder: what a model's top reasoning setting buys over its lowest, and what it costs.

Use it when each model is run at several effort levels and the question is whether
the top setting is worth paying for. One dumbbell per model joins its lowest and
highest level on the score axis, rows ordered by the points gained, with the cost
multiple between the two runs in one quiet column. The reader takes away the typical
gain and the typical price, and which models break the pattern.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import mintfig as mint

from ._common import OUT_DIR, credit, epoch_rows, save_and_verify

STEM = "04_effort_cost"
PATTERN = "effort ladder"
FILE = "cursorbench_external.csv"
LEVELS = ("Low", "Medium", "High", "Extra High", "Max")  # the source's reasoning levels, in order


def ladders() -> dict[str, Any]:
    """Per model family: score and cost at its lowest and highest labelled reasoning level."""
    rows = epoch_rows(FILE)
    runs: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in rows:  # one row has no reasoning level; it cannot sit on the ladder
        if r["Reasoning level"]:
            runs[r["Model version"].rsplit("_", 1)[0]][r["Reasoning level"]] = r
    low, top, multiple, lowest, inverted = {}, {}, {}, set(), []
    for by_level in runs.values():
        have = [lv for lv in LEVELS if lv in by_level]
        a, b = by_level[have[0]], by_level[have[-1]]
        name = b["Name"]  # the source's name for the top run carries its level: "Fable 5.2 Max"
        low[name], top[name] = 100 * float(a["Score"]), 100 * float(b["Score"])
        multiple[name] = float(b["Cost per task"]) / float(a["Cost per task"])
        lowest.add(have[0])
        for lo_lv, hi_lv in pairwise(have):  # a lower level that costs more than a higher one
            if float(by_level[lo_lv]["Cost per task"]) > float(by_level[hi_lv]["Cost per task"]):
                inverted.append((name.removesuffix(f" {have[-1]}"), lo_lv, hi_lv))
    return {"low": low, "top": top, "multiple": multiple, "lowest": " or ".join(sorted(lowest)),
            "inverted": inverted, "unlevelled": [r["Name"] for r in rows if not r["Reasoning level"]],
            "gain": float(np.median([top[k] - low[k] for k in low])),
            "cost": float(np.median(list(multiple.values())))}


def _inverted_text(inverted: list[tuple[str, str, str]]) -> str:
    """'Gemini 4 Carbon and Gemini 4 Argon cost more at Low than at Medium.'"""
    pairs = {(lo, hi): [nm for nm, a, b in inverted if (a, b) == (lo, hi)] for _, lo, hi in inverted}
    return " ".join(f"{' and '.join(nms)} cost{'s' if len(nms) == 1 else ''} more at {lo} than at {hi}."
                    for (lo, hi), nms in pairs.items())


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    d = ladders()
    exp = mint.explain(
        f"On CursorBench, the top reasoning setting adds a median {d['gain']:.0f} points "
        f"for {d['cost']:.0f}\N{MULTIPLICATION SIGN} the cost per task",
        mint.change(
            d["low"], d["top"], labels=(d["lowest"], "Top level"), dumbbell=True,
            aside=d["multiple"], aside_label="Cost multiple", aside_fmt="{:.1f}\N{MULTIPLICATION SIGN}",
            label="CursorBench score", unit="%",
        ),
        subtitle=f"{len(d['low'])} models, each run at {d['lowest']} and at the highest reasoning level "
        "named in its row",
        note=f"Cost multiple: cost per task at the top level over cost at {d['lowest']}; one run per "
        f"level, no intervals published. {_inverted_text(d['inverted'])} "
        f"{' and '.join(d['unlevelled'])} has no reasoning level and is left out.",
        source=credit(f"epoch/{FILE}"),
        strict_claims=True,
    )
    summary = save_and_verify(exp, STEM, out_dir)
    header = (f"# {STEM}: {PATTERN}\n# CursorBench score, Low to top reasoning level, {len(d['low'])} models\n"
              f"# Source: {credit(f'epoch/{FILE}')}\n")
    (out_dir / "04_terminal_matrix.txt").write_text(
        header + exp.to_terminal(width=78, color=False, high_res=True) + "\n", encoding="utf-8"
    )
    plt.close(exp.fig)
    return summary


if __name__ == "__main__":
    build()
