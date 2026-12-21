"""Stripes with a threshold: how long each benchmark lasted before models solved it.

Use it when many things climb the same scale from different starting dates. Each row opens
when its benchmark was published, brightens as the best score rises, and is ticked where it
passes the threshold. Unsolved rows stay in the picture and in the medians.
"""

from __future__ import annotations

from collections import defaultdict

import mintfig as mint

from ._common import credit, rows, ship

STEM = "01_benchmark_fuses"
SOLVED = 0.8  # share of the way from chance to the score ceiling
FIRST, MIN_SCORES = "2019", 25
# Two eras, by year published. A separate 2024 group would hold 4 rows, too few for a median.
OLD, NEW = "2019 to 2023", "2024 to 2026"


def build() -> dict:
    tracks: dict[str, list] = defaultdict(list)
    info: dict[str, dict] = {}
    for r in rows("benchmark_records.csv"):
        keep = r["in_eci"] == "True" and not r["superseded_by"] and int(r["n_scores"]) >= MIN_SCORES
        if keep and r["published"] >= FIRST:
            # Models released before the benchmark count from the day it was published.
            tracks[r["benchmark"]].append([max(r["date"], r["published"]), max(0.0, float(r["progress"]))])
            info[r["benchmark"]] = r
    names = sorted(tracks, key=lambda n: info[n]["published"])
    today = max(r["last_tested"] for r in info.values())
    solved = {n: next((d for d, v in tracks[n] if v >= SOLVED), None) for n in names}
    years = {n: (mint.iconic._x(solved[n]) - mint.iconic._x(info[n]["published"])) for n in names if solved[n]}
    cohorts = {c: [n for n in names if a <= info[n]["published"][:4] <= b] for c, (a, b) in ((c, c.split(" to ")) for c in (OLD, NEW))}

    panel = mint.iconic.stripes(
        {n.replace("-Private", ""): tracks[n] for n in names},
        start={n.replace("-Private", ""): info[n]["published"] for n in names},
        # A solved benchmark stays solved; an unsolved one is only known up to its last test.
        end={n.replace("-Private", ""): today if solved[n] else info[n]["last_tested"] for n in names},
        vmin=0.0, vmax=1.0, ramp="ember", key=("Chance", "Ceiling"),
        threshold=SOLVED, threshold_label="80% solved",
        cohorts={c: [n.replace("-Private", "") for n in m] for c, m in cohorts.items()},
        aside={n.replace("-Private", ""): ("at launch" if years[n] < 0.05 else f"{years[n]:.1f} yr") if n in years else "not yet" for n in names},
        aside_label="Time to 80%", label_at="start",
    )
    med = {q["item"]: q["value"] for q in panel.quantities if "item" in q}
    # The exact recent median moves between 0.4 and 0.9 years with the inclusion rule; "under
    # one" holds for every cutoff from 10 to 40 scored models.
    assert med[NEW] < 1.0 < med[OLD]
    card = mint.poster(
        f"AI benchmarks used to last {med[OLD]:.1f} years. Now half are solved in under one.",
        panel,
        kicker="Benchmarks / time to saturation",
        subtitle=(
            f"{len(names)} benchmarks, each lit from the day it was published. Colour is the best score so far, "
            "from chance to the ceiling; the tick marks 80% of the way."
        ),
        source=credit("benchmark_records.csv") + f". Benchmarks with {MIN_SCORES} or more scored models. Medians include "
        "unsolved rows; a benchmark an earlier model already solved counts as zero. Rows end at the last test.",
        aspect="portrait", style="starlight", strict_claims=True,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
