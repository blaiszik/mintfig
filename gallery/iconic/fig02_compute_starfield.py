"""Starfield with a record trail: 76 years of training compute.

Use it when hundreds of dated points span many orders of magnitude and the story is the
leading edge. Every point stays visible; only the ones that set a record are lit.
"""

from __future__ import annotations

import mintfig as mint

from ._common import credit, rows, ship

STEM = "02_compute_starfield"
SINCE = "2010-01-01"
LABELS = {
    "Theseus": "Theseus, 1950", "Perceptron Mark I": "Perceptron", "LSTM": "LSTM",
    "AlphaGo Lee": "AlphaGo Lee", "GPT-3 175B (davinci)": "GPT-3",
    "GPT-4 (Mar 2023)": "GPT-4", "GPT-6 Astra": "GPT-6 Astra",
}


def build() -> dict:
    data = rows("training_compute.csv")
    panel = mint.iconic.starfield(
        [r["date"] for r in data], [float(r["flop"]) for r in data], names=[r["model"] for r in data],
        log_y=True, record="max", fit_from=SINCE, label_points=LABELS,
        label="Training compute (FLOP, log scale)",
    )
    facts = {q["name"]: q["value"] for q in panel.quantities}
    first = min(r["date"] for r in data)[:4]
    card = mint.poster(
        f"The compute behind record AI models has grown {facts['a year']:.1f}× a year since {SINCE[:4]}",
        panel,
        kicker="Training compute / 1950 to 2026",
        subtitle=(
            f"{len(data):,} models since {first}. Gold marks each model trained with more compute than any before it; "
            f"together they span {facts['orders of magnitude']} orders of magnitude."
        ),
        source=credit("training_compute.csv") + ". Many recent values are estimates.",
        aspect="square", style="starlight", strict_claims=True,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
