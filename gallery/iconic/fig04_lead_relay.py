"""Relay: who held the lead, for how long, and how often it changed hands.

Use it for any record that passes between a few holders: leaderboards, market share, speed
or altitude records. Colour is the holder, the top edge is the level.
"""

from __future__ import annotations

import mintfig as mint

from ._common import credit, manifest, rows, ship

STEM = "04_lead_relay"
START = "2023-03-14"  # GPT-4
LABELS = {"GPT-4 (Mar 2023)": "GPT-4", "Claude 3 Opus": "Claude 3 Opus", "o1": "o1",
          "Gemini 2.5 Pro (Mar 2025)": "Gemini 2.5 Pro", "Gemini 3 Pro": "Gemini 3 Pro",
          "GPT-5.2 Pro": "GPT-5.2 Pro", "Claude Fable 5": "Claude Fable 5",
          "GPT-6 Astra": "GPT-6 Astra", "GPT-Ada": "GPT-Ada"}


def build() -> dict:
    steps, best = [], float("-inf")
    for r in sorted(rows("eci_scores.csv"), key=lambda r: (r["date"], float(r["eci"]))):
        if r["date"] >= START and float(r["eci"]) > best:
            best = float(r["eci"])
            steps.append([r["date"], r["organization"], best, r["model"]])
    panel = mint.iconic.relay(
        steps, end=manifest()["retrieved_at"], label_points=LABELS, label="Epoch Capabilities Index",
    )
    held = {q["item"]: q["value"] for q in panel.quantities if q["name"] == "longest stretch"}
    top = max(held, key=held.get)
    rival = max((h for h in held if h != top), key=held.get)
    hands = next(q["value"] for q in panel.quantities if q["name"] == "changed hands")
    card = mint.poster(
        f"On Epoch’s index, the AI lead has changed hands {hands} times since GPT-4",
        panel,
        kicker="Frontier models / who is in front",
        subtitle=(
            f"Each step is one of the {len(steps)} models that set a new high at release. The top edge is its score; "
            f"the colour is the lab. No rival to {top} has led for more than {held[rival]} days."
        ),
        source=credit("eci_scores.csv") + ". Leads use point estimates; many are smaller than their intervals. "
        "Claude Opus 5.6 and Sonnet 5.6, released on the retrieval date, are not scored yet.",
        aspect="square", style="monograph", strict_claims=True,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
