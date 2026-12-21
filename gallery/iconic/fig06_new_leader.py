"""A poster around a standard form: who leads an index on the day a new model lands.

Use it when the news is one number and its margin. Any ``mint.compare`` panel takes the
poster layout, so the plainest chart still gets the large type and the hero zone.
"""

from __future__ import annotations

import mintfig as mint
from mintfig.themes import get_theme

from ._common import ship

STEM = "06_new_leader"
# Artificial Analysis Intelligence Index v5.1 as printed in Anthropic's launch post of
# 2026-12-21 (highest effort setting per model). Typed in, not fetched: Artificial Analysis
# does not license its site data for reuse, so only these cited values are kept here.
SCORES = {
    "Claude Opus 5.6": 65, "Claude Fable 5.2": 62, "GPT-6.3 Astra": 61, "Claude Sonnet 5.6": 59,
    "Gemini 4 Neon": 59, "Claude Opus 5.5": 55, "Claude Sonnet 5.5": 52,
}


def build() -> dict:
    (first, top), (second, next_best) = sorted(SCORES.items(), key=lambda kv: -kv[1])[:2]
    card = mint.poster(
        f"{first} leads the Artificial Analysis index with {top}, against {next_best} for {second}",
        mint.compare(SCORES, highlight=first, label="Artificial Analysis Intelligence Index v5.1"),
        kicker="Frontier models / 21 December 2026",
        subtitle=f"Claude Sonnet 5.6, released the same day, scores {SCORES['Claude Sonnet 5.6']}. Each model is shown at its highest effort setting.",
        source="Artificial Analysis Intelligence Index v5.1, as reported by Anthropic in its launch post, "
        "anthropic.com/news/claude-opus-5-6. Selected models; GPT-Ada is not in that table.",
        colors={first: get_theme("monograph").series_colors[1]}, aspect="square", style="monograph", strict_claims=True,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
