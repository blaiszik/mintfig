"""Mechanism: a notebook sketch of a system whose parts are drawn to scale.

Use it to explain any pipeline where one stage is far bigger than the reader expects.
Counts come from the model's published shape, so nothing here is downloaded.
"""

from __future__ import annotations

import mintfig as mint

from ._common import ship

STEM = "09_inside_gpt2"
VOCAB, CONTEXT, WIDTH, LAYERS = 50257, 1024, 768, 12  # GPT-2 small


def build() -> dict:
    embeddings = (VOCAB + CONTEXT) * WIDTH
    attention = LAYERS * ((WIDTH * 3 * WIDTH + 3 * WIDTH) + (WIDTH * WIDTH + WIDTH))
    neurons = LAYERS * ((WIDTH * 4 * WIDTH + 4 * WIDTH) + (4 * WIDTH * WIDTH + WIDTH))
    norms = (2 * LAYERS + 1) * 2 * WIDTH
    total = embeddings + attention + neurons + norms
    block = f"block, repeated {LAYERS} times"
    card = mint.poster(
        "GPT-2 keeps twice as many weights in its neurons as in its attention",
        mint.iconic.mechanism(
            [
                {"name": "tokens", "shape": "stack", "note": f"up to {CONTEXT:,}", "count": 6, "lit": [5], "color": "blue"},
                {"name": "embeddings", "shape": "dots", "value": embeddings, "note": f"{embeddings / 1e6:.1f} million"},
                {"name": "attention", "shape": "dots", "value": attention, "note": f"{attention / 1e6:.1f} million",
                 "group": block, "color": "blue"},
                {"name": "neurons", "shape": "dots", "value": neurons, "note": f"{neurons / 1e6:.1f} million",
                 "group": block, "color": "red"},
                {"name": "next token", "shape": "node", "text": "“cat”"},
            ],
            per=1e5, per_label="weights", label="Weights",
        ),
        kicker="inside a small language model",
        subtitle=f"Every dot is 100,000 trained weights, {total / 1e6:.0f} million in all.",
        source="Counted from the published GPT-2 small shape: Radford et al. 2019, 12 layers, width 768.",
        aspect="landscape", style="fieldnotes", panel_titles=False,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
