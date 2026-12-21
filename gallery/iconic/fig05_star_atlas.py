"""Starfield at scale: 40,000 real stars draw the Hertzsprung-Russell diagram.

The same form as the compute figure, with colour following a physical quantity instead of
a record. Use it for any dense cloud whose shape is the finding.
"""

from __future__ import annotations

import mintfig as mint

from ._common import credit, rows, ship

STEM = "05_star_atlas"


def build() -> dict:
    data = [(float(r["bp_rp"]), float(r["abs_g_mag"])) for r in rows("gaia_100pc.csv")]
    data = [(c, m) for c, m in data if -0.6 <= c <= 4.6 and -1 <= m <= 16.5]
    card = mint.poster(
        f"Plot {round(len(data), -3):,} nearby stars by colour and brightness, and their life story appears",
        mint.iconic.starfield(
            [c for c, _ in data], [m for _, m in data], invert_y=True, color_by="x",
            ramp=list(reversed(mint.iconic.RAMPS["stellar"])),
            captions=[[2.95, 6.6, "Main sequence\nburning hydrogen"], [2.05, 0.4, "Giants\nswollen old stars"],
                      [1.5, 11.9, "White dwarfs\nburnt-out cores"]],
            x_label="Colour index, BP − RP (blue stars left, red stars right)",
            label="Absolute magnitude, G (brighter is up)",
        ),
        kicker="Gaia DR3 / within 100 parsecs",
        subtitle=f"A random sample of {len(data):,} well-measured stars, each tinted by its own colour from blue-hot to red-cool.",
        source=credit("gaia_100pc.csv") + ".",
        aspect="portrait", style="starlight", strict_claims=True,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
