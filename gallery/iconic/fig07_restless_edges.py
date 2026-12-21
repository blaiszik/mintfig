"""Starfield as a map: a year of earthquakes draws the plate boundaries by itself.

``equal=True, frame=False`` turns the cloud into a map, and ``value=`` colours each point
by a third measure. Use it for sightings, sensors, stores: anything with a place.
"""

from __future__ import annotations

import mintfig as mint

from ._common import credit, rows, ship

STEM = "07_restless_edges"
DEPTH_RAMP = ["#FFE9A8", "#FFB347", "#F2705A", "#B83F8F", "#6A4BC9", "#4AA8FF"]


def build() -> dict:
    data = rows("earthquakes_2026.csv")
    depth = [float(r["depth_km"]) for r in data]
    great = sum(float(r["magnitude"]) >= 7 for r in data)
    card = mint.poster(
        f"{len(data):,} earthquakes in one year draw the edges of the plates",
        mint.iconic.starfield(
            [(float(r["lon"]) - 20) % 360 + 20 for r in data],  # cut the map in Africa, not the Pacific
            [float(r["lat"]) for r in data],
            value=depth, value_name="depth", value_unit="km", vmin=0, vmax=620, ramp=DEPTH_RAMP,
            size_by=[float(r["magnitude"]) for r in data], size=1.6, equal=True, frame=False,
            key=["surface", "600 km down"],
        ),
        kicker="Earthquakes / 1 January to 20 December 2026",
        subtitle=f"Every quake of magnitude 4.5 or more, {great} of them 7 or stronger. Colour is depth: "
                 "sinking plates show as bands that run from gold to blue.",
        source=credit("earthquakes_2026.csv") + ".",
        aspect="square", style="starlight", strict_claims=True, panel_titles=False,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
