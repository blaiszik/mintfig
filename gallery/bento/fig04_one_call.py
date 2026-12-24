"""The same look from one call: ``mint.bento`` packs the tiles, sizes the text and audits the board.

Start here. Swap ``style`` for ``"sheet"`` or ``"dashboard"`` and nothing else has to change.
"""

from __future__ import annotations

from collections import Counter

from iconic._common import credit, rows

import mintfig as mint

from ._board import OUT_DIR

STEM = "04_one_call"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def build(style: str = "keynote", out_dir=OUT_DIR) -> dict:
    quakes = [(r["time"], float(r["depth_km"]), float(r["magnitude"])) for r in rows("earthquakes_2026.csv")]
    n, last = len(quakes), max(t for t, *_ in quakes)
    energy = sorted((10 ** (1.5 * m) for *_, m in quakes), reverse=True)
    depth = Counter("0–70 km" if d < 70 else "70–300 km" if d < 300 else "300+ km" for _, d, _ in quakes)
    month = Counter(int(t[5:7]) for t, *_ in quakes)
    big = [m for *_, m in quakes if m >= 6]
    ten = sum(energy[:10]) / sum(energy)
    card = mint.bento(
        [
            {"kind": "title", "text": f"{n:,} earthquakes", "size": [8, 3],
             "label": f"magnitude 4.5 and up, 1 January to {int(last[8:10])} December 2026"},
            {"value": f"{max(m for *_, m in quakes):.1f}", "above": "Up to magnitude", "size": [2, 3]},
            {"value": f"{n / len({t[:10] for t, *_ in quakes}):.0f}", "above": "About", "label": "every day", "size": [2, 3]},
            {"kind": "columns", "title": "No month was quiet", "note": "Earthquakes a month, December to date",
             "values": {MONTHS[k - 1]: v for k, v in sorted(month.items())}, "size": [6, 4]},
            {"kind": "ring", "title": "Ten quakes, most of the energy", "note": "Share of the year’s total",
             "values": {"Largest ten": ten, "All others": 1 - ten}, "size": [6, 4]},
            {"kind": "bars", "title": "Most start near the surface", "note": "Earthquakes by depth",
             "values": {k: depth[k] for k in ("0–70 km", "70–300 km", "300+ km")}, "size": [5, 4]},
            {"kind": "waffle", "title": f"{sum(m >= 7 for m in big)} of {len(big)} strong ones reached 7",
             "note": "One square is one quake of magnitude 6 or more",
             "value": sum(m >= 7 for m in big), "total": len(big), "size": [4, 4]},
            {"value": f"{sum(m >= 5 for *_, m in quakes):,}", "label": "reached magnitude 5", "accent": True, "size": [3, 4]},
        ],
        style=style, source=credit("earthquakes_2026.csv") + ". Energy scales as 10 to the power 1.5 × magnitude.",
    )
    assert card.ship and not card.issues and not card.advisories, (card.issues, card.advisories)
    print(f"OK  {STEM}.png")
    return card.save(out_dir / f"{STEM}.png")


if __name__ == "__main__":
    build()
