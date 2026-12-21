"""Stripes as a build-out: each row is a site, and it lights up as its power arrives.

Use it for anything that ramps on its own schedule: factories, launches, regions.
"""

from __future__ import annotations

import mintfig as mint

from ._common import credit, rows, ship

STEM = "08_power_on"
TODAY, START, BIG = "2026-12-21", "2023-06-01", 200.0
WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four"}


def build() -> dict:
    sites: dict[str, list[list]] = {}
    for r in rows("ai_data_centers.csv"):  # the source also lists planned steps: keep what has happened
        if r["date"] <= TODAY:
            sites.setdefault(r["site"], []).append([max(r["date"], START), float(r["power_mw"])])
    crossed = {n: next((d for d, mw in t if mw >= BIG), None) for n, t in sites.items()}
    big = {n: d for n, d in crossed.items() if d}
    early = sum(d <= "2025-01-01" for d in big.values())
    now = sum(t[-1][1] for t in sites.values()) / 1000
    then = sum(max((mw for d, mw in t if d <= "2024-01-01"), default=0.0) for t in sites.values()) / 1000
    shown = {n: [p for p in sites[n] if p[1] > 0] for n in sorted(big, key=lambda n: (big[n], n))}
    card = mint.poster(
        f"{WORDS[early]} AI data centres had reached {BIG:.0f} MW when 2025 began. Now {len(big)} have",
        mint.iconic.stripes(
            shown, end=TODAY, vmin=0, vmax=1700, ramp="ember", gap=0.22, label_at="start", threshold=BIG,
            key=("0 MW", "1,700 MW"), label="Power each site can draw", unit="MW", fmt=",.0f",
        ),
        kicker="AI data centres / power switched on",
        subtitle=f"All {len(big)} are shown, lit from the day power arrived. Every site Epoch AI tracks, together: "
                 f"{then:.1f} gigawatts at the start of 2024, {now:.0f} today.",
        source=credit("ai_data_centers.csv") + ". Estimates from permits and satellite images; not every site is tracked.",
        aspect="portrait", style="starlight", panel_titles=False,
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
