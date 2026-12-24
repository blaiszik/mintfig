"""Dark keynote board: one glowing hero chart, ringed by single facts.

Use it to open a talk or a launch when one dataset gives you many good numbers.
"""

from __future__ import annotations

import numpy as np
from iconic._common import credit, rows
from matplotlib.path import Path

import mintfig as mint

from ._board import PX, Board, Tile, ramp

STEM = "01_night_board"
SILVER = ("#8E8E96", "#F2F2F7")
SPECTRUM = ("#4FA8FF", "#8F7BFF", "#E05BD0", "#FF5A5F", "#FF9F43")
SUN = (0.82, 4.67)  # BP - RP and absolute G magnitude of the Sun (Casagrande & VandenBerg 2018)


def build() -> dict:
    data = np.array([(float(r["bp_rp"]), float(r["abs_g_mag"])) for r in rows("gaia_100pc.csv")])
    color, mag = data[(data[:, 0] >= -0.6) & (data[:, 0] <= 4.6) & (data[:, 1] <= 16.5)].T  # as in the star atlas
    n = len(color)
    # Gaia's own white dwarf cut (Gaia Collaboration, Babusiaux et al. 2018) and an M0 color.
    white = mag > 10 + 2.6 * color
    red = (color >= 1.84) & ~white
    giant = (color > 0.95) & (mag < 4.0)
    brighter = mag < SUN[1]
    twins = (abs(color - SUN[0]) < 0.05) & (abs(mag - SUN[1]) < 0.2)
    span = 10 ** (0.4 * (mag.max() - mag.min()))

    b = Board(cols=20, rows=12, ground="#1B1B1D", tile="#000000", ink="#FFFFFF", muted="#A1A1AA", radius=30)

    # Title: white letters with the spectrum glowing behind them.
    t = b.tile(3, 0, 14, 3)
    size, base = 104, t.y + t.h / 2 + 37
    word = f"{n:,} nearby stars"
    path = b.outline(word, t.cx, base, size, ha="center")
    ends = path.get_extents()
    halo = Tile(ends.x0 - 90, t.y, ends.x1 - ends.x0 + 180, t.h)
    b.glow([path], SPECTRUM, halo, blur=34, strength=1.5)
    b.glow([path], SPECTRUM, halo, blur=9, strength=1.1)
    b.text(t.cx, base, word, size, "#FFFFFF", weight="bold", ha="center", within=t)

    # Hero: color against brightness, each star in its own color.
    t = b.tile(3, 3, 14, 6)
    x0, x1, y0, y1 = t.x + 70, t.right - 60, t.y + 46, t.bottom - 58
    px = x0 + (color - (-0.6)) / 5.2 * (x1 - x0)
    py = y0 + (mag - (-0.7)) / 17.2 * (y1 - y0)
    stellar = mint.iconic.RAMPS["stellar"][::-1]
    tint = ramp(stellar, (color + 0.6) / 5.2)
    b.ax.scatter(px, py, s=16, c=tint, alpha=0.035, lw=0, zorder=2, rasterized=True)
    b.ax.scatter(px, py, s=1.0, c=tint, alpha=0.8, lw=0, zorder=3, rasterized=True)
    for name, note, cx, cy in (
        ("Giants", "swollen old stars", 0.42, 0.10), ("Main sequence", "burning hydrogen", 0.62, 0.36),
        ("White dwarfs", "burnt-out cores", 0.455, 0.86),
    ):
        lx, ly = x0 + cx * (x1 - x0), y0 + cy * (y1 - y0)
        b.text(lx, ly, name, 25, weight="semibold", within=t)
        b.text(lx, ly + 28, note, 20, b.muted, within=t)
    b.text(t.x + 34, t.y + 50, "Brighter ↑", 20, b.muted, within=t)
    b.text(t.x + 34, t.bottom - 30, "Bluer, hotter", 20, "#A9C4FF", within=t)
    b.text(t.right - 34, t.bottom - 30, "Redder, cooler", 20, "#F07F45", ha="right", within=t)

    def fact(place: tuple, value: str, label: str, above: str | None = None, big: float = 74) -> Tile:
        t = b.tile(*place)
        lines = [(above, 23, "medium", b.ink)] if above else []
        lines += [(value, big, "bold", SILVER)] + [(s, 23, "medium", b.ink) for s in label.split("\n")]
        b.stack(t, lines)
        return t

    fact((0, 0, 3, 3), "326", "light-years, the edge\nof the sample", "Out to", 92)
    fact((17, 0, 3, 3), f"{span / 1e6:.0f}M×", "from the faintest\nto the brightest", big=92)

    # Red dwarfs: a hundred stars, colored by share.
    t = b.tile(0, 3, 3, 4)
    share = round(100 * red.mean())
    step = 19.5
    for i in range(100):
        b.ax.scatter(t.cx + (i % 10 - 4.5) * step, t.y + 38 + (i // 10) * step, s=80 * PX**2,
                     color="#FF8A4C" if i < share else "#3A3A40", lw=0, zorder=3)
    b.stack(t, [(f"{share}%", 46, "bold", ("#FF6A3D", "#FFC27A")), ("are red dwarfs", 23, "medium", b.ink)],
            cy=t.bottom - 58)

    fact((0, 7, 3, 2), f"{white.sum():,}", "white dwarfs", big=66)
    fact((17, 3, 3, 2), f"1 in {n / giant.sum():.0f}", "is a giant", big=66)

    # The Sun, among its neighbors.
    t = b.tile(17, 5, 3, 4)
    disk = Tile(t.x, t.y, t.w, t.h)
    sun = Path.circle((t.cx, t.y + 98), 44)
    b.glow([sun], ("#FFC65C", "#FFB13D"), disk, blur=24, strength=1.3)
    b.ax.scatter([t.cx], [t.y + 98], s=(88 * PX) ** 2, color="#FFE9B8", lw=0, zorder=4)
    b.stack(t, [(f"{100 * (1 - brighter.mean()):.0f}%", 58, "bold", ("#FFB13D", "#FFE9B8")),
                ("are fainter", 23, "medium", b.ink), ("than the Sun", 23, "medium", b.ink)], cy=t.bottom - 78)

    # Bottom row: the color census, drawn as a histogram that keeps each bin's own color.
    t = b.tile(6, 9, 8, 3)
    counts, edges = np.histogram(color, bins=np.linspace(-0.5, 4.3, 49))
    bx0, bx1, floor = t.x + 34, t.right - 34, t.bottom - 28
    bw = (bx1 - bx0) / len(counts)
    for i, c in enumerate(counts):
        h = max(3, c / counts.max() * 142)
        b.box(bx0 + i * bw + 1.5, floor - h, bw - 3, h, ramp(stellar, float(edges[i] + 0.65) / 5.2), 4, z=3)
    b.text(t.x + 34, t.y + 48, "Counted by color", 27, weight="semibold", within=t)
    b.text(t.x + 34, t.y + 78, "Most neighbors glow orange", 21, b.muted, within=t)

    fact((0, 9, 3, 3), f"{10 ** (0.4 * (SUN[1] - mag.min())):.0f}×", "the Sun’s light", "The brightest gives")
    fact((3, 9, 3, 3), f"{twins.sum()}", "match the Sun’s color\nand brightness")
    t = b.tile(14, 9, 6, 3)
    dimmer = 10 ** (0.4 * (np.median(mag) - SUN[1]))
    b.stack(t, [("The typical neighbor gives", 27, "semibold", b.ink), (f"1/{dimmer:.0f}", 96, "bold", SPECTRUM),
                ("of the Sun’s light", 27, "semibold", b.ink)])
    return b.ship(STEM, credit("gaia_100pc.csv") + ". Brightness in Gaia’s G band; matches are within 0.2 magnitudes and 0.05 in color. "
                  "A random sample of well-measured stars, not a complete census.")


if __name__ == "__main__":
    build()
