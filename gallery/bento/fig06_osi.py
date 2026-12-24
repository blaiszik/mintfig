"""Open Scientific Intelligence on one board, in the lab's own navy, periwinkle and cream.

Every number is copied from its public site, https://scientificintelligence.org, on the date in the
source line. The tiles are placed by hand, but the charts are the ones ``mint.bento`` draws.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Polygon
from matplotlib.path import Path

from mintfig.bento import KINDS, STYLES, _Pen

from ._board import PX, Board, Tile

STEM = "06_osi"
BLUE = ("#6C81D4", "#8AA0E6", "#C9D3FA")
DAWN = ("#8AA0E6", "#B4C1F2", "#F3E4C8")
CREAM = "#F3E4C8"
SILVER = ("#8F9CC6", "#F1F3FD")
PETALS = (CREAM, "#8AA0E6", "#A9B8EE", "#7389D8", "#9AACE9")  # clockwise from the top
PROJECTS = {"2023": 14, "2024": 34, "2025": 120, "2026": 184}
ERROR = {"With UDisp": 6.93, "Standard D4": 7.13, "No correction": 8.55}  # weighted average, kcal/mol


def star(b: Board, t: Tile, cx: float, cy: float, r: float) -> None:
    """Five rhombs around a point, glowing."""
    at = lambda deg: r * np.array([np.sin(np.radians(deg)), -np.cos(np.radians(deg))])
    petals = [np.array([(0, 0), at(a - 36), at(a - 36) + at(a + 36), at(a + 36)]) + (cx, cy) for a in range(0, 360, 72)]
    paths = [Path(np.vstack([p, p[:1]]), closed=True) for p in petals]
    b.glow(paths, ("#6C81D4", "#8AA0E6", "#A9B8EE"), t, blur=46, strength=0.75)
    for petal, color in zip(petals, PETALS):
        b.ax.add_patch(Polygon(petal, fc=color, ec=b.fill, lw=4 * PX, joinstyle="round", zorder=4))


def neurons(b: Board, t: Tile) -> None:
    """All 3,072 as dots, the six lit."""
    b.text(t.x + 26, t.y + 46, "Can switching off six neurons fix an AI model?", 28, weight="semibold", within=t)
    b.text(t.x + 26, t.y + 76, "Six of 3,072, places illustrative. An open project.", 20, b.muted, within=t)
    cols, rows = 96, 32
    step = min((t.w - 52) / cols, (t.h - 122) / rows)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(cols), np.arange(rows)))
    lit = np.isin(y * cols + x, [5 * cols + 71, 9 * cols + 17, 14 * cols + 52, 20 * cols + 84, 23 * cols + 33, 27 * cols + 62])
    px, py = t.cx + (x - (cols - 1) / 2) * step, t.y + 104 + (y + 0.5) * step
    b.ax.scatter(px[~lit], py[~lit], s=(0.5 * step * PX) ** 2, color="#55659F", lw=0, zorder=3)
    b.glow([Path.circle((u, v), 9) for u, v in zip(px[lit], py[lit])], (CREAM, CREAM), t, blur=9, strength=1.5)
    b.ax.scatter(px[lit], py[lit], s=(1.5 * step * PX) ** 2, color="#FFF6E3", lw=0, zorder=4)


def build() -> dict:
    b = Board(cols=20, rows=12, ground="#0C1122", tile="#161F3C", ink="#FFFFFF", muted="#A9B4D8", radius=28)
    look = {**STYLES["keynote"], "accent": BLUE, "flat": "#A9B8EE", "stat": SILVER, "gray": "#7C88B0", "pale": "#263156", "muted": b.muted}
    pen = _Pen(b, look)

    def put(place: tuple, kind: str = "stat", **spec) -> None:
        KINDS[kind][0](pen, b.tile(*place), spec)

    t = b.tile(0, 0, 13, 5)
    star(b, t, t.right - 232, t.y + t.h / 2 + 12, 118)
    b.text(t.x + 50, t.y + 128, "Open Scientific", 92, "#FFFFFF", weight="bold", within=t)
    b.text(t.x + 50, t.y + 226, "Intelligence", 92, DAWN, weight="bold", within=t)
    b.text(t.x + 52, t.y + 296, "A frontier research lab, built in the open.", 30, within=t)
    b.text(t.x + 52, t.y + 338, "Scientists, engineers, agents and you.", 26, b.muted, within=t)

    put((13, 0, 7, 5), "columns", title="Every hackathon has been bigger", note="Projects entered each year", values=PROJECTS)
    neurons(b, b.tile(0, 5, 8, 4))
    put((8, 5, 3, 4), above="In October 2026", value="634", label="people came to build")
    put((11, 5, 3, 2), value="207", label="teams")
    put((11, 7, 3, 2), value="184", label="entries")
    put((14, 5, 6, 4), "bars", title="One small formula for a faint pull", note="Weighted average error on chemical reactions, kcal/mol", values=ERROR, fmt=".2f")

    put((0, 9, 5, 3), value="291,977", label="metal sites in enzymes searched for new catalysts", accent=True)
    put((5, 9, 4, 3), value="56", above="A century of chemistry from", label="scanned books, now searchable")
    put((9, 9, 5, 3), value="9% → 56%", label="physics simulations an AI wrote right on its first try")
    t = b.tile(14, 9, 6, 3)
    for i, (line, note) in enumerate((("A person is responsible.", "Every agent has a named one."),
                                      ("Someone else checks.", "Never the author alone."),
                                      ("The record stays.", "Failures included."))):
        y = t.y + 52 + i * 70
        b.box(t.x + 28, y - 22, 5, 52, PETALS[i], 2.5, z=3)
        b.text(t.x + 50, y, line, 26, weight="semibold", within=t)
        b.text(t.x + 50, y + 27, note, 20, b.muted, within=t)
    return b.ship(STEM, "scientificintelligence.org, retrieved 2026-12-24. The 2026 bar counts entries. Hackathon results are the teams’ own reports.")


if __name__ == "__main__":
    build()
