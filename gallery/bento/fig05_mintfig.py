"""mintfig on its own board: every count is read from the package, the bench rates from the submissions.

One ``mint.bento`` call. The two pictures are ``draw`` tiles: functions that get the board and the tile.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from iconic._common import rows

import mintfig as mint
from mintfig.mcp_server import _tool_definitions
from mintfig.specs import JOURNALS
from mintfig.themes import THEMES

from ._board import OUT_DIR, PX, Board, Tile, ramp

STEM = "05_mintfig"
MINT = ("#2FE0C2", "#5BE59A", "#C8F169")
FORMS = ("compare", "trend", "change", "distribution", "histogram", "relate", "share", "matrix", "forest",
         "table", "card", "waterfall", "timeline", "flow")
DOTS = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (0, 3), (1, 3))  # places of the eight dots of a braille character
BENCH = Path(__file__).resolve().parents[2] / "evals" / "figure_bench" / "leaderboard" / "submissions"
ARMS = {"mintfig": "mintfig", "Matplotlib + check": "matplotlib_hook", "Matplotlib, coached": "matplotlib_coached",
        "Matplotlib": "matplotlib_plain"}


def first_try() -> dict[str, float]:
    """Share of the 98 bench figures free of layout defects when first submitted."""
    read = {name: json.loads((BENCH / f"v01_all100_{arm}_sonnet55.json").read_text()) for name, arm in ARMS.items()}
    return {name: run["provenance"]["first_submission_clean_rate"] / 100 for name, run in read.items()}


def terminal(b: Board, t: Tile) -> None:
    """A window with the dots mintfig prints: each character holds a 2 by 4 grid of them."""
    stars = [(float(r["bp_rp"]), float(r["abs_g_mag"])) for r in rows("gaia_100pc.csv")]
    x, y = np.array([(c, -m) for c, m in stars if -0.6 <= c <= 4.6 and m <= 16.5])[::12].T
    chart = mint.relate(x, y, x_label="Color", y_label="Brightness")
    chart.spec["fit"] = False  # the terminal draws a fit line unless told not to; these stars follow no line
    printed = mint.explain("Stars", chart).to_terminal(width=52, high_res=True)
    cells = [[ord(ch) - 0x2800 for ch in line if 0x2800 <= ord(ch) <= 0x28FF] for line in printed.splitlines()]
    cells = [line for line in cells if line]
    on = [(2 * i + dx, 4 * j + dy) for j, line in enumerate(cells) for i, bits in enumerate(line)
          for (dx, dy), bit in zip(DOTS, (1, 2, 4, 8, 16, 32, 64, 128)) if bits & bit]
    x_at, y_at = np.array(on, float).T
    b.text(t.x + 26, t.y + 44, "Figures in a plain terminal", 28, weight="semibold", within=t)
    b.text(t.x + 26, t.y + 73, f"{len(x):,} nearby stars, printed as text", 20, b.muted, within=t)
    x_at, y_at = x_at - x_at.min(), y_at - y_at.min()
    step = min((t.w - 60) / x_at.max(), (t.h - 130) / y_at.max())
    left, top = t.cx - step * x_at.max() / 2, t.y + 92 + (t.h - 116 - step * y_at.max()) / 2
    b.ax.scatter(left + x_at * step, top + y_at * step, s=(0.72 * step * PX) ** 2,
                 c=ramp(MINT, x_at / x_at.max()), lw=0, zorder=3)


def looks(b: Board, t: Tile) -> None:
    """Every theme as a small card on its own background, in its own colors."""
    b.text(t.x + 26, t.y + 44, f"{len(THEMES)} looks", 28, weight="semibold", within=t)
    b.text(t.x + 26, t.y + 73, "Each with its own paper and colors", 20, b.muted, within=t)
    across, gap = 5, 12
    w = (t.w - 52 - gap * (across - 1)) / across
    h = (t.h - 118 - gap * 3) / 4
    for i, theme in enumerate(THEMES.values()):
        x, y = t.x + 26 + (i % across) * (w + gap), t.y + 96 + (i // across) * (h + gap)
        b.box(x, y, w, h, theme.background, 8, edge="#3A3A40", z=3)
        colors = theme.series_colors[:4]
        for k, (color, tall) in enumerate(zip(colors, (0.42, 0.66, 0.54, 0.8))):
            bar = (w - 28) / len(colors)
            b.box(x + 14 + k * bar + 2, y + h - 7 - tall * (h - 14), bar - 4, tall * (h - 14), color, 2, z=4)


def build(out_dir: Path = OUT_DIR) -> dict:
    widths = {JOURNALS[k].display_name.split(" (")[0].removesuffix(" Portfolio").removesuffix(" Press"): JOURNALS[k].widths_mm["full"]
              for k in ("nature", "science", "cell", "pnas", "neurips")}
    card = mint.bento(
        [
            {"kind": "title", "text": "mintfig", "label": "Gives your coding agent an eye for figures", "size": [6, 3]},
            {"value": str(len(FORMS)), "label": "kinds of figure", "size": [2, 3]},
            {"value": str(len(_tool_definitions())), "label": "tools agents can call", "size": [2, 3]},
            {"value": str(len(JOURNALS) - 2), "label": "journal page sizes", "size": [2, 3]},  # less social and screen
            {"kind": "draw", "draw": terminal, "size": [6, 5]},
            {"kind": "bars", "title": "Clean on the first try", "note": "Share of 98 test figures with no layout defects",
             "values": first_try(), "fmt": ".0%", "size": [6, 5]},
            {"kind": "draw", "draw": looks, "size": [5, 4]},
            {"kind": "bars", "title": "Sized to the millimeter", "note": "Full page width, mm", "values": widths, "fmt": ".0f", "size": [4, 4]},
            {"kind": "text", "text": "Say the finding. Get the figure.", "size": [3, 4]},
        ],
        accent=MINT,
        source="figure-bench v0.1: synthetic tasks, one AI model, one run each; mintfig’s author wrote the test. Stars: ESA/Gaia/DPAC.",
    )
    assert card.ship and not card.issues and not card.advisories, (card.issues, card.advisories)
    print(f"OK  {STEM}.png")
    return card.save(out_dir / f"{STEM}.png")


if __name__ == "__main__":
    build()
