"""Hand-placed boards: the canvas behind ``mint.bento``, plus an audited save.

Start with ``mint.bento(tiles)`` (see ``fig04_one_call.py``). Use this canvas when you want to place
every mark yourself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mintfig as mint
from mintfig._board import PX, Tile, W, iso, ramp
from mintfig._board import Board as Canvas

__all__ = ["OUT_DIR", "PX", "Board", "Tile", "W", "iso", "ramp"]
OUT_DIR = Path(__file__).resolve().parents[1] / "output" / "bento"


class Board(Canvas):
    def ship(self, stem: str, source: str, out_dir: Path = OUT_DIR) -> dict[str, Any]:
        """Print the source line, audit at slide width, and save ``<stem>.png``."""
        page = Tile(0, 0, W, self.h)
        self.text(self.gap + 8, self.h - 17, source, 18, self.muted, weight="regular", within=page)
        report = mint.check(self.fig, width="slide", dpi=100)
        assert report["ship"] and not report["issues"], f"{stem}: {report['issues']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stem}.png"
        self.fig.savefig(path, dpi=400 / 3, facecolor=self.ground)
        print(f"OK  {path.name}")
        return {"path": str(path), "ship": True}
