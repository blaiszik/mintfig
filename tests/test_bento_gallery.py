"""The bento boards build from vendored data, pass the audit, and refuse text that will not fit."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
if str(GALLERY) not in sys.path:
    sys.path.insert(0, str(GALLERY))


@pytest.mark.parametrize("module", ["fig01_night_board", "fig02_spec_sheet", "fig03_power_dashboard"])
def test_bento_boards_ship(module: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    board = importlib.import_module("bento._board").Board
    ship = board.ship
    monkeypatch.setattr(board, "ship", lambda self, stem, source: ship(self, stem, source, tmp_path))
    result = importlib.import_module(f"bento.{module}").build()
    assert result["ship"] and Path(result["path"]).stat().st_size > 50_000


def test_text_wider_than_its_tile_is_refused() -> None:
    bento = importlib.import_module("bento._board")
    board = bento.Board(cols=10, rows=10, ground="#FFFFFF", tile="#EEEEEE", ink="#111111", muted="#666666")
    with pytest.raises(ValueError, match="does not fit"):
        board.stack(board.tile(0, 0, 1, 2), [("far too long for this", 40, "bold", board.ink)])
    bento.plt.close(board.fig)
