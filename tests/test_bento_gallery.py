"""``mint.bento``: every tile kind and style ships, specs round-trip, and bad boards say how to fix them."""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import pytest

import mintfig as mint
from mintfig import mcp_server
from mintfig.bento import ASPECTS, KINDS, STYLES, bento_from_json, cli_bento
from mintfig.mcp_server import MCPServer

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
if str(GALLERY) not in sys.path:
    sys.path.insert(0, str(GALLERY))


@pytest.mark.parametrize("module", ["fig01_night_board", "fig02_spec_sheet", "fig03_power_dashboard", "fig06_osi"])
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


@pytest.mark.parametrize("module", ["fig04_one_call", "fig05_mintfig"])
def test_one_call_boards_ship(module: str, tmp_path: Path) -> None:
    assert importlib.import_module(f"bento.{module}").build(out_dir=tmp_path)["ship"]


TILES = [
    {"kind": "title", "text": "Everything at once", "label": "synthetic", "size": [8, 2]},
    {"above": "Up to", "value": "3.1×", "label": "faster than the last release", "size": [4, 2]},
    {"kind": "bars", "title": "Owners", "values": {"A": [4.17, 2.41], "B": [3.5, 0]}, "names": ["now", "before"], "size": [5, 3]},
    {"kind": "line", "x": ["2024", "2025", "2026"], "series": {"US": [2.3, 7.6, 17.4], "Else": [0.3, 1.3, 3.8]}, "size": [4, 3]},
    {"kind": "ring", "values": {"Power": 0.82, "Sites": 0.75}, "size": [3, 3]},
    {"kind": "gauge", "value": 21.2, "max": 60, "reference": 54.4, "reference_label": "planned", "unit": "GW", "size": [3, 4]},
    {"kind": "columns", "values": {"Jan": 600, "Feb": 900, "Mar": 300}, "size": [5, 2]},
    {"kind": "waffle", "value": 81, "total": 101, "size": [4, 2]},
    {"kind": "blocks", "values": {"One": 1.68, "All": 0.51}, "unit": "GW", "size": [3, 2]},
    {"kind": "text", "text": "Costs $5 and $6 less", "size": [3, 2]},
    {"kind": "chip", "text": "M1", "label": "test", "size": [3, 2]},
]


@pytest.mark.parametrize("style", ["keynote", "sheet", "dashboard"])
def test_every_kind_ships_in_every_style(style: str, tmp_path: Path) -> None:
    assert {t.get("kind", "stat") for t in TILES} == set(KINDS) - {"draw"}
    board = mint.bento(TILES, style=style, aspect="tall", source="Synthetic", out=tmp_path / "b.png")
    assert board.ship and not board.issues and not board.advisories
    assert "A: 4.17 now, 2.41 before" in board.facts and "81 of 101" in board.facts
    assert bento_from_json(tmp_path / "b.png").to_spec() == board.to_spec()


def test_dollar_signs_are_not_math() -> None:
    canvas = importlib.import_module("mintfig._board").Board(cols=1, rows=1, ground="w", tile="w", ink="k", muted="k")
    assert canvas.width("$5 and $6", 40) > canvas.width("5 and 6", 40)


def test_tiles_pack_in_reading_order_around_a_pinned_one() -> None:
    a = {"value": "1", "size": [2, 1]}
    board = mint.bento([a, {**a, "at": [2, 0]}, a, a], cols=4)
    assert [t["at"] for t in board.tiles] == [[0, 0], [2, 0], [0, 1], [2, 1]]
    gap = mint.bento([a, a, a], cols=4).summary()["advisories"]
    assert "bento_gap" in {i["rule"] for i in gap}


def test_draw_tile_gets_the_canvas_and_blocks_only_the_spec(tmp_path: Path) -> None:
    seen = []
    board = mint.bento([{"kind": "draw", "draw": lambda b, t: seen.append((b, t)), "size": [12, 2]}])
    assert seen[0][1].w > 1000 and board.save(tmp_path / "d.png")["ship"]
    with pytest.raises(mint.ExplainError, match="draw tile"):
        board.to_spec()


@pytest.mark.parametrize(("tiles", "options", "says"), [
    ([], {}, "non-empty"),
    ([{"kind": "guage", "value": 1, "max": 2}], {}, "Did you mean 'gauge'"),
    ([{"value": "1", "lable": "x"}], {}, "Did you mean 'label'"),
    ([{"kind": "bars"}], {}, "needs 'values'"),
    ([{"kind": "bars", "values": {"a": [1, 2]}}], {}, "name for each"),
    ([{"kind": "bars", "values": {"a": -1}}], {}, "below 0"),
    ([{"kind": "bars", "values": {"a": float("nan")}}], {}, "finite"),
    ([{"kind": "ring", "values": {"a": 82}}], {}, "between 0 and 1"),
    ([{"kind": "gauge", "value": 5, "max": 4}], {}, "Raise max"),
    ([{"kind": "waffle", "value": 1.5, "total": 4}], {}, "whole numbers"),
    ([{"value": "1", "size": [13, 1]}], {}, "past the board"),
    ([{"value": "1", "at": [0, 0]}, {"value": "2", "at": [1, 0]}], {}, "on top of"),
    ([{"value": "far too long for one column", "size": [1, 1]}], {}, "no room"),
    ([{"value": "1"}], {"style": "neon"}, "Unknown bento style"),
    ([{"value": "1"}], {"accent": "#FF0000"}, "two or more colors"),
])
def test_bad_boards_say_how_to_fix_them(tiles: list, options: dict, says: str) -> None:
    with pytest.raises(mint.ExplainError, match=says):
        mint.bento(tiles, **options)


def test_cli_example_renders(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_bento(["--example"]) == 0
    spec = tmp_path / "s.json"
    spec.write_text(capsys.readouterr().out, encoding="utf-8")
    assert cli_bento([str(spec), "--style", "dashboard", "--out", str(tmp_path / "s.png")]) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["ship"] and said["style"] == "dashboard" and (tmp_path / "s.png").exists()
    assert cli_bento([str(tmp_path / "missing.json")]) == 2


def _call_mcp(server: MCPServer, **arguments: object) -> dict:
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mint_bento", "arguments": arguments}}
    return server.handle_message(message)["result"]


def test_mcp_tool_returns_the_board(tmp_path: Path) -> None:
    server = MCPServer(plugins=False)
    result = _call_mcp(server, tiles=TILES, style="dashboard", aspect="tall", source="Synthetic", out=str(tmp_path / "b.html"))
    said = result["structuredContent"]
    assert result["isError"] is False and said["ship"] and said["takeaway"] == "Everything at once"
    assert "81 of 101" in said["facts"] and said["html"].startswith("<img")
    assert [c["type"] for c in result["content"]] == ["text", "image"]
    assert "<title>Everything at once</title>" in (tmp_path / "b.html").read_text(encoding="utf-8")
    assert server._last_figure["tool"] == "mint_bento"


@pytest.mark.parametrize(("arguments", "says"), [
    ({"tiles": []}, "non-empty"),
    ({"tiles": [{"kind": "guage", "value": 1, "max": 2}]}, "Unknown|unknown kind"),
    ({"tiles": [{"kind": "draw", "draw": "print(1)"}]}, "needs a function"),
    ({"tiles": [{"value": "1"}], "sytle": "sheet"}, "sytle"),
])
def test_mcp_tool_rejects_bad_boards_with_a_fix(arguments: dict, says: str) -> None:
    result = _call_mcp(MCPServer(plugins=False), **arguments)
    assert result["isError"] is True and result["structuredContent"]["fix_hint"]
    assert re.search(says, result["structuredContent"]["error"])


def test_html_escapes_what_the_tiles_say() -> None:
    page = mint.bento([{"kind": "title", "text": '"><script>x</script>', "size": [12, 2]}]).to_html()
    assert "<script" not in page and page.count("<") == 1


def test_mcp_schema_lists_the_same_options_as_the_library() -> None:
    assert set(mcp_server._BENTO_KINDS) == set(KINDS) - {"draw"}
    assert mcp_server._BENTO_STYLES == tuple(STYLES) and mcp_server._BENTO_ASPECTS == tuple(ASPECTS)


def test_a_few_columns_are_all_labeled_and_many_are_not() -> None:
    few = mint.bento([{"kind": "columns", "values": {"2023": 14, "2024": 34, "2025": 120}}])
    many = mint.bento([{"kind": "columns", "values": {str(i): i for i in range(1, 13)}, "size": [12, 3]}])
    assert few.facts == ["2023: 14", "2024: 34", "2025: 120"]
    assert many.facts == ["12 is highest at 12"]
