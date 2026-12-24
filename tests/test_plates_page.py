"""The journal-plates page (``gallery/plates``) that GitHub Pages serves."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from PIL import Image

from mintfig._compose.api import form_catalog
from mintfig._compose.blueprints import BLUEPRINTS
from mintfig._compose.glyphs import GLYPHS
from mintfig._compose.looks import LOOKS

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "gallery" / "plates"
pytestmark = pytest.mark.skipif(not FOLDER.is_dir(), reason="the gallery is not in the source distribution")


@pytest.fixture(scope="module")
def page() -> str:
    return (FOLDER / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def data(page: str) -> dict:
    block = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL)
    assert block is not None
    return json.loads(block[1])


def test_page_shows_what_the_package_has(data: dict) -> None:
    hint = "run python gallery/plates_page.py"
    assert list(data["forms"]) == list(form_catalog()["kinds"]), hint
    assert data["glyphs"] == list(GLYPHS), hint
    assert data["looks"] == {k: list(v.cats[:3]) for k, v in LOOKS.items()}, hint
    assert [p["name"] for p in data["plates"]] == [*BLUEPRINTS, "labfiles"], hint


def test_every_picture_the_page_asks_for_is_there_and_no_other(page: str, data: dict) -> None:
    wanted = set(re.findall(r'src="img/([\w-]+)\.webp"', page))
    wanted |= {p["name"] for p in data["plates"] + data["before"]} | {f"f_{k}" for k in data["forms"]}
    wanted |= {f"g_{k}" for k in data["glyphs"]} | {f"{a}_{k}" for a in ("land", "look") for k in data["looks"]}
    assert {p.stem for p in (FOLDER / "img").iterdir()} == wanted


def test_every_panel_has_its_sentence(data: dict) -> None:
    for plate in data["plates"] + data["before"]:
        assert plate["head"] and list(plate["say"]) == list(plate["box"]), plate["name"]
        assert all(plate["say"].values()), plate["name"]


def test_link_preview_card(page: str) -> None:
    with Image.open(FOLDER / "card.jpg") as card:
        assert f'"og:image:width" content="{card.width}"' in page
        assert f'"og:image:height" content="{card.height}"' in page
    assert "plates/card.jpg" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_site_serves_the_page() -> None:
    workflow = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert '- "gallery/plates/**"' in workflow and "cp -R gallery/plates _site/plates" in workflow
