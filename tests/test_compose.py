"""``mint.compose``: forms, planner, statistics in the figure, specs, CLI and MCP."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PIL import Image

import mintfig as mint
from mintfig._compose import stats as st
from mintfig._compose.api import SPEC_CHUNK, _extract, form_catalog
from mintfig._compose.auto import panel_for
from mintfig._compose.blueprints import BLUEPRINTS, blueprint, scaffold
from mintfig._compose.command import cli_compose
from mintfig._compose.engine import EDGE, Form, plan_auto
from mintfig._compose.glyphs import GLYPHS
from mintfig._compose.looks import LOOKS, get_look, separation
from mintfig._compose.mcp_tool import KINDS, LOOK_NAMES
from mintfig._compose.typeset import tidy_text

RNG = np.random.default_rng(0)
GROUPS = {"Control": RNG.normal(10, 1, 20).round(3).tolist(), "Drug": RNG.normal(7, 1, 20).round(3).tolist()}
LINES = {"kind": "lines", "x": [0, 1, 2, 3], "series": {"Control": [1, 2, 3, 4], "Drug": [1, 1.5, 2, 2.2]}, "x_label": "Time", "x_unit": "h", "y_label": "Mass", "unit": "µg"}
TWO = [LINES, {"kind": "groups", "groups": GROUPS, "compare": "Control", "y_label": "Mass", "unit": "µg", "n_of": "mice"}]


# -- colour ------------------------------------------------------------------


@pytest.mark.parametrize("name", list(LOOKS))
def test_a_looks_first_colors_stay_apart_for_every_reader(name: str) -> None:
    look = get_look(name)
    assert separation(look.cats[:3]) >= 0.10
    assert separation(look.cats[:4]) >= 0.09
    assert separation(look.cats[:6]) >= 0.06


def test_one_condition_has_one_color_on_every_panel_and_the_control_is_gray() -> None:
    plate = mint.compose("Drug lowers mass", *TWO, control="Control")
    assert plate.colors["Control"] == get_look("atlas").neutral.lower() or plate.colors["Control"] == get_look("atlas").neutral
    line = next(q for q in plate._frames["a"].placed[0][0].lines if q.get_label() == "Drug")
    from matplotlib.colors import to_hex

    assert to_hex(line.get_color()) == to_hex(plate.colors["Drug"])


# -- statistics --------------------------------------------------------------


def test_welch_matches_a_worked_example() -> None:
    # Reference values from scipy.stats.ttest_ind(a, b, equal_var=False).
    a = [27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4]
    b = [27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 20.5, 24.4]
    assert st.welch_t(np.array(a), np.array(b))[2] == pytest.approx(0.021378001462867, rel=1e-9)


def test_the_drawn_p_value_reaches_facts_and_legend() -> None:
    plate = mint.compose("Drug lowers mass", TWO[1])
    assert any("Control vs Drug: P" in f for f in plate.facts["a"])
    assert "Welch’s t-test" in plate.caption and "n = 20 mice per group" in plate.caption


# -- layout ------------------------------------------------------------------


@pytest.mark.parametrize("n", range(1, 9))
def test_the_planner_fills_the_width_without_overlap(n: int) -> None:
    forms = [Form("x", lambda fr: None, aspect=a) for a in ([1.2, 1.45, 1.0, 0.9, 2.0, 1.3, 1.1, 1.6] * 2)[:n]]
    cells, height = plan_auto(forms, 183.0, 230.0, hero=0 if n > 2 else None)
    assert len(cells) == n and height <= 230.0
    assert max(c.right for c in cells) == pytest.approx(183.0 - EDGE, abs=0.01)
    for i, a in enumerate(cells):
        for b in cells[i + 1 :]:
            assert a.right <= b.x + 0.01 or b.right <= a.x + 0.01 or a.bottom <= b.y + 0.01 or b.bottom <= a.y + 0.01
    if n > 2:
        assert cells[0].w * cells[0].h == max(c.w * c.h for c in cells)


def test_the_page_width_is_the_journals_to_the_micrometre() -> None:
    plate = mint.compose("Drug lowers mass", *TWO, journal="nature", width="double")
    assert plate.figure.get_size_inches()[0] * 25.4 == pytest.approx(183.0, abs=1e-3)


def test_axes_of_one_row_share_their_baseline() -> None:
    plate = mint.compose("Drug lowers mass", *TWO)
    a, b = (plate._frames[k].placed[0][0].get_position() for k in "ab")
    assert a.y0 == pytest.approx(b.y0, abs=1e-6)


def test_a_layout_string_places_panels() -> None:
    plate = mint.compose("Drug lowers mass", *TWO, LINES, layout="aab/aac")
    assert plate.cells["a"].y == plate.cells["b"].y and plate.cells["a"].bottom == pytest.approx(plate.cells["c"].bottom)
    assert plate.cells["b"].x == pytest.approx(plate.cells["c"].x)


def test_long_names_make_the_planner_find_another_plan_instead_of_failing() -> None:
    wordy = {**LINES, "series": {f"A condition with an unusually long name {i}": [1, 2, 3, i] for i in range(3)}}
    plate = mint.compose("Names are long", wordy, wordy, wordy, wordy)
    assert plate.ship, plate.issues


# -- forms -------------------------------------------------------------------


def test_every_form_is_listed_for_agents() -> None:
    catalog = form_catalog()
    assert set(catalog["kinds"]) == set(KINDS)
    assert tuple(LOOKS) == LOOK_NAMES
    assert all(form_catalog(k)["question"].split(" (")[0].endswith("?") for k in KINDS)


@pytest.mark.parametrize("name", list(BLUEPRINTS))
def test_every_blueprint_ships(name: str) -> None:
    plate = mint.compose(blueprint(name))
    assert plate.ship, plate.issues
    assert "synthetic" in plate.caption.lower()
    assert plate.height_mm <= (plate.journal.max_height_mm or 230)


def test_blueprints_cover_every_form() -> None:
    used = {p["kind"] for n in BLUEPRINTS for p in blueprint(n)["panels"]}
    assert used == set(KINDS)


def test_mistakes_name_the_fix() -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"kind": "group", "groups": GROUPS}, "groups"),
        ({"kind": "groups", "groups": GROUPS, "ylabel": "x"}, "y_label"),
        ({"kind": "schematic", "steps": [{"icon": "mous", "label": "a"}, {"label": "b"}]}, "mouse"),
        ({"kind": "lines", "data": "nowhere.csv"}, "path"),
    ]
    for panel, hint in cases:
        with pytest.raises(mint.ExplainError) as err:
            mint.compose("x", panel)
        assert hint in (err.value.fix_hint or ""), err.value
    with pytest.raises(mint.ExplainError, match="no panel shows"):
        mint.compose("x", *TWO, control="Contrl")


def test_a_false_takeaway_is_caught() -> None:
    plate = mint.compose("Drug raises mass by 80%", {"kind": "bars", "values": {"Control": 10.0, "Drug": 7.0}, "y_label": "Mass", "unit": "µg"}, strict_claims=True)
    assert not plate.ship


def test_micro_and_superscripts_use_upright_glyphs() -> None:
    assert tidy_text("5 \u00b5m") == "5 \u03bcm"
    assert "$" in tidy_text("kJ mol⁻¹")


def test_a_chat_panel_and_an_extension_style_panel_can_join_a_plate() -> None:
    plate = mint.compose("Drug lowers mass", LINES, mint.waterfall({"Start": 10, "Loss": -3, "Gain": 1}))
    assert [f.hosted is not None for f in plate.forms.values()] == [False, True]
    assert plate.ship, plate.issues


# -- autopilot ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "rows", "kind"),
    [
        ("gene,log2FoldChange,padj", [("a", 1.5, 0.001), ("b", -2, 0.01), ("c", 0.1, 0.9)], "volcano"),
        ("UMAP_1,UMAP_2,cluster", [(0, 1, "x"), (1, 0, "y"), (2, 2, "x")], "embedding"),
        ("time,event,arm", [(1, 0, "x"), (2, 1, "y"), (3, 1, "x")], "survival"),
        ("subgroup,hr,ci_low,ci_high", [("a", 0.5, 0.3, 0.8), ("b", 0.9, 0.6, 1.2)], "forest"),
        ("dose (µM),inhibition (%)", [(d, 50 + d) for d in (0.01, 0.1, 1, 10, 100)], "dose"),
        ("time (h),strain,od", [(t, s, t) for s in "ab" for t in range(6)], "lines"),
        ("condition,thickness", [(c, i) for c in ("wt", "ko") for i in range(5)], "groups"),
        ("sample,part,share", [(s, p, 50) for s in "xyz" for p in "ab"], "stack"),
        ("observed,predicted", [(i, i + 0.1) for i in range(9)], "scatter"),
    ],
)
def test_the_form_follows_from_the_columns(tmp_path: Path, header: str, rows: list[tuple[Any, ...]], kind: str) -> None:
    file = tmp_path / "data.csv"
    file.write_text("\n".join([header, *(",".join(map(str, r)) for r in rows)]) + "\n", encoding="utf-8")
    spec = panel_for(file)
    assert spec["kind"] == kind
    assert mint.compose("", str(file)).forms["a"].kind == kind


# -- specs and editing -------------------------------------------------------


def test_a_saved_png_opens_anywhere_and_can_be_edited(tmp_path: Path) -> None:
    out = tmp_path / "fig.png"
    first = mint.compose("Drug lowers mass", *TWO, control="Control", out=out)
    with Image.open(out) as im:
        im.load()
        assert im.width == pytest.approx(first.width_mm / 25.4 * (im.info["dpi"][0]), rel=0.01)
    again = mint.recompose(out, look="ember", panel={"b": {"compare": None}})
    assert again.look.name == "ember" and "P values" not in again.caption
    assert _extract(out.read_bytes()) == json.loads(json.dumps(first.to_spec()))


def test_a_large_spec_never_makes_the_png_unreadable(tmp_path: Path) -> None:
    # Pillow refuses files whose text chunks unpack to more than 1 MB.
    x = RNG.normal(0, 1, (2, 60000))
    out = mint.compose("Two unrelated measures", {"kind": "scatter", "x": x[0], "y": x[1], "x_label": "A", "y_label": "B"}).save(tmp_path / "big.png", dpi=100)
    assert SPEC_CHUNK in out.read_bytes()
    Image.open(out).load()


def test_settings_beside_a_spec_win_over_the_spec(tmp_path: Path) -> None:
    spec = {"takeaway": "Drug lowers mass", "journal": "science", "look": "ember", "panels": TWO}
    plate = mint.compose(spec, journal="nature")
    assert (plate.journal.name, plate.look.name) == ("nature", "ember")


def test_relative_data_files_survive_a_recompose(tmp_path: Path) -> None:
    scaffold("clinical", tmp_path / "fig")
    plate = mint.compose(str(tmp_path / "fig" / "plate.json"))
    assert mint.recompose(plate, look="atlas").look.name == "atlas"
    with pytest.raises(mint.ExplainError, match="already exists"):
        scaffold("clinical", tmp_path / "fig")


def test_bundle_and_page_proof(tmp_path: Path) -> None:
    plate = mint.compose("Drug lowers mass", *TWO)
    folder = plate.bundle(tmp_path / "fig1", preview_dpi=120)
    names = {p.name for p in folder.iterdir()}
    assert {"legend.md", "compose.json", "preview.png"} <= names and any(n.endswith(".pdf") for n in names)
    page = plate.save_page(tmp_path / "page.png", dpi=80)
    with Image.open(page) as im:
        assert im.height > im.width


# -- review ------------------------------------------------------------------


def test_the_review_measures_and_explains() -> None:
    plain = {"kind": "scatter", "x": [1, 2, 3], "y": [1, 2, 4]}
    review = mint.compose("Four alike", plain, plain, plain, plain).review()
    rules = {f["rule"] for f in review.findings}
    assert {"no_hero", "one_form"} <= rules
    assert all(f["fix_hint"] for f in review.findings)
    assert review.metrics["panels"] == 4


# -- CLI and MCP -------------------------------------------------------------


def test_cli_blueprint_draw_and_edit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fig = tmp_path / "fig"
    assert cli_compose(["--blueprint", "clinical", "--into", str(fig)]) == 0
    capsys.readouterr()
    assert cli_compose([str(fig / "plate.json"), "--out", str(fig / "a.png"), "--out", str(fig / "a.pdf"), "--dpi", "120", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["ship"] and len(info["files"]) == 2
    assert cli_compose([str(fig / "a.png"), "--look", "lagoon", "--set", "d.compare=false", "--review"]) == 0
    assert "Design review" in capsys.readouterr().out
    assert cli_compose([str(fig / "survival.csv"), str(fig / "subgroups.csv"), "-t", "Treatment helps"]) == 0
    assert "a survival, b forest" in capsys.readouterr().out
    assert cli_compose(["nowhere.csv", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["fix_hint"]
    assert cli_compose(["--kinds", "groups"]) == 0
    assert "compare" in capsys.readouterr().out


def test_mcp_compose_returns_the_picture_and_its_checks(tmp_path: Path) -> None:
    from mintfig.mcp_server import MCPServer

    server = MCPServer(plugins=False)

    def call(**arguments: Any) -> dict[str, Any]:
        resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mint_compose", "arguments": arguments}})
        assert resp is not None
        return dict(resp["result"])

    out = tmp_path / "f.png"
    done = call(takeaway="Drug lowers mass", panels=TWO, control="Control", out=str(out), review=True)
    assert done["isError"] is False and out.is_file()
    info = done["structuredContent"]
    assert info["ship"] and "metrics" in info["review"] and info["caption"].startswith("Drug lowers mass.")
    image = Image.open(io.BytesIO(base64.b64decode(done["content"][1]["data"])))
    assert image.width == pytest.approx(info["size_mm"][0] / 25.4 * 200, abs=2)
    edited = call(figure=str(out), edits={"a": {"log_y": True}}, look="mineral")
    assert edited["structuredContent"]["look"] == "mineral"
    assert "groups" in call(help="kinds")["structuredContent"]["kinds"]
    bad = call(panels=[{"kind": "grups"}])
    assert bad["isError"] and "groups" in bad["structuredContent"]["fix_hint"]


# -- preflight ---------------------------------------------------------------


def test_slanted_tick_labels_that_do_not_touch_are_not_an_overlap() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from mintfig.preflight import preflight_figure
    from mintfig.specs import get_spec

    def verdict(angle: float, gap: float) -> str:
        fig = Figure(figsize=(3.5, 2.5), dpi=200)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0.2, 0.5, 0.7, 0.4))
        ax.set(xlim=(0, 10), xticks=[])
        for i in range(3):
            ax.text(3 + i * gap, -0.1, "Oligodendrocyte", rotation=angle, ha="right", va="top", rotation_mode="anchor", fontsize=6, transform=ax.get_xaxis_transform())
        return str(next(c.status for c in preflight_figure(fig, get_spec("nature"), strict=False).checks if c.rule == "text_overlaps"))

    assert verdict(45, 1.6) == "pass"
    assert verdict(45, 0.2) != "pass"


def test_glyphs_draw_inside_their_box() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from mintfig._compose.glyphs import draw_glyph

    fig = Figure(figsize=(2, 2), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(-0.5, 1.5), ylim=(-0.5, 1.5))
    for name in GLYPHS:
        for art in draw_glyph(ax, name, 0, 0, 1, "#1F5A99", "#D1492E"):
            box = art.get_window_extent().transformed(ax.transData.inverted())
            assert box.x0 > -0.12 and box.y0 > -0.12 and box.x1 < 1.12 and box.y1 < 1.12, name
            assert math.isfinite(box.width)


def test_marks_without_a_condition_do_not_borrow_its_colour() -> None:
    points = {"kind": "scatter", "x": [1, 2, 3, 4], "y": [2, 1, 4, 3], "x_label": "x", "y_label": "y"}
    groups = {"kind": "groups", "groups": {"Control": [1, 2, 3], "Drug": [4, 5, 6]}, "y_label": "Response"}

    def face(plate: mint.Composition) -> str:
        ax = next(a for a in plate.figure.axes if getattr(a, "_mintfig_panel_key", "") == "a" and a.collections)
        return to_hex(ax.collections[0].get_facecolor()[0]).upper()

    alone, beside = mint.compose("", points), mint.compose("", points, groups, control="Control")
    assert face(alone) == alone.look.cats[0]
    assert beside.colors["Drug"] == beside.look.cats[0]
    assert face(beside) != beside.colors["Drug"]


def test_unicode_subscripts_in_titles_are_set_as_real_ones() -> None:
    plate = mint.compose("", {"kind": "lines", "x": [0, 1], "y": [0, 1], "x_label": "x", "y_label": "y", "title": "Growth of LiCoO₂"})
    shown = [t.get_text() for t in plate.figure.texts]
    assert any("$_{2}$" in t for t in shown) and not any("₂" in t for t in shown)


def test_heatmap_cells_print_the_decimals_they_were_given_and_raise_no_warning() -> None:
    plate = mint.compose("", {"kind": "heatmap", "values": [[-2.0, 1.5], [0.4, -3.1]], "rows": ["a", "b"], "cols": ["x", "y"], "label": "Change"})
    shown = {t.get_text() for ax in plate.figure.axes for t in ax.texts}
    assert {"−2.0", "1.5", "0.4", "−3.1"} <= shown
    assert not [i for i in plate.issues if i["rule"] == "text_on_data"]
