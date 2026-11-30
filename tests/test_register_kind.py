"""C1: extension panel kinds (register_kind), entry-point loading, and the paren tag style."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import pytest

import mintfig as mint
from mintfig._explain import layout as _layout
from mintfig._explain.core import Panel
from mintfig.explainer import register_kind, registered_kinds
from mintfig.specs import JOURNALS


def toy_bars(values, *, title=None, label="Score"):
    vals = {str(k): float(v) for k, v in dict(values).items()}

    def _draw(ctx, ax):
        ax.bar(list(vals), list(vals.values()), color=ctx.theme.default_color)

    return Panel(
        kind="toy.bars",
        title=title,
        label=label,
        unit="pts",
        spec={"values": vals, "title": title, "label": label},
        facts=[f"{k}: {v:g} pts" for k, v in vals.items()],
        describe="Toy bar panel",
        _height_mm=lambda _w, _m, _s, _t: 40.0,
        _draw=_draw,
    )


@pytest.fixture
def toy():
    register_kind("toy.bars", toy_bars, positional=("values",))
    yield
    for name in [k for k in _layout._EXTENSION_KINDS if k.startswith("toy.")]:
        _layout._BUILDERS.pop(name, None)
        _layout._POSITIONAL.pop(name, None)
        _layout._EXTENSION_KINDS.discard(name)
    _layout._LOADED_NAMESPACES.discard("toy")


SPEC = {"takeaway": "Alpha leads with 3 points", "panels": [{"kind": "toy.bars", "values": {"alpha": 3, "beta": 1}}]}


@pytest.mark.parametrize("name", ["bars", "a.b.c", "", ".x", "x.", "compare"])
def test_names_need_one_dot(name: str) -> None:
    with pytest.raises(mint.ExplainError):
        register_kind(name, toy_bars)


def test_taken_and_replace(toy) -> None:
    with pytest.raises(mint.ExplainError, match="already registered"):
        register_kind("toy.bars", toy_bars)
    register_kind("toy.bars", toy_bars, positional=("values",), replace=True)
    with pytest.raises(mint.ExplainError):
        register_kind("toy.notcallable", 3)  # type: ignore[arg-type]


def test_registered_kinds_builtins_first(toy) -> None:
    register_kind("toy.aaa", toy_bars)
    kinds = registered_kinds()
    assert kinds[: len(_layout._BUILTIN_KINDS)] == _layout._BUILTIN_KINDS
    assert kinds[len(_layout._BUILTIN_KINDS) :] == tuple(sorted(_layout._EXTENSION_KINDS))
    assert "toy.aaa" in kinds and "toy.bars" in kinds


def test_spec_load_and_png_round_trip(toy, tmp_path) -> None:
    exp = mint.load(SPEC)
    assert exp.panels["a"].kind == "toy.bars" and exp.ship
    spec = json.loads(json.dumps(exp.to_spec()))
    assert mint.load(spec).panels["a"].to_spec() == exp.panels["a"].to_spec()
    exp.save(tmp_path / "toy.png")
    assert mint.load(tmp_path / "toy.png").panels["a"].to_spec() == exp.panels["a"].to_spec()
    with pytest.raises(mint.ExplainError, match="needs 'values'"):
        mint.load({"takeaway": "x", "panels": [{"kind": "toy.bars"}]})


def test_edit_passes_extension_contents_through(toy) -> None:
    exp = mint.load(SPEC)
    edited = mint.edit(exp, style="dark", takeaway="Alpha leads beta by 2 points", drop="alpha", sort="x", title="T")
    panel = edited.panels["a"]
    assert edited.theme.name == "dark"
    assert panel.spec["values"] == {"alpha": 3.0, "beta": 1.0}  # drop= does not reach inside
    assert panel.title == "T"  # the builder takes title=
    retarget = mint.edit(exp, target="nature", width="single")
    assert retarget.spec.name == "nature" and retarget.width_mm == pytest.approx(89.0, abs=0.1)
    two = mint.load({**SPEC, "panels": SPEC["panels"] * 2})
    assert len(mint.edit(two, drop_panel="b").panels) == 1


def test_publication_and_bundle(toy, tmp_path) -> None:
    exp = mint.load(SPEC)
    fig = mint.pub.to_publication(exp, journal="nature", width="single")
    assert fig.get_figwidth() * 25.4 == pytest.approx(89.0, abs=0.1)
    result = exp.bundle(tmp_path / "b")
    assert result.figure_pdf.exists()


def test_unknown_kind_lists_registered(toy) -> None:
    with pytest.raises(mint.ExplainError) as info:
        mint.load({"takeaway": "x", "panels": [{"kind": "nosuch.thing", "values": {}}]})
    assert "toy.bars" in info.value.fix_hint and "nosuch" in info.value.fix_hint


def test_entry_point_loads_namespace_once(monkeypatch) -> None:
    calls = []

    def _load():
        calls.append(1)
        register_kind("toy.bars", toy_bars, positional=("values",), replace=True)

    ep = SimpleNamespace(name="toy", value="toy_pkg", load=_load)
    import importlib.metadata as md

    monkeypatch.setattr(md, "entry_points", lambda group=None: [ep] if group == "mintfig.panels" else [])
    try:
        assert mint.load(SPEC).panels["a"].kind == "toy.bars"
        mint.load(SPEC)
        assert calls == [1]
    finally:
        _layout._BUILDERS.pop("toy.bars", None)
        _layout._POSITIONAL.pop("toy.bars", None)
        _layout._EXTENSION_KINDS.discard("toy.bars")
        _layout._LOADED_NAMESPACES.discard("toy")


def test_mcp_enum_and_epistemic_accept_extension(toy) -> None:
    from mintfig.epistemic import _describe_panel_l1
    from mintfig.mcp_server import _tool_definitions

    tool = next(t for t in _tool_definitions() if t["name"] == "mint_explain")
    assert "toy.bars" in tool["inputSchema"]["properties"]["panels"]["items"]["properties"]["kind"]["enum"]
    exp = mint.load(SPEC)
    assert _describe_panel_l1(exp.panels["a"]).startswith("toy.bars (Score")
    assert exp.summary()["narrative"]


def _paren(spec):
    out = dataclasses.replace(spec)
    object.__setattr__(out, "panel_label_style", "paren")
    return out


def test_paren_tags_in_explain_plate_and_caption(toy) -> None:
    from mintfig.bundle import _format_panel_key_for_journal

    spec = _paren(JOURNALS["nature"])
    exp = mint.explain("Alpha leads with 3 points", toy_bars({"alpha": 3, "beta": 1}),
                       toy_bars({"alpha": 2, "beta": 1}), target=spec, width="double")  # fmt: skip
    tags = [t.get_text() for t in exp.fig.texts if getattr(t, "_mintfig_panel_label", False)]
    assert tags == ["(a)", "(b)"]
    assert _format_panel_key_for_journal("a", spec) == "(a)"
    assert _format_panel_key_for_journal("a", JOURNALS["nature"]) == "a"

    plate = mint.Plate(spec, "double", layout=[["a", "b"]])
    labels = plate.label_panels()
    assert sorted(t.get_text() for t in labels.values()) == ["(a)", "(b)"]
