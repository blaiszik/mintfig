"""Drafted captions for figures with extension panels: no inferred uncertainty, no repeated
titles, journal legend keys, plain Unicode text."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import mintfig as mint
from mintfig._explain import layout as _layout
from mintfig._explain.core import Panel
from mintfig.bundle import _draft_caption, _format_panel_key_for_journal, to_publication
from mintfig.explainer import register_kind
from mintfig.specs import JOURNALS


def toy_pattern(y, *, title="Toy pattern", describe="Toy pattern (40 points)"):
    vals = [float(v) for v in y]

    def _draw(ctx, ax):
        x = np.arange(len(vals))
        ax.plot(x, vals, color=ctx.theme.default_color)
        ax.fill_between(x, 0.0, vals, alpha=0.1)  # a fill under the pattern, not an interval
        ax.text(0.5, 0.9, "n = 40,", transform=ax.transAxes)

    return Panel(
        kind="toy.pattern",
        title=title,
        label="Intensity",
        unit="a.u.",
        spec={"y": vals, "title": title},
        facts=["Peak at index 20"],
        describe=describe,
        _height_mm=lambda _w, _m, _s, _t: 40.0,
        _draw=_draw,
        stretch=True,
    )


@pytest.fixture
def toy():
    register_kind("toy.pattern", toy_pattern, positional=("y",))
    yield
    for name in [k for k in _layout._EXTENSION_KINDS if k.startswith("toy.")]:
        _layout._BUILDERS.pop(name, None)
        _layout._POSITIONAL.pop(name, None)
        _layout._EXTENSION_KINDS.discard(name)
    _layout._LOADED_NAMESPACES.discard("toy")


def _y():
    return list(np.exp(-0.5 * ((np.arange(40) - 20) / 2.0) ** 2))


def _caption(exp, **kw):
    return _draft_caption(fig=exp.fig, spec=exp.spec, takeaway=exp.takeaway, explanation=exp, **kw)


def test_extension_fill_is_not_called_an_uncertainty_band(toy) -> None:
    exp = mint.explain("One peak near the middle", toy_pattern(_y()), toy_pattern(_y()), target="nature", width="double")
    cap = _caption(exp)
    assert "uncertainty" not in cap.lower() and "Sample size" not in cap


def test_builtin_band_keeps_its_disclosure() -> None:
    x = [1, 2, 3, 4]
    panel = mint.trend(x, {"a": [1.0, 2.0, 3.0, 4.0]}, band={"a": ([0.5, 1.5, 2.5, 3.5], [1.5, 2.5, 3.5, 4.5])})
    exp = mint.explain("A rises steadily", panel, target="nature", width="double")
    assert "Shaded" in _caption(exp)


def test_publication_caption_states_a_title_once(toy) -> None:
    exp = mint.explain("One peak near the middle", toy_pattern(_y()), toy_pattern(_y()))
    fig = to_publication(exp, journal="nature", width="double")
    cap = fig._mintfig_caption
    assert cap.count("Toy pattern") == 2  # once per panel: "Toy pattern (40 points)", not "Toy pattern; Toy ..."
    assert "Toy pattern; Toy pattern" not in cap


@pytest.mark.parametrize(
    ("journal", "keys", "want"),
    [("nature", "comma", "b"), ("science", "paren", "(B)"), ("acs", "paren", "(b)"), ("wiley", "close", "b)"),
     ("acs", None, "(b)"), ("nature", None, "b")],
)  # fmt: skip
def test_legend_keys(journal: str, keys: str | None, want: str) -> None:
    assert _format_panel_key_for_journal("b", JOURNALS[journal], keys) == want


def test_caption_notes_use_the_journal_legend_keys(toy) -> None:
    exp = mint.explain("One peak", toy_pattern(_y()), toy_pattern(_y()), target="science", width="double")
    cap = _caption(exp, panel_notes={"a": "First. Intensity (a.u.)", "b": "Second"}, legend_keys="paren")
    assert "(A) First. Intensity (a.u.). (B) Second." in cap
    assert "$" not in cap
