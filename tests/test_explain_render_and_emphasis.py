"""Launch fixes: drawing outside save(), mint.check's headline, emphasis inferred from the
takeaway, tight dot-plot axes, and per-issue ``blocks_ship``."""

from __future__ import annotations

import io
import json
import random
import re
from pathlib import Path

import matplotlib as mpl
import pytest
from matplotlib import font_manager
from matplotlib.colors import to_hex
from matplotlib.text import Annotation, Text

import mintfig as mint
from mintfig._inline.core import _extract_svg_markup
from mintfig.card import EXAMPLE_CARD_SPEC, cli_card

_X = [0, 300, 600]
_SERIES = {"Retrieval": [61, 85, 91.4], "LoRA-only": [60, 78, 83.8]}
_TAKEAWAY = "Retrieval reaches 91.4% accuracy at step 600, +7.6 pts over LoRA-only"


def _e04(style: str = "mint", width: str = "chat") -> mint.Explanation:
    return mint.explain(
        _TAKEAWAY,
        mint.trend(_X, _SERIES, title="Validation accuracy", label="Accuracy", unit="%"),
        style=style,
        width=width,
    )


def _theme_font(exp: mint.Explanation) -> str:
    with exp.theme.rc_context(exp.spec):
        path = font_manager.findfont(font_manager.FontProperties(family=["sans-serif"]))
    return font_manager.get_font(path).family_name


def _drawn_problems(fig) -> list[str]:
    """Text past the canvas or overlapping headline runs, drawn under default rcParams."""
    drawn: list[Text] = []
    original = Text.draw

    def record(self, renderer):  # type: ignore[no-untyped-def]
        drawn.append(self)
        return original(self, renderer)

    out: list[str] = []
    with mpl.rc_context(mpl.rcParamsDefault), pytest.MonkeyPatch.context() as mp:
        mp.setattr(Text, "draw", record)
        fig.savefig(io.BytesIO(), format="png", dpi=100)
        renderer = fig.canvas.get_renderer()
        width, height = fig.bbox.width, fig.bbox.height
        for text in drawn:
            if not text.get_visible() or not text.get_text().strip():
                continue
            box = text.get_window_extent(renderer)
            if box.x0 < -1 or box.x1 > width + 1 or box.y0 < -1 or box.y1 > height + 1:
                out.append(f"off canvas: {text.get_text()!r}")
        for text in fig.texts:
            anchor = text.xycoords if isinstance(text, Annotation) else None
            if isinstance(anchor, Text) and (
                text.get_window_extent(renderer).x0 < anchor.get_window_extent(renderer).x1 - 1
            ):
                out.append(f"overprint: {anchor.get_text()!r} / {text.get_text()!r}")
    return out


@pytest.mark.parametrize("style", ["mint", "mintfig", "editorial", "sketch"])
@pytest.mark.parametrize("width", ["narrow", "chat", "slide"])
def test_raw_savefig_outside_the_theme_context_matches_the_layout(style: str, width: str) -> None:
    exp = _e04(style, width)
    assert _drawn_problems(exp.fig) == []


def test_text_carries_its_resolved_font() -> None:
    exp = _e04()
    font = _theme_font(exp)
    if font == "DejaVu Sans":
        pytest.skip("the theme font resolves to Matplotlib's default on this host")
    headline = [t for t in exp.fig.texts if getattr(t, "_mintfig_headline", False)]
    assert headline and all(t.get_fontfamily()[0] == font for t in headline)
    # A raw SVG export draws its glyphs from the theme font, not DejaVu Sans.
    buf = io.StringIO()
    exp.fig.savefig(buf, format="svg")
    glyphs = set(re.findall(r'id="([A-Za-z]+(?:-[A-Za-z]+)?)-[0-9a-f]+"', buf.getvalue()))
    assert glyphs and not any(g.startswith("DejaVuSans") for g in glyphs), glyphs
    inline = _extract_svg_markup(exp)
    assert "DejaVuSans" not in inline


def test_inline_expand_svg_keeps_text_as_outlines() -> None:
    markup = _extract_svg_markup(_e04())
    assert markup.startswith("<svg") and "<text" not in markup


def test_check_reads_the_whole_headline_and_ignores_call_order(tmp_path: Path) -> None:
    fresh = mint.check(_e04().fig)
    assert fresh["claim"]["text"] == _TAKEAWAY
    assert fresh["claim"]["numbers"] and all(n["found"] for n in fresh["claim"]["numbers"])
    saved = _e04()
    saved.save(tmp_path / "a.png", log=False)
    after = mint.check(saved.fig)
    assert after["claim"]["text"] == _TAKEAWAY
    assert after["ship"] == fresh["ship"]
    assert [i["rule"] for i in after["issues"]] == [i["rule"] for i in fresh["issues"]]


def _compare(**kw: object) -> mint.Explanation:
    return mint.explain(
        "xl is the most accurate at 0.84, +0.13 over baseline",
        mint.compare(
            {"baseline": 0.71, "small": 0.74, "medium": 0.79, "large": 0.82, "xl": 0.84},
            title="Accuracy by model size",
            label="Accuracy",
            **kw,
        ),
    )


def _bar_colours(exp: mint.Explanation) -> dict[str, str]:
    ax = exp["a"]
    names = [t.get_text() for t in ax.get_yticklabels()]
    bars = sorted(ax.patches, key=lambda p: p.get_y())
    ticks = sorted(zip(ax.get_yticks(), names, strict=False))
    return {name: to_hex(bar.get_facecolor()).upper() for (_, name), bar in zip(ticks, bars, strict=False)}


def test_compare_emphasis_follows_the_headline() -> None:
    exp = _compare()
    summary = exp.summary()
    assert summary["emphasis_inferred"]["a"]["highlight"] == ["xl"]
    assert summary["emphasis_inferred"]["a"]["baseline"] == "baseline"
    spec = exp.panels["a"].spec  # what the terminal renderer reads
    assert spec["highlight"] == ["xl"] and spec["baseline"] == "baseline"
    colours = _bar_colours(exp)
    # the baseline is a neutral comparison tone: darker than context, never the heaviest mark
    from mintfig._explain.compare import _comparison_tone

    assert colours["baseline"] == _comparison_tone(exp.theme, 0.4).upper()
    assert colours["xl"] not in {colours["small"], colours["baseline"]}
    assert colours["small"] == colours["medium"] == colours["large"]
    word = {t.get_text(): to_hex(t.get_color()).upper() for t in exp.fig.texts}
    assert word["xl"] != to_hex(exp.theme.ink).upper()
    assert mint.load(exp.to_spec()).to_spec() == exp.to_spec()


def test_explicit_emphasis_wins_and_empty_highlight_turns_it_off() -> None:
    chosen = _compare(highlight="large")
    assert "emphasis_inferred" not in chosen.summary()
    assert chosen.panels["a"].spec["highlight"] == ["large"]
    plain = _compare(highlight=[])
    assert "emphasis_inferred" not in plain.summary()
    assert len(set(_bar_colours(plain).values())) == 1
    assert "emphasis_inferred" not in mint.load(plain.to_spec()).summary()


@pytest.mark.parametrize(
    "takeaway",
    [
        "Every size from small to xl beats baseline, medium and large included",  # all named
        "A large model is 0.13 more accurate",  # "large" is an everyday word here
        "Accuracy rises with model size",  # nothing named
    ],
)
def test_no_emphasis_is_inferred_from_ambiguous_takeaways(takeaway: str) -> None:
    exp = mint.explain(
        takeaway,
        mint.compare({"baseline": 0.71, "small": 0.74, "medium": 0.79, "large": 0.82, "xl": 0.84}),
    )
    assert "emphasis_inferred" not in exp.summary()


def test_distribution_heat_and_forest_emphasise_the_named_items() -> None:
    r = random.Random(7)
    groups = {k: [r.gauss(m, s) for _ in range(40)] for k, m, s in (("v1", 120, 18), ("v2", 96, 14), ("v3", 88, 22))}
    dist = mint.explain("v3 has the lowest median latency but the widest spread",
                        mint.distribution(groups, label="Latency", unit="ms"))
    inferred = dist.summary()["emphasis_inferred"]["a"]
    assert inferred["highlight"] == ["v3"] and "baseline" not in inferred
    rows = ["cat", "dog", "bird", "fish"]
    heat = mint.explain(
        "bird is most often confused with fish (6%) and fish with bird (9%)",
        mint.matrix([[92, 5, 2, 1], [7, 88, 4, 1], [3, 6, 85, 6], [1, 2, 9, 88]],
                    rows=rows, cols=rows, label="Share", unit="%"),
    )
    assert heat.summary()["emphasis_inferred"]["a"]["highlight"] == [["bird", "fish"], ["fish", "bird"]]
    forest = mint.explain(
        "Only retrieval and rerank lifts exclude zero",
        mint.forest({"retrieval": 4.1, "rerank": 2.6, "cache": 0.4},
                    error={"retrieval": (2.2, 6.0), "rerank": (0.9, 4.3), "cache": (-1.1, 1.9)},
                    error_label="95% CI", label="Lift", unit="pts"),
    )
    assert forest.summary()["emphasis_inferred"]["a"]["highlight"] == ["retrieval", "rerank"]
    assert {"retrieval", "rerank"} <= set(forest.summary()["colors"])


def test_dot_distribution_axis_hugs_the_data_and_keeps_the_reference() -> None:
    groups = {"a": [45.0, 60, 80, 95, 110], "b": [70.0, 90, 120, 140, 151]}
    exp = mint.explain("b is slower than a", mint.distribution(groups, label="Latency", unit="ms",
                                                              highlight="b"))
    lo, hi = exp["a"].get_xlim()
    assert 0 < lo <= 45 and 151 <= hi < 200
    with_ref = mint.explain("b is slower than a", mint.distribution(
        groups, label="Latency", unit="ms", highlight="b", reference=(200, "SLO")))
    assert with_ref["a"].get_xlim()[1] >= 200
    bars = mint.explain("b is the larger", mint.compare({"a": 45, "b": 151}, label="Latency", unit="ms"))
    assert bars["a"].get_xlim()[0] == 0  # length-encoded bars keep zero


def test_every_issue_says_whether_it_blocks_ship() -> None:
    exp = mint.explain("Checkout dominates", mint.compare({"checkout": 9, "search": 3}, label="p99"))
    exp.issues.append({"rule": "text_overlaps", "severity": "warning", "panel": "a",
                       "message": "m", "fix_hint": "f"})
    exp.issues.append({"rule": "many_items", "severity": "warning", "panel": "a",
                       "message": "m", "fix_hint": "f"})
    summary = exp.summary()
    flags = {i["rule"]: i["blocks_ship"] for i in summary["issues"]}
    assert flags["text_overlaps"] is True and flags["many_items"] is False
    assert summary["ship"] is (not any(i["blocks_ship"] for i in summary["issues"])) is False
    assert all(i["blocks_ship"] is False for i in summary.get("advisories", []))


def test_unknown_screen_width_lists_the_screen_widths() -> None:
    with pytest.raises(mint.ExplainError) as err:
        mint.explain("a is 3x b", mint.compare({"a": 3, "b": 1}), width="huge")
    text = str(err.value)
    assert all(w in text for w in ('"narrow"', '"chat"', '"slide"'))
    assert "double" not in text and "single" not in text


def test_card_terminal_to_a_pipe_has_no_ansi(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    for var in ("NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    spec = tmp_path / "card.json"
    spec.write_text(json.dumps(EXAMPLE_CARD_SPEC), encoding="utf-8")
    assert cli_card([str(spec), "--terminal"]) == 0
    assert "\x1b[" not in capsys.readouterr().out
