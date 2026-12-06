"""Lane A of the AI engineering showcase: figures 1, 2 and 6 and the library moves they use.

compare(tie=, aside=, hollow=), interval axes without a dead margin, the baseline's
comparison tone, relate's trustworthy
labels (own point or a leader line), relate(label_points=, frontier_before=,
frontier_labels=), plain log decades, and save_pr_card(sep=).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb

import mintfig as mint

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
FRONTIERSWE = GALLERY / "ai_engineering" / "data" / "epoch" / "frontierswe_external.csv"
if str(GALLERY) not in sys.path:
    sys.path.insert(0, str(GALLERY))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def _assert_written(out: Path, stem: str) -> None:
    png, spec = out / f"{stem}.png", out / f"{stem}.spec.json"
    assert png.stat().st_size > 10_000
    loaded = json.loads(spec.read_text(encoding="utf-8"))
    assert mint.load(loaded).to_spec() == loaded


def _frontierswe() -> list[dict[str, str]]:
    """The FrontierSWE rows, best mean first, read without the gallery helpers."""
    with FRONTIERSWE.open(encoding="utf-8-sig", newline="") as handle:
        return sorted(csv.DictReader(handle), key=lambda r: -float(r["Score"]))


def test_fig01_ladder_ships(tmp_path: Path) -> None:
    from ai_engineering import fig01_frontierswe_ladder as fig

    summary = fig.build(tmp_path)
    assert summary["ship"] is True
    _assert_written(tmp_path, fig.STEM)
    assert fig.STEM == "01_frontierswe_ladder" and fig.PATTERN == "interval ladder"
    # the headline recomputed from the CSV: the leader, its cost, the rivals inside its range
    rows = _frontierswe()
    lead = rows[0]
    worst, best = float(lead["Worst@5"]), float(lead["Best@5"])
    inside = [r for r in rows[1 : fig.TOP] if worst <= float(r["Score"]) <= best]
    words = {2: "two", 3: "three", 4: "four"}
    assert summary["takeaway"] == (
        f"{lead['Name']} leads FrontierSWE at ${float(lead['Average cost (USD)']):,.0f} a task, "
        f"with {words[len(inside)]} rivals inside its range of runs"
    )
    spec = json.loads((tmp_path / f"{fig.STEM}.spec.json").read_text(encoding="utf-8"))
    text = json.dumps(spec)
    assert "confidence" not in text.lower() and "95%" not in text
    assert spec["subtitle"].startswith(f"Top {fig.TOP} of {len(rows)} models")


def test_fig02_frontier_ships(tmp_path: Path) -> None:
    from ai_engineering import fig02_arc_frontier as fig

    summary = fig.build(tmp_path)
    assert summary["ship"] is True
    _assert_written(tmp_path, fig.STEM)
    assert summary["style"] == "obsidian"
    assert not [i for i in summary["issues"] if i["rule"] in {"text_overlaps", "text_struck_by_line"}]


def test_fig06_pr_card_ships_light_and_dark(tmp_path: Path) -> None:
    from ai_engineering import fig06_pr_card as fig

    summary = fig.build(tmp_path)
    assert summary["ship"] is True
    for variant in ("light", "dark"):
        _assert_written(tmp_path, f"{fig.STEM}_{variant}")
    md = (tmp_path / f"{fig.STEM}.md").read_text(encoding="utf-8")
    assert f"{fig.STEM}_dark.png" in md and f"{fig.STEM}_light.png" in md
    assert "#" not in summary["takeaway"]  # no invented PR number anywhere in the claim
    assert "+$" not in md  # a money delta reads "−$861", never "+$−861"
    # the decision recomputed from the CSV: the leader against the best model released before it
    rows = _frontierswe()
    pick = rows[0]
    incumbent = next(r for r in rows if r["Release date"] < pick["Release date"])
    assert float(incumbent["Worst@5"]) <= float(pick["Score"]) <= float(incumbent["Best@5"])
    assert float(pick["Worst@5"]) <= float(incumbent["Score"]) <= float(pick["Best@5"])
    assert summary["takeaway"] == (
        f"{pick['Name']} edges the incumbent on FrontierSWE at "
        f"${float(pick['Average cost (USD)']):,.0f} a task, "
        f"against ${float(incumbent['Average cost (USD)']):,.0f} for {incumbent['Name']}"
    )
    spec = json.loads((tmp_path / f"{fig.STEM}_light.spec.json").read_text(encoding="utf-8"))
    words = " ".join([spec["takeaway"], spec["subtitle"], spec["note"]]).lower()
    assert "range of runs" in words
    assert not any(w in words for w in ("noise", "significan", "mcnemar", "confidence"))


# --------------------------------------------------------------------------- #
# compare(tie=, aside=, hollow=) and the baseline tone
# --------------------------------------------------------------------------- #

LADDER = {"lead": 76.8, "b": 75.8, "c": 75.6, "d": 72.0, "e": 60.0}
CI = {"lead": (72.9, 80.3), "b": (71.9, 79.3), "c": (71.7, 79.2), "d": (67.9, 75.8), "e": (55.6, 64.2)}


def _ladder(**kw: object) -> mint.Explanation:
    return mint.explain(
        "Three models tie for the lead",
        mint.compare(LADDER, error=CI, error_label="95% CI", zero=False, unit="%", label="Score", **kw),
    )


def _dot_colours(exp: mint.Explanation) -> dict[str, tuple[str, str]]:
    ax = exp["a"]
    dots = next(c for c in ax.collections if len(c.get_offsets()) == len(LADDER))
    names = [t.get_text() for t in ax.get_yticklabels()]
    faces = [to_hex(c) for c in dots.get_facecolors()]
    edges = [to_hex(c) for c in dots.get_edgecolors()]
    return {nm: (faces[i], edges[i]) for i, nm in enumerate(names)}


def test_compare_tie_colours_the_tied_set_in_one_accent_and_shades_the_band() -> None:
    exp = _ladder(tie=True)
    panel = exp.panels["a"]
    assert any("tied with lead" in f and "b 75.8%" in f and "c 75.6%" in f for f in panel.facts)
    colours = _dot_colours(exp)
    assert colours["lead"][0] == colours["b"][0] == colours["c"][0]
    assert colours["d"][0] != colours["lead"][0] and colours["d"][0] == colours["e"][0]
    bold = {t.get_text() for t in exp["a"].get_yticklabels() if t.get_fontweight() == "bold"}
    assert bold == {"lead", "b", "c"}
    spans = [p for p in exp["a"].patches if p.get_x() == pytest.approx(72.9)]
    assert spans, "the leader's interval is shaded"
    assert "tied with leader" in [t.get_text() for t in exp["a"].texts]
    spec = exp.to_spec()
    assert spec["panels"][0]["tie"] is True
    assert mint.load(spec).to_spec() == spec


def test_compare_tie_needs_intervals_and_refuses_highlight() -> None:
    with pytest.raises(mint.ExplainError, match="needs error="):
        mint.compare(LADDER, tie=True)
    with pytest.raises(mint.ExplainError, match="highlight"):
        mint.compare(LADDER, error=CI, tie=True, highlight="b")


def test_compare_interval_axis_has_no_dead_margin() -> None:
    # Intervals from 39 to 79: a step of 20 would start the axis at 20, a dead third.
    values = {"a": 70.0, "b": 65.0, "c": 52.0}
    spans = {"a": (62.0, 79.2), "b": (55.1, 73.0), "c": (39.1, 60.6)}
    exp = mint.explain("a leads", mint.compare(values, error=spans, error_label="range of runs",
                                               zero=False, unit="%", label="Score"))
    lo, hi = exp["a"].get_xlim()
    assert 39.1 - lo <= 0.25 * (79.2 - 39.1)
    assert hi - lo < 1.5 * (79.2 - 39.1)
    # a span the coarse step already fits keeps it
    exp = mint.explain("a leads", mint.compare(LADDER, error=CI, error_label="95% CI",
                                               zero=False, unit="%", label="Score"))
    ticks = [t for t in exp["a"].get_xticks() if exp["a"].get_xlim()[0] <= t <= exp["a"].get_xlim()[1]]
    assert len(ticks) <= 5


def test_compare_aside_adds_one_quiet_value_column() -> None:
    cost = {"lead": 0.75, "b": 0.36, "c": 0.07, "d": 0.5, "e": 0.05}
    exp = _ladder(tie=True, aside=cost, aside_label="Cost / issue", aside_fmt="${:.2f}")
    texts = {t.get_text().replace("\\$", "$"): t for t in exp["a"].texts}
    assert "Cost / issue" in texts and "$0.07" in texts and "$0.05" in texts
    renderer = exp.fig.canvas.get_renderer()
    plot_right = exp["a"].get_window_extent(renderer).x1
    column = [texts[f"${v:.2f}"] for v in cost.values()]
    assert all(t.get_window_extent(renderer).x0 > plot_right for t in column)
    # right-aligned: one right edge
    rights = {round(t.get_window_extent(renderer).x1) for t in column}
    assert max(rights) - min(rights) <= 1
    assert texts["$0.07"].get_fontweight() == "bold" and texts["$0.05"].get_fontweight() == "normal"
    facts = exp.panels["a"].facts
    assert any(f.startswith("Cost / issue of the 3 tied items: $0.07 (c) to $0.75 (lead)") for f in facts)
    assert not [i for i in exp.summary()["issues"] if i["rule"] == "text_overlaps"]
    with pytest.raises(mint.ExplainError, match="aside_label"):
        mint.compare(LADDER, aside=cost)


def test_compare_hollow_draws_one_category_as_open_marks() -> None:
    exp = _ladder(tie=True, hollow=["c", "e"], hollow_label="open weights")
    colours = _dot_colours(exp)
    bg = to_hex(exp.theme.background)
    assert colours["c"][0] == bg and colours["c"][1] == colours["lead"][0]  # open, still accent
    assert colours["e"][0] == bg and colours["lead"][0] != bg
    assert "open dots: open weights" in (exp.panels["a"].measure_note or "")


def test_compare_baseline_is_a_comparison_tone_not_the_heaviest_mark() -> None:
    for style in ("folio", "obsidian"):
        exp = mint.explain(
            "b costs a tenth of a",
            mint.compare({"a": 0.75, "b": 0.07, "c": 0.36}, baseline="a", highlight="b", unit="$"),
            style=style,
        )
        theme = exp.theme
        bars = {
            t.get_text(): to_hex(p.get_facecolor())
            for t, p in zip(exp["a"].get_yticklabels(), exp["a"].patches, strict=False)
        }

        def lum(c: str) -> float:
            r, g, b = to_rgb(c)
            return 0.2126 * r + 0.7152 * g + 0.0722 * b

        assert bars["a"] != to_hex(theme.ink)
        ink, ctx, bg = lum(theme.ink), lum(theme.context_fill), lum(theme.background)
        # strictly between ink and context: heavier than context, lighter (or dimmer) than ink
        assert min(ink, ctx) < lum(bars["a"]) < max(ink, ctx)
        if bg < 0.2:  # dark: the incumbent is dimmer than the subject
            assert lum(bars["a"]) < lum(bars["b"])


# --------------------------------------------------------------------------- #
# relate: trustworthy labels, label_points, two frontiers
# --------------------------------------------------------------------------- #


def _label_report(exp: mint.Explanation, xs: list[float], ys: list[float], names: list[str]) -> list[str]:
    """Labels whose nearest point is not their own and that have no leader line."""
    ax = exp["a"]
    renderer = exp.fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    leaders = [ln for ln in ax.get_lines() if ln.get_label() == "_leader"]
    lead_from = [ax.transData.transform((ln.get_xdata()[0], ln.get_ydata()[0])) for ln in leaders]
    bad = []
    for t in ax.texts:
        if t.get_text() not in names:
            continue
        own = names.index(t.get_text())
        bb = t.get_window_extent(renderer)

        def dist(j: int, bb=bb) -> float:
            px, py = pts[j]
            return math.hypot(max(bb.x0 - px, 0, px - bb.x1), max(bb.y0 - py, 0, py - bb.y1))

        nearest = min(range(len(xs)), key=dist)
        has_leader = any(math.hypot(*(np.asarray(p) - pts[own])) < 12 for p in lead_from)
        if dist(nearest) < dist(own) - 0.5 and not has_leader:
            bad.append(t.get_text())
    return bad


def test_relate_label_all_puts_each_label_by_its_own_point_or_draws_a_leader() -> None:
    # A tight cluster where a label beside one point would sit next to another.
    rng = np.random.default_rng(3)
    xs = list(np.round(1 + rng.random(14) * 0.6, 3))
    ys = list(np.round(10 + rng.random(14) * 2.0, 3))
    names = [f"Model {chr(65 + i)}" for i in range(14)]
    exp = mint.explain(
        "Score barely moves with cost",
        mint.relate(xs, ys, names=names, label_all=True, x_label="Cost (USD)", y_label="Score (%)"),
    )
    assert _label_report(exp, xs, ys, names) == []


def test_relate_label_points_labels_only_the_chosen_and_mutes_the_rest() -> None:
    xs = [0.1, 0.3, 1.0, 3.0, 0.5, 2.0, 0.2]
    ys = [10.0, 30.0, 60.0, 70.0, 12.0, 20.0, 5.0]
    names = list("ABCDEFG")
    exp = mint.explain(
        "C reaches 60% at a dollar",
        mint.relate(xs, ys, names=names, frontier=True, label_points="frontier", log_x=True,
                    x_label="Cost (USD)", y_label="Score (%)"),
    )
    shown = {t.get_text() for t in exp["a"].texts} & set(names)
    assert shown == {"A", "B", "C", "D"}  # the frontier, nothing else
    assert _label_report(exp, xs, ys, names) == []
    with pytest.raises(mint.ExplainError, match="needs frontier"):
        mint.relate(xs, ys, names=names, label_points="frontier", x_label="x", y_label="y")
    with pytest.raises(mint.ExplainError, match="not points"):
        mint.relate(xs, ys, names=names, label_points=["Z"], x_label="x", y_label="y")


def test_relate_frontier_before_draws_then_and_now() -> None:
    xs = [0.1, 0.5, 2.0, 0.1, 0.4, 1.0, 5.0]
    ys = [2.0, 10.0, 30.0, 8.0, 40.0, 80.0, 20.0]
    before = [True, True, True, False, False, False, True]
    exp = mint.explain(
        "A dollar now buys 80%, up from 30%",
        mint.relate(xs, ys, names=list("ABCDEFG"), frontier=True, frontier_before=before,
                    frontier_labels=("Then", "Now"), log_x=True, x_label="Cost (USD)", y_label="Score (%)"),
        style="obsidian",
    )
    lines = [ln for ln in exp["a"].get_lines() if ln.get_label() == "_frontier"]
    assert len(lines) == 2
    then_line, now_line = lines
    assert list(then_line.get_xdata()) == [0.1, 0.5, 2.0]
    assert list(now_line.get_xdata()) == [0.1, 0.4, 1.0]
    texts = {t.get_text() for t in exp["a"].texts}
    assert {"Then", "Now"} <= texts
    facts = exp.panels["a"].facts
    assert any(f.startswith("Then (points marked frontier_before, 3 of 4): A, B, C") for f in facts)
    assert "3 of 3 current frontier points are new since then" in facts
    spec = exp.to_spec()
    assert spec["panels"][0]["frontier_before"] == before
    assert mint.load(spec).to_spec() == spec
    with pytest.raises(mint.ExplainError, match="needs frontier"):
        mint.relate(xs, ys, frontier_before=before, x_label="x", y_label="y")


def test_relate_x_reference_rings_the_headline_points_and_floors_y_at_zero() -> None:
    xs = [0.1, 0.5, 2.0, 0.1, 0.4, 0.8, 5.0]
    ys = [0.0, 10.0, 30.0, 8.0, 40.0, 80.0, 20.0]
    before = [True, True, True, False, False, False, True]
    exp = mint.explain(
        "A dollar now buys 80%, up from 10%",
        mint.relate(xs, ys, names=list("ABCDEFG"), frontier=True, frontier_before=before,
                    label_points=["E"], highlight=["F", "B"], x_reference=(1.0, "$1 a task"),
                    log_x=True, x_label="Cost (USD)", y_label="Score (%)"),
        style="obsidian",
    )
    ax, theme = exp["a"], exp.theme
    guide = [ln for ln in ax.get_lines() if ln.get_label() == "_xref"]
    assert len(guide) == 1 and list(guide[0].get_xdata()) == [1.0, 1.0]
    assert any(t.get_text().replace("\\$", "$") == "$1 a task" for t in ax.texts)
    lo, hi = ax.get_xlim()
    assert lo < 1.0 < hi
    assert ax.get_ylim()[0] == pytest.approx(-0.025 * ax.get_ylim()[1])  # scores never go below 0
    # ringed: the current-frontier point keeps the subject colour; both carry an ink ring
    ringed = {to_hex(c.get_facecolor()[0]): to_hex(c.get_edgecolor()[0])
              for c in ax.collections if len(c.get_offsets()) == 1}
    assert ringed[to_hex(theme.default_color)] == to_hex(theme.ink)
    assert len(ringed) == 2 and set(ringed.values()) == {to_hex(theme.ink)}
    bold = {t.get_text() for t in ax.texts if t.get_fontweight() == "bold"}
    assert {"F", "B"} <= bold
    assert any(f.startswith("vertical guide at x = 1 ($1 a task): 5 of 7") for f in exp.panels["a"].facts)
    spec = exp.to_spec()
    assert spec["panels"][0]["x_reference"] == [1.0, "$1 a task"]
    assert mint.load(spec).to_spec() == spec
    with pytest.raises(mint.ExplainError, match="positive on a log x axis"):
        mint.relate(xs, ys, x_reference=0, log_x=True, x_label="x", y_label="y")


def test_relate_wide_log_axis_reads_plain_decades() -> None:
    xs = [0.003, 0.02, 0.4, 3.0, 15.0]
    exp = mint.explain(
        "Score rises with cost",
        mint.relate(xs, [1.0, 5.0, 20.0, 50.0, 60.0], log_x=True, x_label="Cost (USD)", y_label="Score (%)"),
    )
    labels = [t.get_text() for t in exp["a"].get_xticklabels() if t.get_text()]
    assert "0.01" in labels and "1" in labels and "10" in labels
    assert not any("10\N{SUPERSCRIPT MINUS}" in lb for lb in labels)


# --------------------------------------------------------------------------- #
# save_pr_card(sep=)
# --------------------------------------------------------------------------- #


def test_save_pr_card_sep_names_the_variants(tmp_path: Path) -> None:
    exp = mint.explain("b is cheapest at 2", mint.compare({"a": 5.0, "b": 2.0, "c": 3.0}, label="Cost", unit="$"))
    card = exp.save_pr_card(tmp_path, name="card", sep="_")
    assert Path(card["light_path"]).name == "card_light.png"
    assert Path(card["dark_path"]).name == "card_dark.png"
    assert "card_dark.png" in card["markdown"] and "--out card_light.png" in card["markdown"]
    default = exp.save_pr_card(tmp_path, name="card")
    assert Path(default["light_path"]).name == "card.light.png"
    with pytest.raises(mint.ExplainError, match="separator"):
        exp.save_pr_card(tmp_path, name="card", sep="/")
