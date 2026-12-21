"""AI engineering showcase, lane B: figures 3 (capability trend) and 4 (effort ladder),
and the trend/change/forest options they introduced."""

from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection

import mintfig as mint
from mintfig import ExplainError

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
sys.path.insert(0, str(GALLERY))

from ai_engineering import fig03_capability_trend as fig03
from ai_engineering import fig04_effort_cost as fig04

DATA = GALLERY / "ai_engineering" / "data"


def _rows(name: str) -> list[dict[str, str]]:
    with (DATA / "epoch" / name).open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("module", [fig03, fig04], ids=["fig03", "fig04"])
def test_figure_builds_ships_and_writes_png_and_spec(module, tmp_path: Path) -> None:
    summary = module.build(tmp_path)
    assert summary["ship"] is True
    assert (tmp_path / f"{module.STEM}.png").stat().st_size > 10_000
    spec = json.loads((tmp_path / f"{module.STEM}.spec.json").read_text(encoding="utf-8"))
    assert spec["panels"] and module.PATTERN
    plt.close("all")


def test_fig03_rate_of_climb_recomputed_from_the_snapshot(tmp_path: Path) -> None:
    rows = sorted(_rows("eci_scores.csv"), key=lambda r: (r["date"], -float(r["eci"])))
    records, best = [], -1.0
    for r in rows:
        if float(r["eci"]) > best:
            best = float(r["eci"])
            records.append(r)
    recent = [r for r in records if r["date"] >= "2024-01-01"]
    t = np.array([dt.date.fromisoformat(r["date"]).toordinal() for r in recent], float) / 365.2425
    per_year = np.polyfit(t, [float(r["eci"]) for r in recent], 1)[0]

    f = fig03.frontier()
    assert len(f["rows"]) == 264 and len(f["records"]) == len(records) == 23 and len(recent) == 21
    assert f["records"][-1]["Display name"] == "Claude Fable 5.2"
    assert f["per_year"] == pytest.approx(per_year, rel=1e-9)
    assert f["worst"][0] == "GPT-4 (Mar 2023)" and f["worst"][1] > 10  # why the fit starts in 2024
    fig03.build(tmp_path)
    spec = json.loads((tmp_path / f"{fig03.STEM}.spec.json").read_text(encoding="utf-8"))
    assert f"risen {per_year:.0f} points a year since 2024" in spec["takeaway"]
    plt.close("all")


def test_fig04_gain_and_cost_multiple_recomputed_from_the_snapshot(tmp_path: Path) -> None:
    order = ["Low", "Medium", "High", "Extra High", "Max"]
    runs: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in _rows("cursorbench_external.csv"):
        if r["Reasoning level"]:
            runs[r["Model version"].split("_")[0]][r["Reasoning level"]] = r
    gains, multiples = [], []
    for by in runs.values():
        lo = by[min(by, key=order.index)]
        hi = by[max(by, key=order.index)]
        gains.append(100 * (float(hi["Score"]) - float(lo["Score"])))
        multiples.append(float(hi["Cost per task"]) / float(lo["Cost per task"]))
    assert len(gains) == 12

    d = fig04.ladders()
    assert d["gain"] == pytest.approx(np.median(gains)) and d["cost"] == pytest.approx(np.median(multiples))
    assert sorted(d["inverted"]) == [("Gemini 4 Argon", "Low", "Medium"), ("Gemini 4 Carbon", "Low", "Medium")]
    fig04.build(tmp_path)
    spec = json.loads((tmp_path / f"{fig04.STEM}.spec.json").read_text(encoding="utf-8"))
    takeaway = spec["takeaway"]
    assert f"median {np.median(gains):.0f} points" in takeaway
    assert f"{np.median(multiples):.0f}\N{MULTIPLICATION SIGN} the cost" in takeaway
    lines = (tmp_path / "04_terminal_matrix.txt").read_text(encoding="utf-8").splitlines()
    assert [ln[:1] for ln in lines[:3]] == ["#", "#", "#"] and not lines[3].startswith("#")
    assert "retrieved" in lines[2] and "Gemini 4 Hydrogen Extra High" in "\n".join(lines)
    plt.close("all")


# --------------------------------------------------------------------------- #
# trend(): connect=False, doubling facts, duration ticks, point labels
# --------------------------------------------------------------------------- #

DATES = ["2024-01-01", "2024-03-01", "2024-05-01", "2024-07-01", "2024-09-01", "2024-11-01"]


def _dots_panel(**kw):
    rec = [2.0, np.nan, 8.0, np.nan, 40.0, 120.0]
    oth = [np.nan, 3.0, np.nan, 10.0, np.nan, np.nan]
    band = {
        "Record": [[v / 2 for v in rec], [v * 2 for v in rec]],
        "Other": [[v / 2 for v in oth], [v * 2 for v in oth]],
    }
    return mint.trend(
        DATES, {"Record": rec, "Other": oth}, band=band, band_label="95% CI", highlight="Record",
        connect=False, log=True, unit="min", label="Horizon", **kw,
    )


def test_trend_connect_false_draws_dots_and_whiskers_not_lines() -> None:
    panel = _dots_panel()
    assert "whiskers: 95% CI" in panel.measure_note
    assert not any("points missing" in f for f in panel.facts)
    exp = mint.explain("Record horizons rise from 2 min to 120 min", panel)
    ax = exp.axes["a"]
    drawn = [ln for ln in ax.lines if ln.get_linestyle() not in ("None", "", " ") and len(ln.get_xdata()) > 1]
    assert drawn == []
    assert any(isinstance(c, LineCollection) for c in ax.collections)
    spec = exp.to_spec()
    assert spec["panels"][0]["connect"] is False
    assert mint.load(spec).to_spec() == spec
    plt.close("all")


def test_trend_connect_refuses_facets() -> None:
    with pytest.raises(ExplainError, match="connect=False"):
        mint.trend(DATES, {"a": list(range(1, 7))}, connect=False, facet=True)


def test_trend_log_fit_states_doubling_time_on_dates_and_numbers() -> None:
    days = [str(dt.date(2025, 1, 1) + dt.timedelta(days=30 * i)) for i in range(6)]
    p = mint.trend(days, {"x": [2.0**i for i in range(6)]}, log=True, fit="log")
    assert any("x: doubles every 30 days" in f and "R² = 1.000" in f for f in p.facts)
    months = [str(dt.date(2020, 1, 1) + dt.timedelta(days=round(365.2425 / 2 * i))) for i in range(6)]
    p = mint.trend(months, {"x": [2.0**i for i in range(6)]}, log=True, fit=True)
    assert any("doubles every 6 months" in f for f in p.facts)
    p = mint.trend([0, 1, 2, 3], {"x": [80.0, 40.0, 20.0, 10.0]}, log=True, fit="log", x_unit="h")
    assert any("x: halves every 1 h" in f for f in p.facts)
    exp = mint.explain("x doubles every 6 months", mint.trend(months, {"x": [2.0**i for i in range(6)]}, log=True, fit=True), strict_claims=True)
    assert not [i for i in exp.summary()["issues"] if i["rule"] == "claim_number_mismatch"]
    plt.close("all")


def test_trend_fit_note_names_the_fitted_subset() -> None:
    p = _dots_panel(fit="log")
    assert "dashed: exponential fit to Record" in p.measure_note


def test_trend_duration_ticks_name_durations() -> None:
    panel = _dots_panel(y_ticks="duration")
    assert panel.unit is None and panel.spec["unit"] == "min"
    exp = mint.explain("Record horizons rise from 2 min to 120 min", panel)
    exp.fig.canvas.draw()
    labels = [t.get_text() for t in exp.axes["a"].get_yticklabels() if t.get_text()]
    assert {"1 min", "10 min", "1 hour"} <= set(labels)
    with pytest.raises(ExplainError, match="time unit"):
        mint.trend(DATES, {"a": [1, 2, 3, 4, 5, 6]}, log=True, unit="USD", y_ticks="duration")
    with pytest.raises(ExplainError, match="log=True"):
        mint.trend(DATES, {"a": [1, 2, 3, 4, 5, 6]}, unit="min", y_ticks="duration")
    plt.close("all")


def test_trend_point_labels_name_their_dots_with_leaders_and_validate() -> None:
    panel = _dots_panel(point_labels={"2024-01-01": "first-model", "2024-11-01": "last-model"})
    assert panel.spec["point_labels"] == {"2024-01-01": "first-model", "2024-11-01": "last-model"}
    exp = mint.explain("Record horizons rise from 2 min to 120 min", panel)
    ax = exp.axes["a"]
    texts = {t.get_text(): t for t in ax.texts}
    assert {"first-model", "last-model"} <= set(texts)
    summary = exp.summary()
    assert not [i for i in summary["issues"] if i["rule"] == "text_overlaps"]
    with pytest.raises(ExplainError, match="at most 8"):
        _dots_panel(point_labels={f"2024-0{i}-01": f"m{i}" for i in range(1, 10)})
    with pytest.raises(ExplainError, match="no value"):
        _dots_panel(point_labels={"2024-02-01": "nowhere"})
    plt.close("all")


def test_trend_dots_share_dates_and_fit_from_fits_the_recent_period() -> None:
    # Two items on 2023-06-01 (dots may share an x); a step in 2023 the fit must skip.
    x = ["2023-01-01", "2023-06-01", "2023-06-01", "2024-01-01", "2025-01-01", "2026-01-01", "2027-01-01"]
    rec = [10.0, 40.0, np.nan, 41.0, 51.0, 61.0, 71.0]
    oth = [np.nan, np.nan, 20.0, 30.0, np.nan, np.nan, 50.0]
    band = {k: [[v - 2 for v in vals], [v + 2 for v in vals]] for k, vals in (("Record", rec), ("Other", oth))}
    with pytest.raises(ExplainError, match="repeats the x value"):
        mint.trend(x, {"Record": rec, "Other": oth}, highlight="Record")
    panel = mint.trend(
        x, {"Record": rec, "Other": oth}, band=band, band_label="90% CI", highlight="Record",
        connect=False, fit="linear",
        fit_from="2024-01-01", point_labels={"2023-06-01": "jump", "2027-01-01": "newest"},
    )
    fit = next(f for f in panel.facts if "linear fit slope" in f)
    assert "+10 per year" in fit and "over 4 points from 2024" in fit and "R² = 1.00" in fit
    assert panel.measure_note == "whiskers: 90% CI; dashed: linear fit to Record from 2024"
    exp = mint.explain("Record has risen 10 a year since 2024", panel, strict_claims=True)
    assert exp.summary()["ship"] is True
    ax = exp.axes["a"]
    fit_line = next(ln for ln in ax.lines if ln.get_linestyle() == "--")
    assert min(fit_line.get_xdata()) == pytest.approx(dt.date(2024, 1, 1).toordinal() - 719163)
    leaders = [t for t in ax.texts if not t.get_text() and getattr(t, "arrow_patch", None) is not None]
    assert len(leaders) == 2  # on a cloud of dots every landmark name gets a leader
    spec = exp.to_spec()
    assert spec["panels"][0]["fit_from"] == "2024-01-01"
    assert mint.load(spec).to_spec() == spec
    with pytest.raises(ExplainError, match="pass fit="):
        mint.trend(x, {"Record": rec}, connect=False, fit_from="2024-01-01")
    plt.close("all")


# --------------------------------------------------------------------------- #
# change(dumbbell=True): one row per item, an aside column
# --------------------------------------------------------------------------- #


def test_change_dumbbell_rows_by_change_with_aside_column_and_round_trip() -> None:
    low = {"A": 30.0, "B": 50.0, "C": 20.0}
    top = {"A": 45.0, "B": 55.0, "C": 60.0}
    panel = mint.change(
        low, top, labels=("Low", "Top level"), dumbbell=True, label="Score", unit="%",
        aside={"A": 8.0, "B": 1.0, "C": 20.0}, aside_label="Cost multiple", aside_fmt="{:.1f}\N{MULTIPLICATION SIGN}",
    )
    assert "median change: +15 points across 3 items" in panel.facts
    assert any(f.startswith("Cost multiple:") and f.endswith("median 8.0\N{MULTIPLICATION SIGN}") for f in panel.facts)
    exp = mint.explain(
        "The top level adds a median 15 points for 8\N{MULTIPLICATION SIGN} the cost", panel, strict_claims=True
    )
    summary = exp.summary()
    assert summary["ship"] is True and not [i for i in summary["issues"] if i["rule"] == "text_overlaps"]
    ax = exp.axes["a"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["C", "A", "B"]  # largest change first
    shown = {t.get_text() for t in ax.texts}
    assert {"Low", "Top level", "Cost multiple", "20.0\N{MULTIPLICATION SIGN}", "+40 pts"} <= shown
    spec = exp.to_spec()
    assert spec["panels"][0]["dumbbell"] is True and spec["panels"][0]["aside"] == {"A": 8.0, "B": 1.0, "C": 20.0}
    assert mint.load(spec).to_spec() == spec
    with pytest.raises(ExplainError, match="dumbbell form only"):
        mint.change(low, top, aside={"A": 1.0}, aside_label="x")
    with pytest.raises(ExplainError, match="aside_label"):
        mint.change(low, top, dumbbell=True, aside={"A": 1.0})
    plt.close("all")


def test_change_dumbbell_terminal_is_one_row_per_item_with_the_aside_value() -> None:
    low = {"A": 30.0, "B": 50.0, "C": 20.0}
    top = {"A": 45.0, "B": 55.0, "C": 60.0}
    exp = mint.explain(
        "The top level adds a median 15 points",
        mint.change(
            low, top, labels=("Low", "Top level"), dumbbell=True, label="Score", unit="%",
            aside={"A": 8.0, "B": 1.0, "C": 20.0}, aside_label="Cost multiple", aside_fmt="{:.1f}\N{MULTIPLICATION SIGN}",
        ),
    )
    for high_res in (True, False):
        text = exp.to_terminal(width=78, color=False, high_res=high_res)
        rows = [line for line in text.splitlines() if "\N{RIGHTWARDS ARROW}" in line and "pts" in line]
        assert [line.split()[0] for line in rows] == ["C", "A", "B"]  # largest change first, as drawn
        assert rows[0].rstrip().endswith("20.0\N{MULTIPLICATION SIGN}") and "+40 pts" in rows[0]
        assert all("\N{WHITE CIRCLE}" in line and "\N{BLACK CIRCLE}" in line for line in rows)
        assert "Cost multiple" in text and all(len(line) <= 78 for line in rows)
    plain = exp.to_terminal(width=78, color=False, ascii_only=True)
    assert "o" in plain and "20.0x" in plain and "\N{WHITE CIRCLE}" not in plain
    plt.close("all")


def test_trend_unconnected_context_series_without_a_band_draws() -> None:
    dates = ["2026-01-01", "2026-03-01", "2026-06-01"]
    panel = mint.trend(
        dates,
        {"Record": [1.0, 2.0, 3.0], "Others": [0.5, 1.0, 1.5]},
        band={"Record": ([0.8, 1.7, 2.6], [1.2, 2.3, 3.4])},
        highlight="Record",
        connect=False,
        label="Score",
    )
    exp = mint.explain("Record rises to 3", panel)
    assert exp.summary()["ship"] is True
    plt.close("all")


# --------------------------------------------------------------------------- #
# forest(): count pairs, one label, no redundant keys
# --------------------------------------------------------------------------- #


def test_forest_count_pairs_readout_header_facts_and_round_trip() -> None:
    panel = mint.forest(
        {"Run A": 1.8, "Run B": 1.2},
        error={"Run A": (1.5, 2.1), "Run B": (1.05, 1.3)},
        error_label="bootstrap 95% CI",
        reference=(1.0, "same cost"),
        n={"Run A": (384, 116), "Run B": (379, 121)},
        n_label="Resolved / not",
        label="Cost ratio",
        unit="\N{MULTIPLICATION SIGN}",
    )
    assert any("n=384 and n=116" in f for f in panel.facts)
    assert panel.measure_note == "whiskers: bootstrap 95% CI"  # no "dashed: same cost", it is on the chart
    exp = mint.explain("Run A costs 1.8\N{MULTIPLICATION SIGN} as much", panel)
    ax = exp.axes["a"]
    shown = {t.get_text() for t in ax.texts}
    assert {"384 / 116", "Resolved / not", "Bootstrap 95% CI"} <= shown
    assert ax.get_xlabel() == ""  # label and unit print once, in the measure line
    spec = exp.to_spec()
    assert spec["panels"][0]["n"] == {"Run A": [384, 116], "Run B": [379, 121]}
    assert mint.load(spec).to_spec() == spec
    with pytest.raises(ExplainError, match="pair of counts"):
        mint.forest({"a": 1.0}, error={"a": (0.5, 1.5)}, n={"a": (1, 2, 3)})
    plt.close("all")
