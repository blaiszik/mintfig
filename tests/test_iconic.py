"""Iconic forms (``mint.iconic``), the poster claim audit, and the iconic gallery's data."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_rgb

import mintfig as mint
from mintfig.poster import poster_from_json

GALLERY = Path(__file__).resolve().parents[1] / "gallery"
if str(GALLERY) not in sys.path:
    sys.path.insert(0, str(GALLERY))

STEPS = [
    ["2024-01-01", "A", 10, "a1"], ["2024-03-01", "B", 12, "b1"],
    ["2024-04-01", "A", 15, "a2"], ["2024-07-01", "A", 20, "a3"],
]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _panels() -> dict[str, mint.Panel]:
    return {
        "stripes": mint.iconic.stripes(
            {"one": [["2020-01-01", 0.1], ["2021-01-01", 0.9]], "two": [["2020-06-01", 0.2]]},
            end="2022-01-01", vmin=0, vmax=1, ramp="ember", threshold=0.8,
        ),
        "starfield": mint.iconic.starfield(
            [1, 2, 3, 4, 5], [1, 10, 5, 1000, 100], names=list("abcde"), log_y=True, record="max", label_points=["d"],
        ),
        "strata": mint.iconic.strata(
            {"old": [[1, 10], [10, 40]], "new": [[0.5, 30], [5, 80]]}, log_x=True, budget=1.0, unit="%",
        ),
        "relay": mint.iconic.relay(STEPS, end="2024-08-01", label_points=["a3"], label="Score"),
    }


def _values(panel: mint.Panel, name: str) -> dict:
    return {q.get("item"): q["value"] for q in panel.quantities if q["name"] == name}


@pytest.mark.parametrize("form", ["stripes", "starfield", "strata", "relay"])
def test_forms_ship_in_a_poster_and_survive_the_json_spec(form: str) -> None:
    card = mint.poster("One clear headline", _panels()[form], style="ink_paper", strict_claims=True)
    assert card.ship, card.issues
    spec = json.loads(json.dumps(card.to_spec()))
    again = poster_from_json(spec)
    assert again.to_spec() == card.to_spec()
    assert again.summary()["facts"] == card.summary()["facts"]
    assert spec["strict_claims"] is True


def test_iconic_png_reloads(tmp_path: Path) -> None:
    fig = mint.explain("A holds the lead", _panels()["relay"])
    fig.save(tmp_path / "relay.png")
    assert mint.load(tmp_path / "relay.png").summary()["panels"][0]["kind"] == "iconic.relay"


def test_relay_counts_handovers_and_days() -> None:
    panel = _panels()["relay"]
    assert _values(panel, "changed hands") == {None: 2}
    held = _values(panel, "longest stretch")
    assert held["B"] == 31
    assert held["A"] == 122  # 1 April to 1 August: consecutive records are one stretch


def test_relay_ignores_a_record_beaten_the_same_day() -> None:
    panel = mint.iconic.relay(
        [["2024-01-01", "A", 1], ["2024-02-01", "B", 2], ["2024-02-01", "A", 3]], end="2024-03-01"
    )
    assert _values(panel, "changed hands") == {None: 0}


def test_strata_budget_reads_the_best_affordable_score() -> None:
    fact = _panels()["strata"].facts[0]
    assert "10% by old" in fact and "30% by new" in fact


def test_stripes_cohort_median_counts_unsolved_rows() -> None:
    rows = {
        "fast": [["2020-01-01", 0.0], ["2021-01-01", 1.0]],
        "slow": [["2020-01-01", 0.0], ["2023-01-01", 1.0]],
        "never": [["2020-01-01", 0.0]],
    }
    panel = mint.iconic.stripes(
        rows, end="2025-01-01", vmin=0, vmax=1, threshold=0.8, cohorts={"all": list(rows)}, label_at="start",
    )
    # Dropping the unsolved row would give 2 years; it survives past both, so half are solved at 3.
    assert _values(panel, "median")["all"] == pytest.approx(3.0, abs=0.01)


@pytest.mark.parametrize("name", ["ember", "aurora", "tide"])
def test_magnitude_ramps_have_monotone_luminance(name: str) -> None:
    lum = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in map(to_rgb, mint.iconic.RAMPS[name])]
    assert lum in (sorted(lum), sorted(lum, reverse=True))


def test_year_axes_print_plain_years() -> None:
    panel = mint.iconic.stripes({"Jan": [[y, y % 7] for y in range(1880, 1990)]}, gap=0)
    card = mint.poster("A long record", panel)
    card.fig.canvas.draw()
    ticks = [t.get_text() for ax in card.fig.axes for t in ax.get_xticklabels()]
    assert "1900" in ticks and not any("," in t for t in ticks)


@pytest.mark.parametrize(
    "call",
    [
        lambda: mint.iconic.relay(STEPS[:1], end="2024-08-01"),
        lambda: mint.iconic.relay(list(reversed([[s[0], s[1], -s[2]] for s in STEPS])), end="2024-08-01"),
        lambda: mint.iconic.relay(STEPS, end="2023-01-01"),
        lambda: mint.iconic.relay(STEPS, end="2024-08-01", label_points=["nobody"]),
        lambda: mint.iconic.strata({"only": [[1, 1]]}),
        lambda: mint.iconic.strata({"a": [[0, 1]], "b": [[1, 2]]}, log_x=True),
        lambda: mint.iconic.stripes({"a": [["2020-01-01", 1]]}, end="2021-01-01", ramp="jet"),
    ],
)
def test_bad_input_raises_with_a_fix(call) -> None:
    with pytest.raises(mint.ExplainError) as err:
        call()
    assert err.value.fix_hint


def test_poster_headline_is_checked_against_the_data() -> None:
    data = mint.compare({"A": 60, "B": 40}, label="Score")
    wrong = mint.poster("A scores 75, ahead of B", data, strict_claims=True)
    assert "claim_number_mismatch" in {i["rule"] for i in wrong.issues}
    assert not wrong.ship
    assert mint.poster("A scores 60, ahead of B", data, strict_claims=True).ship


def test_poster_wraps_a_long_source_inside_the_canvas() -> None:
    source = "A dataset with a long name, example.org/data; retrieved 2026-12-21. " * 3
    card = mint.poster("A leads", mint.compare({"A": 60, "B": 40}), source=source)
    assert card.ship, card.issues


# --------------------------------------------------------------------------- #
# Gallery
# --------------------------------------------------------------------------- #


def test_vendored_data_matches_its_manifest() -> None:
    data = GALLERY / "iconic" / "data"
    manifest = json.loads((data / "MANIFEST.json").read_text(encoding="utf-8"))
    assert {p.name for p in data.glob("*.csv")} == set(manifest["files"])
    for name, info in manifest["files"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == info["snapshot_sha256"], name
        assert info["license"] and info["credit"] and info["source_url"].startswith("https://")


@pytest.mark.parametrize(
    "module",
    ["fig01_benchmark_fuses", "fig02_compute_starfield", "fig03_frontier_tide", "fig04_lead_relay",
     "fig05_star_atlas", "fig06_new_leader", "fig07_restless_edges",
     "fig08_power_on", "fig09_inside_gpt2", "fig10_charge_bands"],
)
def test_gallery_posters_ship(module: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fig = importlib.import_module(f"iconic.{module}")
    real = fig.ship
    monkeypatch.setattr(fig, "ship", lambda card, stem: real(card, stem, out_dir=tmp_path))
    fig.build()
    assert (tmp_path / f"{fig.STEM}.png").stat().st_size > 50_000


# --------------------------------------------------------------------------- #
# Coil, mechanism, maps and the field-notes theme
# --------------------------------------------------------------------------- #


def _seasons() -> list[list]:
    """Three years of a cycle whose September low falls 7, 6, 5 (in made-up units)."""
    return [
        [f"{year}-{month:02d}-{day:02d}", low + 6 * abs(month - 9) / 8]
        for year, low in ((2021, 7.0), (2022, 6.0), (2023, 5.0))
        for month in range(1, 13)
        for day in (1, 15, 28)
    ]


def _stages() -> list[dict]:
    return [
        {"shape": "stack", "name": "tokens", "count": 4, "lit": [3]},
        {"shape": "dots", "name": "heads", "value": 144, "off": [0], "group": "block"},
        {"shape": "node", "name": "sum", "text": "+", "group": "block"},
    ]


@pytest.mark.parametrize(
    ("panel", "style"),
    [
        (lambda: mint.iconic.coil(_seasons(), label_years=[2021, 2023]), "obsidian"),
        (lambda: mint.iconic.mechanism(_stages(), per=12, per_label="heads"), "fieldnotes"),
    ],
    ids=["coil", "mechanism"],
)
def test_new_forms_ship_and_round_trip(panel, style: str) -> None:
    card = mint.poster("One clear headline", panel(), style=style, panel_titles=False, strict_claims=True)
    assert card.ship, card.issues
    spec = json.loads(json.dumps(card.to_spec()))
    assert spec["panel_titles"] is False
    assert poster_from_json(spec).to_spec() == card.to_spec()


def test_coil_follows_the_yearly_low() -> None:
    text = " ".join(mint.iconic.coil(_seasons()).facts)
    assert "2023" in text and "5" in text


@pytest.mark.parametrize(
    "call",
    [
        lambda: mint.iconic.coil(_seasons()[:5]),
        lambda: mint.iconic.coil(_seasons(), extreme="median"),
        lambda: mint.iconic.mechanism(_stages()[:1]),
        lambda: mint.iconic.mechanism([{"shape": "blob", "name": "a"}, *_stages()]),
        lambda: mint.iconic.mechanism([{"shape": "dots", "name": "a", "count": 3, "lit": 1}, *_stages()]),
    ],
)
def test_new_forms_reject_bad_input_with_a_fix(call) -> None:
    with pytest.raises(mint.ExplainError) as err:
        call()
    assert err.value.fix_hint


def test_stripes_threshold_backs_a_headline_count() -> None:
    rows = {"a": [["2024-01-01", 50], ["2025-01-01", 250]], "b": [["2024-01-01", 90]]}
    panel = mint.iconic.stripes(rows, end="2026-01-01", threshold=200, vmin=0, vmax=300)
    assert _values(panel, "threshold") == {None: 200.0}
    assert _values(panel, "rows past the threshold") == {None: 1}


def test_hand_text_only_for_themes_that_ask() -> None:
    from mintfig.style import hand_text
    from mintfig.themes import get_theme

    assert hand_text(get_theme("mintfig")) == {}
    options = hand_text(get_theme("notebook"))
    assert options["fontfamily"][-1] == "DejaVu Sans" and isinstance(options["fontweight"], int)


def test_a_gap_in_a_line_does_not_strike_the_text_inside_it() -> None:
    from mintfig.audit import drawn_runs

    fig, ax = plt.subplots()
    (solid,) = ax.plot([0, 1, 2, 3], [1, 1, 1, 1])
    (gapped,) = ax.plot([0, 1, float("nan"), 2, 3], [1, 1, 1, 1, 1])
    fig.canvas.draw()
    assert len(drawn_runs(solid)) == 1
    left, right = drawn_runs(gapped)
    assert left.vertices[:, 0].max() < right.vertices[:, 0].min()


def test_book_serif_theme_is_clean_on_screen_and_flagged_for_a_sans_journal() -> None:
    panel = {"a": 3, "b": 5}
    rules = {
        target: {i["rule"] for i in mint.explain("b leads a", mint.compare(panel), style="fieldnotes", target=target, width=width).issues}
        for target, width in (("screen", "chat"), ("nature", "single"))
    }
    assert "font_family" not in rules["screen"]
    assert "font_family" in rules["nature"]
