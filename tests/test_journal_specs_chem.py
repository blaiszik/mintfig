"""Tests for the chemistry and physics publisher specs: acs, wiley, rsc, aps."""

from __future__ import annotations

import pytest

from mintfig.specs import JOURNALS, JournalSpec, get_spec

CHEM_KEYS = ("acs", "wiley", "rsc", "aps")
# Specs checked against the live publisher page on 2026-11-29.
VERIFIED = ("acs", "wiley", "rsc", "aps")


@pytest.mark.parametrize("key", CHEM_KEYS)
def test_key_resolves(key: str) -> None:
    spec = get_spec(key)
    assert spec is JOURNALS[key]
    assert spec.name == key
    assert get_spec(key.upper()) is spec


@pytest.mark.parametrize(
    ("key", "single", "double"),
    [
        ("acs", 84.6, 177.8),
        ("wiley", 85.0, 178.0),
        ("rsc", 83.0, 171.0),
        ("aps", 85.7, 179.3),
    ],
)
def test_width_presets(key: str, single: float, double: float) -> None:
    spec = get_spec(key)
    assert spec.resolve_width_mm("single") == pytest.approx(single)
    assert spec.resolve_width_mm("double") == pytest.approx(double)
    assert spec.resolve_width_mm("full") == pytest.approx(double)
    assert spec.max_height_mm <= spec.max_page_height_mm


def test_aps_mid_is_one_and_a_half_columns() -> None:
    spec = get_spec("aps")
    assert spec.resolve_width_mm("mid") == pytest.approx(1.5 * spec.widths_mm["single"], abs=0.1)


@pytest.mark.parametrize("key", CHEM_KEYS)
def test_font_sizes_ordered(key: str) -> None:
    spec = get_spec(key)
    assert spec.font_min_pt <= spec.tick_pt <= spec.body_pt <= spec.font_max_pt
    assert spec.font_min_pt <= spec.legend_pt <= spec.font_max_pt
    assert spec.panel_label_pt >= spec.body_pt


def test_publisher_floors() -> None:
    assert get_spec("acs").font_min_pt == pytest.approx(4.5)
    assert get_spec("wiley").font_min_pt == pytest.approx(10.0)
    assert get_spec("wiley").font_max_pt == pytest.approx(12.0)
    assert get_spec("wiley").panel_label_pt == pytest.approx(12.0)
    assert get_spec("rsc").max_page_height_mm == pytest.approx(233.0)
    assert get_spec("rsc").dpi_photo == 600
    assert get_spec("aps").font_min_pt == pytest.approx(8.0)
    assert get_spec("acs").min_linewidth_pt == pytest.approx(0.5)
    assert get_spec("aps").min_linewidth_pt == pytest.approx(0.5)
    assert get_spec("acs").dpi_line == 1200


@pytest.mark.parametrize(
    ("key", "style"),
    [("acs", "paren"), ("wiley", "plain"), ("rsc", "paren"), ("aps", "paren")],
)
def test_panel_label_style(key: str, style: str) -> None:
    spec = get_spec(key)
    assert spec.panel_label_style == style
    assert spec.panel_label_case == "lower"


def test_existing_specs_default_to_plain_tags() -> None:
    for key in ("nature", "science", "cell", "pnas", "neurips"):
        assert get_spec(key).panel_label_style == "plain"


@pytest.mark.parametrize("key", CHEM_KEYS)
def test_provenance(key: str) -> None:
    spec = get_spec(key)
    assert spec.source_url.startswith("https://")
    assert spec.spec_version
    if key in VERIFIED:
        assert spec.last_verified == "2026-11-29"
    else:
        assert spec.last_verified == ""


def test_custom_spec_defaults_to_plain() -> None:
    custom = JournalSpec(
        name="custom",
        display_name="Custom",
        widths_mm={"single": 80.0},
        max_height_mm=200.0,
        max_page_height_mm=230.0,
        font_family=("Arial",),
        font_min_pt=6.0,
        font_max_pt=8.0,
        body_pt=7.0,
        tick_pt=6.0,
        legend_pt=6.0,
        panel_label_pt=8.0,
        panel_label_case="lower",
    )
    assert custom.panel_label_style == "plain"
    assert custom.last_verified == ""
