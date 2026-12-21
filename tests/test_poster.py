"""Tests for Swiss editorial poster cards (``mint.poster``, ``exp.save_poster``, ``mintfig poster``, ``mint_poster``)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig._explain.layout import read_png_text
from mintfig.cli import main as cli_main
from mintfig.mcp_server import MCPServer
from mintfig.poster import ASPECT_PRESETS, EXAMPLE_POSTER_SPEC, PosterCard, poster_from_json
from mintfig.themes import get_theme


def _compare_panel() -> mint.Panel:
    return mint.compare(
        {
            "checkout (pooled)": 248,
            "checkout (before)": 402,
            "payment": 195,
            "cart": 142,
            "catalog": 98,
        },
        title="p99 latency by service",
        label="p99 latency",
        unit="ms",
        highlight="checkout (pooled)",
        baseline="checkout (before)",
    )


def _trend_panel() -> mint.Panel:
    return mint.trend(
        [100, 80, 60, 40, 20],
        {"Solved alpha": [78, 72, 66, 58, 49], "Raw opacity": [78, 56, 39, 24, 12]},
        title="Perceptual chroma across tint steps",
        label="OKLCH chroma",
        x_label="Target tint opacity (%)",
        highlight="Solved alpha",
    )


def test_swiss_theme_registered_and_explain_kicker_mono() -> None:
    swiss = get_theme("swiss")
    assert swiss.name == "swiss"
    assert swiss.background == "#FFFFFF"
    assert swiss.kicker_mono is True
    assert get_theme("poster").name == "swiss"
    assert get_theme("gallery").name == "swiss"

    exp = mint.explain(
        "Checkout pooling cuts p99 latency 38% below the old baseline",
        _compare_panel(),
        kicker="BENCHMARK / CHECKOUT",
        style="swiss",
    )
    try:
        assert exp.ship
        assert exp.theme.name == "swiss"
    finally:
        plt.close(exp.fig)


@pytest.mark.parametrize("aspect", ["square", "portrait", "landscape"])
def test_poster_aspects_render_clean_and_save_formats(aspect: str, tmp_path: Path) -> None:
    card = mint.poster(
        "Connection pooling cuts checkout p99 by 38% across all regions",
        _compare_panel(),
        kicker="BENCHMARK / CHECKOUT SERVICE",
        subtitle="Warm TLS pools remove handshake spikes under burst traffic.",
        points=[
            ("38% lower tail latency", "Checkout p99 drops from 402 ms to 248 ms."),
            ("Zero extra hardware", "Absorbs bursts on existing replicas with flat CPU."),
            ("Headroom under SLO", "Every core endpoint stays below 300 ms."),
        ],
        author="@mintfig",
        tagline="Clear data, step by step",
        aspect=aspect,
        style="swiss",
    )
    try:
        assert isinstance(card, PosterCard)
        assert card.ship, f"Unexpected issues for aspect={aspect}: {card.issues}"
        assert card.aspect == aspect
        w_mm, h_mm, disp_px = ASPECT_PRESETS[aspect]
        assert abs(card.width_mm - w_mm) < 0.2
        assert abs(card.height_mm - h_mm) < 0.2
        assert card.display_width_px == disp_px
        assert card.min_text_px >= 11.0

        png_path = tmp_path / f"poster_{aspect}.png"
        svg_path = tmp_path / f"poster_{aspect}.svg"
        html_path = tmp_path / f"poster_{aspect}.html"

        summ = card.save(png_path, write_spec=True)
        assert summ["ship"] is True
        assert png_path.is_file()
        assert png_path.with_suffix(".json").is_file()

        embedded = read_png_text(png_path)
        assert "mintfig:poster" in embedded
        assert "mintfig:spec" in embedded
        rebuilt = poster_from_json(json.loads(embedded["mintfig:poster"]))
        try:
            assert rebuilt.takeaway == card.takeaway
            assert rebuilt.aspect == aspect
            assert len(rebuilt.points) == 3
        finally:
            plt.close(rebuilt.fig)

        card.save(svg_path)
        assert "<svg" in svg_path.read_text(encoding="utf-8")

        card.save(html_path)
        html_text = html_path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html_text
        assert "<svg" in html_text
        assert "mintfig poster" in html_text
    finally:
        plt.close(card.fig)


def test_poster_dark_theme_and_save_pair(tmp_path: Path) -> None:
    card = mint.poster(
        "Solved alpha keeps chroma steady where raw opacity washes out",
        _trend_panel(),
        kicker="TIP / SOLVED ALPHA",
        points="auto",
        author="@mintfig",
        tagline="Colour mastery, step by step",
        style="swiss",
    )
    try:
        assert card.ship
        assert len(card.points) >= 2
        assert card.points[0]["index"] == "01"
        assert all(p["title"] and p["title"][0].isupper() for p in card.points)

        pair = card.save_pair(tmp_path / "alpha_poster", dark_style="obsidian")
        assert pair["ship"] is True
        assert Path(pair["light_path"]).is_file()
        assert Path(pair["dark_path"]).is_file()
        assert "<picture>" in pair["markdown"]
        assert "prefers-color-scheme: dark" in pair["markdown"]
    finally:
        plt.close(card.fig)


def test_explanation_to_poster_and_save_poster(tmp_path: Path) -> None:
    exp = mint.explain(
        "Solved alpha keeps chroma steady where raw opacity washes out",
        _trend_panel(),
        kicker="TIP / SOLVED ALPHA",
        subtitle="Fading a hue with raw alpha desaturates it toward grey.",
        source="@mintfig",
        note="Colour mastery, step by step",
    )
    try:
        p_card = exp.to_poster(aspect="portrait", points="auto")
        try:
            assert p_card.ship
            assert p_card.theme.name == "swiss"
            assert p_card.kicker == "TIP / SOLVED ALPHA"
            assert p_card.author == "@mintfig"
            assert p_card.tagline == "Colour mastery, step by step"
        finally:
            plt.close(p_card.fig)

        out_png = tmp_path / "from_explain.png"
        summ = exp.save_poster(out_png, aspect="landscape", points=None)
        assert summ["ship"] is True
        assert out_png.is_file()
        assert summ["points"] == []
    finally:
        plt.close(exp.fig)


def test_poster_multi_panel_and_validation_errors() -> None:
    card = mint.poster(
        "Batching lifts throughput 3.2x while holding p99 under 40 ms",
        mint.compare({"v1": 420, "v2 (batched)": 1340}, title="Throughput", label="Throughput", unit="req/s", highlight="v2 (batched)"),
        _trend_panel(),
        aspect="portrait",
        points=[("First", "Body one."), ("Second", "Body two.")],
    )
    try:
        assert card.ship
        assert set(card.axes.keys()) == {"a", "b"}
        assert "01" in card.to_text()
        assert "### Batching" in card.to_markdown()
    finally:
        plt.close(card.fig)

    with pytest.raises(mint.ExplainError) as err:
        mint.poster("Headline", _compare_panel(), aspect="hexagon")
    assert err.value.rule == "bad_aspect"

    with pytest.raises(mint.ExplainError) as err2:
        mint.poster("Headline", _compare_panel(), points=["a", "b", "c", "d", "e"])
    assert err2.value.rule == "poster_points_too_many"


def test_cli_poster_and_explain_poster_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_ex = cli_main(["poster", "--example"])
    assert rc_ex == 0
    ex_json = json.loads(capsys.readouterr().out)
    assert ex_json["takeaway"] == EXAMPLE_POSTER_SPEC["takeaway"]

    spec_path = tmp_path / "poster_spec.json"
    spec_path.write_text(json.dumps(ex_json), encoding="utf-8")
    out_png = tmp_path / "cli_poster.png"

    rc = cli_main(["poster", str(spec_path), "--out", str(out_png), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ship"] is True
    assert out_png.is_file()

    # Also test `mintfig explain spec.json --poster out.png`
    explain_spec = {
        "takeaway": ex_json["takeaway"],
        "kicker": ex_json["kicker"],
        "subtitle": ex_json["subtitle"],
        "panels": ex_json["panels"],
    }
    exp_spec_path = tmp_path / "explain_spec.json"
    exp_spec_path.write_text(json.dumps(explain_spec), encoding="utf-8")
    exp_poster_out = tmp_path / "from_explain_cli.png"
    rc_exp = cli_main(
        ["explain", str(exp_spec_path), "--poster", str(exp_poster_out), "--poster-points-auto"]
    )
    assert rc_exp == 0
    exp_payload = json.loads(capsys.readouterr().out)
    assert exp_payload["ship"] is True
    assert exp_poster_out.is_file()


def test_mcp_tool_mint_poster(tmp_path: Path) -> None:
    server = MCPServer(plugins=False)
    out_png = tmp_path / "mcp_poster.png"
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "mint_poster",
                "arguments": {
                    "takeaway": "Connection pooling cuts checkout p99 by 38%",
                    "kicker": "BENCHMARK / CHECKOUT",
                    "panels": [EXAMPLE_POSTER_SPEC["panels"][0]],
                    "points": "auto",
                    "author": "@mintfig",
                    "tagline": "Clear data, step by step",
                    "aspect": "square",
                    "out": str(out_png),
                },
            },
        }
    )
    assert resp is not None
    result = resp["result"]
    assert result["isError"] is False
    sc = result["structuredContent"]
    assert sc["tool"] == "mint_poster"
    assert sc["ship"] is True
    assert sc["aspect"] == "square"
    assert sc["style"] == "swiss"
    assert "<svg" in sc["html"]
    assert out_png.is_file()
    assert any(c.get("type") == "image" for c in result["content"])
