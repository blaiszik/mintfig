"""Editorial launch-table tests for ``mint.table`` (DeepMind & Anthropic styles)."""

from __future__ import annotations

from pathlib import Path

import pytest

import mintfig as mint
from mintfig._table import MAX_TABLE_ROWS, _parse_cell_number, _split_rich_lines
from mintfig.explainer import ExplainError


def _deepmind_rows() -> list[dict[str, str]]:
    """19-row grouped evaluation scorecard matching Google DeepMind launch style."""
    return [
        {"Category": "Reasoning", "Benchmark": "Humanity's Last Exam", "Metric": "No tools", "Gemini 4 Neon": "46.8%", "Claude Opus 5.5": "41.2%", "GPT-6.2 Sol": "43.5%"},
        {"Category": "Reasoning", "Benchmark": "ARC-AGI-2", "Metric": "Verified", "Gemini 4 Neon": "70.9%", "Claude Opus 5.5": "62.4%", "GPT-6.2 Sol": "65.1%"},
        {"Category": "Reasoning", "Benchmark": "GPQA Diamond", "Metric": "Score", "Gemini 4 Neon": "92.8%", "Claude Opus 5.5": "90.4%", "GPT-6.2 Sol": "91.6%"},
        {"Category": "Math", "Benchmark": "AIME 2026", "Metric": "No tools", "Gemini 4 Neon": "96.7%", "Claude Opus 5.5": "93.3%", "GPT-6.2 Sol": "96.7%"},
        {"Category": "Math", "Benchmark": "FrontierMath", "Metric": "Tier 1-3", "Gemini 4 Neon": "44.1%", "Claude Opus 5.5": "38.0%", "GPT-6.2 Sol": "41.5%"},
        {"Category": "Coding", "Benchmark": "SWE-sweep", "Metric": "Provider harness", "Gemini 4 Neon": "83.6%", "Claude Opus 5.5": "84.2%", "GPT-6.2 Sol": "79.8%"},
        {"Category": "Coding", "Benchmark": "SWE-sweep", "Metric": "Mini-SWE harness", "Gemini 4 Neon": "78.4%", "Claude Opus 5.5": "77.1%", "GPT-6.2 Sol": "74.9%"},
        {"Category": "Coding", "Benchmark": "LiveCodeBench Pro", "Metric": "Elo", "Gemini 4 Neon": "2410", "Claude Opus 5.5": "2295", "GPT-6.2 Sol": "2360"},
        {"Category": "Coding", "Benchmark": "Terminal-Bench 2", "Metric": "Score", "Gemini 4 Neon": "68.5%", "Claude Opus 5.5": "64.2%", "GPT-6.2 Sol": "61.0%"},
        {"Category": "Agentic", "Benchmark": "BrowseComp", "Metric": "Score", "Gemini 4 Neon": "61.3%", "Claude Opus 5.5": "53.8%", "GPT-6.2 Sol": "57.2%"},
        {"Category": "Agentic", "Benchmark": "OSWorld-Verified", "Metric": "Score", "Gemini 4 Neon": "72.4%", "Claude Opus 5.5": "74.1%", "GPT-6.2 Sol": "66.3%"},
        {"Category": "Agentic", "Benchmark": "Tau2-Bench", "Metric": "Retail / Telecom", "Gemini 4 Neon": "89.2%", "Claude Opus 5.5": "87.5%", "GPT-6.2 Sol": "85.0%"},
        {"Category": "Multimodal", "Benchmark": "MMMU-Pro", "Metric": "Score", "Gemini 4 Neon": "81.6%", "Claude Opus 5.5": "76.4%", "GPT-6.2 Sol": "78.1%"},
        {"Category": "Multimodal", "Benchmark": "Video-MMMU", "Metric": "Score", "Gemini 4 Neon": "87.3%", "Claude Opus 5.5": "—", "GPT-6.2 Sol": "82.0%"},
        {"Category": "Long Context", "Benchmark": "MRCR v2", "Metric": "256k to 1M (F1)", "Gemini 4 Neon": "74.5%", "Claude Opus 5.5": "68.2%", "GPT-6.2 Sol": "76.8%"},
        {"Category": "Long Context", "Benchmark": "GraphWalks", "Metric": "BFS (F1)", "Gemini 4 Neon": "88.9%", "Claude Opus 5.5": "81.0%", "GPT-6.2 Sol": "83.4%"},
        {"Category": "Factuality", "Benchmark": "SimpleQA Verified", "Metric": "Score", "Gemini 4 Neon": "64.7%", "Claude Opus 5.5": "58.9%", "GPT-6.2 Sol": "60.2%"},
        {"Category": "Multilingual", "Benchmark": "Global MMLU Lite", "Metric": "Score", "Gemini 4 Neon": "91.4%", "Claude Opus 5.5": "89.7%", "GPT-6.2 Sol": "90.1%"},
        {"Category": "Safety", "Benchmark": "WildGuard", "Metric": "Adjusted accuracy", "Gemini 4 Neon": "94.2%", "Claude Opus 5.5": "93.1%", "GPT-6.2 Sol": "91.8%"},
    ]


def _anthropic_rows() -> list[dict[str, str]]:
    """7-row multi-line box-grid scorecard matching Anthropic launch style."""
    return [
        {
            "Benchmark": "SWE-bench Verified\n~Agentic coding",
            "Claude Fable 5.1": "80.8%\n~high effort",
            "Claude Fable 5.0": "77.2%\n~high effort",
            "GPT-6.2 Sol": "75.6%\n~default",
        },
        {
            "Benchmark": "Terminal-Bench 2.0\n~Agentic terminal coding",
            "Claude Fable 5.1": "65.4%\n~max effort",
            "Claude Fable 5.0": "59.8%\n~high effort",
            "GPT-6.2 Sol": "61.0%\n~default",
        },
        {
            "Benchmark": "ARC-AGI-2\n~Abstract reasoning",
            "Claude Fable 5.1": "68.8%\n~adaptive",
            "Claude Fable 5.0": "54.2%\n~adaptive",
            "GPT-6.2 Sol": "65.1%\n~high",
        },
        {
            "Benchmark": "CyberGym\n~Vulnerability discovery",
            "Claude Fable 5.1": "77.9%\n~partial\n41.7%\n~strict",
            "Claude Fable 5.0": "68.4%\n~partial\n33.2%\n~strict",
            "GPT-6.2 Sol": "71.0%\n~partial\n35.8%\n~strict",
        },
        {
            "Benchmark": "GPQA Diamond\n~Graduate science",
            "Claude Fable 5.1": "91.3%\n~no tools",
            "Claude Fable 5.0": "88.9%\n~no tools",
            "GPT-6.2 Sol": "91.6%\n~no tools",
        },
        {
            "Benchmark": "OSWorld-Verified\n~Computer use",
            "Claude Fable 5.1": "74.1%\n~100 steps",
            "Claude Fable 5.0": "66.7%\n~100 steps",
            "GPT-6.2 Sol": "66.3%\n~100 steps",
        },
        {
            "Benchmark": "MRCR v2\n~Long-context retrieval",
            "Claude Fable 5.1": "76.0%\n~1M context\n93.1%\n~256k context",
            "Claude Fable 5.0": "64.5%\n~1M context\n88.2%\n~256k context",
            "GPT-6.2 Sol": "76.8%\n~1M context\n90.4%\n~256k context",
        },
    ]


def test_parse_cell_number_and_rich_lines() -> None:
    assert _parse_cell_number("70.9%") == pytest.approx(70.9)
    assert _parse_cell_number("61") == pytest.approx(61.0)
    assert _parse_cell_number("1,853") == pytest.approx(1853.0)
    assert _parse_cell_number("31.4%²") == pytest.approx(31.4)
    assert _parse_cell_number("77.9%\n~partial\n41.7%\n~strict") == pytest.approx(77.9)
    assert _parse_cell_number("$12.50") == pytest.approx(12.5)
    assert _parse_cell_number("—") is None
    assert _parse_cell_number("-") is None
    assert _parse_cell_number("N/A") is None
    assert _parse_cell_number(None) is None
    assert _parse_cell_number(True) is None

    assert _split_rich_lines("77.9%\n~partial\n41.7%\n~strict") == [
        ("77.9%", False),
        ("partial", True),
        ("41.7%", False),
        ("strict", True),
    ]


def test_max_table_rows_raised_to_25() -> None:
    assert MAX_TABLE_ROWS == 25
    rows = [{"Item": f"Bench {i + 1}", "Score": 70.0 + i * 0.5} for i in range(25)]
    panel = mint.table(rows)
    fig = mint.explain(
        "All 25 benchmark rows render without trimming",
        panel,
        width="slide",
    )
    assert fig.ship, fig.issues
    assert any("25 rows" in f for f in panel.facts)


def test_deepmind_19_row_grouped_launch_table_ships_and_roundtrips(tmp_path: Path) -> None:
    rows = _deepmind_rows()
    panel = mint.table(
        rows,
        group_by="Category",
        sublabel_col="Metric",
        highlight_col="Gemini 4 Neon",
        highlight_col_color="#4285F4",
        row_best="max",
        row_best_fill=("#9AD0FF", "#E3E8EE"),
    )
    fig = mint.explain(
        "Gemini 4 Neon leads 16 of 19 evaluations across eight capability groups",
        panel,
        width="slide",
        source="Internal model evaluation suite",
    )
    assert fig.ship, fig.issues
    assert not any(iss["rule"] == "text_overlaps" for iss in fig.issues)
    assert any("Gemini 4 Neon leads 16 of 19 rows" in f for f in panel.facts)

    # Verify repeated category names are suppressed in markdown
    md = panel._markdown  # type: ignore[attr-defined]
    assert md.count("Reasoning") == 1
    assert md.count("Coding") == 1
    assert md.count("Agentic") == 1

    # Verify highlight_col frame and conditional winner shading patches exist on axes
    ax = fig.fig.axes[0]
    rect_edges = [p.get_edgecolor() for p in ax.patches]
    assert len(rect_edges) >= 19  # 19 winner fills (plus tie) + 1 highlight_col border

    # Exact JSON spec & PNG round-trip
    spec = fig.to_spec()
    reloaded = mint.load(spec)
    assert reloaded.to_spec() == spec
    assert reloaded.ship, reloaded.issues

    out_png = tmp_path / "deepmind_launch.png"
    fig.save(out_png)
    from_png = mint.load(out_png)
    assert from_png.to_spec() == spec


def test_anthropic_multiline_box_grid_sage_column_ships_and_roundtrips(tmp_path: Path) -> None:
    rows = _anthropic_rows()
    panel = mint.table(
        rows,
        highlight_col="Claude Fable 5.1",
        highlight_col_color="#6B7F5E",
        highlight_col_fill="#DCE5D7",
        grid="box",
    )
    fig = mint.explain(
        "Claude Fable 5.1 improves across agentic coding, terminal, and reasoning tasks",
        panel,
        width="chat",
    )
    assert fig.ship, fig.issues
    assert not any(iss["rule"] == "text_overlaps" for iss in fig.issues)
    assert not any(iss["rule"] == "font_sizes" for iss in fig.issues)

    # Rich markdown strips ~ prefixes and joins lines cleanly
    md = panel._markdown  # type: ignore[attr-defined]
    assert "~" not in md
    assert "77.9% / partial / 41.7% / strict" in md

    spec = fig.to_spec()
    assert spec["panels"][0]["grid"] == "box"
    assert spec["panels"][0]["highlight_col"] == "Claude Fable 5.1"
    assert spec["panels"][0]["highlight_col_fill"] == "#DCE5D7"
    assert mint.load(spec).to_spec() == spec

    out_png = tmp_path / "anthropic_launch.png"
    fig.save(out_png)
    assert mint.load(out_png).to_spec() == spec


def test_row_best_mixed_directions_dict_and_sequence() -> None:
    rows = [
        {"Category": "Discovery", "Benchmark": "Matbench F1", "Metric": "Higher better", "MACE-MPA": "0.842", "SevenNet": "0.819", "MatterSim": "0.831"},
        {"Category": "Forces", "Benchmark": "Force MAE", "Metric": "meV/A", "MACE-MPA": "18.4", "SevenNet": "16.9", "MatterSim": "19.2"},
        {"Category": "Thermodynamics", "Benchmark": "Hull MAE", "Metric": "meV/atom", "MACE-MPA": "21.0", "SevenNet": "23.5", "MatterSim": "22.1"},
    ]
    # Mapping keyed by Benchmark name (col 1 when col 0 is group_by)
    panel_dict = mint.table(
        rows,
        group_by="Category",
        sublabel_col="Metric",
        highlight_col="MACE-MPA",
        row_best={"Matbench F1": "max", "Force MAE": "min", "Hull MAE": "min"},
    )
    fig_dict = mint.explain(
        "MACE-MPA leads 2 of 3 MLIP metrics while SevenNet wins Force MAE",
        panel_dict,
        width="slide",
    )
    assert fig_dict.ship, fig_dict.issues
    assert any("MACE-MPA leads 2 of 3 rows" in f for f in panel_dict.facts)
    assert mint.load(fig_dict.to_spec()).to_spec() == fig_dict.to_spec()

    # Sequence form
    panel_seq = mint.table(
        rows,
        group_by="Category",
        sublabel_col="Metric",
        highlight_col="MACE-MPA",
        row_best=["max", "min", "min"],
        row_best_cols=["MACE-MPA", "SevenNet", "MatterSim"],
    )
    fig_seq = mint.explain(
        "MACE-MPA leads 2 of 3 MLIP metrics",
        panel_seq,
        width="slide",
    )
    assert fig_seq.ship, fig_seq.issues
    assert any("MACE-MPA leads 2 of 3 rows" in f for f in panel_seq.facts)
    assert mint.load(fig_seq.to_spec()).to_spec() == fig_seq.to_spec()


def test_editorial_table_dark_theme_ships() -> None:
    rows = _deepmind_rows()[:8]
    fig = mint.explain(
        "Gemini 4 Neon leads 7 of 8 reasoning and coding benchmarks",
        mint.table(
            rows,
            group_by="Category",
            sublabel_col="Metric",
            highlight_col="Gemini 4 Neon",
            highlight_col_color="#60A5FA",
            row_best="max",
        ),
        style="obsidian",
        width="slide",
    )
    assert fig.ship, fig.issues


def test_editorial_sublabel_hidden_header_and_blank_group_continuation() -> None:
    rows = [
        {"Category": "Math", "Benchmark": "AIME 2026", "_metric": "No tools", "Model A": "96.7%", "Model B": "93.3%"},
        {"Category": "", "Benchmark": "FrontierMath", "_metric": "", "Model A": "44.1%", "Model B": "38.0%"},
        {"Category": "Coding", "Benchmark": "SWE-bench", "_metric": None, "Model A": "80.8%", "Model B": "77.2%"},
    ]
    panel = mint.table(
        rows,
        group_by="Category",
        sublabel_col="_metric",
        highlight_col="Model A",
        row_best="max",
    )
    fig = mint.explain("Model A leads 3 of 3 rows", panel, width="chat")
    assert fig.ship, fig.issues
    # Blank continuation in group_by and empty sublabel_col cells render blank, not em-dash
    assert not any("empty cell" in f for f in panel.facts)
    assert panel._table_view["headers"][2] == ""  # type: ignore[attr-defined]
    assert panel._table_view["cells"][1][2] == ""  # type: ignore[attr-defined]
    assert panel._table_view["cells"][2][2] == ""  # type: ignore[attr-defined]


def test_editorial_validation_errors_have_fix_hints() -> None:
    rows = [{"Cat": "A", "Bench": "X", "M1": "80%", "M2": "75%"}]

    for kwargs in (
        {"grid": "striped"},
        {"group_by": "NoSuchCol"},
        {"sublabel_col": "NoSuchCol"},
        {"group_by": "Cat", "sublabel_col": "Cat"},
        {"highlight_col": "NoSuchCol"},
        {"highlight_col": "M1", "highlight_col_color": "not-a-color"},
        {"highlight_col": "M1", "highlight_col_fill": "not-a-color"},
        {"row_best": "median"},
        {"row_best": ["max", "min"]},
        {"row_best": {"MissingRow": "max"}},
        {"row_best": "max", "row_best_cols": ["NoSuchCol"]},
        {"row_best": "max", "row_best_fill": ("#9AD0FF",)},
    ):
        with pytest.raises(ExplainError) as exc_info:
            mint.table(rows, **kwargs)  # type: ignore[arg-type]
        assert exc_info.value.fix_hint
