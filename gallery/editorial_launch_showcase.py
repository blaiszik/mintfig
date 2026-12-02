"""Editorial Launch Scorecards & Effort Curves showcase for ``mintfig``.

Builds six publication-grade editorial figures in ``gallery/output/editorial_launches/``
(each saved beside its reproducible ``.spec.json`` and verified for ``ship=True``,
zero overlaps, and zero ``claim_number_mismatch``):

1. ``01_gemini4_neon_eval_table.png`` — Google DeepMind-style grouped evaluation scorecard
   (19 rows across 8 capability categories; pure white ground, crisp ``#4285F4`` hero
   border around Gemini 4 Neon, conditional ``#9AD0FF`` / ``#E3E8EE`` winner fills).
2. ``02_tbench_science_effort_curve.png`` — Anthropic-style framed cost-vs-score effort
   trajectory (warm paper ground, hairline card border, top-right square-swatch legend,
   compact plain log ticks ``10, 15, 20, 30, 40, 50``, dark-outlined pastel markers).
3. ``03_claude_fable_5_1_scorecard.png`` — Anthropic-style editorial launch scorecard
   (warm paper ground, serif headline, full ``grid="box"`` hairlines, sage-olive bordered
   & tinted featured column, multi-line rich cells with muted sub-labels).
4. ``04_matbench_mlip_launch_table.png`` — Materials-science MLIP launch scorecard in the
   same DeepMind grouped winner-shading grammar (synthetic/illustrative Matbench-style
   benchmark with mixed higher-is-better / lower-is-better per-row winners).
5. ``05_three_class_pareto_frontier.png`` — Synthetic 3-class model family effort & cost
   Pareto frontier (``Limerick 4``, ``Ballad 4``, ``Oratorio 4`` across four effort tiers
   on warm paper ground with hairline card frame, dark-outlined pastel markers, and
   dashed Pareto envelope).
6. ``06_three_class_editorial_scorecard.png`` — Synthetic 3-class editorial box-grid
   release scorecard comparing ``Oratorio 4``, ``Ballad 4``, ``Limerick 4``, and rival
   ``Granite-Max 5`` across seven multi-line evaluation and efficiency rows.

Run from the ``mintfig`` repository root:

    MPLCONFIGDIR=/tmp/mpl-panels .venv/bin/python gallery/editorial_launch_showcase.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mintfig as mint

OUT_DIR = Path(__file__).resolve().parent / "output" / "editorial_launches"


def _save_and_verify(exp: Any, stem: str, out_dir: Path) -> dict[str, Any]:
    """Assert ship gate, zero overlaps, zero claim mismatches; save PNG + JSON spec."""
    summary = exp.summary()
    issues = list(summary.get("issues") or ())
    blocking = [i for i in issues if i.get("blocks_ship")]
    mismatches = [i for i in issues if i.get("rule") == "claim_number_mismatch"]
    overlaps = [i for i in issues if i.get("rule") == "text_overlaps"]
    assert summary["ship"] is True, f"{stem}: ship=False; blocking={blocking}; all={issues}"
    assert not mismatches, f"{stem}: claim_number_mismatch={mismatches}"
    assert not overlaps, f"{stem}: text_overlaps={overlaps}"

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    spec_path = out_dir / f"{stem}.spec.json"
    exp.save(png_path)
    spec = exp.to_spec()
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Verify exact JSON round-trip via mint.load()
    reloaded = mint.load(spec)
    assert reloaded.to_spec() == spec, f"{stem}: JSON spec round-trip mismatch"
    plt.close(reloaded.fig)
    plt.close(exp.fig)

    return {
        "stem": stem,
        "png": png_path.name,
        "ship": summary["ship"],
        "issues": issues,
        "facts": summary.get("facts", []),
    }


def build_01_gemini4_neon_eval_table(out_dir: Path) -> dict[str, Any]:
    """Google DeepMind-style 19-row grouped evaluation scorecard for Gemini 4 Neon."""
    rows = [
        {
            " ": "Capability\nIndices",
            "Benchmark": "AA Index v5.0.1",
            "_Metric": "",
            "Gemini 4 Neon": "61",
            "Claude Opus 5.5": "59",
            "GPT-6.2 Sol": "57",
        },
        {
            " ": "Capability\nIndices",
            "Benchmark": "Vals Index v2.2",
            "_Metric": "",
            "Gemini 4 Neon": "70.9%",
            "Claude Opus 5.5": "70.1%",
            "GPT-6.2 Sol": "66.1%",
        },
        {
            " ": "Agentic coding",
            "Benchmark": "CursorBench 4.1",
            "_Metric": "Score",
            "Gemini 4 Neon": "65.4%",
            "Claude Opus 5.5": "58.1%",
            "GPT-6.2 Sol": "—",
        },
        {
            " ": "Agentic coding",
            "Benchmark": "Terminal-bench 4.1",
            "_Metric": "Cheating adjusted\naccuracy",
            "Gemini 4 Neon": "65.2%",
            "Claude Opus 5.5": "65.8%",
            "GPT-6.2 Sol": "61.5%",
        },
        {
            " ": "Agentic coding",
            "Benchmark": "FrontierCode 2.0",
            "_Metric": "Main score",
            "Gemini 4 Neon": "46.2%",
            "Claude Opus 5.5": "47.3%",
            "GPT-6.2 Sol": "43.8%",
        },
        {
            " ": "Agentic coding",
            "Benchmark": "SWE-sweep",
            "_Metric": "Provider harness",
            "Gemini 4 Neon": "39.0%",
            "Claude Opus 5.5": "10.1%",
            "GPT-6.2 Sol": "8.3%",
        },
        {
            " ": "Agentic coding",
            "Benchmark": "SWE-sweep",
            "_Metric": "Mini-SWE harness",
            "Gemini 4 Neon": "12.8%",
            "Claude Opus 5.5": "3.6%",
            "GPT-6.2 Sol": "11.6%",
        },
        {
            " ": "Knowledge work",
            "Benchmark": "AutomationBench",
            "_Metric": "",
            "Gemini 4 Neon": "56.3%",
            "Claude Opus 5.5": "42.5%",
            "GPT-6.2 Sol": "41.3%",
        },
        {
            " ": "Knowledge work",
            "Benchmark": "Agents' Last Exam v1.1",
            "_Metric": "",
            "Gemini 4 Neon": "75.8%",
            "Claude Opus 5.5": "71.6%",
            "GPT-6.2 Sol": "73.0%",
        },
        {
            " ": "Science and\nmath",
            "Benchmark": "RiemannBench",
            "_Metric": "",
            "Gemini 4 Neon": "84.0%",
            "Claude Opus 5.5": "80.0%",
            "GPT-6.2 Sol": "80.0%",
        },
        {
            " ": "Science and\nmath",
            "Benchmark": "Terminal-Bench-Science 0.1",
            "_Metric": "",
            "Gemini 4 Neon": "70.5%",
            "Claude Opus 5.5": "63.3%",
            "GPT-6.2 Sol": "68.0%",
        },
        {
            " ": "Reasoning",
            "Benchmark": "HLE-Diamond",
            "_Metric": "",
            "Gemini 4 Neon": "71.3%",
            "Claude Opus 5.5": "67.9%",
            "GPT-6.2 Sol": "64.0%",
        },
        {
            " ": "Multimodal\nunderstanding",
            "Benchmark": "MKA",
            "_Metric": "Climb WSR",
            "Gemini 4 Neon": "56.5%",
            "Claude Opus 5.5": "53.0%",
            "GPT-6.2 Sol": "52.7%",
        },
        {
            " ": "Multimodal\nunderstanding",
            "Benchmark": "Chartography",
            "_Metric": "",
            "Gemini 4 Neon": "73.5%",
            "Claude Opus 5.5": "66.3%",
            "GPT-6.2 Sol": "75.1%",
        },
        {
            " ": "Multimodal\nunderstanding",
            "Benchmark": "LVBench",
            "_Metric": "",
            "Gemini 4 Neon": "89.0%",
            "Claude Opus 5.5": "83.7%",
            "GPT-6.2 Sol": "87.6%",
        },
        {
            " ": "Long context",
            "Benchmark": "GraphWalks",
            "_Metric": "256k to 1M, BFS (F1)",
            "Gemini 4 Neon": "95.2%",
            "Claude Opus 5.5": "66.8%",
            "GPT-6.2 Sol": "80.1%",
        },
        {
            " ": "Cybersecurity",
            "Benchmark": "CWE-Bench v2",
            "_Metric": "",
            "Gemini 4 Neon": "70.7%",
            "Claude Opus 5.5": "67.1%",
            "GPT-6.2 Sol": "66.0%",
        },
        {
            " ": "Cybersecurity",
            "Benchmark": "SEC-bench Pro",
            "_Metric": "",
            "Gemini 4 Neon": "90.5%",
            "Claude Opus 5.5": "—",
            "GPT-6.2 Sol": "88.3%",
        },
        {
            " ": "Cybersecurity",
            "Benchmark": "WebExploitBench v1.2",
            "_Metric": "",
            "Gemini 4 Neon": "51.3%",
            "Claude Opus 5.5": "37.1%",
            "GPT-6.2 Sol": "—",
        },
    ]

    panel = mint.table(
        rows,
        group_by=" ",
        sublabel_col="_Metric",
        highlight_col="Gemini 4 Neon",
        highlight_col_color="#4285F4",
        row_best="max",
        row_best_cols=("Gemini 4 Neon", "Claude Opus 5.5", "GPT-6.2 Sol"),
        row_best_fill=("#9AD0FF", "#E3E8EE"),
    )
    exp = mint.explain(
        "Gemini 4 Neon leads 16 of 19 evaluations across eight capability domains",
        panel,
        style="prism",
        accent="#4285F4",
        density="compact",
        width="slide",
        source="Methodology: deepmind.google/models/evals-methodology/gemini-4-neon",
    )
    return _save_and_verify(exp, "01_gemini4_neon_eval_table", out_dir)


def build_02_tbench_science_effort_curve(out_dir: Path) -> dict[str, Any]:
    """Anthropic-style framed cost-vs-score effort trajectory on Terminal-Bench-Science 0.1."""
    data = [
        {"model": "Fable 5.1", "effort": "low", "cost": 11.1, "score": 26.3},
        {"model": "Fable 5.1", "effort": "med", "cost": 14.9, "score": 35.8},
        {"model": "Fable 5.1", "effort": "high", "cost": 20.3, "score": 40.0},
        {"model": "Fable 5.1", "effort": "xhigh", "cost": 31.8, "score": 49.4},
        {"model": "Fable 5.1", "effort": "max", "cost": 38.0, "score": 52.6},
        {"model": "Fable 5", "effort": "low", "cost": 17.1, "score": 12.2},
        {"model": "Fable 5", "effort": "med", "cost": 25.2, "score": 21.4},
        {"model": "Fable 5", "effort": "high", "cost": 34.2, "score": 25.0},
        {"model": "Fable 5", "effort": "xhigh", "cost": 36.0, "score": 23.4},
        {"model": "Fable 5", "effort": "max", "cost": 43.8, "score": 24.7},
    ]

    panel = mint.relate(
        "cost",
        "score",
        data=data,
        names="effort",
        groups="model",
        connect_groups=True,
        outlined_markers=True,
        marker_colors={"Fable 5.1": "#C8D5B9", "Fable 5": "#C2D1E5"},
        legend="swatch",
        label_all=True,
        log_x=True,
        x_label="Mean cost per task (USD, log scale)",
        y_label="Score (%)",
        unit="%",
        title="Terminal-Bench-Science 0.1  ·  Agentic scientific research",
        right_label="Accuracy vs Cost",
        frame=True,
    )
    exp = mint.explain(
        "Fable 5.1 more than doubles Fable 5 on Terminal-Bench-Science 0.1 at lower cost (52.6% vs 24.7%)",
        panel,
        style="paper",
        accent="#6B7F5E",
        color_names=False,
        width="slide",
        source="Terminal-Bench-Science 0.1 scores by cost (log scale), at each effort level.",
    )
    return _save_and_verify(exp, "02_tbench_science_effort_curve", out_dir)


def build_03_claude_fable_5_1_scorecard(out_dir: Path) -> dict[str, Any]:
    """Anthropic-style editorial box-grid scorecard for Claude Fable 5.1."""
    rows = [
        {
            " ": "Agentic scientific research\n~Terminal-Bench-Science 0.1",
            "Fable 5.1": "52.6%",
            "Fable 5": "24.7%¹",
            "Opus 5": "29.0%¹",
            "GPT-5.6 Sol": "22.4%",
        },
        {
            " ": "Agentic coding\n~Terminal-Bench 4.0",
            "Fable 5.1": "55.8%\n60.9%\n~Mythos 5.1",
            "Fable 5": "42.0%",
            "Opus 5": "52.3%",
            "GPT-5.6 Sol": "37.3%",
        },
        {
            " ": "Knowledge work\n~GDPval-AA v2",
            "Fable 5.1": "1853",
            "Fable 5": "1723",
            "Opus 5": "1824",
            "GPT-5.6 Sol": "1711",
        },
        {
            " ": "Computer use\n~OSWorld 2.0",
            "Fable 5.1": "77.9%\n~partial\n41.7%\n~strict",
            "Fable 5": "72.9%\n~partial\n36.1%\n~strict",
            "Opus 5": "75.4%\n~partial\n39.6%\n~strict",
            "GPT-5.6 Sol": "—",
        },
        {
            " ": "Multidisciplinary reasoning\n~Humanity's Last Exam",
            "Fable 5.1": "60.9%\n~no tools\n65.0%\n~with tools",
            "Fable 5": "57.8%\n~no tools\n63.8%\n~with tools",
            "Opus 5": "56.6%\n~no tools\n63.6%\n~with tools",
            "GPT-5.6 Sol": "—",
        },
        {
            " ": "Business workflows\n~AutomationBench",
            "Fable 5.1": "31.4%²",
            "Fable 5": "17.1%",
            "Opus 5": "26.9%",
            "GPT-5.6 Sol": "19.6%",
        },
        {
            " ": "Agentic coding\n~CursorBench 3.2.0",
            "Fable 5.1": "73.4%",
            "Fable 5": "70.5%",
            "Opus 5": "70.0%",
            "GPT-5.6 Sol": "67.2%",
        },
    ]

    panel = mint.table(
        rows,
        highlight_col="Fable 5.1",
        highlight_col_color="#6B7F5E",
        highlight_col_fill="#CFD8C4",
        grid="box",
    )
    exp = mint.explain(
        "Claude Fable 5.1",
        panel,
        style="paper",
        accent="#6B7F5E",
        width="slide",
        source=(
            "Evaluated with production safeguards enabled. ¹ Terminal-Bench-Science 0.1 SE ±3.5–4.5 pts; "
            "re-run under matched conditions. ² AutomationBench & OSWorld 2.0 evaluated on Aug 2026 task release."
        ),
    )
    return _save_and_verify(exp, "03_claude_fable_5_1_scorecard", out_dir)


def build_04_matbench_mlip_launch_table(out_dir: Path) -> dict[str, Any]:
    """Materials-science MLIP launch table in DeepMind grouped winner-shading grammar."""
    rows = [
        {
            " ": "Thermodynamic\nStability",
            "Benchmark": "Discovery F1",
            "_Metric": "Higher is better",
            "MACE-MP-0b": "0.812",
            "SevenNet-l3i5": "0.788",
            "MatterSim-v1": "0.804",
            "CHGNet": "0.742",
        },
        {
            " ": "Thermodynamic\nStability",
            "Benchmark": "DAF",
            "_Metric": "Discovery acceleration",
            "MACE-MP-0b": "4.68×",
            "SevenNet-l3i5": "4.41×",
            "MatterSim-v1": "4.59×",
            "CHGNet": "3.92×",
        },
        {
            " ": "Thermodynamic\nStability",
            "Benchmark": "Precision",
            "_Metric": "Stable crystal fraction",
            "MACE-MP-0b": "0.764",
            "SevenNet-l3i5": "0.748",
            "MatterSim-v1": "0.771",
            "CHGNet": "0.701",
        },
        {
            " ": "Energy & Force\nAccuracy",
            "Benchmark": "Formation MAE",
            "_Metric": "meV/atom (lower better)",
            "MACE-MP-0b": "28.4",
            "SevenNet-l3i5": "33.2",
            "MatterSim-v1": "30.6",
            "CHGNet": "48.5",
        },
        {
            " ": "Energy & Force\nAccuracy",
            "Benchmark": "Force MAE",
            "_Metric": "meV/Å (lower better)",
            "MACE-MP-0b": "41.2",
            "SevenNet-l3i5": "45.8",
            "MatterSim-v1": "44.1",
            "CHGNet": "69.4",
        },
        {
            " ": "Energy & Force\nAccuracy",
            "Benchmark": "Stress RMSE",
            "_Metric": "GPa (lower better)",
            "MACE-MP-0b": "0.34",
            "SevenNet-l3i5": "0.39",
            "MatterSim-v1": "0.36",
            "CHGNet": "0.62",
        },
        {
            " ": "Phonon &\nThermal",
            "Benchmark": "κ SRME",
            "_Metric": "Thermal cond. (lower better)",
            "MACE-MP-0b": "0.48",
            "SevenNet-l3i5": "0.56",
            "MatterSim-v1": "0.51",
            "CHGNet": "0.89",
        },
        {
            " ": "Phonon &\nThermal",
            "Benchmark": "Phonon MAE",
            "_Metric": "THz (lower better)",
            "MACE-MP-0b": "0.21",
            "SevenNet-l3i5": "0.25",
            "MatterSim-v1": "0.20",
            "CHGNet": "0.41",
        },
        {
            " ": "Throughput",
            "Benchmark": "MD Throughput",
            "_Metric": "Steps/s (1k atoms)",
            "MACE-MP-0b": "142",
            "SevenNet-l3i5": "168",
            "MatterSim-v1": "124",
            "CHGNet": "118",
        },
    ]

    directions = {
        "Discovery F1": "max",
        "DAF": "max",
        "Precision": "max",
        "Formation MAE": "min",
        "Force MAE": "min",
        "Stress RMSE": "min",
        "κ SRME": "min",
        "Phonon MAE": "min",
        "MD Throughput": "max",
    }

    panel = mint.table(
        rows,
        group_by=" ",
        sublabel_col="_Metric",
        highlight_col="MACE-MP-0b",
        highlight_col_color="#0D9488",
        row_best=directions,
        row_best_cols=("MACE-MP-0b", "SevenNet-l3i5", "MatterSim-v1", "CHGNet"),
        row_best_fill=("#A7F3D0", "#E3E8EE"),
    )
    exp = mint.explain(
        "MACE-MP-0b leads 6 of 9 universal MLIP benchmarks; SevenNet-l3i5 leads MD throughput",
        panel,
        style="prism",
        accent="#0D9488",
        width="slide",
        source="Synthetic / illustrative Matbench-style MLIP benchmark (lower is better for MAE, RMSE, and κ SRME).",
    )
    return _save_and_verify(exp, "04_matbench_mlip_launch_table", out_dir)


def build_05_three_class_pareto_frontier(out_dir: Path) -> dict[str, Any]:
    """Synthetic 3-class model family effort & cost Pareto frontier (Limerick, Ballad, Oratorio)."""
    data = [
        {"model": "Limerick 4", "effort": "low", "cost": 0.45, "score": 41.2},
        {"model": "Limerick 4", "effort": "med", "cost": 0.95, "score": 54.8},
        {"model": "Limerick 4", "effort": "high", "cost": 2.10, "score": 59.6},
        {"model": "Limerick 4", "effort": "max", "cost": 4.20, "score": 59.1},
        {"model": "Ballad 4", "effort": "low", "cost": 2.30, "score": 63.4},
        {"model": "Ballad 4", "effort": "med", "cost": 4.40, "score": 74.6},
        {"model": "Ballad 4", "effort": "high", "cost": 8.60, "score": 79.2},
        {"model": "Ballad 4", "effort": "max", "cost": 16.80, "score": 79.8},
        {"model": "Oratorio 4", "effort": "low", "cost": 9.40, "score": 76.5},
        {"model": "Oratorio 4", "effort": "med", "cost": 15.20, "score": 85.4},
        {"model": "Oratorio 4", "effort": "high", "cost": 24.50, "score": 89.9},
        {"model": "Oratorio 4", "effort": "max", "cost": 39.00, "score": 91.4},
    ]

    panel = mint.relate(
        "cost",
        "score",
        data=data,
        names="effort",
        groups="model",
        connect_groups=True,
        frontier="upper-left",
        outlined_markers=True,
        marker_colors={
            "Oratorio 4": "#B9D4BE",
            "Ballad 4": "#E8D19A",
            "Limerick 4": "#B8CBE4",
        },
        legend="swatch",
        label_all=True,
        log_x=True,
        x_label="Mean cost per task (USD, log scale)",
        y_label="Score (%)",
        unit="%",
        title="LabBench-Term 2.0  ·  Three-class effort scaling & diminishing returns",
        right_label="Accuracy vs Cost",
        frame=True,
    )
    exp = mint.explain(
        "Switching model class beats maxing out effort: Limerick 4, Ballad 4, and Oratorio 4 span 41.2% to 91.4%",
        panel,
        style="paper",
        accent="#4E7A5B",
        color_names=False,
        width="slide",
        source="Synthetic 3-class model benchmark data (Oratorio 4, Ballad 4, Limerick 4); accuracy by reasoning effort and log cost.",
    )
    return _save_and_verify(exp, "05_three_class_pareto_frontier", out_dir)


def build_06_three_class_editorial_scorecard(out_dir: Path) -> dict[str, Any]:
    """Synthetic 3-class warm-parchment editorial box-grid launch scorecard."""
    rows = [
        {
            " ": "Scientific research\n~LabBench-Term 2.0",
            "Oratorio 4": "91.4%",
            "Ballad 4": "79.8%",
            "Limerick 4": "59.1%",
            "Granite-Max 5": "82.6%¹",
        },
        {
            " ": "Agentic coding\n~ShellCraft 4.0",
            "Oratorio 4": "86.2%\n~max effort\n78.5%\n~med effort",
            "Ballad 4": "76.4%\n~max effort\n69.0%\n~med effort",
            "Limerick 4": "58.4%\n~max effort\n51.2%\n~med effort",
            "Granite-Max 5": "79.1%\n~max effort\n68.4%\n~med effort",
        },
        {
            " ": "Knowledge work\n~Polymath Eval v3",
            "Oratorio 4": "1940",
            "Ballad 4": "1815",
            "Limerick 4": "1640",
            "Granite-Max 5": "1860",
        },
        {
            " ": "Computer use\n~DesktopGym 3.0",
            "Oratorio 4": "84.6%\n~partial\n52.4%\n~strict",
            "Ballad 4": "76.8%\n~partial\n44.1%\n~strict",
            "Limerick 4": "61.5%\n~partial\n31.8%\n~strict",
            "Granite-Max 5": "77.2%\n~partial\n45.0%\n~strict",
        },
        {
            " ": "Multidisciplinary QA\n~Frontier-HLE",
            "Oratorio 4": "74.8%\n~with tools\n68.2%\n~no tools",
            "Ballad 4": "66.1%\n~with tools\n60.4%\n~no tools",
            "Limerick 4": "49.5%\n~with tools\n44.0%\n~no tools",
            "Granite-Max 5": "69.0%\n~with tools\n61.8%\n~no tools",
        },
        {
            " ": "Speed & throughput\n~Output tok/s · TTFT",
            "Oratorio 4": "68 tok/s\n~0.62 s TTFT",
            "Ballad 4": "145 tok/s\n~0.28 s TTFT",
            "Limerick 4": "340 tok/s\n~0.11 s TTFT",
            "Granite-Max 5": "54 tok/s\n~0.85 s TTFT",
        },
        {
            " ": "API pricing\n~Input / Output per 1M",
            "Oratorio 4": "$5.00 / $25.00\n~1M context",
            "Ballad 4": "$1.50 / $7.50\n~1M context",
            "Limerick 4": "$0.25 / $1.25\n~512k context",
            "Granite-Max 5": "$6.00 / $30.00\n~1M context",
        },
    ]

    panel = mint.table(
        rows,
        highlight_col="Oratorio 4",
        highlight_col_color="#4E7A5B",
        highlight_col_fill="#D7E4D9",
        grid="box",
    )
    exp = mint.explain(
        "Oratorio 4, Ballad 4 & Limerick 4 — Three-Class Release Scorecard",
        panel,
        style="paper",
        accent="#4E7A5B",
        color_names=False,
        width="slide",
        source=(
            "Synthetic illustrative 3-class release scorecard. "
            "¹ Granite-Max 5 evaluated at max reasoning effort across 3 trials/task."
        ),
    )
    return _save_and_verify(exp, "06_three_class_editorial_scorecard", out_dir)


def build_07_three_class_pareto_square(out_dir: Path) -> dict[str, Any]:
    """More square, compact (~4:3) synthetic 3-class Pareto frontier card."""
    data = [
        {"model": "Limerick 4", "effort": "low", "cost": 0.45, "score": 41.2},
        {"model": "Limerick 4", "effort": "med", "cost": 0.95, "score": 54.8},
        {"model": "Limerick 4", "effort": "high", "cost": 2.10, "score": 59.6},
        {"model": "Limerick 4", "effort": "max", "cost": 4.20, "score": 59.1},
        {"model": "Ballad 4", "effort": "low", "cost": 2.30, "score": 63.4},
        {"model": "Ballad 4", "effort": "med", "cost": 4.40, "score": 74.6},
        {"model": "Ballad 4", "effort": "high", "cost": 8.60, "score": 79.2},
        {"model": "Ballad 4", "effort": "max", "cost": 16.80, "score": 79.8},
        {"model": "Oratorio 4", "effort": "low", "cost": 9.40, "score": 76.5},
        {"model": "Oratorio 4", "effort": "med", "cost": 15.20, "score": 85.4},
        {"model": "Oratorio 4", "effort": "high", "cost": 24.50, "score": 89.9},
        {"model": "Oratorio 4", "effort": "max", "cost": 39.00, "score": 91.4},
    ]

    panel = mint.relate(
        "cost",
        "score",
        data=data,
        names="effort",
        groups="model",
        connect_groups=True,
        frontier="upper-left",
        outlined_markers=True,
        marker_colors={
            "Oratorio 4": "#B9D4BE",
            "Ballad 4": "#E8D19A",
            "Limerick 4": "#B8CBE4",
        },
        legend="swatch",
        label_all=True,
        log_x=True,
        x_label="Mean cost per task (USD, log scale)",
        y_label="Score (%)",
        unit="%",
        title="LabBench-Term 2.0  ·  Three-class effort scaling",
        right_label="Accuracy vs Cost",
        frame=True,
    )
    exp = mint.explain(
        "Switching model class beats maxing out effort across 41.2% to 91.4%",
        panel,
        style="paper",
        accent="#4E7A5B",
        color_names=False,
        width="chat",
        source="Synthetic 3-class model benchmark data (Oratorio 4, Ballad 4, Limerick 4).",
    )
    return _save_and_verify(exp, "07_three_class_pareto_square", out_dir)


def _stanza_labs_launch_card(style: str, accent: str) -> mint.SummaryCard:
    """Shared fictional Stanza Labs 3-class launch card (Oratorio 4, Ballad 4, Limerick 4)."""
    metrics = [
        {
            "label": "Oratorio 4 · LabNotebook-99",
            "value": "91.4%",
            "delta": "+11.6 pts vs Ballad 4",
            "good": True,
            "note": "$5/$25 per 1M · 1M ctx",
        },
        {
            "label": "Ballad 4 · BenchPress 4.0",
            "value": "76.4%",
            "delta": "3.3× cheaper than Oratorio",
            "good": True,
            "note": "$1.50/$7.50 per 1M",
        },
        {
            "label": "Limerick 4 · Throughput",
            "value": "340 tok/s",
            "delta": "0.11 s TTFT · 5× faster",
            "good": True,
            "note": "$0.25/$1.25 per 1M",
        },
        {
            "label": "ScrollKeeper 1M",
            "value": "94.8%",
            "delta": "Oratorio 4 · 1M retrieval",
            "good": True,
            "note": "Stanza Labs synthetic eval",
        },
    ]
    benchmarks = {
        "ScrollKeeper 1M": {"Oratorio 4": 94.8, "Ballad 4": 88.2, "Limerick 4": 74.5},
        "LabNotebook-99": {"Oratorio 4": 91.4, "Ballad 4": 79.8, "Limerick 4": 59.1},
        "ProofWeave": {"Oratorio 4": 88.6, "Ballad 4": 75.2, "Limerick 4": 54.0},
        "BenchPress 4.0": {"Oratorio 4": 86.2, "Ballad 4": 76.4, "Limerick 4": 58.4},
        "PixelMaze v3": {"Oratorio 4": 83.5, "Ballad 4": 77.1, "Limerick 4": 63.8},
    }
    return mint.card(
        "Stanza Labs Verse 4: Oratorio 4 reaches 91.4% on LabNotebook-99 while Limerick 4 hits 340 tok/s",
        metrics,
        panel=mint.compare(
            benchmarks,
            highlight="Oratorio 4",
            baseline="Limerick 4",
            title="Stanza Labs Verse 4 synthetic benchmark suite",
            label="Score",
            unit="%",
        ),
        subtitle="Fictional release · Oratorio 4 (flagship), Ballad 4 (workhorse), Limerick 4 (compact)",
        source="Fictional Stanza Labs release card — all company, model, and benchmark names are invented.",
        style=style,
        accent=accent,
        width="slide",
    )


def _save_card(card: mint.SummaryCard, stem: str, out_dir: Path) -> dict[str, Any]:
    """Assert card ship gate & save PNG + spec."""
    summary = card.summary()
    issues = list(summary.get("issues") or ())
    blocking = [i for i in issues if i.get("blocks_ship")]
    assert summary["ship"] is True, f"{stem}: ship=False; blocking={blocking}; all={issues}"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    spec_path = out_dir / f"{stem}.spec.json"
    card.save(png_path)
    if hasattr(card, "to_spec"):
        spec_path.write_text(json.dumps(card.to_spec(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plt.close(card.fig)
    return {"png": png_path.name, "ship": summary["ship"], "issues": issues}


def build_08_stanza_labs_launch_card_light(out_dir: Path) -> dict[str, Any]:
    """Light warm-paper fictional Stanza Labs launch card (Oratorio 4, Ballad 4, Limerick 4)."""
    return _save_card(_stanza_labs_launch_card("paper", "#4E7A5B"), "08_stanza_labs_launch_card_light", out_dir)


def build_09_stanza_labs_launch_card_dark(out_dir: Path) -> dict[str, Any]:
    """Dark obsidian fictional Stanza Labs launch card (Oratorio 4, Ballad 4, Limerick 4)."""
    return _save_card(_stanza_labs_launch_card("obsidian", "#34D399"), "09_stanza_labs_launch_card_dark", out_dir)


def _stanza_vs_openish_scorecard(
    style: str,
    accent: str,
    row_best_fill: tuple[str, str],
    grid: str = "box",
) -> mint.Explanation:
    """Shared fictional Stanza Labs vs Openish AI editorial scorecard (light & dark)."""
    rows = [
        {
            " ": "Scientific\nResearch",
            "Benchmark": "LabNotebook-99",
            "_Metric": "Autonomous lab runs",
            "Oratorio 4": "91.4%",
            "Ballad 4": "79.8%",
            "Limerick 4": "59.1%",
            "o9-pro-max-preview": "84.2%",
            "OmniChat-7o-mini": "66.5%",
        },
        {
            " ": "Scientific\nResearch",
            "Benchmark": "BeakerSim v2",
            "_Metric": "Simulation fidelity",
            "Oratorio 4": "88.0%",
            "Ballad 4": "81.4%",
            "Limerick 4": "63.2%",
            "o9-pro-max-preview": "85.7%",
            "OmniChat-7o-mini": "70.1%",
        },
        {
            " ": "Agentic\nCoding",
            "Benchmark": "BenchPress 4.0",
            "_Metric": "Sandboxed CLI tasks",
            "Oratorio 4": "86.2%",
            "Ballad 4": "76.4%",
            "Limerick 4": "58.4%",
            "o9-pro-max-preview": "83.9%",
            "OmniChat-7o-mini": "64.0%",
        },
        {
            " ": "Agentic\nCoding",
            "Benchmark": "MergeConflict-Hard",
            "_Metric": "Multi-repo fixes",
            "Oratorio 4": "72.8%",
            "Ballad 4": "64.5%",
            "Limerick 4": "48.2%",
            "o9-pro-max-preview": "74.1%",
            "OmniChat-7o-mini": "55.3%",
        },
        {
            " ": "Math &\nLogic",
            "Benchmark": "ProofWeave",
            "_Metric": "Formal theorems",
            "Oratorio 4": "88.6%",
            "Ballad 4": "75.2%",
            "Limerick 4": "54.0%",
            "o9-pro-max-preview": "90.3%",
            "OmniChat-7o-mini": "68.4%",
        },
        {
            " ": "Math &\nLogic",
            "Benchmark": "RiddleVault 3",
            "_Metric": "Multi-step puzzles",
            "Oratorio 4": "84.5%",
            "Ballad 4": "77.0%",
            "Limerick 4": "61.3%",
            "o9-pro-max-preview": "81.8%",
            "OmniChat-7o-mini": "65.9%",
        },
        {
            " ": "Multimodal &\nContext",
            "Benchmark": "PixelMaze v3",
            "_Metric": "Diagram reasoning",
            "Oratorio 4": "83.5%",
            "Ballad 4": "77.1%",
            "Limerick 4": "63.8%",
            "o9-pro-max-preview": "79.4%",
            "OmniChat-7o-mini": "69.2%",
        },
        {
            " ": "Multimodal &\nContext",
            "Benchmark": "ScrollKeeper 1M",
            "_Metric": "1M-token needle F1",
            "Oratorio 4": "94.8%",
            "Ballad 4": "88.2%",
            "Limerick 4": "74.5%",
            "o9-pro-max-preview": "82.1%",
            "OmniChat-7o-mini": "—",
        },
        {
            " ": "Speed &\nEconomics",
            "Benchmark": "Throughput",
            "_Metric": "Output tok/s (higher)",
            "Oratorio 4": "68",
            "Ballad 4": "145",
            "Limerick 4": "340",
            "o9-pro-max-preview": "42",
            "OmniChat-7o-mini": "260",
        },
        {
            " ": "Speed &\nEconomics",
            "Benchmark": "First-token latency",
            "_Metric": "Median s (lower)",
            "Oratorio 4": "0.62 s",
            "Ballad 4": "0.28 s",
            "Limerick 4": "0.11 s",
            "o9-pro-max-preview": "1.45 s",
            "OmniChat-7o-mini": "0.19 s",
        },
        {
            " ": "Speed &\nEconomics",
            "Benchmark": "Output price",
            "_Metric": "$/1M tokens (lower)",
            "Oratorio 4": "$25.00",
            "Ballad 4": "$7.50",
            "Limerick 4": "$1.25",
            "o9-pro-max-preview": "$40.00",
            "OmniChat-7o-mini": "$2.40",
        },
    ]
    model_cols = [
        "Oratorio 4",
        "Ballad 4",
        "Limerick 4",
        "o9-pro-max-preview",
        "OmniChat-7o-mini",
    ]
    panel = mint.table(
        rows,
        group_by=" ",
        sublabel_col="_Metric",
        highlight_col="Oratorio 4",
        highlight_col_color=accent,
        row_best={
            "LabNotebook-99": "max",
            "BeakerSim v2": "max",
            "BenchPress 4.0": "max",
            "MergeConflict-Hard": "max",
            "ProofWeave": "max",
            "RiddleVault 3": "max",
            "PixelMaze v3": "max",
            "ScrollKeeper 1M": "max",
            "Throughput": "max",
            "First-token latency": "min",
            "Output price": "min",
        },
        row_best_cols=model_cols,
        row_best_fill=row_best_fill,
        grid=grid,
    )
    return mint.explain(
        "Stanza Labs Verse 4 vs. Openish AI — Oratorio 4 wins 6 of 8 capability evals; Limerick 4 sweeps speed & cost",
        panel,
        subtitle="Fictional release scorecard · Stanza Labs (Oratorio 4, Ballad 4, Limerick 4) vs. Openish AI (o9-pro-max-preview, OmniChat-7o-mini)",
        style=style,
        accent=accent,
        color_names=False,
        density="compact",
        width="slide",
        source="Fictional Stanza Labs vs. Openish AI scorecard — all company, model, and benchmark names are invented. Bold cells mark each row's top performer.",
    )


def build_10_stanza_vs_openish_scorecard_light(out_dir: Path) -> dict[str, Any]:
    """Light warm-paper fictional Stanza Labs vs Openish AI scorecard (bold winners per row)."""
    exp = _stanza_vs_openish_scorecard(
        style="paper",
        accent="#4E7A5B",
        row_best_fill=("#CFE3D4", "#E6E4DC"),
        grid="booktabs",
    )
    return _save_and_verify(exp, "10_stanza_vs_openish_scorecard_light", out_dir)


def build_11_stanza_vs_openish_scorecard_dark(out_dir: Path) -> dict[str, Any]:
    """Dark obsidian fictional Stanza Labs vs Openish AI scorecard (bold winners per row)."""
    exp = _stanza_vs_openish_scorecard(
        style="obsidian",
        accent="#34D399",
        row_best_fill=("#173B2E", "#1F2B28"),
        grid="booktabs",
    )
    return _save_and_verify(exp, "11_stanza_vs_openish_scorecard_dark", out_dir)


def main() -> int:
    builders = (
        build_01_gemini4_neon_eval_table,
        build_02_tbench_science_effort_curve,
        build_03_claude_fable_5_1_scorecard,
        build_04_matbench_mlip_launch_table,
        build_05_three_class_pareto_frontier,
        build_06_three_class_editorial_scorecard,
        build_07_three_class_pareto_square,
        build_08_stanza_labs_launch_card_light,
        build_09_stanza_labs_launch_card_dark,
        build_10_stanza_vs_openish_scorecard_light,
        build_11_stanza_vs_openish_scorecard_dark,
    )
    for fn in builders:
        res = fn(OUT_DIR)
        print(f"{res['png']}: ship={res['ship']} | issues={len(res['issues'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
