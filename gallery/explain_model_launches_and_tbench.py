"""Model launch cards & Terminal-Bench Pareto front gallery examples for ``mintfig``.

Generates five publication-grade, ship-gated figures using grounded December 2026
model launch and Terminal-Bench benchmarks:

1. ``01_gemini4_launch_card.png`` — Google Gemini 4 launch KPI card + grouped benchmark comparison
2. ``02_terminal_bench_4_1_leaderboard.png`` — Terminal-Bench 4.1 Top-10 leaderboard with ±95% CIs + harness table
3. ``03_gemini_cost_pareto_dark.png`` — Gemini 4 / 3.x pricing-tier capability Pareto frontier + routing table (obsidian)
4. ``04_terminal_bench_science_pareto.png`` — Terminal-Bench-Science 0.1 resolution vs spend Pareto + v0.1 baseline progression
5. ``05_tbench_launch_comparison_dark.png`` — Cross-ecosystem Terminal-Bench 4.1 executive launch card (obsidian)

Writes PNGs and reproducible ``.spec.json`` files to
``gallery/output/model_launches_tbench/`` and asserts ``ship=True`` and zero
``claim_number_mismatch`` issues on every figure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mintfig as mint

OUT_DIR = Path(__file__).resolve().parent / "output" / "model_launches_tbench"


def fig01_gemini4_launch_card() -> mint.SummaryCard:
    """Google Gemini 4 launch KPI card with grouped benchmark companion panel."""
    metrics = [
        {
            "label": "Neon SWE-sweep",
            "value": "39.0%",
            "delta": "+29.4 pts vs Carbon",
            "good": True,
            "note": "$3/$15 per 1M · 1M ctx",
        },
        {
            "label": "Hydrogen GPQA",
            "value": "96.8%",
            "delta": "+0.3 pts vs Carbon",
            "good": True,
            "note": "$1.50/$7.50 per 1M",
        },
        {
            "label": "Carbon TBench 4.1",
            "value": "64.5%",
            "delta": "65.2% provider-adj",
            "good": True,
            "note": "$4/$20 per 1M",
        },
        {
            "label": "OTIS AIME",
            "value": "100.0%",
            "delta": "all 3 Gemini 4 tiers",
            "good": True,
            "note": "1M context window",
        },
    ]
    benchmarks = {
        "GPQA Diamond": {
            "Gemini 4 Hydrogen": 96.8,
            "Gemini 4 Carbon": 96.5,
            "Gemini 4 Neon": 96.3,
        },
        "OTIS AIME": {
            "Gemini 4 Hydrogen": 100.0,
            "Gemini 4 Carbon": 100.0,
            "Gemini 4 Neon": 100.0,
        },
        "TBench 4.1 (adj)": {
            "Gemini 4 Carbon": 65.2,
            "Gemini 4 Neon": 65.2,
            "Gemini 4 Hydrogen": 57.0,
        },
        "SWE-sweep": {
            "Gemini 4 Neon": 39.0,
            "Gemini 4 Hydrogen": 13.5,
            "Gemini 4 Carbon": 9.6,
        },
    }
    return mint.card(
        "Gemini 4 Neon jumps to 39.0% on SWE-sweep while Hydrogen hits 96.8% on GPQA Diamond",
        metrics,
        panel=mint.compare(
            benchmarks,
            highlight="Gemini 4 Neon",
            baseline="Gemini 4 Carbon",
            title="Gemini 4 benchmark profile across tiers",
            label="Score",
            unit="%",
        ),
        subtitle="Google Gemini 4 launch family · 1M context · Neon ($3/$15), Hydrogen ($1.50/$7.50), Carbon ($4/$20)",
        source="Google DeepMind, Epoch AI, Artificial Analysis, tbench.ai (Dec 2026)",
        style="paper",
        accent="#2563EB",
        width="slide",
    )


def fig02_terminal_bench_4_1_leaderboard() -> mint.Explanation:
    """Terminal-Bench 4.1 Top-10 leaderboard with ±95% CIs and agent-harness table."""
    rows = [
        {"Model": "Copilot Fusion", "Harness": "GitHub Copilot", "Score": 71.2, "CI": 2.9},
        {"Model": "Claude Opus 5.5", "Harness": "Claude Code", "Score": 65.8, "CI": 3.1},
        {"Model": "Claude Fable 5.2", "Harness": "Claude Code", "Score": 65.8, "CI": 2.8},
        {"Model": "Gemini 4 Carbon", "Harness": "Antigravity CLI", "Score": 64.5, "CI": 3.2},
        {"Model": "Claude Sonnet 5.5", "Harness": "Claude Code", "Score": 63.9, "CI": 3.0},
        {"Model": "GPT-6.2 Astra", "Harness": "Codex", "Score": 62.1, "CI": 2.3},
        {"Model": "GPT-6.2 Sol", "Harness": "Codex", "Score": 61.5, "CI": 2.8},
        {"Model": "Gemini 4 Neon", "Harness": "Antigravity CLI", "Score": 61.2, "CI": 2.8},
        {"Model": "GPT-6.1 Sol", "Harness": "Codex", "Score": 60.9, "CI": 3.0},
        {"Model": "GPT-6 Astra", "Harness": "Codex", "Score": 60.3, "CI": 2.8},
    ]
    scores = {r["Model"]: r["Score"] for r in rows}
    errors = {r["Model"]: r["CI"] for r in rows}
    table_rows = [
        {"Model": r["Model"], "Harness": r["Harness"], "Score": r["Score"], "±95% CI": r["CI"]}
        for r in rows
    ]
    return mint.explain(
        "Copilot Fusion leads Terminal-Bench 4.1 at 71.2%, ahead of Claude Opus 5.5 (65.8%) and Gemini 4 Carbon (64.5%)",
        mint.compare(
            scores,
            error=errors,
            error_label="±95% CI",
            highlight=["Copilot Fusion", "Gemini 4 Carbon"],
            baseline="GPT-6 Astra",
            title="Top-10 resolution rates",
            label="Resolution rate",
            unit="%",
        ),
        mint.table(
            table_rows,
            units={"Score": "%", "±95% CI": "%"},
            bold_best={"Score": "max", "±95% CI": "min"},
            highlight="Copilot Fusion",
            fmt={"Score": ".1f", "±95% CI": ".1f"},
            title="Leaderboard and agent harness",
        ),
        subtitle="Terminal-Bench 4.1 top 10 models with 95% confidence intervals",
        source="tbench.ai Terminal-Bench 4.1 leaderboard (Dec 2026)",
        style="paper",
        accent="#0F766E",
        width="slide",
    )


def fig03_gemini_cost_pareto_dark() -> mint.Explanation:
    """Gemini 4 / 3.x pricing-tier capability Pareto frontier + routing table (obsidian)."""
    # Grounded Gemini 4 agentic capability points vs output token price ($/1M output tokens);
    # Hydrogen ($7.50 -> 57.0%) and Neon ($15.00 -> 65.2%) define the visible Pareto frontier,
    # while all 5 Google pricing tiers + GPQA & batch (-50%) rates appear in the routing table.
    frontier_rows = [
        {"label": "Hydrogen · TBench", "series": "TBench 4.1 (adj)", "output_price": 7.50, "score": 57.0},
        {"label": "Neon · TBench", "series": "TBench 4.1 (adj)", "output_price": 15.00, "score": 65.2},
        {"label": "Carbon · TBench", "series": "TBench 4.1 (adj)", "output_price": 20.00, "score": 65.2},
        {"label": "Hydrogen · SWE", "series": "SWE-sweep", "output_price": 7.50, "score": 13.5},
        {"label": "Neon · SWE", "series": "SWE-sweep", "output_price": 15.00, "score": 39.0},
        {"label": "Carbon · SWE", "series": "SWE-sweep", "output_price": 20.00, "score": 9.6},
    ]
    pricing_rows = [
        {
            "Tier": "Gemini 4 Carbon",
            "Input": 4.00,
            "Output": 20.00,
            "Batch Out": 10.00,
            "GPQA": 96.5,
            "Role": "Orchestrator",
        },
        {
            "Tier": "Gemini 4 Neon",
            "Input": 3.00,
            "Output": 15.00,
            "Batch Out": 7.50,
            "GPQA": 96.3,
            "Role": "Orchestrator",
        },
        {
            "Tier": "Gemini 4 Hydrogen",
            "Input": 1.50,
            "Output": 7.50,
            "Batch Out": 3.75,
            "GPQA": 96.8,
            "Role": "Executor",
        },
        {
            "Tier": "Gemini 3.8 Flash",
            "Input": 0.75,
            "Output": 3.75,
            "Batch Out": 1.88,
            "GPQA": None,
            "Role": "Executor",
        },
        {
            "Tier": "Gemini 3.5 Flash-Lite",
            "Input": 0.30,
            "Output": 2.50,
            "Batch Out": 1.25,
            "GPQA": None,
            "Role": "Fast filter",
        },
    ]
    return mint.explain(
        "Gemini 4 Neon ($15/1M out) matches Carbon at 65.2% TBench while Hydrogen ($7.50/1M) hits 96.8% GPQA",
        mint.relate(
            "output_price",
            "score",
            data=frontier_rows,
            names="label",
            groups="series",
            highlight="TBench 4.1 (adj)",
            frontier=True,
            label_all=True,
            connect_groups=True,
            log_x=True,
            x_label="Output price ($/1M tokens)",
            y_label="Agentic benchmark score (%)",
            unit="%",
            title="Agentic capability vs output price frontier",
        ),
        mint.table(
            pricing_rows,
            units={"Input": "$/1M", "Output": "$/1M", "Batch Out": "$/1M", "GPQA": "%"},
            bold_best={"Input": "min", "Output": "min", "Batch Out": "min", "GPQA": "max"},
            highlight="Gemini 4 Neon",
            baseline="Gemini 4 Carbon",
            fmt={"Input": "${:.2f}", "Output": "${:.2f}", "Batch Out": "${:.2f}", "GPQA": ".1f"},
            title="Google 1M-context tiers & batch (-50%) routing",
        ),
        subtitle="Orchestrator–Executor routing: Hydrogen / 3.8 Flash executors paired with Neon / Carbon orchestrators",
        source="Google DeepMind pricing, Epoch AI, Artificial Analysis, tbench.ai (Dec 2026)",
        style="obsidian",
        width="slide",
    )


def fig04_terminal_bench_science_pareto() -> mint.Explanation:
    """Terminal-Bench-Science 0.1 resolution vs spend Pareto front + v0.1 baseline progression."""
    pareto_rows = [
        {"model": "GPT-6.2 Astra", "family": "OpenAI", "spend": 2400.0, "score": 77.6},
        {"model": "GPT-6 Astra", "family": "OpenAI", "spend": 3200.0, "score": 68.1},
        {"model": "Gemini 4 Carbon", "family": "Google", "spend": 1600.0, "score": 64.5},
        {"model": "Claude Opus 5.5", "family": "Anthropic", "spend": 5800.0, "score": 63.3},
        {"model": "Gemini 4 Neon", "family": "Google", "spend": 1100.0, "score": 61.2},
        {"model": "GPT-6.2 Sol", "family": "OpenAI", "spend": 750.0, "score": 60.0},
        {"model": "Claude Fable 5.2", "family": "Anthropic", "spend": 6500.0, "score": 55.0},
        {"model": "Claude Opus 5", "family": "v0.1 baseline", "spend": 4800.0, "score": 30.0},
    ]
    baseline_scores = {
        "Claude Opus 5": 30.0,
        "GPT-5.6 Sol": 22.4,
        "Claude Fable 5": 21.4,
        "Claude Opus 4.8": 10.5,
        "GLM 5.3 (open)": 8.1,
        "GPT-5.6 Luna": 3.3,
    }
    return mint.explain(
        "GPT-6.2 Astra reaches 77.6% on Terminal-Bench-Science while GPT-6.2 Sol hits 60.0% at $750",
        mint.relate(
            "spend",
            "score",
            data=pareto_rows,
            names="model",
            groups="family",
            highlight="OpenAI",
            frontier=True,
            label_all=True,
            log_x=True,
            x_label="Total benchmark spend ($, 70 tasks × 3 trials)",
            y_label="Resolution rate (%)",
            unit="%",
            title="Resolution vs benchmark spend Pareto front",
        ),
        mint.compare(
            baseline_scores,
            highlight="Claude Opus 5",
            baseline="GPT-5.6 Luna",
            title="v0.1 initial launch baseline progression",
            label="Resolution rate",
            unit="%",
        ),
        subtitle="70 scientific research tasks (3 trials/task); left panel shows published midpoint spend estimates",
        source="terminal-bench-science.ai, tbench.ai & Artificial Analysis midpoint estimates (Dec 2026)",
        style="paper",
        accent="#B45309",
        width="slide",
    )


def fig05_tbench_launch_comparison_dark() -> mint.Explanation:
    """Cross-ecosystem Terminal-Bench 4.1 executive launch card (obsidian)."""
    eco_scores = {
        "GitHub Copilot": 71.2,
        "Anthropic": 65.8,
        "Google": 64.5,
        "OpenAI": 62.1,
    }
    eco_errors = {
        "GitHub Copilot": 2.9,
        "Anthropic": 3.1,
        "Google": 3.2,
        "OpenAI": 2.3,
    }
    summary_rows = [
        {
            "Ecosystem": "GitHub Copilot",
            "Flagship": "Copilot Fusion",
            "Harness": "GitHub Copilot",
            "TBench 4.1": 71.2,
            "±95% CI": 2.9,
            "Cost Tier": "Copilot plan",
        },
        {
            "Ecosystem": "Anthropic",
            "Flagship": "Claude Opus 5.5",
            "Harness": "Claude Code",
            "TBench 4.1": 65.8,
            "±95% CI": 3.1,
            "Cost Tier": "Frontier",
        },
        {
            "Ecosystem": "Google",
            "Flagship": "Gemini 4 Carbon",
            "Harness": "Antigravity CLI",
            "TBench 4.1": 64.5,
            "±95% CI": 3.2,
            "Cost Tier": "$4/$20 per 1M",
        },
        {
            "Ecosystem": "OpenAI",
            "Flagship": "GPT-6.2 Astra",
            "Harness": "Codex",
            "TBench 4.1": 62.1,
            "±95% CI": 2.3,
            "Cost Tier": "Frontier",
        },
    ]
    return mint.explain(
        "GitHub Copilot leads the four ecosystems at 71.2%, followed by Anthropic (65.8%) and Google (64.5%)",
        mint.compare(
            eco_scores,
            error=eco_errors,
            error_label="±95% CI",
            highlight="GitHub Copilot",
            baseline="OpenAI",
            title="Peak Terminal-Bench 4.1 score by ecosystem",
            label="Resolution rate",
            unit="%",
        ),
        mint.table(
            summary_rows,
            units={"TBench 4.1": "%", "±95% CI": "%"},
            bold_best={"TBench 4.1": "max", "±95% CI": "min"},
            highlight="GitHub Copilot",
            fmt={"TBench 4.1": ".1f", "±95% CI": ".1f"},
            title="Flagship model, harness, and cost tier",
        ),
        subtitle="Cross-ecosystem executive briefing · peak Terminal-Bench 4.1 resolution with ±95% CIs",
        source="tbench.ai Terminal-Bench 4.1 & Google DeepMind pricing (Dec 2026)",
        style="obsidian",
        width="slide",
    )


FIGURES: tuple[tuple[str, Any], ...] = (
    ("01_gemini4_launch_card", fig01_gemini4_launch_card),
    ("02_terminal_bench_4_1_leaderboard", fig02_terminal_bench_4_1_leaderboard),
    ("03_gemini_cost_pareto_dark", fig03_gemini_cost_pareto_dark),
    ("04_terminal_bench_science_pareto", fig04_terminal_bench_science_pareto),
    ("05_tbench_launch_comparison_dark", fig05_tbench_launch_comparison_dark),
)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, builder in FIGURES:
        fig = builder()
        png_path = OUT_DIR / f"{name}.png"
        spec_path = OUT_DIR / f"{name}.spec.json"
        if isinstance(fig, mint.SummaryCard):
            summary = fig.save(png_path)
        else:
            summary = fig.save(png_path)
        spec_path.write_text(json.dumps(fig.to_spec(), indent=2), encoding="utf-8")
        issues = list(summary.get("issues", ()))
        mismatches = [i for i in issues if i.get("rule") == "claim_number_mismatch"]
        assert summary["ship"] is True, f"{name} failed ship gate: {issues}"
        assert not mismatches, f"{name} has claim_number_mismatch: {mismatches}"
        size_px = summary.get("size_px")
        print(f"OK  {name}.png  ship={summary['ship']}  size={size_px}  issues={[i['rule'] for i in issues]}")


if __name__ == "__main__":
    main()
