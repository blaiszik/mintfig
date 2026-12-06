"""Tests for AI engineering ingestors, paired McNemar diffing, and AI-benchmark audit rules."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig.cli import main as cli_main
from mintfig.diff import DiffResult, diff, diff_runs, mcnemar_exact_pvalue, paired_eval_diff
from mintfig.ingest import (
    SUPPORTED_TOOL_FORMATS,
    detect_tool_format,
    load_tool_output,
    wilson_ci,
)


@pytest.fixture(autouse=True)
def _clean_mpl():
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.use("Agg")
        yield
    plt.close("all")


def _rules(report: dict) -> set[str]:
    return {i["rule"] for i in report["issues"]}


# --------------------------------------------------------------------------- #
# Realistic upstream AI engineering payloads
# --------------------------------------------------------------------------- #


def _make_inspect_ai_log(
    outcomes: dict[str, str],
    *,
    task: str = "swe_bench_verified",
    model: str = "anthropic/claude-3-7-sonnet",
    scorer: str = "match",
) -> dict:
    n = len(outcomes)
    passed = sum(1 for v in outcomes.values() if v == "C")
    acc = passed / n if n else 0.0
    return {
        "version": 2,
        "status": "success",
        "eval": {
            "run_id": f"run-{model.split('/')[-1]}",
            "task": task,
            "model": model,
            "dataset": {"name": task, "samples": n},
        },
        "results": {
            "total_samples": n,
            "completed_samples": n,
            "scores": [
                {
                    "name": scorer,
                    "scorer": scorer,
                    "metrics": {
                        "accuracy": {"name": "accuracy", "value": acc, "params": {}},
                    },
                }
            ],
        },
        "samples": [
            {
                "id": sid,
                "epoch": 1,
                "input": f"Solve {sid}",
                "target": "PASS",
                "scores": {scorer: {"value": val, "answer": val}},
                "metadata": {"repo": "django/django" if idx % 2 == 0 else "sympy/sympy"},
            }
            for idx, (sid, val) in enumerate(outcomes.items())
        ],
    }


LM_EVAL_RESULTS = {
    "results": {
        "mmlu": {
            "alias": "mmlu",
            "acc,none": 0.742,
            "acc_stderr,none": 0.0037,
        },
        "gsm8k": {
            "alias": "gsm8k",
            "exact_match,strict-match": 0.812,
            "exact_match_stderr,strict-match": 0.0108,
            "exact_match,flexible-extract": 0.835,
            "exact_match_stderr,flexible-extract": 0.0102,
        },
        "arc_challenge": {
            "alias": "arc_challenge",
            "acc_norm,none": 0.684,
            "acc_norm_stderr,none": 0.0136,
        },
        "hellaswag": {
            "alias": "hellaswag",
            "acc,none": 0.791,
            "acc_stderr,none": 0.0041,
        },
    },
    "n-samples": {
        "mmlu": {"original": 14042, "effective": 14042},
        "gsm8k": {"original": 1319, "effective": 1319},
        "arc_challenge": {"original": 1172, "effective": 1172},
        "hellaswag": {"original": 10042, "effective": 10042},
    },
    "config": {
        "model": "hf",
        "model_args": "pretrained=meta-llama/Llama-3.1-8B-Instruct",
    },
}

VLLM_SINGLE = {
    "date": "20260501-142000",
    "backend": "vllm",
    "model_id": "meta-llama/Llama-3.3-70B-Instruct",
    "num_prompts": 500,
    "request_rate": 8.0,
    "max_concurrency": 64,
    "duration": 62.5,
    "completed": 500,
    "request_throughput": 8.0,
    "output_throughput": 2140.5,
    "total_token_throughput": 6420.0,
    "mean_ttft_ms": 48.2,
    "median_ttft_ms": 41.5,
    "p99_ttft_ms": 124.8,
    "mean_tpot_ms": 14.3,
    "median_tpot_ms": 13.9,
    "p99_tpot_ms": 22.6,
}

VLLM_SWEEP = [
    {
        "backend": "vllm",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "max_concurrency": 8,
        "request_throughput": 2.4,
        "output_throughput": 620.0,
        "mean_ttft_ms": 24.5,
        "p99_ttft_ms": 42.0,
        "mean_tpot_ms": 11.2,
        "p99_tpot_ms": 14.1,
    },
    {
        "backend": "vllm",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "max_concurrency": 32,
        "request_throughput": 6.8,
        "output_throughput": 1740.0,
        "mean_ttft_ms": 41.0,
        "p99_ttft_ms": 88.5,
        "mean_tpot_ms": 13.8,
        "p99_tpot_ms": 19.2,
    },
    {
        "backend": "vllm",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "max_concurrency": 64,
        "request_throughput": 9.5,
        "output_throughput": 2410.0,
        "mean_ttft_ms": 68.0,
        "p99_ttft_ms": 165.0,
        "mean_tpot_ms": 18.4,
        "p99_tpot_ms": 29.8,
    },
    {
        "backend": "vllm",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "max_concurrency": 128,
        "request_throughput": 10.1,
        "output_throughput": 2580.0,
        "mean_ttft_ms": 145.0,
        "p99_ttft_ms": 410.0,
        "mean_tpot_ms": 31.5,
        "p99_tpot_ms": 54.0,
    },
]

HF_TRAINER_STATE = {
    "best_metric": 1.18,
    "epoch": 3.0,
    "global_step": 600,
    "max_steps": 600,
    "num_train_epochs": 3,
    "log_history": [
        {"loss": 2.48, "grad_norm": 1.35, "learning_rate": 5.0e-5, "epoch": 0.5, "step": 100},
        {"eval_loss": 2.15, "eval_runtime": 14.2, "epoch": 0.5, "step": 100},
        {"loss": 1.92, "grad_norm": 1.05, "learning_rate": 4.2e-5, "epoch": 1.0, "step": 200},
        {"eval_loss": 1.76, "eval_runtime": 14.0, "epoch": 1.0, "step": 200},
        {"loss": 1.54, "grad_norm": 0.88, "learning_rate": 3.0e-5, "epoch": 1.5, "step": 300},
        {"eval_loss": 1.48, "eval_runtime": 13.9, "epoch": 1.5, "step": 300},
        {"loss": 1.31, "grad_norm": 0.72, "learning_rate": 1.8e-5, "epoch": 2.0, "step": 400},
        {"eval_loss": 1.29, "eval_runtime": 14.1, "epoch": 2.0, "step": 400},
        {"loss": 1.15, "grad_norm": 0.65, "learning_rate": 0.8e-5, "epoch": 2.5, "step": 500},
        {"eval_loss": 1.21, "eval_runtime": 14.0, "epoch": 2.5, "step": 500},
        {"loss": 1.04, "grad_norm": 0.61, "learning_rate": 0.1e-5, "epoch": 3.0, "step": 600},
        {"eval_loss": 1.18, "eval_runtime": 14.2, "epoch": 3.0, "step": 600},
        {"train_runtime": 842.0, "train_loss": 1.57, "epoch": 3.0, "step": 600},
    ],
}


# --------------------------------------------------------------------------- #
# 1. All 5 new AI engineering ingestors
# --------------------------------------------------------------------------- #


class TestAIEngineeringIngestors:
    def test_supported_formats_include_all_five_ai_formats(self) -> None:
        expected = {"inspect_ai", "lm_eval", "vllm_bench", "hf_trainer", "eval_jsonl"}
        assert expected <= set(SUPPORTED_TOOL_FORMATS)

    def test_inspect_ai_ingest_wilson_ci_and_sample_preservation(self, tmp_path: Path) -> None:
        outcomes = {f"inst_{i:03d}": ("C" if i < 72 else "I") for i in range(100)}
        payload = _make_inspect_ai_log(outcomes)
        p = tmp_path / "inspect_log.json"
        p.write_text(json.dumps(payload), encoding="utf-8")

        assert detect_tool_format(p) == "inspect_ai"
        ds = load_tool_output(p)
        assert ds["format"] == "inspect_ai"
        assert ds["unit"] == "%"
        assert ds["higher_is_better"] is True
        assert ds["error_label"] == "95% Wilson CI"
        assert len(ds["rows"]) == 1
        row = ds["rows"][0]
        assert row["name"] == "swe_bench_verified"
        assert row["accuracy_pct"] == pytest.approx(72.0)
        assert row["n"] == 100
        exp_lo, exp_hi = wilson_ci(72, 100, scale=100.0)
        assert row["lo"] == pytest.approx(exp_lo, abs=1e-3)
        assert row["hi"] == pytest.approx(exp_hi, abs=1e-3)
        assert len(ds["meta"]["samples"]) == 100
        assert ds["meta"]["samples"]["inst_000"] == 1.0
        assert ds["meta"]["samples"]["inst_099"] == 0.0

        info = mint.inspect_data(p)
        assert info["tool_format"] == "inspect_ai"
        assert info["recommendations"][0]["kind"] == "compare"
        fig = mint.explain(
            "SWE-bench Verified resolves 72% of tasks (n=100)",
            mint.auto_panel(p),
            source="Inspect AI",
        )
        assert fig.ship is True

        # Summary-only Inspect AI log (no per-sample list) still computes Wilson CI from n
        summary_only = {
            "eval": {"task": "gpqa_diamond", "model": "openai/o3-mini", "dataset": {"samples": 198}},
            "results": {
                "completed_samples": 198,
                "scores": [
                    {"name": "choice", "metrics": {"accuracy": {"value": 0.77}, "stderr": {"value": 0.03}}}
                ],
            },
        }
        p2 = tmp_path / "inspect_summary.json"
        p2.write_text(json.dumps(summary_only), encoding="utf-8")
        assert detect_tool_format(p2) == "inspect_ai"
        ds2 = load_tool_output(p2)
        assert ds2["rows"][0]["accuracy_pct"] == pytest.approx(77.0)
        assert ds2["rows"][0]["n"] == 198
        assert ds2["rows"][0]["lo"] < 77.0 < ds2["rows"][0]["hi"]

    def test_lm_eval_ingest_95_ci_and_auto_panel(self, tmp_path: Path) -> None:
        p = tmp_path / "results.json"
        p.write_text(json.dumps(LM_EVAL_RESULTS), encoding="utf-8")

        assert detect_tool_format(p) == "lm_eval"
        ds = load_tool_output(p)
        assert ds["format"] == "lm_eval"
        assert ds["unit"] == "%"
        assert ds["higher_is_better"] is True
        assert ds["error_label"] == "95% CI (±1.96 SE)"
        assert ds["meta"]["model"] == "hf"
        assert len(ds["rows"]) == 4

        by_task = {r["task"]: r for r in ds["rows"]}
        assert by_task["mmlu"]["score_pct"] == pytest.approx(74.2)
        assert by_task["mmlu"]["n"] == 14042
        assert by_task["mmlu"]["lo"] == pytest.approx(74.2 - 1.96 * 0.37, abs=1e-3)
        assert by_task["mmlu"]["hi"] == pytest.approx(74.2 + 1.96 * 0.37, abs=1e-3)
        assert by_task["gsm8k"]["score_pct"] == pytest.approx(81.2)
        assert by_task["arc_challenge"]["score_pct"] == pytest.approx(68.4)

        info = mint.inspect_data(p)
        assert info["tool_format"] == "lm_eval"
        assert info["recommendations"][0]["kind"] == "compare"
        fig = mint.explain(
            "Llama-3.1-8B scores highest on GSM8K (81.2%)",
            mint.auto_panel(p),
            source="lm-evaluation-harness",
        )
        assert fig.ship is True

    def test_vllm_bench_single_and_sweep_pareto(self, tmp_path: Path) -> None:
        p_single = tmp_path / "vllm_single.json"
        p_single.write_text(json.dumps(VLLM_SINGLE), encoding="utf-8")
        assert detect_tool_format(p_single) == "vllm_bench"
        ds_s = load_tool_output(p_single)
        assert ds_s["format"] == "vllm_bench"
        assert ds_s["recommended_kind"] == "compare"
        assert ds_s["unit"] == "ms"
        assert ds_s["meta"]["output_throughput"] == pytest.approx(2140.5)
        assert any(r["metric"] == "TTFT p99" and r["ms"] == pytest.approx(124.8) for r in ds_s["rows"])

        fig_s = mint.explain(
            "p99 TTFT reaches 124.8 ms at 64 concurrent requests",
            mint.auto_panel(p_single),
            source="vLLM benchmark_serving",
        )
        assert fig_s.ship is True

        p_sweep = tmp_path / "vllm_sweep.json"
        p_sweep.write_text(json.dumps(VLLM_SWEEP), encoding="utf-8")
        assert detect_tool_format(p_sweep) == "vllm_bench"
        ds_w = load_tool_output(p_sweep)
        assert ds_w["format"] == "vllm_bench"
        assert ds_w["meta"]["is_sweep"] is True
        assert ds_w["recommended_kind"] == "relate"
        assert ds_w["recommended_params"]["frontier"] is True
        assert len(ds_w["rows"]) == 4

        info_w = mint.inspect_data(p_sweep)
        assert info_w["tool_format"] == "vllm_bench"
        assert info_w["recommendations"][0]["kind"] == "relate"
        fig_w = mint.explain(
            "Throughput rises 4x from c=8 to c=64 before TTFT spikes",
            mint.auto_panel(p_sweep),
            source="vLLM sweep",
        )
        assert fig_w.ship is True

    def test_hf_trainer_state_trend_ingest(self, tmp_path: Path) -> None:
        p = tmp_path / "trainer_state.json"
        p.write_text(json.dumps(HF_TRAINER_STATE), encoding="utf-8")

        assert detect_tool_format(p) == "hf_trainer"
        ds = load_tool_output(p)
        assert ds["format"] == "hf_trainer"
        assert ds["recommended_kind"] == "trend"
        assert ds["recommended_params"] == {"x": "step", "series": "split", "y": "loss"}
        assert ds["meta"]["train_points"] == 6
        assert ds["meta"]["eval_points"] == 6
        assert ds["meta"]["has_eval_loss"] is True
        assert ds["meta"]["has_learning_rate"] is True
        assert ds["meta"]["has_grad_norm"] is True
        # Final train_runtime summary row is excluded from loss curve points
        assert len(ds["rows"]) == 12

        info = mint.inspect_data(p)
        assert info["tool_format"] == "hf_trainer"
        assert info["recommendations"][0]["kind"] == "trend"
        fig = mint.explain(
            "Eval loss drops from 2.15 to 1.18 over 600 steps",
            mint.auto_panel(p),
            source="HuggingFace Trainer",
        )
        assert fig.ship is True

    def test_eval_jsonl_multi_model_and_single_model_wilson_ci(self, tmp_path: Path) -> None:
        records = []
        for i in range(40):
            records.append(
                {
                    "task_id": f"HumanEval/{i}",
                    "model": "Model-A",
                    "passed": i < 34,
                    "cost_usd": 0.08,
                    "latency_s": 2.4,
                }
            )
            records.append(
                {
                    "task_id": f"HumanEval/{i}",
                    "model": "Model-B",
                    "passed": i < 28,
                    "cost_usd": 0.03,
                    "latency_s": 1.1,
                }
            )
            records.append(
                {
                    "task_id": f"HumanEval/{i}",
                    "model": "Model-C",
                    "passed": i < 32,
                    "cost_usd": 0.05,
                    "latency_s": 1.6,
                }
            )
        p = tmp_path / "eval_items.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

        assert detect_tool_format(p) == "eval_jsonl"
        ds = load_tool_output(p)
        assert ds["format"] == "eval_jsonl"
        assert ds["error_label"] == "95% Wilson CI"
        assert len(ds["rows"]) == 3
        by_m = {r["model"]: r for r in ds["rows"]}
        assert by_m["Model-A"]["pass_rate_pct"] == pytest.approx(85.0)
        assert by_m["Model-A"]["n"] == 40
        exp_lo, exp_hi = wilson_ci(34, 40, scale=100.0)
        assert by_m["Model-A"]["lo"] == pytest.approx(exp_lo, abs=1e-3)
        assert by_m["Model-A"]["hi"] == pytest.approx(exp_hi, abs=1e-3)
        assert by_m["Model-A"]["mean_cost_usd"] == pytest.approx(0.08)
        assert by_m["Model-A"]["mean_latency_s"] == pytest.approx(2.4)
        assert "Model-A" in ds["meta"]["items"]
        assert len(ds["meta"]["items"]["Model-A"]) == 40

        kinds = [r["kind"] for r in ds["recommendations"]]
        assert kinds[0] == "compare" and "relate" in kinds and "table" in kinds
        fig = mint.explain(
            "Model-A solves 85% of HumanEval tasks vs 70% for Model-B",
            mint.auto_panel(p),
            source="eval_items.jsonl",
        )
        assert fig.ship is True

        # Single-model JSONL without `model` column -> flat meta["items"]
        single_recs = [{"id": f"q{i}", "resolved": i < 15} for i in range(20)]
        p_single = tmp_path / "single.jsonl"
        p_single.write_text("\n".join(json.dumps(r) for r in single_recs) + "\n", encoding="utf-8")
        ds_single = load_tool_output(p_single)
        assert ds_single["format"] == "eval_jsonl"
        assert ds_single["rows"][0]["pass_rate_pct"] == pytest.approx(75.0)
        assert ds_single["meta"]["items"]["q0"] == 1.0
        assert ds_single["meta"]["items"]["q19"] == 0.0


# --------------------------------------------------------------------------- #
# 2. Paired item-level eval diffing + exact McNemar test
# --------------------------------------------------------------------------- #


class TestPairedMcNemarDiff:
    def test_mcnemar_exact_pvalue_analytical_values(self) -> None:
        assert mcnemar_exact_pvalue(0, 0) == pytest.approx(1.0)
        assert mcnemar_exact_pvalue(5, 5) == pytest.approx(1.0)
        # 2 * (1 / 2^10) = 2 / 1024
        assert mcnemar_exact_pvalue(10, 0) == pytest.approx(2.0 / 1024.0)
        assert mcnemar_exact_pvalue(0, 10) == pytest.approx(2.0 / 1024.0)
        # 2 * (1 + 14 + 91) / 2^14 = 212 / 16384
        assert mcnemar_exact_pvalue(12, 2) == pytest.approx(212.0 / 16384.0)
        assert mcnemar_exact_pvalue(2, 12) == pytest.approx(212.0 / 16384.0)
        # Large discordant count uses log-space path cleanly without overflow
        p_large = mcnemar_exact_pvalue(600, 500)
        assert 0.0 < p_large < 0.005

    def test_paired_eval_diff_flips_and_newcombe_ci(self) -> None:
        # 100 items: 60 both pass, 24 both fail, 14 regressed (pass->fail), 2 improved (fail->pass)
        base = {f"q{i}": (i < 74) for i in range(100)}
        head = {f"q{i}": (i < 60 or 74 <= i < 76) for i in range(100)}
        pd = paired_eval_diff(base, head)
        assert pd["n_paired"] == 100
        assert pd["both_pass"] == 60
        assert pd["both_fail"] == 24
        assert pd["regressed"] == 14
        assert pd["improved"] == 2
        assert pd["base_rate"] == pytest.approx(74.0)
        assert pd["head_rate"] == pytest.approx(62.0)
        assert pd["delta"] == pytest.approx(-12.0)
        # Exact McNemar for (14, 2): 2 * (1 + 16 + 120) / 65536 = 274 / 65536
        assert pd["mcnemar_p"] == pytest.approx(274.0 / 65536.0)
        assert pd["significant"] is True
        assert pd["status"] == "regression"
        assert pd["delta_ci_lo"] < pd["delta"] < pd["delta_ci_hi"] < 0.0
        assert any("McNemar p=" in f for f in pd["facts"])

    def test_diff_runs_inspect_ai_paired_regression_and_shippable_png(self, tmp_path: Path) -> None:
        # n=120 items: base=75.0% (90/120), head=65.0% (78/120)
        # Unpaired Wilson 95% CIs are [66.6, 81.9]% vs [56.1, 72.9]% -> OVERLAP!
        # Paired McNemar sees 12 pass->fail, 0 fail->pass -> exact p = 2 / 4096 = 0.000488!
        base_outcomes = {f"t{i:03d}": ("C" if i < 90 else "I") for i in range(120)}
        head_outcomes = {f"t{i:03d}": ("C" if i < 78 else "I") for i in range(120)}
        b_path = tmp_path / "base_inspect.json"
        h_path = tmp_path / "head_inspect.json"
        b_path.write_text(json.dumps(_make_inspect_ai_log(base_outcomes, model="v1")), encoding="utf-8")
        h_path.write_text(json.dumps(_make_inspect_ai_log(head_outcomes, model="v2")), encoding="utf-8")

        res = diff(b_path, h_path)
        assert isinstance(res, DiffResult)
        assert res["paired"] is not None
        assert res["paired"]["n_paired"] == 120
        assert res["paired"]["both_pass"] == 78
        assert res["paired"]["both_fail"] == 30
        assert res["paired"]["regressed"] == 12
        assert res["paired"]["improved"] == 0
        assert res["paired"]["mcnemar_p"] == pytest.approx(2.0 / 4096.0)
        assert res["paired"]["significant"] is True
        assert len(res.regressions) == 1
        assert res.within_noise == []
        assert any("McNemar p=" in f for f in res["facts"])
        assert any("pass→fail" in f for f in res["facts"])

        # One paired pass/fail eval draws a flip ledger: runs named by model, a one-line
        # subtitle with n and the exact McNemar p, a headline without parentheses.
        assert (res.base_label, res.head_label) == ("v1", "v2")
        assert [p.kind for p in res.explanation.panels.values()] == ["diff.flip_ledger"]
        assert res.explanation.subtitle is not None
        assert "McNemar p = 0.0005" in res.explanation.subtitle
        assert "Same 120 items" in res.explanation.subtitle
        assert res.takeaway == "v2 loses 12 items and gains none against v1, a significant net drop"

        out_png = tmp_path / "paired_diff.png"
        summary = res.explanation.save(out_png)
        assert out_png.exists()
        assert summary["ship"] is True
        assert "paired" in summary
        assert summary["paired"]["regressed"] == 12
        assert summary["paired"]["mcnemar_p"] == pytest.approx(2.0 / 4096.0)

        # JSON dict & CLI outputs expose paired stats and stay within 72 cols for text
        jdict = res.to_json_dict(path=str(out_png))
        assert jdict["paired"]["regressed"] == 12
        assert all(len(line) <= 72 for line in res.text.splitlines())
        assert "McNemar p=" in res.text
        assert "McNemar p" in res.markdown

    def test_diff_runs_eval_jsonl_cli_fail_on_regression_gating(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Case A: Statistically significant regression (15 pass->fail, 1 fail->pass -> p=0.000519)
        base_sig = [{"id": f"s{i}", "model": "v1", "passed": i < 80} for i in range(100)]
        head_sig = [
            {"id": f"s{i}", "model": "v2", "passed": (i < 65 or i == 80)} for i in range(100)
        ]
        b1 = tmp_path / "v1.jsonl"
        h1 = tmp_path / "v2.jsonl"
        b1.write_text("\n".join(json.dumps(r) for r in base_sig) + "\n", encoding="utf-8")
        h1.write_text("\n".join(json.dumps(r) for r in head_sig) + "\n", encoding="utf-8")

        rc = cli_main(["diff", str(b1), str(h1), "--json", "--fail-on-regression", "5"])
        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["paired"]["regressed"] == 15
        assert payload["paired"]["improved"] == 1
        assert payload["paired"]["mcnemar_p"] == pytest.approx(2.0 * (1 + 16) / (1 << 16))
        assert len(payload["regressions"]) == 1

        # Case B: Non-significant noise (6 pass->fail, 4 fail->pass -> p=0.754 >= 0.05)
        # Even with --fail-on-regression 1, must NOT fail CI!
        base_noise = [{"id": f"s{i}", "passed": i < 50} for i in range(100)]
        head_noise = [
            {"id": f"s{i}", "passed": (i < 44 or 50 <= i < 54)} for i in range(100)
        ]
        b2 = tmp_path / "noise_base.jsonl"
        h2 = tmp_path / "noise_head.jsonl"
        b2.write_text("\n".join(json.dumps(r) for r in base_noise) + "\n", encoding="utf-8")
        h2.write_text("\n".join(json.dumps(r) for r in head_noise) + "\n", encoding="utf-8")

        rc2 = cli_main(["diff", str(b2), str(h2), "--json", "--fail-on-regression", "1"])
        assert rc2 == 0
        payload2 = json.loads(capsys.readouterr().out)
        assert payload2["paired"]["regressed"] == 6
        assert payload2["paired"]["improved"] == 4
        assert payload2["paired"]["significant"] is False
        assert payload2["regressions"] == []
        assert len(payload2["within_noise"]) == 1

    def test_diff_runs_in_memory_item_dicts(self) -> None:
        base_dict = {"items": {f"p{i}": (1 if i < 18 else 0) for i in range(30)}}
        head_dict = {"items": {f"p{i}": (1 if i < 28 else 0) for i in range(30)}}
        res = diff_runs(base_dict, head_dict)
        assert res["paired"]["improved"] == 10
        assert res["paired"]["regressed"] == 0
        assert res["paired"]["mcnemar_p"] == pytest.approx(2.0 / 1024.0)
        assert len(res.improvements) == 1
        assert res.explanation.ship is True


# --------------------------------------------------------------------------- #
# 3. AI-benchmark audit rules in figcheck / _eval_audit
# --------------------------------------------------------------------------- #


class TestAIBenchmarkAuditRules:
    def test_eval_missing_uncertainty_triggers_and_respects_negatives(self) -> None:
        # Positive 1: Bar chart comparing 4 models on 0-100% SWE-bench, <5 pp top spread, no CIs, no n=
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(
            ["Claude 3.7", "o3-mini", "DeepSeek-R1", "GPT-4o"],
            [74.2, 72.8, 69.5, 64.0],
        )
        ax.set_title("Claude 3.7 leads SWE-bench Verified at 74.2%", fontsize=14)
        ax.set_ylabel("Resolved (%)", fontsize=11)
        ax.tick_params(labelsize=11)
        fig.tight_layout()
        rep = mint.check(fig, dpi=100)
        assert "eval_missing_uncertainty" in _rules(rep)
        issue = next(i for i in rep["issues"] if i["rule"] == "eval_missing_uncertainty")
        assert issue["severity"] == "warning"
        assert issue["blocks_ship"] is False
        assert rep["ship"] is True

        # Positive 2: Dot chart on 0-1 scale with closely spaced top accuracy values
        fig_dot, ax_dot = plt.subplots(figsize=(7, 3.6))
        models = ["Model A", "Model B", "Model C"]
        ax_dot.scatter([0.84, 0.82, 0.76], [0, 1, 2])
        ax_dot.set_yticks([0, 1, 2], models)
        ax_dot.set_xlabel("MMLU accuracy", fontsize=11)
        ax_dot.set_title("Model A reaches 0.84 accuracy", fontsize=14)
        ax_dot.tick_params(labelsize=11)
        fig_dot.tight_layout()
        rep_dot = mint.check(fig_dot, dpi=100)
        assert "eval_missing_uncertainty" in _rules(rep_dot)

        # Negative 1: Adding error bars suppresses eval_missing_uncertainty
        fig_err, ax_err = plt.subplots(figsize=(7, 3.6))
        ax_err.bar(
            ["Claude 3.7", "o3-mini", "DeepSeek-R1", "GPT-4o"],
            [74.2, 72.8, 69.5, 64.0],
            yerr=[3.8, 3.9, 4.0, 4.2],
        )
        ax_err.set_title("Top SWE-bench Verified models are statistically tied", fontsize=14)
        ax_err.set_ylabel("Resolved (%, 95% Wilson CI)", fontsize=11)
        ax_err.tick_params(labelsize=11)
        fig_err.tight_layout()
        rep_err = mint.check(fig_err, dpi=100)
        assert "eval_missing_uncertainty" not in _rules(rep_err)

        # Negative 2: Reporting n=500 suppresses eval_missing_uncertainty
        fig_n, ax_n = plt.subplots(figsize=(7, 3.6))
        ax_n.bar(["Claude 3.7", "o3-mini", "DeepSeek-R1"], [74.2, 72.8, 69.5])
        ax_n.set_title("SWE-bench Verified scores (n = 500)", fontsize=14)
        ax_n.set_ylabel("Resolved (%)", fontsize=11)
        ax_n.tick_params(labelsize=11)
        fig_n.tight_layout()
        assert "eval_missing_uncertainty" not in _rules(mint.check(fig_n, dpi=100))

        # Negative 3: Spread >= 5 pp does not trigger
        fig_wide, ax_wide = plt.subplots(figsize=(7, 3.6))
        ax_wide.bar(["Claude 3.7", "o3-mini", "GPT-4o"], [82.0, 74.0, 64.0])
        ax_wide.set_title("Claude 3.7 leads by 8 points", fontsize=14)
        ax_wide.set_ylabel("Accuracy (%)", fontsize=11)
        ax_wide.tick_params(labelsize=11)
        fig_wide.tight_layout()
        assert "eval_missing_uncertainty" not in _rules(mint.check(fig_wide, dpi=100))

        # Negative 4: Non-eval generic chart does not auto-trigger, but eval_audit=True runs it
        fig_gen, ax_gen = plt.subplots(figsize=(7, 3.6))
        ax_gen.bar(["Apples", "Oranges", "Bananas"], [74.0, 72.0, 68.0])
        ax_gen.set_title("Fruit inventory sits at 74", fontsize=14)
        ax_gen.set_ylabel("Boxes", fontsize=11)
        ax_gen.tick_params(labelsize=11)
        fig_gen.tight_layout()
        assert "eval_missing_uncertainty" not in _rules(mint.check(fig_gen, dpi=100))
        assert "eval_missing_uncertainty" in _rules(mint.check(fig_gen, dpi=100, eval_audit=True))
        assert "eval_missing_uncertainty" not in _rules(mint.check(fig, dpi=100, eval_audit=False))

    def test_eval_claim_inside_noise_triggers_and_respects_negatives(self) -> None:
        # Positive 1: Claim says Claude 3.7 beats o3-mini when their CIs overlap
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(
            ["Claude 3.7", "o3-mini", "GPT-4o"],
            [74.2, 72.8, 61.0],
            yerr=[3.8, 3.9, 4.2],
        )
        ax.set_title("Claude 3.7 beats o3-mini by 1.4 points", fontsize=14)
        ax.set_ylabel("SWE-bench Resolved (%, 95% CI)", fontsize=11)
        ax.tick_params(labelsize=11)
        fig.tight_layout()
        rep = mint.check(fig, dpi=100)
        assert "eval_claim_inside_noise" in _rules(rep)
        issue = next(i for i in rep["issues"] if i["rule"] == "eval_claim_inside_noise")
        assert issue["severity"] == "warning"
        assert issue["blocks_ship"] is False
        assert "Claude 3.7" in issue["message"] and "o3-mini" in issue["message"]

        # Positive 2: Horizontal bars + superlative lead claim overlapping runner-up
        fig_h, ax_h = plt.subplots(figsize=(7, 3.6))
        ax_h.barh(
            ["Alpha", "Beta", "Gamma"],
            [81.0, 79.5, 65.0],
            xerr=[2.5, 2.5, 3.0],
        )
        ax_h.set_title("Alpha leads the benchmark at 81%", fontsize=14)
        ax_h.set_xlabel("Pass rate (%, 95% CI)", fontsize=11)
        ax_h.tick_params(labelsize=11)
        fig_h.tight_layout()
        rep_h = mint.check(fig_h, dpi=100)
        assert "eval_claim_inside_noise" in _rules(rep_h)

        # Negative 1: Non-overlapping error bars -> clean
        fig_ok, ax_ok = plt.subplots(figsize=(7, 3.6))
        ax_ok.bar(
            ["Claude 3.7", "GPT-4o", "Llama-8B"],
            [74.2, 61.0, 48.0],
            yerr=[2.0, 2.2, 2.5],
        )
        ax_ok.set_title("Claude 3.7 beats GPT-4o by 13.2 points", fontsize=14)
        ax_ok.set_ylabel("SWE-bench Resolved (%, 95% CI)", fontsize=11)
        ax_ok.tick_params(labelsize=11)
        fig_ok.tight_layout()
        assert "eval_claim_inside_noise" not in _rules(mint.check(fig_ok, dpi=100))

        # Negative 2: Honest headline acknowledging overlapping intervals / statistical tie
        rep_honest = mint.check(
            fig,
            "Claude 3.7 and o3-mini are statistically tied within noise",
            dpi=100,
        )
        assert "eval_claim_inside_noise" not in _rules(rep_honest)

    def test_eval_linear_multidecade_cost_triggers_and_respects_negatives(self) -> None:
        # Positive 1: Linear cost x-axis spanning 200x ($0.15 to $30.00)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.scatter([0.15, 0.80, 3.00, 15.0, 30.0], [62, 71, 78, 83, 85])
        ax.set_xlabel("Blended API Cost ($/1M tokens)", fontsize=11)
        ax.set_ylabel("GPQA Diamond (%)", fontsize=11)
        ax.set_title("Quality plateaus above $15/1M tokens", fontsize=14)
        ax.tick_params(labelsize=11)
        fig.tight_layout()
        rep = mint.check(fig, dpi=100)
        assert "eval_linear_multidecade_cost" in _rules(rep)
        issue = next(i for i in rep["issues"] if i["rule"] == "eval_linear_multidecade_cost")
        assert issue["severity"] == "warning"
        assert issue["blocks_ship"] is False
        assert "200" in issue["message"]

        # Positive 2: Linear compute y-axis spanning 10,000x FLOPs
        fig_y, ax_y = plt.subplots(figsize=(7, 3.8))
        ax_y.plot([1, 2, 3, 4], [1e20, 1e21, 1e22, 1e24])
        ax_y.set_xlabel("Generation", fontsize=11)
        ax_y.set_ylabel("Training Compute (FLOPs)", fontsize=11)
        ax_y.set_title("Compute scales across 4 generations", fontsize=14)
        ax_y.tick_params(labelsize=11)
        fig_y.tight_layout()
        assert "eval_linear_multidecade_cost" in _rules(mint.check(fig_y, dpi=100))

        # Negative 1: Log scale fixes the issue
        ax.set_xscale("log")
        fig.tight_layout()
        assert "eval_linear_multidecade_cost" not in _rules(mint.check(fig, dpi=100))

        # Negative 2: Narrow range (< 100x) does not trigger
        fig_narrow, ax_narrow = plt.subplots(figsize=(7, 3.8))
        ax_narrow.scatter([1.0, 3.0, 10.0], [65, 74, 82])
        ax_narrow.set_xlabel("Inference Cost ($/1M tokens)", fontsize=11)
        ax_narrow.set_ylabel("Accuracy (%)", fontsize=11)
        ax_narrow.set_title("Accuracy rises from 65 to 82", fontsize=14)
        ax_narrow.tick_params(labelsize=11)
        fig_narrow.tight_layout()
        assert "eval_linear_multidecade_cost" not in _rules(mint.check(fig_narrow, dpi=100))
