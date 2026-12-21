"""Zero-dependency ingestors for common SWE benchmark, trace, CI, and eval tool outputs.

Auto-detects and normalizes outputs from:
- ``hyperfine --export-json``
- ``pytest-benchmark`` JSON
- ``go test -bench`` text logs (``.txt`` / ``.log`` / ``.out``)
- ``cargo bench`` text logs (``.txt`` / ``.log`` / ``.out``)
- GitHub Actions job/step timing JSON
- Chrome Trace / OpenTelemetry span JSON
- ``k6 --summary-export`` JSON
- ``esbuild`` / ``vite`` bundle metafile JSON
- Inspect AI JSON evaluation logs (``inspect_ai``)
- EleutherAI ``lm-evaluation-harness`` ``results.json`` (``lm_eval``)
- vLLM ``benchmark_serving.py`` JSON runs and sweeps (``vllm_bench``)
- HuggingFace Transformers ``trainer_state.json`` (``hf_trainer``)
- Per-item AI evaluation JSONL logs (``eval_jsonl``)
- LLM / Agent evaluation JSON / JSONL tables
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ._explain.core import ExplainError

__all__ = [
    "SUPPORTED_TOOL_FORMATS",
    "ToolDataset",
    "detect_llm_eval_columns",
    "detect_tool_format",
    "load_tool_output",
    "try_load_tool_output",
    "wilson_ci",
]

SUPPORTED_TOOL_FORMATS = (
    "hyperfine",
    "pytest_benchmark",
    "go_bench",
    "cargo_bench",
    "github_actions",
    "chrome_trace",
    "k6",
    "esbuild_metafile",
    "inspect_ai",
    "lm_eval",
    "vllm_bench",
    "hf_trainer",
    "eval_jsonl",
    "llm_eval",
)

# Go: `BenchmarkFoo-8    10000    1234 ns/op` (optional `128 B/op`, `2 allocs/op`)
_GO_BENCH_RE = re.compile(
    r"^(Benchmark\S+)\s+(\d+)\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s+(ns/op|us/op|µs/op|μs/op|ms/op|s/op)"
    r"(?:\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s+B/op)?"
    r"(?:\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s+allocs/op)?",
    re.MULTILINE,
)

# Rust `cargo bench` (libtest): `test foo ... bench:       1,234 ns/iter (+/- 45)`
_CARGO_BENCH_RE = re.compile(
    r"^test\s+(\S+)\s+\.\.\.\s+bench:\s+([0-9][0-9,]*(?:\.[0-9]+)?)\s+ns/iter"
    r"(?:\s+\(\+/-\s+([0-9][0-9,]*(?:\.[0-9]+)?)\))?",
    re.MULTILINE,
)

_GO_UNIT_TO_NS = {
    "ns/op": 1.0,
    "us/op": 1_000.0,
    "µs/op": 1_000.0,
    "μs/op": 1_000.0,
    "ms/op": 1_000_000.0,
    "s/op": 1_000_000_000.0,
}

_K6_STAT_ORDER = ("min", "med", "avg", "p(90)", "p(95)", "p(99)", "max")
_K6_TREND_KEYS = frozenset({"avg", "med", "p(90)", "p(95)", "p(99)", "max", "min"})

_Z_95 = 1.959963984540054

_LM_EVAL_METRIC_PRIORITY = (
    "acc,none",
    "acc_norm,none",
    "exact_match,none",
    "exact_match,strict-match",
    "exact_match,flexible-extract",
    "pass@1,none",
    "f1,none",
    "mc2,none",
    "acc",
    "acc_norm",
    "exact_match",
    "pass@1",
    "f1",
    "mc2",
)
_LM_EVAL_CLASSIC_KEYS = frozenset({"acc", "acc_norm", "exact_match", "pass@1", "f1", "mc2"})

_VLLM_LATENCY_KEYS = (
    ("mean_ttft_ms", "TTFT mean", "TTFT"),
    ("median_ttft_ms", "TTFT median", "TTFT"),
    ("p99_ttft_ms", "TTFT p99", "TTFT"),
    ("mean_tpot_ms", "TPOT mean", "TPOT"),
    ("median_tpot_ms", "TPOT median", "TPOT"),
    ("p99_tpot_ms", "TPOT p99", "TPOT"),
    ("mean_itl_ms", "ITL mean", "ITL"),
    ("median_itl_ms", "ITL median", "ITL"),
    ("p99_itl_ms", "ITL p99", "ITL"),
)
_VLLM_LATENCY_KEY_SET = frozenset(k for k, _, _ in _VLLM_LATENCY_KEYS)
_VLLM_THROUGHPUT_KEYS = frozenset(
    {"output_throughput", "request_throughput", "total_token_throughput"}
)
_VLLM_METRIC_KEYS = _VLLM_LATENCY_KEY_SET | _VLLM_THROUGHPUT_KEYS

_HF_LOSS_KEYS = frozenset({"loss", "eval_loss", "learning_rate", "grad_norm", "train_loss"})

_EVAL_ITEM_ID_KEYS = (
    "id",
    "task_id",
    "instance_id",
    "sample_id",
    "item_id",
    "question_id",
    "problem_id",
    "example_id",
)
_EVAL_OUTCOME_KEYS = (
    "passed",
    "resolved",
    "correct",
    "is_correct",
    "success",
    "score",
)
_EVAL_GROUP_KEYS = (
    "model",
    "variant",
    "agent",
    "system",
    "config",
    "prompt",
    "run",
    "candidate",
    "group",
    "category",
)

_EVAL_MODEL_HINTS = ("model", "variant", "agent", "system", "config", "prompt", "run", "candidate")
_EVAL_SCORE_HINTS = (
    "score",
    "pass_rate",
    "pass@",
    "passed",
    "accuracy",
    "acc",
    "f1",
    "resolved",
    "gpqa",
    "swe",
    "aime",
    "mmlu",
    "humaneval",
    "quality",
    "win_rate",
    "success",
)
_EVAL_COST_HINTS = (
    "latency",
    "cost",
    "price",
    "usd",
    "dollar",
    "ms",
    "ttft",
    "duration",
    "time",
    "tokens",
    "flops",
    "memory",
)


class ToolDataset(dict):  # type: ignore[type-arg]
    """Normalized SWE tool dataset returned by :func:`load_tool_output`.

    Behaves as a JSON-serializable dict with attribute access for convenience.
    Keys: ``format``, ``rows``, ``meta``, ``recommended_kind``, ``recommended_params``,
    ``recommendations``, ``unit``, ``higher_is_better``, ``name_col``, ``value_col``,
    ``error_col``, ``lo_col``, ``hi_col``, ``error_label``.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"ToolDataset has no attribute {name!r}") from exc


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_float(raw: str) -> float:
    return float(raw.replace(",", ""))


def _parse_iso_timestamp(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def detect_llm_eval_columns(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, str] | None:
    """Return ``{"name", "x", "y"}`` if ``rows`` look like an LLM/agent evaluation table.

    Requires at least 2 rows, a model/variant identifier column, a score/pass_rate
    numeric column, and a distinct latency/cost numeric column.
    """
    if len(rows) < 2:
        return None
    cols = list(dict.fromkeys(str(k) for r in rows for k in r))
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for col in cols:
        vals = [r.get(col) for r in rows if r.get(col) is not None]
        if not vals:
            continue
        if all(_is_num(v) for v in vals):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    if not cat_cols or len(num_cols) < 2:
        return None

    model_col = next(
        (c for c in cat_cols if any(h in c.lower() for h in _EVAL_MODEL_HINTS)),
        None,
    )
    if model_col is None:
        return None
    cost_col = next(
        (c for c in num_cols if any(h in c.lower() for h in _EVAL_COST_HINTS)),
        None,
    )
    score_col = next(
        (c for c in num_cols if c != cost_col and any(h in c.lower() for h in _EVAL_SCORE_HINTS)),
        None,
    )
    if cost_col is None or score_col is None:
        return None
    return {"name": model_col, "x": cost_col, "y": score_col}


def wilson_ci(
    successes: float,
    total: int,
    *,
    z: float = _Z_95,
    scale: float = 100.0,
) -> tuple[float, float]:
    """Exact Wilson score confidence interval for ``successes / total``.

    Returns ``(lo, hi)`` scaled by ``scale`` (default 100.0 for percentage points).
    """
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(successes) / float(total)))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    lo = max(0.0, center - half) * scale
    hi = min(1.0, center + half) * scale
    return (lo, hi)


def _normalize_eval_outcome(raw: Any) -> float | None:
    """Normalize binary/categorical/numeric eval item outcomes to a finite float."""
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if _is_num(raw):
        return float(raw)
    if isinstance(raw, str):
        tok = raw.strip().lower()
        if tok in {"c", "correct", "pass", "passed", "true", "yes", "ok", "resolved"}:
            return 1.0
        if tok in {"i", "incorrect", "fail", "failed", "false", "no", "n", "unresolved", "error"}:
            return 0.0
        if tok in {"p", "partial"}:
            return 0.5
        try:
            v = float(tok)
            if math.isfinite(v):
                return v
        except ValueError:
            return None
    return None


def _is_binary_values(values: Sequence[float]) -> bool:
    return bool(values) and all(abs(v) <= 1e-9 or abs(v - 1.0) <= 1e-9 for v in values)


def _is_vllm_run(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    num_hits = [k for k in _VLLM_METRIC_KEYS if _is_num(obj.get(k))]
    if len(num_hits) < 2:
        return False
    has_latency = any(k in _VLLM_LATENCY_KEY_SET for k in num_hits)
    has_tp_ctx = any(k in _VLLM_THROUGHPUT_KEYS for k in num_hits) and any(
        k in obj for k in ("model_id", "backend", "num_prompts", "request_rate", "max_concurrency")
    )
    return has_latency or has_tp_ctx


def _looks_like_eval_jsonl_records(records: Sequence[Any]) -> bool:
    if not records or not all(isinstance(r, Mapping) for r in records):
        return False
    id_hits = 0
    outcome_hits = 0
    for rec in records:
        if any(k in rec and rec[k] is not None and str(rec[k]).strip() != "" for k in _EVAL_ITEM_ID_KEYS):
            id_hits += 1
        for ok_key in _EVAL_OUTCOME_KEYS:
            if ok_key in rec and _normalize_eval_outcome(rec[ok_key]) is not None:
                outcome_hits += 1
                break
    n = len(records)
    return id_hits >= max(1, math.ceil(0.8 * n)) and outcome_hits >= max(1, math.ceil(0.8 * n))


def _parse_jsonl_records(raw_text: str) -> list[dict[str, Any]] | None:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return None
    records: list[dict[str, Any]] = []
    for ln in lines:
        if not ln.startswith("{"):
            return None
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, Mapping):
            return None
        records.append(dict(obj))
    return records


def _detect_json_format(payload: Any) -> str | None:
    if isinstance(payload, Mapping):
        # 1. hyperfine --export-json
        results = payload.get("results")
        if (
            isinstance(results, list)
            and results
            and all(
                isinstance(r, Mapping)
                and isinstance(r.get("command"), str)
                and _is_num(r.get("mean"))
                for r in results
            )
        ):
            return "hyperfine"

        # 2. pytest-benchmark JSON
        benchmarks = payload.get("benchmarks")
        if (
            isinstance(benchmarks, list)
            and benchmarks
            and all(
                isinstance(b, Mapping)
                and isinstance(b.get("stats"), Mapping)
                and _is_num(b["stats"].get("mean"))
                and (isinstance(b.get("name"), str) or isinstance(b.get("fullname"), str))
                for b in benchmarks
            )
        ):
            return "pytest_benchmark"

        # 3. GitHub Actions job/step timing JSON
        jobs = payload.get("jobs")
        if (
            isinstance(jobs, list)
            and jobs
            and any(
                isinstance(j, Mapping)
                and isinstance(j.get("name"), str)
                and (
                    (
                        _parse_iso_timestamp(j.get("started_at")) is not None
                        and _parse_iso_timestamp(j.get("completed_at")) is not None
                    )
                    or (
                        isinstance(j.get("steps"), list)
                        and any(
                            isinstance(s, Mapping)
                            and _parse_iso_timestamp(s.get("started_at")) is not None
                            and _parse_iso_timestamp(s.get("completed_at")) is not None
                            for s in j["steps"]
                        )
                    )
                )
                for j in jobs
            )
        ):
            return "github_actions"

        # 4. Chrome Trace / OTEL JSON
        trace_events = payload.get("traceEvents")
        if (
            isinstance(trace_events, list)
            and trace_events
            and any(
                isinstance(ev, Mapping)
                and isinstance(ev.get("name"), str)
                and _is_num(ev.get("ts"))
                and (ev.get("ph") in {"X", "B", "E"} or _is_num(ev.get("dur")))
                for ev in trace_events
            )
        ):
            return "chrome_trace"

        # 5. k6 --summary-export JSON
        metrics = payload.get("metrics")
        if isinstance(metrics, Mapping) and metrics:
            has_k6_trend = False
            for mval in metrics.values():
                if not isinstance(mval, Mapping):
                    continue
                vals = mval.get("values") if isinstance(mval.get("values"), Mapping) else mval
                if not isinstance(vals, Mapping):
                    continue
                numeric_trend_keys = [
                    k for k in _K6_TREND_KEYS if k in vals and _is_num(vals[k])
                ]
                if len(numeric_trend_keys) >= 2:
                    has_k6_trend = True
                    break
            if has_k6_trend:
                return "k6"

        # 6. esbuild / vite metafile JSON
        outputs = payload.get("outputs")
        if (
            isinstance(outputs, Mapping)
            and outputs
            and all(
                isinstance(meta, Mapping) and _is_num(meta.get("bytes"))
                for meta in outputs.values()
            )
        ):
            return "esbuild_metafile"

        # 7. Inspect AI JSON eval logs
        eval_meta = payload.get("eval")
        samples = payload.get("samples")
        if isinstance(eval_meta, Mapping) and any(
            k in eval_meta for k in ("task", "model", "run_id", "dataset", "task_id")
        ):
            has_inspect_scores = isinstance(results, Mapping) and isinstance(
                results.get("scores"), list
            )
            has_inspect_samples = (
                isinstance(samples, list)
                and bool(samples)
                and isinstance(samples[0], Mapping)
                and "id" in samples[0]
                and ("scores" in samples[0] or "score" in samples[0])
            )
            if has_inspect_scores or has_inspect_samples:
                return "inspect_ai"

        # 8. EleutherAI lm-evaluation-harness results.json
        if isinstance(results, Mapping) and results and not isinstance(eval_meta, Mapping):
            task_dicts = [v for v in results.values() if isinstance(v, Mapping)]
            if task_dicts:
                has_filtered_metric = any(
                    isinstance(k, str) and "," in k and _is_num(v)
                    for td in task_dicts
                    for k, v in td.items()
                )
                has_classic_lm_eval = any(
                    k in _LM_EVAL_CLASSIC_KEYS and _is_num(v)
                    for td in task_dicts
                    for k, v in td.items()
                ) and (
                    any(
                        isinstance(k, str) and k.endswith("_stderr") and _is_num(v)
                        for td in task_dicts
                        for k, v in td.items()
                    )
                    or isinstance(payload.get("n-samples"), Mapping)
                    or isinstance(payload.get("config"), Mapping)
                    or isinstance(payload.get("versions"), Mapping)
                )
                if has_filtered_metric or has_classic_lm_eval:
                    return "lm_eval"

        # 9. vLLM benchmark_serving.py JSON (single run or wrapped sweep)
        if _is_vllm_run(payload):
            return "vllm_bench"
        for wrap_key in ("runs", "results", "sweep", "benchmarks"):
            inner = payload.get(wrap_key)
            if isinstance(inner, list) and inner and all(_is_vllm_run(item) for item in inner):
                return "vllm_bench"

        # 10. HuggingFace Transformers trainer_state.json
        log_history = payload.get("log_history")
        if (
            isinstance(log_history, list)
            and log_history
            and any(
                isinstance(entry, Mapping)
                and (_is_num(entry.get("step")) or _is_num(entry.get("epoch")))
                and any(_is_num(entry.get(k)) for k in _HF_LOSS_KEYS)
                for entry in log_history
            )
        ):
            return "hf_trainer"

    elif isinstance(payload, list) and payload:
        # Chrome trace exported as bare event array
        if all(
            isinstance(ev, Mapping)
            and isinstance(ev.get("name"), str)
            and _is_num(ev.get("ts"))
            and isinstance(ev.get("ph"), str)
            for ev in payload
        ):
            return "chrome_trace"
        # vLLM benchmark_serving sweep exported as bare JSON array
        if all(_is_vllm_run(item) for item in payload):
            return "vllm_bench"

    return None


def _detect_text_format(raw_text: str) -> str | None:
    if _GO_BENCH_RE.search(raw_text):
        return "go_bench"
    if _CARGO_BENCH_RE.search(raw_text):
        return "cargo_bench"
    return None


def detect_tool_format(
    source: str | Path | None = None,
    *,
    raw_text: str | None = None,
    payload: Any = None,
) -> str | None:
    """Detect whether ``source``, ``raw_text``, or ``payload`` is a supported SWE tool output.

    Returns one of :data:`SUPPORTED_TOOL_FORMATS` or ``None`` for generic tabular data.
    """
    if payload is not None:
        return _detect_json_format(payload)

    text = raw_text
    suffix = ""
    if text is None and source is not None:
        if isinstance(source, Path):
            suffix = source.suffix.lower()
            text = source.read_text(encoding="utf-8-sig")
        else:
            p = Path(source)
            if p.exists() and p.is_file():
                suffix = p.suffix.lower()
                text = p.read_text(encoding="utf-8-sig")
            else:
                text = str(source)
    elif isinstance(source, (str, Path)):
        suffix = Path(source).suffix.lower()

    if text is None or not text.strip():
        return None

    stripped = text.lstrip()
    if suffix == ".json" or stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None:
            fmt = _detect_json_format(parsed)
            if fmt is not None:
                return fmt

    # Per-item AI eval JSONL (multi-line JSON objects, or single-line .jsonl/.ndjson)
    if suffix in {".jsonl", ".ndjson"} or (
        stripped.startswith("{") and "\n" in text.strip()
    ):
        records = _parse_jsonl_records(text)
        if records and _looks_like_eval_jsonl_records(records):
            return "eval_jsonl"

    if suffix in {".txt", ".log", ".out", ""} or not stripped.startswith(("{", "[")):
        fmt = _detect_text_format(text)
        if fmt is not None:
            return fmt

    return None


def _parse_hyperfine(payload: Mapping[str, Any], *, raw_times: bool = False) -> ToolDataset:
    results = payload["results"]
    seen_names: dict[str, int] = {}
    summary_rows: list[dict[str, Any]] = []
    time_rows: list[dict[str, Any]] = []
    has_stddev = False
    has_minmax = False

    for entry in results:
        cmd = str(entry["command"]).strip()
        params = entry.get("parameters")
        if isinstance(params, Mapping) and params:
            param_tag = ", ".join(f"{k}={v}" for k, v in params.items())
            if param_tag not in cmd:
                cmd = f"{cmd} ({param_tag})"
        count = seen_names.get(cmd, 0) + 1
        seen_names[cmd] = count
        name = cmd if count == 1 else f"{cmd} #{count}"

        mean_s = float(entry["mean"])
        stddev_raw = entry.get("stddev")
        stddev_s = float(stddev_raw) if _is_num(stddev_raw) else None
        min_raw = entry.get("min")
        max_raw = entry.get("max")
        min_s = float(min_raw) if _is_num(min_raw) else None
        max_s = float(max_raw) if _is_num(max_raw) else None
        times = entry.get("times")
        n_runs = len(times) if isinstance(times, list) else None

        if stddev_s is not None and stddev_s > 0:
            has_stddev = True
            lo = max(0.0, mean_s - stddev_s) if mean_s >= 0 else mean_s - stddev_s
            hi = mean_s + stddev_s
        elif min_s is not None and max_s is not None:
            has_minmax = True
            lo, hi = min_s, max_s
        else:
            lo, hi = None, None

        row: dict[str, Any] = {
            "name": name,
            "mean_s": round(mean_s, 9),
            "stddev_s": round(stddev_s, 9) if stddev_s is not None else None,
            "lo": round(lo, 9) if lo is not None else None,
            "hi": round(hi, 9) if hi is not None else None,
            "n": n_runs,
        }
        summary_rows.append(row)

        if isinstance(times, list):
            for t in times:
                if _is_num(t):
                    time_rows.append({"name": name, "time_s": round(float(t), 9)})

    error_label = "±1 s.d." if has_stddev else ("min–max" if has_minmax else None)
    has_err = has_stddev or has_minmax

    if raw_times and time_rows:
        rec_params: dict[str, Any] = {
            "group": "name",
            "value": "time_s",
            "unit": "s",
            "mode": "quantile" if (len(time_rows) / max(len(summary_rows), 1)) >= 15 else "dots",
        }
        recs = [
            {
                "kind": "distribution",
                "reason": f"hyperfine raw timing runs ({len(time_rows)} samples across {len(summary_rows)} commands).",
                "python": 'mint.distribution(rows, group="name", value="time_s", unit="s")',
                "cli_flags": "--group name --value time_s --unit s",
                "params": rec_params,
            }
        ]
        return ToolDataset(
            format="hyperfine",
            rows=time_rows,
            meta={"commands": len(summary_rows), "raw_times": True, "samples": len(time_rows)},
            recommended_kind="distribution",
            recommended_params=rec_params,
            recommendations=recs,
            unit="s",
            higher_is_better=False,
            name_col="name",
            value_col="time_s",
            error_col=None,
            lo_col=None,
            hi_col=None,
            error_label=None,
        )

    rec_params = {
        "name": "name",
        "value": "mean_s",
        "unit": "s",
        "sort": "asc",
    }
    if has_err and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_err and error_label) else ""
    recs = [
        {
            "kind": "compare",
            "reason": f"hyperfine benchmark ({len(summary_rows)} commands, lower is faster"
            + (f", {error_label}" if error_label else "")
            + ").",
            "python": f'mint.compare(rows, name="name", value="mean_s", unit="s", sort="asc"{err_py})',
            "cli_flags": "--name name --value mean_s --unit s --sort asc",
            "params": rec_params,
        }
    ]
    if time_rows:
        recs.append(
            {
                "kind": "distribution",
                "reason": f"Raw hyperfine sample times available ({len(time_rows)} samples); call load_tool_output(path, raw_times=True).",
                "python": 'mint.distribution(load_tool_output(path, raw_times=True)["rows"], group="name", value="time_s", unit="s")',
                "cli_flags": "",
                "params": {"group": "name", "value": "time_s", "unit": "s"},
            }
        )

    return ToolDataset(
        format="hyperfine",
        rows=summary_rows,
        meta={
            "commands": len(summary_rows),
            "raw_times": False,
            "has_raw_times": bool(time_rows),
        },
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit="s",
        higher_is_better=False,
        name_col="name",
        value_col="mean_s",
        error_col="stddev_s" if has_stddev else None,
        lo_col="lo" if has_err else None,
        hi_col="hi" if has_err else None,
        error_label=error_label,
    )


def _parse_pytest_benchmark(payload: Mapping[str, Any]) -> ToolDataset:
    benchmarks = payload["benchmarks"]
    rows: list[dict[str, Any]] = []
    has_stddev = False
    has_minmax = False

    for entry in benchmarks:
        name = str(entry.get("name") or entry.get("fullname") or "benchmark").strip()
        stats = entry["stats"]
        mean_ms = float(stats["mean"]) * 1000.0
        std_raw = stats.get("stddev")
        stddev_ms = float(std_raw) * 1000.0 if _is_num(std_raw) else None
        min_ms = float(stats["min"]) * 1000.0 if _is_num(stats.get("min")) else None
        max_ms = float(stats["max"]) * 1000.0 if _is_num(stats.get("max")) else None
        rounds = int(stats["rounds"]) if _is_num(stats.get("rounds")) else None

        if stddev_ms is not None and stddev_ms > 0:
            has_stddev = True
            lo = max(0.0, mean_ms - stddev_ms) if mean_ms >= 0 else mean_ms - stddev_ms
            hi = mean_ms + stddev_ms
        elif min_ms is not None and max_ms is not None:
            has_minmax = True
            lo, hi = min_ms, max_ms
        else:
            lo, hi = None, None

        rows.append(
            {
                "name": name,
                "mean_ms": round(mean_ms, 6),
                "stddev": round(stddev_ms, 6) if stddev_ms is not None else None,
                "lo": round(lo, 6) if lo is not None else None,
                "hi": round(hi, 6) if hi is not None else None,
                "rounds": rounds,
            }
        )

    error_label = "±1 s.d." if has_stddev else ("min–max" if has_minmax else None)
    has_err = has_stddev or has_minmax
    rec_params: dict[str, Any] = {
        "name": "name",
        "value": "mean_ms",
        "unit": "ms",
        "sort": "asc",
    }
    if has_err and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_err and error_label) else ""
    recs = [
        {
            "kind": "compare",
            "reason": f"pytest-benchmark suite ({len(rows)} benchmarks, lower is faster"
            + (f", {error_label}" if error_label else "")
            + ").",
            "python": f'mint.compare(rows, name="name", value="mean_ms", unit="ms", sort="asc"{err_py})',
            "cli_flags": "--name name --value mean_ms --unit ms --sort asc",
            "params": rec_params,
        }
    ]
    return ToolDataset(
        format="pytest_benchmark",
        rows=rows,
        meta={"benchmarks": len(rows)},
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit="ms",
        higher_is_better=False,
        name_col="name",
        value_col="mean_ms",
        error_col="stddev" if has_stddev else None,
        lo_col="lo" if has_err else None,
        hi_col="hi" if has_err else None,
        error_label=error_label,
    )


def _parse_go_bench(raw_text: str) -> ToolDataset:
    grouped: dict[str, list[dict[str, float | int | None]]] = {}
    order: list[str] = []
    for match in _GO_BENCH_RE.finditer(raw_text):
        name = match.group(1)
        iters = int(match.group(2))
        val = _parse_float(match.group(3)) * _GO_UNIT_TO_NS[match.group(4)]
        b_op = _parse_float(match.group(5)) if match.group(5) else None
        allocs = _parse_float(match.group(6)) if match.group(6) else None
        if name not in grouped:
            grouped[name] = []
            order.append(name)
        grouped[name].append({"ns": val, "iters": iters, "b_op": b_op, "allocs": allocs})

    if not order:
        raise ExplainError(
            "No `go test -bench` benchmark lines found.",
            fix_hint="Expected lines like `BenchmarkFoo-8  10000  1234 ns/op`.",
        )

    rows: list[dict[str, Any]] = []
    has_err = False
    for name in order:
        samples = grouped[name]
        ns_vals = [float(s["ns"]) for s in samples]  # type: ignore[arg-type]
        mean_ns = statistics.fmean(ns_vals)
        err = statistics.stdev(ns_vals) if len(ns_vals) >= 2 else None
        if err is not None and err > 0:
            has_err = True
        row: dict[str, Any] = {
            "name": name,
            "ns_per_op": round(mean_ns, 4),
        }
        if err is not None:
            row["err"] = round(err, 4)
            row["lo"] = round(max(0.0, mean_ns - err), 4)
            row["hi"] = round(mean_ns + err, 4)
        rows.append(row)

    rec_params: dict[str, Any] = {
        "name": "name",
        "value": "ns_per_op",
        "unit": "ns/op",
        "sort": "asc",
    }
    error_label = "±1 s.d." if has_err else None
    if has_err and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_err and error_label) else ""
    recs = [
        {
            "kind": "compare",
            "reason": f"go test -bench output ({len(rows)} benchmarks, ns/op).",
            "python": f'mint.compare(rows, name="name", value="ns_per_op", unit="ns/op", sort="asc"{err_py})',
            "cli_flags": '--name name --value ns_per_op --unit "ns/op" --sort asc',
            "params": rec_params,
        }
    ]
    return ToolDataset(
        format="go_bench",
        rows=rows,
        meta={"benchmarks": len(rows)},
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit="ns/op",
        higher_is_better=False,
        name_col="name",
        value_col="ns_per_op",
        error_col="err" if has_err else None,
        lo_col="lo" if has_err else None,
        hi_col="hi" if has_err else None,
        error_label=error_label,
    )


def _parse_cargo_bench(raw_text: str) -> ToolDataset:
    rows: list[dict[str, Any]] = []
    has_err = False
    for match in _CARGO_BENCH_RE.finditer(raw_text):
        name = match.group(1)
        val = _parse_float(match.group(2))
        err = _parse_float(match.group(3)) if match.group(3) else None
        if err is not None and err > 0:
            has_err = True
        row: dict[str, Any] = {"name": name, "ns_per_op": round(val, 4)}
        if err is not None:
            row["err"] = round(err, 4)
            row["lo"] = round(max(0.0, val - err), 4)
            row["hi"] = round(val + err, 4)
        rows.append(row)

    if not rows:
        raise ExplainError(
            "No `cargo bench` benchmark lines found.",
            fix_hint="Expected lines like `test foo ... bench: 1,234 ns/iter (+/- 45)`.",
        )

    rec_params: dict[str, Any] = {
        "name": "name",
        "value": "ns_per_op",
        "unit": "ns/op",
        "sort": "asc",
    }
    error_label = "±range" if has_err else None
    if has_err and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_err and error_label) else ""
    recs = [
        {
            "kind": "compare",
            "reason": f"cargo bench output ({len(rows)} benchmarks, ns/iter).",
            "python": f'mint.compare(rows, name="name", value="ns_per_op", unit="ns/op", sort="asc"{err_py})',
            "cli_flags": '--name name --value ns_per_op --unit "ns/op" --sort asc',
            "params": rec_params,
        }
    ]
    return ToolDataset(
        format="cargo_bench",
        rows=rows,
        meta={"benchmarks": len(rows)},
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit="ns/op",
        higher_is_better=False,
        name_col="name",
        value_col="ns_per_op",
        error_col="err" if has_err else None,
        lo_col="lo" if has_err else None,
        hi_col="hi" if has_err else None,
        error_label=error_label,
    )


def _parse_github_actions(payload: Mapping[str, Any]) -> ToolDataset:
    jobs = payload["jobs"]
    raw_spans: list[tuple[str, float, float, str]] = []
    for job in jobs:
        if not isinstance(job, Mapping):
            continue
        job_name = str(job.get("name") or "job").strip()
        steps = job.get("steps")
        step_spans: list[tuple[str, float, float, str]] = []
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                s_ts = _parse_iso_timestamp(step.get("started_at"))
                e_ts = _parse_iso_timestamp(step.get("completed_at"))
                if s_ts is None or e_ts is None:
                    continue
                step_name = str(step.get("name") or "step").strip()
                step_spans.append((step_name, s_ts, max(s_ts, e_ts), job_name))
        if step_spans:
            raw_spans.extend(step_spans)
        else:
            s_ts = _parse_iso_timestamp(job.get("started_at"))
            e_ts = _parse_iso_timestamp(job.get("completed_at"))
            if s_ts is not None and e_ts is not None:
                grp = str(job.get("conclusion") or "job")
                raw_spans.append((job_name, s_ts, max(s_ts, e_ts), grp))

    if not raw_spans:
        raise ExplainError(
            "GitHub Actions JSON contained no jobs or steps with valid timestamps.",
            fix_hint="Ensure jobs or steps carry ISO-8601 started_at and completed_at fields.",
        )

    t0 = min(s[1] for s in raw_spans)
    rows = [
        {
            "name": nm,
            "start_s": round(s - t0, 3),
            "end_s": round(e - t0, 3),
            "group": grp,
        }
        for nm, s, e, grp in raw_spans
    ]
    unique_groups = list(dict.fromkeys(r["group"] for r in rows))
    use_group = "group" if 1 <= len(unique_groups) <= 4 else None
    rec_params: dict[str, Any] = {
        "name": "name",
        "start": "start_s",
        "end": "end_s",
        "unit": "s",
    }
    if use_group:
        rec_params["group"] = use_group
    grp_py = ', group="group"' if use_group else ""
    grp_cli = " --group group" if use_group else ""
    recs = [
        {
            "kind": "timeline",
            "reason": f"GitHub Actions workflow timings ({len(rows)} spans across {len(unique_groups)} job(s)).",
            "python": f'mint.timeline(rows, name="name", start="start_s", end="end_s"{grp_py}, unit="s")',
            "cli_flags": f"--name name --start start_s --end end_s{grp_cli} --unit s",
            "params": rec_params,
        }
    ]
    return ToolDataset(
        format="github_actions",
        rows=rows,
        meta={"spans": len(rows), "jobs": len(jobs)},
        recommended_kind="timeline",
        recommended_params=rec_params,
        recommendations=recs,
        unit="s",
        higher_is_better=False,
        name_col="name",
        value_col="end_s",
        error_col=None,
        lo_col=None,
        hi_col=None,
        error_label=None,
    )


def _parse_chrome_trace(payload: Any) -> ToolDataset:
    events = payload["traceEvents"] if isinstance(payload, Mapping) else payload
    raw_spans: list[tuple[str, float, float, str]] = []

    # Complete events (ph == "X")
    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        if ev.get("ph") == "X" and _is_num(ev.get("ts")) and _is_num(ev.get("dur")):
            nm = str(ev.get("name") or "span").strip()
            ts = float(ev["ts"])
            dur = max(0.0, float(ev["dur"]))
            grp = str(ev.get("cat") or ev.get("pid") or "trace").strip()
            raw_spans.append((nm, ts, ts + dur, grp))

    # Fallback: match B/E pairs if no X events were present
    if not raw_spans:
        stacks: dict[tuple[str, str], list[float]] = {}
        for ev in events:
            if not isinstance(ev, Mapping) or not _is_num(ev.get("ts")):
                continue
            ph = ev.get("ph")
            nm = str(ev.get("name") or "span").strip()
            grp = str(ev.get("cat") or ev.get("pid") or "trace").strip()
            key = (nm, grp)
            if ph == "B":
                stacks.setdefault(key, []).append(float(ev["ts"]))
            elif ph == "E" and stacks.get(key):
                start_ts = stacks[key].pop()
                end_ts = max(start_ts, float(ev["ts"]))
                raw_spans.append((nm, start_ts, end_ts, grp))

    if not raw_spans:
        raise ExplainError(
            "Chrome Trace JSON contained no complete (`ph: 'X'`) or matched `B`/`E` span events.",
            fix_hint="Provide traceEvents with numeric `ts` and `dur` (ph='X').",
        )

    t0 = min(s[1] for s in raw_spans)
    rows = [
        {
            "name": nm,
            "start_ms": round((s - t0) / 1000.0, 3),
            "end_ms": round((e - t0) / 1000.0, 3),
            "group": grp,
        }
        for nm, s, e, grp in raw_spans
    ]
    unique_groups = list(dict.fromkeys(r["group"] for r in rows))
    use_group = "group" if 1 <= len(unique_groups) <= 4 else None
    rec_params: dict[str, Any] = {
        "name": "name",
        "start": "start_ms",
        "end": "end_ms",
        "unit": "ms",
    }
    if use_group:
        rec_params["group"] = use_group
    grp_py = ', group="group"' if use_group else ""
    grp_cli = " --group group" if use_group else ""
    recs = [
        {
            "kind": "timeline",
            "reason": f"Chrome Trace / OTEL spans ({len(rows)} spans in ms).",
            "python": f'mint.timeline(rows, name="name", start="start_ms", end="end_ms"{grp_py}, unit="ms")',
            "cli_flags": f"--name name --start start_ms --end end_ms{grp_cli} --unit ms",
            "params": rec_params,
        }
    ]
    return ToolDataset(
        format="chrome_trace",
        rows=rows,
        meta={"spans": len(rows)},
        recommended_kind="timeline",
        recommended_params=rec_params,
        recommendations=recs,
        unit="ms",
        higher_is_better=False,
        name_col="name",
        value_col="end_ms",
        error_col=None,
        lo_col=None,
        hi_col=None,
        error_label=None,
    )


def _parse_k6(payload: Mapping[str, Any]) -> ToolDataset:
    metrics = payload["metrics"]
    trend_metrics: list[tuple[str, dict[str, float]]] = []
    for mname, mobj in metrics.items():
        if not isinstance(mobj, Mapping):
            continue
        vals = mobj.get("values") if isinstance(mobj.get("values"), Mapping) else mobj
        if not isinstance(vals, Mapping):
            continue
        extracted = {
            k: float(vals[k]) for k in _K6_STAT_ORDER if k in vals and _is_num(vals[k])
        }
        if len(extracted) >= 2:
            trend_metrics.append((str(mname), extracted))

    if not trend_metrics:
        raise ExplainError(
            "k6 summary JSON contained no latency/trend metrics with percentile values.",
            fix_hint="Expected metrics like `http_req_duration` with `values: {avg, med, p(90), p(95), max}`.",
        )

    # Single trend metric (or http_req_duration alone): one row per percentile stat
    if len(trend_metrics) == 1:
        mname, stats = trend_metrics[0]
        rows = [{"name": stat, "ms": round(val, 4)} for stat, val in stats.items()]
        rec_params: dict[str, Any] = {
            "name": "name",
            "value": "ms",
            "unit": "ms",
            "sort": False,
        }
        recs = [
            {
                "kind": "compare",
                "reason": f"k6 latency percentiles for {mname!r} ({len(rows)} stats in ms).",
                "python": 'mint.compare(rows, name="name", value="ms", unit="ms", sort=False)',
                "cli_flags": "--name name --value ms --unit ms --sort false",
                "params": rec_params,
            },
            {
                "kind": "table",
                "reason": f"Exact k6 latency summary table for {mname!r}.",
                "python": "mint.table(rows)",
                "cli_flags": "",
                "params": {},
            },
        ]
        return ToolDataset(
            format="k6",
            rows=rows,
            meta={"metric": mname, "stats": len(rows)},
            recommended_kind="compare",
            recommended_params=rec_params,
            recommendations=recs,
            unit="ms",
            higher_is_better=False,
            name_col="name",
            value_col="ms",
            error_col=None,
            lo_col=None,
            hi_col=None,
            error_label=None,
        )

    # Multiple trend metrics: multi-metric scorecard rows
    stat_keys = [k for k in _K6_STAT_ORDER if any(k in stats for _, stats in trend_metrics)]
    rows = []
    for mname, stats in trend_metrics:
        row: dict[str, Any] = {"name": mname}
        for sk in stat_keys:
            col = sk.replace("(", "").replace(")", "") + "_ms"
            row[col] = round(stats[sk], 4) if sk in stats else None
        rows.append(row)

    primary_col = next(
        (c for c in ("p95_ms", "avg_ms", "med_ms", "max_ms") if c in rows[0]),
        next(k for k in rows[0] if k != "name"),
    )
    recs = [
        {
            "kind": "compare",
            "reason": f"k6 summary across {len(rows)} latency metrics (ranked by {primary_col!r}).",
            "python": f'mint.compare(rows, name="name", value="{primary_col}", unit="ms")',
            "cli_flags": f"--name name --value {primary_col} --unit ms",
            "params": {"name": "name", "value": primary_col, "unit": "ms"},
        },
        {
            "kind": "table",
            "reason": f"k6 multi-metric percentile table ({len(rows)} metrics).",
            "python": f'mint.table(rows, bold_best="min", sort="-{primary_col}")',
            "cli_flags": f"--sort -{primary_col}",
            "params": {"bold_best": "min", "sort": f"-{primary_col}"},
        },
    ]
    return ToolDataset(
        format="k6",
        rows=rows,
        meta={"metrics": len(rows)},
        recommended_kind="compare",
        recommended_params={"name": "name", "value": primary_col, "unit": "ms"},
        recommendations=recs,
        unit="ms",
        higher_is_better=False,
        name_col="name",
        value_col=primary_col,
        error_col=None,
        lo_col=None,
        hi_col=None,
        error_label=None,
    )


def _parse_esbuild_metafile(payload: Mapping[str, Any]) -> ToolDataset:
    outputs = payload["outputs"]
    rows: list[dict[str, Any]] = []
    for out_path, meta in outputs.items():
        b = round(float(meta["bytes"]))
        rows.append(
            {
                "output": str(out_path),
                "bytes": b,
                "kb": round(b / 1024.0, 2),
            }
        )
    rows.sort(key=lambda r: r["bytes"], reverse=True)

    total_kb = round(sum(r["kb"] for r in rows), 2)
    share_params = {"name": "output", "value": "kb", "unit": "KB"}
    compare_params = {"name": "output", "value": "kb", "unit": "KB", "sort": "desc"}
    recs = [
        {
            "kind": "share",
            "reason": f"Bundle size breakdown across {len(rows)} outputs ({total_kb:.1f} KB total).",
            "python": 'mint.share(rows, name="output", value="kb", unit="KB")',
            "cli_flags": "--name output --value kb --unit KB",
            "params": share_params,
        },
        {
            "kind": "compare",
            "reason": f"Ranked bundle output sizes in KB ({len(rows)} outputs).",
            "python": 'mint.compare(rows, name="output", value="kb", unit="KB")',
            "cli_flags": "--name output --value kb --unit KB",
            "params": compare_params,
        },
    ]
    return ToolDataset(
        format="esbuild_metafile",
        rows=rows,
        meta={"outputs": len(rows), "total_bytes": sum(r["bytes"] for r in rows), "total_kb": total_kb},
        recommended_kind="share",
        recommended_params=share_params,
        recommendations=recs,
        unit="KB",
        higher_is_better=False,
        name_col="output",
        value_col="kb",
        error_col=None,
        lo_col=None,
        hi_col=None,
        error_label=None,
    )


def _extract_inspect_sample_scores(sample: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    scores_obj = sample.get("scores")
    if isinstance(scores_obj, Mapping):
        for sname, sval in scores_obj.items():
            raw = sval.get("value") if isinstance(sval, Mapping) else sval
            norm = _normalize_eval_outcome(raw)
            if norm is not None:
                out[str(sname)] = norm
    if not out and "score" in sample:
        sval = sample.get("score")
        raw = sval.get("value") if isinstance(sval, Mapping) else sval
        norm = _normalize_eval_outcome(raw)
        if norm is not None:
            out["score"] = norm
    return out


def _parse_inspect_ai(payload: Mapping[str, Any]) -> ToolDataset:
    eval_meta = payload.get("eval") if isinstance(payload.get("eval"), Mapping) else {}
    results_obj = payload.get("results") if isinstance(payload.get("results"), Mapping) else {}
    samples_raw = payload.get("samples") if isinstance(payload.get("samples"), list) else []

    task_name = str(eval_meta.get("task") or "eval").strip() or "eval"
    model_name = str(eval_meta.get("model") or "").strip() or None
    dataset_meta = eval_meta.get("dataset") if isinstance(eval_meta.get("dataset"), Mapping) else {}

    # Aggregate per-scorer sample outcomes (averaging if same id appears across epochs)
    scorer_id_vals: dict[str, dict[str, list[float]]] = {}
    scorer_order: list[str] = []
    for idx, sample in enumerate(samples_raw):
        if not isinstance(sample, Mapping):
            continue
        sid = str(sample.get("id") if sample.get("id") is not None else idx)
        extracted = _extract_inspect_sample_scores(sample)
        for sname, val in extracted.items():
            if sname not in scorer_id_vals:
                scorer_id_vals[sname] = {}
                scorer_order.append(sname)
            scorer_id_vals[sname].setdefault(sid, []).append(val)

    rows: list[dict[str, Any]] = []
    samples_by_scorer: dict[str, dict[str, float]] = {}
    samples_by_item: dict[str, dict[str, float]] = {}
    has_wilson = False
    has_ci = False

    if scorer_order:
        multi = len(scorer_order) > 1
        for sname in scorer_order:
            per_id = {sid: statistics.fmean(vals) for sid, vals in scorer_id_vals[sname].items()}
            samples_by_scorer[sname] = per_id
            vals = list(per_id.values())
            n = len(vals)
            if n == 0:
                continue
            row_name = f"{task_name}/{sname}" if multi else task_name
            samples_by_item[row_name] = per_id

            if _is_binary_values(vals):
                passed = sum(1 for v in vals if v >= 0.5)
                acc_pct = 100.0 * passed / n
                lo, hi = wilson_ci(passed, n, scale=100.0)
                has_wilson = True
                has_ci = True
                se_pct = math.sqrt((acc_pct / 100.0) * (1.0 - acc_pct / 100.0) / n) * 100.0
                row: dict[str, Any] = {
                    "name": row_name,
                    "scorer": sname,
                    "accuracy_pct": round(acc_pct, 4),
                    "lo": round(lo, 4),
                    "hi": round(hi, 4),
                    "stderr_pct": round(se_pct, 4),
                    "passed": passed,
                    "n": n,
                }
            else:
                in_unit = all(0.0 <= v <= 1.0 for v in vals)
                scale = 100.0 if in_unit else 1.0
                mean_v = statistics.fmean(vals) * scale
                if n >= 2:
                    se = (statistics.stdev(vals) / math.sqrt(n)) * scale
                    lo = max(0.0, mean_v - _Z_95 * se) if in_unit else mean_v - _Z_95 * se
                    hi = min(100.0, mean_v + _Z_95 * se) if in_unit else mean_v + _Z_95 * se
                    has_ci = True
                else:
                    se, lo, hi = None, None, None
                row = {
                    "name": row_name,
                    "scorer": sname,
                    "accuracy_pct": round(mean_v, 4),
                    "lo": round(lo, 4) if lo is not None else None,
                    "hi": round(hi, 4) if hi is not None else None,
                    "stderr_pct": round(se, 4) if se is not None else None,
                    "n": n,
                }
            if model_name:
                row["model"] = model_name
            rows.append(row)

    # Fallback: use results.scores summary when per-sample entries are omitted
    if not rows:
        scores_list = results_obj.get("scores")
        if not isinstance(scores_list, list) or not scores_list:
            raise ExplainError(
                "Inspect AI log contained neither per-sample scores nor results.scores.",
                fix_hint="Ensure the Inspect AI JSON log has `samples` or `results.scores`.",
            )
        n_total_raw = (
            results_obj.get("completed_samples")
            or results_obj.get("total_samples")
            or dataset_meta.get("samples")
        )
        n_total = int(n_total_raw) if _is_num(n_total_raw) and int(n_total_raw) > 0 else None
        multi = len(scores_list) > 1
        for entry in scores_list:
            if not isinstance(entry, Mapping):
                continue
            sname = str(entry.get("name") or entry.get("scorer") or "score").strip()
            metrics = entry.get("metrics") if isinstance(entry.get("metrics"), Mapping) else {}
            acc_val: float | None = None
            se_val: float | None = None
            for mkey in ("accuracy", "pass_rate", "exact_match", "mean", "score", "f1"):
                mobj = metrics.get(mkey)
                raw_v = mobj.get("value") if isinstance(mobj, Mapping) else mobj
                if _is_num(raw_v):
                    acc_val = float(raw_v)
                    break
            if acc_val is None:
                for mkey, mobj in metrics.items():
                    if "stderr" in str(mkey).lower():
                        continue
                    raw_v = mobj.get("value") if isinstance(mobj, Mapping) else mobj
                    if _is_num(raw_v):
                        acc_val = float(raw_v)
                        break
            if acc_val is None:
                continue
            se_obj = metrics.get("stderr")
            se_raw = se_obj.get("value") if isinstance(se_obj, Mapping) else se_obj
            if _is_num(se_raw):
                se_val = float(se_raw)

            in_unit = 0.0 <= acc_val <= 1.0
            scale = 100.0 if in_unit else 1.0
            acc_pct = acc_val * scale
            lo: float | None = None
            hi: float | None = None
            if in_unit and n_total is not None:
                lo, hi = wilson_ci(acc_val * n_total, n_total, scale=100.0)
                has_wilson = True
                has_ci = True
            elif se_val is not None and se_val > 0:
                half = 1.96 * se_val * scale
                lo = max(0.0, acc_pct - half) if in_unit else acc_pct - half
                hi = min(100.0, acc_pct + half) if in_unit else acc_pct + half
                has_ci = True

            row_name = f"{task_name}/{sname}" if multi else task_name
            row = {
                "name": row_name,
                "scorer": sname,
                "accuracy_pct": round(acc_pct, 4),
                "lo": round(lo, 4) if lo is not None else None,
                "hi": round(hi, 4) if hi is not None else None,
                "stderr_pct": round(se_val * scale, 4) if se_val is not None else None,
                "n": n_total,
            }
            if model_name:
                row["model"] = model_name
            rows.append(row)

    if not rows:
        raise ExplainError(
            "Inspect AI log contained no parseable scorer accuracy values.",
            fix_hint="Expected `samples` with `scores` or `results.scores` with numeric metrics.",
        )

    error_label = "95% Wilson CI" if has_wilson else ("95% CI" if has_ci else None)
    primary_samples = (
        samples_by_scorer[scorer_order[0]] if scorer_order and scorer_order[0] in samples_by_scorer else {}
    )
    rec_params: dict[str, Any] = {
        "name": "name",
        "value": "accuracy_pct",
        "unit": "%",
        "sort": "desc",
    }
    if has_ci and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_ci and error_label) else ""
    recs = [
        {
            "kind": "compare",
            "reason": (
                f"Inspect AI eval {task_name!r} ({len(rows)} scorer(s)"
                + (f", n={rows[0]['n']}" if rows[0].get("n") else "")
                + (f", {error_label}" if error_label else "")
                + ")."
            ),
            "python": f'mint.compare(rows, name="name", value="accuracy_pct", unit="%", sort="desc"{err_py})',
            "cli_flags": '--name name --value accuracy_pct --unit "%" --sort desc',
            "params": rec_params,
        },
        {
            "kind": "table",
            "reason": f"Inspect AI eval scorecard ({len(rows)} row(s)).",
            "python": 'mint.table(rows, sort="-accuracy_pct")',
            "cli_flags": "--sort -accuracy_pct",
            "params": {"sort": "-accuracy_pct"},
        },
    ]
    return ToolDataset(
        format="inspect_ai",
        rows=rows,
        meta={
            "task": task_name,
            "model": model_name,
            "run_id": eval_meta.get("run_id"),
            "n_samples": len(primary_samples) if primary_samples else rows[0].get("n"),
            "samples": primary_samples,
            "samples_by_scorer": samples_by_scorer,
            "samples_by_item": samples_by_item,
        },
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit="%",
        higher_is_better=True,
        name_col="name",
        value_col="accuracy_pct",
        error_col="stderr_pct" if any(r.get("stderr_pct") is not None for r in rows) else None,
        lo_col="lo" if has_ci else None,
        hi_col="hi" if has_ci else None,
        error_label=error_label,
    )


def _pick_lm_eval_metric(task_metrics: Mapping[str, Any]) -> tuple[str, float, float | None] | None:
    chosen_key: str | None = None
    for cand in _LM_EVAL_METRIC_PRIORITY:
        if cand in task_metrics and _is_num(task_metrics[cand]):
            chosen_key = cand
            break
    if chosen_key is None:
        for k, v in task_metrics.items():
            k_str = str(k)
            if k_str == "alias" or "stderr" in k_str.lower():
                continue
            if _is_num(v):
                chosen_key = k_str
                break
    if chosen_key is None:
        return None
    val = float(task_metrics[chosen_key])
    if "," in chosen_key:
        base_m, flt = chosen_key.split(",", 1)
        se_key = f"{base_m}_stderr,{flt}"
    else:
        se_key = f"{chosen_key}_stderr"
    se_raw = task_metrics.get(se_key)
    se = float(se_raw) if _is_num(se_raw) and float(se_raw) >= 0 else None
    return chosen_key, val, se


def _parse_lm_eval(payload: Mapping[str, Any]) -> ToolDataset:
    results = payload["results"]
    n_samples_map = (
        payload.get("n-samples")
        if isinstance(payload.get("n-samples"), Mapping)
        else (payload.get("n_samples") if isinstance(payload.get("n_samples"), Mapping) else {})
    )
    cfg = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    model = str(cfg.get("model") or payload.get("model_name") or "").strip() or None
    model_args = str(cfg.get("model_args") or "").strip() or None

    raw_items: list[tuple[str, str, float, float | None, int | None]] = []
    for task_key, task_obj in results.items():
        if not isinstance(task_obj, Mapping):
            continue
        picked = _pick_lm_eval_metric(task_obj)
        if picked is None:
            continue
        mkey, val, se = picked
        n_entry = n_samples_map.get(task_key)
        n_val: int | None = None
        if isinstance(n_entry, Mapping):
            cand_n = n_entry.get("effective") if _is_num(n_entry.get("effective")) else n_entry.get("original")
            if _is_num(cand_n):
                n_val = int(cand_n)
        elif _is_num(n_entry):
            n_val = int(n_entry)
        raw_items.append((str(task_key).strip(), mkey, val, se, n_val))

    if not raw_items:
        raise ExplainError(
            "lm-evaluation-harness results.json contained no numeric task scores.",
            fix_hint="Expected `results` mapping task names to numeric metrics such as `acc,none`.",
        )

    is_unit_scale = all(0.0 <= item[2] <= 1.0 for item in raw_items)
    scale = 100.0 if is_unit_scale else 1.0
    val_col = "score_pct" if is_unit_scale else "score"
    se_col = "stderr_pct" if is_unit_scale else "stderr"
    unit = "%" if is_unit_scale else None

    rows: list[dict[str, Any]] = []
    has_ci = False
    for task_name, mkey, val, se, n_val in raw_items:
        scaled = val * scale
        lo: float | None = None
        hi: float | None = None
        se_scaled: float | None = None
        if se is not None:
            se_scaled = se * scale
            if se_scaled > 0:
                half = 1.96 * se_scaled
                lo = max(0.0, scaled - half) if is_unit_scale else scaled - half
                hi = min(100.0, scaled + half) if is_unit_scale else scaled + half
                has_ci = True
        row: dict[str, Any] = {
            "task": task_name,
            val_col: round(scaled, 4),
            "metric": mkey,
            se_col: round(se_scaled, 4) if se_scaled is not None else None,
            "lo": round(lo, 4) if lo is not None else None,
            "hi": round(hi, 4) if hi is not None else None,
            "n": n_val,
        }
        rows.append(row)

    error_label = "95% CI (±1.96 SE)" if has_ci else None
    rec_params: dict[str, Any] = {
        "name": "task",
        "value": val_col,
        "sort": "desc",
    }
    if unit:
        rec_params["unit"] = unit
    if has_ci and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label

    unit_py = f', unit="{unit}"' if unit else ""
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_ci and error_label) else ""
    unit_cli = f' --unit "{unit}"' if unit else ""
    recs = [
        {
            "kind": "compare",
            "reason": (
                f"lm-evaluation-harness results ({len(rows)} tasks"
                + (f", model={model}" if model else "")
                + (f", {error_label}" if error_label else "")
                + ")."
            ),
            "python": f'mint.compare(rows, name="task", value="{val_col}"{unit_py}, sort="desc"{err_py})',
            "cli_flags": f"--name task --value {val_col}{unit_cli} --sort desc",
            "params": rec_params,
        },
        {
            "kind": "table",
            "reason": f"lm-evaluation-harness scorecard ({len(rows)} tasks).",
            "python": f'mint.table(rows, bold_best=True, sort="-{val_col}")',
            "cli_flags": f"--sort -{val_col}",
            "params": {"bold_best": True, "sort": f"-{val_col}"},
        },
    ]
    return ToolDataset(
        format="lm_eval",
        rows=rows,
        meta={"tasks": len(rows), "model": model, "model_args": model_args},
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit=unit,
        higher_is_better=True,
        name_col="task",
        value_col=val_col,
        error_col=se_col if has_ci else None,
        lo_col="lo" if has_ci else None,
        hi_col="hi" if has_ci else None,
        error_label=error_label,
    )


def _short_model_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    return text.rsplit("/", 1)[-1] if "/" in text else text


def _parse_vllm_bench(payload: Any) -> ToolDataset:
    runs: list[Mapping[str, Any]]
    if isinstance(payload, list):
        runs = [r for r in payload if isinstance(r, Mapping)]
    elif isinstance(payload, Mapping) and not _is_vllm_run(payload):
        runs = []
        for wrap_key in ("runs", "results", "sweep", "benchmarks"):
            inner = payload.get(wrap_key)
            if isinstance(inner, list) and inner and all(_is_vllm_run(item) for item in inner):
                runs = list(inner)
                break
    elif isinstance(payload, Mapping):
        runs = [payload]
    else:
        runs = []

    if not runs:
        raise ExplainError(
            "vLLM benchmark JSON contained no valid benchmark runs.",
            fix_hint="Expected vLLM benchmark_serving.py output with latency/throughput fields.",
        )

    # Single vLLM run -> tidy latency breakdown table/compare
    if len(runs) == 1:
        run = runs[0]
        rows: list[dict[str, Any]] = []
        for key, label, grp in _VLLM_LATENCY_KEYS:
            if _is_num(run.get(key)):
                rows.append({"metric": label, "ms": round(float(run[key]), 4), "group": grp})

        if rows:
            rec_params: dict[str, Any] = {
                "name": "metric",
                "value": "ms",
                "unit": "ms",
                "sort": False,
            }
            recs = [
                {
                    "kind": "compare",
                    "reason": f"vLLM serving latency profile ({len(rows)} TTFT/TPOT/ITL metrics in ms).",
                    "python": 'mint.compare(rows, name="metric", value="ms", unit="ms", sort=False)',
                    "cli_flags": "--name metric --value ms --unit ms --sort false",
                    "params": rec_params,
                },
                {
                    "kind": "table",
                    "reason": "vLLM serving latency summary table.",
                    "python": "mint.table(rows)",
                    "cli_flags": "",
                    "params": {},
                },
            ]
            meta = {
                "is_sweep": False,
                "model_id": run.get("model_id"),
                "backend": run.get("backend"),
                "num_prompts": run.get("num_prompts"),
                "request_rate": run.get("request_rate"),
                "max_concurrency": run.get("max_concurrency"),
                "output_throughput": run.get("output_throughput"),
                "request_throughput": run.get("request_throughput"),
                "total_token_throughput": run.get("total_token_throughput"),
            }
            return ToolDataset(
                format="vllm_bench",
                rows=rows,
                meta=meta,
                recommended_kind="compare",
                recommended_params=rec_params,
                recommendations=recs,
                unit="ms",
                higher_is_better=False,
                name_col="metric",
                value_col="ms",
                error_col=None,
                lo_col=None,
                hi_col=None,
                error_label=None,
            )

        # Fallback: throughput-only single run
        tp_rows = [
            {"metric": k, "value": round(float(run[k]), 4)}
            for k in ("output_throughput", "total_token_throughput", "request_throughput")
            if _is_num(run.get(k))
        ]
        rec_params = {"name": "metric", "value": "value", "sort": "desc"}
        return ToolDataset(
            format="vllm_bench",
            rows=tp_rows,
            meta={"is_sweep": False, "model_id": run.get("model_id")},
            recommended_kind="compare",
            recommended_params=rec_params,
            recommendations=[
                {
                    "kind": "compare",
                    "reason": f"vLLM serving throughput metrics ({len(tp_rows)} metrics).",
                    "python": 'mint.compare(rows, name="metric", value="value", sort="desc")',
                    "cli_flags": "--name metric --value value --sort desc",
                    "params": rec_params,
                }
            ],
            unit="tok/s",
            higher_is_better=True,
            name_col="metric",
            value_col="value",
            error_col=None,
            lo_col=None,
            hi_col=None,
            error_label=None,
        )

    # Sweep / multi-run vLLM benchmark -> one row per run
    distinct_models = {str(r.get("model_id") or "") for r in runs if r.get("model_id")}
    distinct_conc = {r.get("max_concurrency") for r in runs if _is_num(r.get("max_concurrency"))}
    distinct_rate = {r.get("request_rate") for r in runs if _is_num(r.get("request_rate"))}
    seen_names: dict[str, int] = {}
    sweep_rows: list[dict[str, Any]] = []
    metric_cols_order = (
        "output_throughput",
        "request_throughput",
        "total_token_throughput",
        "mean_ttft_ms",
        "median_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "median_tpot_ms",
        "p99_tpot_ms",
        "mean_itl_ms",
        "p99_itl_ms",
        "request_rate",
        "max_concurrency",
    )
    present_cols = [c for c in metric_cols_order if any(_is_num(r.get(c)) for r in runs)]

    for idx, run in enumerate(runs, 1):
        if isinstance(run.get("name"), str) and run["name"].strip():
            base_nm = run["name"].strip()
        elif isinstance(run.get("label"), str) and run["label"].strip():
            base_nm = run["label"].strip()
        else:
            parts: list[str] = []
            short_m = _short_model_id(run.get("model_id"))
            if short_m and (len(distinct_models) > 1 or (len(distinct_conc) <= 1 and len(distinct_rate) <= 1)):
                parts.append(short_m)
            if len(distinct_conc) > 1 and _is_num(run.get("max_concurrency")):
                parts.append(f"c={int(run['max_concurrency'])}")
            elif len(distinct_rate) > 1 and _is_num(run.get("request_rate")):
                qps = float(run["request_rate"])
                qps_s = f"{qps:g}"
                parts.append(f"{qps_s} req/s")
            base_nm = " · ".join(parts) if parts else f"run {idx}"
        cnt = seen_names.get(base_nm, 0) + 1
        seen_names[base_nm] = cnt
        nm = base_nm if cnt == 1 else f"{base_nm} #{cnt}"

        row: dict[str, Any] = {"name": nm}
        if run.get("model_id"):
            row["model_id"] = str(run["model_id"])
        for col in present_cols:
            row[col] = round(float(run[col]), 4) if _is_num(run.get(col)) else None
        sweep_rows.append(row)

    lat_col = next(
        (c for c in ("p99_ttft_ms", "mean_ttft_ms", "p99_tpot_ms", "mean_tpot_ms") if c in present_cols),
        None,
    )
    tp_col = next(
        (c for c in ("output_throughput", "request_throughput", "total_token_throughput") if c in present_cols),
        None,
    )

    recs = []
    if len(sweep_rows) >= 3 and lat_col and tp_col:
        rel_params = {
            "x": lat_col,
            "y": tp_col,
            "names": "name",
            "frontier": True,
            "label_all": True,
        }
        recs.append(
            {
                "kind": "relate",
                "reason": f"vLLM serving Pareto frontier ({lat_col} vs {tp_col} across {len(sweep_rows)} runs).",
                "python": (
                    f'mint.relate("{lat_col}", "{tp_col}", data=rows, names="name", '
                    f'frontier=True, label_all=True, x_label="{lat_col}", y_label="{tp_col}")'
                ),
                "cli_flags": f"--x {lat_col} --y {tp_col} --names name --frontier --label-all",
                "params": rel_params,
            }
        )
    primary_val = tp_col or lat_col or present_cols[0]
    primary_hib = primary_val in _VLLM_THROUGHPUT_KEYS
    primary_unit = (
        "tok/s"
        if primary_val in {"output_throughput", "total_token_throughput"}
        else ("req/s" if primary_val == "request_throughput" else ("ms" if primary_val.endswith("_ms") else None))
    )
    cmp_params: dict[str, Any] = {
        "name": "name",
        "value": primary_val,
        "sort": "desc" if primary_hib else "asc",
    }
    if primary_unit:
        cmp_params["unit"] = primary_unit
    recs.append(
        {
            "kind": "compare",
            "reason": f"vLLM serving comparison by {primary_val} across {len(sweep_rows)} runs.",
            "python": (
                f'mint.compare(rows, name="name", value="{primary_val}"'
                + (f', unit="{primary_unit}"' if primary_unit else "")
                + f', sort="{cmp_params["sort"]}")'
            ),
            "cli_flags": (
                f"--name name --value {primary_val}"
                + (f' --unit "{primary_unit}"' if primary_unit else "")
                + f" --sort {cmp_params['sort']}"
            ),
            "params": cmp_params,
        }
    )
    recs.append(
        {
            "kind": "table",
            "reason": f"vLLM serving sweep scorecard ({len(sweep_rows)} runs).",
            "python": f'mint.table(rows, bold_best=True, sort="-{primary_val}")',
            "cli_flags": f"--sort -{primary_val}",
            "params": {"bold_best": True, "sort": f"-{primary_val}"},
        }
    )

    top_rec = recs[0]
    return ToolDataset(
        format="vllm_bench",
        rows=sweep_rows,
        meta={
            "is_sweep": True,
            "runs": len(sweep_rows),
            "models": sorted(distinct_models),
            "latency_col": lat_col,
            "throughput_col": tp_col,
        },
        recommended_kind=top_rec["kind"],
        recommended_params=top_rec["params"],
        recommendations=recs,
        unit=primary_unit,
        higher_is_better=primary_hib,
        name_col="name",
        value_col=primary_val,
        error_col=None,
        lo_col=None,
        hi_col=None,
        error_label=None,
    )


def _parse_hf_trainer(payload: Mapping[str, Any]) -> ToolDataset:
    log_history = payload["log_history"]
    train_pts: list[dict[str, Any]] = []
    eval_pts: list[dict[str, Any]] = []
    lr_pts: list[dict[str, Any]] = []
    grad_pts: list[dict[str, Any]] = []

    has_step = any(
        isinstance(e, Mapping)
        and _is_num(e.get("step"))
        and (_is_num(e.get("loss")) or _is_num(e.get("eval_loss")))
        for e in log_history
    )
    x_col = "step" if has_step else "epoch"

    for entry in log_history:
        if not isinstance(entry, Mapping):
            continue
        x_raw = entry.get(x_col)
        if not _is_num(x_raw):
            continue
        # Skip final summary row if it only holds train_runtime / train_loss
        if "train_runtime" in entry and not _is_num(entry.get("loss")) and not _is_num(entry.get("eval_loss")):
            continue
        x_val: int | float = int(x_raw) if x_col == "step" and float(x_raw).is_integer() else round(float(x_raw), 4)
        ep_val = round(float(entry["epoch"]), 4) if _is_num(entry.get("epoch")) else None
        lr_val = float(entry["learning_rate"]) if _is_num(entry.get("learning_rate")) else None
        gn_val = round(float(entry["grad_norm"]), 6) if _is_num(entry.get("grad_norm")) else None

        if _is_num(entry.get("loss")):
            pt: dict[str, Any] = {x_col: x_val, "loss": round(float(entry["loss"]), 6)}
            if ep_val is not None and x_col != "epoch":
                pt["epoch"] = ep_val
            if lr_val is not None:
                pt["learning_rate"] = lr_val
            if gn_val is not None:
                pt["grad_norm"] = gn_val
            train_pts.append(pt)
        if _is_num(entry.get("eval_loss")):
            pt = {x_col: x_val, "loss": round(float(entry["eval_loss"]), 6)}
            if ep_val is not None and x_col != "epoch":
                pt["epoch"] = ep_val
            eval_pts.append(pt)
        if lr_val is not None:
            lr_pts.append({x_col: x_val, "learning_rate": lr_val})
        if gn_val is not None:
            grad_pts.append({x_col: x_val, "grad_norm": gn_val})

    if not train_pts and not eval_pts:
        raise ExplainError(
            "HuggingFace trainer_state.json contained no step-level `loss` or `eval_loss` points.",
            fix_hint="Ensure `log_history` has entries with `step` (or `epoch`) and `loss`/`eval_loss`.",
        )

    both_splits = bool(train_pts and eval_pts)
    rows: list[dict[str, Any]] = []
    if both_splits:
        for pt in train_pts:
            rows.append({x_col: pt[x_col], "split": "train", "loss": pt["loss"], **{k: v for k, v in pt.items() if k not in {x_col, "loss"}}})
        for pt in eval_pts:
            rows.append({x_col: pt[x_col], "split": "eval", "loss": pt["loss"], **{k: v for k, v in pt.items() if k not in {x_col, "loss"}}})
        rows.sort(key=lambda r: (float(r[x_col]), 0 if r["split"] == "train" else 1))
        rec_params: dict[str, Any] = {"x": x_col, "series": "split", "y": "loss"}
        recs = [
            {
                "kind": "trend",
                "reason": (
                    f"HuggingFace training & eval loss curves ({len(train_pts)} train, "
                    f"{len(eval_pts)} eval points over {x_col})."
                ),
                "python": f'mint.trend("{x_col}", "split", y="loss", data=rows)',
                "cli_flags": f"--x {x_col} --series split --y loss",
                "params": rec_params,
            }
        ]
    else:
        rows = train_pts if train_pts else eval_pts
        rows.sort(key=lambda r: float(r[x_col]))
        split_label = "train" if train_pts else "eval"
        rec_params = {"x": x_col, "y": "loss"}
        recs = [
            {
                "kind": "trend",
                "reason": f"HuggingFace {split_label} loss curve ({len(rows)} points over {x_col}).",
                "python": f'mint.trend("{x_col}", y="loss", data=rows)',
                "cli_flags": f"--x {x_col} --y loss",
                "params": rec_params,
            }
        ]

    return ToolDataset(
        format="hf_trainer",
        rows=rows,
        meta={
            "x_col": x_col,
            "global_step": payload.get("global_step"),
            "epoch": payload.get("epoch"),
            "best_metric": payload.get("best_metric"),
            "max_steps": payload.get("max_steps"),
            "train_points": len(train_pts),
            "eval_points": len(eval_pts),
            "has_eval_loss": bool(eval_pts),
            "has_learning_rate": bool(lr_pts),
            "has_grad_norm": bool(grad_pts),
        },
        recommended_kind="trend",
        recommended_params=rec_params,
        recommendations=recs,
        unit=None,
        higher_is_better=False,
        name_col=x_col,
        value_col="loss",
        error_col=None,
        lo_col=None,
        hi_col=None,
        error_label=None,
    )


def _parse_eval_jsonl(records: Sequence[Mapping[str, Any]]) -> ToolDataset:
    if not records:
        raise ExplainError(
            "Per-item eval JSONL contained no records.",
            fix_hint="Expected JSONL lines with `id`/`task_id` and `passed`/`resolved`/`correct`/`score`.",
        )

    id_key = next(
        (k for k in _EVAL_ITEM_ID_KEYS if any(k in r and r[k] is not None for r in records)),
        None,
    )
    outcome_key = next(
        (
            k
            for k in _EVAL_OUTCOME_KEYS
            if any(k in r and _normalize_eval_outcome(r[k]) is not None for r in records)
        ),
        None,
    )
    if id_key is None or outcome_key is None:
        raise ExplainError(
            "Per-item eval JSONL missing item ID or outcome field.",
            fix_hint="Include `id`/`task_id` and `passed`/`resolved`/`correct`/`score` on each line.",
        )

    group_key = next(
        (k for k in _EVAL_GROUP_KEYS if any(isinstance(r.get(k), str) and r[k].strip() for r in records)),
        None,
    )
    cost_key = next(
        (k for k in ("cost_usd", "cost", "price_usd") if any(_is_num(r.get(k)) for r in records)),
        None,
    )
    lat_key = next(
        (k for k in ("latency_s", "duration_s", "latency_ms", "duration_ms") if any(_is_num(r.get(k)) for r in records)),
        None,
    )

    grouped_outcomes: dict[str, dict[str, list[float]]] = {}
    grouped_costs: dict[str, list[float]] = {}
    grouped_lats: dict[str, list[float]] = {}
    group_order: list[str] = []

    for idx, rec in enumerate(records):
        val = _normalize_eval_outcome(rec.get(outcome_key))
        if val is None:
            continue
        sid = str(rec.get(id_key) if rec.get(id_key) is not None else idx).strip()
        grp = str(rec.get(group_key)).strip() if (group_key and rec.get(group_key) is not None and str(rec.get(group_key)).strip()) else "overall"
        if grp not in grouped_outcomes:
            grouped_outcomes[grp] = {}
            grouped_costs[grp] = []
            grouped_lats[grp] = []
            group_order.append(grp)
        grouped_outcomes[grp].setdefault(sid, []).append(val)
        if cost_key and _is_num(rec.get(cost_key)):
            grouped_costs[grp].append(float(rec[cost_key]))
        if lat_key and _is_num(rec.get(lat_key)):
            grouped_lats[grp].append(float(rec[lat_key]))

    if not group_order:
        raise ExplainError(
            "Per-item eval JSONL contained no valid item outcomes.",
            fix_hint="Ensure outcome values are booleans, 0/1, or finite numbers.",
        )

    all_flat = [statistics.fmean(vs) for g in group_order for vs in grouped_outcomes[g].values()]
    all_binary = _is_binary_values(all_flat)
    in_unit = all(0.0 <= v <= 1.0 for v in all_flat)
    scale = 100.0 if (all_binary or in_unit) else 1.0
    name_col = group_key if group_key else "name"
    val_col = "pass_rate_pct" if all_binary else ("score_pct" if in_unit else "score")
    unit = "%" if (all_binary or in_unit) else None

    rows: list[dict[str, Any]] = []
    items_by_group: dict[str, dict[str, float]] = {}
    has_ci = False
    for grp in group_order:
        per_id = {sid: statistics.fmean(vs) for sid, vs in grouped_outcomes[grp].items()}
        items_by_group[grp] = per_id
        vals = list(per_id.values())
        n = len(vals)
        if all_binary:
            passed = sum(1 for v in vals if v >= 0.5)
            rate = 100.0 * passed / n
            lo, hi = wilson_ci(passed, n, scale=100.0)
            has_ci = True
            row: dict[str, Any] = {
                name_col: grp,
                val_col: round(rate, 4),
                "lo": round(lo, 4),
                "hi": round(hi, 4),
                "passed": passed,
                "n": n,
            }
        else:
            mean_v = statistics.fmean(vals) * scale
            if n >= 2:
                se = (statistics.stdev(vals) / math.sqrt(n)) * scale
                lo = max(0.0, mean_v - _Z_95 * se) if in_unit else mean_v - _Z_95 * se
                hi = min(100.0, mean_v + _Z_95 * se) if in_unit else mean_v + _Z_95 * se
                has_ci = True
            else:
                lo, hi = None, None
            row = {
                name_col: grp,
                val_col: round(mean_v, 4),
                "lo": round(lo, 4) if lo is not None else None,
                "hi": round(hi, 4) if hi is not None else None,
                "n": n,
            }
        if grouped_costs[grp]:
            row["mean_cost_usd"] = round(statistics.fmean(grouped_costs[grp]), 6)
            row["total_cost_usd"] = round(sum(grouped_costs[grp]), 6)
        if grouped_lats[grp]:
            lat_out = "mean_latency_ms" if lat_key and lat_key.endswith("_ms") else "mean_latency_s"
            row[lat_out] = round(statistics.fmean(grouped_lats[grp]), 4)
        rows.append(row)

    error_label = "95% Wilson CI" if all_binary else ("95% CI" if has_ci else None)
    rec_params: dict[str, Any] = {
        "name": name_col,
        "value": val_col,
        "sort": "desc",
    }
    if unit:
        rec_params["unit"] = unit
    if has_ci and error_label:
        rec_params["error"] = ("lo", "hi")
        rec_params["error_label"] = error_label

    unit_py = f', unit="{unit}"' if unit else ""
    err_py = f', error=("lo", "hi"), error_label="{error_label}"' if (has_ci and error_label) else ""
    unit_cli = f' --unit "{unit}"' if unit else ""
    recs: list[dict[str, Any]] = [
        {
            "kind": "compare",
            "reason": (
                f"Per-item eval JSONL aggregated across {len(rows)} group(s) "
                f"({len(records)} item records"
                + (f", {error_label}" if error_label else "")
                + ")."
            ),
            "python": f'mint.compare(rows, name="{name_col}", value="{val_col}"{unit_py}, sort="desc"{err_py})',
            "cli_flags": f"--name {name_col} --value {val_col}{unit_cli} --sort desc",
            "params": rec_params,
        }
    ]
    x_tradeoff = next(
        (c for c in ("mean_cost_usd", "mean_latency_s", "mean_latency_ms") if c in rows[0]),
        None,
    )
    if len(rows) >= 3 and x_tradeoff:
        recs.append(
            {
                "kind": "relate",
                "reason": f"Eval trade-off ({x_tradeoff} vs {val_col}) across {len(rows)} groups.",
                "python": (
                    f'mint.relate("{x_tradeoff}", "{val_col}", data=rows, names="{name_col}", '
                    f'frontier=True, label_all=True, x_label="{x_tradeoff}", y_label="{val_col}")'
                ),
                "cli_flags": f"--x {x_tradeoff} --y {val_col} --names {name_col} --frontier --label-all",
                "params": {
                    "x": x_tradeoff,
                    "y": val_col,
                    "names": name_col,
                    "frontier": True,
                    "label_all": True,
                },
            }
        )
    recs.append(
        {
            "kind": "table",
            "reason": f"Per-item eval summary table ({len(rows)} group(s)).",
            "python": f'mint.table(rows, sort="-{val_col}")',
            "cli_flags": f"--sort -{val_col}",
            "params": {"sort": f"-{val_col}"},
        }
    )

    items_meta: dict[str, Any] = (
        items_by_group[group_order[0]] if len(group_order) == 1 else items_by_group
    )
    return ToolDataset(
        format="eval_jsonl",
        rows=rows,
        meta={
            "id_key": id_key,
            "outcome_key": outcome_key,
            "group_key": group_key,
            "groups": len(rows),
            "total_records": len(records),
            "binary": all_binary,
            "items": items_meta,
            "items_by_group": items_by_group,
        },
        recommended_kind="compare",
        recommended_params=rec_params,
        recommendations=recs,
        unit=unit,
        higher_is_better=True,
        name_col=name_col,
        value_col=val_col,
        error_col=None,
        lo_col="lo" if has_ci else None,
        hi_col="hi" if has_ci else None,
        error_label=error_label,
    )


def _parse_json_payload(fmt: str, payload: Any, *, raw_times: bool = False) -> ToolDataset | None:
    if fmt == "hyperfine":
        return _parse_hyperfine(payload, raw_times=raw_times)
    if fmt == "pytest_benchmark":
        return _parse_pytest_benchmark(payload)
    if fmt == "github_actions":
        return _parse_github_actions(payload)
    if fmt == "chrome_trace":
        return _parse_chrome_trace(payload)
    if fmt == "k6":
        return _parse_k6(payload)
    if fmt == "esbuild_metafile":
        return _parse_esbuild_metafile(payload)
    if fmt == "inspect_ai":
        return _parse_inspect_ai(payload)
    if fmt == "lm_eval":
        return _parse_lm_eval(payload)
    if fmt == "vllm_bench":
        return _parse_vllm_bench(payload)
    if fmt == "hf_trainer":
        return _parse_hf_trainer(payload)
    return None


def try_load_tool_output(
    source: str | Path,
    *,
    raw_text: str | None = None,
    raw_times: bool = False,
) -> ToolDataset | None:
    """Attempt to detect and parse ``source`` as a SWE / AI-engineering tool output.

    Returns a :class:`ToolDataset` if recognized, or ``None`` for standard tabular files.
    """
    src = Path(source)
    if raw_text is None:
        if not src.exists():
            raise ExplainError(
                f"Data file {src} does not exist.",
                fix_hint="Check the file path and pass a supported data or tool output file.",
            )
        raw_text = src.read_text(encoding="utf-8-sig")

    fmt = detect_tool_format(src, raw_text=raw_text)
    if fmt is None:
        return None

    if fmt == "go_bench":
        return _parse_go_bench(raw_text)
    if fmt == "cargo_bench":
        return _parse_cargo_bench(raw_text)
    if fmt == "eval_jsonl":
        records = _parse_jsonl_records(raw_text)
        if records is None:
            return None
        return _parse_eval_jsonl(records)

    payload = json.loads(raw_text)
    return _parse_json_payload(fmt, payload, raw_times=raw_times)


def load_tool_output(
    source: str | Path,
    *,
    raw_times: bool = False,
) -> ToolDataset:
    """Load and normalize a SWE / AI-engineering tool output file into tidy rows + metadata.

    Raises :class:`ExplainError` if the file does not exist or is not a recognized
    tool output format.
    """
    ds = try_load_tool_output(source, raw_times=raw_times)
    if ds is None:
        raise ExplainError(
            f"Could not recognize {Path(source).name} as a supported SWE or AI tool output.",
            fix_hint=(
                "Supported tool formats: hyperfine JSON, pytest-benchmark JSON, "
                "go test -bench / cargo bench logs, GitHub Actions job timings, "
                "Chrome Trace JSON, k6 summary JSON, esbuild metafile JSON, "
                "Inspect AI JSON, lm-evaluation-harness results.json, "
                "vLLM benchmark_serving JSON, HuggingFace trainer_state.json, "
                "and per-item eval JSONL."
            ),
        )
    return ds
