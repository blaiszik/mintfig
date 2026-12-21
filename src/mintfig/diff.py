"""One-command benchmark & evaluation diff engine for mintfig.

Compares ``base`` vs ``head`` runs across any format supported by
:func:`mintfig.inspect_data.load_table_file` (``hyperfine``, ``pytest-benchmark``,
``go test -bench``, ``cargo bench``, ``k6``, ``esbuild``, CSV/TSV/JSON/JSONL),
flags noise via interval overlap, and builds a shippable ``mint.explain`` figure
plus terminal (<=72 col) and GitHub-Flavored Markdown summaries.
"""

from __future__ import annotations

import json
import math
import statistics
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._explain.core import ExplainError
from ._tabular import extract_records, is_tabular
from .ingest import (
    ToolDataset,
    _detect_json_format,
    _is_binary_values,
    _looks_like_eval_jsonl_records,
    _normalize_eval_outcome,
    _parse_eval_jsonl,
    _parse_json_payload,
    try_load_tool_output,
    wilson_ci,
)
from .inspect_data import load_table_file

__all__ = ["DiffResult", "diff", "diff_runs", "mcnemar_exact_pvalue", "paired_eval_diff"]

_NAME_COL_HINTS = (
    "name",
    "benchmark",
    "command",
    "model",
    "variant",
    "output",
    "task",
    "test",
    "service",
    "item",
    "stage",
    "id",
    "metric",
)
_AUX_NUM_COLS = frozenset(
    {"stddev", "stddev_s", "std", "err", "se", "ci", "lo", "hi", "min", "max", "n", "rounds", "iterations"}
)
_LOWER_IS_BETTER_HINTS = (
    "ms",
    "ns",
    "us",
    "_s",
    "sec",
    "time",
    "latency",
    "dur",
    "cost",
    "price",
    "usd",
    "loss",
    "err",
    "size",
    "bytes",
    "kb",
    "mb",
    "mem",
    "p50",
    "p90",
    "p95",
    "p99",
    "ttft",
)
_HIGHER_IS_BETTER_HINTS = (
    "score",
    "acc",
    "pass",
    "rate",
    "f1",
    "throughput",
    "rps",
    "qps",
    "tps",
    "ops",
    "speedup",
    "win",
    "gpqa",
    "swe",
    "aime",
    "resolved",
)
_LOWER_IS_BETTER_UNITS = frozenset({"s", "ms", "us", "µs", "ns", "ns/op", "b", "kb", "mb", "gb", "$", "usd"})


class DiffResult(dict):  # type: ignore[type-arg]
    """Result of :func:`diff_runs` (usable as both a dict and an object).

    Keys / attributes:
    ``explanation``, ``takeaway``, ``rows``, ``regressions``, ``improvements``,
    ``within_noise``, ``markdown``, ``text``, ``max_regression_pct``,
    ``metric``, ``unit``, ``higher_is_better``, ``base_label``, ``head_label``,
    ``unmatched_base``, ``unmatched_head``.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"DiffResult has no attribute {name!r}") from exc

    def to_json_dict(self, *, path: str | None = None) -> dict[str, Any]:
        """JSON-serializable summary of the diff (omits the Matplotlib Explanation object)."""
        exp = self.get("explanation")
        out: dict[str, Any] = {
            "schema_version": "0.2",
            "ok": bool(exp.ok) if exp is not None else True,
            "ship": bool(exp.ship) if exp is not None else True,
            "path": path or (str(exp.saved_path) if exp is not None and exp.saved_path else None),
            "takeaway": self["takeaway"],
            "metric": self["metric"],
            "unit": self["unit"],
            "higher_is_better": self["higher_is_better"],
            "base_label": self["base_label"],
            "head_label": self["head_label"],
            "max_regression_pct": self["max_regression_pct"],
            "regressions": self["regressions"],
            "improvements": self["improvements"],
            "within_noise": self["within_noise"],
            "unmatched_base": self["unmatched_base"],
            "unmatched_head": self["unmatched_head"],
            "rows": self["rows"],
            "facts": self.get("facts", []),
            "markdown": self["markdown"],
            "text": self["text"],
        }
        if self.get("paired") is not None:
            out["paired"] = self["paired"]
        return out


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def mcnemar_exact_pvalue(regressed: int, improved: int) -> float:
    """Exact two-sided McNemar test p-value via pure-Python binomial tail sum.

    Tests ``H0: P(pass->fail) == P(fail->pass) == 0.5`` on the discordant pair
    counts ``regressed`` (``pass->fail``) and ``improved`` (``fail->pass``) with
    zero external dependencies.
    """
    b = max(0, int(regressed))
    c = max(0, int(improved))
    n_d = b + c
    if n_d == 0:
        return 1.0
    k = min(b, c)
    if n_d <= 1000:
        tail_sum = sum(math.comb(n_d, i) for i in range(k + 1))
        return min(1.0, 2.0 * (tail_sum / (1 << n_d)))
    log_half_n = n_d * math.log(2.0)
    lg_n = math.lgamma(n_d + 1)
    tail = sum(
        math.exp(lg_n - math.lgamma(i + 1) - math.lgamma(n_d - i + 1) - log_half_n)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def _paired_newcombe_ci(
    both_pass: int,
    regressed: int,
    improved: int,
    both_fail: int,
    *,
    scale: float = 100.0,
) -> tuple[float, float]:
    """Newcombe Method 10 paired Wilson 95% CI for ``p_head - p_base``."""
    n = both_pass + regressed + improved + both_fail
    if n <= 0:
        return (0.0, 0.0)
    e, f, g, h = both_pass, regressed, improved, both_fail
    p1 = (e + f) / n
    p2 = (e + g) / n
    l1, u1 = wilson_ci(e + f, n, scale=1.0)
    l2, u2 = wilson_ci(e + g, n, scale=1.0)

    denom_sq = (e + f) * (g + h) * (e + g) * (f + h)
    if denom_sq <= 0:
        phi = 0.0
    else:
        num = e * h - f * g
        adj = max(0.0, abs(num) - 0.5 * n)
        phi = (adj if num >= 0 else -adj) / math.sqrt(denom_sq)

    d_lo = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    d_hi = math.sqrt(max(0.0, (u2 - p2) ** 2 - 2.0 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    delta = p2 - p1
    return (max(-1.0, delta - d_lo) * scale, min(1.0, delta + d_hi) * scale)


def _fmt_pvalue(p: float) -> str:
    if p < 0.0001:
        return f"{p:.2e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _extract_item_outcomes(obj: Any) -> dict[str, float] | None:
    """Normalize a paired-item mapping, wrapper dict, or sample list into ``{id: float}``."""
    if isinstance(obj, Mapping):
        for key in ("samples", "items"):
            if key in obj:
                inner = obj[key]
                res = _extract_item_outcomes(inner)
                if res:
                    return res
        # Flat {item_id: bool/int/float/score_str} mapping
        if obj:
            flat: dict[str, float] = {}
            ok = True
            for k, v in obj.items():
                norm = _normalize_eval_outcome(v)
                if norm is None:
                    ok = False
                    break
                flat[str(k)] = norm
            if ok and flat:
                return flat
        return None

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        out: dict[str, list[float]] = {}
        for idx, rec in enumerate(obj):
            if not isinstance(rec, Mapping):
                continue
            sid = None
            for id_k in ("id", "task_id", "instance_id", "sample_id", "item_id", "question_id", "problem_id", "example_id"):
                if rec.get(id_k) is not None and str(rec[id_k]).strip() != "":
                    sid = str(rec[id_k]).strip()
                    break
            if sid is None:
                continue
            val = None
            # Support Inspect AI nested scores dict as well as flat outcome keys
            scores_obj = rec.get("scores")
            if isinstance(scores_obj, Mapping):
                for sval in scores_obj.values():
                    raw = sval.get("value") if isinstance(sval, Mapping) else sval
                    val = _normalize_eval_outcome(raw)
                    if val is not None:
                        break
            if val is None:
                for ok_k in ("passed", "resolved", "correct", "is_correct", "success", "score", "value"):
                    if ok_k in rec:
                        raw = rec[ok_k]
                        if isinstance(raw, Mapping) and "value" in raw:
                            raw = raw["value"]
                        val = _normalize_eval_outcome(raw)
                        if val is not None:
                            break
            if val is not None:
                out.setdefault(sid, []).append(val)
        if out:
            return {sid: statistics.fmean(vals) for sid, vals in out.items()}
    return None


def paired_eval_diff(
    base_items: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    head_items: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
    scale_pct: bool = True,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compute item-level paired evaluation diff with exact two-sided McNemar test.

    Accepts flat ``{item_id: outcome}`` mappings, lists of item dicts (with ``id``/``task_id``
    and ``passed``/``resolved``/``correct``/``score``), or wrapper dicts carrying ``samples``/``items``.
    """
    b_map = _extract_item_outcomes(base_items)
    h_map = _extract_item_outcomes(head_items)
    if not b_map or not h_map:
        raise ExplainError(
            "paired_eval_diff() could not extract per-item outcomes from base and head.",
            fix_hint="Pass {id: bool/0/1} mappings or lists of {'id': ..., 'passed': ...} dicts.",
        )

    shared_ids = [sid for sid in b_map if sid in h_map]
    unmatched_base = [sid for sid in b_map if sid not in h_map]
    unmatched_head = [sid for sid in h_map if sid not in b_map]
    if not shared_ids:
        raise ExplainError(
            "No shared item IDs found for paired evaluation diff.",
            fix_hint=f"Base IDs: {list(b_map)[:5]!r}; Head IDs: {list(h_map)[:5]!r}.",
        )

    b_vals = [b_map[sid] for sid in shared_ids]
    h_vals = [h_map[sid] for sid in shared_ids]
    is_binary = _is_binary_values(b_vals) and _is_binary_values(h_vals)
    in_unit = all(0.0 <= v <= 1.0 for v in (*b_vals, *h_vals))
    scale = 100.0 if (scale_pct and (is_binary or in_unit)) else 1.0
    unit = "%" if scale == 100.0 else None

    both_pass = 0
    both_fail = 0
    regressed = 0
    improved = 0
    regressed_ids: list[str] = []
    improved_ids: list[str] = []

    for sid, bv, hv in zip(shared_ids, b_vals, h_vals):
        if is_binary or in_unit:
            bp = bv >= 0.5
            hp = hv >= 0.5
            if bp and hp:
                both_pass += 1
            elif (not bp) and (not hp):
                both_fail += 1
            elif bp and not hp:
                regressed += 1
                regressed_ids.append(sid)
            else:
                improved += 1
                improved_ids.append(sid)
        else:
            if hv < bv:
                regressed += 1
                regressed_ids.append(sid)
            elif hv > bv:
                improved += 1
                improved_ids.append(sid)
            else:
                both_pass += 1

    n_paired = len(shared_ids)
    base_rate = statistics.fmean(b_vals) * scale
    head_rate = statistics.fmean(h_vals) * scale
    delta = head_rate - base_rate
    if base_rate != 0:
        delta_pct: float | None = round((delta / abs(base_rate)) * 100.0, 2)
    elif head_rate == 0:
        delta_pct = 0.0
    else:
        delta_pct = None

    mcnemar_p = mcnemar_exact_pvalue(regressed, improved)
    if is_binary:
        ci_lo, ci_hi = _paired_newcombe_ci(both_pass, regressed, improved, both_fail, scale=scale)
        ci_method = "Newcombe paired Wilson 95% CI"
    else:
        diffs = [(hv - bv) * scale for bv, hv in zip(b_vals, h_vals)]
        if n_paired >= 2:
            se = statistics.stdev(diffs) / math.sqrt(n_paired)
            ci_lo = delta - 1.959963984540054 * se
            ci_hi = delta + 1.959963984540054 * se
        else:
            ci_lo, ci_hi = delta, delta
        ci_method = "Paired normal 95% CI"

    significant = mcnemar_p < alpha
    if regressed == 0 and improved == 0 and abs(delta) <= 1e-12:
        status = "unchanged"
    elif not significant:
        status = "noise"
    else:
        is_reg = (delta < 0) if higher_is_better else (delta > 0)
        status = "regression" if is_reg else "improvement"

    delta_unit = "pp" if unit == "%" else (unit or "")
    delta_suffix = f" {delta_unit}" if delta_unit else ""
    facts = [
        (
            f"Paired items (n={n_paired}): {both_pass} both pass, {both_fail} both fail, "
            f"{improved} improved (fail→pass), {regressed} regressed (pass→fail)."
        ),
        (
            f"Paired delta: {delta:+.2f}{delta_suffix} "
            f"(95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}]{delta_suffix}, "
            f"exact two-sided McNemar p={_fmt_pvalue(mcnemar_p)}; "
            f"{'significant' if significant else 'within noise'} at α={alpha:g})."
        ),
    ]

    return {
        "n_paired": n_paired,
        "unmatched_base": unmatched_base,
        "unmatched_head": unmatched_head,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "regressed": regressed,
        "improved": improved,
        "regressed_ids": regressed_ids,
        "improved_ids": improved_ids,
        "base_rate": round(base_rate, 4),
        "head_rate": round(head_rate, 4),
        "delta": round(delta, 4),
        "delta_pct": delta_pct,
        "delta_ci_lo": round(ci_lo, 4),
        "delta_ci_hi": round(ci_hi, 4),
        "ci_method": ci_method,
        "mcnemar_p": mcnemar_p,
        "alpha": alpha,
        "significant": significant,
        "status": status,
        "unit": unit,
        "binary": is_binary,
        "facts": facts,
    }


def _count_text(value: float, minus: str = "\N{MINUS SIGN}", *, signed: bool = False) -> str:
    """Whole counts as ``24``; signed ones as ``+9`` / ``−21`` (never ``-0``)."""
    rounded = round(value)
    if rounded == 0:
        return "0"
    if rounded < 0:
        return f"{minus}{abs(rounded):,}"
    return f"+{rounded:,}" if signed else f"{rounded:,}"


def _p_text(p: float) -> str:
    """Exact p-value at two significant figures, ``p < 0.0001`` below that."""
    if p < 0.0001:
        return "p < 0.0001"
    if p >= 0.995:
        return "p = 1"
    return f"p = {p:.2g}" if p < 0.1 else f"p = {p:.2f}"


def flip_ledger(
    base: str,
    head: str,
    *,
    gained: int,
    lost: int,
    both: int,
    neither: int,
    noun: str = "items",
    title: str | None = None,
    label: str | None = None,
) -> Any:
    """Paired flip ledger: the items two runs disagree on, drawn as opposed bars.

    ``gained`` items only ``head`` passes extend right in the accent; ``lost`` items
    only ``base`` passes extend left in a quiet neutral; the bottom row is the net
    change with its Newcombe paired 95% interval on the same count axis, so a whisker
    that crosses zero reads as "within noise". ``both`` and ``neither`` (the items
    the runs agree on) are context, named in the measure line. The exact McNemar p
    and the interval are computed here from the four counts.
    """
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    from ._explain.core import PT_TO_MM, Panel, _bare_axes, _plain
    from ._explain.marks import tag as tag_mark

    counts = {"gained": gained, "lost": lost, "both": both, "neither": neither}
    for key, val in counts.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0 or int(val) != val:
            raise ExplainError(
                f"flip_ledger({key}={val!r}) must be a whole count >= 0.",
                fix_hint="Pass the paired counts from mintfig.diff.paired_eval_diff().",
            )
    g, lo_n, bp, bf = int(gained), int(lost), int(both), int(neither)
    n = g + lo_n + bp + bf
    if n <= 0:
        raise ExplainError(
            "flip_ledger() needs at least one paired item.",
            fix_hint="Pass gained=, lost=, both= and neither= counts that sum to the item count.",
        )
    base_s, head_s = str(base).strip(), str(head).strip()
    if not base_s or not head_s or base_s == head_s:
        raise ExplainError(
            "flip_ledger(base, head) needs two different run names.",
            fix_hint="Name each run by its model or version, e.g. flip_ledger('v1.4', 'v1.5', ...).",
        )
    noun_s = str(noun).strip() or "items"
    p_value = mcnemar_exact_pvalue(lo_n, g)
    ci_lo_pct, ci_hi_pct = _paired_newcombe_ci(bp, lo_n, g, bf, scale=100.0)
    net = g - lo_n
    ci_lo, ci_hi = ci_lo_pct * n / 100.0, ci_hi_pct * n / 100.0
    delta_pp = 100.0 * net / n
    agree = bp + bf
    measure = label or (
        f"{noun_s.capitalize()} only one run passes; the other {agree:,} agree, "
        f"{bp:,} both pass and {bf:,} both fail"
    )
    rows = [f"Only {head_s}", f"Only {base_s}", "Net change"]
    facts = [
        (
            f"{head_s} gains {g} {noun_s} and loses {lo_n} against {base_s} "
            f"on {n} paired {noun_s}; {bp} both pass, {bf} both fail."
        ),
        (
            f"Net change {net:+d} {noun_s} ({delta_pp:+.1f} pp), Newcombe paired 95% CI "
            f"{ci_lo:+.1f} to {ci_hi:+.1f} {noun_s}; exact McNemar {_p_text(p_value)}."
        ),
    ]
    # "gains 24", "loses 30" read as changes with a direction: stated as signed differences.
    quantities = [
        {"name": "gains", "aliases": ["gained", "gain", "wins"], "value": g,
         "provenance": "computed", "how": "difference"},
        {"name": "loses", "aliases": ["lost", "loss"], "value": -lo_n,
         "provenance": "computed", "how": "difference"},
        {"name": "net change", "aliases": ["net"], "value": net,
         "provenance": "computed", "how": "difference"},
        {"name": "disagree", "aliases": ["flip", "flips", "discordant"], "value": g + lo_n,
         "provenance": "computed", "how": "value"},
        {"name": "McNemar p", "aliases": ["p"], "value": p_value, "provenance": "computed", "how": "value"},
    ]  # fmt: skip

    def _height_mm(_w: float, _m: Any, _s: Any, _t: Any) -> float:
        return 30.0

    def _draw(ctx: Any, ax: Any) -> None:
        sz, theme = ctx.sizes, ctx.theme
        minus = theme.minus_sign
        head_col = ctx.colors.get(head_s) or ctx.default_color
        base_col = theme.context_line
        _bare_axes(ax)
        ax.set_ylim(2.55, -0.6)
        readout = (
            f"{_count_text(net, minus, signed=True)} {noun_s}, 95% CI "
            f"{_count_text(ci_lo, minus, signed=True)} to {_count_text(ci_hi, minus, signed=True)}"
        )
        # Room inside the axes for the labels beside the bar ends and the interval, so
        # nothing runs into the row names: solve the limits for the label widths (pt).
        m = ctx.measure
        cell_pt = ctx.cell_width_mm * sz.scale / PT_TO_MM
        names_pt = max(m.width_pt(r, sz.body, "bold") for r in rows) + 8.0
        axes_pt = max(cell_pt - names_pt, 60.0)
        left_pt = m.width_pt(f"{lo_n:,}", sz.body) + 7.0
        right_g_pt = m.width_pt(f"{g:,}", sz.body, "bold") + 7.0
        right_ci_pt = m.width_pt(_plain(readout, theme), sz.small) + 9.0
        lo_x, hi_x = min(-float(lo_n), ci_lo, 0.0), max(float(g), ci_hi, 0.0)
        x0, x1 = lo_x, hi_x
        # The interval readout sits on the side of the whisker away from zero, so the zero
        # line never strikes it: left of an interval wholly below zero, else right.
        ci_left = ci_hi < 0.0
        for _ in range(8):
            per_pt = (x1 - x0) / axes_pt
            x0 = min(-float(lo_n) - left_pt * per_pt, ci_lo - (right_ci_pt if ci_left else 4.0) * per_pt, lo_x)
            x1 = max(float(g) + right_g_pt * per_pt, ci_hi + (4.0 if ci_left else right_ci_pt) * per_pt, hi_x)
        ax.set_xlim(x0, x1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10], integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _count_text(v, minus, signed=True)))
        ax.tick_params(axis="x", length=0, labelsize=sz.small, labelcolor=theme.muted, pad=3)
        if theme.grid_style != "none" and theme.grid_lw > 0:
            ax.grid(axis="x", color=theme.grid, linestyle=theme.grid_style, linewidth=theme.grid_lw)
        ax.set_axisbelow(True)
        ax.axvline(0.0, color=theme.ink, linewidth=0.9 * sz.scale, zorder=1.5)

        bar_h = 0.62
        g_bar = ax.barh([0.0], [float(g)], height=bar_h, color=head_col, linewidth=0, zorder=2)
        l_bar = ax.barh([1.0], [-float(lo_n)], height=bar_h, color=base_col, linewidth=0, zorder=2)
        tag_mark(ctx, g_bar.patches[0], name=rows[0], value=g, unit=noun_s)
        tag_mark(ctx, l_bar.patches[0], name=rows[1], value=lo_n, unit=noun_s)

        pad_pt = 4.0
        ax.annotate(
            _plain(f"{g:,}", theme), (float(g), 0.0), xytext=(pad_pt, 0.0),
            textcoords="offset points", ha="left", va="center", fontsize=sz.body,
            fontweight="bold", color=ctx.text_color(head_col), annotation_clip=False,
        )  # fmt: skip
        ax.annotate(
            _plain(f"{lo_n:,}", theme), (-float(lo_n), 1.0), xytext=(-pad_pt, 0.0),
            textcoords="offset points", ha="right", va="center", fontsize=sz.body,
            color=theme.ink, annotation_clip=False,
        )  # fmt: skip

        cap = 0.13
        ax.hlines([2.0], [ci_lo], [ci_hi], color=theme.ink, linewidth=1.15 * sz.scale, zorder=3)
        ax.vlines([ci_lo, ci_hi], 2.0 - cap, 2.0 + cap, color=theme.ink, linewidth=1.0 * sz.scale, zorder=3)
        dot = ax.scatter(
            [float(net)], [2.0], s=(5.4 * sz.scale) ** 2, color=theme.ink,
            edgecolor=theme.background, linewidth=0.6 * sz.scale, zorder=4,
        )  # fmt: skip
        tag_mark(ctx, dot, name=rows[2], value=net, lo=ci_lo, hi=ci_hi, n=n, unit=noun_s)
        ax.annotate(
            _plain(readout, theme), (ci_lo if ci_left else ci_hi, 2.0),
            xytext=(-6.0 if ci_left else 6.0, 0.0), textcoords="offset points",
            ha="right" if ci_left else "left", va="center", fontsize=sz.small, color=theme.ink,
            annotation_clip=False,
        )  # fmt: skip

        ax.set_yticks([0.0, 1.0, 2.0], [_plain(r, theme) for r in rows])
        ax.tick_params(axis="y", length=0, labelsize=sz.body, labelcolor=theme.ink, pad=6)
        labels = ax.get_yticklabels()
        labels[0].set_fontweight("bold")
        labels[0].set_color(ctx.text_color(head_col))
        labels[2].set_color(theme.muted)

    spec = {
        "base": base_s,
        "head": head_s,
        "gained": g,
        "lost": lo_n,
        "both": bp,
        "neither": bf,
        "noun": noun_s if noun_s != "items" else None,
        "title": title,
        "label": label,
    }
    return Panel(
        kind="diff.flip_ledger",
        title=title,
        label=measure,
        unit=None,
        spec=spec,
        facts=facts,
        describe=f"Paired flip ledger: {head_s} against {base_s} on {n} {noun_s}",
        _height_mm=_height_mm,
        _draw=_draw,
        color_items=(head_s, base_s),
        color_focus=(head_s,),
        color_mode="highlight",
        color_baseline=base_s,
        emphasis_given=True,
        quantities=quantities,
        alt_facts=facts,
    )


def _register_flip_ledger() -> None:
    from ._explain.layout import _BUILDERS, register_kind

    if "diff.flip_ledger" not in _BUILDERS:
        register_kind("diff.flip_ledger", flip_ledger, positional=("base", "head"))


_register_flip_ledger()


_ALL_ITEMS = "All items"
_RUN_LABEL_KEYS = ("model", "label", "run", "model_name")


def _run_label(payload: Mapping[str, Any]) -> str | None:
    """The run's own name in a wrapper dict (``{"model": "Claude 4.6 Opus", "items": ...}``)."""
    for key in _RUN_LABEL_KEYS:
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _human_metric(metric_col: str) -> str:
    """A reader's name for a column: ``pass_rate_pct`` -> ``Pass rate``, ``ns_per_op`` -> ``ns per op``."""
    words = [w for w in str(metric_col).replace("-", "_").split("_") if w]
    while len(words) > 1 and words[-1].lower() in {"pct", "percent", "ms", "s", "sec", "us", "ns", "usd", "kb", "mb"}:
        words.pop()
    text = " ".join(words) or str(metric_col)
    if text.lower() in {"kb", "mb", "gb"}:
        return text.upper()
    if text[:1].islower() and not (len(words) > 1 and words[0].lower() in {"ns", "ms", "us"}):
        text = text[:1].upper() + text[1:]
    return text


def _coerce_paired_item_dataset(payload: Mapping[str, Any], fallback_label: str) -> ToolDataset | None:
    """Turn a JSON dict carrying ``samples`` or ``items`` into a ToolDataset with Wilson CI."""
    if "samples" not in payload and "items" not in payload:
        return None
    item_map = _extract_item_outcomes(payload)
    if not item_map:
        return None
    vals = list(item_map.values())
    n = len(vals)
    is_bin = _is_binary_values(vals)
    in_unit = all(0.0 <= v <= 1.0 for v in vals)
    scale = 100.0 if (is_bin or in_unit) else 1.0
    row_name = (
        str(
            payload.get("task") or payload.get("benchmark") or payload.get("name") or _ALL_ITEMS
        ).strip()
        or _ALL_ITEMS
    )
    if is_bin:
        passed = sum(1 for v in vals if v >= 0.5)
        rate = 100.0 * passed / n
        lo, hi = wilson_ci(passed, n, scale=100.0)
        row = {
            "name": row_name,
            "pass_rate_pct": round(rate, 4),
            "lo": round(lo, 4),
            "hi": round(hi, 4),
            "passed": passed,
            "n": n,
        }
        val_col = "pass_rate_pct"
        err_label: str | None = "95% Wilson CI"
    else:
        mean_v = statistics.fmean(vals) * scale
        if n >= 2:
            se = (statistics.stdev(vals) / math.sqrt(n)) * scale
            lo = max(0.0, mean_v - 1.959963984540054 * se) if in_unit else mean_v - 1.959963984540054 * se
            hi = min(100.0, mean_v + 1.959963984540054 * se) if in_unit else mean_v + 1.959963984540054 * se
            err_label = "95% CI"
        else:
            lo, hi, err_label = None, None, None
        val_col = "score_pct" if in_unit else "score"
        row = {
            "name": row_name,
            val_col: round(mean_v, 4),
            "lo": round(lo, 4) if lo is not None else None,
            "hi": round(hi, 4) if hi is not None else None,
            "n": n,
        }
    return ToolDataset(
        format="paired_eval",
        rows=[row],
        meta={"items": item_map, "items_by_group": {row_name: item_map}, "label": fallback_label},
        recommended_kind="compare",
        recommended_params={"name": "name", "value": val_col},
        recommendations=[],
        unit="%" if scale == 100.0 else None,
        higher_is_better=True,
        name_col="name",
        value_col=val_col,
        error_col=None,
        lo_col="lo" if err_label else None,
        hi_col="hi" if err_label else None,
        error_label=err_label,
    )


def _extract_paired_maps_from_tool(tool_ds: ToolDataset | None) -> tuple[dict[str, float] | None, dict[str, dict[str, float]]]:
    """Return ``(flat_items_or_none, by_item_name_map)`` from a ToolDataset."""
    if tool_ds is None:
        return None, {}
    meta = tool_ds.get("meta")
    if not isinstance(meta, Mapping):
        return None, {}
    by_item: dict[str, dict[str, float]] = {}
    for map_key in ("samples_by_item", "items_by_group", "samples_by_scorer"):
        raw = meta.get(map_key)
        if isinstance(raw, Mapping):
            for grp, sub in raw.items():
                if isinstance(sub, Mapping) and sub and all(_is_num(v) for v in sub.values()):
                    by_item[str(grp)] = {str(k): float(v) for k, v in sub.items()}
            if by_item:
                break
    flat: dict[str, float] | None = None
    for flat_key in ("samples", "items"):
        raw_flat = meta.get(flat_key)
        if isinstance(raw_flat, Mapping) and raw_flat and all(_is_num(v) for v in raw_flat.values()):
            flat = {str(k): float(v) for k, v in raw_flat.items()}
            break
    if flat is None and len(by_item) == 1:
        flat = next(iter(by_item.values()))
    return flat, by_item


def _load_input(
    src: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any] | Any,
    fallback_label: str,
) -> tuple[list[dict[str, Any]], ToolDataset | None, str]:
    if isinstance(src, (str, Path)):
        p = Path(src)
        tool_ds = try_load_tool_output(p)
        if tool_ds is not None:
            return list(tool_ds["rows"]), tool_ds, p.stem
        if p.suffix.lower() == ".json":
            try:
                raw_payload = json.loads(p.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                raw_payload = None
            if isinstance(raw_payload, Mapping):
                own_label = _run_label(raw_payload) or p.stem
                paired_ds = _coerce_paired_item_dataset(raw_payload, own_label)
                if paired_ds is not None:
                    return list(paired_ds["rows"]), paired_ds, own_label
        rows = load_table_file(p)
        return rows, None, p.stem
    if isinstance(src, Mapping):
        own_label = _run_label(src) or fallback_label
        fmt = _detect_json_format(src)
        if fmt is not None:
            tool_ds = _parse_json_payload(fmt, src)
            if tool_ds is not None:
                return list(tool_ds["rows"]), tool_ds, own_label
        paired_ds = _coerce_paired_item_dataset(src, own_label)
        if paired_ds is not None:
            return list(paired_ds["rows"]), paired_ds, own_label
        if src and all(_is_num(v) for v in src.values()):
            return [{"name": str(k), "value": float(v)} for k, v in src.items()], None, fallback_label
        raise ExplainError(
            f"diff_runs({fallback_label}) received a dict that is not a flat name->number mapping.",
            fix_hint="Pass a file path, list of row dicts, {samples/items: ...}, or {name: value} mapping.",
        )
    if isinstance(src, Sequence) and not isinstance(src, (str, bytes, bytearray)) and _looks_like_eval_jsonl_records(src):
        tool_ds = _parse_eval_jsonl(src)
        return list(tool_ds["rows"]), tool_ds, fallback_label
    if is_tabular(src):
        _, rows = extract_records(src, what=f"diff_runs({fallback_label})")
        return rows, None, fallback_label
    raise ExplainError(
        f"diff_runs({fallback_label}) expected a file path, list of dicts, or mapping; got {type(src).__name__}.",
        fix_hint="Pass two benchmark/eval files or row lists, e.g. diff_runs('base.json', 'head.json').",
    )


def _disambiguate_labels(
    base: Any, head: Any, base_label: str, head_label: str
) -> tuple[str, str]:
    if base_label != head_label:
        # Positional placeholders read as titles, never as lowercase auto-labels.
        return {"base": "Base"}.get(base_label, base_label), {"head": "Head"}.get(head_label, head_label)
    if isinstance(base, (str, Path)) and isinstance(head, (str, Path)):
        bp, hp = Path(base), Path(head)
        if bp.parent.name and hp.parent.name and bp.parent.name != hp.parent.name:
            return bp.parent.name, hp.parent.name
    return "Base", "Head"


def _infer_unit(metric_col: str, tool_ds: ToolDataset | None) -> str | None:
    if tool_ds is not None and tool_ds.get("unit"):
        return str(tool_ds["unit"])
    low = metric_col.lower()
    if low == "ns_per_op" or low.endswith("_ns"):
        return "ns/op"
    if low.endswith("_ms") or low == "ms":
        return "ms"
    if low.endswith("_s") or low in {"sec", "seconds"}:
        return "s"
    if low == "kb" or low.endswith("_kb"):
        return "KB"
    if low == "bytes":
        return "B"
    if low.endswith("_pct") or "pct" in low or "percent" in low:
        return "%"
    return None


def _infer_higher_is_better(
    metric_col: str, unit: str | None, tool_ds: ToolDataset | None
) -> bool:
    if tool_ds is not None and tool_ds.get("higher_is_better") is not None:
        return bool(tool_ds["higher_is_better"])
    low = metric_col.lower()
    if any(h in low for h in _HIGHER_IS_BETTER_HINTS):
        return True
    if any(h in low for h in _LOWER_IS_BETTER_HINTS):
        return False
    return not (unit and unit.strip().lower() in _LOWER_IS_BETTER_UNITS)


def _pick_columns(
    base_rows: Sequence[Mapping[str, Any]],
    head_rows: Sequence[Mapping[str, Any]],
    *,
    name: str | None,
    metric: str | None,
    tool_ds: ToolDataset | None,
) -> tuple[str, str, tuple[str, str] | None, str | None, str | None]:
    base_cols = list(dict.fromkeys(str(k) for r in base_rows for k in r))
    head_cols = {k for r in head_rows for k in r}
    shared_cols = [c for c in base_cols if c in head_cols]
    if not shared_cols:
        raise ExplainError(
            "Base and head inputs have no shared columns.",
            fix_hint=f"Base columns: {base_cols[:8]!r}; Head columns: {sorted(head_cols)[:8]!r}.",
        )

    def _col_numeric(col: str) -> bool:
        vals = [r.get(col) for r in (*base_rows, *head_rows) if r.get(col) is not None]
        return bool(vals) and all(_is_num(v) for v in vals)

    num_cols = [c for c in shared_cols if _col_numeric(c)]
    cat_cols = [c for c in shared_cols if c not in num_cols]

    # Name column
    if name is not None:
        if name not in shared_cols:
            raise ExplainError(
                f"diff_runs(name={name!r}) column not found in both inputs.",
                fix_hint=f"Shared columns: {shared_cols!r}.",
            )
        name_col = name
    elif tool_ds is not None and tool_ds.get("name_col") in shared_cols:
        name_col = str(tool_ds["name_col"])
    else:
        name_col = next(
            (c for c in cat_cols if c.lower() in _NAME_COL_HINTS),
            cat_cols[0] if cat_cols else shared_cols[0],
        )

    # Metric column
    if metric is not None:
        if metric not in shared_cols:
            raise ExplainError(
                f"diff_runs(metric={metric!r}) column not found in both inputs.",
                fix_hint=f"Shared numeric columns: {num_cols!r}.",
            )
        metric_col = metric
    elif tool_ds is not None and tool_ds.get("value_col") in num_cols:
        metric_col = str(tool_ds["value_col"])
    else:
        primary_nums = [
            c for c in num_cols if c != name_col and c.lower() not in _AUX_NUM_COLS
        ]
        # Prefer kb over bytes if both exist
        if "kb" in primary_nums and "bytes" in primary_nums:
            metric_col = "kb"
        elif primary_nums:
            metric_col = primary_nums[0]
        elif num_cols:
            metric_col = num_cols[0]
        else:
            raise ExplainError(
                "No shared numeric metric column found between base and head.",
                fix_hint=f"Shared columns: {shared_cols!r}. Pass metric='<col>' explicitly.",
            )

    # Interval / error columns (only attach when metric matches the tool's primary metric or generic lo/hi)
    lo_hi: tuple[str, str] | None = None
    err_col: str | None = None
    error_label: str | None = None

    use_default_err = metric is None or (tool_ds is not None and metric == tool_ds.get("value_col"))
    if use_default_err:
        if tool_ds is not None and tool_ds.get("lo_col") in shared_cols and tool_ds.get("hi_col") in shared_cols:
            lo_hi = (str(tool_ds["lo_col"]), str(tool_ds["hi_col"]))
            error_label = tool_ds.get("error_label")
        elif "lo" in shared_cols and "hi" in shared_cols:
            lo_hi = ("lo", "hi")
            error_label = "interval"

        if tool_ds is not None and tool_ds.get("error_col") in shared_cols:
            err_col = str(tool_ds["error_col"])
            error_label = error_label or tool_ds.get("error_label") or "±1 s.d."
        else:
            for cand in ("stddev_s", "stddev", "std", "err", "se"):
                if cand in shared_cols and cand != metric_col:
                    err_col = cand
                    error_label = error_label or ("±1 s.d." if "std" in cand else "±err")
                    break

    return name_col, metric_col, lo_hi, err_col, error_label


def _extract_interval(
    row: Mapping[str, Any],
    val: float,
    lo_hi: tuple[str, str] | None,
    err_col: str | None,
) -> tuple[float, float] | None:
    if lo_hi is not None:
        lo_raw, hi_raw = row.get(lo_hi[0]), row.get(lo_hi[1])
        if _is_num(lo_raw) and _is_num(hi_raw):
            lo, hi = float(lo_raw), float(hi_raw)
            if hi > lo:
                return (lo, hi)
    if err_col is not None:
        err_raw = row.get(err_col)
        if _is_num(err_raw) and float(err_raw) > 0:
            e = float(err_raw)
            lo = max(0.0, val - e) if val >= 0 else val - e
            return (lo, val + e)
    return None


def _fmt_num(val: float, unit: str | None = None) -> str:
    mag = abs(val)
    if mag == 0:
        s = "0"
    elif mag >= 1000:
        s = f"{val:,.0f}" if abs(val - round(val)) < 1e-6 else f"{val:,.1f}"
    elif mag >= 10:
        s = f"{val:.1f}".rstrip("0").rstrip(".")
    elif mag >= 1:
        s = f"{val:.2f}".rstrip("0").rstrip(".")
    elif mag >= 0.01:
        s = f"{val:.3f}".rstrip("0").rstrip(".")
    else:
        s = f"{val:.4g}"
    if not unit:
        return s
    if unit == "%":
        return f"{s}%"
    if unit == "$":
        return f"-${s[1:]}" if s.startswith("-") else f"${s}"
    return f"{s} {unit}"


def _fmt_signed(val: float, unit: str | None = None) -> str:
    prefix = "+" if val > 0 else ("-" if val < 0 else "")
    body = _fmt_num(abs(val), unit)
    return f"{prefix}{body}"


def _fmt_pct(pct: float | None) -> str:
    if pct is None or not math.isfinite(pct):
        return "n/a"
    if abs(pct) < 0.05:
        return "0.0%"
    sign = "+" if pct > 0 else ""
    return f"{sign}{pct:.1f}%"


def _auto_takeaway(
    rows: list[dict[str, Any]],
    regressions: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    within_noise: list[dict[str, Any]],
    *,
    metric_col: str,
    unit: str | None,
    higher_is_better: bool,
    base_label: str,
    head_label: str,
) -> str:
    # One claim, at most two numbers, no parentheses (the headline rules of mint.explain).
    if regressions:
        worst = regressions[0]
        pct = worst["delta_pct"]
        pct_s = f"{abs(pct):.1f}%" if pct is not None else _fmt_signed(worst["delta"], unit)
        verb = "dropped" if higher_is_better else "regressed"
        extra = f", the worst of {len(regressions)} regressions" if len(regressions) > 1 else ""
        return f"{worst['name']} {verb} {pct_s} from {base_label} to {head_label}{extra}"

    if improvements:
        best = improvements[0]
        pct = best["delta_pct"]
        pct_s = f"{abs(pct):.1f}%" if pct is not None else _fmt_signed(best["delta"], unit)
        verb = "gained" if higher_is_better else "sped up"
        extra = f", the largest of {len(improvements)} gains" if len(improvements) > 1 else ""
        return f"{best['name']} {verb} {pct_s} in {head_label} over {base_label}{extra}"

    if within_noise:
        if len(rows) == 1:
            return f"{head_label} and {base_label} are within measurement noise on {rows[0]['name']}"
        return f"All {len(rows)} items in {head_label} over {base_label} are within measurement noise"

    what = _human_metric(metric_col)
    return f"{what} is unchanged from {base_label} to {head_label} across {len(rows)} items"


def _paired_takeaway(paired: Mapping[str, Any], base_label: str, head_label: str, noun: str) -> str:
    """Headline for one paired pass/fail comparison: the flips, then the verdict."""
    gained, lost = int(paired["improved"]), int(paired["regressed"])
    if gained == 0 and lost == 0:
        return f"{head_label} and {base_label} pass the same {int(paired['both_pass'])} {noun}"
    g_s = str(gained) if gained else "none"  # "gains 0" reads as a claim of growth
    l_s = str(lost) if lost else "none"
    if paired["status"] == "regression":
        return f"{head_label} loses {l_s} {noun} and gains {g_s} against {base_label}, a significant net drop"
    if paired["status"] == "improvement":
        return f"{head_label} gains {g_s} {noun} and loses {l_s} against {base_label}, a significant net gain"
    return f"{head_label} gains {g_s} {noun} and loses {l_s} against {base_label}, a net change within noise"


def _format_diff_markdown(
    takeaway: str,
    rows: list[dict[str, Any]],
    regressions: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    within_noise: list[dict[str, Any]],
    *,
    metric_col: str,
    unit: str | None,
    base_label: str,
    head_label: str,
    unmatched_base: list[str],
    unmatched_head: list[str],
    paired: Mapping[str, Any] | None = None,
) -> str:
    status_display = {
        "regression": "regression",
        "improvement": "improvement",
        "noise": "within noise",
        "unchanged": "unchanged",
    }
    has_row_paired = any(isinstance(r.get("paired"), Mapping) for r in rows)
    headers = ["Item", base_label, head_label, "Delta", "Delta %", "Status"]
    aligns = ["left", "right", "right", "right", "right", "left"]
    if has_row_paired:
        headers.extend(["Flips (+/−)", "McNemar p"])
        aligns.extend(["right", "right"])
    body: list[list[str]] = []
    for r in rows:
        row_cells = [
            str(r["name"]),
            _fmt_num(r["base"], unit),
            _fmt_num(r["head"], unit),
            _fmt_signed(r["delta"], unit),
            _fmt_pct(r["delta_pct"]),
            status_display.get(r["status"], r["status"]),
        ]
        if has_row_paired:
            rp = r.get("paired")
            if isinstance(rp, Mapping):
                row_cells.append(f"+{rp['improved']}/−{rp['regressed']}")
                row_cells.append(_fmt_pvalue(float(rp["mcnemar_p"])))
            else:
                row_cells.extend(["—", "—"])
        body.append(row_cells)

    widths = [max(len(headers[c]), *(len(row[c]) for row in body), 3) for c in range(len(headers))]

    def _pad(val: str, w: int, al: str) -> str:
        return val.rjust(w) if al == "right" else val.ljust(w)

    def _sep(w: int, al: str) -> str:
        return ("-" * (w - 1) + ":") if al == "right" else (":" + "-" * (w - 1))

    lines = [
        f"**{takeaway}**",
        "",
        "| " + " | ".join(_pad(headers[c], widths[c], aligns[c]) for c in range(len(headers))) + " |",
        "| " + " | ".join(_sep(widths[c], aligns[c]) for c in range(len(headers))) + " |",
    ]
    for row in body:
        lines.append(
            "| " + " | ".join(_pad(row[c], widths[c], aligns[c]) for c in range(len(headers))) + " |"
        )

    facts: list[str] = [
        (
            f"Metric: `{metric_col}` ({len(rows)} matched: "
            f"{len(regressions)} regression(s), {len(improvements)} improvement(s), "
            f"{len(within_noise)} within noise)."
        )
    ]
    if paired is not None:
        facts.extend(paired.get("facts", []))
    if regressions:
        w = regressions[0]
        facts.append(
            f"Worst regression: **{w['name']}** "
            f"({_fmt_num(w['base'], unit)} → {_fmt_num(w['head'], unit)}, {_fmt_pct(w['delta_pct'])})."
        )
    if improvements:
        b = improvements[0]
        facts.append(
            f"Largest improvement: **{b['name']}** "
            f"({_fmt_num(b['base'], unit)} → {_fmt_num(b['head'], unit)}, {_fmt_pct(b['delta_pct'])})."
        )
    if unmatched_base or unmatched_head:
        parts = []
        if unmatched_base:
            parts.append(f"{len(unmatched_base)} only in {base_label}")
        if unmatched_head:
            parts.append(f"{len(unmatched_head)} only in {head_label}")
        facts.append("Unmatched items skipped: " + ", ".join(parts) + ".")

    lines.append("")
    lines.extend(f"- {f}" for f in facts)
    return "\n".join(lines)


def _format_diff_text(
    takeaway: str,
    rows: list[dict[str, Any]],
    regressions: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    within_noise: list[dict[str, Any]],
    *,
    metric_col: str,
    unit: str | None,
    base_label: str,
    head_label: str,
    paired: Mapping[str, Any] | None = None,
    max_width: int = 72,
) -> str:
    """Compact <=72-col Unicode terminal diff summary."""
    status_short = {
        "regression": "REGR",
        "improvement": "IMPR",
        "noise": "noise",
        "unchanged": "same",
    }
    b_hdr = base_label[:10]
    h_hdr = head_label[:10]
    formatted = [
        (
            str(r["name"]),
            _fmt_num(r["base"], unit),
            _fmt_num(r["head"], unit),
            _fmt_pct(r["delta_pct"]),
            status_short.get(r["status"], r["status"]),
        )
        for r in rows
    ]
    w_b = max(len(b_hdr), *(len(x[1]) for x in formatted))
    w_h = max(len(h_hdr), *(len(x[2]) for x in formatted))
    w_p = max(len("Delta"), *(len(x[3]) for x in formatted))
    w_s = max(len("Stat"), *(len(x[4]) for x in formatted))
    # Columns separated by 2 spaces (4 gaps = 8 chars)
    fixed = w_b + w_h + w_p + w_s + 8
    w_name = max(10, min(max(len("Item"), *(len(x[0]) for x in formatted)), max_width - fixed))

    def _clip(text: str, width: int) -> str:
        if len(text) <= width:
            return text
        return text[: max(1, width - 1)] + "…"

    lines: list[str] = []
    lines.extend(textwrap.wrap(takeaway, width=max_width) or [takeaway[:max_width]])
    rule_len = min(max_width, w_name + fixed)
    lines.append("─" * rule_len)
    hdr_line = (
        f"{_clip('Item', w_name):<{w_name}}  "
        f"{b_hdr:>{w_b}}  {h_hdr:>{w_h}}  {'Delta':>{w_p}}  {'Stat':<{w_s}}"
    )
    lines.append(hdr_line[:max_width])
    for nm, b_s, h_s, p_s, st_s in formatted:
        row_line = (
            f"{_clip(nm, w_name):<{w_name}}  "
            f"{b_s:>{w_b}}  {h_s:>{w_h}}  {p_s:>{w_p}}  {st_s:<{w_s}}"
        )
        lines.append(row_line[:max_width])
    lines.append("─" * rule_len)
    footer = (
        f"{len(regressions)} regr · {len(improvements)} impr · "
        f"{len(within_noise)} noise ({metric_col})"
    )
    lines.extend(textwrap.wrap(footer, width=max_width))
    if paired is not None:
        paired_line = (
            f"Paired n={paired['n_paired']}: +{paired['improved']} fail→pass, "
            f"-{paired['regressed']} pass→fail, McNemar p={_fmt_pvalue(float(paired['mcnemar_p']))}"
        )
        lines.extend(textwrap.wrap(paired_line, width=max_width))
    return "\n".join(lines)


def _attach_paired_to_explanation(
    explanation: Any,
    paired_summary: dict[str, Any] | None,
) -> Any:
    """Attach paired McNemar facts and ``summary()['paired']`` onto an Explanation."""
    if paired_summary is None:
        return explanation
    paired_facts = list(paired_summary.get("facts") or [])
    if paired_facts and getattr(explanation, "panels", None):
        first_panel = next(iter(explanation.panels.values()), None)
        if first_panel is not None and isinstance(getattr(first_panel, "facts", None), list):
            for fact in paired_facts:
                if fact not in first_panel.facts:
                    first_panel.facts.append(fact)

    explanation.paired = dict(paired_summary)
    orig_summary = explanation.summary

    def _summary_with_paired(*args: Any, **kwargs: Any) -> Any:
        summ = orig_summary(*args, **kwargs)
        summ["paired"] = dict(paired_summary)
        return summ

    explanation.summary = _summary_with_paired
    return explanation


def _paired_subtitle(paired: Mapping[str, Any], noun: str = "items", *, drawn: bool = False) -> str:
    """One line: what was paired, on how many items, and how to read the test (no second headline).

    ``drawn=True`` when the figure draws the interval itself (the flip ledger), so the
    line says how to read it instead of restating its numbers.
    """
    p_str = _fmt_pvalue(float(paired["mcnemar_p"]))
    if drawn:
        return (
            f"Same {paired['n_paired']} {noun}, paired · whisker is the Newcombe 95% CI "
            f"· exact McNemar p = {p_str}"
        )
    du = " pp" if paired.get("unit") == "%" else (f" {paired['unit']}" if paired.get("unit") else "")
    lo_s = _fmt_signed(float(paired["delta_ci_lo"])).replace("-", "\N{MINUS SIGN}") or "0"
    hi_s = _fmt_signed(float(paired["delta_ci_hi"])).replace("-", "\N{MINUS SIGN}") or "0"
    return (
        f"Same {paired['n_paired']} {noun}, paired · {paired['improved']} gained, "
        f"{paired['regressed']} lost · 95% CI {lo_s} to {hi_s}{du} · exact McNemar p = {p_str}"
    )


def _build_diff_explanation(
    *,
    takeaway: str,
    rows: list[dict[str, Any]],
    regressions: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    within_noise: list[dict[str, Any]],
    metric_col: str,
    unit: str | None,
    base_label: str,
    head_label: str,
    has_intervals: bool,
    error_label: str | None,
    paired: dict[str, Any] | None,
    source: str | None,
    style: str,
    width: str | float,
    metric_label: str | None = None,
    noun: str = "items",
) -> Any:
    from . import explainer as fm_exp

    what = metric_label or _human_metric(metric_col)

    # Trim to top 10 movers if > 10 items so figures stay crisp and ship cleanly
    display_rows = rows
    extra_note: str | None = None
    if len(rows) > 10:
        ranked = sorted(
            rows,
            key=lambda r: abs(r["delta_pct"]) if r["delta_pct"] is not None else abs(r["delta"]),
            reverse=True,
        )
        display_rows = ranked[:10]
        extra_note = f"Showing top 10 of {len(rows)} items by largest relative change."

    hl_names = [r["name"] for r in regressions[:2]] or [r["name"] for r in improvements[:2]]
    hl_names = [nm for nm in hl_names if any(r["name"] == nm for r in display_rows)]
    subtitle = _paired_subtitle(paired, noun) if paired is not None else None

    # One paired pass/fail evaluation: draw the items the runs disagree on (flip ledger).
    if len(display_rows) == 1 and paired is not None and paired.get("binary"):
        r = display_rows[0]
        ledger = flip_ledger(
            base_label,
            head_label,
            gained=int(paired["improved"]),
            lost=int(paired["regressed"]),
            both=int(paired["both_pass"]),
            neither=int(paired["both_fail"]),
            noun=noun,
            title=None if r["name"] in {_ALL_ITEMS, "eval"} else str(r["name"]),
        )
        with fm_exp.lenient():
            exp = fm_exp.explain(
                takeaway,
                ledger,
                subtitle=_paired_subtitle(paired, noun, drawn=True),
                source=source or f"{base_label} vs {head_label}",
                note=extra_note,
                style=style,
                width=width,
                strict=False,
            )
        return _attach_paired_to_explanation(exp, paired)

    # Single-item comparison: compare base vs head directly (plus paired flip table if paired)
    if len(display_rows) == 1:
        r = display_rows[0]
        vals = {base_label: r["base"], head_label: r["head"]}
        err_map: dict[str, tuple[float, float]] | None = None
        if r["base_lo"] is not None and r["head_lo"] is not None:
            err_map = {
                base_label: (r["base_lo"], r["base_hi"]),
                head_label: (r["head_lo"], r["head_hi"]),
            }
        panel = fm_exp.compare(
            vals,
            title=None if r["name"] == _ALL_ITEMS else r["name"],
            label=what,
            unit=unit,
            baseline=base_label,
            highlight=head_label,
            sort=False,
            error=err_map,
            error_label=(error_label or "interval") if err_map else None,
        )
        panels_single: list[Any] = [panel]
        layout_single: list[list[str]] = [["a"]]
        if paired is not None:
            p_flips = fm_exp.table(
                [
                    {"Transition": "Both pass", "Items": paired["both_pass"]},
                    {"Transition": "Improved (fail→pass)", "Items": paired["improved"]},
                    {"Transition": "Regressed (pass→fail)", "Items": paired["regressed"]},
                    {"Transition": "Both fail", "Items": paired["both_fail"]},
                ],
                title=f"Paired {noun} by outcome, McNemar p = {_fmt_pvalue(float(paired['mcnemar_p']))}",
                highlight=(
                    ["Regressed (pass→fail)"]
                    if paired["status"] == "regression"
                    else (["Improved (fail→pass)"] if paired["status"] == "improvement" else None)
                ),
            )
            panels_single.append(p_flips)
            layout_single = [["a"], ["b"]]
        with fm_exp.lenient():
            exp = fm_exp.explain(
                takeaway,
                *panels_single,
                layout=layout_single,
                subtitle=subtitle,
                source=source or f"{base_label} vs {head_label}",
                note=extra_note,
                style=style,
                width=width,
                strict=False,
            )
        return _attach_paired_to_explanation(exp, paired)

    # Multi-item comparison:
    # Build percentage-delta compare panel + exact scorecard table when intervals or >5 items exist,
    # or slopegraph (change) + scorecard when clean 2..6 items without intervals on comparable scale.
    pct_values = {
        r["name"]: round(float(r["delta_pct"]), 1)
        for r in display_rows
        if r["delta_pct"] is not None and math.isfinite(float(r["delta_pct"]))
    }
    all_vals = [v for r in display_rows for v in (r["base"], r["head"]) if v > 0]
    scale_ratio = (max(all_vals) / min(all_vals)) if len(all_vals) >= 2 and min(all_vals) > 0 else 1.0
    all_zero_delta = all(abs(r["delta"]) == 0 for r in display_rows)

    status_short = {
        "regression": "regression",
        "improvement": "improvement",
        "noise": "noise",
        "unchanged": "same",
    }
    has_row_paired = any(isinstance(r.get("paired"), Mapping) for r in display_rows)
    table_rows = []
    for r in display_rows:
        trow: dict[str, Any] = {
            "Item": r["name"],
            base_label: round(r["base"], 4),
            head_label: round(r["head"], 4),
            "Delta %": round(float(r["delta_pct"]), 1) if r["delta_pct"] is not None else None,
            "Status": status_short.get(r["status"], r["status"]),
        }
        if has_row_paired:
            rp = r.get("paired")
            if isinstance(rp, Mapping):
                trow["Flips"] = f"+{rp['improved']}/−{rp['regressed']}"
                trow["McNemar p"] = _fmt_pvalue(float(rp["mcnemar_p"]))
        table_rows.append(trow)
    tbl_units: dict[str, str] = {"Delta %": "%"}
    if unit:
        tbl_units[base_label] = unit
        tbl_units[head_label] = unit

    with fm_exp.lenient():
        if not has_intervals and not has_row_paired and 2 <= len(display_rows) <= 6 and scale_ratio <= 15.0 and not all_zero_delta:
            p_change = fm_exp.change(
                {r["name"]: r["base"] for r in display_rows},
                {r["name"]: r["head"] for r in display_rows},
                labels=(base_label, head_label),
                title=f"{what}, {base_label} to {head_label}",
                label=what,
                unit=unit,
                highlight=hl_names or None,
            )
            exp = fm_exp.explain(
                takeaway,
                p_change,
                subtitle=subtitle,
                source=source or f"{base_label} vs {head_label}",
                note=extra_note,
                style=style,
                width=width,
                strict=False,
            )
            return _attach_paired_to_explanation(exp, paired)

        panels: list[Any] = []
        if len(pct_values) == len(display_rows) and any(v != 0.0 for v in pct_values.values()):
            p_delta = fm_exp.compare(
                pct_values,
                title=f"Relative change, {head_label} over {base_label}",
                label="Change",
                unit="%",
                highlight=hl_names or None,
                sort="desc",
                reference=(0.0, "no change"),
            )
            panels.append(p_delta)

        p_table = fm_exp.table(
            table_rows,
            title="Scorecard",
            units=tbl_units,
            highlight=hl_names or None,
            fmt={"Delta %": "+.1f"},
        )
        panels.append(p_table)

        note_parts = [
            p
            for p in (
                extra_note,
                f"Intervals checked ({error_label})" if has_intervals and error_label else None,
            )
            if p
        ]
        layout = [["a"], ["b"]] if len(panels) == 2 else [["a"]]
        exp = fm_exp.explain(
            takeaway,
            *panels,
            layout=layout,
            subtitle=subtitle,
            source=source or f"{base_label} vs {head_label}",
            note="; ".join(note_parts) or None,
            style=style,
            width=width,
            strict=False,
        )
        return _attach_paired_to_explanation(exp, paired)


def diff_runs(
    base: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    head: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    metric: str | None = None,
    name: str | None = None,
    higher_is_better: bool | None = None,
    takeaway: str | None = None,
    source: str | None = None,
    style: str = "mintfig",
    width: str | float = "chat",
    alpha: float = 0.05,
    base_label: str | None = None,
    head_label: str | None = None,
    metric_label: str | None = None,
    noun: str = "items",
) -> DiffResult:
    """Compare two benchmark or evaluation runs (``base`` vs ``head``).

    Supports any format understood by :func:`load_table_file` (including
    ``hyperfine``, ``pytest-benchmark``, ``go test -bench``, ``cargo bench``,
    ``k6``, ``esbuild`` metafile, ``inspect_ai``, ``lm_eval``, ``vllm_bench``,
    ``hf_trainer``, ``eval_jsonl``, CSV, TSV, JSON, and JSONL) as well as
    in-memory row lists, ``{samples/items: ...}`` dicts, or ``{name: value}`` mappings.

    When both ``base`` and ``head`` carry per-item outcomes (e.g. from ``inspect_ai``,
    ``eval_jsonl``, or JSON dicts with ``samples``/``items``), automatically runs
    paired item-level diffing with exact flip counts and an exact two-sided McNemar test;
    one paired pass/fail evaluation is drawn as a flip ledger (:func:`flip_ledger`).

    Runs are named by ``base_label=``/``head_label=``, else by the ``model``/``label``/``run``
    key of a wrapper dict, else by file name. ``metric_label=`` names the measure for readers
    (default: the column name made readable, ``pass_rate_pct`` -> ``Pass rate``) and ``noun=``
    the paired items in the headline (``"issues"``, ``"questions"``).
    """
    base_rows, base_tool, raw_b_label = _load_input(base, "base")
    head_rows, head_tool, raw_h_label = _load_input(head, "head")
    noun = str(noun).strip() or "items"
    if not base_rows:
        raise ExplainError("Base input contains no rows.", fix_hint="Provide a non-empty base run.")
    if not head_rows:
        raise ExplainError("Head input contains no rows.", fix_hint="Provide a non-empty head run.")

    # A tool log that names its model (inspect_ai, lm_eval) is labelled by it, not by file name.
    tool_models = [
        str((tool.get("meta") or {}).get("model") or "").strip() if tool is not None else ""
        for tool in (base_tool, head_tool)
    ]
    files = isinstance(base, (str, Path)) and isinstance(head, (str, Path))
    if files and all(tool_models) and tool_models[0] != tool_models[1]:
        raw_b_label, raw_h_label = tool_models
    auto_b_label, auto_h_label = _disambiguate_labels(base, head, raw_b_label, raw_h_label)
    given_labels = (base_label, head_label)
    base_label = str(base_label).strip() if base_label and str(base_label).strip() else auto_b_label
    head_label = str(head_label).strip() if head_label and str(head_label).strip() else auto_h_label
    tool_ds = base_tool or head_tool
    name_col, metric_col, lo_hi, err_col, error_label = _pick_columns(
        base_rows,
        head_rows,
        name=name,
        metric=metric,
        tool_ds=tool_ds,
    )
    unit = _infer_unit(metric_col, tool_ds)
    hib = (
        bool(higher_is_better)
        if higher_is_better is not None
        else _infer_higher_is_better(metric_col, unit, tool_ds)
    )

    base_flat_items, base_items_by_name = _extract_paired_maps_from_tool(base_tool)
    head_flat_items, head_items_by_name = _extract_paired_maps_from_tool(head_tool)

    base_map: dict[str, Mapping[str, Any]] = {}
    for r in base_rows:
        nm = str(r.get(name_col, "")).strip()
        if nm and _is_num(r.get(metric_col)):
            base_map[nm] = r
    head_map: dict[str, Mapping[str, Any]] = {}
    for r in head_rows:
        nm = str(r.get(name_col, "")).strip()
        if nm and _is_num(r.get(metric_col)):
            head_map[nm] = r

    shared = [nm for nm in base_map if nm in head_map]
    unmatched_base = [nm for nm in base_map if nm not in head_map]
    unmatched_head = [nm for nm in head_map if nm not in base_map]

    # Single-group paired evals with distinct model labels (e.g. model="v1" vs model="v2"):
    # align them as a single paired evaluation when their item IDs overlap.
    if (
        not shared
        and len(base_map) == 1
        and len(head_map) == 1
        and base_flat_items
        and head_flat_items
        and any(sid in head_flat_items for sid in base_flat_items)
    ):
        b_only_name, b_only_row = next(iter(base_map.items()))
        h_only_name, h_only_row = next(iter(head_map.items()))
        if not given_labels[0] and base_label in {"base", "Base"} and b_only_name:
            base_label = b_only_name
        if not given_labels[1] and head_label in {"head", "Head"} and h_only_name:
            head_label = h_only_name
        paired_row_name = (
            str((base_tool.get("meta") or {}).get("task") or "eval")
            if base_tool is not None
            else "eval"
        )
        base_map = {paired_row_name: b_only_row}
        head_map = {paired_row_name: h_only_row}
        base_items_by_name = {paired_row_name: base_flat_items}
        head_items_by_name = {paired_row_name: head_flat_items}
        shared = [paired_row_name]
        unmatched_base = []
        unmatched_head = []

    if not shared:
        raise ExplainError(
            f"No matching items found between {base_label!r} and {head_label!r} using name column {name_col!r}.",
            fix_hint=(
                f"Base items: {list(base_map)[:5]!r}; Head items: {list(head_map)[:5]!r}. "
                "Pass name='<col>' if item names live in another column."
            ),
        )

    diff_rows: list[dict[str, Any]] = []
    paired_by_item: dict[str, dict[str, Any]] = {}
    has_intervals = False
    for nm in shared:
        b_row = base_map[nm]
        h_row = head_map[nm]
        b_val = float(b_row[metric_col])
        h_val = float(h_row[metric_col])
        delta = h_val - b_val
        if b_val != 0:
            delta_pct: float | None = round((delta / abs(b_val)) * 100.0, 2)
        elif h_val == 0:
            delta_pct = 0.0
        else:
            delta_pct = None

        b_iv = _extract_interval(b_row, b_val, lo_hi, err_col)
        h_iv = _extract_interval(h_row, h_val, lo_hi, err_col)
        overlaps = False
        if b_iv is not None and h_iv is not None:
            has_intervals = True
            overlaps = max(b_iv[0], h_iv[0]) <= min(b_iv[1], h_iv[1])

        # Check paired per-item outcomes for this item (or overall when single row)
        b_sub = base_items_by_name.get(nm) or (base_flat_items if len(shared) == 1 else None)
        h_sub = head_items_by_name.get(nm) or (head_flat_items if len(shared) == 1 else None)
        pdiff: dict[str, Any] | None = None
        if b_sub and h_sub and any(sid in h_sub for sid in b_sub):
            pdiff = paired_eval_diff(
                b_sub,
                h_sub,
                alpha=alpha,
                scale_pct=(unit == "%"),
                higher_is_better=hib,
            )
            paired_by_item[nm] = pdiff

        if pdiff is not None:
            status = pdiff["status"]
            is_noise = status == "noise"
        elif overlaps:
            is_noise = True
            status = "noise"
        elif abs(delta) <= 1e-12 * max(1.0, abs(b_val)):
            is_noise = False
            status = "unchanged"
        else:
            is_noise = False
            is_reg = (delta < 0) if hib else (delta > 0)
            status = "regression" if is_reg else "improvement"

        row_entry: dict[str, Any] = {
            "name": nm,
            "base": b_val,
            "head": h_val,
            "delta": round(delta, 9),
            "delta_pct": delta_pct,
            "base_lo": b_iv[0] if b_iv else None,
            "base_hi": b_iv[1] if b_iv else None,
            "head_lo": h_iv[0] if h_iv else None,
            "head_hi": h_iv[1] if h_iv else None,
            "within_noise": is_noise,
            "status": status,
        }
        if pdiff is not None:
            row_entry["paired"] = {
                "n_paired": pdiff["n_paired"],
                "both_pass": pdiff["both_pass"],
                "both_fail": pdiff["both_fail"],
                "regressed": pdiff["regressed"],
                "improved": pdiff["improved"],
                "mcnemar_p": pdiff["mcnemar_p"],
                "delta": pdiff["delta"],
                "delta_ci_lo": pdiff["delta_ci_lo"],
                "delta_ci_hi": pdiff["delta_ci_hi"],
                "significant": pdiff["significant"],
                "status": pdiff["status"],
            }
        diff_rows.append(row_entry)

    # Aggregate top-level paired summary when item-level pairing occurred
    paired_summary: dict[str, Any] | None = None
    if len(paired_by_item) == 1:
        paired_summary = dict(next(iter(paired_by_item.values())))
    elif len(paired_by_item) > 1:
        bp_tot = sum(p["both_pass"] for p in paired_by_item.values())
        bf_tot = sum(p["both_fail"] for p in paired_by_item.values())
        reg_tot = sum(p["regressed"] for p in paired_by_item.values())
        imp_tot = sum(p["improved"] for p in paired_by_item.values())
        n_tot = sum(p["n_paired"] for p in paired_by_item.values())
        p_tot = mcnemar_exact_pvalue(reg_tot, imp_tot)
        scale_tot = 100.0 if unit == "%" else 1.0
        ci_lo_t, ci_hi_t = _paired_newcombe_ci(bp_tot, reg_tot, imp_tot, bf_tot, scale=scale_tot)
        delta_t = ((imp_tot - reg_tot) / n_tot * scale_tot) if n_tot else 0.0
        sig_t = p_tot < alpha
        if reg_tot == 0 and imp_tot == 0:
            st_t = "unchanged"
        elif not sig_t:
            st_t = "noise"
        else:
            st_t = "regression" if ((delta_t < 0) if hib else (delta_t > 0)) else "improvement"
        du = " pp" if unit == "%" else (f" {unit}" if unit else "")
        paired_summary = {
            "n_paired": n_tot,
            "both_pass": bp_tot,
            "both_fail": bf_tot,
            "regressed": reg_tot,
            "improved": imp_tot,
            "delta": round(delta_t, 4),
            "delta_ci_lo": round(ci_lo_t, 4),
            "delta_ci_hi": round(ci_hi_t, 4),
            "mcnemar_p": p_tot,
            "alpha": alpha,
            "significant": sig_t,
            "status": st_t,
            "unit": unit,
            "by_item": {k: {fk: fv for fk, fv in v.items() if fk != "facts"} for k, v in paired_by_item.items()},
            "facts": [
                (
                    f"Paired items across {len(paired_by_item)} groups (n={n_tot}): "
                    f"{bp_tot} both pass, {bf_tot} both fail, "
                    f"{imp_tot} improved (fail→pass), {reg_tot} regressed (pass→fail)."
                ),
                (
                    f"Aggregate paired delta: {delta_t:+.2f}{du} "
                    f"(95% CI [{ci_lo_t:+.2f}, {ci_hi_t:+.2f}]{du}, "
                    f"exact two-sided McNemar p={_fmt_pvalue(p_tot)})."
                ),
            ],
        }

    regressions = sorted(
        [r for r in diff_rows if r["status"] == "regression"],
        key=lambda r: abs(r["delta_pct"]) if r["delta_pct"] is not None else abs(r["delta"]),
        reverse=True,
    )
    improvements = sorted(
        [r for r in diff_rows if r["status"] == "improvement"],
        key=lambda r: abs(r["delta_pct"]) if r["delta_pct"] is not None else abs(r["delta"]),
        reverse=True,
    )
    within_noise = [r for r in diff_rows if r["within_noise"]]
    max_reg_pct = round(
        max((abs(float(r["delta_pct"])) for r in regressions if r["delta_pct"] is not None), default=0.0),
        2,
    )

    single_binary = len(diff_rows) == 1 and paired_summary is not None and paired_summary.get("binary")
    final_takeaway = (
        takeaway.strip()
        if isinstance(takeaway, str) and takeaway.strip()
        else _paired_takeaway(paired_summary, base_label, head_label, noun)
        if single_binary and paired_summary is not None
        else _auto_takeaway(
            diff_rows,
            regressions,
            improvements,
            within_noise,
            metric_col=metric_col,
            unit=unit,
            higher_is_better=hib,
            base_label=base_label,
            head_label=head_label,
        )
    )

    result_facts: list[str] = [
        (
            f"Metric: {metric_col} ({len(diff_rows)} matched: "
            f"{len(regressions)} regression(s), {len(improvements)} improvement(s), "
            f"{len(within_noise)} within noise)."
        )
    ]
    if paired_summary is not None:
        result_facts.extend(paired_summary.get("facts", []))

    md_text = _format_diff_markdown(
        final_takeaway,
        diff_rows,
        regressions,
        improvements,
        within_noise,
        metric_col=metric_col,
        unit=unit,
        base_label=base_label,
        head_label=head_label,
        unmatched_base=unmatched_base,
        unmatched_head=unmatched_head,
        paired=paired_summary,
    )
    term_text = _format_diff_text(
        final_takeaway,
        diff_rows,
        regressions,
        improvements,
        within_noise,
        metric_col=metric_col,
        unit=unit,
        base_label=base_label,
        head_label=head_label,
        paired=paired_summary,
    )

    explanation = _build_diff_explanation(
        takeaway=final_takeaway,
        rows=diff_rows,
        regressions=regressions,
        improvements=improvements,
        within_noise=within_noise,
        metric_col=metric_col,
        unit=unit,
        base_label=base_label,
        head_label=head_label,
        has_intervals=has_intervals,
        error_label=error_label,
        paired=paired_summary,
        source=source,
        style=style,
        width=width,
        metric_label=metric_label,
        noun=noun,
    )

    return DiffResult(
        explanation=explanation,
        takeaway=final_takeaway,
        rows=diff_rows,
        regressions=regressions,
        improvements=improvements,
        within_noise=within_noise,
        markdown=md_text,
        text=term_text,
        facts=result_facts,
        paired=paired_summary,
        max_regression_pct=max_reg_pct,
        metric=metric_col,
        unit=unit,
        higher_is_better=hib,
        base_label=base_label,
        head_label=head_label,
        unmatched_base=unmatched_base,
        unmatched_head=unmatched_head,
    )


diff = diff_runs
