"""AI-benchmark & evaluation figure audit rules for :mod:`mintfig.figcheck`.

Provides three domain-focused warning checks that catch the most common chart
failure modes in AI engineering evaluation reports and model launch posts:

1. ``eval_missing_uncertainty`` — Bar or dot chart comparing 3+ model/eval
   percentages (0–100% or 0–1) whose top two values are within 5 percentage
   points, with no error bars and no ``n=`` sample size stated.
2. ``eval_claim_inside_noise`` — Headline or claim asserts item A beats or
   outperforms item B when both have plotted error bars whose intervals overlap.
3. ``eval_linear_multidecade_cost`` — Linear x- or y-axis labeled with
   cost/price/tokens/FLOPs/compute/parameters/latency whose positive data spans
   at least two orders of magnitude (ratio >= 100x) without a log scale.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["audit_eval_rules"]

_SAMPLE_SIZE_RE = re.compile(r"\b[nN]\s*=\s*\d[\d,]*")

_EVAL_METRIC_RE = re.compile(
    r"(?:%|percent|accuracy|\bacc\b|pass@\d+|pass[\s_-]*rate|\bresolved\b|\bf1\b|"
    r"\bmmlu\b|\bgpqa\b|swe[\s_-]*bench|\baime\b|humaneval|\bmbpp\b|\bgsm8k\b|"
    r"livebench|benchmark|\bevals?\b|leaderboard|win[\s_-]*rate|exact[\s_-]*match|"
    r"\brecall\b|\bprecision\b|\bauroc\b|\bauc\b|\bscore\b)",
    re.IGNORECASE,
)

_EVAL_DOMAIN_RE = re.compile(
    r"(?:accuracy|pass@\d+|pass[\s_-]*rate|\bresolved\b|\bf1\b|\bmmlu\b|\bgpqa\b|"
    r"swe[\s_-]*bench|\baime\b|humaneval|\bmbpp\b|\bgsm8k\b|livebench|benchmark|"
    r"\bevals?\b|leaderboard|win[\s_-]*rate|exact[\s_-]*match|"
    r"\bgpt(?:[- ]?\d|\w*)|\bclaude\b|\bgemini\b|\bllama\b|\bdeepseek\b|\bqwen\b|"
    r"\bmistral\b|\bsonnet\b|\bopus\b|\bhaiku\b|\bo[134](?:[- ](?:mini|pro|high))?\b|"
    r"\bllm\b|\bvlm\b|\bmodels?\b|\bagents?\b|\blora\b|\bsft\b|\brlhf\b|\brag\b|"
    r"fine[- ]?tun)",
    re.IGNORECASE,
)

_PCT_HINT_RE = re.compile(
    r"(?:%|percent|accuracy|\bacc\b|pass@\d+|pass[\s_-]*rate|\bresolved\b|\bf1\b|"
    r"\bmmlu\b|\bgpqa\b|swe[\s_-]*bench|\baime\b|humaneval|\bmbpp\b|\bgsm8k\b|"
    r"livebench|win[\s_-]*rate|exact[\s_-]*match|\brate\b|\bscore\b)",
    re.IGNORECASE,
)

_BEAT_RE = re.compile(
    r"\b(beats?|outperforms?|exceeds?|surpasses?|tops?|leads?|"
    r"wins?\s+(?:over|against)|ahead\s+of|higher\s+than|better\s+than|"
    r"stronger\s+than|faster\s+than|lower\s+than|slower\s+than|"
    r"improves?\s+(?:over|on)|gains?\s+(?:over|on)|edges?\s+out|"
    r"pulls?\s+ahead\s+of|ranks?\s+above|bested)\b",
    re.IGNORECASE,
)

_SUPERLATIVE_RE = re.compile(
    r"\b(leads?|tops?|ranks?\s*(?:#1|first|highest|best)|wins?\s+the|"
    r"best[- ]performing|highest[- ]scoring|top[- ]performing|beats?\s+all)\b",
    re.IGNORECASE,
)

_TIE_OR_NOISE_RE = re.compile(
    r"\b(ties?|tied|within\s+(?:measurement\s+)?noise|overlap(?:s|ping)?|"
    r"no\s+(?:significant|meaningful|statistically\s+significant)\s+difference|"
    r"indistinguishable|statistically\s+(?:equal|indistinguishable|tied)|"
    r"dead\s+heat|virtual\s+tie)\b",
    re.IGNORECASE,
)

_MULTIDECADE_AXIS_RE = re.compile(
    r"(?:\$/|\(\$\)|\b(?:cost|costs|price|pricing|usd|dollars?|tokens?|"
    r"flops?|pflops?|tflops?|gflops?|mflops?|compute|params?|parameters?|"
    r"latency|ttft|tpot|itl|duration|runtime|memory|vram|bytes|"
    r"context(?:\s+length)?)\b)",
    re.IGNORECASE,
)


def _issue(
    rule: str,
    severity: str,
    message: str,
    fix_hint: str,
    axes: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rule": rule,
        "severity": severity,
        "message": message,
        "fix_hint": fix_hint,
    }
    if axes is not None:
        out["axes"] = axes
    return out


def _finite(values: Any) -> list[float]:
    import numpy as np

    arr = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan).ravel()
    return [float(v) for v in arr if math.isfinite(v)]


def _is_numeric_label(text: str) -> bool:
    cleaned = text.replace("\N{MINUS SIGN}", "-").replace(",", "").replace("%", "").strip()
    try:
        float(cleaned)
    except ValueError:
        return False
    return True


def _tick_names(ax: Any, axis: str) -> list[tuple[float, str]]:
    ticks = ax.get_xticks() if axis == "x" else ax.get_yticks()
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    out: list[tuple[float, str]] = []
    for loc, lab in zip(ticks, labels):
        text = lab.get_text().strip()
        if text:
            out.append((float(loc), text))
    return out


def _spacing(positions: Sequence[float]) -> float:
    ps = sorted(set(positions))
    gaps = [b - a for a, b in itertools.pairwise(ps) if b - a > 0]
    return min(gaps) if gaps else 1.0


def _name_at(pos: float, ticks: list[tuple[float, str]], spacing: float) -> str | None:
    named = [(abs(loc - pos), text) for loc, text in ticks if not _is_numeric_label(text)]
    if not named:
        return None
    dist, text = min(named)
    if dist <= spacing / 2 + 1e-9:
        return text
    return None


def _extract_categorical_values(
    ax: Any,
    panel: Mapping[str, Any],
) -> list[dict[str, float]]:
    """Return list of ``{category: value}`` series from bars or categorical dot plots."""
    groups: list[dict[str, float]] = []
    bars = (panel.get("values") or {}).get("bars")
    if isinstance(bars, Mapping) and bars:
        for mapping in bars.values():
            if isinstance(mapping, Mapping) and len(mapping) >= 3:
                clean = {str(k): float(v) for k, v in mapping.items() if math.isfinite(float(v))}
                if len(clean) >= 3:
                    groups.append(clean)
        return groups

    # Dot / lollipop / categorical scatter plots (named ticks on one axis, numeric on the other)
    for cat_axis in ("y", "x"):
        ticks = _tick_names(ax, cat_axis)
        named_ticks = [(loc, txt) for loc, txt in ticks if not _is_numeric_label(txt)]
        if len(named_ticks) < 3:
            continue
        spacing = _spacing([loc for loc, _ in named_ticks])
        points: dict[str, float] = {}

        # Scatter collections
        for coll in ax.collections:
            if not coll.get_visible():
                continue
            get_offsets = getattr(coll, "get_offsets", None)
            if not callable(get_offsets):
                continue
            offs = get_offsets()
            if offs is None or len(offs) == 0:
                continue
            for pt in offs:
                if len(pt) < 2:
                    continue
                cx, cy = float(pt[0]), float(pt[1])
                if not (math.isfinite(cx) and math.isfinite(cy)):
                    continue
                pos, val = (cy, cx) if cat_axis == "y" else (cx, cy)
                nm = _name_at(pos, named_ticks, spacing)
                if nm is not None:
                    points[nm] = val

        # Marker-only lines (e.g. ax.plot(vals, cats, 'o'))
        if len(points) < 3:
            grid_ids = {id(g) for g in (*ax.get_xgridlines(), *ax.get_ygridlines())}
            for ln in ax.lines:
                if id(ln) in grid_ids or not ln.get_visible():
                    continue
                if ln.get_transform() != ax.transData:
                    continue
                ls = ln.get_linestyle()
                mk = ln.get_marker()
                if ls not in ("None", "", " ") and mk in ("None", "", " "):
                    continue
                xs = _finite(ln.get_xdata(orig=False))
                ys = _finite(ln.get_ydata(orig=False))
                if len(xs) != len(ys) or len(xs) < 3:
                    continue
                cand: dict[str, float] = {}
                for cx, cy in zip(xs, ys):
                    pos, val = (cy, cx) if cat_axis == "y" else (cx, cy)
                    nm = _name_at(pos, named_ticks, spacing)
                    if nm is not None:
                        cand[nm] = val
                if len(cand) >= 3:
                    points = cand
                    break

        if len(points) >= 3:
            groups.append(points)
            break

    return groups


def _has_errorbars(ax: Any, panel: Mapping[str, Any]) -> bool:
    from matplotlib.container import ErrorbarContainer

    if any(isinstance(c, ErrorbarContainer) for c in ax.containers):
        return True
    if "intervals" in str(panel.get("kind") or ""):
        return True
    return bool(panel.get("bands"))


def _check_missing_uncertainty(
    figure: Any,
    panels: Sequence[Mapping[str, Any]],
    all_text: str,
    *,
    explicit: bool,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if _SAMPLE_SIZE_RE.search(all_text):
        return issues

    for p in panels:
        ax_idx = p["axes"]
        ax = figure.axes[ax_idx]
        if _has_errorbars(ax, p):
            continue
        series_list = _extract_categorical_values(ax, p)
        if not series_list:
            continue

        ax_text = " ".join(
            part
            for part in (
                all_text,
                ax.get_title(),
                ax.get_xlabel(),
                ax.get_ylabel(),
                " ".join(k for s in series_list for k in s),
            )
            if part
        )
        if not explicit and not _EVAL_DOMAIN_RE.search(ax_text):
            continue

        for mapping in series_list:
            vals = list(mapping.values())
            if len(vals) < 3:
                continue
            lo_v, hi_v = min(vals), max(vals)
            if lo_v < 0.0 or hi_v <= 0.0 or hi_v > 100.0:
                continue
            if hi_v <= 1.0:
                scale = 100.0
            else:
                # 0-100 scale: verify percent/rate/score context when auto-triggered
                if not explicit and not _PCT_HINT_RE.search(ax_text):
                    continue
                scale = 1.0

            ranked = sorted(mapping.items(), key=lambda kv: kv[1], reverse=True)
            (n1, v1), (n2, v2) = ranked[0], ranked[1]
            spread_pp = round((v1 - v2) * scale, 9)  # 0.86 - 0.81 is 5 pp, not 4.999...
            if 0.0 <= spread_pp < 5.0:
                issues.append(
                    _issue(
                        "eval_missing_uncertainty",
                        "warning",
                        (
                            f"Top items ({n1!r} {v1 * scale:.1f}% vs {n2!r} {v2 * scale:.1f}%) "
                            f"are only {spread_pp:.1f} pp apart across {len(vals)} compared models/evals "
                            f"with no error bars and no sample size (n=)."
                        ),
                        (
                            "Add 95% Wilson CIs (or bootstrap/seed error bars) and report the sample "
                            "size (e.g. 'n = 500') in the subtitle or axis label."
                        ),
                        ax_idx,
                    )
                )
                break  # one warning per axes

    return issues


def _extract_item_intervals(ax: Any) -> dict[str, tuple[float, float, float]]:
    """Map plotted category/item names on ``ax`` to ``(center, lo, hi)`` from ErrorbarContainers."""
    from matplotlib.container import ErrorbarContainer

    intervals: dict[str, tuple[float, float, float]] = {}
    eb_containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    if not eb_containers:
        return intervals

    for c in eb_containers:
        data_line, _caps, barcols = c.lines
        val_axis = "y" if c.has_yerr else "x"
        cat_axis = "x" if val_axis == "y" else "y"
        ticks = _tick_names(ax, cat_axis)
        named_ticks = [(loc, txt) for loc, txt in ticks if not _is_numeric_label(txt)]
        xs = _finite(data_line.get_xdata(orig=False)) if data_line is not None else []
        ys = _finite(data_line.get_ydata(orig=False)) if data_line is not None else []

        segs: list[tuple[float, float, float]] = []
        for col in barcols:
            for seg in col.get_segments():
                if len(seg) < 2:
                    continue
                (x0, y0), (x1, y1) = seg[0], seg[-1]
                if val_axis == "y" and abs(x0 - x1) < 1e-9:
                    segs.append((float(x0), float(min(y0, y1)), float(max(y0, y1))))
                elif val_axis == "x" and abs(y0 - y1) < 1e-9:
                    segs.append((float(y0), float(min(x0, x1)), float(max(x0, x1))))
        if not segs:
            continue

        spacing = _spacing([loc for loc, _ in named_ticks]) if len(named_ticks) > 1 else _spacing([s[0] for s in segs])
        lbl = c.get_label()
        c_label = "" if (not lbl or str(lbl).startswith("_")) else str(lbl).strip()

        for pos, lo, hi in segs:
            mid = 0.5 * (lo + hi)
            if xs and ys:
                pairs = list(zip(xs, ys)) if val_axis == "y" else list(zip(ys, xs))
                near = min(pairs, key=lambda p: abs(p[0] - pos))
                if abs(near[0] - pos) < 1e-6 * max(1.0, abs(pos)):
                    mid = float(near[1])
            nm = _name_at(pos, named_ticks, spacing)
            if nm:
                if c_label and nm in intervals:
                    intervals[f"{c_label} {nm}"] = (mid, lo, hi)
                else:
                    intervals[nm] = (mid, lo, hi)
                    if c_label:
                        intervals.setdefault(f"{c_label} {nm}", (mid, lo, hi))
            elif c_label and len(segs) == 1:
                intervals[c_label] = (mid, lo, hi)

    return intervals


def _find_mentioned_items(
    claim_text: str,
    item_names: Sequence[str],
) -> list[tuple[int, str]]:
    """Find item names mentioned in ``claim_text`` (longest match first, non-overlapping spans)."""
    ordered = sorted(set(item_names), key=len, reverse=True)
    used_spans: list[tuple[int, int]] = []
    hits: list[tuple[int, str]] = []
    for name in ordered:
        clean = name.strip()
        if len(clean) < 2:
            continue
        pat = re.compile(r"(?<!\w)" + re.escape(clean) + r"(?!\w)", re.IGNORECASE)
        m = pat.search(claim_text)
        if m is None:
            continue
        s, e = m.start(), m.end()
        if any(not (e <= us or s >= ue) for us, ue in used_spans):
            continue
        used_spans.append((s, e))
        hits.append((s, name))
    hits.sort(key=lambda pair: pair[0])
    return hits


def _intervals_overlap(iv_a: tuple[float, float, float], iv_b: tuple[float, float, float]) -> bool:
    return max(iv_a[1], iv_b[1]) <= min(iv_a[2], iv_b[2])


def _check_claim_inside_noise(
    figure: Any,
    panels: Sequence[Mapping[str, Any]],
    claim_text: str | None,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not claim_text or not claim_text.strip():
        return issues
    if _TIE_OR_NOISE_RE.search(claim_text):
        return issues

    beat_m = _BEAT_RE.search(claim_text)
    sup_m = _SUPERLATIVE_RE.search(claim_text)
    if beat_m is None and sup_m is None:
        return issues

    for p in panels:
        ax_idx = p["axes"]
        ax = figure.axes[ax_idx]
        intervals = _extract_item_intervals(ax)
        if len(intervals) < 2:
            continue

        hits = _find_mentioned_items(claim_text, list(intervals.keys()))
        if len(hits) >= 2 and beat_m is not None:
            # Prefer a pair straddling the comparison verb, else first two mentioned items
            before = [nm for pos, nm in hits if pos < beat_m.start()]
            after = [nm for pos, nm in hits if pos >= beat_m.end()]
            if before and after:
                name_a, name_b = before[-1], after[0]
            else:
                name_a, name_b = hits[0][1], hits[1][1]
            if name_a != name_b:
                iv_a, iv_b = intervals[name_a], intervals[name_b]
                if _intervals_overlap(iv_a, iv_b):
                    issues.append(
                        _issue(
                            "eval_claim_inside_noise",
                            "warning",
                            (
                                f"Claim asserts {name_a!r} outperforms {name_b!r}, but their plotted "
                                f"error-bar intervals overlap ({iv_a[1]:.3g}–{iv_a[2]:.3g} vs "
                                f"{iv_b[1]:.3g}–{iv_b[2]:.3g})."
                            ),
                            (
                                "Soften the headline to report overlapping intervals / statistical tie, "
                                "or run a paired test (e.g. McNemar) or larger sample before claiming a lead."
                            ),
                            ax_idx,
                        )
                    )
                    continue

        if len(hits) == 1 and sup_m is not None:
            name_a = hits[0][1]
            iv_a = intervals[name_a]
            others = [(nm, iv) for nm, iv in intervals.items() if nm != name_a]
            if not others:
                continue
            # Compare against closest rival in the claimed direction
            lower_wins = bool(re.search(r"\b(fastest|lowest|cheapest|smallest)\b", claim_text, re.IGNORECASE))
            rival_name, rival_iv = (
                min(others, key=lambda kv: kv[1][0]) if lower_wins else max(others, key=lambda kv: kv[1][0])
            )
            if _intervals_overlap(iv_a, rival_iv):
                issues.append(
                    _issue(
                        "eval_claim_inside_noise",
                        "warning",
                        (
                            f"Claim asserts {name_a!r} leads, but its plotted interval overlaps "
                            f"runner-up {rival_name!r} ({iv_a[1]:.3g}–{iv_a[2]:.3g} vs "
                            f"{rival_iv[1]:.3g}–{rival_iv[2]:.3g})."
                        ),
                        (
                            "Soften the headline to note the statistical tie with the runner-up, "
                            "or add a paired significance test (e.g. McNemar) / larger sample."
                        ),
                        ax_idx,
                    )
                )

    return issues


def _positive_axis_values(ax: Any, axis: str) -> list[float]:
    from matplotlib.container import BarContainer, ErrorbarContainer

    vals: list[float] = []
    grid_ids = {id(g) for g in (*ax.get_xgridlines(), *ax.get_ygridlines())}

    for ln in ax.lines:
        if id(ln) in grid_ids or not ln.get_visible():
            continue
        if ln.get_transform() != ax.transData:
            continue
        coords = _finite(ln.get_xdata(orig=False) if axis == "x" else ln.get_ydata(orig=False))
        vals.extend(v for v in coords if v > 0)

    for coll in ax.collections:
        if not coll.get_visible():
            continue
        get_offsets = getattr(coll, "get_offsets", None)
        if not callable(get_offsets):
            continue
        offs = get_offsets()
        if offs is None or len(offs) == 0:
            continue
        col_idx = 0 if axis == "x" else 1
        for pt in offs:
            if len(pt) > col_idx:
                v = float(pt[col_idx])
                if math.isfinite(v) and v > 0:
                    vals.append(v)

    for c in ax.containers:
        if isinstance(c, BarContainer):
            orient = getattr(c, "orientation", None) or "vertical"
            if (orient == "vertical" and axis == "y") or (orient == "horizontal" and axis == "x"):
                datavals = getattr(c, "datavalues", None)
                if datavals is not None:
                    vals.extend(float(v) for v in datavals if math.isfinite(float(v)) and float(v) > 0)
                else:
                    for r in c.patches:
                        v = float(r.get_height() if orient == "vertical" else r.get_width())
                        if math.isfinite(v) and v > 0:
                            vals.append(v)
        elif isinstance(c, ErrorbarContainer):
            data_line = c.lines[0]
            if data_line is not None:
                coords = _finite(
                    data_line.get_xdata(orig=False) if axis == "x" else data_line.get_ydata(orig=False)
                )
                vals.extend(v for v in coords if v > 0)

    return vals


def _check_linear_multidecade_cost(
    figure: Any,
    panels: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for p in panels:
        ax_idx = p["axes"]
        ax = figure.axes[ax_idx]
        for axis, scale, label in (
            ("x", ax.get_xscale(), ax.get_xlabel()),
            ("y", ax.get_yscale(), ax.get_ylabel()),
        ):
            if scale != "linear":
                continue
            clean_label = (label or "").strip()
            if not clean_label or not _MULTIDECADE_AXIS_RE.search(clean_label):
                continue
            pos_vals = _positive_axis_values(ax, axis)
            if len(pos_vals) < 2:
                continue
            vmin, vmax = min(pos_vals), max(pos_vals)
            if vmin <= 0:
                continue
            ratio = vmax / vmin
            if ratio >= 100.0:
                issues.append(
                    _issue(
                        "eval_linear_multidecade_cost",
                        "warning",
                        (
                            f"Linear {axis}-axis ({clean_label!r}) spans {ratio:,.0f}× "
                            f"({vmin:.3g} to {vmax:.3g}, ≥2 orders of magnitude), compressing smaller values."
                        ),
                        (
                            f"Switch to a log scale (ax.set_{axis}scale('log') or log_{axis}=True in "
                            "mint.relate/trend) so multi-decade cost, compute, or latency differences remain legible."
                        ),
                        ax_idx,
                    )
                )
    return issues


def audit_eval_rules(
    figure: Any,
    panels: Sequence[Mapping[str, Any]],
    *,
    claim_text: str | None,
    all_text: str,
    eval_audit: bool | None = None,
) -> list[dict[str, Any]]:
    """Run AI-benchmark audit rules and return non-blocking warning issues.

    ``eval_audit=False`` disables all rules; ``eval_audit=True`` runs them unconditionally;
    ``eval_audit=None`` (default) auto-triggers whenever benchmark/eval cues apply.
    """
    if eval_audit is False:
        return []
    explicit = eval_audit is True
    out: list[dict[str, Any]] = []
    out.extend(_check_missing_uncertainty(figure, panels, all_text, explicit=explicit))
    out.extend(_check_claim_inside_noise(figure, panels, claim_text))
    out.extend(_check_linear_multidecade_cost(figure, panels))
    return out
