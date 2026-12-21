"""trend() form for mint.explain."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
from matplotlib import dates as mdates
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
)
from matplotlib.transforms import Bbox

from ..annotations import _relax_positions_pt
from ..themes import (
    MINTFIG_THEME,
    Theme,
)
from .core import (
    _ISO_DATE,
    _SCI_LARGE_PHYSICAL,
    MAX_COLORED_SERIES,
    MAX_FACETS,
    MAX_HIGHLIGHTS,
    PT_TO_MM,
    ExplainError,
    Panel,
    _and_list,
    _apply_inline_y_ticks,
    _base_spec,
    _baseline_name,
    _change_text,
    _clear_inline_ticks,
    _Ctx,
    _data_paths,
    _date_formatter,
    _diff_with_unit,
    _draw_top_legend,
    _facet_shape,
    _FacetGrid,
    _formatter,
    _guarded,
    _halfwidth,
    _has_items,
    _interval_issue,
    _interval_mode_text,
    _is_number,
    _is_one_dimensional,
    _is_strict,
    _issue,
    _jsonable,
    _legend_extra_mm,
    _Measure,
    _names,
    _narrow_log_ticks,
    _pairs,
    _plain,
    _ratio_text,
    _record_adjustment,
    _reference_line,
    _relative_text,
    _resolve_x_unit,
    _sig_text,
    _signed,
    _Sizes,
    _slope_ci,
    _tick_label,
    _tick_label_boxes,
    _to_float,
    _unsigned,
    _value_axis,
    _values_array,
    _vs_text,
    _with_unit,
)
from .marks import tag_points

# --------------------------------------------------------------------------- #
# trend
# --------------------------------------------------------------------------- #


def _parse_x(x: Sequence[Any]) -> tuple[str, np.ndarray, list[str]]:
    """Return ``(kind, positions, display strings)`` for numeric, date or ordered-category x."""
    if x is None or isinstance(x, (str, bytes)) or _is_number(x):
        raise ExplainError(
            f"trend(x) must be a list of x positions, got {type(x).__name__}.",
            fix_hint="Pass numbers, dates (ISO strings or date objects) or ordered labels, one "
            "per value of each series.",
        )
    xs = list(x)
    if len(xs) < 2:
        raise ExplainError(
            "trend() needs at least two x positions.",
            fix_hint="Use compare() for a single point in time.",
        )
    if all(_is_number(v) for v in xs):
        arr = np.asarray([float(v) for v in xs], dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ExplainError(
                "trend(x) contains a missing or infinite x value.",
                fix_hint="Drop the positions with no x (and their series values) first.",
            )
        return "number", arr, [_x_text(v) for v in arr]
    if all(isinstance(v, (datetime, date, np.datetime64)) for v in xs) or all(
        isinstance(v, str) and _ISO_DATE.match(v) for v in xs
    ):
        try:
            stamps = np.array([np.datetime64(v) for v in xs], dtype="datetime64[s]")
        except ValueError as exc:
            raise ExplainError(
                f"trend(x) dates could not be read ({exc}).",
                fix_hint="Pass ISO dates such as '2026-01-31' or date/datetime objects.",
            ) from exc
        days = stamps.astype("datetime64[D]")
        if np.all(stamps == days):
            shown = [str(v)[:10] for v in xs]
        else:  # sub-day data: a fact reading "from 2026-01-01 to 2026-01-01" says nothing
            shown = [str(v).replace("T", " ")[:16] for v in stamps]
        return "date", np.asarray(mdates.date2num(stamps), dtype=float), shown
    return "category", np.arange(len(xs), dtype=float), [str(v) for v in xs]


def _with_x_unit(text: str, x_unit: str | None) -> str:
    """An x value with its unit for facts ("19 h", "40%"); unchanged without one."""
    if not x_unit:
        return text
    return f"{text}{x_unit}" if x_unit.startswith("%") else f"{text} {x_unit}"


def _x_text(v: float) -> str:
    """An x value in facts: years plain, others to three significant figures ("3.03")."""
    if v == round(v) and 1000 <= v <= 2200:
        return f"{v:.0f}"
    return _sig_text(float(v), large=_SCI_LARGE_PHYSICAL)


def _series_map(series: object, n: int) -> tuple[dict[str, np.ndarray], bool]:
    """``({name: values}, single)``; a mapping, a pandas DataFrame, or one bare sequence."""
    if series is None:
        return {}, False
    from .._tabular import is_row_records

    if is_row_records(series):
        cols = list(dict.fromkeys(str(k) for row in series for k in row))  # type: ignore[union-attr]
        shown = ", ".join(repr(c) for c in cols[:8])
        raise ExplainError(
            f"trend(series) received row-shaped dicts (columns: {shown}) instead of wide series.",
            fix_hint=(
                'Pass tidy rows via data=: mint.trend("x_col", "series_col", y="y_col", data=rows), '
                'or pivot wide first (e.g. df.pivot(index="x", columns="series", values="y")).'
            ),
        )
    if _has_items(series) and not _is_one_dimensional(series):
        raw = {str(k): v for k, v in _pairs(series)}
        single = False
    elif (
        isinstance(series, Sequence)
        and not isinstance(series, (str, bytes))
        and series
        and all(
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes))
            and len(item) == 2
            and isinstance(item[0], str)
            for item in series
        )
    ):
        raise ExplainError(
            "trend(series) expects a dict mapping series name -> list of values, got a list of pairs.",
            fix_hint='Pass a dict such as {"checkout": [540, 560, 980], "search": [450, 460, 455]}.',
        )
    else:
        raw = {"": series}
        single = True
    out: dict[str, np.ndarray] = {}
    for name, values in raw.items():
        arr = _values_array(values, f"trend(series[{name!r}])")
        if arr.ndim != 1 or arr.size != n:
            raise ExplainError(
                f"trend(series[{name!r}]) has {arr.size} values but x has {n}.",
                fix_hint="Every series must have one value per x position (None for gaps).",
            )
        out[name] = arr
    if not out:
        raise ExplainError("trend(series) is empty.", fix_hint="Pass at least one series.")
    return out, single


def _replicates(points: object, n: int, names_hint: Sequence[str]) -> dict[str, list[np.ndarray]]:
    """Read ``trend(points=...)``: per series, the raw replicate values at each x."""
    hint = (
        'Pass points={"name": [[replicates at x0], [replicates at x1], ...]} or '
        "{name: 2-D array of shape (n_x, n_replicates)}; use NaN or an empty list where an x "
        "has no measurement."
    )
    if _has_items(points) and not _is_one_dimensional(points):
        raw = {str(k): v for k, v in _pairs(points)}
    elif len(names_hint) <= 1:
        raw = {names_hint[0] if names_hint else "": points}
    else:
        raise ExplainError("trend(points) must map series names to replicates.", fix_hint=hint)
    out: dict[str, list[np.ndarray]] = {}
    for name, rows in raw.items():
        if isinstance(rows, (str, bytes)) or _is_number(rows) or rows is None:
            raise ExplainError(
                f"trend(points[{name!r}]) is not a list of replicates.", fix_hint=hint
            )
        rows_list = list(rows)  # type: ignore[call-overload]
        if len(rows_list) != n:
            raise ExplainError(
                f"trend(points[{name!r}]) has {len(rows_list)} rows but x has {n}.",
                fix_hint=hint,
            )
        per_x: list[np.ndarray] = []
        for row in rows_list:
            if row is None or _is_number(row):
                arr = np.asarray([np.nan if row is None else float(row)], dtype=float)
            else:
                arr = _values_array(row, f"trend(points[{name!r}])")
            per_x.append(arr[np.isfinite(arr)])
        out[name] = per_x
    return out


def _trend_bands(
    band: object, data: dict[str, np.ndarray], n: int
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any], set[str]]:
    """Read ``trend(band=...)``: per series (low, high) sequences, half-width sequence or number.

    Returns the absolute bounds, the per-series normalised spec, and the modes read.
    """
    hint = (
        "Per series pass (low_values, high_values) as absolute bounds, one half-width per x, "
        'or one number for a constant \N{PLUS-MINUS SIGN} band, e.g. band={"a": 0.5}.'
    )
    names = list(data)
    if band is None:
        return {}, {}, set()
    if _has_items(band) and not _is_one_dimensional(band):
        raw = {str(k): v for k, v in _pairs(band)}
    elif len(names) == 1:
        raw = {names[0]: band}
    else:
        raise ExplainError(
            "trend(band) must map series names to bands when there are several series.",
            fix_hint=hint,
        )
    bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    spec: dict[str, Any] = {}
    modes: set[str] = set()
    for name, entry in raw.items():
        if name not in data:
            raise ExplainError(
                f"trend(band) names {name!r}, which is not a series.",
                fix_hint=f"Use one of: {', '.join(map(repr, names))}.",
            )
        values = data[name]
        if _is_number(entry):
            hw = _halfwidth(entry, f"trend(band[{name!r}])")
            bounds[name] = (values - hw, values + hw)
            spec[name] = hw
            modes.add("halfwidth")
            continue
        try:
            arr = np.asarray(
                [[np.nan if v is None else float(v) for v in part] for part in entry]  # type: ignore[union-attr]
                if not isinstance(entry, np.ndarray)
                else entry,
                dtype=float,
            )
        except (TypeError, ValueError):
            try:
                arr = np.asarray(
                    [np.nan if v is None else float(v) for v in entry],  # type: ignore[union-attr]
                    dtype=float,
                )
            except (TypeError, ValueError) as exc:
                raise ExplainError(f"trend(band[{name!r}]) is not numeric.", fix_hint=hint) from exc
        if arr.ndim == 2 and arr.shape == (2, n):
            low, high = arr[0], arr[1]
            ok = np.isfinite(low) & np.isfinite(high) & np.isfinite(values)
            if np.any(low[ok] > high[ok]) or np.any(
                (values[ok] < low[ok] - 1e-12 * np.abs(values[ok]))
                | (values[ok] > high[ok] + 1e-12 * np.abs(values[ok]))
            ):
                raise ExplainError(
                    f"trend(band[{name!r}]) (low, high) does not bracket the series values.",
                    fix_hint="Pass absolute (low, high) bounds, not +/- offsets; for a symmetric "
                    "band pass the half-widths (one sequence) or one number.",
                )
            bounds[name] = (low, high)
            spec[name] = [low.tolist(), high.tolist()]
            modes.add("bounds")
        elif arr.ndim == 1 and arr.size == n:
            if np.any(arr[np.isfinite(arr)] < 0):
                raise ExplainError(
                    f"trend(band[{name!r}]) has a negative half-width.", fix_hint=hint
                )
            bounds[name] = (values - arr, values + arr)
            spec[name] = arr.tolist()
            modes.add("halfwidth")
        else:
            raise ExplainError(
                f"trend(band[{name!r}]) has shape {arr.shape}; with {n} x positions expected "
                f"(2, {n}) bounds, {n} half-widths or one number.",
                fix_hint=hint,
            )
    return bounds, spec, modes


def _r2_text(r2: float) -> str:
    """R² to three decimals, four when it would otherwise read as 1.000."""
    return f"{r2:.4f}" if 0.9995 <= r2 < 1.0 else f"{r2:.3f}"


def _log_trend_facts(
    data: Mapping[str, np.ndarray],
    names: Sequence[str],
    xpos: np.ndarray,
    x_kind: str,
    log_x: bool,
    label: str | None,
    x_text: Sequence[str] | None = None,
    x_unit: str | None = None,
    spiked: Collection[str] = (),
    power_names: Sequence[str] | None = None,
) -> list[str]:
    """Facts a log-scale trend is judged by: slopes of log₁₀(y) and peak ratios; on
    log-log axes (``log_x``) the power-law exponent of each of ``power_names`` with its
    95% CI and R².

    The least-squares slope of log₁₀(y) against x (plotted x units, numeric linear x
    only) with its R² lets an agent check an Arrhenius or exponential claim. A series
    that rises then falls (or falls then rises) is fitted on each side of its interior
    peak (or trough), never across it: one line through a rise and a decay describes
    neither (an absorption phase would hide the elimination rate). When the peak is
    not an endpoint, its ratio to the first and last values (unrounded), except for
    ``spiked`` series, whose event-marked spike is stated against the median before it.
    """
    per = f"per {x_unit}" if x_unit else "per unit x"
    log10 = "log\N{SUBSCRIPT ONE}\N{SUBSCRIPT ZERO}"

    def _slope_fact(shown: str, sel: np.ndarray, arr: np.ndarray, where: str) -> str | None:
        lx, ly = xpos[sel].astype(float), np.log10(arr[sel])
        if sel.size < 3 or np.ptp(lx) <= 0:
            return None
        slope, icept = np.polyfit(lx, ly, 1)
        resid = ly - (slope * lx + icept)
        total = float(((ly - ly.mean()) ** 2).sum())
        r2 = 1.0 - float((resid**2).sum()) / total if total > 0 else float("nan")
        return (
            f"{shown}: {log10} slope {_sig_text(float(slope), 3)} {per}{where}"
            + (f", R\N{SUPERSCRIPT TWO} = {_r2_text(r2)}" if math.isfinite(r2) else "")
        )

    def _power_fact(shown: str, sel: np.ndarray, arr: np.ndarray, where: str) -> str | None:
        """Log-log axes: the power-law exponent (slope of log y on log x) with its 95% CI."""
        lx, ly = np.log10(xpos[sel].astype(float)), np.log10(arr[sel])
        if sel.size < 3 or np.ptp(lx) <= 0:
            return None
        slope, icept = np.polyfit(lx, ly, 1)
        resid = ly - (slope * lx + icept)
        total = float(((ly - ly.mean()) ** 2).sum())
        r2 = 1.0 - float((resid**2).sum()) / total if total > 0 else float("nan")
        lo, hi = _slope_ci(lx, ly, float(slope), float(icept))
        ci = ""
        if math.isfinite(lo) and math.isfinite(hi):
            joint = " to " if lo < 0 else "\N{EN DASH}"
            ci = f" (95% CI {_sig_text(lo, 3)}{joint}{_sig_text(hi, 3)})"
        return (
            f"{shown}: y \N{PROPORTIONAL TO} x^{_sig_text(float(slope), 3)}{ci}{where}"
            + (f", R\N{SUPERSCRIPT TWO} = {_r2_text(r2)}" if math.isfinite(r2) else "")
        )

    out: list[str] = []
    if x_kind == "number" and log_x:
        # A straight line on log-log axes is a power law: its exponent is the claim
        # ("loss falls as compute^−0.063"), checkable only with its interval. Every
        # series (``power_names``, grey ones too): "faster than the others" needs theirs.
        for name in names if power_names is None else power_names:
            arr = data[name]
            ok = np.isfinite(arr) & (arr > 0)
            if ok.sum() >= 3:
                fact = _power_fact(name or (label or "value"), np.flatnonzero(ok), arr, "")
                out += [fact] if fact else []
    for name in names:
        arr = data[name]
        ok = np.isfinite(arr) & (arr > 0)
        shown = name or (label or "value")
        if x_kind == "number" and not log_x and ok.sum() >= 3:
            sel = np.flatnonzero(ok)
            vals = arr[sel]
            turn, kind = None, ""
            if 0 < int(np.argmax(vals)) < sel.size - 1:
                turn, kind = int(np.argmax(vals)), "peak"
            elif 0 < int(np.argmin(vals)) < sel.size - 1:
                turn, kind = int(np.argmin(vals)), "trough"
            if turn is None:
                fact = _slope_fact(shown, sel, arr, "")
                out += [fact] if fact else []
            else:
                at = (x_text or [_x_text(float(v)) for v in xpos])[int(sel[turn])]
                for seg, where in (
                    (sel[: turn + 1], f" up to the {kind} at {at}"),
                    (sel[turn:], f" from the {kind} at {at} on"),
                ):
                    fact = _slope_fact(shown, seg, arr, where)
                    out += [fact] if fact else []
        idx = np.flatnonzero(ok)
        if idx.size >= 3 and name not in spiked:
            peak = int(idx[int(np.argmax(arr[idx]))])
            if peak not in (int(idx[0]), int(idx[-1])):
                top = float(arr[peak])
                out.append(
                    f"{shown}: peak is {_ratio_text(top / float(arr[idx[0]]))} the first value "
                    f"and {_ratio_text(top / float(arr[idx[-1]]))} the last"
                )
    return out


def _reference_crossings(
    ref: tuple[float, str],
    names: Sequence[str],
    data: Mapping[str, np.ndarray],
    xpos: np.ndarray,
    x_kind: str,
    x_text: Sequence[str],
    log: bool,
    log_x: bool,
    label: str | None,
    x_unit: str | None = None,
    noise: float = 0.0,
    unit: str | None = None,
) -> list[str]:
    """Where each named series first crosses the reference value.

    Interpolated linearly between the two bracketing measured x positions (in log
    space on a log axis, matching the straight segments drawn there). Series that
    never cross are skipped, and so is a crossing within ``noise`` of the line on
    both sides (a flat series jittering about it).
    """
    value, ref_text = ref
    # The reference as the caller gave it ("50", not "50.0" from the series' digits).
    ref_fmt = _formatter([value], log=log)
    out: list[str] = []
    target = math.log10(value) if log and value > 0 else value
    stays: dict[tuple[str, bool], list[str]] = {
        (side, strict): [] for strict in (True, False) for side in ("above", "below")
    }
    for name in names:
        arr = data[name]
        idx = np.flatnonzero(np.isfinite(arr))
        if idx.size < 2:
            continue
        ys = np.log10(arr[idx]) if log else arr[idx]
        xs = np.log10(xpos[idx]) if log_x else xpos[idx].astype(float)
        diff = ys - target
        where: str | None = None
        for k in range(idx.size):
            if diff[k] == 0:
                if k == 0:
                    continue  # starting on the line is not a crossing
                near = [abs(diff[j]) for j in (k - 1, k + 1) if 0 <= j < idx.size]
                if all(v < noise for v in near):
                    continue
                at = xs[k]
                exact = True
            elif k + 1 < idx.size and diff[k] * diff[k + 1] < 0:
                if abs(diff[k]) < noise and abs(diff[k + 1]) < noise:
                    continue
                t = diff[k] / (diff[k] - diff[k + 1])
                at = xs[k] + t * (xs[k + 1] - xs[k])
                exact = False
            else:
                continue
            if x_kind == "category":
                where = (
                    f"at {x_text[idx[k]]}"
                    if exact
                    else f"between {x_text[idx[k]]} and {x_text[idx[k + 1]]}"
                )
            elif x_kind == "date":
                when = mdates.num2date(float(at)).date().isoformat()
                where = f"at {'' if exact else 'about '}{when}"
            else:
                x_val = 10**at if log_x else at
                where = (
                    f"at {'' if exact else 'about '}"
                    f"{_with_x_unit(_sig_text(float(x_val), 2), x_unit)}"
                )
            break
        shown = name or (label or "value")
        if where is None:
            # Never crosses: say on which side it stays, so "only X stays above the
            # line" can be checked against every series, not only those that cross.
            for side, strict, holds in (
                ("above", True, (diff >= 0).all()),
                ("below", True, (diff <= 0).all()),
                ("above", False, (diff >= -noise).all()),
                ("below", False, (diff <= noise).all()),
            ):
                if holds:
                    stays[(side, strict)].append(shown)
                    break
            continue
        named = f" ({ref_text})" if ref_text else ""
        out.append(f"{shown} crosses {_with_unit(ref_fmt(value), unit)}{named} {where}")
    named = f" ({ref_text})" if ref_text else ""
    for (side, strict), who in stays.items():
        if who:
            verb = "stays" if len(who) == 1 else "stay"
            out.append(
                f"{_and_list(who)} {verb} {side} {_with_unit(ref_fmt(value), unit)}{named} throughout"
                + ("" if strict else " (to within noise)")
            )
    return out


def _crossing_fact(
    a: str, b: str, diff: np.ndarray, x_text: Sequence[str], noise: float = 0.0
) -> str | None:
    """How often ``a`` and ``b`` swap order, ignoring exact ties.

    One swap: "a first crosses above b at x". Several: "a and b cross 4 times; a is
    above b from x on", or "...; they end level/tangled" when the last stretch is
    shorter than two points. A swap where the gap is under ``noise`` on both sides
    (two curves level at ~0%, apart only by assay noise) is not a crossing.
    """
    finite = np.flatnonzero(np.isfinite(diff))
    idxs = np.flatnonzero(np.isfinite(diff) & (diff != 0))
    if idxs.size < 2:
        return None
    signs = np.sign(diff[idxs])
    size = np.abs(diff[idxs])
    swaps = np.flatnonzero(
        (signs[1:] != signs[:-1]) & ~((size[1:] < noise) & (size[:-1] < noise))
    )
    if swaps.size == 0:
        return None
    if swaps.size == 1:
        k = int(idxs[int(swaps[0]) + 1])
        before = signs[int(swaps[0])]
        return f"{a} first crosses {'above' if before < 0 else 'below'} {b} at {x_text[k]}"
    last_start = int(swaps[-1]) + 1
    head = f"{a} and {b} cross {swaps.size} times"
    if idxs.size - last_start >= 2:
        side = "above" if signs[last_start] > 0 else "below"
        return f"{head}; {a} is {side} {b} from {x_text[int(idxs[last_start])]} on"
    level = finite.size and int(finite[-1]) != int(idxs[-1])
    return f"{head}; they end {'level' if level else 'tangled'}"


def _trend_baseline_facts(
    compared: Sequence[str],
    base: str,
    data: Mapping[str, np.ndarray],
    x_text: Sequence[str],
    *,
    unit: str | None,
    fmt: str | None,
    log: bool,
) -> list[str]:
    """Each series against the baseline: at the last shared x and as the median gap over x."""
    rows: list[tuple[str, int, float, float, np.ndarray]] = []
    for name in compared:
        both = np.flatnonzero(np.isfinite(data[name]) & np.isfinite(data[base]))
        if not both.size:
            continue
        idx = int(both[-1])
        rows.append((name, idx, float(data[name][idx]), float(data[base][idx]), both))
    gaps = [
        g
        for name, idx, va, vb, both in rows
        for g in (va - vb, float(np.median(data[name][both] - data[base][both])))
    ]
    diff_fmt = _formatter(gaps or [0.0], fmt, unit=unit)
    out: list[str] = []
    for name, idx, va, vb, both in rows:
        a, b = data[name][both], data[base][both]
        pos = (a > 0) & (b > 0)
        ratio = float(np.median(a[pos] / b[pos])) if pos.sum() == both.size else float("nan")
        shown = name or "series"
        if log:
            out.append(
                f"{shown} vs {base}: {_ratio_text(va / vb)} at {x_text[idx]}; median ratio "
                f"{_ratio_text(ratio)} over {both.size} shared points"
            )
            continue
        gap = float(np.median(a - b))
        median_text = _diff_with_unit(_signed(diff_fmt(gap)), unit)
        rel = _relative_text(ratio, 1.0, unit) if math.isfinite(ratio) else None
        out.append(
            f"{shown} vs {base}: {_vs_text(va, vb, unit=unit, diff_fmt=diff_fmt)} at "
            f"{x_text[idx]}; median gap {median_text}"
            + (f" ({rel})" if rel else "")
            + f" over {both.size} shared points"
        )
    return out


def _event_facts(
    events: Sequence[tuple[float, str]],
    names: Sequence[str],
    data: Mapping[str, np.ndarray],
    xpos: np.ndarray,
    *,
    unit: str | None,
    fmt: str | None,
    log: bool,
    label: str | None,
) -> tuple[list[str], set[str]]:
    """Each series' median before an event and from it on (up to the neighbouring events).

    "us-west: median 1,500 ms before config change → 2,190 ms from it on (+46%)": the
    fact the event marker exists for. Needs >= 2 finite points on each side. Also
    returns the series whose spike an event marks (stated against the median before it).
    """
    cuts = sorted(pos for pos, _ in events)
    rows: list[tuple[str, str, float, float, float | None]] = []
    for pos, text in events:
        k = cuts.index(pos)
        lo = cuts[k - 1] if k > 0 else -np.inf
        hi = cuts[k + 1] if k + 1 < len(cuts) else np.inf
        for name in names:
            arr = data[name]
            ok = np.isfinite(arr)
            before = arr[ok & (xpos >= lo) & (xpos < pos)]
            after = arr[ok & (xpos >= pos) & (xpos < hi)]
            if before.size < 2 or after.size < 2:
                continue
            # The event day holds the series' peak (a spike): its value is the fact.
            peak = int(np.nanargmax(arr))
            spike = float(arr[peak]) if xpos[peak] == pos else None
            rows.append((name, text, float(np.median(before)), float(np.median(after)), spike))
    if not rows:
        return [], set()
    level_fmt = _formatter(
        [v for r in rows for v in (r[2], r[3], *([r[4]] if r[4] is not None else []))],
        fmt,
        unit=unit,
        log=log,
    )
    diff_fmt = _formatter([r[3] - r[2] for r in rows], fmt, unit=unit)
    out: list[str] = []
    spiked: set[str] = set()
    for name, text, mb, ma, spike in rows:
        if log:
            rel: str | None = _ratio_text(ma / mb) if mb > 0 and ma > 0 else None
        elif unit is not None and unit.strip().startswith("%"):
            rel = _diff_with_unit(_signed(diff_fmt(ma - mb)), unit)
        else:
            rel = _relative_text(ma, mb, None)
        day = ""
        if spike is not None and mb > 0 and spike > 0:
            day = (
                f"; on the {text} day {_with_unit(level_fmt(spike), unit)}, "
                f"{_ratio_text(spike / mb)} the median before"
            )
            spiked.add(name)
        out.append(
            f"{name or (label or 'value')}: median {_with_unit(level_fmt(mb), unit)} before {text} "
            f"\N{RIGHTWARDS ARROW} {_with_unit(level_fmt(ma), unit)} from it on"
            + (f" ({rel})" if rel else "")
            + day
        )
    return out, spiked


def _context_fact(
    rest: Sequence[str],
    data: Mapping[str, np.ndarray],
    *,
    spikes: bool,
    unit: str | None,
    fmt: str | None,
    log: bool,
) -> str | None:
    """One fact for the grey context series of a highlighted trend, each against itself.

    When a highlighted series spikes: how far the others' peaks rise above their own
    medians ("the other 4 peak within 1.6× of their medians"). Otherwise how they moved
    from first to last value: a fold range on a log axis, points for "%" units, a percent
    change where it is meaningful, else the absolute change.
    """
    rest = list(rest)
    if not rest:
        return None
    one = len(rest) == 1
    who = f"the other series, {rest[0]}," if one else f"the other {len(rest)}"
    if spikes:
        ratios = []
        for nm in rest:
            finite = data[nm][np.isfinite(data[nm])]
            med, top = float(np.median(finite)), float(finite.max())
            if med <= 0 or top <= 0:
                return None
            ratios.append(top / med)
        return (
            f"{who} {'peaks' if one else 'peak'} within {_ratio_text(max(ratios))} of "
            f"{'its own median' if one else 'their own medians'}"
        )
    ends = {nm: (_first_finite(data[nm])[1], _last_finite(data[nm])[1]) for nm in rest}
    if log:
        if any(a <= 0 or b <= 0 for a, b in ends.values()):
            return None
        folds = sorted(b / a for a, b in ends.values())
        shown = [_ratio_text(f) for f in (folds[0], folds[-1])]
        span = shown[0] if one or shown[0] == shown[1] else f"{shown[0]} to {shown[1]}"
        noun = "its first value" if one else "their first values"
        return f"{who} {'ends' if one else 'end'} at {span} {noun}"
    points = unit is not None and unit.strip().startswith("%")
    rels = [None if points else _relative_text(b, a, None) for a, b in ends.values()]
    if not points and all(rels):
        by = sorted(ends, key=lambda nm: (ends[nm][1] - ends[nm][0]) / abs(ends[nm][0]))
        lo_t = _relative_text(ends[by[0]][1], ends[by[0]][0], None)
        hi_t = _relative_text(ends[by[-1]][1], ends[by[-1]][0], None)
    else:
        by = sorted(ends, key=lambda nm: ends[nm][1] - ends[nm][0])
        delta_fmt = _formatter([b - a for a, b in ends.values()], fmt, unit=unit)
        lo_t, hi_t = (
            _diff_with_unit(_signed(delta_fmt(ends[nm][1] - ends[nm][0])), unit)
            for nm in (by[0], by[-1])
        )
    span = lo_t if one or lo_t == hi_t else f"{lo_t} to {hi_t}"
    return f"{who} {'changes' if one else 'change'} by {span} from first to last value"


def _first_finite(arr: np.ndarray) -> tuple[int, float]:
    idx = int(np.flatnonzero(np.isfinite(arr))[0])
    return idx, float(arr[idx])


def _last_finite(arr: np.ndarray) -> tuple[int, float]:
    idx = int(np.flatnonzero(np.isfinite(arr))[-1])
    return idx, float(arr[idx])


def _isolated(arr: np.ndarray) -> np.ndarray:
    """Finite points with no finite neighbour on either side (a line cannot show them)."""
    finite = np.isfinite(arr)
    left = np.concatenate([[False], finite[:-1]])
    right = np.concatenate([finite[1:], [False]])
    return finite & ~left & ~right


def _draw_fit_curve(
    ax: Axes,
    xpos: np.ndarray,
    arr: np.ndarray,
    *,
    fit_mode: str,
    color: str,
    scale: float,
) -> None:
    """Overlay a dashed OLS trendline (linear, log-linear, or power-law) within finite x span."""
    ok = np.isfinite(xpos) & np.isfinite(arr)
    if fit_mode in {"log", "power"}:
        ok = ok & (arr > 0)
    if fit_mode == "power":
        ok = ok & (xpos > 0)
    if int(ok.sum()) < 3:
        return
    xs = xpos[ok].astype(float)
    ys = arr[ok].astype(float)
    if float(np.ptp(xs)) <= 0:
        return

    if fit_mode == "power":
        lx, ly = np.log10(xs), np.log10(ys)
        slope, icept = np.polyfit(lx, ly, 1)
        grid_x = np.geomspace(float(xs.min()), float(xs.max()), 60)
        grid_y = 10.0 ** (slope * np.log10(grid_x) + icept)
    elif fit_mode == "log":
        ly = np.log10(ys)
        slope, icept = np.polyfit(xs, ly, 1)
        grid_x = np.linspace(float(xs.min()), float(xs.max()), 60)
        grid_y = 10.0 ** (slope * grid_x + icept)
    else:
        slope, icept = np.polyfit(xs, ys, 1)
        grid_x = np.linspace(float(xs.min()), float(xs.max()), 2)
        grid_y = slope * grid_x + icept

    ax.plot(
        grid_x,
        grid_y,
        color=color,
        linewidth=1.15 * scale,
        linestyle=(0, (4, 2.5)),
        alpha=0.82,
        zorder=4.5,
        label="_fit",
    )


_DAYS_PER_MONTH = 365.2425 / 12.0


def _doubling_facts(
    names: Sequence[str],
    data: Mapping[str, np.ndarray],
    xpos: np.ndarray,
    *,
    x_kind: str,
    x_unit: str | None,
    label: str | None,
    since: str | None = None,
) -> list[str]:
    """``trend(fit="log")``: the doubling (or halving) time of each fitted series.

    An exponential fit (least squares on log y) is read as the x distance over which
    the series doubles, with the 95% CI of the slope carried through and R². On a
    date axis the time is in hours, days, months or years, whichever reads plainly.
    """
    out: list[str] = []
    if x_kind == "category":
        return out
    for name in names:
        arr = data[name]
        ok = np.isfinite(xpos) & np.isfinite(arr) & (arr > 0)
        if int(ok.sum()) < 3 or float(np.ptp(xpos[ok])) <= 0:
            continue
        xs, ly = xpos[ok].astype(float), np.log2(arr[ok].astype(float))
        slope, icept = np.polyfit(xs, ly, 1)
        if slope == 0:
            continue
        resid = ly - (slope * xs + icept)
        total = float(((ly - ly.mean()) ** 2).sum())
        r2 = 1.0 - float((resid**2).sum()) / total if total > 0 else float("nan")
        lo, hi = _slope_ci(xs, ly, float(slope), float(icept))
        times = [1.0 / abs(float(slope))]
        if math.isfinite(lo) and math.isfinite(hi) and lo * hi > 0:
            times += sorted([1.0 / abs(lo), 1.0 / abs(hi)])
        if x_kind == "date":
            span = times[0]
            per, scale = (
                ("hours", 1.0 / 24.0) if span < 2.0
                else ("days", 1.0) if span < 60.0
                else ("months", _DAYS_PER_MONTH) if span < 730.0
                else ("years", 365.2425)
            )
        else:
            per, scale = (x_unit or "x units"), 1.0
        shown = [_sig_text(t / scale, 2) for t in times]
        ci = f" (95% CI {shown[1]}\N{EN DASH}{shown[2]})" if len(shown) == 3 else ""
        verb = "doubles" if slope > 0 else "halves"
        out.append(
            f"{name or (label or 'value')}: {verb} every {shown[0]} {per}{ci}"
            + (f", R\N{SUPERSCRIPT TWO} = {_r2_text(r2)}" if math.isfinite(r2) else "")
            + f", exponential fit over {int(ok.sum())} points"
            + (f" from {since}" if since else "")
        )
    return out


# Ticks a reader names on a log axis of durations, in seconds, coarse to fine.
_DURATION_STEPS: tuple[tuple[float, str], ...] = (
    (1.0, "1 s"), (10.0, "10 s"), (60.0, "1 min"), (600.0, "10 min"), (3600.0, "1 hour"),
    (8 * 3600.0, "8 hours"), (2 * 86400.0, "2 days"), (14 * 86400.0, "2 weeks"),
    (91.3 * 86400.0, "3 months"), (2 * 365.2425 * 86400.0, "2 years"),
)
_DURATION_FINE: tuple[tuple[float, str], ...] = (
    (2.0, "2 s"), (5.0, "5 s"), (30.0, "30 s"), (2 * 60.0, "2 min"), (5 * 60.0, "5 min"),
    (15 * 60.0, "15 min"), (30 * 60.0, "30 min"), (2 * 3600.0, "2 hours"),
    (4 * 3600.0, "4 hours"), (86400.0, "1 day"), (7 * 86400.0, "1 week"),
    (30.44 * 86400.0, "1 month"), (365.2425 * 86400.0, "1 year"),
)
_DURATION_UNITS: dict[str, float] = {
    "ms": 1e-3, "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
}


def _duration_seconds(unit: str | None) -> float | None:
    """Seconds in one ``unit`` ("min" -> 60), or None when it is not a time unit."""
    return _DURATION_UNITS.get((unit or "").strip().lower())


def _duration_text(value: float, per_unit: float) -> str:
    """A duration in the largest unit that keeps it at or above 1: "17 hours", "4.0 min"."""
    secs = value * per_unit
    for size, word in ((365.2425 * 86400.0, "years"), (86400.0, "days"), (3600.0, "hours"),
                       (60.0, "min"), (1.0, "s")):
        if secs >= size or size == 1.0:
            shown = _sig_text(secs / size, 2)
            if word in {"hours", "days", "years"} and shown == "1":
                word = word[:-1]
            return f"{shown} {word}"
    return _sig_text(secs, 2)  # pragma: no cover


def _duration_log_ticks(axis: Any, lo: float, hi: float, per_unit: float) -> tuple[float, float]:
    """Log-axis ticks at durations a person names (1 min, 1 hour, 8 hours), in ``unit``s.

    Widens ``lo`` down to the coarse step just below it when that is near (within 3x),
    so the lowest data sit above a labelled tick; falls back to finer steps when fewer
    than three coarse ones fall in range. Returns the limits to set.
    """
    steps = [(s / per_unit, t) for s, t in _DURATION_STEPS]
    below = [v for v, _ in steps if v <= lo]
    if below and lo / below[-1] <= 3.0:
        lo = below[-1]
    inside = [(v, t) for v, t in steps if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9)]
    if len(inside) < 3:
        fine = sorted([*steps, *((s / per_unit, t) for s, t in _DURATION_FINE)])
        inside = [(v, t) for v, t in fine if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9)]
        while len(inside) > 6:
            inside = inside[::2]
    axis.set_major_locator(FixedLocator([v for v, _ in inside]))
    names = {round(math.log10(v), 6): t for v, t in inside}
    axis.set_major_formatter(
        FuncFormatter(lambda v, _p: names.get(round(math.log10(v), 6), "") if v > 0 else "")
    )
    axis.set_minor_formatter(NullFormatter())
    axis.set_minor_locator(FixedLocator([]))
    return lo, hi


def _parse_point_labels(
    point_labels: Mapping[Any, str] | None, x_kind: str, x_text: Sequence[str]
) -> tuple[list[tuple[float, str]], dict[str, str]]:
    """Validate ``trend(point_labels={x: "name"})`` (at most eight)."""
    if point_labels is None:
        return [], {}
    if not _has_items(point_labels):
        raise ExplainError(
            f"trend(point_labels) must map x positions to names, got {type(point_labels).__name__}.",
            fix_hint='e.g. point_labels={"2025-02-24": "claude-3-7-sonnet"}.',
        )
    pairs = _pairs(point_labels)
    if len(pairs) > MAX_POINT_LABELS:
        raise ExplainError(
            f"trend(point_labels) got {len(pairs)} labels; at most {MAX_POINT_LABELS} stay legible.",
            fix_hint="Label the points the claim needs (first, last, the landmarks); leave the rest as context.",
        )
    parsed: list[tuple[float, str]] = []
    spec: dict[str, str] = {}
    for at, text in pairs:
        name = str(text).strip()
        if not name:
            raise ExplainError(
                f"trend(point_labels[{at!r}]) is empty.", fix_hint="Give each labelled point a name."
            )
        parsed.append((_parse_x_point(at, x_kind, x_text, "trend(point_labels) key"), name))
        spec[str(_jsonable(at))] = name
    return parsed, spec


def _linear_fit_facts(
    names: Sequence[str],
    data: Mapping[str, np.ndarray],
    xpos: np.ndarray,
    *,
    x_kind: str,
    unit: str | None,
    x_unit: str | None,
    label: str | None,
    since: str | None = None,
) -> list[str]:
    """Compute linear OLS slope (with 95% CI) and R² facts when ``trend(fit='linear'|True)``.

    On a date axis the slope is stated per year, month or day, whichever unit the
    fitted span is at least two of (dates are in days on the axis)."""
    out: list[str] = []
    if x_kind == "category":
        return out
    for name in names:
        arr = data[name]
        ok = np.isfinite(xpos) & np.isfinite(arr)
        if int(ok.sum()) < 3:
            continue
        xs = xpos[ok].astype(float)
        ys = arr[ok].astype(float)
        if float(np.ptp(xs)) <= 0:
            continue
        slope, icept = np.polyfit(xs, ys, 1)
        resid = ys - (slope * xs + icept)
        total = float(((ys - ys.mean()) ** 2).sum())
        r2 = 1.0 - float((resid**2).sum()) / total if total > 0 else float("nan")
        lo, hi = _slope_ci(xs, ys, float(slope), float(icept))
        per = f" per {x_unit}" if x_unit else " per x unit"
        if x_kind == "date":
            days = float(np.ptp(xs))
            per, scale = (
                (" per year", 365.2425) if days >= 2 * 365.2425
                else (" per month", _DAYS_PER_MONTH) if days >= 2 * _DAYS_PER_MONTH
                else (" per day", 1.0)
            )
            slope, lo, hi = slope * scale, lo * scale, hi * scale
        ci = ""
        if math.isfinite(lo) and math.isfinite(hi):
            joint = " to " if lo < 0 else "\N{EN DASH}"
            ci = f" (95% CI {_sig_text(lo, 3)}{joint}{_sig_text(hi, 3)})"
        shown = name or (label or "value")
        slope_txt = _diff_with_unit(_signed(_sig_text(float(slope), 3)), unit)
        r2_txt = f", R\N{SUPERSCRIPT TWO} = {r2:.2f}" if math.isfinite(r2) else ""
        out.append(
            f"{shown}: linear fit slope {slope_txt}{per}{ci}{r2_txt}"
            + (f", over {int(ok.sum())} points from {since}" if since else "")
        )
    return out


@_guarded("trend", aliases={"measure": "label"})
def trend(
    x: Sequence[Any] | str,
    series: Mapping[str, Sequence[float]] | Sequence[float] | str | None = None,
    *,
    y: str | None = None,
    data: Any = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    x_label: str | None = None,
    x_unit: str | None = None,
    highlight: str | Sequence[str] | None = None,
    baseline: str | None = None,
    facet: bool = False,
    band: Any = None,
    band_label: str | None = None,
    points: Any = None,
    points_label: str | None = None,
    events: Mapping[Any, str] | None = None,
    reference: float | tuple[float, str] | None = None,
    zero: bool = False,
    log: bool = False,
    log_y: bool | None = None,
    log_x: bool = False,
    fit: bool | str = False,
    fit_from: Any = None,
    end_values: bool = True,
    fmt: str | None = None,
    callouts: Sequence[tuple[Any, float, str]] | None = None,
    regions: Sequence[tuple[Any, Any, str]] | None = None,
    legend: bool = False,
    connect: bool = True,
    point_labels: Mapping[Any, str] | None = None,
    y_ticks: str | None = None,
) -> Panel:
    """How does it change over time or order? Lines labelled at their ends by default.

    Pass ``legend=True`` to omit direct end-of-line labels and draw a frameless
    horizontal legend above the plot area instead.

    ``x`` is numbers, ISO dates or ordered labels (numeric and date x are sorted
    with their series; repeated x values are refused). ``series`` maps name to
    values (a dict, a pandas DataFrame, or one sequence). For long/tidy rows or
    DataFrames, pass ``data=rows`` with column names: ``mint.trend("x_col",
    "series_col", y="y_col", data=rows)`` (multiple rows per ``(x, series)``
    automatically become raw ``points=`` replicates). At most four series
    get a hue. With more, name the ones the takeaway is about in ``highlight``
    (the rest become grey context) or pass ``facet=True`` for small multiples
    on a shared scale. ``band`` gives a series an uncertainty ribbon: ``(low,
    high)`` sequences, half-widths per x, or one number; say what it is with
    ``band_label``. ``points`` gives raw replicates per x (the line becomes
    their mean). ``log``/``log_y`` and ``log_x`` make an axis logarithmic.
    ``end_values=False`` keeps the end label's name but drops its value.
    ``baseline`` names the reference series (a control, "before"): drawn in ink,
    with every highlighted (or every other) series stated against it in the facts.

    ``connect=False`` draws each series as unconnected dots, for dated measurements
    of separate things (one model per release date) rather than one process; a
    ``band`` then draws as a whisker at each dot, and with ``fit=`` the fitted curve
    is the only line. With ``connect=False`` x may repeat (two models released on the
    same day): pass one x entry per item. Split one set of points into a subject
    series (named in ``highlight``) and grey context to emphasise a subset such as
    record-setters. ``fit="log"`` (or ``fit=True`` with ``log=True``) states each
    fitted series' doubling time with its 95% CI; ``fit="linear"`` on a date axis
    states the slope per year, month or day, whichever the x span reads in.
    ``fit_from=x`` fits only the points at or after ``x`` (the recent period when the
    slope changed), and the fit line and facts say so. ``point_labels={x: "name"}`` names up to eight
    landmark points (on the emphasised series at that x), placed clear of marks.
    ``y_ticks="duration"`` puts a log axis of durations (``unit`` "s", "min", "h"
    or "days") at ticks a person names: 1 min, 10 min, 1 hour, 8 hours, 2 days.
    """
    from .._tabular import is_tabular, resolve_trend_table

    if not isinstance(legend, bool):
        raise ExplainError(
            f"trend(legend={legend!r}) must be True or False.",
            fix_hint="Pass legend=True for a frameless legend, or legend=False (default) for direct end labels.",
        )

    if data is not None:
        if points is not None:
            raise ExplainError(
                "trend() cannot combine data= with an explicit points= mapping.",
                fix_hint="Leave points= out: repeated rows per (x, series) in data= are plotted as points automatically.",
            )
        x, series, points, band = resolve_trend_table(
            data,
            x_col=x,
            y_col=y,
            series_col=series,
            band=band,
        )
    elif y is not None:
        raise ExplainError(
            "trend(y=...) requires data= with row-shaped records or a DataFrame.",
            fix_hint='Pass data=rows, e.g. mint.trend("step", "model", y="acc", data=rows).',
        )
    elif is_tabular(x):
        raise ExplainError(
            "trend() got a table as its first argument without column names.",
            fix_hint='Pass tidy rows via data=: mint.trend("x_col", "series_col", y="y_col", data=rows), '
            'or pass wide data as mint.trend(df.index, df) after df.pivot(...).',
        )
    log = bool(log or log_y)
    if not isinstance(connect, bool):
        raise ExplainError(
            f"trend(connect={connect!r}) must be True or False.",
            fix_hint="Pass connect=False to draw unconnected dots, or leave it True for lines.",
        )
    if not connect and facet:
        raise ExplainError(
            "trend(connect=False) draws one panel of dots; it does not combine with facet=True.",
            fix_hint="Drop facet=True and name the subject series in highlight= (the rest turn grey).",
        )
    if point_labels is not None and facet:
        raise ExplainError(
            "trend(point_labels=...) names points in one panel; it does not combine with facet=True.",
            fix_hint="Drop facet=True and highlight the subject series, or drop point_labels.",
        )
    if y_ticks is not None:
        if y_ticks != "duration":
            raise ExplainError(
                f"trend(y_ticks={y_ticks!r}) is not a tick style.",
                fix_hint='Pass y_ticks="duration" for a log axis of durations, or leave it out.',
            )
        if not log:
            raise ExplainError(
                'trend(y_ticks="duration") labels a log axis; pass log=True.',
                fix_hint="Durations spanning minutes to days need log=True; on a linear axis leave y_ticks out.",
            )
        if _duration_seconds(unit) is None:
            raise ExplainError(
                f'trend(y_ticks="duration") needs a time unit, got unit={unit!r}.',
                fix_hint='Pass unit="s", "min", "h" or "days" for the values in series.',
            )
    x_kind, xpos, x_text = _parse_x(x)
    n = len(xpos)
    data, single = _series_map(series, n)
    reps: dict[str, list[np.ndarray]] = {}
    if points is not None:
        reps = _replicates(points, n, list(data) if data else [""])
        for name, per_x in reps.items():
            means = np.array([float(r.mean()) if r.size else np.nan for r in per_x])
            if name in data:
                given = data[name]
                both = np.isfinite(given) & np.isfinite(means)
                if not np.allclose(given[both], means[both], rtol=1e-6, atol=1e-12) or np.any(
                    np.isfinite(means) != np.isfinite(given)
                ):
                    raise ExplainError(
                        f"trend(series[{name!r}]) differs from the mean of points[{name!r}].",
                        fix_hint="With points=, the line is the mean of the replicates: leave the "
                        "series out of series= (or pass series=None).",
                    )
            data[name] = means
        if not data:
            raise ExplainError("trend(points) is empty.", fix_hint="Pass at least one series.")
        single = single or (list(reps) == [""])
    if not data:
        raise ExplainError(
            "trend() needs series= (or points= with raw replicates).",
            fix_hint='e.g. mint.trend([1, 2, 3], {"a": [3, 4, 6]}).',
        )
    for name, arr in data.items():
        if np.isfinite(arr).sum() < 2:
            raise ExplainError(
                f"trend(series[{name!r}]) has fewer than two finite values.",
                fix_hint="Drop the series or use compare().",
            )

    # Numeric and date x are drawn in x order: sort with the series, refuse repeats
    # (unconnected dots may share an x: separate items measured at the same time).
    if x_kind in {"number", "date"}:
        order = np.argsort(xpos, kind="stable")
        if connect and np.any(np.diff(xpos[order]) == 0):
            dup = x_text[int(order[int(np.flatnonzero(np.diff(xpos[order]) == 0)[0])])]
            raise ExplainError(
                f"trend(x) repeats the x value {dup}; a line needs one value per x.",
                fix_hint="Aggregate replicates first: the mean per x in series=, the spread in "
                "band= (with band_label=), or pass the raw replicates as points={name: "
                "[[values at x0], [values at x1], ...]}. Separate items that share an x "
                "(two models released the same day) are dots: pass connect=False.",
            )
        if np.any(order != np.arange(n)):
            xpos = xpos[order]
            x_text = [x_text[i] for i in order]
            x_list = list(x)
            x = [x_list[i] for i in order]
            data = {k: v[order] for k, v in data.items()}
            reps = {k: [v[i] for i in order] for k, v in reps.items()}
            if band is not None:
                band = _reorder_band(band, order, n)

    fit_mode: str | None = None
    if fit is True:
        fit_mode = "power" if (log and log_x) else ("log" if log else "linear")
    elif isinstance(fit, str):
        fit_norm = fit.strip().lower()
        if fit_norm not in {"linear", "log", "power"}:
            raise ExplainError(
                f"trend(fit={fit!r}) must be False, True, 'linear', 'log', or 'power'.",
                fix_hint="Pass fit=True (auto-matches linear/log/log-log axes), fit='linear', or fit='log'.",
            )
        fit_mode = fit_norm
    elif fit is not False and fit is not None:
        raise ExplainError(
            f"trend(fit={fit!r}) must be a bool or 'linear'/'log'/'power'.",
            fix_hint="Pass fit=True or fit='linear'.",
        )
    if fit_mode is not None and x_kind == "category":
        raise ExplainError(
            "trend(fit=...) requires numeric or date x values (cannot fit a regression on categories).",
            fix_hint="Pass numeric/date x values or drop fit=.",
        )
    fit_start: float | None = None
    if fit_from is not None:
        if fit_mode is None:
            raise ExplainError(
                "trend(fit_from=...) sets where a fit starts; pass fit= as well.",
                fix_hint='e.g. fit="linear", fit_from="2024-01-01".',
            )
        fit_start = _parse_x_point(fit_from, x_kind, x_text, "trend(fit_from)")
    if log_x:
        if x_kind != "number":
            raise ExplainError(
                "trend(log_x=True) needs numeric x (dose, frequency, 1/T).",
                fix_hint="Pass numbers as x, or drop log_x.",
            )
        if xpos.min() <= 0:
            raise ExplainError(
                "trend(log_x=True) needs strictly positive x values.",
                fix_hint="Drop log_x=True or remove the x positions <= 0.",
            )

    names = list(data)
    hl = _names(highlight, names)
    base = _baseline_name(baseline, names, hl, "trend")
    if len(names) - (base is not None) > MAX_COLORED_SERIES and not hl and not facet:
        if not _is_strict():
            facet = True
            _record_adjustment(f"trend(): enabled facet=True for {len(names)} series")
        else:
            raise ExplainError(
                f"trend() got {len(names)} series and no highlight; more than "
                f"{MAX_COLORED_SERIES} coloured lines cannot be told apart or held in mind.",
                fix_hint=f"At most {MAX_COLORED_SERIES} series get a colour: pass highlight=[...] "
                f"with the 1-{MAX_HIGHLIGHTS} series the takeaway names (others turn grey), or "
                f"facet=True for small multiples (up to {MAX_FACETS}).",
                rule="too_many_series",
            )
    if facet and len(names) > MAX_FACETS:
        if not _is_strict():
            keep = list(dict.fromkeys([*hl, *([base] if base else [])]))
            by_span = sorted(
                names,
                key=lambda nm: float(np.nanmax(data[nm]) - np.nanmin(data[nm])),
                reverse=True,
            )
            for nm in by_span:
                if len(keep) >= MAX_FACETS:
                    break
                if nm not in keep:
                    keep.append(nm)
            keep_set = set(keep)
            data = {nm: data[nm] for nm in names if nm in keep_set}
            reps = {nm: reps[nm] for nm in reps if nm in keep_set}
            _record_adjustment(f"trend(facet=True): trimmed {len(names)} series to top {len(data)}")
            names = list(data)
        else:
            raise ExplainError(
                f"trend(facet=True) got {len(names)} series; more than {MAX_FACETS} small "
                "multiples is a wall.",
                fix_hint=f"facet=True takes at most {MAX_FACETS} series: keep the most relevant "
                f"ones, or drop facet= and highlight 1-{MAX_HIGHLIGHTS} in one panel (any number "
                "of the rest stay grey).",
                rule="too_many_series",
            )
    ref = _reference_line(reference, "trend(reference)")
    bands, band_spec, band_modes = _trend_bands(band, data, n)
    if events is not None and not _has_items(events):
        raise ExplainError(
            f"trend(events) must be a mapping of x_position -> label, got {type(events).__name__}.",
            fix_hint='Pass a dict such as events={4: "v2.3 deploy"} or events={"2026-03-01": "launch"}.',
        )
    event_pairs = _pairs(events) if events is not None else []
    event_items: list[tuple[float, str]] = [
        (_parse_x_point(at, x_kind, x_text, "trend(events) key"), str(text))
        for at, text in event_pairs
    ]
    region_items, regions_spec = _parse_trend_regions(regions, x_kind, x_text, log_x=log_x)
    callout_items, callouts_spec = _parse_trend_callouts(
        callouts, x_kind, x_text, log_x=log_x, log_y=log
    )
    label_items, point_labels_spec = _parse_point_labels(point_labels, x_kind, x_text)

    all_values = np.concatenate([v[np.isfinite(v)] for v in data.values()])
    rep_values = np.concatenate([r for per_x in reps.values() for r in per_x] or [np.empty(0)])
    if log and (all_values.min() <= 0 or (rep_values.size and rep_values.min() <= 0)):
        raise ExplainError(
            "trend(log=True) needs strictly positive values.",
            fix_hint="Drop log=True or remove non-positive values.",
        )
    if log and ref is not None and ref[0] <= 0:
        raise ExplainError(
            "trend(reference) must be positive on a log axis.",
            fix_hint="Drop the reference or log=True.",
        )
    fmt_fn = _formatter(list(all_values), fmt, unit=unit, log=log)
    # Crossings closer than this on both sides are noise, not a change of order: 3% of
    # the panel's value range (in decades on a log axis), or with raw replicates the 95%
    # half-width of a difference of two means when that is larger (assay noise at ~0%).
    noise = 0.03 * float(np.ptp(np.log10(all_values) if log else all_values))
    spreads = [
        (float(np.std(np.log10(r) if log else r, ddof=1)), r.size)
        for per_x in reps.values()
        for r in per_x
        if r.size >= 2
    ]
    if spreads:
        sd = float(np.median([sp for sp, _ in spreads]))
        n_rep = float(np.median([k for _, k in spreads]))
        noise = max(noise, 1.96 * sd * math.sqrt(2.0 / n_rep))

    _last = _last_finite
    _first = _first_finite

    colored = hl if hl else ([] if facet else names)
    # Coloured series other than the baseline (which is drawn in ink, not a palette colour).
    focus = [nm for nm in colored if nm != base]
    drawn = [base, *focus] if (base is not None and not facet) else colored
    use_legend = bool(legend and not facet)
    # point_labels name the dot of the emphasised series at that x (else any series).
    label_points: list[tuple[int, str, str]] = []
    for pos, text in label_items:
        hits = np.flatnonzero(np.isclose(xpos, pos, rtol=0.0, atol=1e-9))
        # Unconnected dots may share an x: the emphasised series' dot there wins.
        found = next(
            ((nm, int(i)) for nm in [*drawn, *names] for i in hits if np.isfinite(data[nm][i])),
            None,
        )
        if found is None:
            raise ExplainError(
                f"trend(point_labels) names {text!r} at an x with no value.",
                fix_hint="Key each label by an x position where a series has a value.",
            )
        owner, hit = found
        label_points.append((hit, owner, text))
    legend_labels: list[str] = []
    if use_legend:
        legend_context = [nm for nm in names if nm not in drawn]
        legend_labels = [nm or (label or "value") for nm in drawn]
        if legend_context and len(names) <= 8:
            legend_labels.extend(legend_context)
        elif legend_context:
            legend_labels.append(f"{len(legend_context)} others")
    issues: list[dict[str, Any]] = []
    if bands and not band_label:
        issues.append(_interval_issue("trend", "band", "band_label"))

    # x values in facts carry the unit: x_unit=, else the end of x_label ("4 h", not "4").
    x_unit_given = x_unit
    x_unit = _resolve_x_unit(x_unit, x_label, "trend") if x_kind == "number" else None
    xt = [_with_x_unit(t, x_unit) for t in x_text]
    facts: list[str] = []
    described = list((hl or names)[:6])
    if base is not None and base not in described:
        described.append(base)
    for name in described:
        arr = data[name]
        i0, v0 = _first(arr)
        i1, v1 = _last(arr)
        finite = arr[np.isfinite(arr)]
        moved = _change_text(
            v0,
            v1,
            series_range=float(finite.max() - finite.min()),
            unit=unit,
            diff_fmt=_formatter([v1 - v0], fmt, unit=unit),
            log=log,
        )
        peak = int(np.nanargmax(arr))
        shown = name or (label or "value")
        # Unconnected dots share one x list across series: a gap is another item's date.
        missing = int((~np.isfinite(arr)).sum()) if connect else 0
        facts.append(
            # The unit on both values, as change() writes them: "0.0059% → 0.0062%".
            f"{shown}: {_with_unit(fmt_fn(v0), unit)} \N{RIGHTWARDS ARROW} {_with_unit(fmt_fn(v1), unit)} "
            f"from {xt[i0]} to {xt[i1]}"
            + (f" ({moved})" if moved else "")
            + f"; peak {_with_unit(fmt_fn(float(arr[peak])), unit)} at {xt[peak]}"
            + (f"; {missing} of {n} points missing" if missing else "")
        )
    # Alt text: every described series (highlighted ones and the baseline, or all).
    alt_facts = list(facts)
    event_facts: list[str] = []
    spiked: set[str] = set()
    if event_items and x_kind in {"number", "date"}:
        event_series = list(hl) if hl else (list(names) if len(names) <= MAX_COLORED_SERIES else [])
        if base is not None and base not in event_series:
            event_series.append(base)
        event_facts, spiked = _event_facts(
            event_items, event_series, data, xpos, unit=unit, fmt=fmt, log=log, label=label
        )
    spikes = bool(spiked)
    for name in described:
        if name in spiked:
            # An event marks this spike: it is stated against the median before the
            # event (one "usual" level), not also against the whole period's median.
            continue
        # A spike: the peak far above the series' typical level, stated against its median.
        arr = data[name]
        finite = arr[np.isfinite(arr)]
        med = float(np.median(finite))
        peak = int(np.nanargmax(arr))
        top = float(arr[peak])
        if med > 0 and top > 0 and (
            math.log10(top / med) >= 0.7 if log else top >= 5.0 * med
        ):
            spikes = True
            facts.append(
                f"{name or (label or 'value')}: peak {_with_unit(fmt_fn(top), unit)} "
                f"{'on' if x_kind == 'date' else 'at'} {xt[peak]}, "
                f"{_ratio_text(top / med)} its median"
            )
    if hl:
        context = _context_fact(
            [nm for nm in names if nm not in hl and nm != base],
            data,
            spikes=spikes,
            unit=unit,
            fmt=fmt,
            log=log,
        )
        if context:
            facts.append(context)
    if log:
        facts.extend(
            _log_trend_facts(
                data,
                described,
                xpos,
                x_kind,
                log_x,
                label,
                xt,
                x_unit,
                spiked,
                power_names=[*described, *(nm for nm in names if nm not in described)][:6],
            )
        )
    for name in names:
        if connect and name not in described and (~np.isfinite(data[name])).any():
            facts.append(
                f"{name or 'series'}: {int((~np.isfinite(data[name])).sum())} of {n} points missing"
            )
    if base is not None:
        facts.extend(
            _trend_baseline_facts(
                [nm for nm in (hl or names) if nm != base][:6],
                base,
                data,
                xt,
                unit=unit,
                fmt=fmt,
                log=log,
            )
        )
    elif 2 <= len(colored) <= MAX_COLORED_SERIES:
        a = colored[0]
        for b in colored[1:4]:
            both = np.flatnonzero(np.isfinite(data[a]) & np.isfinite(data[b]))
            if not both.size:
                continue
            idx = int(both[-1])
            va, vb = float(data[a][idx]), float(data[b][idx])
            if log:
                ratio = va / vb
                rel = (
                    f"{_ratio_text(ratio)} {b}"
                    if ratio >= 1
                    else f"{_ratio_text(1 / ratio)} below {b}"
                )
                facts.append(f"at {xt[idx]}: {a} is {rel}")
            else:
                gap_fmt = _formatter([abs(va - vb)], fmt, unit=unit)
                if va == vb:
                    facts.append(f"at {xt[idx]}: {a} equals {b}")
                else:
                    facts.append(
                        f"at {xt[idx]}: {a} is {_diff_with_unit(_unsigned(gap_fmt(abs(va - vb))), unit)} "
                        f"{'above' if va > vb else 'below'} {b}"
                    )
    crossing_pairs: list[tuple[str, str]] = []
    if base is not None:
        crossing_pairs = [(nm, base) for nm in (hl or names) if nm != base][:6]
    elif 2 <= len(colored) <= MAX_COLORED_SERIES:
        crossing_pairs = [(colored[0], other) for other in colored[1:]]
    for a, b in crossing_pairs:
        gap = np.log10(data[a]) - np.log10(data[b]) if log else data[a] - data[b]
        crossed = _crossing_fact(a, b, gap, xt, noise)
        if crossed:
            facts.append(crossed)
    facts.extend(event_facts)
    if ref is not None:
        facts.extend(
            _reference_crossings(
                # Highlighted series first, then the grey context ones: a potency claim
                # ("10x below the others") needs every curve's crossing.
                ref,
                [*hl, *(nm for nm in names if nm not in hl)][:6],
                data,
                xpos,
                x_kind,
                xt,
                log,
                log_x,
                label,
                x_unit,
                noise,
                unit,
            )
        )
    if reps:
        dot_word = (points_label or "").strip() or "replicates"
        for name, per_x in reps.items():
            counts = [r.size for r in per_x]
            measured = [c for c in counts if c]
            lo_n, hi_n = min(measured, default=0), max(measured, default=0)
            facts.append(
                f"{name or (label or 'values')}: line is the mean of n = "
                + (f"{lo_n}" if lo_n == hi_n else f"{lo_n}\N{EN DASH}{hi_n}")
                + f" {dot_word} per x"
            )
    if bands:
        facts.append(_interval_mode_text(band_modes, "bands"))
    # fit_from=: the fit (line and facts) sees only the points at or after it.
    fit_data = (
        data
        if fit_start is None
        else {k: np.where(xpos >= fit_start - 1e-9, v, np.nan) for k, v in data.items()}
    )
    fit_since = None
    if fit_start is not None and x_kind == "date":
        day = mdates.num2date(fit_start).date()  # a year start reads as the year: "from 2024"
        fit_since = str(day.year) if (day.month, day.day) == (1, 1) else day.isoformat()
    elif fit_start is not None:
        fit_since = _with_x_unit(_x_text(fit_start), x_unit)
    if fit_mode == "log":
        facts.extend(
            _doubling_facts(
                colored, fit_data, xpos, x_kind=x_kind, x_unit=x_unit, label=label, since=fit_since
            )
        )
    if fit_mode == "linear":
        facts.extend(
            _linear_fit_facts(
                colored,
                fit_data,
                xpos,
                x_kind=x_kind,
                unit=unit,
                x_unit=x_unit,
                label=label,
                since=fit_since,
            )
        )

    describe = (
        f"{'Small-multiple line charts' if facet else 'Line chart'} of {label or 'values'}"
        + (f" ({unit})" if unit else "")
        + (" on a log scale" if log else "")
        + f" over {x_label or 'x'}"
        + (" (log scale)" if log_x else "")
        + f" from {x_text[0]} to {x_text[-1]}, {len(names)} series"
        + (f", shaded bands show {band_label}" if bands and band_label else "")
    )
    show_markers = n <= 12 or not connect
    duration_unit = _duration_seconds(unit) if y_ticks == "duration" else None

    def _setup_x(
        ax: Axes, sizes: _Sizes, theme: Theme = MINTFIG_THEME, *, sparse: bool = False
    ) -> None:
        minus = theme.minus_sign
        if log_x:
            ax.set_xscale("log")
            ax.set_xlim(float(xpos.min()), float(xpos.max()))
            ax.xaxis.set_minor_formatter(NullFormatter())
            _narrow_log_ticks(ax.xaxis, float(xpos.min()), float(xpos.max()), minus, extend=False)
            return
        ax.set_xlim(float(xpos.min()), float(xpos.max()))
        if not connect:
            # Dots and whiskers at the first and last x sit inside the frame, not on it.
            pad = 0.025 * float(np.ptp(xpos) or 1.0)
            ax.set_xlim(float(xpos.min()) - pad, float(xpos.max()) + pad)
        if x_kind == "date":
            locator = mdates.AutoDateLocator(minticks=2, maxticks=3 if sparse else 6)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(_date_formatter(locator))
        elif x_kind == "category":
            limit = 3 if sparse else 8
            step = max(1, math.ceil(len(xpos) / limit))
            shown = list(range(0, len(xpos), step))
            ax.set_xticks(xpos[shown], [_plain(x_text[i], theme) for i in shown])
        else:
            whole = bool(np.all(xpos == np.round(xpos)))
            years = whole and 1000 <= xpos.min() and xpos.max() <= 2200
            if len(xpos) <= 8:
                # Few measured positions (doping 0, 0.5, 1, 2, 4): tick exactly there;
                # labels that would touch are thinned after layout (_fit_ticks).
                ax.xaxis.set_major_locator(FixedLocator(xpos.tolist()))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if sparse else 6, integer=whole))
            ax.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda v, _p, m=minus, a=ax.xaxis: f"{v:.0f}" if years else _tick_label(v, m, a)
                )
            )

    def _ylimits() -> tuple[float, float]:
        lows = [all_values.min()] + [np.nanmin(b[0]) for b in bands.values()]
        highs = [all_values.max()] + [np.nanmax(b[1]) for b in bands.values()]
        if rep_values.size:
            lows.append(rep_values.min())
            highs.append(rep_values.max())
        if ref is not None:
            lows.append(ref[0])
            highs.append(ref[0])
        lo, hi = float(min(lows)), float(max(highs))
        if log:
            lo = max(lo, float(all_values.min()) / 10.0) if lo <= 0 else lo
            return lo / 1.15, hi * 1.15
        span = (hi - lo) or abs(hi) or 1.0
        bottom = 0.0 if (zero and lo >= 0) else lo - 0.06 * span
        # Landmark names on a cloud of dots need room above the highest one.
        return bottom, hi + (0.14 if label_points and not connect else 0.08) * span

    def _decorate(
        ctx: _Ctx, ax: Axes, sizes: _Sizes
    ) -> tuple[list[Any], list[Any], tuple[Any, ...] | None]:
        """Reference and event rules.

        Returns (event labels with their rules, other labels, the reference label
        with its line for :func:`_place_reference_label`, or None).
        """
        theme = ctx.theme
        others: list[Any] = []
        events_drawn: list[Any] = []
        ref_drawn: tuple[Any, ...] | None = None
        for r_x0, r_x1, _r_text in region_items:
            ax.axvspan(
                r_x0,
                r_x1,
                color=theme.context_fill,
                alpha=0.12,
                linewidth=0,
                zorder=0,
            )
        if ref is not None:
            ref_line = ax.axhline(
                ref[0], color=theme.ink, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2
            )
            if ref[1]:
                # Inline-tick styles print tick values at the left edge: label on the right.
                right = theme.inline_y_ticks
                ref_note = ax.annotate(
                    _plain(ref[1], theme),
                    (1.0 if right else 0.0, ref[0]),
                    xycoords=("axes fraction", "data"),
                    xytext=(-2.0 if right else 2.0, 2.5),
                    textcoords="offset points",
                    ha="right" if right else "left",
                    va="bottom",
                    fontsize=sizes.small,
                    color=theme.muted,
                    bbox=ctx.halo_bbox(0.1),
                )
                others.append(ref_note)
                ref_drawn = (ref_note, ref_line, ref[1], right)
        lo_x, hi_x = (
            (math.log10(xpos.min()), math.log10(xpos.max())) if log_x else (xpos.min(), xpos.max())
        )
        for pos, text in event_items:
            rule = ax.axvline(pos, color=theme.axis, linewidth=0.6, zorder=1)
            at = math.log10(pos) if (log_x and pos > 0) else pos
            near_right = at > lo_x + 0.7 * (hi_x - lo_x)
            note = ax.annotate(
                _plain(text, theme),
                (pos, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(-3.0 if near_right else 3.0, -2.0),
                textcoords="offset points",
                ha="right" if near_right else "left",
                va="top",
                fontsize=sizes.small,
                color=theme.muted,
                bbox=ctx.halo_bbox(0.1),
            )
            events_drawn.append((note, rule, pos, text, near_right))
        return events_drawn, others, ref_drawn

    def _vertex_marks(name: str) -> list[dict[str, Any]]:
        lo, hi = bands.get(name, (None, None))
        return [
            {"name": name or label, "x": x_text[i], "value": data[name][i],
             "lo": None if lo is None else lo[i], "hi": None if hi is None else hi[i],
             "n": reps[name][i].size if name in reps else None, "unit": unit}
            for i in range(n)
        ]

    def _measured_points(
        ax: Axes, name: str, col: str, sizes: _Sizes, theme: Theme, *, context: bool = False
    ) -> None:
        """Replicates as pale dots; a marker at each measurement when x is sparse; lone points."""
        if name in reps:
            rx = np.concatenate([np.full(r.size, xpos[i]) for i, r in enumerate(reps[name])])
            ry = np.concatenate(reps[name])
            ax.scatter(
                rx,
                ry,
                s=(2.4 * sizes.scale) ** 2,
                color=col,
                # Context replicates are pale grey already: at the coloured series' alpha
                # they vanish, so they stay grey but nearly opaque.
                alpha=0.3 if not context else 0.7,
                linewidth=0,
                zorder=3,
                clip_on=False,
            )
        arr = data[name]
        mask = np.isfinite(arr) if show_markers else _isolated(arr)
        if mask.any():
            ax.plot(
                xpos[mask],
                arr[mask],
                linestyle="none",
                marker="o",
                markersize=((2.2 if context else 2.8) if connect else (3.0 if context else 3.8))
                * sizes.scale,
                color=col,
                markeredgecolor=theme.background,
                markeredgewidth=0.4 if connect else 0.6,
                zorder=3 if context else 4,
                label="_points",
                clip_on=False,
            )

    def _whiskers(ax: Axes, name: str, col: str, sizes: _Sizes, *, context: bool = False) -> None:
        """``connect=False``: the band as a whisker through each dot (a ribbon between
        unconnected dots would imply values in between)."""
        lo, hi = bands[name]
        ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(data[name])
        if ok.any():
            ax.vlines(
                xpos[ok],
                lo[ok],
                hi[ok],
                color=col,
                linewidth=(0.7 if context else 0.9) * sizes.scale,
                alpha=0.9 if context else 0.45,
                zorder=2.5 if context else 3,
                label="_whiskers",
            )

    # ---- single panel with direct labels --------------------------------- #
    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        sz = ctx.sizes
        theme = ctx.theme
        palette = theme.accent_colors if hl else theme.series_colors
        color_of = {
            name: ctx.colors.get(
                name,
                theme.ink
                if name == base
                else (ctx.default_color if not name else palette[i % len(palette)]),
            )
            for i, name in enumerate(drawn)
        }
        # A series coloured elsewhere in the figure keeps its colour here; only the
        # highlighted ones carry the emphasis (full-weight line, bold label).
        kept = [nm for nm in names if nm and nm not in color_of and nm in ctx.colors]
        color_of.update({nm: ctx.colors[nm] for nm in kept})
        series_drawn = [*drawn, *kept]
        effects = ctx.line_effects()
        if log:
            ax.set_yscale("log")
        _value_axis(ax, sz, theme)
        _setup_x(ax, sz, theme)
        ax.set_ylim(*_ylimits())
        y0, y1 = ax.get_ylim()
        if log and duration_unit is not None:
            y0, y1 = _duration_log_ticks(ax.yaxis, y0, y1, duration_unit)
            ax.set_ylim(y0, y1)
        elif log:
            y0, y1 = _narrow_log_ticks(ax.yaxis, y0, y1, theme.minus_sign, data_hi=y1 / 1.15)
            ax.set_ylim(y0, y1)
        if theme.hide_spines and not log and y0 <= 0.0 <= y1:
            ax.axhline(0.0, color=theme.zero_line, linewidth=theme.zero_line_lw, zorder=2)
        if theme.inline_y_ticks and not log:
            _apply_inline_y_ticks(ax, sz, theme, unit=unit)
        if x_label:
            ax.set_xlabel(_plain(x_label, theme), fontsize=sz.small, color=theme.muted, labelpad=2)

        context = [nm for nm in names if nm not in color_of]
        for name in context:
            line_kw: dict[str, Any] = {
                "color": theme.context_line,
                "linewidth": theme.context_line_lw * sz.scale,
                "zorder": 2,
                "label": "_context",
            }
            if effects is not None:
                line_kw["path_effects"] = effects
            if not connect:
                line_kw["linestyle"] = "none"
                if name in bands:
                    _whiskers(ax, name, theme.context_line, sz, context=True)
            context_line = ax.plot(xpos, data[name], **line_kw)[0]
            tag_points(ctx, context_line, xpos, data[name], _vertex_marks(name))
            _measured_points(ax, name, theme.context_line, sz, theme, context=True)
        for name in series_drawn:
            col = color_of[name]
            if name in bands and not connect:
                _whiskers(ax, name, col, sz)
            elif name in bands:
                ax.fill_between(
                    xpos,
                    bands[name][0],
                    bands[name][1],
                    color=col,
                    alpha=0.14,
                    linewidth=0,
                    zorder=2,
                )
            line_kw = {
                "color": col,
                "linewidth": (theme.line_lw if name not in kept else 0.75 * theme.line_lw)
                * sz.scale,
                "zorder": 4 if name not in kept else 3,
                "label": name or "_single",
                "solid_capstyle": theme.line_capstyle,
            }
            if effects is not None:
                line_kw["path_effects"] = effects
            if not connect:
                line_kw["linestyle"] = "none"
            series_line = ax.plot(xpos, data[name], **line_kw)[0]
            tag_points(ctx, series_line, xpos, data[name], _vertex_marks(name))
            if fit_mode is not None:
                _draw_fit_curve(ax, xpos, fit_data[name], fit_mode=fit_mode, color=col, scale=sz.scale)
            _measured_points(ax, name, col, sz, theme)
            i1, v1 = _last(data[name])
            if not connect:
                continue
            ax.plot(
                [xpos[i1]],
                [v1],
                marker="o",
                markersize=3.6 * sz.scale,
                color=col,
                markeredgecolor=theme.background,
                markeredgewidth=0.6,
                zorder=5,
                label="_end",
                clip_on=False,
            )
        events_drawn, other_notes, ref_drawn = _decorate(ctx, ax, sz)

        label_context = bool(context) and len(names) <= 8
        entries: list[tuple[str, float, float, str, str, str]] = []
        annotations: list[Any] = []
        leg: Any = None
        if use_legend:
            handles: list[Any] = []
            weights: list[str] = []
            text_colors: list[str] = []
            for name in series_drawn:
                lbl = name or (label or "value")
                lw = (theme.line_lw if name not in kept else 0.75 * theme.line_lw) * sz.scale
                handles.append(
                    Line2D(
                        [],
                        [],
                        color=color_of[name],
                        linewidth=lw,
                        solid_capstyle=theme.line_capstyle,
                        label=_plain(lbl, theme),
                        **({} if connect else {"linestyle": "none", "marker": "o", "markersize": 3.8 * sz.scale}),
                    )
                )
                weights.append("normal" if (name == base or name in kept) else "bold")
                text_colors.append(ctx.text_color(color_of[name]))
            if label_context:
                for name in context:
                    handles.append(
                        Line2D(
                            [],
                            [],
                            color=theme.context_line,
                            linewidth=theme.context_line_lw * sz.scale,
                            label=_plain(name, theme),
                            **({} if connect else {"linestyle": "none", "marker": "o", "markersize": 3.0 * sz.scale}),
                        )
                    )
                    weights.append("normal")
                    text_colors.append(theme.muted)
            elif context:
                handles.append(
                    Line2D(
                        [],
                        [],
                        color=theme.context_line,
                        linewidth=theme.context_line_lw * sz.scale,
                        label=_plain(f"{len(context)} others", theme),
                        **({} if connect else {"linestyle": "none", "marker": "o", "markersize": 3.0 * sz.scale}),
                    )
                )
                weights.append("normal")
                text_colors.append(theme.muted)
            leg = _draw_top_legend(
                ctx,
                ax,
                handles,
                weights=weights,
                text_colors=text_colors,
                y_anchor=1.03,
                gutter_mm=12.0,
            )
        else:
            # Dots end where their last measurement is; their names sit in the right
            # margin, clear of the other series' dots.
            x_right = ax.get_xlim()[1]

            def _end_x(i: int) -> float:
                return float(xpos[i]) if connect else float(x_right)

            def _end_value(v: float) -> str:
                return _duration_text(v, duration_unit) if duration_unit else fmt_fn(v)

            for name in series_drawn:
                i1, v1 = _last(data[name])
                if not name:
                    if not end_values:
                        continue
                    text = _end_value(v1) if duration_unit else _with_unit(fmt_fn(v1), unit)
                else:
                    text = f"{name}  {_end_value(v1)}" if end_values else name
                weight = "normal" if (name == base or name in kept) else "bold"
                entries.append(
                    (text, _end_x(i1), v1, ctx.text_color(color_of[name]), weight, color_of[name])
                )
            if label_context:
                for name in context:
                    i1, v1 = _last(data[name])
                    entries.append(
                        (name, _end_x(i1), v1, theme.muted, "normal", theme.context_line)
                    )
            elif context:
                mid = sorted(context, key=lambda nm: _last(data[nm])[1])[len(context) // 2]
                i1, v1 = _last(data[mid])
                entries.append(
                    (
                        f"{len(context)} others",
                        _end_x(i1),
                        v1,
                        theme.muted,
                        "normal",
                        theme.context_line,
                    )
                )

            annotations = [
                ax.annotate(
                    _plain(text, theme),
                    (px, py),
                    xytext=(6.0, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=sz.small,
                    color=text_color,
                    fontweight=weight,
                    annotation_clip=False,
                )
                for text, px, py, text_color, weight, _ in entries
            ]

        def _finish() -> None:
            _relax_end_labels()
            _clear_inline_ticks(ctx, ax)
            leg_texts = list(leg.get_texts()) if leg is not None else []
            _place_reference_label(ctx, ax, ref_drawn, [*annotations, *leg_texts])
            _place_event_labels(ctx, ax, events_drawn, [*annotations, *other_notes, *leg_texts])
            if region_items:
                _place_region_labels(ctx, ax, region_items, log_x=log_x)
            if callout_items:
                _place_callouts(ctx, ax, callout_items)
            if label_points:
                _place_point_labels(
                    ctx,
                    ax,
                    [
                        (float(xpos[i]), float(data[nm][i]), text, color_of.get(nm, theme.context_line))
                        for i, nm, text in label_points
                    ],
                    dots=[(float(xpos[i]), float(v)) for nm in names for i, v in enumerate(data[nm]) if np.isfinite(v)],
                    whiskers=[
                        (float(xpos[i]), float(lo[i]), float(hi[i]))
                        for lo, hi in bands.values()
                        for i in range(n)
                        if np.isfinite(lo[i]) and np.isfinite(hi[i])
                    ]
                    if not connect
                    else [],
                    lead=not connect,
                )

        def _relax_end_labels() -> None:
            if not annotations:
                return
            renderer = ctx.fig.canvas.get_renderer()
            box = ax.get_window_extent(renderer)
            k = ctx.pt_per_px
            ys = np.array([ax.transData.transform((e[1], e[2]))[1] * k for e in entries])
            placed = _relax_positions_pt(
                ys, sz.small * 1.22, box.y0 * k + sz.small * 0.4, box.y1 * k - sz.small * 0.4
            )
            for ann, entry, y0, y1 in zip(annotations, entries, ys, placed, strict=True):
                shift = float(y1 - y0)
                ann.set_position((6.0, shift))
                if abs(shift) > sz.small * 0.75:
                    ax.annotate(
                        "",
                        (entry[1], entry[2]),
                        xytext=(5.0, shift),
                        textcoords="offset points",
                        arrowprops={
                            "arrowstyle": "-",
                            "color": entry[5],
                            "linewidth": 0.5,
                            "shrinkA": 0,
                            "shrinkB": 2.5,
                        },
                        annotation_clip=False,
                    )

        return _finish

    # ---- small multiples -------------------------------------------------- #
    def _facet_grid(cell_width_mm: float) -> tuple[int, int]:
        return _facet_shape(len(names), cell_width_mm)

    def _facet_frames(ctx: _Ctx, ax: Axes, rect: Bbox) -> list[tuple[Axes, Bbox]]:
        sz = ctx.sizes
        theme = ctx.theme
        effects = ctx.line_effects()
        _nrows, ncols = _facet_grid(ctx.cell_width_mm)
        grid = _FacetGrid(ctx, ax, rect, len(names), ncols)
        ylim = _ylimits()
        facet_events: list[tuple[Axes, list[Any], list[Any]]] = []
        for idx, name in enumerate(names):
            c = idx % ncols
            child, _sub = grid.cell(idx)
            if log:
                child.set_yscale("log")
            _value_axis(child, sz, theme, nbins=3)
            _setup_x(child, sz, theme, sparse=True)
            child.set_ylim(*ylim)
            if log:
                child.set_ylim(
                    *_narrow_log_ticks(
                        child.yaxis,
                        ylim[0],
                        ylim[1],
                        theme.minus_sign,
                        max_ticks=4,
                        data_hi=ylim[1] / 1.15,
                    )
                )
            if name == base:
                col = ctx.colors.get(name, theme.ink)
            else:
                col = theme.accent_colors[hl.index(name)] if name in hl else theme.default_color
            ghost_col = theme.context_fill
            for other in names:
                if other != name:
                    child.plot(
                        xpos,
                        data[other],
                        color=ghost_col,
                        linewidth=0.7 * sz.scale,
                        zorder=1,
                        label="_ghost",
                    )
            if name in bands:
                child.fill_between(
                    xpos,
                    bands[name][0],
                    bands[name][1],
                    color=col,
                    alpha=0.14,
                    linewidth=0,
                    zorder=2,
                )
            line_kw: dict[str, Any] = {
                "color": col,
                "linewidth": theme.facet_line_lw * sz.scale,
                "zorder": 3,
                "label": "_series",
                "solid_capstyle": theme.line_capstyle,
            }
            if effects is not None:
                line_kw["path_effects"] = effects
            series_line = child.plot(xpos, data[name], **line_kw)[0]
            tag_points(ctx, series_line, xpos, data[name], _vertex_marks(name))
            if fit_mode is not None:
                _draw_fit_curve(child, xpos, fit_data[name], fit_mode=fit_mode, color=col, scale=sz.scale)
            _measured_points(child, name, col, sz, theme)
            i1, v1 = _last(data[name])
            child.plot(
                [xpos[i1]],
                [v1],
                marker="o",
                markersize=3.2 * sz.scale,
                color=col,
                markeredgecolor=theme.background,
                markeredgewidth=0.6,
                zorder=4,
                clip_on=False,
                label="_end",
            )
            child_events, child_notes, child_ref = _decorate(ctx, child, sz)
            facet_events.append((child, child_events, child_notes, child_ref))
            child.set_title(
                _plain(f"{name}  {fmt_fn(v1)}" if end_values else name, theme),
                loc="left",
                fontsize=sz.small,
                fontweight="bold",
                color=ctx.text_color(col) if name in hl else theme.ink,
                pad=3.0,
            )
            child.tick_params(axis="y", labelleft=(c == 0))
            child.tick_params(axis="x", labelbottom=grid.last_in_column(idx))

        ctx.finishers.append(grid.equalize)
        for idx_f, (child, child_events, child_notes, child_ref) in enumerate(facet_events):
            if child_ref is not None:
                ctx.finishers.append(
                    functools.partial(
                        _place_reference_label,
                        ctx,
                        child,
                        child_ref,
                        [getattr(child, "_left_title", None)],
                    )
                )
            if child_events:
                ctx.finishers.append(
                    functools.partial(
                        _place_event_labels,
                        ctx,
                        child,
                        child_events,
                        [*child_notes, getattr(child, "_left_title", None)],
                    )
                )
            if idx_f == 0 and region_items:
                ctx.finishers.append(
                    functools.partial(_place_region_labels, ctx, child, region_items, log_x=log_x)
                )
            if idx_f == 0 and callout_items:
                ctx.finishers.append(functools.partial(_place_callouts, ctx, child, callout_items))
        return grid.frames

    series_spec: Any
    if single:
        series_spec = None if "" in reps else data[""]
    else:
        series_spec = {k: v for k, v in data.items() if k not in reps} or None
    spec = _base_spec(
        title,
        label,
        unit,
        x=[
            (int(v) if float(v) == int(v) else float(v))
            if _is_number(v)
            else (v if isinstance(v, str) else _jsonable(v))
            for v in x
        ],
        series=_jsonable(series_spec),
        x_label=x_label,
        x_unit=x_unit_given,
        highlight=hl or None,
        baseline=base,
        facet=facet or None,
        band=band_spec or None,
        band_label=band_label,
        points={k: [r.tolist() for r in v] for k, v in reps.items()} or None,
        points_label=points_label,
        events={str(_jsonable(k)): str(v) for k, v in event_pairs} or None,
        regions=regions_spec or None,
        callouts=callouts_spec or None,
        point_labels=point_labels_spec or None,
        connect=None if connect else False,
        y_ticks=y_ticks,
        reference=list(ref) if ref else None,
        zero=zero or None,
        log=log or None,
        log_x=log_x or None,
        fit=fit if fit else None,
        fit_from=_jsonable(fit_from) if fit_from is not None else None,
        end_values=None if end_values else False,
        fmt=fmt,
        legend=legend or None,
    )
    dot_label = (points_label or "").strip() or "replicates"
    fit_note = (
        f"dashed: { {'linear': 'linear fit', 'log': 'exponential fit', 'power': 'power-law fit'}[fit_mode] }"
        # Fitted to the highlighted series only: say which, when the grey ones are not.
        + (f" to {_and_list(list(colored))}" if hl and len(colored) < len(names) else "")
        + (f" from {fit_since}" if fit_since else "")
        if fit_mode is not None
        else None
    )
    notes = [
        nt
        for nt in (
            f"{'band' if connect else 'whiskers'}: {band_label}" if bands and band_label else None,
            f"dots: {dot_label}" if reps else None,
            fit_note,
        )
        if nt
    ]

    def _median_slope() -> float | None:
        """Median |slope| of the line segments in axis fractions (1.0 draws at 45° on a
        square plot), from every series on the panel's own y range."""
        y_lo, y_hi = _ylimits()
        to_y = np.log10 if log else (lambda v: v)
        x = np.log10(xpos.astype(float)) if log_x else xpos.astype(float)
        x_span = float(np.nanmax(x) - np.nanmin(x))
        y_span = float(to_y(y_hi) - to_y(y_lo))
        if not (x_span > 0 and y_span > 0):
            return None
        slopes: list[float] = []
        for name in names:
            with np.errstate(divide="ignore", invalid="ignore"):
                y = to_y(np.asarray(data[name], dtype=float))
            dx, dy = np.diff(x) / x_span, np.diff(y) / y_span
            ok = np.isfinite(dx) & np.isfinite(dy) & (dx > 0)
            slopes.extend(np.abs(dy[ok] / dx[ok]).tolist())
        median = float(np.median(slopes)) if slopes else 0.0
        return median if median > 0 else None

    # Banking to 45° shapes lines; unconnected dots keep the default aspect.
    slope = _median_slope() if connect else None

    def _banked(height_mm: float, plot_width_mm: float, *, compact: bool = False) -> float:
        """Cleveland's banking to 45°: the plot height at which the median segment is at
        45° on screen, kept within 0.8–1.15× of ``height_mm`` (figure limits still apply).

        ``density="compact"`` never grows a panel: banking may only shorten it there."""
        if slope is None:
            return height_mm
        # Tick labels take about 6 mm of the height; the rest is the data area.
        want = max(plot_width_mm, 10.0) / slope + 6.0
        ceiling = (1.0 if compact else 1.15) * height_mm
        return min(ceiling, max(0.8 * height_mm, want))

    def _plot_width(cell_mm: float, measure: _Measure, sizes: _Sizes) -> float:
        """The data area of a single trend: the cell less its y tick labels (about 9 mm)
        and the widest end label."""
        if use_legend:
            return cell_mm - 9.0
        last = float(all_values.max())
        end_pt = max(
            measure.width_pt(f"{nm}  {fmt_fn(last)}" if end_values else nm, sizes.small, "bold")
            for nm in names
        )
        return cell_mm - 9.0 - (end_pt + 6.0) * PT_TO_MM / sizes.scale

    if facet:

        def _facet_height(
            cell_width_mm: float, _m: _Measure, _s: _Sizes, _t: Theme = MINTFIG_THEME
        ) -> float:
            nrows, ncols = _facet_grid(cell_width_mm)
            # One common height for every facet, banked on all series together.
            each = _banked(27.0, 0.72 * cell_width_mm / ncols, compact=_s.compact)
            return nrows * each + (nrows - 1) * 4.5 + (4.0 if x_label else 0.0)

        return Panel(
            kind="trend",
            title=title,
            label=label,
            unit=unit,
            spec=spec,
            facts=facts,
            describe=describe,
            issues=issues,
            _height_mm=_facet_height,
            _min_height_mm=lambda w, _m, _s, _t: (
                _facet_grid(w)[0] * 22.0 + (_facet_grid(w)[0] - 1) * 4.5 + (4.0 if x_label else 0.0)
            ),
            _draw=lambda _ctx, _ax: None,
            _frames=_facet_frames,
            measure_note="; ".join(notes) or None,
            alt_facts=alt_facts,
        )

    return Panel(
        kind="trend",
        title=title,
        label=label,
        # Duration ticks name their own units ("1 hour"); "(min)" above them would mislead.
        unit=None if duration_unit else unit,
        spec=spec,
        facts=facts,
        describe=describe,
        issues=issues,
        _height_mm=lambda w, m, sz, _t: _banked(
            min(54.0, max(36.0, 0.40 * w)), _plot_width(w, m, sz), compact=sz.compact
        )
        + (4.0 if x_label else 0.0)
        + (_legend_extra_mm(legend_labels, w, m, sz) if use_legend else 0.0),
        _min_height_mm=lambda w, m, sz, _t: 30.0
        + (4.0 if x_label else 0.0)
        + (_legend_extra_mm(legend_labels, w, m, sz) if use_legend else 0.0),
        stretch=True,
        _draw=_draw,
        measure_note="; ".join(notes) or None,
        alt_facts=alt_facts,
        color_items=tuple(nm for nm in names if nm),
        color_focus=tuple(nm for nm in focus if nm),
        color_mode="highlight" if hl else "series",
        uses_default="" in colored,
        color_baseline=base,
    )


def _place_event_labels(ctx: _Ctx, ax: Axes, events: Sequence[Any], avoid: Sequence[Any]) -> None:
    """Move each event label to a spot where it covers no line, marker or other label.

    Tries the top of the rule on its preferred side, then the other side, then just
    under the top gridline, then the bottom of the plot. When every spot is taken the
    first is kept and an ``event_label_collides`` warning says to shorten the label.
    """
    if not events:
        return
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    rules = [rule for _note, rule, _pos, _text, _right in events]
    paths = _data_paths(ax, rules)
    taken = [
        t.get_window_extent(renderer)
        for t in [*avoid, *ctx.fig.texts]
        if t is not None and t.get_visible() and t.get_text()
    ]
    taken += [box for axis in (ax.xaxis, ax.yaxis) for _, box in _tick_label_boxes(axis, renderer)]
    # A label may reach left over the empty top of the y-tick gutter, never past it.
    gutter = ax.yaxis.get_tightbbox(renderer)
    left_limit = min(frame.x0, gutter.x0) if gutter is not None else frame.x0
    y0, y1 = ax.get_ylim()
    ticks = [float(t) for t in ax.yaxis.get_majorticklocs() if min(y0, y1) < t < max(y0, y1)]
    upper = sorted(ticks, reverse=bool(y1 > y0))
    frac_top = None
    if upper:
        top_tick = upper[0]
        display = ax.transData.transform((ax.get_xlim()[0], top_tick))
        frac_top = float(ax.transAxes.inverted().transform(display)[1])
    for note, _rule, pos, text, near_right in events:
        sides = [near_right, not near_right]
        spots: list[tuple[float, str, bool | None]] = [(1.0, "top", side) for side in sides]
        if frac_top is not None and 0.2 < frac_top < 0.98:
            spots += [(frac_top, "top", side) for side in sides]
        spots += [(0.0, "bottom", side) for side in sides]
        # Intermediate vertical spots along the event rule (for narrow panels / wider Linux fonts)
        for mid_frac in (0.75, 0.50, 0.25):
            spots += [(mid_frac, "center", side) for side in sides]
        # Straddling the top tip of the rule, then just above the plot frame.
        spots += [(1.0, "center", side) for side in sides]
        spots += [(1.0, "above", side) for side in sides]
        chosen = None
        for frac, va, right in spots:
            note.xy = (pos, frac)
            note.set_verticalalignment("bottom" if va == "above" else va)
            note.set_horizontalalignment("right" if right else "left")
            dx_pt = -3.0 if right else 3.0
            dy = -2.0 if va == "top" else (2.0 if va == "bottom" else (0.0 if va == "center" else 1.0))
            note.set_position((dx_pt, dy))
            box = note.get_window_extent(renderer).expanded(1.0, 1.0)
            inside = box.x0 >= left_limit - 1 and box.x1 <= frame.x1 + 1
            if va == "above":
                inside = inside and box.y1 <= ctx.fig.bbox.y1
            clear = not any(box.overlaps(other) for other in taken)
            free = not any(path.intersects_bbox(box, filled=False) for path in paths)
            if inside and clear and free:
                chosen = box
                break
        if chosen is None:
            frac, va, right = spots[0]
            note.xy = (pos, frac)
            note.set_verticalalignment(va)
            note.set_horizontalalignment("right" if right else "left")
            note.set_position((-3.0 if right else 3.0, -2.0))
            chosen = note.get_window_extent(renderer)
            ctx.issues.append(
                _issue(
                    "event_label_collides",
                    "warning",
                    f"The event label {text!r} covers a line or another label wherever it is "
                    "placed in this panel.",
                    "Shorten the event label (one or two words, e.g. 'v2.3'), move the detail "
                    'to note=, or give the panel a full-width row with layout=[["a"], ["b"]].',
                    panel=ctx.key,
                )
            )
        taken.append(chosen)


def _reference_in_margin(
    ctx: _Ctx,
    ax: Axes,
    note: Any,
    text: str,
    y_value: float,
    avoid: Sequence[Any],
    taken: Sequence[Bbox],
    paths: Sequence[Any],
) -> bool:
    """Put a reference label in the end-label column right of the plot, beside the line.

    The column is as wide as the end labels already make it (the panel's cell is
    sized to them), so the label never reaches into a neighbouring panel. Returns
    False, leaving ``note`` to the caller, when no spot there is free.
    """
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    ends = [
        t.get_window_extent(renderer).x1
        for t in avoid
        if t is not None and t.get_visible() and t.get_text()
    ]
    col_right = max([frame.x1, *ends])
    k = ctx.pt_per_px
    dx = 6.0
    # Allow a few pt into the inter-panel gutter (never past the figure edge) so
    # wrapped margin labels stay legible under slightly wider Linux fallback fonts.
    max_right = min(col_right + 4.0 / k, ctx.fig.bbox.x1 - 2.0 / k)
    room_pt = (max_right - frame.x1) * k - dx
    if room_pt <= 0:
        return False
    size = float(note.get_fontsize())
    shown = [text]
    wrapped = ctx.measure.wrap(text, room_pt, size)
    if len(wrapped) == 2:
        shown.append("\n".join(wrapped))
    elif "-" in text and len(wrapped) == 1:
        parts = text.split("-", 1)
        if parts[0] and parts[1]:
            shown.append(f"{parts[0]}-\n{parts[1]}")
    for candidate in shown:
        note.set_text(_plain(candidate, ctx.theme))
        note.xy = (1.0, y_value)
        note.set_horizontalalignment("left")
        for va, dy in (("center", 0.0), ("bottom", 1.5), ("top", -1.5)):
            note.set_verticalalignment(va)
            note.set_position((dx, dy))
            box = note.get_window_extent(renderer)
            inside = (
                box.x1 <= max_right + 1
                and box.y0 >= frame.y0 - 1
                and box.y1 <= frame.y1 + 0.5 * ctx.sizes.small / k
            )
            clear = not any(box.overlaps(other) for other in taken)
            free = not any(path.intersects_bbox(box, filled=False) for path in paths)
            if inside and clear and free:
                return True
    return False


def _place_reference_label(ctx: _Ctx, ax: Axes, ref: Any, avoid: Sequence[Any]) -> None:
    """Move a reference-line label to a spot where it covers no line, marker or label.

    ``ref`` is ``(note, line, text, prefer_right)``. Tries the preferred end above the
    line, the other end above it, both ends below it, then the middle, one third and
    two thirds along it (above, then below). Dense lines (daily data) leave none of
    those free: the label then goes in the right margin beside the line's end, in the
    column the end labels use (on one line or wrapped onto two), if that is free of
    them. Only when that fails too is the first spot kept and a
    ``reference_label_collides`` warning says what to change.
    """
    if ref is None:
        return
    note, line, text, prefer_right = ref
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    paths = _data_paths(ax, [line])
    taken = [
        t.get_window_extent(renderer)
        for t in [*avoid, *ax.texts, *ctx.fig.texts]
        if t is not None and t is not note and t.get_visible() and t.get_text()
    ]
    taken += [box for axis in (ax.xaxis, ax.yaxis) for _, box in _tick_label_boxes(axis, renderer)]
    # Spots as (x as a fraction of the axes, above the line?): the ends first, then
    # inside the span, where a crowded narrow panel often still has room.
    ends = [1.0 if prefer_right else 0.0, 0.0 if prefer_right else 1.0]
    spots = [(at, above) for above in (True, False) for at in ends]
    spots += [(at, above) for at in (0.5, 1 / 3, 2 / 3, 0.2, 0.8) for above in (True, False)]
    y_value = note.xy[1]

    def _put(at: float, above: bool, dy_mag: float = 2.5) -> None:
        note.xy = (at, y_value)
        note.set_horizontalalignment("right" if at == 1.0 else "left" if at == 0.0 else "center")
        note.set_verticalalignment("bottom" if above else "top")
        dx = -2.0 if at == 1.0 else 2.0 if at == 0.0 else 0.0
        note.set_position((dx, dy_mag if above else -dy_mag))

    for dy_mag in (2.5, 4.5):
        for at, above in spots:
            _put(at, above, dy_mag)
            box = note.get_window_extent(renderer)
            inside = (
                box.x0 >= frame.x0 - 1
                and box.x1 <= frame.x1 + 1
                and box.y0 >= frame.y0 - 1
                and box.y1 <= frame.y1 + 1
            )
            clear = not any(box.overlaps(other) for other in taken)
            free = not any(path.intersects_bbox(box, filled=False) for path in paths)
            if inside and clear and free:
                return
    if _reference_in_margin(ctx, ax, note, text, y_value, avoid, taken, paths):
        return
    note.set_text(_plain(text, ctx.theme))
    _put(spots[0][0], True)
    ctx.issues.append(
        _issue(
            "reference_label_collides",
            "warning",
            f"The reference label {text!r} covers a line or another label wherever it is "
            "placed in this panel.",
            "Shorten the reference label to one or two words, or pass the reference as a "
            'bare number (reference=1.0) and name the line in note= ("dashed line: ...").',
            panel=ctx.key,
        )
    )


def _reorder_band(band: Any, order: np.ndarray, n: int) -> Any:
    """Apply the x sort to a band given in any accepted form (numbers stay as they are)."""

    def _one(entry: Any) -> Any:
        if _is_number(entry):
            return entry
        try:
            arr = np.asarray(
                [[np.nan if v is None else float(v) for v in part] for part in entry]
                if not isinstance(entry, np.ndarray)
                else entry,
                dtype=float,
            )
        except (TypeError, ValueError):
            try:
                arr = np.asarray([np.nan if v is None else float(v) for v in entry], dtype=float)
            except (TypeError, ValueError):
                return entry  # reported by _trend_bands
        if arr.ndim == 2 and arr.shape == (2, n):
            return arr[:, order]
        if arr.ndim == 1 and arr.size == n:
            return arr[order]
        return entry

    if _has_items(band) and not _is_one_dimensional(band):
        return {k: _one(v) for k, v in _pairs(band)}
    return _one(band)


MAX_CALLOUTS = 4
MAX_POINT_LABELS = 8


def _parse_x_point(val: Any, x_kind: str, x_text: Sequence[str], what: str) -> float:
    """Parse a single x coordinate for events, regions, or callouts on trend()."""
    if x_kind == "number":
        try:
            pos = _to_float(float(val) if isinstance(val, str) else val, what)
        except ValueError as exc:
            raise ExplainError(
                f"{what} {val!r} is not a number on this numeric x axis.",
                fix_hint="Use a numeric x value matching the x axis.",
            ) from exc
        if not math.isfinite(pos):
            raise ExplainError(
                f"{what} {val!r} must be finite.",
                fix_hint="Use a finite numeric x value.",
            )
        return pos
    if x_kind == "date":
        try:
            pos = float(mdates.date2num(np.datetime64(val)))
        except (ValueError, TypeError) as exc:
            raise ExplainError(
                f"{what} {val!r} is not a valid date.",
                fix_hint="Use an ISO date such as '2026-03-01' or a date/datetime object.",
            ) from exc
        return pos
    if str(val) not in x_text:
        raise ExplainError(
            f"{what} {val!r} is not one of the x labels.",
            fix_hint="Use an x value exactly as it appears in x.",
        )
    return float(x_text.index(str(val)))


def _parse_trend_regions(
    regions: Sequence[tuple[Any, Any, str]] | None,
    x_kind: str,
    x_text: Sequence[str],
    *,
    log_x: bool,
) -> tuple[list[tuple[float, float, str]], list[list[Any]]]:
    """Validate ``trend(regions=[(x0, x1, label), ...])``."""
    if regions is None:
        return [], []
    if isinstance(regions, (str, bytes, Mapping)) or not isinstance(regions, Sequence):
        raise ExplainError(
            f"trend(regions) must be a list of (x0, x1, label) tuples, got {type(regions).__name__}.",
            fix_hint='e.g. regions=[(2, 5, "warmup")] or regions=[("2026-01-01", "2026-03-01", "Q1")].',
        )
    parsed: list[tuple[float, float, str]] = []
    spec_out: list[list[Any]] = []
    for idx, item in enumerate(regions):
        if isinstance(item, (str, bytes, Mapping)) or not isinstance(item, Sequence) or len(item) != 3:
            raise ExplainError(
                f"trend(regions[{idx}]) must be a (x0, x1, label) 3-tuple, got {item!r}.",
                fix_hint='Pass (x0, x1, "short label") for each shaded region.',
            )
        raw0, raw1, label = item
        p0 = _parse_x_point(raw0, x_kind, x_text, f"trend(regions[{idx}]) start")
        p1 = _parse_x_point(raw1, x_kind, x_text, f"trend(regions[{idx}]) end")
        if p0 >= p1:
            raise ExplainError(
                f"trend(regions[{idx}]) start {raw0!r} must be strictly less than end {raw1!r}.",
                fix_hint="Order each region tuple as (x0, x1, label) with x0 < x1.",
            )
        if log_x and p0 <= 0:
            raise ExplainError(
                f"trend(regions[{idx}]) requires positive x bounds on a log_x axis.",
                fix_hint="Use positive x0 and x1 values when log_x=True.",
            )
        text = str(label).strip()
        parsed.append((p0, p1, text))
        spec_out.append([_jsonable(raw0), _jsonable(raw1), text])
    return parsed, spec_out


def _parse_trend_callouts(
    callouts: Sequence[tuple[Any, float, str]] | None,
    x_kind: str,
    x_text: Sequence[str],
    *,
    log_x: bool,
    log_y: bool,
) -> tuple[list[tuple[float, float, str]], list[list[Any]]]:
    """Validate ``trend(callouts=[(x, y, note), ...])`` (max 4)."""
    if callouts is None:
        return [], []
    if isinstance(callouts, (str, bytes, Mapping)) or not isinstance(callouts, Sequence):
        raise ExplainError(
            f"trend(callouts) must be a list of (x, y, note) tuples, got {type(callouts).__name__}.",
            fix_hint='e.g. callouts=[(5, 1200, "peak load")].',
        )
    if len(callouts) > MAX_CALLOUTS:
        raise ExplainError(
            f"trend(callouts) got {len(callouts)} callouts; at most {MAX_CALLOUTS} stay legible.",
            fix_hint=f"Keep at most {MAX_CALLOUTS} callouts for the most important points.",
        )
    parsed: list[tuple[float, float, str]] = []
    spec_out: list[list[Any]] = []
    for idx, item in enumerate(callouts):
        if isinstance(item, (str, bytes, Mapping)) or not isinstance(item, Sequence) or len(item) != 3:
            raise ExplainError(
                f"trend(callouts[{idx}]) must be an (x, y, note) 3-tuple, got {item!r}.",
                fix_hint='Pass (x, y, "short note") for each callout.',
            )
        raw_x, raw_y, note = item
        px = _parse_x_point(raw_x, x_kind, x_text, f"trend(callouts[{idx}]) x")
        py = _to_float(raw_y, f"trend(callouts[{idx}]) y")
        if not math.isfinite(py):
            raise ExplainError(
                f"trend(callouts[{idx}]) y={raw_y!r} must be finite.",
                fix_hint="Pass a finite numeric y coordinate for the callout anchor.",
            )
        if log_x and px <= 0:
            raise ExplainError(
                f"trend(callouts[{idx}]) x must be positive on a log_x axis.",
                fix_hint="Use positive x values when log_x=True.",
            )
        if log_y and py <= 0:
            raise ExplainError(
                f"trend(callouts[{idx}]) y must be positive on a log y axis.",
                fix_hint="Use positive y values when log=True.",
            )
        text = str(note).strip()
        if not text:
            raise ExplainError(
                f"trend(callouts[{idx}]) has an empty note.",
                fix_hint='Pass a short descriptive note, e.g. (5, 1200, "v2.3 regression").',
            )
        parsed.append((px, py, text))
        spec_out.append([_jsonable(raw_x), float(py), text])
    return parsed, spec_out


def _visible_text_boxes(ctx: _Ctx, exclude: Any = None) -> list[Bbox]:
    """Window bounding boxes of all visible non-empty Text artists on the figure."""
    from matplotlib.text import Text

    renderer = ctx.fig.canvas.get_renderer()
    return [
        t.get_window_extent(renderer)
        for t in ctx.fig.findobj(Text)
        if t is not exclude and t.get_visible() and t.get_text().strip() and t.get_alpha() != 0
    ]


def _audit_line_paths(ax: Axes) -> list[Any]:
    """Display-space paths of visible non-grid lines on ``ax`` (matching audit_figure)."""
    grid = {id(g) for g in (*ax.get_xgridlines(), *ax.get_ygridlines())}
    return [
        ln.get_transform().transform_path(ln.get_path())
        for ln in ax.lines
        if id(ln) not in grid
        and ln.get_visible()
        and len(ln.get_xdata()) >= 2
        and ln.get_linestyle() not in ("None", "", " ")
        and ln.get_linewidth() > 0
    ]


def _pad_bbox(bb: Bbox, pad: float = 1.5) -> Bbox:
    return Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)


def _place_region_labels(
    ctx: _Ctx,
    ax: Axes,
    regions: Sequence[tuple[float, float, str]],
    *,
    log_x: bool = False,
) -> None:
    """Place muted top labels centered inside shaded regions, avoiding lines and text."""
    sz = ctx.sizes
    theme = ctx.theme
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    fig_box = ctx.fig.bbox
    paths = _audit_line_paths(ax)
    taken = _visible_text_boxes(ctx)
    x_lo, x_hi = sorted(ax.get_xlim())
    for r0, r1, text in regions:
        if not text:
            continue
        vis0 = max(r0, x_lo)
        vis1 = min(r1, x_hi)
        if vis0 >= vis1:
            vis0, vis1 = r0, r1
        mid_x = math.sqrt(vis0 * vis1) if (log_x and vis0 > 0 and vis1 > 0) else 0.5 * (vis0 + vis1)
        note = ax.annotate(
            _plain(text, theme),
            (mid_x, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0.0, -3.0),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=sz.small,
            color=theme.muted,
            zorder=6,
            bbox=ctx.halo_bbox(0.08, alpha=0.82),
            annotation_clip=False,
        )
        cands = [
            (mid_x, 1.0, "center", "top", 0.0, -3.0, True),
            (mid_x, 0.88, "center", "top", 0.0, 0.0, True),
            (mid_x, 0.0, "center", "bottom", 0.0, 3.0, True),
            (vis0, 1.0, "left", "top", 3.0, -3.0, True),
            (vis1, 1.0, "right", "top", -3.0, -3.0, True),
            (vis0, 0.0, "left", "bottom", 3.0, 3.0, True),
            (vis1, 0.0, "right", "bottom", -3.0, 3.0, True),
            (mid_x, 0.72, "center", "top", 0.0, 0.0, True),
            (mid_x, 0.50, "center", "center", 0.0, 0.0, True),
            (mid_x, 0.25, "center", "bottom", 0.0, 0.0, True),
            (mid_x, 1.0, "center", "bottom", 0.0, 2.5, False),
        ]
        best = cands[0]
        best_score = (999, 999, 999, 999)
        for cx, yfrac, ha, va, dx, dy, inside_pref in cands:
            note.xy = (cx, yfrac)
            note.set_ha(ha)
            note.set_va(va)
            note.set_position((dx, dy))
            bb = note.get_window_extent(renderer)
            pbb = _pad_bbox(bb, 1.5)
            out_fig = int(
                not (
                    bb.x0 >= fig_box.x0 + 2
                    and bb.x1 <= fig_box.x1 - 2
                    and bb.y0 >= fig_box.y0 + 2
                    and bb.y1 <= fig_box.y1 - 2
                )
            )
            out_frame = int(
                not (
                    bb.x0 >= frame.x0 - 2
                    and bb.x1 <= frame.x1 + 2
                    and bb.y0 >= frame.y0 - 2
                    and bb.y1 <= frame.y1 + 2
                )
            )
            n_line = sum(1 for p in paths if p.intersects_bbox(bb, filled=False))
            n_text = sum(1 for tb in taken if pbb.overlaps(tb))
            score = (out_fig, n_line, n_text, out_frame if inside_pref else out_frame + 1)
            if score < best_score:
                best_score = score
                best = (cx, yfrac, ha, va, dx, dy, inside_pref)
            if score == (0, 0, 0, 0):
                break
        note.xy = (best[0], best[1])
        note.set_ha(best[2])
        note.set_va(best[3])
        note.set_position((best[4], best[5]))
        taken.append(note.get_window_extent(renderer))


def _place_point_labels(
    ctx: _Ctx,
    ax: Axes,
    items: Sequence[tuple[float, float, str, str]],
    *,
    dots: Sequence[tuple[float, float]],
    whiskers: Sequence[tuple[float, float, float]],
    lead: bool = False,
) -> None:
    """Name landmark points beside their dot, clear of dots, whiskers, lines and text.

    Each label tries spots right, left, above and below its dot (then the diagonals,
    then twice and three times as far); the first spot touching nothing wins, else
    the least crowded. A label set away from its dot gets a thin leader line.
    ``lead=True`` (a cloud of unconnected dots, where the nearest dot to a label may
    be another item's) sets every label a little further out, always with a leader.
    """
    sz = ctx.sizes
    theme = ctx.theme
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    k = ctx.pt_per_px
    paths = _audit_line_paths(ax)
    taken = _visible_text_boxes(ctx)
    r_px = 3.2 * sz.scale / k
    dot_boxes = [
        Bbox.from_extents(px - r_px, py - r_px, px + r_px, py + r_px)
        for px, py in (ax.transData.transform(d) for d in dots)
    ]
    w_px = 1.0 / k
    whisker_boxes = []
    for wx, lo, hi in whiskers:
        (x0, y0), (_x1, y1) = ax.transData.transform([(wx, lo), (wx, hi)])
        whisker_boxes.append(Bbox.from_extents(x0 - w_px, min(y0, y1), x0 + w_px, max(y0, y1)))
    near = [
        (6.0, 0.0, "left", "center"), (-6.0, 0.0, "right", "center"),
        (0.0, 7.0, "center", "bottom"), (0.0, -7.0, "center", "top"),
        (5.0, 5.0, "left", "bottom"), (-5.0, 5.0, "right", "bottom"),
        (5.0, -5.0, "left", "top"), (-5.0, -5.0, "right", "top"),
    ]
    offsets = [
        (dx * m, dy * m, ha, va)
        for m in ((1.6, 2.4, 3.2) if lead else (1.0, 2.0, 3.0))
        for dx, dy, ha, va in near
    ]
    for px, py, text, col in items:
        own = ax.transData.transform((px, py))
        note = ax.annotate(
            _plain(text, theme),
            (px, py),
            xytext=offsets[0][:2],
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=sz.small,
            color=theme.muted if col == theme.context_line else ctx.text_color(col),
            zorder=7,
            bbox=ctx.halo_bbox(0.08, alpha=0.85),
            annotation_clip=False,
        )
        best: tuple[Any, ...] | None = None
        for dx, dy, ha, va in offsets:
            note.set_position((dx, dy))
            note.set_ha(ha)
            note.set_va(va)
            bb = note.get_window_extent(renderer)
            pbb = _pad_bbox(bb, 1.0)
            score = (
                int(not (bb.x0 >= frame.x0 and bb.x1 <= frame.x1 and bb.y0 >= frame.y0 and bb.y1 <= frame.y1)),
                sum(1 for tb in taken if pbb.overlaps(tb)),
                # A line through the text (a fit, a reference) reads worse than a dot
                # behind its halo, and the audit blocks it: it ranks first.
                sum(1 for p in paths if p.intersects_bbox(bb, filled=False)),
                sum(1 for db in dot_boxes if pbb.overlaps(db)),
                sum(1 for wb in whisker_boxes if pbb.overlaps(wb)),
                math.hypot(dx, dy),
            )
            if best is None or score < best[0]:
                best = (score, dx, dy, ha, va)
            if score[:5] == (0, 0, 0, 0, 0):
                break
        assert best is not None
        _score, dx, dy, ha, va = best
        note.set_position((dx, dy))
        note.set_ha(ha)
        note.set_va(va)
        final = note.get_window_extent(renderer)
        if lead or dx and dy or math.hypot(dx, dy) > 9.0:  # set off diagonally or far: a leader
            ex = min(max(float(own[0]), final.x0), final.x1)
            ey = min(max(float(own[1]), final.y0), final.y1)
            ax.annotate(
                "",
                (px, py),
                xytext=((ex - float(own[0])) * k, (ey - float(own[1])) * k),
                textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": col, "linewidth": 0.5, "shrinkA": 0, "shrinkB": 3.0},
                annotation_clip=False,
            )
        taken.append(final)


def _callout_arrow_segment(
    ax_px: float, ay_px: float, bb: Bbox
) -> tuple[float, float, Any | None]:
    """Return ``(start_x_px, start_y_px, trimmed_path)`` from nearest edge of ``bb`` to anchor."""
    from matplotlib.path import Path as MplPath

    px = min(max(ax_px, bb.x0), bb.x1)
    py = min(max(ay_px, bb.y0), bb.y1)
    vx, vy = ax_px - px, ay_px - py
    seg_len = math.hypot(vx, vy)
    if seg_len < 7.0:
        return px, py, None
    t0 = min(0.35, 3.0 / seg_len)
    t1 = max(t0 + 0.05, 1.0 - 7.5 / seg_len)
    s0 = (px + t0 * vx, py + t0 * vy)
    s1 = (px + t1 * vx, py + t1 * vy)
    return px, py, MplPath([s0, s1])


def _two_line_wrap(text: str) -> str | None:
    """Split a multi-word callout near its middle onto two lines; None for single words."""
    words = text.split()
    if len(words) < 2 or "\n" in text:
        return None
    best_i = min(
        range(1, len(words)),
        key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))),
    )
    return " ".join(words[:best_i]) + "\n" + " ".join(words[best_i:])


def _place_callouts(
    ctx: _Ctx,
    ax: Axes,
    callouts: Sequence[tuple[float, float, str]],
) -> None:
    """Place direct callout annotations with leader arrows, avoiding lines, text, and arrow crossings."""
    sz = ctx.sizes
    theme = ctx.theme
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    fig_box = ctx.fig.bbox
    paths = _audit_line_paths(ax)
    taken = _visible_text_boxes(ctx)
    k = ctx.pt_per_px
    arrow_kw = {
        "arrowstyle": "-|>,head_length=0.35,head_width=0.2",
        "color": theme.muted,
        "linewidth": 0.75 * sz.scale,
        "shrinkA": 2.0,
        "shrinkB": 3.5,
    }
    base_offsets = [
        # Tier 1: short clean offsets
        (12.0, 14.0, "left", "bottom"),
        (-12.0, 14.0, "right", "bottom"),
        (12.0, -14.0, "left", "top"),
        (-12.0, -14.0, "right", "top"),
        (0.0, 18.0, "center", "bottom"),
        (0.0, -18.0, "center", "top"),
        (18.0, 0.0, "left", "center"),
        (-18.0, 0.0, "right", "center"),
        # Tier 2: medium & shifted-center offsets
        (20.0, 22.0, "left", "bottom"),
        (-20.0, 22.0, "right", "bottom"),
        (20.0, -22.0, "left", "top"),
        (-20.0, -22.0, "right", "top"),
        (14.0, -22.0, "center", "top"),
        (-14.0, -22.0, "center", "top"),
        (14.0, 22.0, "center", "bottom"),
        (-14.0, 22.0, "center", "bottom"),
        (0.0, 28.0, "center", "bottom"),
        (0.0, -28.0, "center", "top"),
        (28.0, 10.0, "left", "bottom"),
        (-28.0, 10.0, "right", "bottom"),
        (28.0, -10.0, "left", "top"),
        (-28.0, -10.0, "right", "top"),
        # Tier 3: wider fallback offsets
        (0.0, 42.0, "center", "bottom"),
        (0.0, -42.0, "center", "top"),
        (32.0, 34.0, "left", "bottom"),
        (-32.0, 34.0, "right", "bottom"),
        (32.0, -34.0, "left", "top"),
        (-32.0, -34.0, "right", "top"),
        (44.0, 0.0, "left", "center"),
        (-44.0, 0.0, "right", "center"),
        (0.0, 56.0, "center", "bottom"),
        (0.0, -56.0, "center", "top"),
    ]
    for cx, cy, text in callouts:
        disp = ax.transData.transform((cx, cy))
        ax_px, ay_px = float(disp[0]), float(disp[1])
        fx, fy = ax.transAxes.inverted().transform(disp)
        note = ax.annotate(
            _plain(text, theme),
            xy=(cx, cy),
            xycoords="data",
            xytext=(12.0, 14.0),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=sz.small,
            color=theme.ink,
            zorder=7,
            bbox=ctx.halo_bbox(0.16, alpha=0.92),
            annotation_clip=False,
        )
        # Prefer pointing inward away from the nearest plot edges.
        prefer_dx = -1.0 if fx > 0.55 else 1.0
        prefer_dy = -1.0 if fy > 0.60 else 1.0
        ordered = sorted(
            base_offsets,
            key=lambda c: (
                int(math.hypot(c[0], c[1]) // 18),
                0 if c[0] * prefer_dx >= 0 else 1,
                0 if c[1] * prefer_dy >= 0 else 1,
                math.hypot(c[0], c[1]),
            ),
        )
        text_variants = [text]
        wrapped = _two_line_wrap(text)
        if wrapped is not None:
            text_variants.append(wrapped)

        best_variant = text
        best = ordered[0]
        best_score: tuple[int, int, int, int, int, int, int, float] = (
            999,
            999,
            999,
            999,
            999,
            999,
            999,
            1e9,
        )
        for v_idx, variant in enumerate(text_variants):
            note.set_text(_plain(variant, theme))
            for dx, dy, ha, va in ordered:
                note.set_position((dx, dy))
                note.set_ha(ha)
                note.set_va(va)
                bb = note.get_window_extent(renderer)
                pbb = _pad_bbox(bb, 1.5)
                out_fig = int(
                    not (
                        bb.x0 >= fig_box.x0 + 3
                        and bb.x1 <= fig_box.x1 - 3
                        and bb.y0 >= fig_box.y0 + 3
                        and bb.y1 <= fig_box.y1 - 3
                    )
                )
                out_frame = int(
                    not (
                        bb.x0 >= frame.x0 + 1
                        and bb.x1 <= frame.x1 - 1
                        and bb.y0 >= frame.y0 + 3.5
                        and bb.y1 <= frame.y1 - 1
                    )
                )
                n_line = sum(1 for p in paths if p.intersects_bbox(bb, filled=False))
                n_text = sum(1 for tb in taken if pbb.overlaps(tb))
                _, _, seg_path = _callout_arrow_segment(ax_px, ay_px, bb)
                if seg_path is not None:
                    n_arrow_text = sum(
                        1 for tb in taken if seg_path.intersects_bbox(_pad_bbox(tb, 1.0), filled=True)
                    )
                    n_arrow_line = sum(1 for p in paths if seg_path.intersects_path(p, filled=False))
                else:
                    n_arrow_text = 0
                    n_arrow_line = 0
                score = (
                    out_fig,
                    n_line,
                    n_text,
                    n_arrow_text,
                    n_arrow_line,
                    out_frame,
                    v_idx,
                    math.hypot(dx, dy),
                )
                if score < best_score:
                    best_score = score
                    best = (dx, dy, ha, va)
                    best_variant = variant
                if score[:6] == (0, 0, 0, 0, 0, 0):
                    break
            if best_score[:6] == (0, 0, 0, 0, 0, 0):
                break
        note.set_text(_plain(best_variant, theme))
        note.set_position((best[0], best[1]))
        note.set_ha(best[2])
        note.set_va(best[3])
        final_bb = note.get_window_extent(renderer)
        start_px, start_py, _ = _callout_arrow_segment(ax_px, ay_px, final_bb)
        ax.annotate(
            "",
            xy=(cx, cy),
            xycoords="data",
            xytext=((start_px - ax_px) * k, (start_py - ay_px) * k),
            textcoords="offset points",
            arrowprops=arrow_kw,
            zorder=6,
            annotation_clip=False,
        )
        taken.append(final_bb)
