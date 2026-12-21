"""relate() scatter form for mint.explain."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
    NullLocator,
)
from matplotlib.transforms import Bbox

from ..annotations import _relax_positions_pt
from .compare import _comparison_tone
from .core import (
    MAX_COLORED_SERIES,
    MAX_FACETS,
    ExplainError,
    Panel,
    _clean_sign,
    _Ctx,
    _draw_top_legend,
    _facet_shape,
    _FacetGrid,
    _guarded,
    _is_strict,
    _issue,
    _jsonable,
    _legend_extra_mm,
    _names,
    _narrow_log_ticks,
    _plain,
    _record_adjustment,
    _reference_line,
    _resolve_x_unit,
    _sig_text,
    _slope_ci,
    _small_n_caution,
    _tick_label,
    _values_array,
)
from .marks import tag_points

# --------------------------------------------------------------------------- #
# relate
# --------------------------------------------------------------------------- #


_SUPER_DIGITS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"  # ⁰¹²³⁴⁵⁶⁷⁸⁹


def _reciprocal_unit(unit: str) -> str | None:
    """The unit a reciprocal one inverts, with the positive power: "µm⁻½" -> "µm½",
    "K⁻¹" -> "K", "s^-1" -> "s", "1/s" -> "s". None unless ``unit`` is one such unit."""
    u = unit.strip()
    m = re.fullmatch(rf"([^\s/·*^]+)\s*\N{{SUPERSCRIPT MINUS}}([{_SUPER_DIGITS}½⅓¼]+)", u)
    if m:
        base, power = m.groups()
        return base if power == "\N{SUPERSCRIPT ONE}" else base + power
    m = re.fullmatch(r"([^\s/·*^]+)\s*\^\s*\(?\s*-\s*([\d./]+)\s*\)?", u)
    if m:
        base, power = m.groups()
        return base if power == "1" else f"{base}^{power}"
    m = re.fullmatch(r"1\s*/\s*([^\s/·*^]+)", u)
    return m.group(1) if m else None


def _line_text(slope: float, intercept: float, x_name: str, y_name: str) -> str:
    """``y = 2.1·x + 3.4`` with Unicode minus and three significant figures."""
    sign = "\N{MINUS SIGN}" if intercept < 0 else "+"
    return f"{y_name} = {_sig_text(slope)}\N{MIDDLE DOT}{x_name} {sign} {_sig_text(abs(intercept))}"


def _strength(r: float) -> str:
    return (
        "no"
        if not math.isfinite(r) or abs(r) < 0.2
        else "weak"
        if abs(r) < 0.5
        else "moderate"
        if abs(r) < 0.8
        else "strong"
    )


def _r_text(r: float) -> str:
    return _clean_sign(f"{r:.2f}") if math.isfinite(r) else "n/a"


_FRONTIER_MODES: dict[str, tuple[int, int]] = {
    "upper-left": (-1, 1),   # lower x, higher y (capability vs cost/latency)
    "upper-right": (1, 1),   # higher x, higher y
    "lower-left": (-1, -1),  # lower x, lower y
    "lower-right": (1, -1),  # higher x, lower y
}
_MAX_LABEL_ALL = 24


def _pareto_indices(xs: np.ndarray, ys: np.ndarray, mode: str) -> list[int]:
    """Return indices of non-dominated Pareto frontier points ordered by ascending x."""
    sx, sy = _FRONTIER_MODES[mode]
    # Point j dominates i if sx*x_j >= sx*x_i and sy*y_j >= sy*y_i with at least one strict.
    n = len(xs)
    keep: list[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if (
                sx * xs[j] >= sx * xs[i] - 1e-12
                and sy * ys[j] >= sy * ys[i] - 1e-12
                and (sx * xs[j] > sx * xs[i] + 1e-12 or sy * ys[j] > sy * ys[i] + 1e-12)
            ):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    keep.sort(key=lambda idx: (float(xs[idx]), float(ys[idx])))
    return keep


_COMPACT_LOG_LADDERS: tuple[tuple[float, ...], ...] = (
    (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0),
    (1.0, 2.0, 3.0, 5.0),
    (1.0, 2.0, 5.0),
)


def _plain_log_text(v: float, minus: str) -> str:
    """A log tick as a plain number ("0.01", "1", "20", "10,000")."""
    if v <= 0 or not math.isfinite(v):
        return ""
    rounded = round(v)
    if abs(v - rounded) <= 1e-9 * max(1.0, abs(v)):
        return f"{rounded:,}" if abs(rounded) >= 10_000 else str(rounded)
    return _tick_label(v, minus)


def _plain_decades(axis: Any, lims: tuple[float, float], minus: str) -> tuple[float, float]:
    """Decade ticks between 0.001 and 100,000 read as plain numbers ("0.01", "1", "10"),
    which a reader names more readily than "10⁻²"."""
    ticks = [float(t) for t in axis.get_major_locator().tick_values(*lims)]
    shown = [t for t in ticks if lims[0] * (1 - 1e-9) <= t <= lims[1] * (1 + 1e-9)]
    if shown and all(1e-3 * (1 - 1e-9) <= t <= 1e5 * (1 + 1e-9) for t in shown):
        axis.set_major_formatter(FuncFormatter(lambda v, _p: _plain_log_text(v, minus)))
    return lims


def _editorial_log_ticks(
    axis: Any,
    lo: float,
    hi: float,
    minus: str,
    *,
    data_lo: float,
    data_hi: float,
) -> tuple[float, float]:
    """Human-readable log ticks for compact spans (< 2.5 decades), delegating wider spans to
    ``_narrow_log_ticks`` (decades, labelled as plain numbers between 0.001 and 100,000)."""
    lo = lo if lo > 0 else hi / 10.0
    if hi <= lo or math.log10(hi / lo) >= 2.5:
        return _plain_decades(axis, _narrow_log_ticks(axis, lo, hi, minus, extend=False, data_hi=data_hi), minus)

    k0 = math.floor(math.log10(lo)) - 1
    k1 = math.ceil(math.log10(hi)) + 1
    chosen: list[float] = []
    for ladder in _COMPACT_LOG_LADDERS:
        cands = [m * (10.0**k) for k in range(k0, k1 + 1) for m in ladder]
        in_range = [c for c in cands if lo * (1.0 - 1e-9) <= c <= hi * (1.0 + 1e-9)]
        # Ensure at least one tick sits at or above data_hi and one at or below data_lo when close
        if len(in_range) <= 7:
            chosen = in_range
            if len(chosen) < 3:
                top_t = min((c for c in cands if c >= data_hi * (1.0 - 1e-9)), default=hi)
                bot_t = max((c for c in cands if c <= data_lo * (1.0 + 1e-9)), default=lo)
                lo = min(lo, bot_t * 0.96)
                hi = max(hi, top_t * 1.04)
                chosen = [c for c in cands if lo * (1.0 - 1e-9) <= c <= hi * (1.0 + 1e-9)]
            break
    if not chosen:
        return _plain_decades(axis, _narrow_log_ticks(axis, lo, hi, minus, extend=False, data_hi=data_hi), minus)

    axis.set_major_locator(FixedLocator(chosen))
    axis.set_major_formatter(FuncFormatter(lambda v, _p: _plain_log_text(v, minus)))
    axis.set_minor_locator(NullLocator())
    axis.set_minor_formatter(NullFormatter())
    return lo, hi


@_guarded("relate")
def relate(
    x: Sequence[float] | str,
    y: Sequence[float] | str,
    *,
    x_label: str,
    y_label: str,
    data: Any = None,
    title: str | None = None,
    right_label: str | None = None,
    names: Sequence[str] | str | None = None,
    groups: Sequence[str] | str | None = None,
    highlight: str | Sequence[str] | None = None,
    fit: bool = False,
    frontier: bool | str = False,
    label_all: bool = False,
    connect_groups: bool = False,
    outlined_markers: bool = False,
    line_color: str | None = None,
    marker_colors: Mapping[str, str] | None = None,
    frame: bool = False,
    log_x: bool = False,
    log_y: bool = False,
    reference: float | tuple[float, str] | None = None,
    x_reference: float | tuple[float, str] | None = None,
    unit: str | None = None,
    x_unit: str | None = None,
    callouts: Sequence[tuple[Any, float, str]] | None = None,
    regions: Sequence[tuple[Any, Any, str]] | None = None,
    facet: bool = False,
    legend: bool | str = False,
    label_points: str | Sequence[str] | None = None,
    frontier_before: Sequence[bool] | str | None = None,
    frontier_labels: Sequence[str] | None = None,
) -> Panel:
    """Do two measures move together? A scatter with both axes named.

    ``names`` labels the points so ``highlight`` can call out up to three of
    them, or set ``label_all=True`` (with ``names=``, up to 24 points) to label
    every point directly with collision avoidance. ``groups`` gives each point
    a group (at most four), coloured and labelled on the plot; ``highlight``
    may then name a group, and ``connect_groups=True`` draws trajectory lines
    connecting points within each group in x order. Pass ``data=`` (rows or
    DataFrame) to read ``x``, ``y``, ``names``, and ``groups`` by column name.
    ``fit=True`` adds a least-squares line (one per group) and reports r, n,
    slope and intercept. ``frontier=True`` (or ``"upper-left"`` |
    ``"upper-right"`` | ``"lower-left"`` | ``"lower-right"``) draws the exact
    non-dominated Pareto frontier envelope and lists frontier items in ``facts``.
    ``outlined_markers=True`` renders editorial dark-outlined pastel circles
    connected by dark ink trajectories (``line_color=``, ``marker_colors=``)
    with a top-right square-swatch legend (``legend="swatch"``) and curvature-aware
    effort labels; ``right_label=`` adds a quiet top-right subtitle and
    ``frame=True`` draws a crisp hairline border around the panel.
    ``reference=(value, "label")`` draws a horizontal line at that y;
    ``x_reference=(value, "label")`` draws a quiet vertical guide at that x, named at
    the top (a budget, a deadline, a threshold the headline is about). A y axis whose
    values are all non-negative starts at zero rather than below it.
    ``facet=True`` (with ``groups=``, 2-12 groups) draws one small scatter per group
    on shared x and y axes, the other groups' points in grey behind it; ``fit=True``
    then fits each facet.

    Labels are placed so each one is nearer its own point than any other point (and
    clear of markers and other labels); where no spot nearby qualifies, the label moves
    out and a thin leader line connects it to its point. ``label_points="frontier"``
    (with ``frontier=``) or ``label_points=[names]`` labels only those points and draws
    them in the figure colour while every other point stays a muted, unlabelled dot.
    ``frontier_before=`` (one boolean per point, or a boolean column of ``data=``) marks
    the points that existed at an earlier date: their frontier is drawn as a neutral
    line beneath the current frontier, which becomes the subject (accent line and
    points, the rest muted). ``frontier_labels=("End of 2025", "Now")`` names the two
    lines directly at their ends.
    """
    legend_mode: bool | str
    if isinstance(legend, bool):
        legend_mode = legend
    elif isinstance(legend, str) and legend.strip().lower() == "swatch":
        legend_mode = "swatch"
    else:
        raise ExplainError(
            f"relate(legend={legend!r}) must be True or False (or 'swatch').",
            fix_hint="Pass legend=True for a top legend, legend='swatch' for outlined square swatches, or legend=False (default).",
        )
    if not isinstance(outlined_markers, bool):
        raise ExplainError(
            f"relate(outlined_markers={outlined_markers!r}) must be True or False.",
            fix_hint="Pass outlined_markers=True for dark-outlined pastel markers.",
        )
    if not isinstance(frame, bool):
        raise ExplainError(
            f"relate(frame={frame!r}) must be True or False.",
            fix_hint="Pass frame=True for a hairline card border around the panel.",
        )
    if line_color is not None and (not isinstance(line_color, str) or not line_color.strip()):
        raise ExplainError(
            f"relate(line_color={line_color!r}) must be a non-empty colour string.",
            fix_hint="Pass a hex or CSS colour string, e.g. line_color='#1E293B'.",
        )
    if right_label is not None and not isinstance(right_label, str):
        raise ExplainError(
            f"relate(right_label={right_label!r}) must be a string.",
            fix_hint="Pass a short right-aligned header subtitle, e.g. right_label='Accuracy vs Cost'.",
        )
    right_label_clean = right_label.strip() if isinstance(right_label, str) and right_label.strip() else None
    marker_color_map: dict[str, str] = {}
    if marker_colors is not None:
        if not isinstance(marker_colors, Mapping):
            raise ExplainError(
                f"relate(marker_colors) must be a mapping of name -> colour, got {type(marker_colors).__name__}.",
                fix_hint='Pass a dict like marker_colors={"Fable 5.1": "#E9D985", "Fable 5": "#A8C3BC"}.',
            )
        for k, v in marker_colors.items():
            if not isinstance(v, str) or not v.strip():
                raise ExplainError(
                    f"relate(marker_colors[{k!r}]={v!r}) must be a non-empty colour string.",
                    fix_hint="Provide valid hex/CSS colour strings for every entry in marker_colors.",
                )
            marker_color_map[str(k)] = v.strip()
    if not x_label or not y_label:
        raise ExplainError(
            "relate() needs x_label and y_label.",
            fix_hint='Name both measures with their units, e.g. x_label="Batch size", '
            'y_label="Throughput (req/s)".',
        )
    frontier_mode: str | None = None
    if frontier is True:
        frontier_mode = "upper-left"
    elif isinstance(frontier, str):
        key = frontier.strip().lower().replace("_", "-").replace(" ", "-")
        if key not in _FRONTIER_MODES:
            raise ExplainError(
                f"relate(frontier={frontier!r}) is not a valid frontier direction.",
                fix_hint=f"Use True/'upper-left', or one of: {', '.join(_FRONTIER_MODES)}.",
            )
        frontier_mode = key
    elif frontier not in (False, None):
        raise ExplainError(
            f"relate(frontier={frontier!r}) must be a bool or direction string.",
            fix_hint="Use frontier=True (upper-left: high y, low x) or 'upper-right'/'lower-left'/'lower-right'.",
        )
    if isinstance(frontier_before, str):
        if data is None:
            raise ExplainError(
                f"relate(frontier_before={frontier_before!r}) names a column, but no data= was given.",
                fix_hint="Pass data= with that boolean column, or a list of booleans (one per point).",
            )
        from .._tabular import extract_records

        fb_cols, fb_rows = extract_records(data, what="relate(data)")
        if frontier_before not in fb_cols:
            raise ExplainError(
                f"relate(frontier_before={frontier_before!r}) is not a column of data.",
                fix_hint=f"Use one of: {', '.join(map(repr, fb_cols[:12]))}.",
            )
        frontier_before = [row.get(frontier_before) for row in fb_rows]
    if data is not None:
        from .._tabular import resolve_relate_table

        x, y, names, groups = resolve_relate_table(
            data,
            x_col=x,
            y_col=y,
            names=names,
            groups=groups,
        )
    xs = _values_array(x, "relate(x)")
    ys = _values_array(y, "relate(y)")
    if xs.shape != ys.shape or xs.ndim != 1:
        raise ExplainError(
            f"relate() got {xs.size} x values and {ys.size} y values.",
            fix_hint="Pass two equal-length lists of numbers.",
        )
    keep = np.isfinite(xs) & np.isfinite(ys)
    n_dropped = int((~keep).sum())
    point_names = [str(nm) for nm in names] if names is not None else None
    if point_names is not None and len(point_names) != xs.size:
        raise ExplainError(
            "relate(names) must have one name per point.",
            fix_hint="Pass names aligned with x and y, or omit names.",
        )
    point_groups = [str(g) for g in groups] if groups is not None else None
    if point_groups is not None and len(point_groups) != xs.size:
        raise ExplainError(
            "relate(groups) must have one group label per point.",
            fix_hint='Pass groups aligned with x and y, e.g. groups=["A", "A", "B", ...].',
        )
    group_names = list(dict.fromkeys(point_groups)) if point_groups is not None else []
    before_raw: list[bool] | None = None
    if frontier_before is not None:
        flags = list(frontier_before)
        if len(flags) != xs.size or not all(isinstance(f, (bool, np.bool_)) or f in (0, 1) for f in flags):
            raise ExplainError(
                "relate(frontier_before) must give one boolean per point.",
                fix_hint="Pass [True, False, ...] aligned with x and y: True where the point existed at the earlier date.",
            )
        if frontier_mode is None:
            raise ExplainError(
                "relate(frontier_before=...) compares two frontiers, so it needs frontier=.",
                fix_hint="Pass frontier=True (or a direction) as well.",
            )
        before_raw = [bool(f) for f in flags]
    if frontier_labels is not None:
        if before_raw is None or isinstance(frontier_labels, str) or len(list(frontier_labels)) != 2:
            raise ExplainError(
                "relate(frontier_labels=...) names the earlier and the current frontier.",
                fix_hint='Pass frontier_before= as well, and two labels, e.g. ("End of 2025", "Now").',
            )
        frontier_labels = [str(t) for t in frontier_labels]
    if label_points is not None:
        if label_all:
            raise ExplainError(
                "relate(label_points=...) and label_all=True both choose what to label.",
                fix_hint="Pass one of them.",
            )
        if facet or group_names:
            raise ExplainError(
                "relate(label_points=...) labels chosen points of an ungrouped scatter.",
                fix_hint="Drop groups=/facet=, or use highlight= for up to three points.",
            )
        if isinstance(label_points, str) and label_points != "frontier":
            label_points = [label_points]
        if label_points == "frontier":
            if frontier_mode is None:
                raise ExplainError(
                    'relate(label_points="frontier") needs frontier=.',
                    fix_hint="Pass frontier=True (or a direction) as well, or name the points to label.",
                )
        elif point_names is None:
            raise ExplainError(
                "relate(label_points=[...]) needs names= to find the points.",
                fix_hint="Pass names=[...] aligned with x and y (or a column name with data=).",
            )
        else:
            label_points = [str(nm) for nm in label_points]
            missing_lp = [nm for nm in label_points if nm not in point_names]
            if missing_lp:
                raise ExplainError(
                    f"relate(label_points) names {missing_lp[:4]!r}, which are not points.",
                    fix_hint="Use names from names=.",
                )
    if facet:
        blocked = [
            arg
            for arg, used in (
                ("label_all=True", label_all),
                ("frontier=", frontier_mode is not None),
                ("connect_groups=True", connect_groups),
                ("callouts=", bool(callouts)),
                ("regions=", bool(regions)),
                ("x_reference=", x_reference is not None),
            )
            if used
        ]
        if facet is not True or not 2 <= len(group_names) or blocked:
            raise ExplainError(
                "relate(facet=True) needs groups= with 2-12 groups"
                + (f" and cannot be combined with {', '.join(blocked)}" if blocked else "")
                + (f"; got facet={facet!r}" if facet is not True else "")
                + ".",
                fix_hint="Pass groups=[...] (one label per point) with facet=True; draw "
                + ("an unfaceted relate() for " + ", ".join(blocked) if blocked else "one panel")
                + " otherwise.",
            )
        if len(group_names) > MAX_FACETS:
            if _is_strict():
                raise ExplainError(
                    f"relate(facet=True) got {len(group_names)} groups; more than {MAX_FACETS} "
                    "small multiples is a wall.",
                    fix_hint=f"Keep at most {MAX_FACETS} groups (merge or filter the rest).",
                    rule="too_many_series",
                )
            kept = set(group_names[:MAX_FACETS])
            mask = [g in kept for g in point_groups]  # type: ignore[union-attr]
            xs, ys = xs[np.array(mask)], ys[np.array(mask)]
            point_groups = [g for g, ok in zip(point_groups, mask, strict=True) if ok]  # type: ignore[arg-type]
            if point_names is not None:
                point_names = [nm for nm, ok in zip(point_names, mask, strict=True) if ok]
            keep = np.isfinite(xs) & np.isfinite(ys)
            n_dropped = int((~keep).sum())
            _record_adjustment(
                f"relate(facet=True): trimmed {len(group_names)} groups to first {MAX_FACETS}"
            )
            group_names = group_names[:MAX_FACETS]
    if len(group_names) > MAX_COLORED_SERIES and not facet:
        raise ExplainError(
            f"relate(groups) has {len(group_names)} groups; more than {MAX_COLORED_SERIES} "
            "colours cannot be told apart or held in mind.",
            fix_hint=f"relate(groups=) takes at most {MAX_COLORED_SERIES} groups: merge groups, "
            "drop groups= and highlight= the 1-3 points the takeaway names, or use one relate() "
            "panel per set of groups.",
            rule="too_many_series",
        )
    hl_groups: list[str] = []
    hl: list[str] = []
    if highlight is not None:
        wanted = [highlight] if isinstance(highlight, str) else [str(h) for h in highlight]
        if group_names and all(h in group_names for h in wanted):
            hl_groups = _names(wanted, group_names, "relate(highlight)")
        elif point_names is None:
            raise ExplainError(
                "relate(highlight) needs names= (or groups=) to know which points to call out.",
                fix_hint="Pass names=[...] aligned with x and y, or name a group from groups=.",
            )
        else:
            hl = _names(wanted, point_names, "relate(highlight)")
    if facet and hl:
        raise ExplainError(
            "relate(facet=True) highlights groups, not single points.",
            fix_hint="Pass highlight= with group names (each facet is one group), or drop facet=True.",
        )
    ref = _reference_line(reference, "relate(reference)")
    x_ref = _reference_line(x_reference, "relate(x_reference)")
    if x_ref is not None and not math.isfinite(x_ref[0]):
        raise ExplainError(
            f"relate(x_reference) must be a finite number, got {x_ref[0]!r}.",
            fix_hint='Use x_reference=(1.0, "$1 a task").',
        )
    if log_x and x_ref is not None and x_ref[0] <= 0:
        raise ExplainError(
            "relate(x_reference) must be positive on a log x axis.",
            fix_hint="Drop the guide or log_x=True.",
        )
    spec_points = {
        "x": _jsonable(xs),
        "y": _jsonable(ys),
        "names": point_names,
        "groups": point_groups,
    }
    xs, ys = xs[keep], ys[keep]
    before_mask = (
        np.array([f for f, ok in zip(before_raw, keep, strict=True) if ok], dtype=bool)
        if before_raw is not None
        else None
    )
    if point_names is not None:
        point_names = [nm for nm, ok in zip(point_names, keep, strict=True) if ok]
    if point_groups is not None:
        point_groups = [g for g, ok in zip(point_groups, keep, strict=True) if ok]
    if label_all:
        if point_names is None:
            raise ExplainError(
                "relate(label_all=True) needs names= to know what to label each point.",
                fix_hint="Pass names=[...] aligned with x and y (or column name with data=).",
            )
        if xs.size > _MAX_LABEL_ALL:
            raise ExplainError(
                f"relate(label_all=True) got {xs.size} points; labelling more than {_MAX_LABEL_ALL} "
                "points creates unreadable clutter.",
                fix_hint=f"Keep at most {_MAX_LABEL_ALL} points with label_all=True, or drop label_all and use highlight= for 1-3 focal points.",
                rule="too_many_items",
            )
    if connect_groups and not group_names:
        raise ExplainError(
            "relate(connect_groups=True) needs groups= to know which points form each trajectory.",
            fix_hint='Pass groups=[...] (or column name with data=), e.g. groups="family".',
        )
    if xs.size < 3:
        raise ExplainError(
            f"relate() has {xs.size} complete points; a relationship needs >= 3.",
            fix_hint="Use compare() for a couple of items.",
        )
    if (log_x and xs.min() <= 0) or (log_y and ys.min() <= 0):
        raise ExplainError(
            "relate() log axes need strictly positive values.",
            fix_hint="Drop log_x/log_y or remove non-positive points.",
        )
    if log_y and ref is not None and ref[0] <= 0:
        raise ExplainError(
            "relate(reference) must be positive on a log y axis.",
            fix_hint="Drop the reference or log_y=True.",
        )
    region_items, regions_spec = _parse_relate_regions(regions, log_x=log_x)
    callout_items, callouts_spec = _parse_relate_callouts(callouts, log_x=log_x, log_y=log_y)
    fx = np.log10(xs) if log_x else xs
    fy = np.log10(ys) if log_y else ys

    def _fit(mask: np.ndarray) -> tuple[float, float, float]:
        gx, gy = fx[mask], fy[mask]
        if gx.size < 2:
            return float("nan"), float("nan"), float("nan")
        r_val = (
            float(np.corrcoef(gx, gy)[0, 1]) if np.ptp(gx) > 0 and np.ptp(gy) > 0 else float("nan")
        )
        if np.ptp(gx) > 0:
            m, b = np.polyfit(gx, gy, 1)
            return r_val, float(m), float(b)
        return r_val, float("nan"), float("nan")

    if unit is not None and not isinstance(unit, str):
        raise ExplainError(
            f"relate(unit={unit!r}) must be a string.",
            fix_hint='Pass the y unit as text, e.g. unit="MPa".',
        )
    y_unit = (unit or "").strip() or None
    x_unit_given = x_unit
    x_unit = _resolve_x_unit(x_unit, x_label, "relate")
    everyone = np.ones(xs.size, bool)
    r, slope, intercept = _fit(everyone)
    strength = _strength(r)
    direction = "" if strength == "no" else (" positive" if r > 0 else " negative")
    space = " in log space" if (log_x or log_y) else ""
    x_sym = "log\N{SUBSCRIPT ONE}\N{SUBSCRIPT ZERO}(x)" if log_x else "x"
    y_sym = "log\N{SUBSCRIPT ONE}\N{SUBSCRIPT ZERO}(y)" if log_y else "y"
    group_masks = {
        g: np.array([pg == g for pg in point_groups], dtype=bool)  # type: ignore[union-attr]
        for g in group_names
    }
    group_fits = {g: _fit(mask) for g, mask in group_masks.items()}

    def _slope_fact(shown: str, mask: np.ndarray, m: float, b: float) -> str | None:
        """A fitted slope with its 95% CI, e.g. "Cu-Zn: slope 327 (95% CI 270–385) MPa per µm".

        A log-space slope is stated per log₁₀ unit, without the axis units.
        """
        lo, hi = _slope_ci(fx[mask], fy[mask], m, b)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        inverse = _reciprocal_unit(x_unit) if x_unit else None
        if space:
            per = f"{y_sym} per {x_sym}"
        elif inverse:
            # Per a reciprocal unit is times the unit: "MPa·µm½", not "MPa per µm⁻½".
            per = f"{y_unit}\N{MIDDLE DOT}{inverse}" if y_unit else inverse
        else:
            y_part = f"{y_unit} " if y_unit else ""
            per = f"{y_part}per {x_unit}" if x_unit else f"{y_part}per unit x"
        return (
            f"{shown}: slope{space} {_sig_text(m)} (95% CI {_sig_text(lo)}\N{EN DASH}"
            f"{_sig_text(hi)}) {per}"
        )

    pooled = (
        f"Pearson r = {_r_text(r)} (n = {xs.size}): {strength}{direction} linear relationship"
        + space
    )
    facts: list[str] = [] if group_names else [pooled]
    if fit and not group_names and math.isfinite(slope):
        facts.append(
            f"fitted line{space}: {_line_text(slope, intercept, x_sym, y_sym)}"
            + (f" (x = {x_label}, y = {y_label})" if not space else "")
        )
        ci = _slope_fact("fitted line", everyone, slope, intercept)
        if ci:
            facts.append(ci)
    for g in group_names:
        g_r, g_m, g_b = group_fits[g]
        text = f"{g}: r = {_r_text(g_r)}, n = {int(group_masks[g].sum())}"
        if fit and math.isfinite(g_m):
            text += f"; fitted line{space}: {_line_text(g_m, g_b, x_sym, y_sym)}"
        facts.append(text)
    if fit:
        for g in group_names:
            _g_r, g_m, g_b = group_fits[g]
            ci = _slope_fact(g, group_masks[g], g_m, g_b) if math.isfinite(g_m) else None
            if ci:
                facts.append(ci)
    # Alt text: every group's r (and line), then the pooled r; else the pooled r.
    alt_facts = facts[: len(group_names)] if group_names else facts[:1]
    if group_names:
        # Pooled r mixes the groups (Simpson's paradox): stated after the per-group r.
        facts.append(
            f"pooled across groups: r = {_r_text(r)}, n = {xs.size}{space} "
            "(mixes groups; see per-group r)"
        )
        alt_facts.append(facts[-1])
        caution = _small_n_caution(
            {g: int(group_masks[g].sum()) for g in group_names},
            "r is a rough estimate" + (" and so is the fitted line" if fit else ""),
        )
        if caution:
            facts.append(caution)
    frontier_idx: list[int] = (
        _pareto_indices(fx, fy, frontier_mode) if frontier_mode is not None else []
    )
    if frontier_mode is not None and frontier_idx:
        if point_names is not None:
            f_names = ", ".join(point_names[i] for i in frontier_idx)
            facts.append(
                f"Pareto frontier ({frontier_mode}, {len(frontier_idx)} of {xs.size}): {f_names}"
            )
        else:
            facts.append(f"Pareto frontier ({frontier_mode}): {len(frontier_idx)} of {xs.size} points")
    before_idx: list[int] = []
    if before_mask is not None and frontier_mode is not None:
        sub = np.flatnonzero(before_mask)
        if sub.size:
            before_idx = [int(sub[i]) for i in _pareto_indices(fx[sub], fy[sub], frontier_mode)]
        then_name = frontier_labels[0] if frontier_labels else "earlier frontier"
        listed = (
            ", ".join(point_names[i] for i in before_idx)
            if point_names is not None
            else f"{len(before_idx)} points"
        )
        facts.append(
            f"{then_name} (points marked frontier_before, {len(before_idx)} of {int(sub.size)}): {listed}"
        )
        moved = [i for i in frontier_idx if not before_mask[i]]
        facts.append(f"{len(moved)} of {len(frontier_idx)} current frontier points are new since then")
    if x_ref is not None:
        n_within = int((xs <= x_ref[0]).sum())
        facts.append(
            f"vertical guide at x = {_sig_text(x_ref[0])}"
            + (f" ({x_ref[1]})" if x_ref[1] else "")
            + f": {n_within} of {xs.size} points at or below it"
        )
    label_idx: list[int] = []
    if label_points == "frontier":
        label_idx = list(frontier_idx)
    elif label_points is not None and point_names is not None:
        label_idx = list(dict.fromkeys(point_names.index(nm) for nm in label_points if nm in point_names))
    # The current frontier is the subject when it is compared with an earlier one; chosen
    # labels are the subject otherwise. Everything else is a muted, unlabelled dot.
    accent_idx = set(frontier_idx) if before_mask is not None else set(label_idx)
    quiet_rest = before_mask is not None or label_points is not None
    # highlight= beside a quiet subject rings the points a headline names, in their role's colour
    ringed_hl = quiet_rest and bool(hl) and not group_names
    if n_dropped:
        facts.append(
            f"{n_dropped} point{'s' if n_dropped > 1 else ''} with a missing value dropped"
        )
    use_swatch_legend = bool(
        group_names
        and not facet
        and (legend_mode == "swatch" or (outlined_markers and len(group_names) >= 2 and legend_mode is False))
    )
    use_legend = bool(group_names and not facet and (legend_mode is True or use_swatch_legend))
    legend_above_axes = use_legend
    issues: list[dict[str, Any]] = []
    if fit and group_names:
        # One line per group: judge each drawn fit, and warn only when none is strong
        # enough to carry a line (a flat fit next to a steep one is often the finding).
        drawn = {g: group_fits[g][0] for g in group_names if math.isfinite(group_fits[g][1])}
        if drawn and all(_strength(g_r) in {"no", "weak"} for g_r in drawn.values()):
            listed = ", ".join(f"{g} r = {_r_text(g_r)}" for g, g_r in drawn.items())
            issues.append(
                _issue(
                    "fit_on_weak_relationship",
                    "warning",
                    f"fit=True draws a line through a weak relationship in every group ({listed}).",
                    "Drop fit=True, or say in the title that the relationship is weak.",
                )
            )
    elif fit and strength in {"no", "weak"}:
        issues.append(
            _issue(
                "fit_on_weak_relationship",
                "warning",
                f"fit=True draws a line through a {strength} relationship (r = {_r_text(r)}).",
                "Drop fit=True, or say in the title that the relationship is weak.",
            )
        )

    def _point_marks(ctx: _Ctx, artist: Any, idx: Any) -> None:
        idx = np.flatnonzero(idx) if np.asarray(idx).dtype == bool else np.asarray(idx, dtype=int)
        tag_points(ctx, artist, xs[idx], ys[idx], [
            {"name": point_names[i] if point_names else (point_groups[i] if group_names else None),
             "x": xs[i], "value": ys[i], "unit": y_unit}
            for i in idx
        ])

    def _style_axes(ax: Axes, sz: Any, theme: Any) -> None:
        """Spines, grid, scales, ticks and tick formats of the scatter's axes."""
        if theme.hide_spines:
            for spine in ax.spines.values():
                spine.set_visible(False)
            if theme.grid_style != "none" and theme.grid_lw > 0:
                ax.grid(
                    axis="both",
                    color=theme.grid,
                    linestyle=theme.grid_style,
                    linewidth=theme.grid_lw,
                )
        else:
            for name in ("top", "right"):
                ax.spines[name].set_visible(False)
            if theme.inline_y_ticks:
                ax.spines["left"].set_visible(False)
                ax.spines["bottom"].set_color(theme.axis)
                ax.spines["bottom"].set_linewidth(theme.axis_lw)
                ax.grid(
                    axis="y",
                    color=theme.grid,
                    linestyle=theme.grid_style,
                    linewidth=theme.grid_lw,
                )
            else:
                for name in ("left", "bottom"):
                    ax.spines[name].set_color(theme.axis)
                    ax.spines[name].set_linewidth(theme.axis_lw)
                if outlined_markers or frame:
                    ax.grid(
                        axis="y",
                        color=theme.grid,
                        linestyle="-",
                        linewidth=max(0.4, float(theme.grid_lw) or 0.5),
                    )
                else:
                    ax.grid(False)
        ax.set_axisbelow(True)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.tick_params(
            length=theme.tick_length,
            width=theme.tick_width,
            color=theme.axis,
            labelsize=sz.small,
            labelcolor=theme.muted,
        )
        if theme.inline_y_ticks:
            ax.tick_params(axis="y", length=0)
        minus = theme.minus_sign
        for axis, is_log in ((ax.xaxis, log_x), (ax.yaxis, log_y)):
            if not is_log:
                axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
                axis.set_major_formatter(
                    FuncFormatter(lambda v, _p, m=minus, a=axis: _tick_label(v, m, a))
                )

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None] | None:
        sz = ctx.sizes
        theme = ctx.theme
        effects = ctx.line_effects()
        _style_axes(ax, sz, theme)
        minus = theme.minus_sign
        ax.set_xlabel(_plain(x_label, theme), fontsize=sz.small, color=theme.muted, labelpad=3)
        alpha = 0.9 if xs.size <= 40 else (0.6 if xs.size <= 250 else 0.32)
        # Points called out: highlighted names, or (without highlight) names coloured
        # elsewhere in the figure, so a point keeps its entity's colour.
        called = list(hl)
        if not hl and not group_names and point_names:
            called = [nm for nm in dict.fromkeys(point_names) if nm in ctx.colors]
        is_focus = (
            np.array([(nm in called) for nm in point_names])
            if point_names
            else np.zeros(xs.size, bool)
        )
        group_color: dict[str, str] = {}
        if group_names:
            if hl_groups:
                for i, g in enumerate(hl_groups):
                    group_color[g] = marker_color_map.get(g) or ctx.colors.get(g, theme.accent_colors[i])
                for g in group_names:
                    group_color.setdefault(g, marker_color_map.get(g) or theme.axis)
            else:
                for i, g in enumerate(group_names):
                    group_color[g] = marker_color_map.get(g) or ctx.colors.get(g, theme.series_colors[i])
            order = [g for g in group_names if g not in hl_groups] + hl_groups
            for g in order:
                mask = group_masks[g] & ~is_focus
                focus_group = not hl_groups or g in hl_groups
                if connect_groups and int(group_masks[g].sum()) >= 2:
                    g_idx = np.flatnonzero(group_masks[g])
                    g_idx = g_idx[np.argsort(fx[g_idx], kind="stable")]
                    traj_color = (
                        line_color
                        if line_color is not None
                        else (theme.ink if outlined_markers else group_color[g])
                    )
                    traj_kw: dict[str, Any] = {
                        "color": traj_color,
                        "linewidth": (
                            (1.15 if focus_group else 0.85) * sz.scale
                            if outlined_markers
                            else (1.25 if focus_group else 0.85) * sz.scale
                        ),
                        "alpha": (0.95 if focus_group else 0.55) if outlined_markers else (0.7 if focus_group else 0.4),
                        "zorder": 3 if outlined_markers else 2,
                        "label": "_trajectory",
                    }
                    if effects is not None:
                        traj_kw["path_effects"] = effects
                    ax.plot(xs[g_idx], ys[g_idx], **traj_kw)
                _point_marks(ctx, ax.scatter(
                    xs[mask],
                    ys[mask],
                    s=((6.8 if outlined_markers else 4.0) * sz.scale) ** 2,
                    color=group_color[g],
                    alpha=(1.0 if focus_group else 0.75) if outlined_markers else (alpha if focus_group else min(alpha, 0.6)),
                    edgecolor=theme.ink if outlined_markers else theme.background,
                    linewidth=0.9 if outlined_markers else 0.4,
                    zorder=5 if outlined_markers else (3 if focus_group else 2),
                ), mask)
        elif quiet_rest:
            acc_mask = np.zeros(xs.size, bool)
            acc_mask[list(accent_idx)] = True
            rest = ~is_focus & ~acc_mask
            _point_marks(ctx, ax.scatter(
                xs[rest],
                ys[rest],
                s=(3.6 * sz.scale) ** 2,
                color=_comparison_tone(theme, 0.3),
                edgecolor=theme.background,
                linewidth=0.4,
                zorder=2,
            ), rest)
            sel = ~is_focus & acc_mask
            _point_marks(ctx, ax.scatter(
                xs[sel],
                ys[sel],
                s=(4.8 * sz.scale) ** 2,
                color=ctx.default_color,
                edgecolor=theme.background,
                linewidth=0.6,
                zorder=5,
            ), sel)
        else:
            base_color = theme.axis if called else ctx.default_color
            _point_marks(ctx, ax.scatter(
                xs[~is_focus],
                ys[~is_focus],
                s=((6.8 if outlined_markers else 4.0) * sz.scale) ** 2,
                color=base_color,
                alpha=1.0 if outlined_markers else alpha,
                edgecolor=theme.ink if outlined_markers else theme.background,
                linewidth=0.9 if outlined_markers else 0.4,
                zorder=5 if outlined_markers else 2,
            ), ~is_focus)
        # Plot highlighted point markers before autoscale_view() so log-axis limits
        # never clip an extreme highlighted point off the canvas.
        called_points: list[tuple[str, int, str]] = []
        for i, name in enumerate(called):
            idx = point_names.index(name)  # type: ignore[union-attr]
            ringed = ringed_hl
            if ringed:
                # Beside a quiet subject the points a headline names keep their role's
                # colour (subject, earlier frontier or context) and gain a size and a ring.
                col = (
                    ctx.default_color
                    if idx in accent_idx
                    else _comparison_tone(theme, 0.55 if idx in before_idx else 0.3)
                )
            else:
                col = marker_color_map.get(name) or ctx.colors.get(
                    name, theme.accent_colors[i % len(theme.accent_colors)]
                )
            _point_marks(ctx, ax.scatter(
                [xs[idx]],
                [ys[idx]],
                s=((7.2 if outlined_markers else (6.4 if ringed else 5.4)) * sz.scale) ** 2,
                color=col,
                edgecolor=theme.ink if (outlined_markers or ringed) else theme.background,
                linewidth=0.9 if outlined_markers else (1.1 * sz.scale if ringed else 0.7),
                zorder=6 if (outlined_markers or ringed) else 5,
            ), [idx])
            called_points.append((name, idx, col))
        if ref is not None:
            ax.axhline(ref[0], color=theme.ink, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
            if ref[1]:
                ax.annotate(
                    _plain(ref[1], theme),
                    (0.0, ref[0]),
                    xycoords=("axes fraction", "data"),
                    xytext=(2.0, 2.5),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=sz.small,
                    color=theme.muted,
                    bbox=ctx.halo_bbox(0.1),
                )
        x_ref_art: Any = None
        if x_ref is not None:
            ax.axvline(
                x_ref[0],
                color=_comparison_tone(theme),
                linewidth=0.7 * sz.scale,
                linestyle=(0, (3, 2)),
                zorder=1.5,
                label="_xref",
            )
            if x_ref[1]:
                x_ref_art = ax.annotate(
                    _plain(x_ref[1], theme),
                    (x_ref[0], 1.0),
                    xycoords=("data", "axes fraction"),
                    xytext=(3.0, -1.0),
                    textcoords="offset points",
                    ha="left",
                    va="top",
                    fontsize=sz.small,
                    color=theme.muted,
                    zorder=4,
                    bbox=ctx.halo_bbox(0.1),
                )
        if label_all or outlined_markers or label_idx:
            ax.margins(
                x=0.12 if outlined_markers else 0.10,
                y=0.18 if outlined_markers else 0.14,
            )
        ax.autoscale_view()
        for axis, is_log in ((ax.xaxis, log_x), (ax.yaxis, log_y)):
            if is_log:
                lo_v, hi_v = sorted(axis.get_view_interval())
                vals_arr = xs if axis is ax.xaxis else ys
                data_lo = float(vals_arr.min())
                data_hi = float(vals_arr.max())
                if axis is ax.yaxis and ref is not None:
                    data_lo = min(data_lo, ref[0])
                    data_hi = max(data_hi, ref[0])
                if axis is ax.xaxis and x_ref is not None:
                    data_lo = min(data_lo, x_ref[0])
                    data_hi = max(data_hi, x_ref[0])
                    lo_v, hi_v = min(lo_v, x_ref[0]), max(hi_v, x_ref[0])
                lims = _editorial_log_ticks(
                    axis, lo_v, hi_v, minus, data_lo=data_lo, data_hi=data_hi
                )
                (ax.set_xlim if axis is ax.xaxis else ax.set_ylim)(*lims)
        if not log_y:
            # Non-negative values (scores, counts, rates) never get an axis below zero:
            # the margin shrinks to a marker's padding under the zero line.
            y_floor = min(float(ys.min()), ref[0] if ref is not None else math.inf)
            lo_v, hi_v = ax.get_ylim()
            if y_floor >= 0 and lo_v < 0 < hi_v:
                ax.set_ylim(-0.025 * hi_v, hi_v)
        if region_items:
            saved_xlim, saved_ylim = ax.get_xlim(), ax.get_ylim()
            for r0, r1, _r_lbl in region_items:
                ax.axvspan(
                    r0,
                    r1,
                    color=theme.context_fill,
                    alpha=0.12,
                    linewidth=0,
                    zorder=0,
                )
            ax.set_xlim(*saved_xlim)
            ax.set_ylim(*saved_ylim)

        line_names: list[tuple[list[int], str, str]] = []
        if before_mask is not None and frontier_mode is not None:
            # Two frontiers: the earlier one in a neutral line, the current one the subject.
            then_col = _comparison_tone(theme, 0.55)
            now_col = ctx.default_color
            for f_idx, col, lw, z in ((before_idx, then_col, 1.1, 2.5), (frontier_idx, now_col, 1.6, 3.5)):
                if len(f_idx) >= 2:
                    ax.plot(
                        xs[f_idx],
                        ys[f_idx],
                        color=col,
                        linewidth=lw * sz.scale,
                        solid_joinstyle="round",
                        zorder=z,
                        label="_frontier",
                    )
            if frontier_labels:
                if before_idx:
                    line_names.append((before_idx, frontier_labels[0], then_col))
                if frontier_idx:
                    line_names.append((frontier_idx, frontier_labels[1], now_col))
        elif frontier_mode is not None and len(frontier_idx) >= 2:
            ax.plot(
                xs[frontier_idx],
                ys[frontier_idx],
                color=theme.ink,
                linewidth=1.05 * sz.scale,
                linestyle=(0, (4, 2.5)),
                alpha=0.72,
                zorder=2,
                label="_frontier",
            )
            ax.scatter(
                xs[frontier_idx],
                ys[frontier_idx],
                s=(6.8 * sz.scale) ** 2,
                facecolors="none",
                edgecolors=theme.ink,
                linewidths=0.75 * sz.scale,
                alpha=0.65,
                zorder=4,
            )

        def _fit_line(mask: np.ndarray, m: float, b: float, color: str, z: int) -> None:
            gx = np.linspace(fx[mask].min(), fx[mask].max(), 50)
            gy = m * gx + b
            fit_kw: dict[str, Any] = {
                "color": color,
                "linewidth": 0.9 * sz.scale,
                "zorder": z,
                "label": "_fit",
            }
            if effects is not None:
                fit_kw["path_effects"] = effects
            ax.plot(10**gx if log_x else gx, 10**gy if log_y else gy, **fit_kw)

        if fit and not group_names and math.isfinite(slope):
            _fit_line(everyone, slope, intercept, theme.ink, 3)
            ax.annotate(
                _plain(f"r = {_r_text(r)}, n = {xs.size}", theme),
                (0.0 if r < 0 else 1.0, 0.0),
                xycoords="axes fraction",
                xytext=(5.0 if r < 0 else -5.0, 5.0),
                textcoords="offset points",
                ha="left" if r < 0 else "right",
                va="bottom",
                fontsize=sz.small,
                color=theme.muted,
                bbox=ctx.halo_bbox(0.15, alpha=0.9),
            )
        prefer_below_map: dict[int, bool] = {}
        if (outlined_markers or connect_groups) and label_all and point_names is not None:
            if group_names:
                overall_mean = float(np.mean(fy))
                group_means = {g: float(np.mean(fy[group_masks[g]])) for g in group_names}
                for g in group_names:
                    g_idx = np.flatnonzero(group_masks[g])
                    g_idx = g_idx[np.argsort(fx[g_idx], kind="stable")]
                    for pos, raw_i in enumerate(g_idx):
                        i_cur = int(raw_i)
                        if 0 < pos < len(g_idx) - 1:
                            i_prev = int(g_idx[pos - 1])
                            i_next = int(g_idx[pos + 1])
                            dx_c = float(fx[i_next] - fx[i_prev])
                            if dx_c > 1e-12:
                                t = float(fx[i_cur] - fx[i_prev]) / dx_c
                                y_chord = float(fy[i_prev]) + t * float(fy[i_next] - fy[i_prev])
                                prefer_below_map[i_cur] = bool(
                                    float(fy[i_cur]) < y_chord - 1e-9
                                    or float(fy[i_cur]) < float(fy[i_prev]) - 1e-9
                                )
                            else:
                                prefer_below_map[i_cur] = bool(
                                    len(group_names) >= 2 and group_means[g] < overall_mean
                                )
                        else:
                            prefer_below_map[i_cur] = bool(
                                len(group_names) >= 2 and group_means[g] < overall_mean
                            )
            else:
                order_all = np.argsort(fx, kind="stable")
                for pos, raw_i in enumerate(order_all):
                    i_cur = int(raw_i)
                    if 0 < pos < len(order_all) - 1:
                        i_prev = int(order_all[pos - 1])
                        i_next = int(order_all[pos + 1])
                        dx_c = float(fx[i_next] - fx[i_prev])
                        if dx_c > 1e-12:
                            t = float(fx[i_cur] - fx[i_prev]) / dx_c
                            y_chord = float(fy[i_prev]) + t * float(fy[i_next] - fy[i_prev])
                            prefer_below_map[i_cur] = bool(
                                float(fy[i_cur]) < y_chord - 1e-9
                                or float(fy[i_cur]) < float(fy[i_prev]) - 1e-9
                            )
                        else:
                            prefer_below_map[i_cur] = False
                    else:
                        prefer_below_map[i_cur] = False

        point_notes: list[tuple[Any, bool, bool | None, int | None]] = []
        labeled_indices: set[int] = set()
        # Frontier line names sit at each line's end; placed after the point labels.
        line_notes: list[tuple[Any, bool, bool | None, int | None]] = []
        for f_idx, f_text, f_col in line_names:
            end_i = max(f_idx, key=lambda i: float(fx[i]))
            note = ax.annotate(
                _plain(f_text, theme),
                (xs[end_i], ys[end_i]),
                xytext=(8.0, 0.0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=sz.small,
                fontweight="bold",
                color=ctx.text_color(f_col),
                zorder=6,
                bbox=ctx.halo_bbox(0.12),
            )
            line_notes.append((note, False, None, -1))
        for name, idx, col in called_points:
            labeled_indices.add(idx)
            right_half = (fx[idx] - fx.min()) > 0.62 * (np.ptp(fx) or 1.0)
            note = ax.annotate(
                _plain(name, theme),
                (xs[idx], ys[idx]),
                xytext=(-6.0 if right_half else 6.0, 5.0),
                textcoords="offset points",
                ha="right" if right_half else "left",
                va="bottom",
                fontsize=sz.small,
                fontweight="bold",
                color=theme.ink if (outlined_markers or ringed_hl) else ctx.text_color(col),
                zorder=6,
                bbox=ctx.halo_bbox(0.12),
            )
            point_notes.append((note, right_half, prefer_below_map.get(idx), idx))
        if label_all and point_names is not None:
            # Label frontier points first so they claim the cleanest spots, then remaining points.
            ordered_idx = [i for i in frontier_idx if i not in labeled_indices] + [
                i for i in range(xs.size) if i not in labeled_indices and i not in frontier_idx
            ]
            for idx in ordered_idx:
                nm = point_names[idx]
                right_half = (fx[idx] - fx.min()) > 0.62 * (np.ptp(fx) or 1.0)
                if point_groups is not None:
                    g = point_groups[idx]
                    focus_g = not hl_groups or g in hl_groups
                    if outlined_markers:
                        tcol = theme.ink if focus_g else theme.muted
                    else:
                        tcol = ctx.text_color(group_color[g]) if focus_g else theme.muted
                else:
                    tcol = theme.ink if (outlined_markers or idx in frontier_idx) else theme.muted
                pref = prefer_below_map.get(idx)
                note = ax.annotate(
                    _plain(nm, theme),
                    (xs[idx], ys[idx]),
                    xytext=(0.0, -9.5 if pref else 9.5)
                    if pref is not None
                    else (-6.0 if right_half else 6.0, 4.5),
                    textcoords="offset points",
                    ha="center" if pref is not None else ("right" if right_half else "left"),
                    va=("top" if pref else "bottom") if pref is not None else "bottom",
                    fontsize=sz.small,
                    fontweight="normal",
                    color=tcol,
                    zorder=6 if outlined_markers else 5,
                    bbox=ctx.halo_bbox(0.10),
                )
                point_notes.append((note, right_half, pref, idx))
        if label_idx and point_names is not None:
            for idx in sorted(label_idx, key=lambda i: -float(fy[i])):
                if idx in labeled_indices:
                    continue
                labeled_indices.add(idx)
                right_half = (fx[idx] - fx.min()) > 0.62 * (np.ptp(fx) or 1.0)
                if frontier_mode is not None and idx in frontier_idx:
                    # a frontier point's empty side is the one nothing dominates it from
                    right_half = _FRONTIER_MODES[frontier_mode][0] < 0
                note = ax.annotate(
                    _plain(point_names[idx], theme),
                    (xs[idx], ys[idx]),
                    xytext=(-6.0 if right_half else 6.0, 4.5),
                    textcoords="offset points",
                    ha="right" if right_half else "left",
                    va="bottom",
                    fontsize=sz.small,
                    color=theme.ink,
                    zorder=6,
                    bbox=ctx.halo_bbox(0.10),
                )
                point_notes.append((note, right_half, None, idx))
        # Line names first (beyond each line's end), then the points from the top down:
        # the crowded top of a rising frontier gets the first pick of spots.
        point_notes[:0] = line_notes

        right_lbl_art: Any = None
        if right_label_clean is not None:
            y_off_pt = (sz.small * 2.25 + 3.0) if use_swatch_legend else 5.0
            right_lbl_art = ax.annotate(
                _plain(right_label_clean, theme),
                (1.0, 1.0),
                xycoords="axes fraction",
                xytext=(0.0, y_off_pt),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=sz.small,
                color=theme.muted,
                annotation_clip=False,
            )

        def _clear_point_notes(extra_boxes: Sequence[Bbox] = ()) -> None:
            """Place each label where it is nearer its own point than any other point, clear
            of markers, labels and lines; where nothing nearby qualifies, farther out with a
            thin leader line to its point."""
            if not point_notes:
                return
            renderer = ctx.fig.canvas.get_renderer()
            ax_box = ax.get_window_extent(renderer)
            pts_disp = ax.transData.transform(np.column_stack([xs, ys]))
            px_per_pt = ctx.fig.dpi / 72.0
            marker_pad_px = ((4.2 if outlined_markers else 2.6) * sz.scale) * px_per_pt
            avoid_paths = [
                ln.get_transform().transform_path(ln.get_path())
                for ln in ax.lines
                if ln.get_visible() and ln.get_label() in {"_fit", "_frontier", "_trajectory", "_xref"}
            ]
            placed: list[Bbox] = list(extra_boxes)
            if right_lbl_art is not None:
                placed.append(right_lbl_art.get_window_extent(renderer))
            if x_ref_art is not None:
                # The guide's name sits at the top, on whichever side of it covers fewer points.
                def _covered(side: float) -> int:
                    x_ref_art.set_position((3.0 * side, -1.0))
                    x_ref_art.set_ha("left" if side > 0 else "right")
                    bb_ = x_ref_art.get_window_extent(renderer).padded(2.0 * px_per_pt)
                    return sum(1 for p_ in pts_disp if bb_.contains(p_[0], p_[1]))

                side_best = min((1.0, -1.0), key=_covered)
                _covered(side_best)
                placed.append(x_ref_art.get_window_extent(renderer))
            leader_paths: list[Any] = []

            def _leader_ends(bb: Bbox, j: int) -> tuple[tuple[float, float], tuple[float, float]]:
                px_, py_ = pts_disp[j]
                return (px_, py_), (min(max(px_, bb.x0), bb.x1), min(max(py_, bb.y0), bb.y1))

            def _dist(bb: Bbox, j: int) -> float:
                px_, py_ = pts_disp[j]
                dx_ = max(bb.x0 - px_, 0.0, px_ - bb.x1)
                dy_ = max(bb.y0 - py_, 0.0, py_ - bb.y1)
                return math.hypot(dx_, dy_)

            def _assess(bb: Bbox, own: int | None) -> tuple[int, int, int, int, int]:
                outside = int(
                    not (
                        bb.x0 >= ax_box.x0 - 2
                        and bb.x1 <= ax_box.x1 + 2
                        and bb.y0 >= ax_box.y0 - 2
                        and bb.y1 <= ax_box.y1 + 2
                    )
                )
                n_other = sum(1 for pb in placed if bb.overlaps(pb))
                padded = Bbox.from_extents(
                    bb.x0 - marker_pad_px, bb.y0 - marker_pad_px, bb.x1 + marker_pad_px, bb.y1 + marker_pad_px
                )
                n_marker = sum(
                    1
                    for j in range(xs.size)
                    if j != own and padded.contains(pts_disp[j, 0], pts_disp[j, 1])
                )
                ambiguous = 0
                if own is not None:
                    d_own = _dist(bb, own)
                    # nearer its own point by a clear margin, not by a pixel
                    margin = 0.5 * d_own + 2.0 * px_per_pt
                    ambiguous = int(
                        any(_dist(bb, j) < d_own + margin for j in range(xs.size) if j != own)
                    )
                n_line = sum(1 for path in [*avoid_paths, *leader_paths] if path.intersects_bbox(bb, filled=False))
                return outside, n_other, n_marker, ambiguous, n_line

            def _leader_hits(bb: Bbox, own: int) -> int:
                """Labels a leader from ``own`` to ``bb`` would cross."""
                p0, p1 = _leader_ends(bb, own)
                seg = MplPath([p0, p1])
                return sum(1 for pb in placed if seg.intersects_bbox(pb, filled=False))

            def _near_cands(right_half: bool, pref_below: bool | None) -> tuple[tuple[float, float, str, str], ...]:
                if pref_below is True:
                    return (
                        (0.0, -9.5, "center", "top"),
                        (7.5, -7.5, "left", "top"),
                        (-7.5, -7.5, "right", "top"),
                        (0.0, -13.0, "center", "top"),
                        (0.0, 9.5, "center", "bottom"),
                        (7.5, 7.5, "left", "bottom"),
                        (-7.5, 7.5, "right", "bottom"),
                        (9.5, 0.0, "left", "center"),
                        (-9.5, 0.0, "right", "center"),
                        (0.0, 13.0, "center", "bottom"),
                    )
                if pref_below is False:
                    side, other = ((-7.5, "right"), (7.5, "left")) if right_half else ((7.5, "left"), (-7.5, "right"))
                    return (
                        (0.0, 9.5, "center", "bottom"),
                        (side[0], 7.5, side[1], "bottom"),
                        (other[0], 7.5, other[1], "bottom"),
                        (0.0, 13.0, "center", "bottom"),
                        (0.0, -9.5, "center", "top"),
                        (side[0], -7.5, side[1], "top"),
                        (other[0], -7.5, other[1], "top"),
                        (side[0] * 9.5 / 7.5, 0.0, side[1], "center"),
                        (other[0] * 9.5 / 7.5, 0.0, other[1], "center"),
                        (0.0, -13.0, "center", "top"),
                    )
                if right_half:
                    return (
                        (-6.0, 5.0, "right", "bottom"),
                        (-6.0, -5.0, "right", "top"),
                        (-8.0, 0.0, "right", "center"),
                        (0.0, 9.0, "center", "bottom"),
                        (0.0, -9.0, "center", "top"),
                        (6.0, -5.0, "left", "top"),
                        (6.0, 5.0, "left", "bottom"),
                        (8.0, 0.0, "left", "center"),
                    )
                return (
                    (6.0, 5.0, "left", "bottom"),
                    (6.0, -5.0, "left", "top"),
                    (8.0, 0.0, "left", "center"),
                    (0.0, 9.0, "center", "bottom"),
                    (0.0, -9.0, "center", "top"),
                    (-6.0, 5.0, "right", "bottom"),
                    (-6.0, -5.0, "right", "top"),
                    (-8.0, 0.0, "right", "center"),
                )

            # Farther spots, joined to the point by a leader line: 12 directions, 5 radii.
            far_cands: list[tuple[float, float, str, str]] = []
            for radius in (16.0, 24.0, 34.0, 48.0, 64.0):
                for ang in range(0, 360, 30):
                    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                    ha = "left" if ca > 0.3 else ("right" if ca < -0.3 else "center")
                    va = "bottom" if sa > 0.3 else ("top" if sa < -0.3 else "center")
                    far_cands.append((radius * ca, radius * sa, ha, va))

            def _try(note: Any, cand: tuple[float, float, str, str], own: int | None) -> tuple[tuple[int, ...], Bbox]:
                note.set_position((cand[0], cand[1]))
                note.set_ha(cand[2])
                note.set_va(cand[3])
                bb = note.get_window_extent(renderer)
                return _assess(bb, own), bb

            leaders: dict[int, Any] = {}
            own_boxes: list[tuple[int | None, Bbox, Any]] = []
            for note, right_half, pref_below, own in point_notes:
                best: tuple[float, float, str, str] | None = None
                best_key: tuple[int, ...] = (999,) * 5
                if own == -1:  # a line's name: just past the line's end
                    own = None
                    cands = ((8.0, 0.0, "left", "center"), (7.0, 6.0, "left", "bottom"), (7.0, -6.0, "left", "top"))
                else:
                    cands = _near_cands(right_half, pref_below)
                for cand in cands:
                    score, _bb = _try(note, cand, own)
                    if score < best_key:
                        best, best_key = cand, score
                    if score == (0, 0, 0, 0, 0):
                        break
                use_leader = False
                if best_key[:4] != (0, 0, 0, 0) and own is not None:
                    # outside, overlaps a label, covers a marker or sits nearer another point:
                    # move out, where a leader line says whose label it is
                    far_best, far_key = None, (999,) * 5
                    for cand in far_cands:
                        score, f_bb = _try(note, cand, own)
                        key = (score[0], score[1] + _leader_hits(f_bb, own), score[2], 0, score[4])
                        if key < far_key:
                            far_best, far_key = cand, key
                        if key == (0, 0, 0, 0, 0):
                            break
                    if far_best is not None and far_key < best_key:
                        best, use_leader = far_best, True
                assert best is not None
                note.set_position((best[0], best[1]))
                note.set_ha(best[2])
                note.set_va(best[3])
                bb = note.get_window_extent(renderer)
                placed.append(bb)
                own_boxes.append((own, bb, note))
                if use_leader and own is not None:
                    leaders[own] = (note, bb)
                    leader_paths.append(MplPath(list(_leader_ends(bb, own))))
            # A label whose nearest point is not its own, or a labelled point whose nearest
            # label is not its own, gets a leader line that says whose label it is.
            for own, bb, note in own_boxes:
                if own is None or own in leaders:
                    continue
                d_own = _dist(bb, own)
                if any(_dist(bb, j) < d_own - 0.5 for j in range(xs.size) if j != own) or any(
                    o2 != own and o2 is not None and _dist(b2, own) < d_own - 0.5 for o2, b2, _n in own_boxes
                ):
                    leaders[own] = (note, bb)
            inv = ax.transData.inverted()
            for own, (note, bb) in leaders.items():
                px_, py_ = pts_disp[own]
                tx = min(max(px_, bb.x0), bb.x1)
                ty = min(max(py_, bb.y0), bb.y1)
                length = math.hypot(tx - px_, ty - py_)
                if length < marker_pad_px * 1.5:
                    continue
                start = marker_pad_px / length
                p0 = inv.transform((px_ + (tx - px_) * start, py_ + (ty - py_) * start))
                p1 = inv.transform((tx, ty))
                ax.add_line(
                    Line2D(
                        [p0[0], p1[0]],
                        [p0[1], p1[1]],
                        color=theme.muted,
                        linewidth=0.6 * sz.scale,
                        zorder=4.5,
                        label="_leader",
                        clip_on=False,
                    )
                )

        def _draw_card_frame() -> None:
            if not frame:
                return
            card_rect: Bbox | None = getattr(ax, "_mintfig_frame_rect", None)
            if card_rect is None:
                renderer = ctx.fig.canvas.get_renderer()
                card_rect = ax.get_tightbbox(renderer)
            if card_rect is None:
                return
            inv = ctx.fig.transFigure.inverted()
            p0 = inv.transform((card_rect.x0, card_rect.y0))
            p1 = inv.transform((card_rect.x1, card_rect.y1))
            ctx.fig.patches.append(
                Rectangle(
                    (float(p0[0]), float(p0[1])),
                    float(p1[0] - p0[0]),
                    float(p1[1] - p0[1]),
                    fill=False,
                    facecolor="none",
                    edgecolor=theme.ink,
                    linewidth=0.8,
                    transform=ctx.fig.transFigure,
                    clip_on=False,
                    zorder=1,
                )
            )

        def _finish_annotations(extra_boxes: Sequence[Bbox] = ()) -> None:
            if point_notes:
                _clear_point_notes(extra_boxes=extra_boxes)
            if region_items:
                _place_relate_regions(ctx, ax, region_items, xs, ys, log_x=log_x)
            if callout_items:
                _place_relate_callouts(ctx, ax, callout_items, xs, ys)
            _draw_card_frame()

        if not group_names:
            return (
                _finish_annotations
                if (point_notes or region_items or callout_items or frame)
                else None
            )

        # Group names sit at each group's right end (its fit line end when fitted),
        # or in a frameless top legend when legend=True / legend="swatch".
        anchors: list[tuple[str, float, float, str, bool]] = []
        for g in group_names:
            mask = group_masks[g]
            _g_r, g_m, g_b = group_fits[g]
            focus_group = not hl_groups or g in hl_groups
            if fit and math.isfinite(g_m):
                _fit_line(mask, g_m, g_b, group_color[g], 4 if focus_group else 3)
                end_x = float(fx[mask].max())
                ax_x = 10**end_x if log_x else end_x
                end_y = g_m * end_x + g_b
                ax_y = 10**end_y if log_y else end_y
            else:
                idx = int(np.flatnonzero(mask)[int(np.argmax(fx[mask]))])
                ax_x, ax_y = float(xs[idx]), float(ys[idx])
            # Context groups keep a direct label in the muted colour, as grey context
            # lines in trend() do, so no cloud on the plot is left unidentified.
            anchors.append((g, ax_x, ax_y, group_color[g], focus_group))

        if use_swatch_legend:
            swatch_handles: list[Any] = []
            swatch_weights: list[str] = []
            swatch_colors: list[str] = []
            for g, _px, _py, col, focus in anchors:
                swatch_handles.append(
                    Patch(
                        facecolor=col,
                        edgecolor=theme.ink,
                        linewidth=0.8,
                        label=_plain(g, theme),
                    )
                )
                swatch_weights.append("bold" if (hl_groups and g in hl_groups) else "normal")
                swatch_colors.append(theme.ink if focus else theme.muted)
            leg = ax.legend(
                handles=swatch_handles,
                loc="lower right",
                bbox_to_anchor=(1.0, 1.025),
                ncol=len(swatch_handles),
                frameon=False,
                fontsize=sz.small,
                handlelength=0.9,
                handleheight=0.9,
                handletextpad=0.45,
                columnspacing=1.2,
                borderpad=0.0,
                borderaxespad=0.0,
            )
            for txt, wt, tc in zip(
                leg.get_texts(), swatch_weights, swatch_colors, strict=True
            ):
                txt.set_fontweight(wt)
                txt.set_color(tc)

            def _finish_swatch_legend() -> None:
                renderer = ctx.fig.canvas.get_renderer()
                leg_boxes = [t.get_window_extent(renderer) for t in leg.get_texts()] if leg else []
                _finish_annotations(extra_boxes=leg_boxes)

            return (
                _finish_swatch_legend
                if (point_notes or region_items or callout_items or frame)
                else None
            )

        if use_legend:
            handles: list[Any] = []
            weights: list[str] = []
            text_colors: list[str] = []
            for g, _px, _py, col, focus in anchors:
                handles.append(
                    Line2D(
                        [],
                        [],
                        marker="o",
                        linestyle="-" if (connect_groups or fit) else "none",
                        linewidth=(1.1 * sz.scale) if (connect_groups or fit) else 0.0,
                        markersize=4.8 * sz.scale,
                        color=col,
                        markerfacecolor=col,
                        markeredgecolor=theme.background,
                        markeredgewidth=0.4,
                        label=_plain(g, theme),
                    )
                )
                weights.append("bold" if (hl_groups and g in hl_groups) else "normal")
                text_colors.append(ctx.text_color(col) if focus else theme.muted)
            leg = _draw_top_legend(
                ctx,
                ax,
                handles,
                weights=weights,
                text_colors=text_colors,
                y_anchor=1.03,
                gutter_mm=12.0,
            )

            def _finish_legend() -> None:
                renderer = ctx.fig.canvas.get_renderer()
                leg_boxes = [t.get_window_extent(renderer) for t in leg.get_texts()] if leg else []
                _finish_annotations(extra_boxes=leg_boxes)

            return (
                _finish_legend
                if (point_notes or region_items or callout_items or frame)
                else None
            )

        notes = [
            ax.annotate(
                _plain(g, theme),
                (px, py),
                xytext=(5.0, 0.0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=sz.small,
                fontweight="bold" if focus else "normal",
                color=ctx.text_color(col) if focus else theme.muted,
                zorder=6,
                bbox=ctx.halo_bbox(0.12),
                annotation_clip=False,
            )
            for g, px, py, col, focus in anchors
        ]

        def _finish() -> None:
            renderer = ctx.fig.canvas.get_renderer()
            box = ax.get_window_extent(renderer)
            k = ctx.pt_per_px
            ys_pt = np.array([ax.transData.transform((a[1], a[2]))[1] * k for a in anchors])
            placed = _relax_positions_pt(
                ys_pt, sz.small * 1.22, box.y0 * k + sz.small * 0.4, box.y1 * k - sz.small * 0.4
            )
            for note, y0, y1 in zip(notes, ys_pt, placed, strict=True):
                note.set_position((5.0, float(y1 - y0)))
            group_boxes = [n.get_window_extent(renderer) for n in notes]
            _finish_annotations(extra_boxes=group_boxes)

        return _finish

    def _card_frames(ctx: _Ctx, ax: Axes, rect: Bbox) -> list[tuple[Axes, Bbox]]:
        ax._mintfig_frame_rect = rect  # type: ignore[attr-defined]
        pad_x = 9.0 * ctx.fig.dpi / 72.0
        pad_y = 8.0 * ctx.fig.dpi / 72.0
        if rect.width > 2 * pad_x + 24 and rect.height > 2 * pad_y + 24:
            inset = Bbox.from_extents(
                rect.x0 + pad_x,
                rect.y0 + pad_y,
                rect.x1 - pad_x,
                rect.y1 - pad_y,
            )
            return [(ax, inset)]
        return [(ax, rect)]

    spec = {
        "title": title,
        "right_label": right_label_clean,
        "unit": unit,
        "x_unit": x_unit_given,
        "x": spec_points["x"],
        "y": spec_points["y"],
        "x_label": x_label,
        "y_label": y_label,
        "names": spec_points["names"],
        "groups": spec_points["groups"],
        "highlight": (hl_groups or hl) or None,
        "fit": fit or None,
        "frontier": frontier_mode,
        "label_all": label_all or None,
        "connect_groups": connect_groups or None,
        "outlined_markers": outlined_markers or None,
        "line_color": line_color.strip() if line_color is not None else None,
        "marker_colors": dict(marker_color_map) or None,
        "frame": frame or None,
        "log_x": log_x or None,
        "log_y": log_y or None,
        "reference": list(ref) if ref else None,
        "x_reference": list(x_ref) if x_ref else None,
        "regions": regions_spec or None,
        "callouts": callouts_spec or None,
        "legend": legend_mode or None,
        "label_points": label_points,
        "frontier_before": before_raw,
        "frontier_labels": list(frontier_labels) if frontier_labels else None,
    }
    if facet:
        spec["facet"] = True
        return _facet_panel(
            spec=spec,
            title=title,
            y_label=y_label,
            y_unit=y_unit,
            x_label=x_label,
            xs=xs,
            ys=ys,
            fx=fx,
            fy=fy,
            group_names=group_names,
            group_masks=group_masks,
            group_fits=group_fits,
            hl_groups=hl_groups,
            fit=fit,
            log_x=log_x,
            log_y=log_y,
            ref=ref,
            facts=facts,
            issues=issues,
            point_names=point_names,
            style_axes=_style_axes,
        )

    extra_chrome_mm = (5.5 if right_label_clean else 0.0) + (7.0 if frame else 0.0)
    return Panel(
        kind="relate",
        alt_facts=alt_facts,
        title=title,
        label=y_label,
        unit=y_unit,
        spec=spec,
        facts=facts,
        describe=f"Scatter plot of {y_label} against {x_label}, {xs.size} points"
        + (f" in {len(group_names)} groups" if group_names else ""),
        issues=issues,
        _height_mm=lambda w, m, s, _t: min(62.0, max(40.0, 0.6 * w))
        + (_legend_extra_mm(group_names, w, m, s) if legend_above_axes else 0.0)
        + extra_chrome_mm,
        _min_height_mm=lambda w, m, s, _t: 34.0
        + (_legend_extra_mm(group_names, w, m, s) if legend_above_axes else 0.0)
        + extra_chrome_mm,
        stretch=True,
        _draw=_draw,
        _frames=_card_frames if frame else None,
        color_items=tuple(dict.fromkeys([*group_names, *(point_names or [])])),
        color_focus=() if ringed_hl else tuple(hl_groups or [*group_names, *hl]),
        color_mode="uniform" if ringed_hl else ("highlight" if (hl_groups or hl) else ("series" if group_names else "uniform")),
        uses_default=ringed_hl or (not group_names and not hl),
    )


_MAX_RELATE_CALLOUTS = 4


def _parse_relate_regions(
    regions: Sequence[tuple[Any, Any, str]] | None,
    *,
    log_x: bool,
) -> tuple[list[tuple[float, float, str]], list[list[Any]]]:
    """Validate ``relate(regions=[(x0, x1, label), ...])``."""
    from collections.abc import Mapping as _Mapping

    from .core import _to_float

    if regions is None:
        return [], []
    if isinstance(regions, (str, bytes, _Mapping)) or not isinstance(regions, Sequence):
        raise ExplainError(
            f"relate(regions) must be a list of (x0, x1, label) tuples, got {type(regions).__name__}.",
            fix_hint='e.g. regions=[(10, 40, "target zone")].',
        )
    parsed: list[tuple[float, float, str]] = []
    spec_out: list[list[Any]] = []
    for idx, item in enumerate(regions):
        if isinstance(item, (str, bytes, _Mapping)) or not isinstance(item, Sequence) or len(item) != 3:
            raise ExplainError(
                f"relate(regions[{idx}]) must be an (x0, x1, label) 3-tuple, got {item!r}.",
                fix_hint='Pass (x0, x1, "short label") for each shaded region.',
            )
        raw0, raw1, label = item
        p0 = _to_float(raw0, f"relate(regions[{idx}]) start")
        p1 = _to_float(raw1, f"relate(regions[{idx}]) end")
        if not (math.isfinite(p0) and math.isfinite(p1)):
            raise ExplainError(
                f"relate(regions[{idx}]) bounds ({raw0!r}, {raw1!r}) must be finite numbers.",
                fix_hint="Use finite numeric bounds for x0 and x1.",
            )
        if p0 >= p1:
            raise ExplainError(
                f"relate(regions[{idx}]) start {raw0!r} must be strictly less than end {raw1!r}.",
                fix_hint="Order each region tuple as (x0, x1, label) with x0 < x1.",
            )
        if log_x and p0 <= 0:
            raise ExplainError(
                f"relate(regions[{idx}]) requires positive x bounds on a log_x axis.",
                fix_hint="Use positive x0 and x1 values when log_x=True.",
            )
        text = str(label).strip()
        parsed.append((p0, p1, text))
        spec_out.append([float(p0), float(p1), text])
    return parsed, spec_out


def _parse_relate_callouts(
    callouts: Sequence[tuple[Any, float, str]] | None,
    *,
    log_x: bool,
    log_y: bool,
) -> tuple[list[tuple[float, float, str]], list[list[Any]]]:
    """Validate ``relate(callouts=[(x, y, note), ...])`` (max 4)."""
    from collections.abc import Mapping as _Mapping

    from .core import _to_float

    if callouts is None:
        return [], []
    if isinstance(callouts, (str, bytes, _Mapping)) or not isinstance(callouts, Sequence):
        raise ExplainError(
            f"relate(callouts) must be a list of (x, y, note) tuples, got {type(callouts).__name__}.",
            fix_hint='e.g. callouts=[(12.0, 94.5, "Pareto knee")].',
        )
    if len(callouts) > _MAX_RELATE_CALLOUTS:
        raise ExplainError(
            f"relate(callouts) got {len(callouts)} callouts; at most {_MAX_RELATE_CALLOUTS} stay legible.",
            fix_hint=f"Keep at most {_MAX_RELATE_CALLOUTS} callouts highlighting key points.",
        )
    parsed: list[tuple[float, float, str]] = []
    spec_out: list[list[Any]] = []
    for idx, item in enumerate(callouts):
        if isinstance(item, (str, bytes, _Mapping)) or not isinstance(item, Sequence) or len(item) != 3:
            raise ExplainError(
                f"relate(callouts[{idx}]) must be an (x, y, note) 3-tuple, got {item!r}.",
                fix_hint='Pass (x, y, "short note") for each callout.',
            )
        raw_x, raw_y, note = item
        px = _to_float(raw_x, f"relate(callouts[{idx}]) x")
        py = _to_float(raw_y, f"relate(callouts[{idx}]) y")
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ExplainError(
                f"relate(callouts[{idx}]) coordinates ({raw_x!r}, {raw_y!r}) must be finite numbers.",
                fix_hint="Pass finite numeric (x, y) coordinates.",
            )
        if log_x and px <= 0:
            raise ExplainError(
                f"relate(callouts[{idx}]) x must be positive on a log_x axis.",
                fix_hint="Use positive x values when log_x=True.",
            )
        if log_y and py <= 0:
            raise ExplainError(
                f"relate(callouts[{idx}]) y must be positive on a log_y axis.",
                fix_hint="Use positive y values when log_y=True.",
            )
        text = str(note).strip()
        if not text:
            raise ExplainError(
                f"relate(callouts[{idx}]) has an empty note.",
                fix_hint='Pass a short descriptive note, e.g. (12.0, 94.5, "best trade-off").',
            )
        parsed.append((px, py, text))
        spec_out.append([float(px), float(py), text])
    return parsed, spec_out


def _relate_text_boxes(ctx: _Ctx, exclude: Any = None) -> list[Bbox]:
    from matplotlib.text import Text

    renderer = ctx.fig.canvas.get_renderer()
    return [
        t.get_window_extent(renderer)
        for t in ctx.fig.findobj(Text)
        if t is not exclude and t.get_visible() and t.get_text().strip() and t.get_alpha() != 0
    ]


def _relate_line_paths(ax: Axes) -> list[Any]:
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


def _relate_pad_bbox(bb: Bbox, pad: float = 1.5) -> Bbox:
    return Bbox.from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)


def _place_relate_regions(
    ctx: _Ctx,
    ax: Axes,
    regions: Sequence[tuple[float, float, str]],
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    log_x: bool = False,
) -> None:
    """Place muted top labels centered inside shaded regions on relate(), avoiding lines, text & dots."""
    sz = ctx.sizes
    theme = ctx.theme
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    fig_box = ctx.fig.bbox
    paths = _relate_line_paths(ax)
    taken = _relate_text_boxes(ctx)
    pts_disp = ax.transData.transform(np.column_stack([xs, ys]))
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
        best_score = (999, 999, 999, 999, 999)
        for cx, yfrac, ha, va, dx, dy, inside_pref in cands:
            note.xy = (cx, yfrac)
            note.set_ha(ha)
            note.set_va(va)
            note.set_position((dx, dy))
            bb = note.get_window_extent(renderer)
            pbb = _relate_pad_bbox(bb, 1.5)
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
            n_dots = int(
                np.sum(
                    (pts_disp[:, 0] >= bb.x0 - 3)
                    & (pts_disp[:, 0] <= bb.x1 + 3)
                    & (pts_disp[:, 1] >= bb.y0 - 3)
                    & (pts_disp[:, 1] <= bb.y1 + 3)
                )
            )
            score = (out_fig, n_line, n_text, out_frame if inside_pref else out_frame + 1, n_dots)
            if score < best_score:
                best_score = score
                best = (cx, yfrac, ha, va, dx, dy, inside_pref)
            if score == (0, 0, 0, 0, 0):
                break
        note.xy = (best[0], best[1])
        note.set_ha(best[2])
        note.set_va(best[3])
        note.set_position((best[4], best[5]))
        taken.append(note.get_window_extent(renderer))


def _relate_arrow_segment(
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


def _relate_two_line_wrap(text: str) -> str | None:
    words = text.split()
    if len(words) < 2 or "\n" in text:
        return None
    best_i = min(
        range(1, len(words)),
        key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))),
    )
    return " ".join(words[:best_i]) + "\n" + " ".join(words[best_i:])


def _place_relate_callouts(
    ctx: _Ctx,
    ax: Axes,
    callouts: Sequence[tuple[float, float, str]],
    xs: np.ndarray,
    ys: np.ndarray,
) -> None:
    """Place direct callout annotations with leader arrows on relate(), avoiding lines, text, and arrow crossings."""
    sz = ctx.sizes
    theme = ctx.theme
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    fig_box = ctx.fig.bbox
    paths = _relate_line_paths(ax)
    taken = _relate_text_boxes(ctx)
    pts_disp = ax.transData.transform(np.column_stack([xs, ys]))
    k = ctx.pt_per_px
    arrow_kw = {
        "arrowstyle": "-|>,head_length=0.35,head_width=0.2",
        "color": theme.muted,
        "linewidth": 0.75 * sz.scale,
        "shrinkA": 2.0,
        "shrinkB": 3.5,
    }
    base_offsets = [
        (12.0, 14.0, "left", "bottom"),
        (-12.0, 14.0, "right", "bottom"),
        (12.0, -14.0, "left", "top"),
        (-12.0, -14.0, "right", "top"),
        (0.0, 18.0, "center", "bottom"),
        (0.0, -18.0, "center", "top"),
        (18.0, 0.0, "left", "center"),
        (-18.0, 0.0, "right", "center"),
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
        (0.0, 42.0, "center", "bottom"),
        (0.0, -42.0, "center", "top"),
        (32.0, 34.0, "left", "bottom"),
        (-32.0, 34.0, "right", "bottom"),
        (32.0, -34.0, "left", "top"),
        (-32.0, -34.0, "right", "top"),
        (44.0, 0.0, "left", "center"),
        (-44.0, 0.0, "right", "center"),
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
        wrapped = _relate_two_line_wrap(text)
        if wrapped is not None:
            text_variants.append(wrapped)

        best_variant = text
        best = ordered[0]
        best_score: tuple[int, int, int, int, int, int, int, int, float] = (
            999,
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
                pbb = _relate_pad_bbox(bb, 1.5)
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
                _, _, seg_path = _relate_arrow_segment(ax_px, ay_px, bb)
                if seg_path is not None:
                    n_arrow_text = sum(
                        1
                        for tb in taken
                        if seg_path.intersects_bbox(_relate_pad_bbox(tb, 1.0), filled=True)
                    )
                    n_arrow_line = sum(1 for p in paths if seg_path.intersects_path(p, filled=False))
                else:
                    n_arrow_text = 0
                    n_arrow_line = 0
                n_dots = int(
                    np.sum(
                        (pts_disp[:, 0] >= bb.x0 - 2)
                        & (pts_disp[:, 0] <= bb.x1 + 2)
                        & (pts_disp[:, 1] >= bb.y0 - 2)
                        & (pts_disp[:, 1] <= bb.y1 + 2)
                    )
                )
                score = (
                    out_fig,
                    n_line,
                    n_text,
                    n_arrow_text,
                    n_arrow_line,
                    out_frame,
                    n_dots,
                    v_idx,
                    math.hypot(dx, dy),
                )
                if score < best_score:
                    best_score = score
                    best = (dx, dy, ha, va)
                    best_variant = variant
                if score[:7] == (0, 0, 0, 0, 0, 0, 0):
                    break
            if best_score[:7] == (0, 0, 0, 0, 0, 0, 0):
                break
        note.set_text(_plain(best_variant, theme))
        note.set_position((best[0], best[1]))
        note.set_ha(best[2])
        note.set_va(best[3])
        final_bb = note.get_window_extent(renderer)
        start_px, start_py, _ = _relate_arrow_segment(ax_px, ay_px, final_bb)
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


def _facet_panel(
    *,
    spec: dict[str, Any],
    title: str | None,
    y_label: str,
    y_unit: str | None,
    x_label: str,
    xs: np.ndarray,
    ys: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    group_names: list[str],
    group_masks: dict[str, np.ndarray],
    group_fits: dict[str, tuple[float, float, float]],
    hl_groups: list[str],
    fit: bool,
    log_x: bool,
    log_y: bool,
    ref: tuple[float, str] | None,
    facts: list[str],
    issues: list[dict[str, Any]],
    point_names: list[str] | None,
    style_axes: Callable[[Axes, Any, Any], None],
) -> Panel:
    """``relate(facet=True)``: one small scatter per group on shared x and y axes, every
    other group's points in grey behind it, a fitted line per facet with ``fit=True``."""
    colored = len(group_names) <= MAX_COLORED_SERIES
    finite_r = {g: group_fits[g][0] for g in group_names if math.isfinite(group_fits[g][0])}
    cross: str | None = None
    if len(finite_r) >= 2:
        hi_g = max(finite_r, key=lambda g: finite_r[g])
        lo_g = min(finite_r, key=lambda g: finite_r[g])
        cross = (
            f"r ranges from {_r_text(finite_r[lo_g])} ({lo_g}) to {_r_text(finite_r[hi_g])} "
            f"({hi_g}) across {len(group_names)} groups"
        )
        if fit:
            slopes = {g: group_fits[g][1] for g in group_names if math.isfinite(group_fits[g][1])}
            up = [g for g, m in slopes.items() if m > 0]
            down = [g for g, m in slopes.items() if m < 0]
            if up and down:
                cross += (
                    f"; the fitted slope is positive in {', '.join(up)} and negative in "
                    f"{', '.join(down)}"
                )
            elif slopes:
                cross += f"; the fitted slope is {'positive' if up else 'negative'} in every group"
    facts = ([cross] if cross else []) + facts
    alt_facts = facts[: min(len(group_names) + 1, 6)]

    def _shape(cell_w_mm: float) -> tuple[int, int]:
        return _facet_shape(len(group_names), cell_w_mm, min_mm=34.0, balance=True)

    def _height(w: float, _m: Any, sizes: Any, _t: Any) -> float:
        nrows = _shape(w)[0]
        return nrows * (26.0 if sizes.compact else 30.0) + (nrows - 1) * 4.5 + 5.0

    def _min_height(w: float, _m: Any, _s: Any, _t: Any) -> float:
        nrows = _shape(w)[0]
        return nrows * 24.0 + (nrows - 1) * 4.5 + 5.0

    def _frames(ctx: _Ctx, ax: Axes, rect: Bbox) -> list[tuple[Axes, Bbox]]:
        sz = ctx.sizes
        theme = ctx.theme
        effects = ctx.line_effects()
        _nr, ncols = _shape(ctx.cell_width_mm)
        grid = _FacetGrid(ctx, ax, rect, len(group_names), ncols, share="xy", rows=True)
        hl_index = {g: i for i, g in enumerate(hl_groups)}
        colors: dict[str, str] = {}
        for i, g in enumerate(group_names):
            if hl_groups:
                fallback = theme.accent_colors[hl_index[g]] if g in hl_index else ctx.default_color
                colors[g] = ctx.colors.get(g, fallback) if g in hl_index else theme.axis
            elif colored:
                colors[g] = ctx.colors.get(g, theme.series_colors[i])
            else:
                colors[g] = ctx.colors.get(g, ctx.default_color)
        size = (3.4 * sz.scale) ** 2
        labelled = False
        for idx, g in enumerate(group_names):
            child, _sub = grid.cell(idx)
            style_axes(child, sz, theme)
            mask = group_masks[g]
            child.scatter(xs[~mask], ys[~mask], s=size, color=theme.context_fill, alpha=0.8,
                          linewidth=0, zorder=1)
            focus = not hl_groups or g in hl_index
            dots = child.scatter(xs[mask], ys[mask], s=size, color=colors[g], alpha=0.9,
                                 edgecolor=theme.background, linewidth=0.4, zorder=3)
            idx_g = np.flatnonzero(mask)
            tag_points(ctx, dots, xs[idx_g], ys[idx_g], [
                {"name": point_names[i] if point_names else g, "x": xs[i], "value": ys[i],
                 "unit": y_unit}
                for i in idx_g
            ])
            g_r, g_m, g_b = group_fits[g]
            if fit and math.isfinite(g_m):
                gx = np.linspace(fx[mask].min(), fx[mask].max(), 50)
                gy = g_m * gx + g_b
                fit_kw: dict[str, Any] = {"color": theme.ink if not focus else colors[g],
                                          "linewidth": 1.0 * sz.scale, "zorder": 4, "label": "_fit"}
                if effects is not None:
                    fit_kw["path_effects"] = effects
                child.plot(10**gx if log_x else gx, 10**gy if log_y else gy, **fit_kw)
            if ref is not None:
                child.axhline(ref[0], color=theme.ink, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
            show_x = grid.last_in_column(idx)
            child.tick_params(axis="y", labelleft=(idx % ncols == 0))
            child.tick_params(axis="x", labelbottom=show_x)
            if show_x and not labelled:
                child.set_xlabel(_plain(x_label, theme), fontsize=sz.small, color=theme.muted,
                                 labelpad=3)
                labelled = True
            head = f"{g}  r = {_r_text(g_r)}" if math.isfinite(g_r) else g
            child.set_title(_plain(head, theme), loc="left", fontsize=sz.small,
                            fontweight="bold" if focus else "normal",
                            color=ctx.text_color(colors[g]) if (focus and (hl_groups or colored))
                            else theme.ink, pad=3.0)
        first = grid.frames[0][0]
        minus = theme.minus_sign
        for axis, is_log, vals in ((first.xaxis, log_x, xs), (first.yaxis, log_y, ys)):
            extra = [ref[0]] if (ref is not None and axis is first.yaxis) else []
            lo_v, hi_v = float(min([vals.min(), *extra])), float(max([vals.max(), *extra]))
            setter = first.set_xlim if axis is first.xaxis else first.set_ylim
            if is_log:
                pad = (hi_v / lo_v) ** 0.05 if hi_v > lo_v else 1.5
                setter(*_narrow_log_ticks(axis, lo_v / pad, hi_v * pad, minus, extend=False,
                                          data_hi=hi_v))
            else:
                span = (hi_v - lo_v) or abs(hi_v) or 1.0
                setter(lo_v - 0.05 * span, hi_v + 0.05 * span)
                axis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ctx.finishers.append(grid.equalize)
        return grid.frames

    notes = [nt for nt in (
        "grey: the other groups",
        "lines: least-squares fit per group" if fit else None,
        f"dashed: {ref[1] or 'reference'} {_sig_text(ref[0])}" if ref else None,
    ) if nt]
    return Panel(
        kind="relate",
        alt_facts=alt_facts,
        title=title,
        label=y_label,
        unit=y_unit,
        spec=spec,
        facts=facts,
        describe=f"Small-multiple scatter plots of {y_label} against {x_label}, one per group for "
        f"{len(group_names)} groups on shared axes, {xs.size} points",
        issues=issues,
        _height_mm=_height,
        _min_height_mm=_min_height,
        _draw=lambda _ctx, _ax: None,
        _frames=_frames,
        measure_note="; ".join(notes),
        color_items=tuple(group_names),
        color_focus=tuple(hl_groups or (group_names if colored else [])),
        color_mode="highlight" if hl_groups else ("series" if colored else "uniform"),
        uses_default=not hl_groups and not colored,
    )
