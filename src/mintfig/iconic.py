"""Signature forms: panels a reader can recognise by silhouette (``mint.iconic``).

Each form keeps one bold, data-carrying shape and drops everything else, so it holds up
as the hero of a :func:`mintfig.poster` and still reads inside :func:`mintfig.explain`:

- :func:`stripes`: rows of colour that change as a value climbs (progress, heat, status).
- :func:`starfield`: hundreds to tens of thousands of points, with the record-setters lit.
- :func:`strata`: successive best-possible frontiers, stacked like tide lines.
- :func:`relay`: who held the lead, when, and at what level.
- :func:`coil`: a yearly cycle wound around the calendar, one turn a year.
- :func:`mechanism`: a hand-drawn diagram of a system, its parts drawn to scale.

All six return ordinary :class:`~mintfig.Panel` objects. They compute ``facts``, take part
in the claim check, round-trip through JSON specs as ``iconic.<name>`` kinds, and take
their colours from the active theme. ``x`` values may be numbers or ISO dates; dates are
drawn as decimal years.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from statistics import median
from typing import Any

import numpy as np
from matplotlib import patheffects as path_effects
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Polygon
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from ._explain.core import (
    PT_TO_MM,
    ExplainError,
    Panel,
    _bare_axes,
    _base_spec,
    _Ctx,
    _formatter,
    _guarded,
    _jsonable,
    _plain,
    _tick_label,
    _with_unit,
)
from ._explain.marks import tag, tag_points
from .style import hand_text
from .themes import Theme, relative_luminance

__all__ = ["RAMPS", "coil", "mechanism", "relay", "starfield", "strata", "stripes"]

#: Named colour ramps, low to high. ``ember``, ``aurora`` and ``tide`` are monotone in
#: luminance, so order survives greyscale printing and colour-blind viewing (``ember`` and
#: ``aurora`` suit dark themes). ``diverge`` runs both ways from a pale midpoint. ``stellar``
#: imitates star colours and is only for a quantity an axis already shows.
RAMPS: dict[str, tuple[str, ...]] = {
    "ember": ("#1A2140", "#3A2C66", "#742F7D", "#B83F71", "#EB6B4F", "#FBAA48", "#FFEBB0"),
    "aurora": ("#111C35", "#173F63", "#17708A", "#22A393", "#6FD39A", "#D8F5B4"),
    "tide": ("#E3EDF0", "#B4D3DC", "#74AFC2", "#33819F", "#155A80", "#0C3558"),
    "diverge": (
        "#08306B", "#1C64AB", "#4F9BCB", "#A3CBE3", "#F5F1EA", "#F9B49A", "#EE6A4C", "#C2222A", "#67000D",
    ),
    #: Approximate star colours, cool red dwarfs to hot blue-white stars.
    "stellar": ("#C8462C", "#F07F45", "#FFB56B", "#FFE0AE", "#F6F3FF", "#CFDDFF", "#A9C4FF"),
}

_SUPER = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _bad(message: str, hint: str, rule: str = "iconic_spec") -> ExplainError:
    return ExplainError(message, fix_hint=hint, rule=rule)


def _x(value: Any) -> float:
    """A position: numbers as they are, ISO dates as decimal years."""
    if hasattr(value, "isoformat"):
        value = value.isoformat()[:10]
    if isinstance(value, str) and _ISO_DATE.match(value):
        day = date.fromisoformat(value[:10])
        start = date(day.year, 1, 1)
        return day.year + (day - start).days / (date(day.year + 1, 1, 1) - start).days
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise _bad(f"{value!r} is not a number or an ISO date.", 'Use numbers or "YYYY-MM-DD".') from exc
    if not math.isfinite(out):
        raise _bad(f"{value!r} is not finite.", "Drop missing positions before plotting.")
    return out


def _is_date(value: Any) -> bool:
    return hasattr(value, "isoformat") or (isinstance(value, str) and bool(_ISO_DATE.match(value)))


def _are_years(xs: Sequence[float]) -> bool:
    """Whole numbers that all read as calendar years: print 1900, never 1,900."""
    return all(float(v).is_integer() and 1000 <= v <= 2999 for v in xs)


def _is_dark(theme: Theme) -> bool:
    return relative_luminance(theme.background) < 0.2


def _cmap(ramp: str | Sequence[str] | None, theme: Theme, *, diverging: bool = False) -> Any:
    if ramp is None:
        stops: Sequence[str] = (
            (*theme.div_low, theme.div_mid, *theme.div_high) if diverging else theme.seq_stops
        )
    elif isinstance(ramp, str):
        stops = RAMPS[ramp]
    else:
        stops = tuple(ramp)
    return LinearSegmentedColormap.from_list("mintfig_iconic", list(stops), N=512)


def _check_ramp(ramp: Any) -> None:
    if ramp is None or (isinstance(ramp, str) and ramp in RAMPS):
        return
    if not isinstance(ramp, str) and isinstance(ramp, Sequence) and len(ramp) >= 2:
        return
    raise _bad(f"Unknown ramp {ramp!r}.", f"Use one of {', '.join(RAMPS)}, or a list of hex colours.")


def _log_text(value: float) -> str:
    exp = round(math.log10(value))
    return f"{value:g}" if -3 <= exp <= 3 else "10" + str(exp).translate(_SUPER)


def _style_axis(ctx: _Ctx, ax: Axes, which: str, *, log: bool, grid: bool, dates: bool) -> None:
    """Quiet ticks: a few round values, no box, optional hairline grid."""
    sz, theme = ctx.sizes, ctx.theme
    axis = getattr(ax, f"{which}axis")
    lo, hi = sorted(getattr(ax, f"get_{which}lim")())
    if log:
        first, last = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
        step = max(1, math.ceil((last - first) / 6))
        axis.set_major_locator(FixedLocator([10.0**e for e in range(first, last + 1, step)]))
        axis.set_major_formatter(FuncFormatter(lambda v, _p: _log_text(v)))
    else:
        axis.set_major_locator(MaxNLocator(nbins=7 if which == "x" else 5, integer=dates, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(
            FuncFormatter(
                (lambda v, _p: f"{v:.0f}") if dates
                else (lambda v, _p: _tick_label(v, theme.minus_sign, axis))
            )
        )
    axis.set_minor_locator(NullLocator())
    ax.tick_params(axis=which, length=0, labelsize=sz.small, labelcolor=theme.muted, pad=5)
    if grid:
        ax.grid(axis=which, color=theme.grid, linewidth=max(theme.grid_lw, 0.35), linestyle="-")
        ax.set_axisbelow(True)


def _axis_titles(ctx: _Ctx, ax: Axes, x_label: str | None) -> None:
    if x_label:
        ax.set_xlabel(_plain(x_label, ctx.theme), fontsize=ctx.sizes.small, color=ctx.theme.muted, labelpad=5)


def _place_labels(
    ctx: _Ctx,
    ax: Axes,
    items: Sequence[tuple[float, float, str, str]],
    obstacles: np.ndarray,
    *,
    weight: str = "bold",
) -> None:
    """Label points inside the axes, away from each other and from ``obstacles`` (data xy).

    Every label tries positions around its point at growing distances and takes the
    cheapest: overlapping another label is forbidden, covering data costs, distance costs
    a little. A hairline leader joins a label that had to move away.
    """
    if not items:
        return
    renderer = ctx.fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    px = 1.0 / ctx.pt_per_px  # pixels per point
    to_px = ax.transData.transform
    crowd = to_px(obstacles) if len(obstacles) else np.empty((0, 2))
    own = to_px(np.array([(x, y) for x, y, _, _ in items], dtype=float))
    placed: list[tuple[float, float, float, float]] = []
    size = ctx.sizes.small
    angles = [math.radians(a) for a in (90, 135, 45, 180, 0, 112, 68, 157, 23, 270, 225, 315)]
    # The most crowded labels choose first: they have the fewest free positions.
    order = sorted(range(len(items)), key=lambda i: -int((np.hypot(*(crowd - own[i]).T) < 40 * px).sum()))
    for i in order:
        _, _, text, colour = items[i]
        lines = text.split("\n")
        w = max(ctx.measure.width_pt(t, size, weight) for t in lines) * px + 2 * px
        h = size * 1.18 * len(lines) * px + 1 * px
        best: tuple[float, tuple[float, float, float, float], float] | None = None
        for dist in (7.0, 13.0, 21.0, 31.0, 43.0, 57.0):
            for angle in angles:
                ux, uy = math.cos(angle), math.sin(angle)
                cx = own[i][0] + ux * (dist * px + w / 2 * abs(ux) ** 0.5)
                cy = own[i][1] + uy * (dist * px + h / 2)
                box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if box[0] < frame.x0 or box[2] > frame.x1 or box[1] < frame.y0 or box[3] > frame.y1:
                    continue
                pad = 2.0 * px
                if any(
                    box[0] - pad < q[2] and q[0] < box[2] + pad and box[1] - pad < q[3] and q[1] < box[3] + pad
                    for q in placed
                ):
                    continue
                if any(
                    box[0] - pad < p[0] < box[2] + pad and box[1] - pad < p[1] < box[3] + pad
                    for p in own
                ):
                    continue
                hits = int(
                    (
                        (crowd[:, 0] > box[0] - pad) & (crowd[:, 0] < box[2] + pad)
                        & (crowd[:, 1] > box[1] - pad) & (crowd[:, 1] < box[3] + pad)
                    ).sum()
                )
                cost = 3.0 * hits + 0.12 * dist
                if dist > 10.0 and len(crowd):  # a leader must not run along the data either
                    tip = (min(max(own[i][0], box[0]), box[2]), min(max(own[i][1], box[1]), box[3]))
                    way = own[i] + np.linspace(0.25, 1.0, 12)[:, None] * (np.array(tip) - own[i])
                    gaps = np.hypot(crowd[:, None, 0] - way[:, 0], crowd[:, None, 1] - way[:, 1]).min(axis=0)
                    cost += 1.5 * int((gaps < 2.5 * px).sum())
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, box, dist)
        if best is None:
            ctx.issues.append(
                {
                    "rule": "label_not_placed", "severity": "warning",
                    "message": f"No free place for the label {text!r}.",
                    "fix_hint": "Name fewer points in label_points=, or use a larger poster aspect.",
                }
            )
            continue
        _, box, dist = best
        placed.append(box)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        inv = ax.transData.inverted().transform
        if dist > 10.0:
            edge = (min(max(own[i][0], box[0]), box[2]), min(max(own[i][1], box[1]), box[3]))
            vec = np.array(edge) - own[i]
            norm = float(np.hypot(*vec)) or 1.0
            start = own[i] + vec / norm * 3.4 * px
            (x0, y0), (x1, y1) = inv(start), inv(edge)
            ax.plot([x0, x1], [y0, y1], color=ctx.theme.muted, linewidth=0.6, zorder=8, solid_capstyle="round")
        tx, ty = inv((cx, cy))
        ax.text(
            tx, ty, _plain(text, ctx.theme), ha="center", va="center", fontsize=size,
            fontweight=weight, color=ctx.text_color(colour), linespacing=1.12, zorder=9,
        )


def _hand(theme: Theme) -> dict[str, Any]:
    """Text options for a note inside a panel: the theme's handwriting, if it has one."""
    return hand_text(theme)


def _keep(**options: Any) -> dict[str, Any]:
    """Spec entries that differ from "not given"."""
    return {k: _jsonable(v) for k, v in options.items() if v is not None and v is not False}


# --------------------------------------------------------------------------- #
# stripes
# --------------------------------------------------------------------------- #


def _censored_median(spans: Sequence[tuple[float, bool]]) -> float | None:
    """Kaplan-Meier median of ``(duration, finished)``; None if under half ever finish.

    Rows still below the threshold are unfinished, not missing: dropping them would make
    recent groups look faster than they are.
    """
    alive = 1.0
    for t in sorted({d for d, done in spans if done}):
        at_risk = sum(1 for d, _ in spans if d >= t)
        alive *= 1.0 - sum(1 for d, done in spans if done and d == t) / at_risk
        if alive <= 0.5 + 1e-12:
            return t
    return None


@_guarded("iconic.stripes")
def stripes(
    rows: Mapping[str, Sequence[Sequence[Any]]],
    *,
    start: Mapping[str, Any] | None = None,
    end: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = None,
    ramp: str | Sequence[str] | None = None,
    threshold: float | None = None,
    threshold_label: str | None = None,
    cohorts: Mapping[str, Sequence[str]] | None = None,
    span_unit: str = "years",
    aside: Mapping[str, str] | None = None,
    aside_label: str | None = None,
    key: Sequence[str] | None = None,
    gap: float = 0.18,
    label_at: str = "axis",
    x_label: str | None = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    fmt: str | None = None,
) -> Panel:
    """Rows of colour that change as a value climbs: progress, heat, status over time.

    ``rows`` is ``{name: [[x, value], ...]}``; each value holds until the next ``x`` and
    ``None`` leaves a gap. ``start`` opens a row before its first value (drawn as an empty
    track) and ``end`` closes it (one value, or one per row). ``center=`` switches to a
    diverging ramp. ``threshold=`` marks the first time each row reaches a level and
    ``cohorts={"2019-2022": [names], ...}`` reports the median time each group took,
    counting rows that have not reached it. ``label_at="start"`` rides each name on the
    head of its row. ``gap=0`` weaves rows into one continuous heat cloth.
    """
    _check_ramp(ramp)
    if not isinstance(rows, Mapping) or not rows:
        raise _bad("stripes() needs {name: [[x, value], ...]}.", 'e.g. {"MMLU": [["2021-08-05", 0.02], ...]}.')
    if len(rows) > 60:
        raise _bad(f"stripes() takes at most 60 rows (got {len(rows)}).", "Keep the rows the claim needs.")
    if label_at not in {"axis", "start"}:
        raise _bad(f"label_at={label_at!r} is not supported.", 'Use label_at="axis" or "start".')
    names = [str(n) for n in rows]
    tracks: dict[str, list[tuple[float, float | None]]] = {}
    dates = False
    for name, points in rows.items():
        dates = dates or any(_is_date(p[0]) for p in points)
        track = sorted(((_x(p[0]), None if p[1] is None else float(p[1])) for p in points), key=lambda p: p[0])
        if not any(v is not None and math.isfinite(v) for _, v in track):
            raise _bad(f"stripes() row {name!r} has no values.", "Drop empty rows.")
        tracks[str(name)] = [(x, v if v is not None and math.isfinite(v) else None) for x, v in track]

    dates = dates or _are_years([x for t in tracks.values() for x, _ in t])
    last_x = max(t[-1][0] for t in tracks.values())
    ends: dict[str, float] = {}
    for name, track in tracks.items():
        given = end.get(name) if isinstance(end, Mapping) else end
        xs = [x for x, _ in track]
        step = min((b - a for a, b in itertools.pairwise(xs) if b > a), default=0.0)
        ends[name] = _x(given) if given is not None else (max(last_x, xs[-1] + step) if step >= 1 or not dates else last_x)
        ends[name] = max(ends[name], xs[-1])
    starts = {n: min(tracks[n][0][0], _x(start[n]) if start and n in start else math.inf) for n in names}
    opened = {n: _x(start[n]) if start and n in start else tracks[n][0][0] for n in names}

    values = [v for t in tracks.values() for _, v in t if v is not None]
    lo = min(values) if vmin is None else float(vmin)
    hi = max(values) if vmax is None else float(vmax)
    if center is not None and vmin is None and vmax is None:
        reach = max(abs(hi - center), abs(center - lo))
        lo, hi = center - reach, center + reach
    text = _formatter(values, fmt, unit=unit)

    # --- facts -------------------------------------------------------------- #
    facts: list[str] = []
    quantities: list[dict[str, Any]] = []
    crossed: dict[str, float] = {}
    readout: list[tuple[str, str]] = []  # (big number, what it is) per cohort
    top_name, top_x, top_v = max(
        ((n, x, v) for n, t in tracks.items() for x, v in t if v is not None), key=lambda r: r[2]
    )
    if threshold is not None:
        what = threshold_label or f"reach {_with_unit(text(threshold), unit)}"
        for name, track in tracks.items():
            hit = next((x for x, v in track if v is not None and v >= threshold), None)
            if hit is not None:
                crossed[name] = hit
        facts.append(f"{len(crossed)} of {len(names)} rows {what}")
        quantities += [
            {"name": "threshold", "aliases": ["reach", "reached", "pass", "passed"], "value": float(threshold), "unit": unit, "provenance": "supplied"},
            {"name": "rows past the threshold", "aliases": ["rows", "now", "of them"], "value": len(crossed), "provenance": "computed"},
        ]
        for cohort, members in (cohorts or {}).items():
            unknown = [m for m in members if m not in tracks]
            if unknown:
                raise _bad(f"cohort {cohort!r} names unknown rows: {', '.join(unknown)}.", "Use names from rows.")
            spans = [
                (max(0.0, crossed.get(m, ends[m]) - opened[m]), m in crossed) for m in members
            ]
            mid = _censored_median(spans)
            done = sum(ok for _, ok in spans)
            tail = f"{done} of {len(spans)} rows did"
            big = f"{mid:.1f} {span_unit}" if mid is not None else "Under half"
            readout.append((big, f"{cohort}: {done} of {len(spans)} {what}"))
            if mid is None:
                facts.append(f"{cohort}: under half {what} ({tail})")
            else:
                facts.append(f"{cohort}: median {mid:.1f} {span_unit} to {what} ({tail})")
                quantities.append(
                    {"name": "median", "aliases": ["half"], "item": str(cohort), "value": round(mid, 4),
                     "unit": span_unit, "provenance": "computed"}
                )
    at = f"{math.floor(top_x)}" if dates else f"{top_x:g}"
    facts.append(f"highest: {top_name} {_with_unit(text(top_v), unit)} at {at}")
    quantities.append(
        {"name": "highest", "aliases": ["hottest", "record", "peak", "largest", "most"], "value": top_v, "unit": unit,
         "provenance": "computed"}
    )
    if dates:  # "the highest since 1880": the year the rows open is checkable too
        quantities.append(
            {"name": "since", "aliases": ["highest", "hottest", "record"], "value": math.floor(min(starts.values())),
             "provenance": "computed"}
        )

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        sz, theme = ctx.sizes, ctx.theme
        cmap, norm = _cmap(ramp, theme, diverging=center is not None), Normalize(lo, hi)
        _bare_axes(ax)
        x0, x1 = min(starts.values()), max(ends.values())
        span = (x1 - x0) or 1.0
        plot_pt = ctx.cell_width_mm / PT_TO_MM
        left_pt = 0.0
        if label_at == "start":
            left_pt = max(
                0.0,
                max(
                    ctx.measure.width_pt(n, sz.small) + 7.0 - (starts[n] - x0) / span * plot_pt * 0.8
                    for n in names
                ),
            )
        right_pt = 0.0
        if aside:
            right_pt = 8.0 + max(ctx.measure.width_pt(str(v), sz.small, "bold") for v in aside.values())
        scale = span / max(plot_pt - left_pt - right_pt, 40.0)
        ax.set_xlim(x0 - left_pt * scale, x1 + right_pt * scale)
        ax.set_ylim(len(names) - 0.5 + 0.12, -0.5 - (0.12 if gap else 0.0))
        half = (1.0 - gap) / 2.0

        polys, shades = [], []
        track_shade = _mix(theme.background, theme.ink, 0.075 if _is_dark(theme) else 0.05)
        for i, name in enumerate(names):
            if starts[name] < tracks[name][0][0]:
                polys.append(_rect(starts[name], tracks[name][0][0], i, half))
                shades.append(track_shade)
            steps = [*tracks[name], (ends[name], None)]
            for (a, v), (b, _) in itertools.pairwise(steps):
                if v is not None and b > a:
                    polys.append(_rect(a, b, i, half))
                    shades.append(cmap(norm(v)))
        cloth = PolyCollection(polys, facecolors=shades, edgecolors=shades if gap == 0 else "none",
                               linewidths=0.25 if gap == 0 else 0.0, zorder=2)
        ax.add_collection(cloth, autolim=False)
        tag_points(
            ctx, cloth, [ends[n] for n in names], list(range(len(names))),
            [{"name": n, "value": tracks[n][-1][1], "unit": unit} for n in names],
        )
        for name, hit in crossed.items():
            if hit >= starts[name]:
                i = names.index(name)
                ax.plot([hit, hit], [i - half, i + half], color=theme.ink, linewidth=1.5,
                        solid_capstyle="butt", zorder=4)

        if label_at == "start":
            for i, name in enumerate(names):
                ax.annotate(_plain(name, theme), (starts[name], i), xytext=(-4.5, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=sz.small, color=theme.ink, annotation_clip=False)
            ax.set_yticks([])
        else:
            ax.set_yticks(range(len(names)), [_plain(n, theme) for n in names])
            ax.tick_params(axis="y", length=0, labelsize=sz.small, labelcolor=theme.ink, pad=5)
        for name, note in (aside or {}).items():
            if name in names:
                ax.annotate(
                    _plain(str(note), theme), (x1, names.index(name)), xytext=(right_pt, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=sz.small,
                    fontweight="bold" if name in crossed else "normal",
                    color=theme.ink if name in crossed else theme.muted, annotation_clip=False,
                )
        _style_axis(ctx, ax, "x", log=False, grid=False, dates=dates)
        ax.set_xticks([t for t in ax.get_xticks() if x0 - 1e-9 <= t <= x1 + 1e-9])
        _axis_titles(ctx, ax, x_label)
        if readout and label_at == "start":
            # Rows that start late leave the lower-left corner free: the medians go there.
            big_pt, y_pt = sz.title * 1.75, 6.0
            for number, words in reversed(readout):
                ax.annotate(_plain(words, theme), (0, 0), xycoords="axes fraction", xytext=(0, y_pt),
                            textcoords="offset points", ha="left", va="bottom", fontsize=sz.small, color=theme.muted)
                y_pt += sz.small * 1.35
                ax.annotate(_plain(number, theme), (0, 0), xycoords="axes fraction", xytext=(-0.6, y_pt),
                            textcoords="offset points", ha="left", va="bottom", fontsize=big_pt, fontweight="bold",
                            color=cmap(0.82) if _is_dark(theme) else theme.ink)
                y_pt += big_pt * 1.55
            ax.annotate(_plain("Median time, by year published", theme) if dates else _plain("Median", theme), (0, 0),
                        xycoords="axes fraction", xytext=(0, y_pt), textcoords="offset points", ha="left", va="bottom",
                        fontsize=sz.small, fontweight="bold", color=theme.ink)
        # Header line: the colour key on the left of the row block, the aside title on the right.
        if aside and aside_label:
            ax.annotate(_plain(aside_label, theme), (x1, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(right_pt, 5), textcoords="offset points", ha="right", va="bottom",
                        fontsize=sz.small, color=theme.muted, annotation_clip=False)
        if key:
            _colour_key(ctx, ax, cmap, key)
        return lambda: None

    describe = f"Stripes for {len(names)} rows" + (f" ({label})" if label else "")
    return Panel(
        kind="iconic.stripes", title=title, label=label, unit=unit,
        spec=_base_spec(
            title, label, unit, rows={n: _jsonable(p) for n, p in rows.items()},
            **_keep(start=start, end=end, vmin=vmin, vmax=vmax, center=center, ramp=ramp, threshold=threshold,
                    threshold_label=threshold_label, cohorts=cohorts, aside=aside, aside_label=aside_label,
                    key=key, x_label=x_label, fmt=fmt),
            gap=gap, label_at=label_at, span_unit=span_unit,
        ),
        facts=facts, describe=describe, alt_facts=facts, quantities=quantities, stretch=True,
        _height_mm=lambda _w, _m, s, _t: max(40.0, len(names) * s.small * 1.28 * PT_TO_MM + 14.0),
        _draw=_draw,
    )


def _rect(a: float, b: float, row: float, half: float) -> list[tuple[float, float]]:
    return [(a, row - half), (b, row - half), (b, row + half), (a, row + half)]


def _mix(a: str, b: str, t: float) -> tuple[float, float, float]:
    return tuple((1 - t) * p + t * q for p, q in zip(to_rgb(a), to_rgb(b), strict=True))  # type: ignore[return-value]


def _colour_key(ctx: _Ctx, ax: Axes, cmap: Any, words: Sequence[str]) -> None:
    """``low [ramp] high`` above the panel's top-left corner."""
    sz, theme = ctx.sizes, ctx.theme
    low, high = _plain(str(words[0]), theme), _plain(str(words[-1]), theme)
    cell_pt = ctx.cell_width_mm / PT_TO_MM
    x = ctx.measure.width_pt(low, sz.small) + 6.0
    bar_pt = min(96.0, 0.24 * cell_pt)
    kw: dict[str, Any] = {"xycoords": "axes fraction", "textcoords": "offset points", "va": "bottom",
                              "fontsize": sz.small, "color": theme.muted, "annotation_clip": False}
    ax.annotate(low, (0, 1), xytext=(0, 5), ha="left", **kw)
    ax.annotate(high, (0, 1), xytext=(x + bar_pt + 6.0, 5), ha="left", **kw)
    strip = np.asarray(cmap(np.linspace(0, 1, 256)))[None, :, :].repeat(12, axis=0)
    # OffsetImage zoom is in points per image pixel at 72 dpi.
    box = AnnotationBbox(
        OffsetImage(strip, zoom=bar_pt / 256.0, interpolation="bilinear"), (0, 1),
        xycoords="axes fraction", xybox=(x + bar_pt / 2, 5 + sz.small * 0.42), boxcoords="offset points",
        frameon=False, pad=0.0, annotation_clip=False,
    )
    ax.add_artist(box)


# --------------------------------------------------------------------------- #
# starfield
# --------------------------------------------------------------------------- #


def _records(xs: np.ndarray, ys: np.ndarray, how: str) -> list[int]:
    """Indices that beat every earlier point, in order of ``xs``."""
    best = -math.inf
    out: list[int] = []
    sign = 1.0 if how == "max" else -1.0
    for i in sorted(range(len(xs)), key=lambda j: (xs[j], -sign * ys[j])):
        if sign * ys[i] > best:
            best = sign * ys[i]
            out.append(i)
    return out


@_guarded("iconic.starfield")
def starfield(
    x: Sequence[Any],
    y: Sequence[Any],
    *,
    names: Sequence[str] | None = None,
    x_label: str | None = None,
    log_x: bool = False,
    log_y: bool = False,
    invert_y: bool = False,
    record: str | None = None,
    record_label: str | None = None,
    fit_from: Any = None,
    label_points: Sequence[str] | Mapping[str, str] | None = None,
    color_by: str | None = None,
    value: Sequence[Any] | None = None,
    value_name: str | None = None,
    value_unit: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    key: Sequence[str] | None = None,
    size_by: Sequence[Any] | None = None,
    equal: bool = False,
    frame: bool = True,
    ramp: str | Sequence[str] | None = None,
    captions: Sequence[Sequence[Any]] | None = None,
    size: float | None = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    fmt: str | None = None,
) -> Panel:
    """Hundreds to tens of thousands of points, with the record-setters lit.

    ``record="max"`` (or ``"min"``) finds the points that beat every earlier ``x``, joins
    them with a stepped trail and draws them in the accent colour; ``fit_from=`` adds a
    growth-per-unit-x fact fitted to the records from that ``x`` on (log ``y`` only).
    ``color_by="x"`` or ``"y"`` colours points along ``ramp`` instead; ``value=`` colours
    them by a third measure (``key=["shallow", "deep"]`` names the ends of the ramp) and
    ``size_by=`` makes point area grow with a fourth. ``equal=True`` gives both axes one
    scale and ``frame=False`` drops the ticks: together they draw a map. ``label_points``
    names points to label (or maps a name to shorter text); labels find free space
    themselves. ``captions=[[x, y, text], ...]`` names regions of the cloud.
    """
    _check_ramp(ramp)
    if record not in {None, "max", "min"}:
        raise _bad(f"record={record!r} is not supported.", 'Use record="max", "min" or None.')
    if color_by not in {None, "x", "y"}:
        raise _bad(f"color_by={color_by!r} is not supported.", 'Use color_by="x", "y" or None.')
    if len(x) != len(y) or len(x) < 3:
        raise _bad("starfield(x, y) needs two equally long lists of 3 or more points.", "Pair every x with a y.")
    if value is not None and (color_by or record):
        raise _bad("value= sets the colours, and so do color_by= and record=.", "Pass one of the three.")
    for option, given in (("value", value), ("size_by", size_by)):
        if given is not None and len(given) != len(x):
            raise _bad(f"starfield({option}=) must give one number per point.", f"Pass {len(x)} numbers.")
    if equal and (log_x or log_y):
        raise _bad("equal=True needs two linear axes.", "Drop log_x/log_y, or drop equal.")
    vs = None if value is None else np.array([float(v) for v in value])
    weights = None if size_by is None else np.array([float(v) for v in size_by])
    for option, arr in (("value", vs), ("size_by", weights)):
        if arr is not None and not np.isfinite(arr).all():
            raise _bad(f"starfield({option}=) has missing values.", "Drop those points first.")
    if names is not None and len(names) != len(x):
        raise _bad("starfield(names=) must give one name per point.", "Pass a name for every point.")
    xs = np.array([_x(v) for v in x])
    dates = any(_is_date(v) for v in x) or _are_years(xs)
    ys = np.array([float(v) for v in y])
    if not np.isfinite(ys).all():
        raise _bad("starfield(y) has missing values.", "Drop points without a y first.")
    if (log_x and (xs <= 0).any()) or (log_y and (ys <= 0).any()):
        raise _bad("A log axis needs positive values.", "Drop values at or below zero, or use a linear axis.")
    wanted = (
        dict(label_points) if isinstance(label_points, Mapping) else {str(n): str(n) for n in label_points or ()}
    )
    index = {str(n): i for i, n in reversed(list(enumerate(names or ())))}
    unknown = [n for n in wanted if n not in index]
    if unknown:
        raise _bad(f"label_points names no point: {', '.join(unknown)}.", "Use names from names=.")

    recs = _records(xs, ys, record) if record else []
    text = _formatter([float(ys.min()), float(ys.max())], fmt, unit=unit)
    facts = [f"{len(xs):,} points"]
    quantities: list[dict[str, Any]] = []
    if log_y:
        orders = math.log10(ys.max() / ys.min())
        facts.append(f"{label or 'y'} spans {orders:.0f} orders of magnitude")
        quantities.append({"name": "orders of magnitude", "value": round(orders), "provenance": "computed"})
    if vs is not None:
        what = value_name or "value"
        ends = _formatter([float(vs.min()), float(vs.max())], None, unit=value_unit)
        facts.append(f"{what} runs from {_with_unit(ends(float(vs.min())), value_unit)} to "
                     f"{_with_unit(ends(float(vs.max())), value_unit)}, median {_with_unit(ends(float(np.median(vs))), value_unit)}")
        for how, number in (("highest", vs.max()), ("lowest", vs.min()), ("median", np.median(vs))):
            quantities.append({"name": how, "item": what, "value": float(number), "unit": value_unit, "provenance": "computed"})
    quantities.append({"name": "points", "value": len(xs), "provenance": "computed"})
    if recs:
        last = recs[-1]
        who = f" ({names[last]})" if names is not None else ""
        facts.append(f"{len(recs)} records; the latest is {_with_unit(text(float(ys[last])), unit)}{who}")
        if fit_from is not None and log_y:
            since = [i for i in recs if xs[i] >= _x(fit_from)]
            if len(since) >= 3:
                slope = float(np.polyfit(xs[since], np.log10(ys[since]), 1)[0])
                per = "year" if dates else "unit x"
                facts.append(
                    f"records since {_x(fit_from):.0f} grew {10**slope:.1f}× a {per} "
                    f"(log-linear fit to {len(since)} records)"
                )
                quantities.append(
                    {"name": f"a {per}", "aliases": ["grew", "growth"], "value": round(10**slope, 4),
                     "how": "ratio", "provenance": "computed"}
                )

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        theme, dark = ctx.theme, _is_dark(ctx.theme)
        _bare_axes(ax)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        for which, vals, log in (("x", xs, log_x), ("y", ys, log_y)):
            v = np.log10(vals) if log else vals
            pad = 0.035 * ((v.max() - v.min()) or 1.0)
            a, b = v.min() - pad, v.max() + pad * (1.6 if which == "y" else 1.0)
            getattr(ax, f"set_{which}lim")(*((10**a, 10**b) if log else (a, b)))
        if invert_y:
            ax.invert_yaxis()
        if equal:
            ax.set_aspect("equal", adjustable="box")

        crowded = len(xs) > 5000
        dot = size if size is not None else (0.75 if crowded else max(1.7, 9.6 - 2.45 * math.log10(len(xs))))
        area = dot**2 * (0.9 if crowded else 1.0)
        dim = np.ones(len(xs), dtype=bool)
        dim[recs] = False
        order = np.arange(len(xs))
        if weights is not None:  # biggest first, so small points stay visible on top
            order = np.argsort(-weights, kind="stable")
            rank = (weights - weights.min()) / ((weights.max() - weights.min()) or 1.0)
            area = area * (0.5 + 24.0 * rank**2.2)
        at = order[dim[order]]
        spread = area if np.isscalar(area) else area[at]
        if vs is not None:
            low = float(np.percentile(vs, 0.5)) if vmin is None else float(vmin)
            high = float(np.percentile(vs, 99.5)) if vmax is None else float(vmax)
            shade: Any = _cmap(ramp, theme)(Normalize(low, high, clip=True)(vs[at]))
        elif color_by:
            v = xs if color_by == "x" else ys
            low, high = np.percentile(v, [0.5, 99.5])
            shade = _cmap(ramp, theme)(Normalize(low, high, clip=True)(v[at]))
        else:
            shade = [_mix(theme.context_line, theme.accent_colors[0], 0.55 if dark else 0.2)]
        kw: dict[str, Any] = {"linewidths": 0, "zorder": 2, "rasterized": len(xs) > 600}
        if dark:  # overlapping halos add up, so dense regions glow
            ax.scatter(xs[at], ys[at], s=spread * (26 if crowded else 14) ** (1.0 if weights is None else 0.6), c=shade,
                       alpha=0.012 if crowded else 0.035, **kw)
        cloud = ax.scatter(xs[at], ys[at], s=spread, c=shade, alpha=0.62, **kw)
        if len(xs) <= 2000:
            tag_points(
                ctx, cloud, xs[at], ys[at],
                [{"name": names[i] if names is not None else None, "x": _jsonable(x[i]), "value": ys[i], "unit": unit}
                 for i in at],
            )
        lit = theme.accent_colors[1] if len(theme.accent_colors) > 1 and dark else theme.accent_colors[0]
        area = area if np.isscalar(area) else float(np.median(area))
        if recs:
            rx, ry = xs[recs], ys[recs]
            end_x = ax.get_xlim()[1]
            ax.step([*rx, min(end_x, xs.max())], [*ry, ry[-1]], where="post", color=lit,
                    linewidth=0.9, alpha=0.55, zorder=3)
            if dark:
                for grow, alpha in ((16.0, 0.05), (9.5, 0.09), (5.6, 0.16)):
                    ax.scatter(rx, ry, s=max(area * 2.6, 13.0) * grow * 0.62, color=lit, alpha=alpha, linewidths=0, zorder=4)
            stars = ax.scatter(rx, ry, s=max(area * 2.6, 13.0), color=lit, edgecolors=theme.background, linewidths=0.6, zorder=5)
            tag_points(
                ctx, stars, rx, ry,
                [{"name": names[i] if names is not None else None, "x": _jsonable(x[i]), "value": ys[i], "unit": unit}
                 for i in recs],
            )
        for cx, cy, words in captions or ():
            lead, _, rest = str(words).partition("\n")
            for words_line, dy, weight, colour in ((lead, 1.0, "bold", theme.ink), (rest, -1.0, "normal", theme.muted)):
                ax.annotate(_plain(words_line, theme), (_x(cx), float(cy)), xytext=(0, dy * ctx.sizes.body * 0.62),
                            textcoords="offset points", ha="center", va="center", fontsize=ctx.sizes.body,
                            **{"fontweight": weight, **_hand(theme)}, color=colour, zorder=7)
        if frame:
            _style_axis(ctx, ax, "x", log=log_x, grid=False, dates=dates)
            _style_axis(ctx, ax, "y", log=log_y, grid=not crowded, dates=False)
            _axis_titles(ctx, ax, x_label)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        if key and (vs is not None or color_by):
            _colour_key(ctx, ax, _cmap(ramp, theme), key)

        def _finish() -> None:
            items = [
                (xs[index[n]], ys[index[n]], words, lit if index[n] in recs else theme.ink)
                for n, words in wanted.items()
            ]
            if record_label and recs:
                items.append((xs[recs[len(recs) // 3]], ys[recs[len(recs) // 3]], record_label, lit))
            solid = np.column_stack([xs, ys])
            if recs:  # keep labels off the stepped trail as well as off the points
                trail = [
                    (a + (b - a) * t, ya)
                    for a, b, ya in zip(xs[recs], [*xs[recs][1:], xs.max()], ys[recs], strict=True)
                    for t in np.linspace(0, 1, 24)
                ]
                rise = [
                    (b, 10 ** (math.log10(ya) + (math.log10(yb) - math.log10(ya)) * t) if log_y else ya + (yb - ya) * t)
                    for b, ya, yb in zip(xs[recs][1:], ys[recs], ys[recs][1:], strict=False)
                    for t in np.linspace(0, 1, 24)
                ]
                solid = np.vstack([solid, trail, *([rise] if rise else [])])
            _place_labels(ctx, ax, items, solid)

        return _finish

    return Panel(
        kind="iconic.starfield", title=title, label=label, unit=unit,
        spec=_base_spec(
            title, label, unit, x=_jsonable(list(x)), y=_jsonable(list(y)),
            **_keep(names=list(names) if names is not None else None, x_label=x_label, log_x=log_x, log_y=log_y,
                    invert_y=invert_y, record=record, record_label=record_label, fit_from=fit_from,
                    label_points=label_points, color_by=color_by, value=value, value_name=value_name,
                    value_unit=value_unit, vmin=vmin, vmax=vmax, key=key, size_by=size_by, equal=equal,
                    ramp=ramp, captions=captions, size=size, fmt=fmt),
            **({} if frame else {"frame": False}),
        ),
        facts=facts, describe=f"Scatter of {len(xs):,} points" + (f" ({label})" if label else ""),
        alt_facts=facts, quantities=quantities, stretch=True,
        _height_mm=lambda w, _m, _s, _t: (
            w * float(np.ptp(ys) / (np.ptp(xs) or 1.0)) + 8.0 if equal else max(60.0, 0.66 * w)
        ),
        _draw=_draw, color_mode="uniform", uses_default=True,
    )


# --------------------------------------------------------------------------- #
# strata
# --------------------------------------------------------------------------- #


def _front(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Points that no point at the same or lower x matches or beats, cheapest first."""
    out: list[tuple[float, float]] = []
    for px, py in sorted(points, key=lambda p: (p[0], -p[1])):
        if not out or py > out[-1][1]:
            out.append((px, py))
    return out


@_guarded("iconic.strata")
def strata(
    layers: Mapping[str, Sequence[Sequence[Any]]],
    *,
    x_label: str | None = None,
    log_x: bool = False,
    budget: float | None = None,
    budget_label: str | None = None,
    label_points: Mapping[str, Sequence[Any]] | None = None,
    x_max: float | None = None,
    y_max: float | None = None,
    ramp: str | Sequence[str] | None = None,
    show_points: bool = True,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    fmt: str | None = None,
) -> Panel:
    """Successive best-possible frontiers, stacked like tide lines.

    ``layers`` is ``{when: [[x, y], ...]}`` in order, oldest first, where ``x`` is a cost
    (lower is better) and ``y`` a quality (higher is better). Each layer holds the points
    that arrived in that period; its frontier covers everything up to and including it,
    so the filled ground only ever grows. ``budget=`` draws a vertical at one cost and
    reports what it bought in each period. ``label_points={text: [x, y]}`` names points.
    """
    _check_ramp(ramp)
    if not isinstance(layers, Mapping) or not 2 <= len(layers) <= 7:
        raise _bad("strata() needs 2 to 7 layers, oldest first.", 'e.g. {"2025": [[cost, score], ...], "2026": [...]}.')
    order = [str(k) for k in layers]
    clean = {str(k): [(_x(a), float(b)) for a, b in pts] for k, pts in layers.items()}
    pool: list[tuple[float, float]] = []
    fronts: dict[str, list[tuple[float, float]]] = {}
    for name in order:
        pool = [*pool, *clean[name]]
        if not pool:
            raise _bad(f"strata() layer {name!r} and those before it are empty.", "Start at the first period with data.")
        fronts[name] = _front(pool)
    if log_x and min(p[0] for p in pool) <= 0:
        raise _bad("A log cost axis needs positive costs.", "Drop free points, or use log_x=False.")
    text = _formatter([p[1] for p in pool], fmt, unit=unit)

    facts: list[str] = []
    quantities: list[dict[str, Any]] = []
    for name in order:
        facts.append(f"{name}: best {_with_unit(text(fronts[name][-1][1]), unit)} at x = {fronts[name][-1][0]:g}")
    bought: dict[str, float] = {}
    if budget is not None:
        for name in order:
            under = [p[1] for p in fronts[name] if p[0] <= budget]
            if under:
                bought[name] = max(under)
        said = ", ".join(f"{_with_unit(text(v), unit)} by {n}" for n, v in bought.items())
        facts.insert(0, f"{budget_label or f'x = {budget:g}'} bought {said}")
        quantities.extend(  # the headline pair: what the budget bought first and buys last
            {"name": "buying", "aliases": ["buys", "bought", "buy"], "value": v, "unit": unit, "provenance": "computed"}
            for v in dict.fromkeys((next(iter(bought.values()), 0.0), [*bought.values(), 0.0][len(bought) - 1]))
        )
        quantities.extend(
            {"name": "buys", "aliases": ["bought", "budget", str(budget_label or "budget")], "item": n,
             "value": v, "unit": unit, "provenance": "computed"}
            for n, v in bought.items()
        )

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        sz, theme = ctx.sizes, ctx.theme
        cmap = _cmap(ramp, theme)
        _bare_axes(ax)
        if log_x:
            ax.set_xscale("log")
        x_lo = min(p[0] for p in pool)
        x_far = max(p[0] for p in pool)
        # Run a little past the dearest point, so the last step of every layer shows.
        x_hi = float(x_max) if x_max is not None else (x_far * 1.9 if log_x else x_far + 0.05 * (x_far - x_lo))
        top = float(y_max) if y_max is not None else max(p[1] for p in pool) * 1.08
        left = x_lo / 1.25 if log_x else x_lo - 0.03 * (x_hi - x_lo)
        ax.set_xlim(left, x_hi)
        ax.set_ylim(0.0, top)
        shades = {n: cmap(0.12 + 0.88 * i / (len(order) - 1)) for i, n in enumerate(order)}
        for z, name in enumerate(reversed(order)):  # newest first, older ground on top
            path = [(fronts[name][0][0], 0.0)]
            level = 0.0
            for px, py in fronts[name]:
                path += [(px, level), (px, py)]
                level = py
            edge = max(x_hi, path[-1][0])
            path += [(edge, level), (edge, 0.0)]
            ax.add_patch(Polygon(path, closed=True, facecolor=shades[name], edgecolor=theme.background,
                                 linewidth=1.0, joinstyle="round", zorder=2 + z))
        if show_points:
            for i, name in enumerate(order):
                pts = [p for p in clean[name] if p[0] <= x_hi]
                if pts:
                    px, py = zip(*pts, strict=True)
                    marks = ax.scatter(px, py, s=5.0, color=theme.background, edgecolors=shades[order[-1]],
                                       linewidths=0.55, zorder=20, clip_on=False)
                    tag_points(ctx, marks, px, py, [{"name": name, "x": a, "value": b, "unit": unit} for a, b in pts])
        # Each layer is named at the right edge, level with the best score it reached.
        gap = sz.small * 1.45 * PT_TO_MM / max(ctx.cell_width_mm * 0.6, 40.0) * top
        spots = [fronts[n][-1][1] for n in order]
        for i in range(len(spots) - 2, -1, -1):
            spots[i] = min(spots[i], spots[i + 1] - gap)
        for name, spot in zip(order, spots, strict=True):
            newest = name == order[-1]
            ax.annotate("\N{BLACK SQUARE}", (x_hi, spot), xytext=(6, 0.4), textcoords="offset points", ha="left",
                        va="center", fontsize=sz.small, fontfamily="DejaVu Sans", color=shades[name],
                        annotation_clip=False)
            ax.annotate(_plain(name, theme), (x_hi, spot), xytext=(16, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=sz.small, fontweight="bold" if newest else "normal",
                        color=theme.ink if newest else theme.muted, annotation_clip=False)
        if budget is not None:
            ax.plot([budget, budget], [0, top], color=theme.ink, linewidth=0.9, linestyle=(0, (1, 2.4)),
                    dash_capstyle="round", zorder=21)
            ax.annotate(_plain(budget_label or f"{budget:g}", theme), (budget, top), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=sz.small,
                        fontweight="bold", color=theme.ink, annotation_clip=False)
            for name in order:
                # One ring per level: a period that moved nothing at this budget adds none.
                if name in bought and bought[name] not in [bought.get(n) for n in order[: order.index(name)]]:
                    ax.annotate(
                        _plain(_with_unit(text(bought[name]), unit), theme), (budget, bought[name]), xytext=(9, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=sz.small, fontweight="bold",
                        color=theme.ink, zorder=24,
                        bbox={"boxstyle": "round,pad=0.22,rounding_size=0.5", "facecolor": theme.background,
                              "edgecolor": "none"},
                    )
                    dot = ax.scatter([budget], [bought[name]], s=26, color=theme.background, edgecolors=theme.ink,
                                     linewidths=1.2, zorder=23)
                    tag(ctx, dot, name=name, value=bought[name], unit=unit)
        _style_axis(ctx, ax, "x", log=log_x, grid=False, dates=False)
        _style_axis(ctx, ax, "y", log=False, grid=False, dates=False)
        _axis_titles(ctx, ax, x_label)

        def _finish() -> None:
            steps = [
                (a + (b - a) * t if not log_x else a * (b / a) ** t, ya)
                for (a, ya), b in zip(fronts[order[-1]], [*(p[0] for p in fronts[order[-1]][1:]), x_hi], strict=True)
                for t in np.linspace(0, 1, 16)
            ]
            solid = np.array([*(p for p in pool if p[0] <= x_hi), *steps], dtype=float)
            items = [(_x(p[0]), float(p[1]), words, theme.ink) for words, p in (label_points or {}).items()]
            _place_labels(ctx, ax, items, solid)

        return _finish

    return Panel(
        kind="iconic.strata", title=title, label=label, unit=unit,
        spec=_base_spec(
            title, label, unit, layers={k: _jsonable(v) for k, v in layers.items()},
            **_keep(x_label=x_label, log_x=log_x, budget=budget, budget_label=budget_label, label_points=label_points,
                    x_max=x_max, y_max=y_max, ramp=ramp, fmt=fmt),
            show_points=show_points,
        ),
        facts=facts, describe=f"Nested frontiers for {len(order)} periods" + (f" ({label})" if label else ""),
        alt_facts=facts[:1] if budget is not None else facts, quantities=quantities, stretch=True,
        _height_mm=lambda w, _m, _s, _t: max(60.0, 0.62 * w), _draw=_draw,
    )


# --------------------------------------------------------------------------- #
# relay
# --------------------------------------------------------------------------- #


@_guarded("iconic.relay")
def relay(
    steps: Sequence[Sequence[Any]],
    *,
    end: Any,
    label_points: Sequence[str] | Mapping[str, str] | None = None,
    x_label: str | None = None,
    y_min: float | None = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
) -> Panel:
    """Who held the lead, when, and at what level.

    ``steps`` is ``[[x, holder, value, name], ...]`` for each new record; every record
    stands until the next one, and the last until ``end`` (the newest record is always drawn
    at least a sliver wide, so a record set on the last day still shows). Colour names the holder (at
    most 4). The columns fade out downward because their area carries no quantity: read
    the level at the top edge and the holder from the colour. Facts report the number of
    times the lead changed hands and each holder's total and longest time in front.
    """
    if not isinstance(steps, Sequence) or len(steps) < 2:
        raise _bad("relay() needs at least two records.", 'e.g. [["2024-02-29", "Anthropic", 125.9, "Claude 3 Opus"], ...].')
    rows = sorted(((_x(s[0]), str(s[1]), float(s[2]), str(s[3]) if len(s) > 3 and s[3] else None) for s in steps),
                  key=lambda r: (r[0], r[2]))
    if any(b[2] <= a[2] for a, b in itertools.pairwise(rows)):
        raise _bad("relay() steps must each beat the one before.", "Keep only record-setting rows.")
    stop = _x(end)
    if stop < rows[-1][0]:
        raise _bad("relay(end=) is before the last record.", "Pass the date the data was read.")
    dates = any(_is_date(s[0]) for s in steps)
    holders = list(dict.fromkeys(r[1] for r in rows))
    if len(holders) > 4:
        raise _bad(f"relay() colours at most 4 holders (got {len(holders)}).", "Start later, or group minor holders.")
    known = {r[3] for r in rows if r[3]}
    wanted = (
        dict(label_points) if isinstance(label_points, Mapping) else {str(n): str(n) for n in label_points or ()}
    )
    unknown = [n for n in wanted if n not in known]
    if unknown:
        raise _bad(f"label_points names no record: {', '.join(unknown)}.", "Use the fourth item of a step.")

    # Reigns: runs of consecutive records by one holder, as (holder, from, to).
    reigns: list[tuple[str, float, float]] = []
    for (a, who, _, _), b in zip(rows, [*(r[0] for r in rows[1:]), stop], strict=True):
        if reigns and reigns[-1][0] == who:
            reigns[-1] = (who, reigns[-1][1], b)
        else:
            reigns.append((who, a, b))
    # A record beaten on its own date never led: it is no reign and no change of hands.
    merged: list[tuple[str, float, float]] = []
    for who, a, b in reigns:
        if b <= a:
            continue
        if merged and merged[-1][0] == who:
            merged[-1] = (who, merged[-1][1], b)
        else:
            merged.append((who, a, b))
    reigns = merged
    scale, word = (365.25, "days") if dates else (1.0, "x units")
    total = sum(b - a for _, a, b in reigns) or 1.0
    facts = [f"the lead changed hands {len(reigns) - 1} times across {len(rows)} records"]
    quantities: list[dict[str, Any]] = [
        {"name": "changed hands", "aliases": ["hands", "handovers"], "value": len(reigns) - 1,
         "how": how, "provenance": "computed"}
        for how in ("value", "ratio")  # "13 times" reads as a count or as a multiple
    ]
    for who in sorted(holders, key=lambda h: -sum(b - a for n, a, b in reigns if n == h)):
        held = [b - a for n, a, b in reigns if n == who]
        if not held:
            continue
        facts.append(
            f"{who}: in front {100 * sum(held) / total:.0f}% of the time, longest stretch {max(held) * scale:.0f} {word}"
        )
        quantities.append(
            {"name": "longest stretch", "aliases": ["days", "held", "in a row"], "item": who,
             "value": round(max(held) * scale), "unit": word, "provenance": "computed"}
        )
    facts.append(f"median stretch in front {median(b - a for _, a, b in reigns) * scale:.0f} {word}")

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        sz, theme = ctx.sizes, ctx.theme
        _bare_axes(ax)
        shade = {h: ctx.colors.get(h, theme.series_colors[i % len(theme.series_colors)]) for i, h in enumerate(holders)}
        low, high = rows[0][2], rows[-1][2]
        rise = high - low
        floor = float(y_min) if y_min is not None else low - 0.30 * rise
        brink = max(stop, rows[-1][0] + 0.012 * (stop - rows[0][0]))
        nexts = [*(r[0] for r in rows[1:]), brink]
        for (a, who, level, _), b in zip(rows, nexts, strict=True):
            if b <= a:
                continue
            wash = np.zeros((128, 1, 4))
            wash[..., :3] = to_rgb(shade[who])
            wash[:, 0, 3] = np.linspace(0.03, 0.80, 128) ** 1.25
            ax.imshow(wash, extent=(a, b, floor, level), origin="lower", aspect="auto", zorder=2,
                      interpolation="bilinear")
        ax.set_xlim(rows[0][0], brink)
        ax.set_ylim(floor, high + 0.16 * rise)
        for i, ((a, who, level, name), b) in enumerate(zip(rows, nexts, strict=True)):
            if b > a:
                (edge,) = ax.plot([a, b], [level, level], color=shade[who], linewidth=3.0,
                                  solid_capstyle="butt", zorder=4)
                tag(ctx, edge, name=name or who, x=_jsonable(steps[i][0]), value=level, unit=unit)
        _style_axis(ctx, ax, "x", log=False, grid=False, dates=dates)
        ax.set_xticks([t for t in ax.get_xticks() if rows[0][0] <= t <= stop])
        _style_axis(ctx, ax, "y", log=False, grid=True, dates=False)
        ax.set_yticks([t for t in ax.get_yticks() if floor < t <= high])
        _axis_titles(ctx, ax, x_label)

        def _finish() -> None:
            # Holder key, top-left: raise the ceiling until the skyline passes under it.
            box = ax.get_window_extent()
            tall, wide = box.height * ctx.pt_per_px, box.width * ctx.pt_per_px
            words = {h: f"{h}, {100 * sum(b - a for n, a, b in reigns if n == h) / total:.0f}% of the time" for h in holders}
            reach = 0.055 + max(ctx.measure.width_pt(w, sz.body) for w in words.values()) / wide
            under = max(lv for a, _, lv, _ in rows if a <= rows[0][0] + reach * (brink - rows[0][0]))
            room = 1.0 - (len(holders) * sz.body * 1.65 + 8.0) / tall
            if room > 0.3:
                ax.set_ylim(floor, max(ax.get_ylim()[1], floor + (under - floor) / room))
            sky = np.array(
                [(a + (b - a) * t, lv) for (a, _, lv, _), b in zip(rows, nexts, strict=True) for t in np.linspace(0, 1, 14)]
                + [(b, lv + (nx - lv) * t) for (_, _, lv, _), b, nx in
                   zip(rows, nexts, [*(r[2] for r in rows[1:]), rows[-1][2]], strict=True) for t in np.linspace(0, 1, 5)]
                # the columns themselves: a label never sits on another holder's colour
                + [(a + (b - a) * t, floor + (lv - floor) * u) for (a, _, lv, _), b in zip(rows, nexts, strict=True)
                   for t in np.linspace(0, 1, 9) for u in np.linspace(0, 1, 36)]
            )
            items = [(a, level, wanted[name], shade[who]) for a, who, level, name in rows if name in wanted]
            _place_labels(ctx, ax, items, sky)
            y = 1.0 - 0.8 * sz.body / tall
            line = sz.body * 1.65 / tall
            for who in holders:
                ax.plot([0.004, 0.030], [y, y], transform=ax.transAxes, color=shade[who], linewidth=5.0,
                        solid_capstyle="butt", zorder=9)
                ax.text(0.042, y, _plain(words[who], theme), transform=ax.transAxes, ha="left",
                        va="center", fontsize=sz.body, color=theme.ink, zorder=9)
                y -= line

        return _finish

    return Panel(
        kind="iconic.relay", title=title, label=label, unit=unit,
        spec=_base_spec(
            title, label, unit, steps=_jsonable([list(s) for s in steps]), end=_jsonable(end),
            **_keep(label_points=label_points, x_label=x_label, y_min=y_min),
        ),
        facts=facts, describe=f"Relay of {len(rows)} records by {len(holders)} holders" + (f" ({label})" if label else ""),
        alt_facts=facts, quantities=quantities, stretch=True,
        color_items=tuple(holders), color_focus=tuple(holders), color_mode="series",
        _height_mm=lambda w, _m, _s, _t: max(55.0, 0.55 * w), _draw=_draw,
    )


# --------------------------------------------------------------------------- #
# coil
# --------------------------------------------------------------------------- #

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@_guarded("iconic.coil")
def coil(
    points: Sequence[Sequence[Any]],
    *,
    highlight: int | str | None = None,
    extreme: str = "min",
    rings: Sequence[float] | None = None,
    label_years: Mapping[str, str] | Sequence[Any] | None = None,
    ramp: str | Sequence[str] | None = None,
    key: bool = True,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    fmt: str | None = None,
) -> Panel:
    """A yearly cycle wound around the calendar: one turn a year, January at the top.

    ``points`` is ``[["YYYY-MM-DD", value], ...]``. Distance from the centre is the value,
    from zero, so a shrinking season visibly closes in. Turns are coloured by year along
    ``ramp``; ``highlight=`` draws one year (default: the latest) in the accent colour.
    ``extreme="min"`` or ``"max"`` picks the yearly extreme the facts follow, and
    ``label_years=`` marks that extreme for chosen years (or maps a year to its text).
    A year counts toward the facts once it covers 300 days or more.
    """
    _check_ramp(ramp)
    if extreme not in {"min", "max"}:
        raise _bad(f"extreme={extreme!r} is not supported.", 'Use extreme="min" or "max".')
    if len(points) < 24 or not all(_is_date(p[0]) for p in points):
        raise _bad("coil() needs 24 or more [date, value] pairs.", 'e.g. [["2026-01-01", 13.1], ...].')
    track = sorted((_x(d), float(v)) for d, v in points if v is not None)
    ts, vs = np.array([t for t, _ in track]), np.array([v for _, v in track])
    if not np.isfinite(vs).all() or (vs < 0).any():
        raise _bad("coil() values must be finite and not negative.", "The centre is zero: shift or drop such values.")
    whole = np.floor(ts).astype(int)
    years = [int(y) for y in np.unique(whole)]
    if len(years) < 2:
        raise _bad("coil() needs two or more years.", "Use mint.trend for a single year.")
    star = int(highlight) if highlight is not None else years[-1]
    if star not in years:
        raise _bad(f"highlight={highlight!r} is not a year in the data.", f"Years run {years[0]} to {years[-1]}.")
    pick = np.argmin if extreme == "min" else np.argmax
    turns: dict[int, tuple[float, float]] = {}  # year -> (when, value) of its extreme
    for y in years:
        mine = whole == y
        if np.ptp(ts[mine]) >= 300 / 365.25:
            i = int(pick(vs[mine]))
            turns[y] = (float(ts[mine][i]), float(vs[mine][i]))
    if len(turns) < 2:
        raise _bad("coil() needs two years that cover most of the calendar.", "Pass more complete years.")
    marks = (
        {int(k): str(v) for k, v in label_years.items()} if isinstance(label_years, Mapping)
        else {int(k): "" for k in label_years or ()}
    )
    lost = [str(y) for y in marks if y not in turns]
    if lost:
        raise _bad(f"label_years names years without full data: {', '.join(lost)}.", "Label years in the data.")

    text = _formatter([v for _, v in turns.values()], fmt, unit=unit)
    first, last = min(turns), max(turns)
    best = (min if extreme == "min" else max)(turns, key=lambda y: turns[y][1])
    word = "minimum" if extreme == "min" else "maximum"
    slope = float(np.polyfit(list(turns), [v for _, v in turns.values()], 1)[0]) * 10
    ranked = sorted(turns, key=lambda y: turns[y][1], reverse=extreme == "max")
    early = [turns[y][1] for y in turns if y < first + 10]
    base = float(np.mean(early))
    facts = [
        f"{len(turns)} full years, {first} to {last}",
        f"{'lowest' if extreme == 'min' else 'highest'} yearly {word}: {_with_unit(text(turns[best][1]), unit)} in {best}",
        f"{last} {word}: {_with_unit(text(turns[last][1]), unit)}, rank {ranked.index(last) + 1} of {len(turns)}",
        f"yearly {word} changes by {_with_unit(text(slope), unit)} a decade (linear fit)",
        f"{last} is {100 * (turns[last][1] / base - 1):+.0f}% against the {first} to {first + 9} mean",
    ]
    change = abs(100 * (turns[last][1] / base - 1))
    quantities: list[dict[str, Any]] = [
        {"name": word, "item": str(y), "value": v, "unit": unit, "provenance": "computed"} for y, (_, v) in turns.items()
    ]
    quantities += [
        {"name": "smaller" if turns[last][1] < base else "larger", "aliases": ["less", "lost", "shrunk", "below", "more"],
         "value": change, "unit": "%", "provenance": "computed"},
        {"name": "a decade", "value": abs(slope), "unit": unit, "provenance": "computed"},
        {"name": "rank", "aliases": ["lowest", "highest"], "value": ranked.index(last) + 1, "provenance": "computed"},
    ]

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        sz, theme, dark = ctx.sizes, ctx.theme, _is_dark(ctx.theme)
        _bare_axes(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        top = float(vs.max())
        rim = top * 1.025
        ax.set_xlim(-rim * 1.10, rim * 1.10)
        ax.set_ylim(-rim * 1.10, rim * 1.10)
        ax.set_autoscale_on(True)  # lets the equal aspect widen the limits instead of shrinking the axes
        ax.set_aspect("equal", adjustable="datalim")

        def _xy(when: np.ndarray, value: np.ndarray) -> np.ndarray:
            turn = 2 * np.pi * (when % 1.0)
            return np.column_stack([value * np.sin(turn), value * np.cos(turn)])

        cmap = _cmap(ramp, theme)
        circle = np.linspace(0, 1, 361)
        levels = [float(r) for r in rings] if rings else [t for t in MaxNLocator(4).tick_values(0, top) if 0 < t < top]
        for m, name in enumerate(_MONTHS):
            turn = 2 * np.pi * (m + 0.5) / 12
            ax.text(rim * 1.055 * math.sin(turn), rim * 1.055 * math.cos(turn), name, ha="center", va="center",
                    fontsize=sz.small, color=theme.muted, **_hand(theme))
            turn = 2 * np.pi * m / 12
            ax.plot([0.985 * rim * math.sin(turn), rim * math.sin(turn)], [0.985 * rim * math.cos(turn), rim * math.cos(turn)],
                    color=theme.axis, linewidth=0.6, zorder=1)
        path = _xy(ts, vs)
        near = np.diff(ts) < 0.09  # never bridge a gap in the record
        bars = np.stack([path[:-1], path[1:]], axis=1)[near]
        when = ts[:-1][near]
        ax.add_collection(
            LineCollection(list(bars), colors=cmap((when - ts[0]) / (ts[-1] - ts[0])), linewidths=0.85, alpha=0.8,
                           capstyle="round", zorder=2, rasterized=len(bars) > 4000),
            autolim=False,
        )
        lit = theme.accent_colors[1] if len(theme.accent_colors) > 1 else theme.accent_colors[0]
        mine = whole == star
        if dark:
            for lw, alpha in ((9.0, 0.06), (5.5, 0.12)):
                ax.plot(*path[mine].T, color=lit, linewidth=lw, alpha=alpha, zorder=3, solid_capstyle="round")
        ax.plot(*path[mine].T, color=lit, linewidth=2.1, zorder=4, solid_capstyle="round")
        tip = path[mine][-1]
        ax.scatter(*tip, s=18, color=lit, edgecolors=theme.background, linewidths=0.8, zorder=5)
        for y in marks:
            spot = _xy(np.array([turns[y][0]]), np.array([turns[y][1]]))
            dot = ax.scatter(*spot.T, s=16, color=lit if y == star else theme.ink, edgecolors=theme.background,
                             linewidths=0.8, zorder=6)
            tag_points(ctx, dot, spot[:, 0], spot[:, 1], [{"name": str(y), "value": turns[y][1], "unit": unit}])

        def _finish() -> None:
            halo = [path_effects.withStroke(linewidth=2.6, foreground=theme.background, alpha=0.9)]
            boxes = []
            for level in levels:
                drawn = ax.text(0.0, level, f"{level:g}", ha="center", va="center",
                                fontsize=sz.small, color=theme.muted, zorder=7, path_effects=halo, **_hand(theme))
                boxes.append(drawn.get_window_extent().padded(2.0))
            # Every turn leaves the middle empty: the yearly extremes are named there, in the
            # order of their dots so the leaders fan out without crossing.
            ax.apply_aspect()
            to_px = ax.transData
            unit_px = to_px.transform((1, 0))[0] - to_px.transform((0, 0))[0]
            step = sz.small * 1.75 / ctx.pt_per_px / unit_px
            dots = {y: _xy(np.array([turns[y][0]]), np.array([turns[y][1]]))[0] for y in marks}
            order = sorted(marks, key=lambda y: -dots[y][1])
            side = -1.0 if order and np.mean([d[0] for d in dots.values()]) <= 0 else 1.0
            mid = float(np.mean([d[1] for d in dots.values()])) if order else 0.0
            band = path[(np.abs(path[:, 1] - mid) < (len(order) / 2 + 0.4) * step) & (path[:, 0] * side > 0)]
            tx = side * (float(np.abs(band[:, 0]).min()) - 0.07 * top) if len(band) else 0.0
            for row, y in enumerate(order):
                words = marks[y] or f"{y}: {_with_unit(text(turns[y][1]), unit)}"
                ty = mid + ((len(order) - 1) / 2 - row) * step
                colour = lit if y == star else theme.ink
                drawn = ax.text(tx, ty, _plain(words, theme), ha="left" if side < 0 else "right", va="center", fontsize=sz.small,
                                color=ctx.text_color(colour), zorder=8, path_effects=halo, **({"fontweight": "bold"} | _hand(theme)))
                boxes.append(drawn.get_window_extent().padded(3.0))
                ax.plot([dots[y][0], tx + side * 0.02 * top], [dots[y][1], ty], color=theme.ink, linewidth=0.6, zorder=5)
            for level in levels:  # a ring opens where a label sits on it
                ring = _xy(circle, np.full(361, level))
                at = to_px.transform(ring)
                for box in boxes:
                    inside = (at[:, 0] > box.x0) & (at[:, 0] < box.x1) & (at[:, 1] > box.y0) & (at[:, 1] < box.y1)
                    ring[inside] = np.nan
                shown = np.isfinite(ring[:, 0])  # no crumbs of ring left between two labels
                for a, b in itertools.pairwise([0, *(np.flatnonzero(np.diff(shown.astype(int))) + 1), len(ring)]):
                    if shown[a] and b - a < 12 and 0 < a and b < len(ring):
                        ring[a:b] = np.nan
                ax.plot(*ring.T, color=theme.axis, linewidth=0.5, alpha=0.55, zorder=1)
            if key:
                _colour_key(ctx, ax, cmap, [str(years[0]), str(years[-1])])

        return _finish

    return Panel(
        kind="iconic.coil", title=title, label=label, unit=unit,
        spec=_base_spec(
            title, label, unit, points=_jsonable([list(p) for p in points]),
            **_keep(highlight=highlight, rings=rings, label_years=label_years, ramp=ramp, fmt=fmt),
            extreme=extreme, **({} if key else {"key": False}),
        ),
        facts=facts, describe=f"Yearly cycle of {label or 'a value'}, {years[0]} to {years[-1]}, wound around the calendar",
        alt_facts=facts, quantities=quantities, stretch=True, color_mode="uniform", uses_default=True,
        _height_mm=lambda w, _m, _s, _t: max(60.0, min(w, 0.9 * w)), _draw=_draw,
    )


# --------------------------------------------------------------------------- #
# mechanism
# --------------------------------------------------------------------------- #

_SHAPES = ("stack", "dots", "node", "box")


def _pen(ax: Axes, rng: np.random.Generator, pts: Sequence[Sequence[float]], *, wobble: float = 0.9, **style: Any) -> None:
    """A line gone over twice by hand, through ``pts`` (axes in points), bowed a little."""
    for _ in range(2):
        out: list[np.ndarray] = []
        for a, b in itertools.pairwise(np.asarray(pts, dtype=float)):
            along = b - a
            size = float(np.hypot(*along)) or 1.0
            across = np.array([-along[1], along[0]]) / size
            a, b = a + rng.normal(0, 0.42 * wobble, 2), b + rng.normal(0, 0.42 * wobble, 2)
            t = np.linspace(0, 1, 14)[:, None]
            bow = rng.normal(0, min(0.011 * size, 1.1) * wobble)
            out.append(a + (b - a) * t + across * np.sin(np.pi * t) * bow)
        ax.plot(*np.vstack(out).T, solid_capstyle="round", solid_joinstyle="round", **style)


@_guarded("iconic.mechanism")
def mechanism(
    stages: Sequence[Mapping[str, Any]],
    *,
    per: float | None = None,
    per_label: str | None = None,
    rows: int | None = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    fmt: str | None = None,
) -> Panel:
    """A hand-drawn diagram of a system, left to right, with its parts drawn to scale.

    Each stage is ``{"shape": "stack" | "dots" | "node" | "box", "name": ..., "note": ...}``:

    - ``dots`` draws ``count`` dots, or one for every ``per`` of its ``value``, so box areas
      compare honestly. ``lit=[i, ...]`` fills chosen dots and ``off=[i, ...]`` crosses
      them out.
    - ``stack`` draws ``count`` slabs (default 6), ``lit`` ones coloured.
    - ``node`` and ``box`` hold short ``text``.

    ``color`` (``"blue"``, ``"red"``, ``"green"``) inks a stage, and neighbouring stages that
    share a ``group`` get one dashed frame with that caption. Drawn with ``style="fieldnotes"``
    it looks penned on paper; the strokes are seeded, so a figure never changes between runs.
    """
    if not isinstance(stages, Sequence) or isinstance(stages, str) or not 2 <= len(stages) <= 9:
        raise _bad("mechanism() needs 2 to 9 stages.", 'e.g. [{"shape": "stack", "name": "tokens"}, ...].')
    allowed = {"shape", "name", "note", "count", "value", "lit", "off", "text", "group", "color"}
    tints = {"blue": 0, "red": 1, "green": 2}
    clean: list[dict[str, Any]] = []
    for i, raw in enumerate(stages):
        extra = sorted(set(raw) - allowed)
        if extra:
            raise _bad(f"stage {i + 1} has unknown keys: {', '.join(extra)}.", f"Use {', '.join(sorted(allowed))}.")
        s = dict(raw)
        s["shape"] = s.get("shape", "box")
        if s["shape"] not in _SHAPES:
            raise _bad(f"stage {i + 1} has shape {s['shape']!r}.", f"Use one of {', '.join(_SHAPES)}.")
        if s.get("color") is not None and s["color"] not in tints:
            raise _bad(f"stage {i + 1} has color {s['color']!r}.", f"Use one of {', '.join(tints)}.")
        if s["shape"] == "dots":
            if s.get("count") is None:
                if s.get("value") is None or not per:
                    raise _bad(f"dots stage {i + 1} needs count=, or value= with per=.", "Say how many dots to draw.")
                s["count"] = max(1, round(float(s["value"]) / per))
        else:
            s["count"] = s.get("count") or 6
        if not 1 <= int(s["count"]) <= 4000:
            raise _bad(f"stage {i + 1} would draw {s['count']} marks.", "Raise per= so each dot stands for more.")
        s["count"] = int(s["count"])
        for part in ("lit", "off"):
            if isinstance(s.get(part), (int, float, str)):
                raise _bad(f"stage {i + 1} {part}= must be a list of positions.", f'e.g. "{part}": [0, 3] for the first and fourth mark.')
            s[part] = [int(k) for k in s.get(part) or ()]
            if any(not 0 <= k < s["count"] for k in s[part]):
                raise _bad(f"stage {i + 1} {part}= points outside its {s['count']} marks.", "Indices start at 0.")
        clean.append(s)

    valued = [s for s in clean if s.get("value") is not None]
    text = _formatter([float(s["value"]) for s in valued], fmt, unit=unit) if valued else None
    facts = [" → ".join(str(s.get("name") or s.get("text") or s["shape"]) for s in clean)]
    quantities: list[dict[str, Any]] = []
    whole = sum(float(s["value"]) for s in valued)
    for s in valued:
        name, v = str(s.get("name") or s["shape"]), float(s["value"])
        assert text is not None
        facts.append(f"{name}: {_with_unit(text(v), unit)}, {100 * v / whole:.0f}% of the total")
        quantities += [
            {"name": label or "value", "item": name, "value": v, "unit": unit, "provenance": "computed"},
            {"name": "share", "item": name, "value": 100 * v / whole, "unit": "%", "provenance": "computed"},
        ]
    for s in clean:
        if s["shape"] == "dots" and s.get("value") is None:
            quantities.append({"name": str(s.get("name")), "value": s["count"], "provenance": "computed"})
            facts.append(f"{s.get('name')}: {s['count']:,} drawn" + (f", {len(s['off'])} switched off" if s["off"] else ""))
    if len(valued) > 1:
        big, small = max(valued, key=lambda s: s["value"]), min(valued, key=lambda s: s["value"])
        facts.append(f"{big.get('name')} is {big['value'] / small['value']:.1f}× {small.get('name')}")
        for a, b in itertools.permutations(valued, 2):
            quantities.append({"name": "times", "aliases": ["as many", "as much"], "item": str(a.get("name")),
                               "value": round(a["value"] / b["value"], 3), "how": "ratio", "provenance": "computed"})
    if per:
        facts.append(f"one dot is {_with_unit(f'{per:,.0f}', per_label or unit)}")

    def _draw(ctx: _Ctx, ax: Axes) -> Callable[[], None]:
        sz, theme = ctx.sizes, ctx.theme
        _bare_axes(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        hand = _hand(theme) or {"fontweight": "bold"}
        face, heft = hand.get("fontfamily"), hand["fontweight"]
        name_pt, note_pt = sz.body * 1.25, sz.small * 1.08

        def _finish() -> None:
            box = ax.get_window_extent()
            wide, tall = box.width * ctx.pt_per_px, box.height * ctx.pt_per_px
            ax.set_xlim(0, wide)
            ax.set_ylim(0, tall)
            rng = np.random.default_rng(7)
            grouped = any(s.get("group") for s in clean)
            notes = max(len(str(s.get("note") or "").split("\n")) if s.get("note") else 0 for s in clean)
            foot = name_pt * 1.5 + notes * note_pt * 1.3 + 10.0
            head = (name_pt * 1.5 + 14.0) if grouped else 6.0
            words = [
                max([ctx.measure.width_pt(str(s.get("name") or ""), name_pt, weight=heft, family=face)]
                    + [ctx.measure.width_pt(t, note_pt, weight=heft, family=face) for t in str(s.get("note") or "").split("\n")])
                for s in clean
            ]
            gap = min(34.0, wide * 0.05)
            fixed = {"stack": 40.0, "node": 46.0, "box": 64.0}
            room = tall - foot - head
            counts = [s["count"] for s in clean if s["shape"] == "dots"]

            def _widths(n_rows: int) -> tuple[list[float], float]:
                spare = wide - gap * (len(clean) - 1) - sum(
                    max(fixed[s["shape"]], w) for s, w in zip(clean, words, strict=True) if s["shape"] != "dots")
                cols = sum(math.ceil(c / n_rows) for c in counts)
                pitch = min((spare - 14.0 * len(counts)) / max(cols, 1), (room - 14.0) / n_rows, 26.0)
                return [max(math.ceil(s["count"] / n_rows) * pitch + 14.0, w) if s["shape"] == "dots"
                        else max(fixed[s["shape"]], w) for s, w in zip(clean, words, strict=True)], pitch

            tries = [rows] if rows else list(range(2, 61))
            fits = [(p, n) for n in tries for w, p in [_widths(n)] if sum(w) + gap * (len(clean) - 1) <= wide + 0.5 and p > 0]
            pitch, n_rows = max(fits) if fits else (_widths(tries[-1])[1], tries[-1])
            widths, _ = _widths(n_rows)
            if not fits:
                ctx.issues.append({"rule": "mechanism_too_wide", "severity": "warning",
                                   "message": "The stages and their names do not fit side by side.",
                                   "fix_hint": "Shorten names and notes, drop a stage, or use a landscape poster."})
            slack = max(0.0, wide - sum(widths) - gap * (len(clean) - 1))
            join = gap + min(slack / max(len(clean) - 1, 1), 40.0)
            left = (wide - sum(widths) - join * (len(clean) - 1)) / 2
            deep = min(room, n_rows * pitch + 14.0) if counts else min(room, 90.0)
            mid = foot + room / 2
            low, high = mid - deep / 2, mid + deep / 2
            ink = {"color": theme.ink, "linewidth": 1.0, "zorder": 4}
            spans: list[tuple[float, float, float, float]] = []
            for s, w in zip(clean, widths, strict=True):
                cx = left + w / 2
                tint = theme.accent_colors[tints[s["color"]]] if s.get("color") else theme.muted
                live, dead = theme.accent_colors[0], theme.accent_colors[1]
                body = w
                if s["shape"] == "dots":
                    cols = math.ceil(s["count"] / n_rows)
                    body = cols * pitch + 14.0
                    x0, y1 = cx - cols * pitch / 2, mid + n_rows * pitch / 2
                    order = np.arange(s["count"])
                    dx = x0 + (order // n_rows + 0.5) * pitch + rng.normal(0, 0.045 * pitch, s["count"])
                    dy = y1 - (order % n_rows + 0.5) * pitch + rng.normal(0, 0.045 * pitch, s["count"])
                    shown = np.ones(s["count"], dtype=bool)
                    shown[s["lit"] + s["off"]] = False
                    dot = (0.56 * pitch) ** 2
                    ax.scatter(dx[shown], dy[shown], s=dot, color=tint, linewidths=0, alpha=0.88, zorder=3)
                    if s["lit"]:
                        ax.scatter(dx[s["lit"]], dy[s["lit"]], s=dot * 2.4, color=live, linewidths=0, zorder=4)
                    for k in s["off"]:
                        ax.scatter(dx[k], dy[k], s=dot * 2.4, facecolors=theme.background, edgecolors=dead, linewidths=1.0, zorder=4)
                        r = 0.42 * pitch
                        for sign in (-1, 1):
                            _pen(ax, rng, [(dx[k] - r, dy[k] - sign * r), (dx[k] + r, dy[k] + sign * r)], wobble=0.4,
                                 color=dead, linewidth=0.9, zorder=5)
                    a, b, c, d = cx - body / 2, cx + body / 2, low, high
                    _pen(ax, rng, [(a, c), (b, c), (b, d), (a, d), (a, c)], **ink)
                elif s["shape"] == "stack":
                    body, n = 38.0, s["count"]
                    slab = min(13.0, deep / n)
                    a, b, c, d = cx - 19.0, cx + 19.0, mid - n * slab / 2, mid + n * slab / 2
                    for k in range(n):
                        y0 = d - (k + 1) * slab + 1.4
                        fill = live if k in s["lit"] else theme.context_fill
                        ax.add_patch(Polygon([(a, y0), (b, y0), (b, y0 + slab - 2.8), (a, y0 + slab - 2.8)], closed=True,
                                             facecolor=fill, edgecolor="none", alpha=1.0 if k in s["lit"] else 0.5, zorder=2))
                        _pen(ax, rng, [(a, y0), (b, y0), (b, y0 + slab - 2.8), (a, y0 + slab - 2.8), (a, y0)], wobble=0.6,
                             color=theme.ink, linewidth=0.8, zorder=4)
                else:
                    half = 21.0 if s["shape"] == "node" else 17.0
                    body = 42.0 if s["shape"] == "node" else max(60.0, ctx.measure.width_pt(str(s.get("text") or ""), name_pt, weight=heft, family=face) + 18.0)
                    a, b, c, d = cx - body / 2, cx + body / 2, mid - half, mid + half
                    if s["shape"] == "node":
                        turn = np.linspace(0, 2 * np.pi, 60)
                        ax.fill(cx + half * np.cos(turn), mid + half * np.sin(turn), color=theme.context_fill, alpha=0.6, linewidth=0, zorder=2)
                        for _ in range(2):
                            r = half + 0.5 * np.sin(turn * 2 + rng.uniform(0, 6)) + rng.normal(0, 0.4)
                            ax.plot(cx + r * np.cos(turn), mid + r * np.sin(turn), **ink)
                    else:
                        ax.fill([a, b, b, a], [c, c, d, d], color=theme.context_fill, alpha=0.5, linewidth=0, zorder=2)
                        _pen(ax, rng, [(a, c), (b, c), (b, d), (a, d), (a, c)], **ink)
                    ax.text(cx, mid, _plain(str(s.get("text") or ""), theme), ha="center", va="center", fontsize=name_pt,
                            color=theme.ink, zorder=6, **hand)
                spans.append((a, b, c, d))
                y = low - 8.0
                if s.get("name"):
                    ax.text(cx, y, _plain(str(s["name"]), theme), ha="center", va="top", fontsize=name_pt,
                            color=ctx.text_color(tint) if s.get("color") else theme.ink, zorder=6, **hand)
                y -= name_pt * 1.4
                for line in str(s["note"]).split("\n") if s.get("note") else ():
                    ax.text(cx, y, _plain(line, theme), ha="center", va="top", fontsize=note_pt, color=theme.muted, zorder=6, **hand)
                    y -= note_pt * 1.3
                left += w + join
            for (_, a, _, _), (b, _, _, _) in itertools.pairwise(spans):
                _pen(ax, rng, [(a + 5.0, mid), (b - 5.0, mid)], wobble=0.7, **ink)
                for sign in (-1, 1):
                    _pen(ax, rng, [(b - 11.0, mid + sign * 4.0), (b - 5.0, mid)], wobble=0.4, **ink)
            for caption, members in itertools.groupby(range(len(clean)), key=lambda i: clean[i].get("group")):
                if not caption:
                    continue
                block = list(members)
                a, b = spans[block[0]][0] - 9.0, spans[block[-1]][1] + 9.0
                c, d = low - 5.0, high + 8.0
                _pen(ax, rng, [(a, c), (b, c), (b, d), (a, d), (a, c)], wobble=0.6, color=theme.axis, linewidth=0.7,
                     dashes=(5, 3), dash_capstyle="butt", zorder=1)
                ax.text((a + b) / 2, d + 4.0, _plain(str(caption), theme), ha="center", va="bottom", fontsize=name_pt,
                        color=theme.muted, zorder=6, **hand)

        return _finish

    return Panel(
        kind="iconic.mechanism", title=title, label=label, unit=unit,
        spec=_base_spec(title, label, unit, stages=_jsonable([dict(s) for s in stages]),
                        **_keep(per=per, per_label=per_label, rows=rows, fmt=fmt)),
        facts=facts, describe=f"Hand-drawn diagram of {len(clean)} stages" + (f" ({label})" if label else ""),
        alt_facts=facts, quantities=quantities, stretch=True,
        _height_mm=lambda w, _m, _s, _t: max(46.0, 0.42 * w), _draw=_draw,
    )


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def _register() -> None:
    from ._explain.layout import _BUILDERS, register_kind

    for name, builder, positional in (
        ("iconic.stripes", stripes, ("rows",)),
        ("iconic.starfield", starfield, ("x", "y")),
        ("iconic.strata", strata, ("layers",)),
        ("iconic.relay", relay, ("steps", "end")),
        ("iconic.coil", coil, ("points",)),
        ("iconic.mechanism", mechanism, ("stages",)),
    ):
        if name not in _BUILDERS:
            register_kind(name, builder, positional=positional)


_register()
