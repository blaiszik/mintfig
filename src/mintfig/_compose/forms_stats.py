"""Forms for measured groups, curves and outcomes, with their statistics computed and named."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.patches import Polygon, Rectangle

from . import stats as st
from .engine import Form, Frame
from .looks import AXIS, INK, MUTED, lighten, mix
from .marks import brackets, category_ticks, end_labels, hairline, point_labels, swarm, unit_label
from .registry import Fields, as_array, fail, form, num

XY = {
    "x_label": "x-axis title",
    "y_label": "y-axis title",
    "x_unit": "unit of x",
    "unit": "unit of the measured value",
    "label": "what is measured (same as y_label)",
}
N_OF = {"n_of": "what one observation is, for the legend: 'mice', 'cells from 3 cultures'"}
INTERVAL_NOTE = "ci95 (default), sd or sem"


def _ylab(f: Fields, fallback: str | None = None) -> str | None:
    return unit_label(f.text("y_label") or f.text("label") or fallback, f.text("unit"))


def _xlab(f: Fields, fallback: str | None = None) -> str | None:
    return unit_label(f.text("x_label") or fallback, f.text("x_unit"))


def _slots(names: Sequence[str]) -> float:
    """Width (mm) at which names set under an axis can wrap at their spaces instead of tilting."""
    word = max(len(w) for n in names for w in str(n).split() or [""])
    return max(30.0, min(13.0 + len(names) * (1.18 * word + 1.6), 110.0))


def _lower(s: str) -> str:
    """Lower-case a label's first letter mid-sentence, unless it is an acronym or a symbol."""
    return s if len(s) < 3 or not s[1].islower() or not s[0].isalpha() else s[0].lower() + s[1:]


def _pretty(name: str | None) -> str | None:
    return None if name is None else name.replace("_", " ").strip().capitalize() if name.islower() else name


def _n_text(sizes: Mapping[str, int], noun: str | None) -> str:
    noun = f" {noun}" if noun else ""
    vals = list(sizes.values())
    if len(set(vals)) == 1:
        return f"n = {vals[0]:,}{noun}" + (" per group" if len(vals) > 1 else "")
    return "n = " + ", ".join(f"{v:,} ({k})" for k, v in sizes.items()) + noun


def _pairs(f: Fields, names: Sequence[str]) -> list[tuple[str, str]]:
    want = f.get("compare")
    if want is None or want is False or want == []:
        return []
    if want is True:
        want = [[a, b] for i, a in enumerate(names) for b in names[i + 1 :]] if len(names) <= 3 else [[names[0], b] for b in names[1:]]
    elif isinstance(want, str):
        if want not in names:
            raise fail(f"{f.info.name}: compare={want!r} is not a group.", f"Groups: {', '.join(names)}.")
        want = [[want, b] for b in names if b != want]
    out = []
    for pair in want:
        a, b = (str(p) for p in pair)
        for g in (a, b):
            if g not in names:
                raise fail(f"{f.info.name}: compare names {g!r}, which is not a group.", f"Groups: {', '.join(names)}.")
        out.append((a, b))
    return out


def _small_n(form: Form, sizes: Mapping[str, int]) -> None:
    few = [k for k, v in sizes.items() if v < 3]
    if few:
        form.issues.append(
            {
                "rule": "small_n", "severity": "warning", "blocks_ship": False,
                "message": f"{', '.join(few)} has fewer than 3 observations; an interval or P value there means little.",
                "fix_hint": "Show the points alone, or collect more replicates.",
            }
        )  # fmt: skip


def _tests(groups: dict[str, np.ndarray], pairs: list[tuple[str, str]], test: str, form_name: str) -> list[st.Test]:
    if not pairs:
        return []
    small = [g for p in pairs for g in p if groups[g].size < 2]
    if small:
        raise fail(f"{form_name}: {small[0]!r} has one observation, so it cannot be tested.", "Drop compare= or add replicates.")
    try:
        return st.compare_groups(groups, pairs, test)
    except ValueError as exc:
        raise fail(f"{form_name}: {exc}.", "Use test='welch', or give paired observations in the same order.") from exc


def _test_sentence(tests: Sequence[st.Test]) -> list[str]:
    return [f"P values from {tests[0].described}"] if tests else []


# --------------------------------------------------------------------------- #
# groups: raincloud
# --------------------------------------------------------------------------- #


@form(
    "groups",
    "How does a measured value differ between conditions? (raw points, distribution, exact P)",
    {
        "groups": "{condition: [observations]}",
        "group": "column of condition names (with data=)", "value": "column of observations (with data=)",
        "compare": "pairs to test [[a, b], ...], one control name to test all others against, or true",
        "test": "welch (default), mannwhitney or paired; several pairs are Holm corrected",
        "center": "mean (default) or median", "interval": INTERVAL_NOTE,
        "style": "auto, points, or cloud (half violin beside the points)",
        "log": "logarithmic value axis", "zero": "start the axis at zero", "reference": "a horizontal reference value",
        **{k: XY[k] for k in ("y_label", "label", "unit", "x_label")}, **N_OF,
    },
    aliases=("distribution", "raincloud"),
)  # fmt: skip
def groups(f: Fields) -> Form:
    data = f.groups()
    names = list(data)
    center = f.choice("center", ("mean", "median"), "mean")
    kind = f.choice("interval", tuple(st.INTERVALS), "ci95")
    log = f.flag("log")
    if log and any((v <= 0).any() for v in data.values()):
        raise fail("groups: log=true needs positive values.", "Drop log=, or remove zero and negative values.")
    n_min = min(v.size for v in data.values())
    style = f.choice("style", ("auto", "points", "cloud"), "auto")
    cloud = style == "cloud" or (style == "auto" and n_min >= 10)
    tests = _tests(data, _pairs(f, names), f.choice("test", st.TESTS, "welch"), "groups")
    fwd = np.log10 if log else (lambda v: np.asarray(v, float))
    back = (lambda v: 10**v) if log else (lambda v: v)
    ylab = _ylab(f, _pretty(f.name_of("value")))

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        every = np.concatenate([fwd(v) for v in data.values()])
        lo, hi = float(every.min()), float(every.max())
        pad = 0.06 * ((hi - lo) or 1.0)
        base = 0.0 if f.flag("zero") and lo > 0 and not log else lo - pad
        ax.set_xlim(-0.55, len(names) - 0.4 if cloud else len(names) - 0.45)
        if log:
            ax.set_yscale("log")
        ax.set_ylim(back(base), back(hi + pad))
        grid = np.linspace(lo, hi, 240)
        dens = {k: st.kde(fwd(v), grid) for k, v in data.items()} if cloud else {}
        peak = max((d.max() for d in dens.values()), default=1.0)
        n_max = max(v.size for v in data.values())
        dot = float(np.clip(1.5 - 0.0028 * n_max, 0.65, 1.5)) if cloud else 1.7
        for i, (k, v) in enumerate(data.items()):
            c = fr.color(k)
            dark = mix(c, "#101418", 0.25)
            if cloud:
                keep = (grid >= fwd(v).min()) & (grid <= fwd(v).max())  # never a density beyond the data
                wide = dens[k][keep] / peak * 0.36
                shape = np.concatenate([[i + 0.12], i + 0.12 + wide, [i + 0.12]])
                ys = back(np.concatenate([[grid[keep][0]], grid[keep], [grid[keep][-1]]]))
                ax.fill(shape, ys, facecolor=lighten(c, 0.55), edgecolor=c, lw=0.6, zorder=2, joinstyle="round")
                m, a, b = (float(np.median(v)), *map(float, np.percentile(v, [25, 75]))) if center == "median" else st.mean_interval(v, kind)
                ax.plot([i + 0.035] * 2, [a, b], color=INK, lw=1.5, solid_capstyle="round", zorder=6)
                ax.plot([i + 0.035], [m], "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=7)
            else:
                m, a, b = (float(np.median(v)), *map(float, np.percentile(v, [25, 75]))) if center == "median" else st.mean_interval(v, kind)
                ax.plot([i - 0.24, i + 0.24], [m, m], color=INK, lw=1.2, solid_capstyle="butt", zorder=6)
                if v.size > 1:
                    ax.plot([i, i], [a, b], color=INK, lw=0.8, zorder=6)
                    for q in (a, b):
                        ax.plot([i - 0.07, i + 0.07], [q, q], color=INK, lw=0.8, zorder=6)
            dots = ax.scatter(np.full(v.size, i, float), v, s=(dot * 72 / 25.4) ** 2 * 0.82, color=c if v.size > 60 else lighten(c, 0.12),
                              alpha=0.85 if v.size < 80 else 0.65, linewidths=0.35 if v.size < 200 else 0.0, edgecolors="white" if cloud else dark, zorder=4)  # fmt: skip

            def spread(dots: Any = dots, v: np.ndarray = v, i: int = i) -> None:
                w, h = fr.mm_size(ax)
                x0, x1 = ax.get_xlim()
                y0, y1 = (float(fwd(q)) for q in ax.get_ylim())
                per_x = (x1 - x0) / w
                room = (0.21 if cloud else 0.3) / per_x
                off = swarm(fwd(v), room, dot * 0.94, (y1 - y0) / h) * per_x
                mid = i - 0.045 - 0.21 - 0.02 if cloud else i
                dots.set_offsets(np.column_stack([mid + off, v]))

            fr.finish(spread, late=True)
        if f.get("reference") is not None:
            hairline(ax, y=float(f.get("reference")))
        fr.style_axes(ax, x=f.text("x_label"), y=ylab)
        ax.tick_params(axis="x", length=0, pad=3)
        category_ticks(fr, ax, names)
        if tests:
            brackets(fr, ax, tests, {k: float(i) for i, k in enumerate(names)}, float(back(hi)))

    sizes = {k: int(v.size) for k, v in data.items()}
    mid = {k: float(np.median(v) if center == "median" else v.mean()) for k, v in data.items()}
    unit = f.text("unit")
    what = (f.text("y_label") or f.text("label") or _pretty(f.name_of("value")) or "Measured value")
    shown = "medians with interquartile ranges" if center == "median" else f"means with {st.INTERVALS[kind]}"
    out = Form(
        "groups", draw, least_w=_slots(names), aspect=float(np.clip(0.30 * len(names) + 0.35, 0.62, 2.4)), title=f.text("title"), entities=names,
        legend=[f"{what} in {_and(names)}. Points are individual observations; " + ("white circles and bars" if cloud else "horizontal lines and whiskers")
                + f" show {shown}" + ("; shaded curves are kernel densities" if cloud else "") + f" ({_n_text(sizes, f.text('n_of'))})", *_test_sentence(tests)],
        facts=[f"{k}: {center} {num(m)}{' ' + unit if unit else ''} (n = {sizes[k]})" for k, m in mid.items()]
        + [f"{t.a} vs {t.b}: {st.format_p(t.p)}, {t.described}" for t in tests],
        quantities=[{"name": what, "value": m, "unit": unit, "item": k, "aliases": [center]} for k, m in mid.items()] + _contrasts(mid, what),
    )  # fmt: skip
    _small_n(out, sizes)
    return out


def _contrasts(level: Mapping[str, float], what: str) -> list[dict[str, Any]]:
    """Percent changes and ratios between items, so a headline's "a third" can be checked."""
    out = []
    items = list(level.items())
    for i, (a, va) in enumerate(items[:8]):
        for b, vb in items[i + 1 : 8]:
            for (p, vp), (q, vq) in (((a, va), (b, vb)), ((b, vb), (a, va))):
                if vp:
                    out.append({"name": what, "value": 100 * (vq - vp) / abs(vp), "unit": "%", "item": q, "aliases": [f"{q} vs {p}"], "how": "relative"})
                    if vq / vp > 0:
                        out.append({"name": what, "value": vq / vp, "item": q, "aliases": [f"{q} vs {p}"], "how": "ratio"})
    return out


def _and(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------- #
# lines
# --------------------------------------------------------------------------- #


@form(
    "lines",
    "How does a value change along time, dose, distance or steps? (replicates become means with intervals)",
    {
        "x": "x values, or their column", "series": "{name: [y at each x]}; a y may itself be a list of replicates",
        "y": "column of values (with data=)", "group": "column of series names (with data=)",
        "band": "{name: [[lower], [upper]]} when intervals are already computed", "band_label": "what band= shows",
        "interval": INTERVAL_NOTE + ", computed from replicates",
        "log_x": "logarithmic x", "log_y": "logarithmic y", "markers": "true, false or auto",
        "events": "[[x, 'label'], ...] vertical markers", "regions": "[[x0, x1, 'label'], ...] shaded spans",
        "reference": "a horizontal reference value", "fill": "shade the area under a single series",
        "x_lim": "[low, high]", "y_lim": "[low, high]", **XY, **N_OF,
    },
    aliases=("trend", "curves"),
)  # fmt: skip
def lines(f: Fields) -> Form:
    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
    kind = f.choice("interval", tuple(st.INTERVALS), "ci95")
    reps = 0
    raw = f.get("series")
    if isinstance(raw, Mapping):
        x = f.column("x")
        assert x is not None
        for k, ys in raw.items():
            ys = list(ys) if not isinstance(ys, str) else f.table.get(ys, as_array([ys])).tolist()
            if len(ys) != x.size:
                raise fail(f"lines: series {k!r} has {len(ys)} values for {x.size} x positions.", "Give one value (or one list of replicates) per x; use null for gaps.")
            if any(isinstance(v, (list, tuple, np.ndarray)) for v in ys):
                stat = [st.mean_interval(as_array(v if isinstance(v, (list, tuple, np.ndarray)) else [v]), kind) for v in ys]
                reps = max(reps, max(len(v) for v in ys if isinstance(v, (list, tuple, np.ndarray))))
                m, a, b = (np.array(q, float) for q in zip(*stat, strict=True))
                series[str(k)] = (x, m, a, b)
            else:
                series[str(k)] = (x, as_array(ys), None, None)
    else:
        x = f.column("x", ("time", "t", "step", "epoch", "dose", "distance", "day", "hour", "year"))
        g = f.column("group", ("condition", "series", "treatment", "variant", "genotype", "arm", "method", "model"), need=False, numeric=False)
        y = f.column("y", ("value", "mean", "signal", "response", "measurement"), need=False)
        assert x is not None
        if y is None:
            xname = f.name_of("x", ("time", "t", "step", "epoch", "dose", "distance", "day", "hour", "year"))
            wide = {k: c for k, c in f.table.items() if c.dtype != object and k != xname}
            if not wide:
                raise fail("lines needs y values.", 'Pass series={name: [...]}, or data= with y="<column>".', "missing_argument")
            series = {k: (x, c, None, None) for k, c in wide.items()}
        else:
            keys = list(dict.fromkeys(g)) if g is not None else [f.text("label") or f.name_of("y") or "value"]
            for k in keys:
                sel = g == k if g is not None else np.ones(x.size, bool)
                ux = np.unique(x[sel & np.isfinite(x)])
                cells = [y[sel & (x == u)] for u in ux]
                r = max(c.size for c in cells)
                if r > 1:
                    reps = max(reps, r)
                    m, a, b = (np.array(q, float) for q in zip(*(st.mean_interval(c, kind) for c in cells), strict=True))
                    series[k] = (ux, m, a, b)
                else:
                    series[k] = (ux, np.array([c[0] for c in cells]), None, None)
    for k, lims in (f.get("band") or {}).items():
        if k not in series:
            raise fail(f"lines: band names {k!r}, which is not a series.", f"Series: {', '.join(series)}.")
        xs, ys, _, _ = series[k]
        lo, hi = (as_array(v) for v in lims)
        if lo.size != xs.size or hi.size != xs.size:
            raise fail(f"lines: band for {k!r} must have {xs.size} lower and upper values.", "Give [[lower at each x], [upper at each x]].")
        series[k] = (xs, ys, lo, hi)
    names = list(series)
    many = len(names) > 8
    xlab = _xlab(f, _pretty(f.name_of("x", ("time", "t", "step", "epoch", "dose", "distance"))))
    ylab = _ylab(f, _pretty(f.name_of("y", ("value",))))

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        for x0, x1, *text in f.get("regions") or []:
            ax.axvspan(float(x0), float(x1), color="#EEF1F4", lw=0, zorder=0)
            if text:
                ax.text((float(x0) + float(x1)) / 2, 0.985, str(text[0]), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=fr.sizes.small, color=MUTED)
        longest = max(v[0].size for v in series.values())
        mark = f.get("markers", "auto")
        mark = longest <= 14 if mark == "auto" else bool(mark)
        ramp = fr.look.field(np.linspace(0.12, 0.78, len(names))) if many else None
        for i, (k, (xs, ys, lo, hi)) in enumerate(series.items()):
            c = ramp[i] if ramp is not None else fr.color(k)
            quiet = bool(fr.focus) and k not in fr.focus and k != fr.control
            z = 3 if quiet else 5 if k in fr.focus else 4
            if lo is not None and hi is not None:
                ax.fill_between(xs, lo, hi, color=c, alpha=0.10 if quiet else 0.17, lw=0, zorder=z - 2)
            if f.flag("fill") and len(names) == 1:
                ax.fill_between(xs, ys, min(0.0, float(np.nanmin(ys))), color=lighten(c, 0.72), lw=0, zorder=1)
            ax.plot(xs, ys, color=c, lw=fr.sizes.line * (0.85 if quiet else 1.1), zorder=z, marker="o" if mark else None,
                    ms=2.9, mfc="white", mec=c, mew=0.8, label=k, clip_on=not mark)  # fmt: skip
        if f.flag("log_x"):
            ax.set_xscale("log")
        if f.flag("log_y"):
            ax.set_yscale("log")
        ax.margins(x=0.0 if not mark else 0.015, y=0.06)
        if f.get("x_lim"):
            ax.set_xlim(*map(float, f.get("x_lim")))
        if f.get("y_lim"):
            ax.set_ylim(*map(float, f.get("y_lim")))
        for ex, *text in f.get("events") or []:
            hairline(ax, x=float(ex))
            if text:
                ax.annotate(str(text[0]), (float(ex), 1.0), xycoords=ax.get_xaxis_transform(), xytext=(2.5, -1), textcoords="offset points",
                            ha="left", va="top", fontsize=fr.sizes.small, color=MUTED)  # fmt: skip
        if f.get("reference") is not None:
            hairline(ax, y=float(f.get("reference")))
        fr.style_axes(ax, x=xlab, y=ylab)
        if len(names) > 1:
            ends = []
            for i, (k, (_, ys, _, _)) in enumerate(series.items()):
                ok = np.nonzero(np.isfinite(ys))[0]
                from matplotlib.colors import to_hex

                from .looks import readable

                ends.append((float(ys[ok[-1]]) if ok.size else 0.0, k, readable(to_hex(ramp[i])) if ramp is not None else fr.ink_of(k)))
            end_labels(fr, ax, ends)

    what = f.text("y_label") or f.text("label") or _pretty(f.name_of("y", ("value",))) or "Value"
    against = _lower((f.text("x_label") or _pretty(f.name_of("x", ("time", "step"))) or "x").strip())
    unit = f.text("unit")
    last = {k: float(v[1][np.isfinite(v[1])][-1]) for k, v in series.items() if np.isfinite(v[1]).any()}
    banded = any(v[2] is not None for v in series.values())
    shade = f.text("band_label") if f.get("band") else f"{st.INTERVALS[kind]} of the mean" if kind == "ci95" else st.INTERVALS[kind]
    say = f"{what} against {against}" + (f" for {_and(names)}" if 1 < len(names) <= 4 else "")
    if reps:
        say += f". Lines are means and shading shows {shade} (n = {reps}{' ' + f.text('n_of') if f.get('n_of') else ' replicates'} per point)"
    elif banded:
        say += f". Shading shows {shade or 'the supplied interval'}"
    out = Form(
        "lines", draw, aspect=1.45, title=f.text("title"), entities=[] if many else names, legend=[say],
        facts=[f"{k}: ends at {num(v)}{' ' + unit if unit else ''}" for k, v in list(last.items())[:8]],
        quantities=[{"name": what, "value": v, "unit": unit, "item": k, "aliases": ["final", "end"]} for k, v in last.items()]
        + [{"name": what, "value": float(np.nanmax(v[1])), "unit": unit, "item": k, "aliases": ["peak", "maximum"]} for k, v in series.items()]
        + _contrasts(last, what),
    )  # fmt: skip
    if f.get("band") and not f.get("band_label"):
        out.issues.append(_unlabelled("lines", "band_label"))
    return out


def _unlabelled(kind: str, arg: str) -> dict[str, Any]:
    return {
        "rule": "interval_unlabelled", "severity": "error", "blocks_ship": True,
        "message": f"{kind}: the supplied interval is not named, so a reader cannot tell s.d. from a confidence interval.",
        "fix_hint": f'Pass {arg}="95% CI" (or what it is).',
    }  # fmt: skip


# --------------------------------------------------------------------------- #
# bars
# --------------------------------------------------------------------------- #


@form(
    "bars",
    "How large is a total, rate or count per category? (bars from zero, replicates drawn on top)",
    {
        "values": "{category: number | [replicates]} or {category: {series: number | [replicates]}}",
        "name": "column of categories (with data=)", "value": "column of values (with data=)", "group": "column of series (with data=)",
        "error": "{category: half-width or [low, high]} when intervals are already computed", "error_label": "what error= shows",
        "compare": "pairs to test, a control name, or true (needs replicates)", "test": "welch (default), mannwhitney or paired",
        "interval": INTERVAL_NOTE, "sort": "true orders bars by size", "horizontal": "true, false or auto",
        "reference": "a reference value", **{k: XY[k] for k in ("y_label", "label", "unit", "x_label")}, **N_OF,
    },
    aliases=("compare",),
)  # fmt: skip
def bars(f: Fields) -> Form:
    raw = f.get("values")
    kind = f.choice("interval", tuple(st.INTERVALS), "ci95")
    nested: dict[str, dict[str, np.ndarray]] = {}
    if raw is None:
        cat = f.column("name", ("category", "item", "method", "model", "condition"), numeric=False)
        val = f.column("value", ("y", "score", "count", "mean"))
        grp = f.column("group", ("series",), need=False, numeric=False)
        assert cat is not None and val is not None
        for i in range(cat.size):
            nested.setdefault(str(cat[i]), {}).setdefault(str(grp[i]) if grp is not None else "", []).append(float(val[i]))  # type: ignore[union-attr, arg-type]
        nested = {k: {s: as_array(v) for s, v in d.items()} for k, d in nested.items()}
    elif isinstance(raw, Mapping):
        for k, v in raw.items():
            inner = v if isinstance(v, Mapping) else {"": v}
            nested[str(k)] = {str(s): as_array(q if isinstance(q, (list, tuple, np.ndarray)) else [q]) for s, q in inner.items()}
    if not nested:
        raise fail("bars needs values.", 'e.g. values={"Control": [4.1, 3.9, 4.4], "Treated": [6.0, 6.3, 5.8]}.', "missing_argument")
    series = list(dict.fromkeys(s for d in nested.values() for s in d))
    plain = series == [""]
    if f.flag("sort"):
        nested = dict(sorted(nested.items(), key=lambda kv: -float(np.nanmean(kv[1][series[0]])) if series[0] in kv[1] else 0.0))
    cats = list(nested)
    given = {str(k): v for k, v in (f.get("error") or {}).items()}
    replicated = any(v.size > 1 for d in nested.values() for v in d.values())
    flat = {k: d[""] for k, d in nested.items()} if plain else {}
    tests = _tests(flat, _pairs(f, cats), f.choice("test", st.TESTS, "welch"), "bars") if plain and f.get("compare") else []
    wants = f.get("horizontal", "auto")
    horizontal = (plain and not tests and (len(cats) > 6 or max(map(len, cats)) > 14)) if wants == "auto" else bool(wants)
    ylab = _ylab(f, _pretty(f.name_of("value")))

    def stat(k: str, v: np.ndarray) -> tuple[float, float, float]:
        if k in given:
            e = given[k]
            m = float(np.nanmean(v))
            return (m, float(e[0]), float(e[1])) if isinstance(e, (list, tuple)) else (m, m - float(e), m + float(e))
        return st.mean_interval(v, kind)

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        n = len(series)
        width = 0.66 if n == 1 else 0.8 / n
        top = 0.0
        for i, k in enumerate(cats):
            for j, s in enumerate(series):
                if s not in nested[k]:
                    continue
                v = nested[k][s]
                m, a, b = stat(k, v)
                at = i + (j - (n - 1) / 2) * width
                c = fr.color(s if not plain else k, fr.plain)
                rep = v.size > 1
                face = lighten(c, 0.5) if rep else c
                draw_bar = ax.barh if horizontal else ax.bar
                draw_bar(at, m, width * (0.92 if n > 1 else 1), color=face, edgecolor=c if rep else "none", linewidth=0.7 if rep else 0, zorder=2)
                if b > a:
                    xy = ([a, b], [at, at]) if horizontal else ([at, at], [a, b])
                    ax.plot(*xy, color=INK, lw=0.85, zorder=5, solid_capstyle="butt")
                if rep:
                    jit = (np.arange(v.size) - (v.size - 1) / 2) / max(v.size, 5) * width * 0.75
                    pos = (v, at + jit) if horizontal else (at + jit, v)
                    ax.scatter(*pos, s=7, color=c, edgecolors="white", linewidths=0.4, zorder=6)
                elif horizontal and plain:
                    ax.annotate(num(m), (max(m, b), at), xytext=(2.5, 0), textcoords="offset points", va="center", ha="left", fontsize=fr.sizes.tick)
                top = max(top, b, float(np.nanmax(v)))
        low = min(0.0, min(float(np.nanmin(v)) for d in nested.values() for v in d.values()))
        lab = f.text("x_label")
        if horizontal:
            ax.set_ylim(len(cats) - 0.45, -0.55)
            ax.set_yticks(range(len(cats)), cats)
            ax.set_xlim(low * 1.06, top * 1.04)
            fr.style_axes(ax, x=ylab, y=lab)
            ax.tick_params(axis="y", length=0, pad=3)
        else:
            ax.set_xlim(-0.6, len(cats) - 0.4)
            ax.set_ylim(low * 1.06, top * 1.05)
            fr.style_axes(ax, x=lab, y=ylab)
            ax.tick_params(axis="x", length=0, pad=3)
            category_ticks(fr, ax, cats)
        if low < 0:
            (ax.axvline if horizontal else ax.axhline)(0, color=AXIS, lw=fr.sizes.axis, zorder=3)
        if f.get("reference") is not None:
            hairline(ax, **({"x": float(f.get("reference"))} if horizontal else {"y": float(f.get("reference"))}))
        if not plain:
            series_key(fr, ax, [(s, fr.color(s)) for s in series])
        if tests:
            brackets(fr, ax, tests, {k: float(i) for i, k in enumerate(cats)}, top)

    what = f.text("y_label") or f.text("label") or _pretty(f.name_of("value")) or "Value"
    unit = f.text("unit")
    level = {(k if plain else f"{s}, {k}"): float(np.nanmean(v)) for k, d in nested.items() for s, v in d.items()}
    sizes = {k: int(v.size) for k, d in nested.items() for v in d.values()}
    say = f"{what} for {_and(cats) if len(cats) <= 6 else f'{len(cats)} categories'}" + ("" if plain else f", by {_and(series)}")
    if replicated:
        say += f". Bars are means, points are individual observations and lines show {st.INTERVALS[kind]} ({_n_text(sizes, f.text('n_of'))})"
    elif given:
        say += f". Lines show {f.text('error_label') or 'the supplied intervals'}"
    out = Form(
        "bars", draw, least_w=30.0 if horizontal else _slots(cats), aspect=(0.9 if len(cats) > 8 else 1.2) if horizontal else float(np.clip(0.2 * len(cats) * max(1.0, 0.6 * len(series)) + 0.45, 0.6, 2.4)),
        title=f.text("title"), entities=cats if plain and len(cats) <= 6 else [s for s in series if s],
        legend=[say, *_test_sentence(tests)],
        facts=[f"{k}: {num(v)}{' ' + unit if unit else ''}" for k, v in list(level.items())[:10]] + [f"{t.a} vs {t.b}: {st.format_p(t.p)}, {t.described}" for t in tests],
        quantities=[{"name": what, "value": v, "unit": unit, "item": k} for k, v in level.items()] + _contrasts(level, what),
    )  # fmt: skip
    if given and not f.get("error_label"):
        out.issues.append(_unlabelled("bars", "error_label"))
    if replicated:
        _small_n(out, sizes)
    return out


def series_key(fr: Frame, ax: Any, items: Sequence[tuple[str, str]], *, lift: float = 0.0) -> None:
    """A one-line key above the axes (``lift`` mm higher): a colour chip and a name per series."""

    def put() -> list[Any]:
        w, h = fr.mm_size(ax)
        fs = fr.sizes.tick
        x, y, out = 0.0, 1 + (2.6 + lift) / h, []
        for name, c in items:
            tw, th = fr.text_mm(name, fs)
            if x > 0 and x + 2.6 + tw > w + 1:
                x, y = 0.0, y + (th + 0.8) / h
            chip = Rectangle((x / w, y - 0.75 / h), 1.7 / w, 1.5 / h, transform=ax.transAxes, facecolor=c, lw=0, clip_on=False)
            ax.add_patch(chip)
            out += [chip, ax.text((x + 2.5) / w, y, name, transform=ax.transAxes, fontsize=fs, va="center", ha="left")]
            x += 2.5 + tw + 3.0
        return out

    fr.finish(put)


# --------------------------------------------------------------------------- #
# scatter
# --------------------------------------------------------------------------- #


@form(
    "scatter",
    "How do two measurements relate? (fit with 95% band, r and P; parity; marginal densities)",
    {
        "x": "x values or column", "y": "y values or column", "group": "column or list of groups, coloured",
        "color": "column or list of numbers mapped to colour", "color_label": "colour bar title", "size": "column or list of numbers mapped to area",
        "names": "column or list of point names", "name_points": "names to print, or a count of extremes to print",
        "fit": "true draws a least-squares line with its 95% confidence band, r and P", "identity": "true draws y = x and reports error (parity plots)",
        "marginals": "true adds densities along both axes", "log_x": "logarithmic x", "log_y": "logarithmic y",
        "x_lim": "[low, high]", "y_lim": "[low, high]", **XY, "y_unit": "unit of y", **N_OF,
    },
    aliases=("relate", "parity"),
)  # fmt: skip
def scatter(f: Fields) -> Form:
    x = f.column("x", ("true", "observed", "reference"))
    y = f.column("y", ("predicted", "prediction", "pred"))
    assert x is not None and y is not None
    if x.size != y.size:
        raise fail(f"scatter: x has {x.size} values and y has {y.size}.", "Give one y per x.")
    grp = f.column("group", need=False, numeric=False)
    if grp is None and "group" not in f.spec:
        grp = None
    col = f.column("color", need=False) if f.get("color") is not None else None
    size = f.column("size", need=False) if f.get("size") is not None else None
    names = f.column("names", need=False, numeric=False) if f.get("names") is not None else None
    ok = np.isfinite(x) & np.isfinite(y)
    log_x, log_y = f.flag("log_x"), f.flag("log_y")
    if (log_x and (x[ok] <= 0).any()) or (log_y and (y[ok] <= 0).any()):
        raise fail("scatter: a logarithmic axis needs positive values.", "Drop log_x/log_y or remove values at or below zero.")
    tx, ty = (np.log10(x) if log_x else x), (np.log10(y) if log_y else y)
    cats = list(dict.fromkeys(grp[ok])) if grp is not None else []
    fit = st.linear_fit(tx[ok], ty[ok]) if f.flag("fit") else None
    identity = f.flag("identity")
    marg = f.flag("marginals")
    n = int(ok.sum())
    dense = n > 2500 and col is None and grp is None
    xlab = _xlab(f, _pretty(f.name_of("x")))
    ylab = unit_label(f.text("y_label") or f.text("label") or _pretty(f.name_of("y")), f.text("y_unit") or f.text("unit"))
    err = (y - x)[ok]
    who: list[int] = []
    want = f.get("name_points")
    if names is not None and want is not None:
        if isinstance(want, (int, float)) and not isinstance(want, bool):
            resid = np.abs(ty - (fit.line(tx) if fit else tx if identity else np.nanmean(ty)))
            who = [int(i) for i in np.argsort(-np.where(ok, resid, -1))[: int(want)]]
        else:
            lookup = {str(k): i for i, k in enumerate(names)}
            who = [lookup[str(w)] for w in ([want] if isinstance(want, str) else want) if str(w) in lookup]

    def draw(fr: Frame) -> None:
        trim = 7.5 if marg else 0.0
        ax = fr.axes(off=(0, 0, -trim, -trim))
        s = np.full(x.size, float(np.clip(900 / max(n, 1), 1.6, 13.0)))
        if size is not None:
            s = 3 + 60 * np.clip(size / np.nanmax(size), 0, 1)
        rng = np.random.default_rng(0)
        order = rng.permutation(np.nonzero(ok)[0])
        if size is not None:
            order = order[np.argsort(-s[order], kind="stable")]
        edge = {"edgecolors": "white", "linewidths": 0.35} if n < 600 else {"linewidths": 0}
        if col is not None:
            pts = ax.scatter(x[order], y[order], c=col[order], s=s[order], cmap=fr.look.field, zorder=3, **edge)
        elif dense:
            gx, gy = tx[order], ty[order]
            bins, ex, ey = np.histogram2d(gx, gy, bins=70)
            for _ in range(2):
                p = np.pad(bins, 1, mode="edge")
                bins = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2 * p[1:-1, 1:-1]) / 6
            d = bins[np.clip(np.searchsorted(ex, gx) - 1, 0, 69), np.clip(np.searchsorted(ey, gy) - 1, 0, 69)]
            up = np.argsort(d)
            pts = ax.scatter(x[order][up], y[order][up], c=np.sqrt(d[up]), s=1.8, cmap=fr.look.field, linewidths=0, zorder=3, rasterized=True)
        else:
            base = np.array([fr.color(g) for g in grp], dtype=object) if grp is not None else None
            c = base[order] if base is not None else fr.plain
            pts = ax.scatter(x[order], y[order], c=list(c) if base is not None else c, s=s[order], alpha=0.85 if n < 600 else 0.6, zorder=3, **edge)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.margins(0.05)
        if identity:
            lo = float(min(np.nanmin(x[ok]), np.nanmin(y[ok])))
            hi = float(max(np.nanmax(x[ok]), np.nanmax(y[ok])))
            pad = 0.04 * (hi - lo) if not (log_x or log_y) else 0.0
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, lw=0.8, dashes=(3, 2.2), zorder=2)
        if f.get("x_lim"):
            ax.set_xlim(*map(float, f.get("x_lim")))
        if f.get("y_lim"):
            ax.set_ylim(*map(float, f.get("y_lim")))
        if fit:
            gx = np.linspace(np.nanmin(tx[ok]), np.nanmax(tx[ok]), 120)
            lo, hi = fit.band(gx)
            inv_x, inv_y = (lambda q: 10**q) if log_x else (lambda q: q), (lambda q: 10**q) if log_y else (lambda q: q)
            ax.fill_between(inv_x(gx), inv_y(lo), inv_y(hi), color=fr.look.neutral, alpha=0.22, lw=0, zorder=1)
            ax.plot(inv_x(gx), inv_y(fit.line(gx)), color=INK, lw=1.0, zorder=5)
        text = ""
        if fit:
            text = f"$\\mathit{{r}}$ = {fit.r:.2f}".replace("-", "−") + f"\n{st.format_p(fit.p, math_text=True)}"
        elif identity:
            text = f"MAE {num(float(np.abs(err).mean()))}{' ' + (f.text('unit') or '') if f.get('unit') else ''}\n$\\mathit{{R}}^2$ = {_r2(x[ok], y[ok]):.3f}".replace("-", "−")
        if text:
            corner = _quiet_corner(ax, x[ok], y[ok])
            ax.text(0.03 if "l" in corner else 0.97, 0.97 if "u" in corner else 0.035, text, transform=ax.transAxes, fontsize=fr.sizes.tick,
                    ha="left" if "l" in corner else "right", va="top" if "u" in corner else "bottom", linespacing=1.35, zorder=8)  # fmt: skip
        fr.style_axes(ax, x=xlab, y=ylab)
        if marg:
            top = fr.axes((0, 1, 1, 1), (0, -trim + 0.8, -trim, 0), bare=True, sharex=ax)
            side = fr.axes((1, 0, 1, 1), (-trim + 0.8, 0, 0, -trim), bare=True, sharey=ax)
            for g in cats or [None]:
                sel = ok & (grp == g) if g is not None else ok
                c = fr.color(g) if g is not None else fr.plain
                for v, a, is_log, flip in ((tx, top, log_x, False), (ty, side, log_y, True)):
                    lim = ax.get_ylim() if flip else ax.get_xlim()
                    gr = np.linspace(*(np.log10(lim) if is_log else lim), 200)
                    d = st.kde(v[sel], gr)
                    q = 10**gr if is_log else gr
                    (a.fill_betweenx if flip else a.fill_between)(q, 0, d, color=c, alpha=0.28, lw=0)
                    a.plot(*((d, q) if flip else (q, d)), color=c, lw=0.8)
            top.set_ylim(0, None)
            side.set_xlim(0, None)
        if col is not None:
            from .marks import color_bar

            color_bar(fr, pts, f.text("color_label") or _pretty(f.name_of("color")))
        if cats:
            series_key(fr, ax, [(g, fr.color(g)) for g in cats]) if not marg else _corner_key(fr, ax, [(g, fr.ink_of(g)) for g in cats], x[ok], y[ok])
        if who:
            assert names is not None
            point_labels(fr, ax, [(float(x[i]), float(y[i]), str(names[i]), INK) for i in who], avoid=np.column_stack([x[ok], y[ok]]))

    a_name = f.text("y_label") or f.text("label") or _pretty(f.name_of("y")) or "y"
    b_name = f.text("x_label") or _pretty(f.name_of("x")) or "x"
    say = [f"{a_name} against {_lower(b_name)} ({_n_text({'': n}, f.text('n_of'))})" + (f", colored by {_lower(f.text('color_label') or _pretty(f.name_of('color')) or 'value')}" if col is not None else "")]
    facts, quant = [f"n = {n:,}"], []
    if fit:
        space = " on logarithmic axes" if log_x or log_y else ""
        say.append(f"The line is a least-squares fit{space} with its 95% confidence band; r, Pearson correlation; P from a two-sided t-test")
        facts += [f"Pearson r = {fit.r:.3f}, {st.format_p(fit.p)}", f"slope {num(fit.slope)}{space}"]
        quant += [{"name": "correlation", "value": fit.r, "aliases": ["r", "Pearson"]}, {"name": "slope", "value": fit.slope}]
    if identity:
        mae, rmse, r2 = float(np.abs(err).mean()), float(np.sqrt((err**2).mean())), _r2(x[ok], y[ok])
        say.append("The dashed line marks perfect agreement; MAE, mean absolute error")
        facts += [f"MAE {num(mae)}, RMSE {num(rmse)}, R² {r2:.3f}"]
        quant += [{"name": "MAE", "value": mae, "unit": f.text("unit"), "aliases": ["mean absolute error"]},
                  {"name": "RMSE", "value": rmse, "unit": f.text("unit")}, {"name": "R²", "value": r2, "aliases": ["R2"]}]  # fmt: skip
    if marg:
        say.append("Marginal curves are kernel densities")
    return Form("scatter", draw, least_w=44.0 if f.get("color") is not None else 34.0, aspect=1.05 if identity else 1.2, title=f.text("title"), entities=cats, legend=say, facts=facts, quantities=quant)


def _r2(x: np.ndarray, y: np.ndarray) -> float:
    ss = float(((x - x.mean()) ** 2).sum())
    return 1 - float(((y - x) ** 2).sum()) / ss if ss else math.nan


def _quiet_corner(ax: Any, x: np.ndarray, y: np.ndarray) -> str:
    """The emptiest corner of the axes: "ul", "ur", "ll" or "lr"."""
    p = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([x, y])))
    count = {
        "ul": ((p[:, 0] < 0.4) & (p[:, 1] > 0.76)).sum(), "lr": ((p[:, 0] > 0.6) & (p[:, 1] < 0.24)).sum(),
        "ur": ((p[:, 0] > 0.6) & (p[:, 1] > 0.76)).sum(), "ll": ((p[:, 0] < 0.4) & (p[:, 1] < 0.24)).sum(),
    }  # fmt: skip
    return min(count, key=lambda k: count[k])


def _corner_key(fr: Frame, ax: Any, items: Sequence[tuple[str, str]], x: np.ndarray, y: np.ndarray) -> None:
    corner = _quiet_corner(ax, x, y)

    def put() -> list[Any]:
        _, h = fr.mm_size(ax)
        step = (fr.text_mm("Ag", fr.sizes.tick)[1] + 0.7) / h
        up = "u" in corner
        rows = list(items) if up else list(items)[::-1]
        return [ax.text(0.03 if "l" in corner else 0.97, (0.97 - i * step) if up else (0.03 + i * step), n, transform=ax.transAxes, color=c, fontsize=fr.sizes.tick,
                        ha="left" if "l" in corner else "right", va="top" if up else "bottom", zorder=8) for i, (n, c) in enumerate(rows)]  # fmt: skip

    fr.finish(put)


# --------------------------------------------------------------------------- #
# dose
# --------------------------------------------------------------------------- #


@form(
    "dose",
    "What is the potency? (four-parameter Hill fits with EC50 and its confidence interval)",
    {
        "dose": "doses or their column", "series": "{name: [response at each dose, or lists of replicates]}",
        "response": "column of responses (with data=)", "group": "column of compound names (with data=)",
        "potency": "the name to print: EC50 (default), IC50, Kd", "interval": INTERVAL_NOTE,
        **XY, "dose_unit": "unit of dose", **N_OF,
    },
    aliases=("hill",),
)  # fmt: skip
def dose(f: Fields) -> Form:
    d = f.column("dose", ("concentration", "conc", "x"))
    assert d is not None
    raw = f.get("series")
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if isinstance(raw, Mapping):
        for k, ys in raw.items():
            if len(ys) != d.size:
                raise fail(f"dose: series {k!r} has {len(ys)} responses for {d.size} doses.", "Give one response (or a list of replicates) per dose.")
            px, py = [], []
            for dd, q in zip(d, ys, strict=True):
                for v in q if isinstance(q, (list, tuple, np.ndarray)) else [q]:
                    px.append(dd)
                    py.append(math.nan if v is None else float(v))
            data[str(k)] = (np.array(px), np.array(py))
    else:
        r = f.column("response", ("y", "value", "viability", "inhibition", "signal"))
        g = f.column("group", ("compound", "drug", "ligand"), need=False, numeric=False)
        assert r is not None
        for k in dict.fromkeys(g) if g is not None else [f.text("title") or "Response"]:
            sel = g == k if g is not None else np.ones(d.size, bool)
            data[str(k)] = (d[sel], r[sel])
    if (d[np.isfinite(d)] <= 0).any():
        raise fail("dose: doses must be positive to sit on a logarithmic axis.", "Leave the zero-dose control out, or give it as reference=.")
    fits = {k: st.hill_fit(*v) for k, v in data.items()}
    kind = f.choice("interval", tuple(st.INTERVALS), "ci95")
    pot = f.text("potency", "EC50") or "EC50"
    du = f.text("dose_unit") or f.text("x_unit") or ""
    names = list(data)

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        ax.set_xscale("log")
        gx = np.logspace(np.log10(d.min()) - 0.15, np.log10(d.max()) + 0.15, 300)
        ends, whiskers = [], []
        for k, (px, py) in data.items():
            c = fr.color(k)
            ux = np.unique(px)
            stat = [st.mean_interval(py[(px == u) & np.isfinite(py)], kind) for u in ux]
            m, a, b = (np.array(q) for q in zip(*stat, strict=True))
            fit = fits[k]
            if fit:
                ax.plot(gx, fit(gx), color=c, lw=fr.sizes.line * 1.1, zorder=3)
                ax.plot([fit.ec50] * 2, [0, float(fit(np.array(fit.ec50)))], color=lighten(c, 0.3), lw=0.6, dashes=(2.5, 2), zorder=1,
                        transform=ax.transData)  # fmt: skip
            ax.vlines(ux, a, b, color=c, lw=0.8, zorder=4)
            whiskers += [a[np.isfinite(a)], b[np.isfinite(b)]]
            ax.plot(ux, m, "o", ms=3.4, mfc="white", mec=c, mew=0.9, zorder=5)
            ends.append((float(fit(gx[-1:])[0]) if fit else float(m[-1]), k, fr.ink_of(k)))
        drawn = np.concatenate([*(v[1][np.isfinite(v[1])] for v in data.values()), *whiskers])
        lo, hi = min(0.0, float(drawn.min())), float(drawn.max())
        ax.set_ylim(lo - 0.03 * (hi - lo), hi + 0.06 * (hi - lo))
        ax.set_xlim(gx[0], gx[-1])
        fr.style_axes(ax, x=unit_label(f.text("x_label") or "Concentration", du), y=_ylab(f, _pretty(f.name_of("response"))))
        if len(names) > 1:
            end_labels(fr, ax, ends)

    facts, quant, bits = [], [], []
    for k, fit in fits.items():
        if fit:
            a, b = fit.interval
            facts.append(f"{k}: {pot} = {num(fit.ec50)} {du} (95% CI {num(a)}–{num(b)}), Hill slope {num(fit.slope, 2)}")
            bits.append(f"{num(fit.ec50)} {du} ({num(a)}–{num(b)}; {k})" if len(names) > 1 else f"{num(fit.ec50)} {du} ({num(a)}–{num(b)})")
            quant.append({"name": pot, "value": fit.ec50, "unit": du or None, "item": k})
    quant += _contrasts({k: v.ec50 for k, v in fits.items() if v}, pot)
    per = max(int((px == u).sum()) for px, _ in data.values() for u in np.unique(px))
    say = [f"Dose–response curves with four-parameter logistic fits. Circles are means and lines show {st.INTERVALS[kind]} (n = {per}{' ' + f.text('n_of') if f.get('n_of') else ' replicates'} per dose)"]
    if bits:
        say.append(f"{pot} (95% confidence interval): " + "; ".join(bits))
    out = Form("dose", draw, aspect=1.3, title=f.text("title"), entities=names, legend=say, facts=facts, quantities=quant)
    out.issues += [
        {"rule": "fit_failed", "severity": "warning", "blocks_ship": False, "message": f"dose: no Hill fit converged for {k!r}; only its points are drawn.",
         "fix_hint": "Extend the dose range past the plateau, or check for swapped columns."} for k, v in fits.items() if v is None
    ]  # fmt: skip
    return out


# --------------------------------------------------------------------------- #
# survival
# --------------------------------------------------------------------------- #


@form(
    "survival",
    "Does time to an event differ between groups? (Kaplan–Meier, log-rank P, numbers at risk)",
    {
        "time": "follow-up times or their column", "event": "1 = event, 0 = censored, or their column", "group": "group names or their column",
        "risk_table": "false hides the numbers at risk", "x_label": XY["x_label"], "x_unit": XY["x_unit"], "y_label": XY["y_label"],
    },
    aliases=("kaplan_meier", "km"),
)  # fmt: skip
def survival(f: Fields) -> Form:
    t = f.column("time", ("duration", "months", "days", "followup", "os", "pfs", "years"))
    e = f.column("event", ("status", "died", "death", "observed", "censor"))
    g = f.column("group", ("arm", "treatment", "cohort", "risk", "stratum"), need=False, numeric=False)
    assert t is not None and e is not None
    if not set(np.unique(e[np.isfinite(e)])) <= {0.0, 1.0}:
        raise fail("survival: event must be 0 (censored) or 1 (event).", "Recode the event column to 0/1.")
    g = g if g is not None else np.array(["All"] * t.size, dtype=object)
    names = list(dict.fromkeys(g))
    curves = {k: st.kaplan_meier(t[g == k], e[g == k]) for k in names}
    test = st.log_rank(t, e, g) if len(names) > 1 else None
    table = f.flag("risk_table", True)

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        for k, c in curves.items():
            col = fr.color(k)
            ax.fill_between(c.time, c.lower * 100, c.upper * 100, step="post", color=col, alpha=0.13, lw=0, zorder=1)
            ax.step(c.time, c.survival * 100, where="post", color=col, lw=fr.sizes.line * 1.1, zorder=3)
            if c.censored.size:
                ax.plot(c.censored, c.at(c.censored) * 100, "|", color=col, ms=3.2, mew=0.6, zorder=4)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, float(t.max()) * 1.0)
        xl = unit_label(f.text("x_label") or _pretty(f.name_of("time", ("duration", "months", "days"))) or "Time", f.text("x_unit"))
        fr.style_axes(ax, x=xl, y=f.text("y_label") or "Survival (%)")
        if len(names) > 1:
            end_labels(fr, ax, [(float(c.survival[-1] * 100), k, fr.ink_of(k)) for k, c in curves.items()])
        if test:
            verdict = "Log-rank " + st.format_p(test["p"], math_text=True)

            def say_p() -> list[Any]:
                """Below the curves, unless one of them runs through that corner; then above them."""
                w, h = fr.mm_size(ax)
                tw, th = fr.text_mm(verdict, fr.sizes.tick)
                reach = np.linspace(0, min(1.0, (tw + 3.0) / w) * float(t.max()), 60)
                floor = min(float(np.min(c.at(np.minimum(reach, c.time[-1])))) for c in curves.values())
                low = floor * 100 / 103 * h > th + 3.0
                return [ax.text(1.5 / w if low else 0.98, 1.4 / h if low else 1 - 1.0 / h, verdict, transform=ax.transAxes, fontsize=fr.sizes.tick,
                                ha="left" if low else "right", va="bottom" if low else "top", zorder=6)]  # fmt: skip

            fr.finish(say_p)
        if table:
            fr.finish(lambda: _risk_table(fr, ax, {k: t[g == k] for k in names}))

    med = {k: c.median for k, c in curves.items()}
    unit = f.text("x_unit") or ""
    facts = [f"{k}: median {num(m) + ' ' + unit if m is not None else 'not reached'} (n = {curves[k].n}, {curves[k].events} events)" for k, m in med.items()]
    say = [f"Kaplan–Meier estimates with 95% confidence bands; ticks mark censored observations ({_n_text({k: c.n for k, c in curves.items()}, None)})"]
    quant = [{"name": "median survival", "value": m, "unit": unit or None, "item": k, "aliases": ["median"]} for k, m in med.items() if m is not None]
    if test:
        say.append("P value from a two-sided log-rank test")
        facts.append(f"log-rank {st.format_p(test['p'])}")
        if "hr" in test:
            hr, a, b = test["hr"]
            facts.append(f"hazard ratio {num(hr)} (95% CI {num(a)}–{num(b)}), {test['hr_of'][0]} against {test['hr_of'][1]}, Peto estimate")
            say.append(f"Hazard ratio {num(hr)} (95% confidence interval {num(a)}–{num(b)}; {test['hr_of'][0]} against {test['hr_of'][1]}; Peto method)")
            quant += [{"name": "hazard ratio", "value": hr, "aliases": ["HR"]}, {"name": "hazard", "value": 100 * (hr - 1), "unit": "%", "how": "relative", "aliases": ["risk"]}]
    return Form("survival", draw, aspect=1.3 if table else 1.45, title=f.text("title"), entities=names, legend=say, facts=facts, quantities=quant)


def _risk_table(fr: Frame, ax: Any, times: Mapping[str, np.ndarray]) -> list[Any]:
    from matplotlib.transforms import blended_transform_factory

    w, h = fr.mm_size(ax)
    fs = fr.sizes.small
    _, th = fr.text_mm("0123", fs)
    step = th + 0.75
    y0 = -(1.4 + fr.text_mm("0", fr.sizes.tick)[1] + fr.text_mm("Ag", fr.sizes.body)[1] + 2.4)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    out = [ax.text(0, y0 / h, "Number at risk", transform=ax.transAxes, fontsize=fs, color=MUTED, va="center", ha="left")]
    lo, hi = ax.get_xlim()
    ticks = [v for v in ax.get_xticks() if lo - 1e-9 <= v <= hi + 1e-9]
    for i, (k, t) in enumerate(times.items()):
        y = (y0 - step * (i + 1)) / h
        chip = Rectangle((-6.4 / w, y - 0.35 / h), 1.8 / w, 0.7 / h, transform=ax.transAxes, facecolor=fr.color(k), lw=0, clip_on=False)
        ax.add_patch(chip)
        out.append(chip)
        out += [ax.text(v, y, f"{int((t >= v).sum())}", transform=tr, fontsize=fs, ha="center", va="center") for v in ticks]
    return out


# --------------------------------------------------------------------------- #
# forest
# --------------------------------------------------------------------------- #


@form(
    "forest",
    "How large is each effect, and does its interval exclude no effect?",
    {
        "rows": "[{name, estimate, low, high, n?, pooled?}, ...]",
        "name": "column of names (with data=)", "estimate": "column", "low": "column", "high": "column", "n": "column of sizes",
        "effect_label": "what the estimate is: 'Hazard ratio'", "interval_label": "what low and high are (default 95% CI)",
        "reference": "no-effect line (default 1 on a log axis, else 0)", "log": "logarithmic axis",
        "favors": "['left side', 'right side'] printed under the axis",
    },
)  # fmt: skip
def forest(f: Fields) -> Form:
    if f.get("rows") is not None:
        f.spec["data"] = [{**r, "low": r.get("low", r.get("lo")), "high": r.get("high", r.get("hi"))} for r in f.spec.pop("rows")]
    names = f.column("name", ("label", "subgroup", "study", "item", "term"), numeric=False)
    est = f.column("estimate", ("effect", "hr", "or", "value", "mean", "coef"))
    lo = f.column("low", ("lo", "lower", "ci_low", "ci_lo"))
    hi = f.column("high", ("hi", "upper", "ci_high", "ci_hi"))
    n = f.column("n", ("weight", "size"), need=False)
    pooled = f.column("pooled", need=False) if "pooled" in f.table else None
    assert names is not None and est is not None and lo is not None and hi is not None
    swapped = np.nonzero((lo > est) | (hi < est))[0]
    if swapped.size:
        raise fail(f"forest: the interval of {names[swapped[0]]!r} does not contain its estimate.", "Check the low and high columns.")
    log = bool(f.get("log", (lo > 0).all() and "ratio" in (f.text("effect_label") or "").lower()))
    ref = float(f.get("reference", 1.0 if log else 0.0))
    rows = len(names)

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        if log:
            ax.set_xscale("log")
        w = np.sqrt(n / np.nanmax(n)) if n is not None else np.full(rows, 0.75)
        for i in range(rows):
            clear = lo[i] > ref or hi[i] < ref
            c = fr.plain if clear else fr.look.neutral
            if pooled is not None and pooled[i] > 0:
                ax.add_patch(Polygon([(lo[i], i), (est[i], i - 0.27), (hi[i], i), (est[i], i + 0.27)], closed=True, facecolor=fr.look.cats[1], lw=0, zorder=4))
                continue
            ax.plot([lo[i], hi[i]], [i, i], color=c, lw=1.0, solid_capstyle="round", zorder=3)
            ax.plot([est[i]], [i], "s", ms=1.8 + 3.4 * float(w[i]), color=c, zorder=4, mec="white", mew=0.4)
        hairline(ax, x=ref, color=AXIS)
        ax.set_ylim(rows - 0.4, -0.75)
        ax.set_yticks(range(rows), list(names))
        ax.margins(x=0.05)
        ax.spines["left"].set_visible(False)
        fr.style_axes(ax, x=f.text("effect_label") or "Effect")
        ax.tick_params(axis="y", length=0, pad=3)
        if log:
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

            ax.xaxis.set_major_locator(LogLocator(10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())

        def side() -> list[Any]:
            w_mm, h_mm = fr.mm_size(ax)
            out = []
            for i in range(rows):
                y = 1 - (i + 0.75) / (rows + 0.35)
                out.append(ax.text(1 + 2.5 / w_mm, y, f"{est[i]:.2f} ({lo[i]:.2f} to {hi[i]:.2f})".replace("-", "−"), transform=ax.transAxes, fontsize=fr.sizes.tick, va="center",
                                   fontweight="bold" if pooled is not None and pooled[i] > 0 else "normal"))  # fmt: skip
            # The two sides meet at the line of no effect, so neither can run into the other.
            mid = float(ax.transAxes.inverted().transform(ax.transData.transform((ref, 0)))[0])
            for text, x, ha in zip(f.get("favors") or (), (mid - 1.2 / w_mm, mid + 1.2 / w_mm), ("right", "left"), strict=False):
                arrow = f"← {text}" if ha == "right" else f"{text} →"
                out.append(ax.text(x, -(1.2 + fr.text_mm("0", fr.sizes.tick)[1] + fr.text_mm("Ag", fr.sizes.body)[1] + 2.4) / h_mm, arrow, transform=ax.transAxes, fontsize=fr.sizes.small, ha=ha, va="center", color=MUTED))
            return out

        fr.finish(side)

    clear = [names[i] for i in range(rows) if lo[i] > ref or hi[i] < ref]
    label = f.text("effect_label") or "effect"
    say = [f"{label[0].upper() + label[1:]} (squares) with {f.text('interval_label') or '95% confidence intervals'} (lines)" + ("; square area scales with n" if n is not None else "")
           + (". The diamond is the pooled estimate" if pooled is not None and (pooled > 0).any() else "") + ". Gray rows include no effect (dashed line)"]  # fmt: skip
    return Form(
        "forest", draw, least_w=42.0 + 1.1 * max(map(len, names)), aspect=float(np.clip(15.0 / (rows + 3.5), 1.0, 2.6)), title=f.text("title"), legend=say, align=False,
        facts=[f"{names[i]}: {num(est[i])} ({num(lo[i])} to {num(hi[i])})" for i in range(min(rows, 10))] + [f"{len(clear)} of {rows} intervals exclude {num(ref)}"],
        quantities=[{"name": label, "value": float(est[i]), "item": str(names[i])} for i in range(rows)],
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# ridges
# --------------------------------------------------------------------------- #


@form(
    "ridges",
    "How does a whole distribution, or a spectrum, shift along an ordered series?",
    {
        "groups": "{name: [observations]} for densities", "group": "column (with data=)", "value": "column (with data=)",
        "x": "shared x values, for spectra", "curves": "{name: [y at each x]} for spectra",
        "overlap": "ridge height over spacing (default 2.0; 1.0 never touches)", "marks": "[[x, 'label'], ...] vertical guides",
        "medians": "false hides the median ticks", "x_label": XY["x_label"], "x_unit": XY["x_unit"], "y_label": "what the rows are",
    },
    aliases=("ridgeline", "spectra"),
)  # fmt: skip
def ridges(f: Fields) -> Form:
    curves = f.get("curves")
    med: dict[str, float] = {}
    if curves is not None or (f.get("x") is not None and f.get("groups") is None and f.get("group") is None):
        x = f.column("x")
        assert x is not None
        raw = {str(k): as_array(v) for k, v in curves.items()} if curves else {k: v for k, v in f.table.items() if v.dtype != object and k != f.get("x")}
        for k, v in raw.items():
            if v.size != x.size:
                raise fail(f"ridges: curve {k!r} has {v.size} values for {x.size} x positions.", "Give one value per x.")
        top = max(float(np.nanmax(v) - np.nanmin(v)) for v in raw.values()) or 1.0
        rows = {k: (x, (v - np.nanmin(v)) / top) for k, v in raw.items()}
        dens = False
    else:
        data = f.groups()
        every = np.concatenate(list(data.values()))
        pad = 0.08 * (np.ptp(every) or 1.0)
        grid = np.linspace(every.min() - pad, every.max() + pad, 300)
        ds = {k: st.kde(v, grid) for k, v in data.items()}
        top = max(float(d.max()) for d in ds.values())
        rows = {k: (grid, d / top) for k, d in ds.items()}
        med = {k: float(np.median(v)) for k, v in data.items()}
        dens = True
    names = list(rows)
    lift = float(f.get("overlap", 2.0 if dens else 1.6))

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        known = all(k in fr.colors for k in names)  # conditions named elsewhere on the plate keep their colour
        ramp = fr.look.field(np.linspace(0.18, 0.80, len(names)))
        for i, (k, (gx, gy)) in enumerate(rows.items()):
            base = len(names) - 1 - i
            c = fr.color(k) if known else ramp[i]
            ax.fill_between(gx, base, base + gy * lift, color=c, alpha=0.88 if dens else 0.16, lw=0, zorder=2 + i)
            ax.plot(gx, base + gy * lift, color="white" if dens else c, lw=1.0, zorder=2 + i + 0.4, solid_joinstyle="round")
            if dens:
                ax.plot(gx, np.full(gx.size, base), color=c, lw=0.6, zorder=2 + i + 0.3)
                if f.flag("medians", True):
                    h = float(np.interp(med[k], gx, gy)) * lift
                    ax.plot([med[k]] * 2, [base, base + h * 0.96], color="white", lw=0.9, zorder=2 + i + 0.5)
        ax.set_yticks([len(names) - 1 - i for i in range(len(names))], names)
        ax.set_ylim(-0.12, len(names) - 1 + lift * 1.04)
        ax.set_xlim(float(next(iter(rows.values()))[0].min()), float(next(iter(rows.values()))[0].max()))
        ax.spines["left"].set_visible(False)
        fr.style_axes(ax, x=_xlab(f, _pretty(f.name_of("value"))), y=f.text("y_label"))
        ax.tick_params(axis="y", length=0, pad=2)
        for mx, *text in f.get("marks") or []:
            ax.axvline(float(mx), color=AXIS, lw=0.5, dashes=(2.5, 2), zorder=1)
            if text:
                ax.annotate(str(text[0]), (float(mx), 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=fr.sizes.small, color=MUTED)

    what = f.text("x_label") or _pretty(f.name_of("value")) or "Value"
    say = f"Distributions of {_lower(what)} for {names[0]} to {names[-1]}" if dens else f"Traces for {names[0]} to {names[-1]}, offset for clarity"
    if dens and f.flag("medians", True):
        say += "; white ticks mark medians"
    return Form(
        "ridges", draw, aspect=float(np.clip(6.5 / (len(names) + 1.5), 0.72, 1.5)), title=f.text("title"), legend=[say], align=False,
        facts=[f"{k}: median {num(v)}{' ' + f.text('x_unit') if f.get('x_unit') else ''}" for k, v in med.items()],
        quantities=[{"name": what, "value": v, "unit": f.text("x_unit"), "item": k, "aliases": ["median"]} for k, v in med.items()] + _contrasts(med, what),
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# stack
# --------------------------------------------------------------------------- #


@form(
    "stack",
    "How does the make-up of a whole change between samples or along x?",
    {
        "parts": "{sample: {part: amount}}", "x": "x values for a stacked area", "series": "{part: [amount at each x]} for a stacked area",
        "sample": "column (with data=)", "part": "column (with data=)", "value": "column (with data=)",
        "normalize": "false keeps amounts instead of percent", **{k: XY[k] for k in ("x_label", "x_unit", "y_label", "unit")},
    },
    aliases=("composition",),
)  # fmt: skip
def stack(f: Fields) -> Form:
    series = f.get("series")
    area = series is not None
    if area:
        x = f.column("x")
        parts = [str(k) for k in series]
        m = np.stack([as_array(v) for v in series.values()], axis=1)
        cols = [str(v) for v in x] if x is not None else []
        if x is None or m.shape[0] != x.size:
            raise fail("stack: every series needs one amount per x.", "Match the lengths of x and each series.")
    else:
        x = None
        raw = f.get("parts")
        if raw is None:
            s = f.column("sample", ("x", "group", "condition"), numeric=False)
            p = f.column("part", ("component", "cell_type", "species", "category", "taxon"), numeric=False)
            v = f.column("value", ("amount", "fraction", "count", "abundance", "percent"))
            assert s is not None and p is not None and v is not None
            raw = {}
            for a, b, c in zip(s, p, v, strict=True):
                raw.setdefault(str(a), {})[str(b)] = float(c)
        cols = [str(k) for k in raw]
        parts = list(dict.fromkeys(str(p) for d in raw.values() for p in d))
        m = np.array([[float(d.get(p, 0.0) or 0.0) for p in parts] for d in raw.values()])
    if (m < 0).any():
        raise fail("stack: amounts cannot be negative.", "A stack shows parts of a whole; use bars for signed values.")
    norm = f.flag("normalize", True)
    share = 100 * m / m.sum(axis=1, keepdims=True)
    if norm:
        m = share

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        base = np.zeros(m.shape[0])
        at = x if x is not None else np.arange(len(cols), dtype=float)
        ends = []
        for j, p in enumerate(parts):
            c = fr.color(p)
            if area:
                ax.fill_between(at, base, base + m[:, j], color=c, lw=0.6, edgecolor="white", zorder=2)
            else:
                ax.bar(at, m[:, j], 0.72, bottom=base, color=c, edgecolor="white", linewidth=0.6, zorder=2)
            ends.append((float(base[-1] + m[-1, j] / 2), p, fr.ink_of(p)))
            base = base + m[:, j]
        ax.set_ylim(0, 100 if norm else float(base.max()) * 1.03)
        ax.set_xlim(*((float(at.min()), float(at.max())) if area else (-0.5, len(cols) - 0.5)))
        fr.style_axes(ax, x=_xlab(f), y=f.text("y_label") or ("Share (%)" if norm else unit_label("Amount", f.text("unit"))))
        if not area:
            ax.tick_params(axis="x", length=0, pad=3)
            category_ticks(fr, ax, cols)
        end_labels(fr, ax, ends)

    big = [(cols[i], parts[int(np.argmax(share[i]))], float(share[i].max())) for i in ((0, len(cols) - 1) if len(cols) > 1 else (0,))]
    return Form(
        "stack", draw, aspect=1.35 if area else float(np.clip(0.12 * len(cols) + 0.6, 0.8, 1.9)), title=f.text("title"), entities=parts,
        legend=[f"{'Share' if norm else 'Amount'} of {_and(parts) if len(parts) <= 6 else f'{len(parts)} parts'} " + ("along x" if area and not f.get("x_label") else f"against {f.text('x_label')}" if area else "per sample")],
        facts=[f"{s}: largest part is {p} ({num(v)}%)" for s, p, v in big],
        quantities=[{"name": p, "value": float(share[i, j]), "unit": "%", "item": cols[i]} for i in range(min(len(cols), 12)) for j, p in enumerate(parts)],
    )  # fmt: skip
