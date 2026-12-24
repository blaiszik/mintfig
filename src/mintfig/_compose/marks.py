"""Marks shared by the panel forms: end labels, point labels, brackets, bars of colour."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from ..annotations import _relax_positions_pt
from .engine import Frame
from .looks import AXIS, HAIR, MUTED, lighten
from .stats import Test, format_p
from .typeset import tidy_text

HALO = [patheffects.withStroke(linewidth=1.8, foreground="white")]


def unit_label(label: str | None, unit: str | None) -> str | None:
    if not label:
        return unit
    return f"{label} ({unit})" if unit and f"({unit})" not in label else label


def end_labels(frame: Frame, ax: Axes, items: Sequence[tuple[float, str, str]], *, side: str = "right") -> None:
    """Names at the ends of lines: ``(y, text, colour)``, spread apart, tied by a hairline
    when a name had to move."""

    def draw() -> list[Any]:
        w, h = frame.mm_size(ax)
        _, th = frame.text_mm("Ag", frame.sizes.tick)
        to_mm = lambda y: float(ax.transAxes.inverted().transform(ax.transData.transform((0, y)))[1]) * h
        want = np.array([to_mm(y) for y, _, _ in items])
        got = _relax_positions_pt(want, th * 1.06, 0.0, h)
        out: list[Any] = []
        for (_, text, color), y0, y1 in zip(items, want, got, strict=True):
            moved = abs(y1 - y0) > th * 0.55
            gap = 3.0 if moved else 1.2
            x = 1 + gap / w if side == "right" else -gap / w
            out.append(
                ax.text(x, y1 / h, text, transform=ax.transAxes, color=color, fontsize=frame.sizes.tick,
                        ha="left" if side == "right" else "right", va="center", clip_on=False)
            )  # fmt: skip
            if moved:
                line = Line2D([1 + 0.6 / w, 1 + 1.3 / w, 1 + 2.6 / w], [y0 / h, y0 / h, y1 / h], transform=ax.transAxes,
                              color=lighten(color, 0.35), lw=0.5, clip_on=False, solid_joinstyle="round")  # fmt: skip
                line._mintfig_leader = True  # type: ignore[attr-defined]
                ax.add_line(line)
                out.append(line)
        return out

    frame.finish(draw)


def point_labels(
    frame: Frame,
    ax: Axes,
    items: Sequence[tuple[float, float, str, str]],
    *,
    avoid: np.ndarray | None = None,
    style: str = "normal",
    size: float | None = None,
) -> None:
    """Name points ``(x, y, text, colour)`` beside them, clear of each other and of the data.

    Every label tries a ring of spots at growing distance and takes the cheapest: overlap with
    placed labels costs most, then covered data, then distance. Moved labels get a leader.
    """
    fs = size or frame.sizes.tick

    def draw() -> list[Any]:
        w, h = frame.mm_size(ax)
        fwd = lambda pts: ax.transAxes.inverted().transform(ax.transData.transform(pts)) * (w, h)
        spots = fwd(np.array([(x, y) for x, y, _, _ in items], float))
        cloud = fwd(np.asarray(avoid, float)) if avoid is not None and len(avoid) else np.zeros((0, 2))
        inside = (cloud > -1).all(axis=1) & (cloud < (w + 1, h + 1)).all(axis=1)
        cloud = cloud[inside]
        taken: list[tuple[float, float, float, float]] = []
        leaders: list[tuple[float, float, float, float]] = []
        out: list[Any] = []
        center = spots.mean(axis=0)
        order = sorted(range(len(items)), key=lambda i: -float(np.hypot(*(spots[i] - center))))
        for i in order:
            px, py = spots[i]
            tw, th = frame.text_mm(items[i][2], fs, style=style)
            best: tuple[float, float, float, float] | None = None
            for reach in (1.0, 2.2, 3.8, 5.6, 8.0, 11.0):
                for ang in np.deg2rad([20, -20, 160, 200, 50, -50, 130, 230, 90, 270, 0, 180]):
                    dx, dy = math.cos(ang), math.sin(ang)
                    bx = px + dx * reach + (tw / 2 if dx > 0.25 else -tw / 2 if dx < -0.25 else 0.0)
                    by = py + dy * reach + (th / 2 if dy > 0.6 else -th / 2 if dy < -0.6 else 0.0)
                    x0, x1, y0, y1 = bx - tw / 2, bx + tw / 2, by - th / 2, by + th / 2
                    cost = 0.32 * reach
                    cost += 40.0 * (max(0, -x0) + max(0, x1 - w) + max(0, -y0) + max(0, y1 - h))
                    for a0, a1, b0, b1 in taken:
                        ox, oy = min(x1, a1) - max(x0, a0) + 0.6, min(y1, b1) - max(y0, b0) + 0.3
                        if ox > 0 and oy > 0:
                            cost += 30.0 + 10.0 * ox * oy
                    for qx, qy in spots:
                        if x0 - 0.5 < qx < x1 + 0.5 and y0 - 0.5 < qy < y1 + 0.5:
                            cost += 12.0
                    if len(cloud):
                        cost += 0.35 * min(30, int(((cloud[:, 0] > x0) & (cloud[:, 0] < x1) & (cloud[:, 1] > y0) & (cloud[:, 1] < y1)).sum()))
                    if reach > 1.5:  # a leader must not run over another point or another leader
                        ex, ey = min(max(px, x0), x1), min(max(py, y0), y1)
                        for j, (qx, qy) in enumerate(spots):
                            if j != i and _near_segment(qx, qy, px, py, ex, ey) < 0.9:
                                cost += 8.0
                        for seg in leaders:
                            if _cross((px, py, ex, ey), seg):
                                cost += 14.0
                    if best is None or cost < best[0]:
                        best = (cost, bx, by, reach)
                if best is not None and best[0] < 0.32 * reach + 0.3:
                    break
            assert best is not None
            _, bx, by, reach = best
            taken.append((bx - tw / 2, bx + tw / 2, by - th / 2, by + th / 2))
            text = ax.text(bx / w, by / h, items[i][2], transform=ax.transAxes, fontsize=fs, fontstyle=style,
                           color=items[i][3], ha="center", va="center", zorder=9, path_effects=HALO)  # fmt: skip
            out.append(text)
            if reach > 1.5:
                ex = min(max(px, bx - tw / 2), bx + tw / 2)
                ey = min(max(py, by - th / 2 + 0.3), by + th / 2 - 0.3)
                d = math.hypot(ex - px, ey - py) or 1.0
                if d > 1.4:
                    leaders.append((px, py, ex, ey))
                    a, b = 0.7 / d, 1 - 0.35 / d
                    line = Line2D([(px + (ex - px) * a) / w, (px + (ex - px) * b) / w], [(py + (ey - py) * a) / h, (py + (ey - py) * b) / h],
                                  transform=ax.transAxes, color=AXIS, lw=0.45, zorder=8)  # fmt: skip
                    line._mintfig_leader = True  # type: ignore[attr-defined]
                    ax.add_line(line)
                    out.append(line)
        return out

    frame.finish(draw)


def _near_segment(qx: float, qy: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    t = min(1.0, max(0.0, ((qx - x0) * dx + (qy - y0) * dy) / (dx * dx + dy * dy or 1.0)))
    return math.hypot(qx - x0 - t * dx, qy - y0 - t * dy)


def _cross(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    def side(x0: float, y0: float, x1: float, y1: float, x: float, y: float) -> float:
        return (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)

    return side(*a, b[0], b[1]) * side(*a, b[2], b[3]) < 0 and side(*b, a[0], a[1]) * side(*b, a[2], a[3]) < 0


def brackets(frame: Frame, ax: Axes, tests: Sequence[Test], at: dict[str, float], top: float) -> None:
    """P-value brackets stacked above ``top``, making exactly the room they need."""
    from matplotlib.transforms import blended_transform_factory

    fs = frame.sizes.small
    order = sorted(tests, key=lambda t: abs(at[t.a] - at[t.b]))
    levels: list[list[tuple[float, float]]] = []
    where: list[int] = []
    half_text = {id(t): 0.0 for t in order}
    base_lim = ax.get_ylim()

    def draw() -> list[Any]:
        levels.clear()
        where.clear()
        w, h = frame.mm_size(ax)
        x0, x1 = ax.get_xlim()
        per = (x1 - x0) / w
        _, th = frame.text_mm("P = 0.01", fs)
        for t in order:
            tw, _ = frame.text_mm(format_p(t.p, math_text=True), fs)
            half_text[id(t)] = tw * per / 2
            a, b = sorted((at[t.a], at[t.b]))
            mid = (a + b) / 2
            span = (min(a, mid - half_text[id(t)]) , max(b, mid + half_text[id(t)]))
            lvl = 0
            while lvl < len(levels) and any(span[0] < q1 + 0.06 and span[1] > q0 - 0.06 for q0, q1 in levels[lvl]):
                lvl += 1
            # A wide bracket also has to clear everything it passes over below it.
            for deeper in range(len(levels) - 1, lvl - 1, -1):
                if any(span[0] < q1 + 0.06 and span[1] > q0 - 0.06 for q0, q1 in levels[deeper]):
                    lvl = deeper + 1
                    break
            while len(levels) <= lvl:
                levels.append([])
            levels[lvl].append(span)
            where.append(lvl)
        step = th + 1.5
        need = 1.6 + step * len(levels)
        log = ax.get_yscale() == "log"
        f = math.log10 if log else float
        lo, d = f(base_lim[0]), f(top)
        q = min(need / h, 0.6)
        hi = max((d - q * lo) / (1 - q), f(base_lim[1]))
        ax.set_ylim(base_lim[0], 10**hi if log else hi)
        frac_top = (d - lo) / (hi - lo)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        out: list[Any] = []
        for t, lvl in zip(order, where, strict=True):
            a, b = sorted((at[t.a], at[t.b]))
            y = frac_top + (1.9 + step * lvl) / h
            leg = 0.7 / h
            line = Line2D([a, a, b, b], [y - leg, y, y, y - leg], transform=tr, color=AXIS, lw=0.5, clip_on=False, solid_joinstyle="miter")
            ax.add_line(line)
            out += [line, ax.text((a + b) / 2, y + 0.3 / h, format_p(t.p, math_text=True), transform=tr, fontsize=fs, ha="center", va="bottom")]
        return out

    frame.finish(draw)


def category_ticks(frame: Frame, ax: Axes, names: Sequence[str], at: Sequence[float] | None = None, *, colors: Sequence[str] | None = None) -> None:
    """Category names under a panel: wrapped to their slot, slanted only when that fails."""
    at = list(range(len(names))) if at is None else list(at)
    ax.set_xticks(at)

    def draw() -> None:
        w, _ = frame.mm_size(ax)
        x0, x1 = ax.get_xlim()
        gaps = [abs(b - a) for a, b in itertools.pairwise(at)] or [x1 - x0]
        slot = min(gaps) * w / (x1 - x0) - 0.8
        fs = frame.sizes.tick
        shown = [_wrap(frame, tidy_text(n), slot, fs) for n in names]
        fits = all(frame.text_mm(line, fs)[0] <= slot for s in shown for line in s.split("\n"))
        if fits:
            ax.set_xticklabels(shown, rotation=0, ha="center", rotation_mode="default")
        else:
            ax.set_xticklabels([tidy_text(n) for n in names], rotation=35, ha="right", rotation_mode="anchor")
        for lab, c in zip(ax.get_xticklabels(), colors or (), strict=False):
            lab.set_color(c)

    frame.finish(draw)


def _wrap(frame: Frame, text: str, room: float, fs: float) -> str:
    lines: list[str] = []
    for word in text.split():
        trial = f"{lines[-1]} {word}" if lines else word
        if lines and frame.text_mm(trial, fs)[0] <= room:
            lines[-1] = trial
        else:
            lines.append(word)
    return "\n".join(lines) if len(lines) <= 3 else text


def color_bar(
    frame: Frame, mappable: Any, label: str | None, *, gap: float = 1.6, frac: tuple[float, float] = (0.0, 1.0),
    max_mm: float = 26.0, ticks: Sequence[float] | None = None, right: float = 1.0,
) -> Axes:  # fmt: skip
    """A slim colour bar beside the box, no taller than it needs to be."""
    cax = frame.axes((right, frac[0], right, frac[1]), (gap, 0.0, gap + 1.7, 0.0))
    bar = frame.fig.colorbar(mappable, cax=cax, ticks=ticks)
    bar.outline.set_visible(False)
    bar.dividers.set_linewidth(0.5)
    cax.tick_params(length=1.4, width=0.5, pad=1.4, labelsize=frame.sizes.tick, color=AXIS)
    if ticks is None:
        from matplotlib.ticker import MaxNLocator

        bar.locator = MaxNLocator(4, min_n_ticks=3)
        bar.update_ticks()
    if label:
        cax.set_ylabel(label, fontsize=frame.sizes.tick, labelpad=2.0)

    def trim() -> None:
        _, _, _, h = frame.box
        full = h * (frac[1] - frac[0])
        cut = max(0.0, full - max_mm)
        i = next(k for k, (a, _, _) in enumerate(frame.placed) if a is cax)
        frame.placed[i] = (cax, (right, frac[0], right, frac[1]), (gap, cut, gap + 1.7, 0.0))
        frame._place_one(*frame.placed[i])

    frame.finish(trim)
    return cax


def swarm(values: np.ndarray, room: float, dot: float, per_y: float) -> np.ndarray:
    """Sideways offsets (mm) that keep dots of diameter ``dot`` mm apart, within ±room."""
    order = np.argsort(values, kind="stable")
    y = values[order] / per_y
    out = np.zeros(values.size)
    placed: list[tuple[float, float]] = []
    for k, yy in zip(order, y, strict=True):
        near = [(px, py) for px, py in placed[-60:] if abs(py - yy) < dot]
        options = [0.0] + [px + s * math.sqrt(max(dot**2 - (py - yy) ** 2, 0.0)) * 1.02 for px, py in near for s in (1, -1)]
        ok = [o for o in options if abs(o) <= room and all((px - o) ** 2 + (py - yy) ** 2 >= dot**2 * 0.98 for px, py in near)]
        spot = min(ok, key=abs) if ok else ((k * 0.618034) % 1.0 * 2 - 1) * room
        placed.append((spot, float(yy)))
        out[k] = spot
    return out


def hairline(ax: Axes, *, x: float | None = None, y: float | None = None, color: str = MUTED, dashed: bool = True) -> None:
    kw: dict[str, Any] = {"color": color, "lw": 0.6, "zorder": 0.8}
    if dashed:
        kw["dashes"] = (3, 2.2)
    if x is not None:
        ax.axvline(x, **kw)
    if y is not None:
        ax.axhline(y, **kw)


def stroke(width: float = 1.6, color: str = "white") -> list[Any]:
    return [patheffects.withStroke(linewidth=width, foreground=color)]


__all__ = [
    "HAIR", "HALO", "brackets", "category_ticks", "color_bar", "end_labels", "hairline", "point_labels",
    "stroke", "swarm", "unit_label",
]  # fmt: skip
