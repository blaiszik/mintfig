"""The schematic form: a workflow or closed loop drawn with vector pictograms."""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping
from typing import Any

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .engine import Form, Frame
from .glyphs import GLYPHS, draw_glyph
from .looks import AXIS, INK, MUTED, lighten, readable
from .registry import Fields, fail, form
from .typeset import tidy_text


@form(
    "schematic",
    "How was the study done? (a workflow of pictograms with arrows, or a closed loop)",
    {
        "steps": "[{icon, label, detail?, then?}, ...]; then= is printed on the arrow to the next step",
        "loop": "true, or a label: an arrow returns from the last step to the first",
        "highlight": "label of the step that is new or matters most",
        "icons": "ignored; the icon names are: " + ", ".join(GLYPHS),
    },
    aliases=("workflow", "pipeline"),
)
def schematic(f: Fields) -> Form:
    raw = f.get("steps")
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise fail("schematic needs two or more steps.", '"steps": [{"icon": "mouse", "label": "Infect"}, {"icon": "chart", "label": "Score"}].', "missing_argument")
    if len(raw) > 14:
        raise fail(f"{len(raw)} steps do not fit one schematic.", "Group them into at most 14, ideally 4 to 7.")
    steps: list[dict[str, str]] = []
    for s in raw:
        s = dict(s) if isinstance(s, Mapping) else {"label": str(s)}
        extra = [k for k in s if k not in {"icon", "label", "detail", "then"}]
        if extra:
            raise fail(f"schematic: unknown step field {extra[0]!r}.", "A step takes icon, label, detail and then.", "unknown_argument")
        icon = str(s.get("icon", "")).lower()
        if icon and icon not in GLYPHS:
            near = difflib.get_close_matches(icon, GLYPHS, n=1)
            raise fail(f"schematic: no icon named {icon!r}.", (f"Did you mean {near[0]!r}? " if near else "") + f"Icons: {', '.join(GLYPHS)}.", "unknown_icon")
        steps.append({"icon": icon, "label": str(s.get("label", "")), "detail": str(s.get("detail") or ""), "then": str(s.get("then") or "")})
    star = f.text("highlight")
    if star is not None and star not in {s["label"] for s in steps}:
        raise fail(f"schematic: highlight names {star!r}, which is not a step.", f"Steps: {', '.join(s['label'] for s in steps)}.")
    loop = f.get("loop")
    n = len(steps)

    def draw(fr: Frame) -> None:
        ax = fr.axes(bare=True)

        def put() -> list[Any]:
            w, h = fr.mm_size(ax)
            ax.set_xlim(0, w)
            ax.set_ylim(0, h)
            return _paint(fr, ax, w, h, steps, loop, star)

        fr.finish(put)

    chain = [s["label"].replace("\n", " ") + (f" ({s['detail']})" if s["detail"] else "") for s in steps]
    say = "Study design: " + "; ".join([chain[0], *(c[:1].lower() + c[1:] if c[1:2].islower() else c for c in chain[1:])])
    if loop:
        say += "; the cycle then repeats"
    return Form("schematic", draw, aspect=float(min(6.4, 1.12 * n)), least_h=37.0 if loop else 32.0, title=f.text("title"), legend=[say], facts=[f"{n} steps: " + " → ".join(s["label"].replace("\n", " ") for s in steps)], align=False)


def _wrap(fr: Frame, text: str, room: float, size: float, weight: str) -> list[str]:
    lines: list[str] = []
    for part in text.split("\n"):
        fresh = True
        for word in part.split():
            trial = f"{lines[-1]} {word}" if lines and not fresh else word
            if not fresh and fr.text_mm(trial, size, weight)[0] <= room:
                lines[-1] = trial
            else:
                lines.append(word)
            fresh = False
    return lines


def _paint(fr: Frame, ax: Any, w: float, h: float, steps: list[dict[str, str]], loop: Any, star: str | None) -> list[Any]:
    n, out = len(steps), []
    sz = fr.sizes
    lh, sh = fr.text_mm("Ag", sz.body)[1] * 1.12, fr.text_mm("Ag", sz.tick)[1] * 1.12
    best = None
    for rows in range(1, min(4, n) + 1):
        per = math.ceil(n / rows)
        slot = w / per
        tops = [_wrap(fr, s["label"], slot - 2.0, sz.body, "bold") for s in steps]
        subs = [_wrap(fr, s["detail"], slot - 2.0, sz.tick, "normal") if s["detail"] else [] for s in steps]
        words = max(len(a) * lh + len(b) * sh for a, b in zip(tops, subs, strict=True)) + 1.4
        back = (5.0 if loop else 0.0) / rows
        tile = min(slot * 0.62, h / rows - words - back - 1.5, 24.0)
        wide = max(fr.text_mm(q, sz.body, "bold")[0] for a in tops for q in a)
        score = tile - 6.0 * max(0.0, wide - slot + 1.0)
        if best is None or score > best[0] + 1.0:
            best = (score, rows, per, slot, tops, subs, words, tile)
    assert best is not None
    _, rows, per, slot, tops, subs, words, tile = best
    if tile < 5.0:
        fr.note("schematic_cramped", "The schematic's pictograms are under 5 mm.", "Give it a wider or taller cell, shorten its labels, or drop steps.")
        tile = max(tile, 3.0)
    band = h / rows
    look = fr.look
    spots = []
    for i, s in enumerate(steps):
        r, c = divmod(i, per)
        in_row = min(per, n - r * per)
        x = w / 2 + (c - (in_row - 1) / 2) * slot
        block = tile + words + (5.0 / rows if loop else 0.0)
        top = h - r * band - (band - block) / 2
        y = top - tile / 2
        hot = star is not None and s["label"] == star
        face = lighten(look.cats[1], 0.80) if hot else lighten(look.cats[0], 0.90)
        rim = look.cats[1] if hot else lighten(look.cats[0], 0.68)
        box = FancyBboxPatch((x - tile / 2 + 1.4, y - tile / 2 + 1.4), tile - 2.8, tile - 2.8, boxstyle="round,pad=1.4,rounding_size=2.2", facecolor=face, edgecolor=rim, linewidth=0.8 if hot else 0.6, zorder=2)
        ax.add_patch(box)
        out.append(box)
        if s["icon"]:
            g = tile * 0.70
            out += draw_glyph(ax, s["icon"], x - g / 2, y - g / 2, g, look.cats[0], look.cats[1], lw=float(max(0.5, min(0.95, tile / 17))))
        else:
            out.append(ax.text(x, y, str(i + 1), fontsize=sz.tag + 3, fontweight="bold", ha="center", va="center", color=look.cats[0], zorder=4))
        ty = y - tile / 2 - 1.3
        for q in tops[i]:
            out.append(ax.text(x, ty, tidy_text(q), fontsize=sz.body, fontweight="bold", ha="center", va="top", color=readable(look.cats[1]) if hot else INK))
            ty -= lh
        for q in subs[i]:
            out.append(ax.text(x, ty, tidy_text(q), fontsize=sz.tick, ha="center", va="top", color=MUTED))
            ty -= sh
        spots.append((x, y, ty))
    arrow = {"arrowstyle": "-|>,head_width=1.5,head_length=2.6", "mutation_scale": 1.0, "linewidth": 1.0, "color": AXIS, "zorder": 1.5, "shrinkA": 0, "shrinkB": 0, "joinstyle": "miter", "capstyle": "butt"}
    for i in range(n - 1):
        (x0, y0, low), (x1, y1, _) = spots[i], spots[i + 1]
        if abs(y0 - y1) < 0.1:
            a = FancyArrowPatch((x0 + tile / 2 + 1.0, y0), (x1 - tile / 2 - 1.0, y1), **arrow)
            if steps[i]["then"]:
                out.append(ax.text((x0 + x1) / 2, y0 + 1.0, tidy_text(steps[i]["then"]), fontsize=sz.small, ha="center", va="bottom", color=MUTED))
        else:  # down to the start of the next row
            lane = (low + y1 + tile / 2) / 2
            a = _elbow(x0, low - 0.3, lane, x1, y1 + tile / 2 + 0.7, arrow)
        ax.add_patch(a)
        out.append(a)
    if loop and rows == 1:
        (x0, _, low0), (x1, y1, low1) = spots[-1], spots[0]
        floor = min(q[2] for q in spots) - 2.6
        a = _elbow(x0, low0 - 0.4, floor, x1, low1 - 0.4, arrow)
        ax.add_patch(a)
        out.append(a)
        if isinstance(loop, str):
            t = ax.text((x0 + x1) / 2, floor, tidy_text(loop), fontsize=sz.tick, ha="center", va="center", color=INK, zorder=3)
            t.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.6})
            out.append(t)
    return out


def _elbow(x0: float, y0: float, lane: float, x1: float, y1: float, style: dict[str, Any], r: float = 1.6) -> FancyArrowPatch:
    """Down (or up) to a lane, along it, and back to the target, with rounded corners."""
    from matplotlib.path import Path

    s = 1 if x1 > x0 else -1
    a, b = (1 if lane > y0 else -1), (1 if y1 > lane else -1)
    r = min(r, abs(x1 - x0) / 2, max(abs(lane - y0), 0.01), max(abs(y1 - lane), 0.01))
    m, line, q = Path.MOVETO, Path.LINETO, Path.CURVE3
    path = Path(
        [(x0, y0), (x0, lane - a * r), (x0, lane), (x0 + s * r, lane), (x1 - s * r, lane), (x1, lane), (x1, lane + b * r), (x1, y1)],
        [m, line, q, q, line, q, q, line],
    )
    return FancyArrowPatch(path=path, **{k: v for k, v in style.items() if k not in {"shrinkA", "shrinkB"}})
