"""Keynote-style boards of rounded tiles (``mint.bento``).

A board is a list of plain ``dict`` tiles, so the same spec works from Python, JSON and the
command line. Tiles are packed in reading order on a grid; text is sized to its tile, and a tile
that is too small to read raises with a fix::

    board = mint.bento(
        [
            {"kind": "title", "text": "39,987 nearby stars", "size": (8, 2)},
            {"kind": "stat", "value": "326", "label": "light-years out", "size": (4, 2)},
        ],
        style="keynote", source="ESA Gaia DR3",
    )
    board.save("board.png")
"""

from __future__ import annotations

import argparse
import base64
import difflib
import html
import io
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any

from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from ._board import PX, Board, Color, Tile, W, iso, ramp
from ._explain.core import ExplainError
from ._explain.layout import _embed_png_text, read_png_text

__all__ = ["KINDS", "STYLES", "BentoCard", "bento", "bento_from_json"]

FLOOR = 18  # smallest text in board pixels: 12 px on a 1280 px slide
PAD = 26
ASPECTS = {"landscape": 1080, "tall": 1400, "square": 1920, "portrait": 2400}
_SILVER = ("#8E8E96", "#F2F2F7")

#: Board looks. ``sweep`` keys one gradient to the whole board instead of to each shape.
STYLES: dict[str, dict[str, Any]] = {
    "keynote": {
        "ground": "#1B1B1D", "tile": "#000000", "ink": "#FFFFFF", "muted": "#A1A1AA", "edge": "none", "radius": 30,
        "accent": ("#4FA8FF", "#8F7BFF", "#E05BD0", "#FF5A5F", "#FF9F43"), "flat": "#8FA2FF", "stat": _SILVER,
        "gray": "#8E8E96", "pale": "#26262B", "dark": True, "sweep": False,
    },
    "sheet": {
        "ground": "#FFFFFF", "tile": "#EDEDEF", "ink": "#1D1D1F", "muted": "#626267", "edge": "none", "radius": 26,
        "accent": ("#F7A11A", "#F4622C", "#E5386D", "#B42FC4", "#7B2FE3"), "flat": "#B3266B", "stat": None,
        "gray": "#5F6168", "pale": "#DCDDE1", "dark": False, "sweep": True,
    },
    "dashboard": {
        "ground": "#FAFBFC", "tile": "#FFFFFF", "ink": "#14161A", "muted": "#63666D", "edge": "#E6E8EC", "radius": 20,
        "accent": ("#2FE0C2", "#38A6EE", "#2C5FDB"), "flat": "#2C62DB", "stat": None,
        "gray": "#5F6168", "pale": "#EEF0F3", "dark": False, "sweep": False,
    },
}


def _bad(message: str, hint: str, rule: str = "bento_spec") -> ExplainError:
    return ExplainError(message, fix_hint=hint, rule=rule)


def _num(value: Any, what: str, *, low: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise _bad(f"{what} must be a finite number, got {value!r}.", "Pass a plain number.")
    if low is not None and value < low:
        raise _bad(f"{what} is {value:g}; this tile cannot draw values below {low:g}.",
                   "Use a line tile for values that go negative.")
    return float(value)


def _fmt(value: float, fmt: str | None = None) -> str:
    if fmt:
        return format(value, fmt)
    if value == int(value) or abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.1f}" if abs(value) >= 10 else f"{value:.3g}"


def _shared(values: Sequence[float], fmt: str | None) -> str:
    """One format for numbers read side by side: the same decimals, about three figures at most."""
    top = max(map(abs, values), default=0.0)
    if fmt or not top:
        return fmt or ",.0f"
    most = max(0, 2 - math.floor(math.log10(top)))
    return f",.{next(d for d in range(most + 1) if d == most or all(math.isclose(round(v, d), round(v, most), abs_tol=1e-12) for v in values))}f"


class _Pen:
    """One board plus its look: the helpers every tile kind shares."""

    def __init__(self, board: Board, look: Mapping[str, Any]) -> None:
        self.b, self.look = board, look
        self.across = (0.0, float(W)) if look["sweep"] else None

    def fit(self, text: str, size: float, weight: str, room: float) -> float:
        """The largest size up to ``size`` at which ``text`` fits ``room``."""
        size = min(size, size * room / max(1.0, self.b.width(text, size, weight)))
        if size < FLOOR:
            raise _bad(f"{text!r} cannot be read in a tile this narrow.",
                       "Shorten it or give the tile more columns.", "bento_text_fit")
        return size

    def wrap(self, text: str, size: float, weight: str, room: float) -> list[str]:
        """Break ``text`` into the fewest lines that fit, as even as they can be."""
        lines: list[str] = []
        for part in str(text).split("\n"):
            words = part.split()
            n = max(1, math.ceil(self.b.width(part, size, weight) / room)) if words else 0
            for count in range(n, len(words) + 1):
                target = self.b.width(part, size, weight) / count
                rows, row = [], words[0]
                for word in words[1:]:
                    longer = f"{row} {word}"
                    left = count - len(rows)
                    if left > 1 and self.b.width(longer, size, weight) > max(target * 1.08, 1):
                        rows.append(row)
                        row = word
                    else:
                        row = longer
                rows.append(row)
                if count == len(words) or all(self.b.width(r, size, weight) <= room for r in rows):
                    lines += rows
                    break
        return lines

    def header(self, t: Tile, spec: Mapping[str, Any], names: Sequence[tuple[str, str]] = (), note: str = "") -> float:
        """Title, note and a colored key. Returns the y where the drawing may start."""
        b, y = self.b, t.y + 16
        room = t.w - 2 * PAD
        if spec.get("title"):
            size = self.fit(str(spec["title"]), 28, "semibold", room)
            b.text(t.x + PAD, y + 28, str(spec["title"]), size, weight="semibold", within=t)
            y += 34
        note = " ".join(s for s in (str(spec.get("note") or ""), note) if s)
        for line in self.wrap(note, 20, "medium", room) if note else ():
            b.text(t.x + PAD, y + 23, line, 20, b.muted, within=t)
            y += 27
        if names:
            x = t.x + PAD
            for name, color in names:
                self.fit(name, 20, "semibold", t.right - PAD - x)
                x = b.text(x, y + 23, name, 20, color, weight="semibold", within=t).x1 + 20
            y += 27
        return y + 14

    def room(self, t: Tile, y0: float, y1: float, need: float, what: str) -> float:
        if y1 - y0 < need:
            raise _bad(f"{what} needs {need:.0f} px of height and this tile leaves {max(0, y1 - y0):.0f}.",
                       "Give the tile more rows, or fewer items.", "bento_tile_small")
        return y1 - y0


# --------------------------------------------------------------------------- #
# Tile kinds: each draws one tile and returns the facts it shows
# --------------------------------------------------------------------------- #


def _stack(p: _Pen, t: Tile, big: Sequence[tuple[str, float, Color]], above: str = "", label: str = "") -> None:
    """Centered text: large gradient lines with small ink lines around them, scaled to the tile."""
    b, room, height = p.b, t.w - 44, t.h - 28
    for small in (25, 23, 21, FLOOR + 1):
        head = p.wrap(above, small, "medium", room) if above else []
        tail = p.wrap(label, small, "medium", room) if label else []
        free = height - 1.3 * small * (len(head) + len(tail))
        if free >= 40 * len(big):
            break
    scale = min([free / sum(1.12 * s for _, s, _ in big)]
                + [room / b.width(text, size, "bold") for text, size, _ in big] + [1.0])
    lines = [(s, small, "medium", b.ink) for s in head]
    for text, size, color in big:
        if size * scale < 26:
            raise _bad(f"{text!r} has no room to be the large text of its tile.",
                       "Shorten it or its label, or give the tile more columns or rows.", "bento_text_fit")
        lines.append((text, size * scale, "bold", color))
    lines += [(s, small, "medium", b.ink) for s in tail]
    b.stack(t, lines, across=p.across)


def _stat(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    value = s["value"] if isinstance(s["value"], str) else _fmt(_num(s["value"], "value"), s.get("fmt"))
    color = p.look["accent"] if s.get("accent") or not p.look["stat"] else p.look["stat"]
    _stack(p, t, [(value, min(150, t.h * 0.5), color)], str(s.get("above") or ""), str(s.get("label") or ""))
    return [" ".join(str(x).replace("\n", " ") for x in (s.get("above"), value, s.get("label")) if x)]


def _text(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    room = t.w - 60
    for size in range(64, 27, -2):
        lines = p.wrap(s["text"], size, "bold", room)
        if len(lines) * 1.15 * size <= t.h - (90 if s.get("label") else 40) and all(
            p.b.width(x, size, "bold") <= room for x in lines
        ):
            break
    _stack(p, t, [(x, size, p.look["accent"]) for x in lines], label=str(s.get("label") or ""))
    return []


def _title(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, text, label = p.b, str(s["text"]), str(s.get("label") or "")
    size = min(t.h * 0.42, 130)
    size = p.fit(text, size, "bold", t.w - 120)
    base = t.y + t.h / 2 + 0.36 * size - (18 if label else 0)
    if p.look["dark"]:
        path = b.outline(text, t.cx, base, size, ha="center")
        ends = path.get_extents()
        pad = min(90, ends.x0 - t.x, t.right - ends.x1)
        halo = Tile(ends.x0 - pad, t.y, ends.width + 2 * pad, t.h)
        b.glow([path], p.look["accent"], halo, blur=size / 3, strength=1.5)
        b.glow([path], p.look["accent"], halo, blur=size / 11, strength=1.1)
        b.text(t.cx, base, text, size, b.ink, weight="bold", ha="center", within=t)
    else:
        b.text(t.cx, base, text, size, p.look["accent"], weight="bold", ha="center", within=t, across=p.across)
    if label:
        b.text(t.cx, base + 0.3 * size + 26, label, p.fit(label, 25, "medium", t.w - 60), ha="center", within=t)
    return []


def _chip(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, text, label = p.b, str(s["text"]), str(s.get("label") or "")
    side = 0.62 * min(t.w, t.h)
    if side < 150:
        raise _bad("A chip needs a larger tile.", "Give it at least 4 columns and 4 rows.", "bento_tile_small")
    x, cy = t.cx - side / 2, t.y + t.h / 2
    square = FancyBboxPatch((x, cy - side / 2), side, side, boxstyle="round,pad=0,rounding_size=20")
    halo = square.get_path().transformed(square.get_patch_transform())
    b.glow([halo], p.look["accent"], t, blur=side * 0.11, strength=1.7)
    b.glow([halo], p.look["accent"], t, blur=side * 0.03, strength=1.4)
    b.box(x, cy - side / 2, side, side, ("#2B2B30", "#050507"), 20, edge="#5A5A62", lw=2, z=3)
    size = p.fit(text, side * 0.27, "semibold", side - 40)
    base = cy + 0.36 * size - (0.2 * size if label else 0)
    b.text(t.cx, base, text, size, ("#FFFFFF", "#C9C9D2"), weight="semibold", ha="center", within=t)
    if label:
        small = p.fit(label, max(FLOOR, 0.4 * size), "medium", side - 40)
        b.text(t.cx, base + 0.3 * size + small, label, small, "#B9B9C2", ha="center", within=t)
    return []


def _pairs(values: Any, what: str) -> dict[str, list[float]]:
    """``{name: value}`` or ``{name: [value, comparison]}`` as lists, all of one length."""
    if not isinstance(values, Mapping) or not values:
        raise _bad(f"{what} needs values as a non-empty dict.", 'Pass {"name": number, ...}.')
    out = {str(k): [_num(x, f"{what} value {k!r}", low=0) for x in (v if isinstance(v, (list, tuple)) else [v])]
           for k, v in values.items()}
    if len({len(v) for v in out.values()}) > 1 or len(next(iter(out.values()))) not in (1, 2):
        raise _bad(f"{what} items must all have one value, or all have a value and a comparison.",
                   'Pass {"name": [now, before], ...} for every item.')
    return out


def _key(p: _Pen, names: Any, n: int, what: str) -> list[tuple[str, str]]:
    if n == 1 and not names:
        return []
    if not isinstance(names, (list, tuple)) or len(names) != n:
        raise _bad(f"{what} draws {n} series and needs a name for each.", 'Pass names=["now", "a year ago"].')
    return [(str(name), c) for name, c in zip(names, (p.look["flat"], p.look["gray"]))]


def _bars(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look = p.b, p.look
    data = _pairs(s["values"], "A bars tile")
    fmt = _shared([v for vs in data.values() for v in vs], s.get("fmt"))
    n = len(next(iter(data.values())))
    top, floor = p.header(t, s, _key(p, s.get("names"), n, "This bars tile")), t.bottom - 18
    pitch = min(92.0, p.room(t, top, floor, 34 * len(data), "A bars tile") / len(data))
    top += (floor - top - pitch * len(data)) / 2
    said = [[_fmt(v, fmt) for v in vs] for vs in data.values()]
    wide = [max(b.width(row[i], 24, "semibold") for row in said) for i in range(n)]
    x0 = t.x + PAD + max(b.width(k, 21, "semibold") for k in data) + 22
    x1 = t.right - PAD - sum(wide) - 22 * n
    if x1 - x0 < 80:
        raise _bad("A bars tile has no room left for its bars.", "Give it more columns or shorten the names.", "bento_tile_small")
    most = max(max(v) for v in data.values()) or 1.0
    for i, ((name, vs), row) in enumerate(zip(data.items(), said)):
        mid = top + (i + 0.5) * pitch
        b.text(t.x + PAD, mid + 7, name, 21, weight="semibold", within=t)
        thick = min(30.0, 0.4 * pitch) if n == 1 else min(24.0, 0.36 * pitch)
        thin = 0.6 * thick
        for v, dy, h, color in zip(vs, ((-thick / 2,) if n == 1 else (-(thick + thin + 4) / 2, (thick - thin + 4) / 2)), (thick, thin), (look["accent"], look["gray"])):
            b.box(x0, mid + dy, x1 - x0, h, look["pale"], h / 2, z=2)
            if v:
                flat = isinstance(color, str)
                bar = b.box(x0, mid + dy, v / most * (x1 - x0), h, color if flat else "none", h / 2, z=3)
                if not flat:
                    b.gradient(bar, color, (x0, x1, mid + dy, mid + dy + h), z=3, across=p.across)
        x = t.right - PAD
        for text, w, color in list(zip(row, wide, (look["flat"], look["gray"])))[::-1]:
            b.text(x, mid + 8, text, 24, color, weight="semibold", ha="right", within=t)
            x -= w + 22
    best = max(data, key=lambda k: data[k][0])
    facts = [f"{best} is highest at {_fmt(data[best][0], fmt)}"]
    if n == 2:
        facts.append(f"{best}: {_fmt(data[best][0], fmt)} {s['names'][0]}, {_fmt(data[best][1], fmt)} {s['names'][1]}")
    return facts


def _columns(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look = p.b, p.look
    data = {k: v[0] for k, v in _pairs(s["values"], "A columns tile").items()}
    top, floor = p.header(t, s) + 26, t.bottom - 48
    height = p.room(t, top, floor, 50, "A columns tile")
    step = (t.w - 2 * PAD) / len(data)
    if step < 6:
        raise _bad(f"{len(data)} columns are too many for this tile.", "Bin the values, or give it more columns.", "bento_tile_small")
    most = max(data.values()) or 1.0
    every = math.ceil((max(b.width(k, 19) for k in data) + 12) / step)
    best = max(data, key=lambda k: data[k])
    fmt = _shared(list(data.values()), s.get("fmt"))
    said = {k: _fmt(v, fmt) for k, v in data.items()}
    every_value = len(data) <= 6 and max(b.width(x, 21, "semibold") for x in said.values()) + 8 <= step
    for i, (name, v) in enumerate(data.items()):
        x, h = t.x + PAD + i * step, max(2.0, v / most * height)
        at = (x + step / 2) / W if p.across else i / max(1, len(data) - 1)
        b.box(x + step * 0.1, floor - h, step * 0.8, h, ramp(look["accent"], float(at)), min(6, step * 0.25), z=3)
        if i % every == 0:
            b.text(x + step / 2, t.bottom - 18, name, 19, b.muted, ha="center", within=t)
        if name == best or every_value:
            b.text(x + step / 2, floor - h - 10, said[name], 21, look["flat"] if name == best else b.muted, weight="semibold",
                   ha="center", within=t)
    return [f"{k}: {x}" for k, x in said.items()] if every_value else [f"{best} is highest at {said[best]}"]


def _line(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look, fmt = p.b, p.look, s.get("fmt")
    series, labels = s["series"], [str(x) for x in s["x"]]
    if not isinstance(series, Mapping) or not 1 <= len(series) <= 2:
        raise _bad("A line tile draws one or two series.", 'Pass series={"now": [...], "before": [...]}.')
    data = {str(k): [_num(v, f"Series {k!r}") for v in vs] for k, vs in series.items()}
    if len(labels) < 2 or any(len(v) != len(labels) for v in data.values()):
        raise _bad("Every series needs one value per x label, and at least two of them.", "Match the lengths of x and series.")
    fmt = _shared([v for vs in data.values() for v in vs], fmt)
    names = [(k, c) for k, c in zip(data, (look["flat"], look["gray"]))]
    top, floor = p.header(t, s, names) + 26, t.bottom - 76
    height = p.room(t, top, floor, 50, "A line tile")
    lo, hi = min(0.0, *(min(v) for v in data.values())), max(0.0, *(max(v) for v in data.values()))
    span = (hi - lo) or 1.0
    edge = max(b.width(_fmt(v, fmt), 21, "semibold") for vs in data.values() for v in vs) / 2
    edge = max(edge, b.width(labels[0], 19) / 2, b.width(labels[-1], 19) / 2)
    x0, x1 = t.x + PAD + edge, t.right - PAD - edge
    xs = [x0 + i * (x1 - x0) / (len(labels) - 1) for i in range(len(labels))]
    gap = (x1 - x0) / (len(labels) - 1)
    crowded = gap < 2 * edge + 8
    rows = list(data.values())
    for i, (vs, color) in reversed(list(enumerate(zip(rows, (look["flat"], look["gray"]))))):
        ys = [floor - (v - lo) / span * height for v in vs]
        b.ax.plot(xs, ys, color=color, lw=4.5 * PX, zorder=4 - i, solid_joinstyle="round")
        b.ax.scatter(xs, ys, s=(14 * PX) ** 2, fc=b.fill, ec=color, lw=3.4 * PX, zorder=5 - i)
        for j, (x, y, v) in enumerate(zip(xs, ys, vs)):
            if crowded and j not in (0, len(xs) - 1):
                continue
            other = rows[1 - i][j] if len(rows) == 2 else -math.inf
            over = v > other or (v == other and i == 0)
            b.text(x, y + (-14 if over else 28), _fmt(v, fmt), 21, color, weight="semibold", ha="center", within=t)
    every = math.ceil((max(b.width(k, 19) for k in labels) + 12) / gap)
    for j, (x, name) in enumerate(zip(xs, labels)):
        if j % every == 0:
            b.text(x, t.bottom - 16, name, 19, b.muted, ha="center", within=t)
    return [f"{k} goes from {_fmt(v[0], fmt)} in {labels[0]} to {_fmt(v[-1], fmt)} in {labels[-1]}" for k, v in data.items()]


def _ring(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look = p.b, p.look
    data = {k: v[0] for k, v in _pairs(s["values"], "A ring tile").items()}
    if len(data) > 3 or max(data.values()) > 1:
        raise _bad("A ring tile draws one to three shares between 0 and 1.", 'Pass values={"Power": 0.82}.')
    top, floor = p.header(t, s), t.bottom - 20
    slot = (t.w - 2 * PAD) / len(data)
    r = min(slot / 2 - 8, (p.room(t, top, floor, 110, "A ring tile") - 40) / 2)
    if r < 36:
        raise _bad("The rings would be too small to read.", "Give the tile more columns or rows.", "bento_tile_small")
    for i, (name, v) in enumerate(data.items()):
        cx, cy = t.x + PAD + (i + 0.5) * slot, (top + floor - 40) / 2
        b.arc(cx, cy, r, r * 0.25, 0, 360, look["pale"])
        if v:
            b.arc(cx, cy, r, r * 0.25, 0, 360 * v, look["gray"] if i else look["accent"], z=4)
        size = p.fit(f"{100 * v:.0f}%", 0.46 * r, "bold", 1.3 * r)
        b.text(cx, cy + 0.36 * size, f"{100 * v:.0f}%", size, look["gray"] if i else look["flat"], weight="bold", ha="center", within=t)
        b.text(cx, cy + r + 34, name, p.fit(name, 21, "semibold", slot - 10), weight="semibold", ha="center", within=t)
    return [f"{name}: {100 * v:.0f}%" for name, v in data.items()]


def _gauge(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look, fmt = p.b, p.look, s.get("fmt")
    value, top = _num(s["value"], "value", low=0), _num(s["max"], "max", low=0)
    ref = s.get("reference")
    unit = f" {s['unit']}" if s.get("unit") else ""
    if top <= 0 or value > top or (ref is not None and not 0 <= _num(ref, "reference") <= top):
        raise _bad(f"The gauge ends at {top:g}, below what it has to show.", "Raise max.")
    if ref is not None and not s.get("reference_label"):
        raise _bad("The gray arc of a gauge needs a name.", 'Pass reference_label="planned by 2030".')
    y0, y1 = p.header(t, s), t.bottom - 18
    r = min(p.room(t, y0, y1, 190, "A gauge tile") / 2.12, (t.w - 2 * PAD) / 2 - 8)
    cx, cy = t.cx, (y0 + y1) / 2 - 0.06 * r
    turn = lambda v: -120 + 240 * v / top
    b.arc(cx, cy, r, 0.16 * r, -120, 120, look["pale"])
    if value:
        b.arc(cx, cy, r, 0.16 * r, -120, turn(value), look["accent"], z=4)
    if ref is not None:
        b.arc(cx, cy, 0.8 * r, 0.05 * r, -120, 120, look["pale"])
        b.arc(cx, cy, 0.8 * r, 0.05 * r, -120, turn(ref), look["gray"], z=4)
    for i in range(31):
        a, on = math.radians(-120 + 8 * i), top * i / 30 <= value
        r0, r1 = 0.72 * r, (0.65 if i % 5 == 0 else 0.68) * r
        b.ax.plot([cx + r0 * math.sin(a), cx + r1 * math.sin(a)], [cy - r0 * math.cos(a), cy - r1 * math.cos(a)],
                  color=b.ink if on else look["gray"], lw=(2.6 if i % 5 == 0 else 1.5) * PX, zorder=4)
    a = math.radians(turn(value))
    tip, side = (cx + 0.6 * r * math.sin(a), cy - 0.6 * r * math.cos(a)), (0.045 * r * math.cos(a), 0.045 * r * math.sin(a))
    b.ax.add_patch(Polygon([tip, (cx + side[0], cy + side[1]), (cx - side[0], cy - side[1])], fc=look["flat"], zorder=5))
    b.ax.add_patch(Circle((cx, cy), 0.12 * r, fc=look["pale"], ec=look["gray"], lw=1, zorder=6))
    b.ax.add_patch(Circle((cx, cy), 0.045 * r, fc=look["flat"], zorder=7))
    for v, sign in ((0.0, -1), (top, 1)):  # scale ends, under the ends of the arc
        b.text(cx + sign * 0.8 * r, cy + 0.5 * r + 26, _fmt(v), 19, b.muted, ha="center", within=t)
    text = _fmt(value, fmt)
    size = p.fit(text, 0.44 * r, "bold", 1.15 * r)
    b.text(cx, cy + 0.78 * r, text, size, look["accent"], weight="bold", ha="center", within=t, across=p.across)
    under = f"of {_fmt(ref, fmt)}{unit} {s['reference_label']}" if ref is not None else f"of {_fmt(top)}{unit}"
    b.text(cx, cy + 0.78 * r + 34, under, p.fit(under, 21, "semibold", t.w - 2 * PAD), b.muted, weight="semibold", ha="center", within=t)
    return [f"{text}{unit} {under}"]


def _waffle(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look = p.b, p.look
    value, total = (int(_num(s[k], k, low=0)) for k in ("value", "total"))
    if value != s["value"] or total != s["total"] or not 0 < total <= 400 or value > total:
        raise _bad("A waffle draws one square per item: whole numbers, at most 400, value within total.",
                   "Use a ring tile for shares of larger totals.")
    y0, y1 = p.header(t, s), t.bottom - 22
    w, h = t.w - 2 * PAD, p.room(t, y0, y1, 60, "A waffle tile")
    cols = max(range(1, total + 1), key=lambda c: min(w / c, h / math.ceil(total / c)))
    step = min(w / cols, h / math.ceil(total / cols), 44)
    if step < 9:
        raise _bad("The squares would be too small to count.", "Give the tile more columns or rows.", "bento_tile_small")
    x0, top = t.cx - step * cols / 2, (y0 + y1 - step * math.ceil(total / cols)) / 2
    for i in range(total):
        c, on = i % cols, i < value
        x = x0 + c * step
        hue = ramp(look["accent"], x / W if p.across else c / max(1, cols - 1))
        b.box(x + 0.08 * step, top + i // cols * step + 0.08 * step, 0.84 * step, 0.84 * step, hue if on else b.fill,
              0.18 * step, edge="none" if on else look["gray"], lw=1.8, z=3)
    return [f"{value} of {total}"]


def _blocks(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    b, look, fmt = p.b, p.look, s.get("fmt")
    data = {k: v[0] for k, v in _pairs(s["values"], "A blocks tile").items()}
    fmt = _shared(list(data.values()), fmt)
    unit = f" {s['unit']}" if s.get("unit") else ""
    most = max(data.values())
    if len(data) > 4 or most <= 0:
        raise _bad("A blocks tile compares one to four values, at least one above zero.", "Use a bars tile for more.")
    per = s.get("per")
    if per is None:  # the finest round block that keeps the tallest pile at 30 or fewer
        per = next(m * 10.0**e for e in range(-12, 16) for m in (1, 2, 5) if most / (m * 10.0**e) <= 30)
    per = _num(per, "per")
    if per <= 0 or most / per > 60:
        raise _bad("That is more than 60 blocks in one pile.", "Raise per, or leave it out.")
    y0, y1 = p.header(t, s, note=f"One block is {_fmt(per)}{unit}."), t.bottom - 74
    slot = (t.w - 2 * PAD) / len(data)
    layers = math.ceil(round(most / per) / 6)
    u = min(p.room(t, y0, y1, 60, "A blocks tile") / (2.5 + 0.84 * layers), slot * 0.8 / (5 * 0.866), 44)
    if u < 8:
        raise _bad("The blocks would be too small to count.", "Raise per, or give the tile more rows.", "bento_tile_small")
    for n, (name, v) in enumerate(data.items()):
        cx = t.x + PAD + (n + 0.5) * slot
        project = iso(cx - 0.433 * u, y1 - 2.5 * u, u)
        cells = [(i, j, k) for k in range(layers) for i in range(3) for j in range(2)][: round(v / per)]
        for i, j, k in cells:
            hue = look["gray"] if n else ramp(look["accent"], cx / W if p.across else 0.15 + 0.85 * k / max(1, layers - 1))
            b.cuboid(project, i, j, k * 0.84 * u, 1, 1, 0.84 * u, ramp((hue, "#FFFFFF"), 0.35), hue,
                     ramp((hue, "#10121C"), 0.32), order=3 + k + (i + j) * 0.1, lw=1.5, edge=b.fill)
        text = f"{_fmt(v, fmt)}{unit}"
        b.text(cx, t.bottom - 44, text, p.fit(text, 26, "bold", slot - 10), look["gray"] if n else look["flat"], weight="bold", ha="center", within=t)
        b.text(cx, t.bottom - 17, name, p.fit(name, 19, "medium", slot - 10), b.muted, ha="center", within=t)
    return [f"{name}: {_fmt(v, fmt)}{unit}" for name, v in data.items()]


def _draw(p: _Pen, t: Tile, s: Mapping[str, Any]) -> list[str]:
    if not callable(s["draw"]):
        raise _bad("A draw tile needs a function.", "Pass draw=lambda board, tile: ...")
    s["draw"](p.b, t)
    return []


#: Tile kind: (function, default size, required fields, optional fields).
_HEAD = ("title", "note")
KINDS: dict[str, tuple[Callable[..., list[str]], tuple[int, int], tuple[str, ...], tuple[str, ...]]] = {
    "stat": (_stat, (3, 2), ("value",), ("label", "above", "accent", "fmt")),
    "text": (_text, (4, 2), ("text",), ("label",)),
    "title": (_title, (8, 2), ("text",), ("label",)),
    "chip": (_chip, (4, 4), ("text",), ("label",)),
    "bars": (_bars, (6, 3), ("values",), (*_HEAD, "names", "fmt")),
    "columns": (_columns, (6, 3), ("values",), (*_HEAD, "fmt")),
    "line": (_line, (5, 3), ("x", "series"), (*_HEAD, "fmt")),
    "ring": (_ring, (4, 3), ("values",), _HEAD),
    "gauge": (_gauge, (4, 4), ("value", "max"), (*_HEAD, "reference", "reference_label", "unit", "fmt")),
    "waffle": (_waffle, (4, 3), ("value", "total"), _HEAD),
    "blocks": (_blocks, (4, 3), ("values",), (*_HEAD, "per", "unit", "fmt")),
    "draw": (_draw, (4, 3), ("draw",), ()),
}


def _checked(tile: Any, n: int) -> dict[str, Any]:
    if not isinstance(tile, Mapping):
        raise _bad(f"Tile {n} is a {type(tile).__name__}, not a dict.", 'Pass {"kind": "stat", "value": "42"}.')
    kind = tile.get("kind", "stat")
    if kind not in KINDS:
        close = difflib.get_close_matches(str(kind), KINDS, 1)
        raise _bad(f"Tile {n} has unknown kind {kind!r}.", f"{f'Did you mean {close[0]!r}? ' if close else ''}Kinds: {', '.join(KINDS)}.")
    _, size, need, may = KINDS[kind]
    allowed = {"kind", "size", "at", *need, *may}
    for key in tile:
        if key not in allowed:
            close = difflib.get_close_matches(str(key), allowed, 1)
            raise _bad(f"Tile {n} ({kind}) has no {key!r} field.",
                       f"{f'Did you mean {close[0]!r}? ' if close else ''}Fields: {', '.join((*need, *may, 'size', 'at'))}.")
    for key in need:
        if tile.get(key) is None or (isinstance(tile[key], str) and not tile[key].strip()):
            raise _bad(f"Tile {n} ({kind}) needs {key!r}.", f"Required: {', '.join(need)}.")
    out = {**tile, "kind": kind}
    for key, low in (("size", 1), ("at", 0)):
        pair = tile.get(key, size if key == "size" else None)
        if pair is None:
            continue
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(v) is not int or v < low for v in pair):
            raise _bad(f"Tile {n} has a bad {key!r}: {pair!r}.", f"{key} is [columns, rows] in whole grid cells.")
        out[key] = list(pair)
    return out


def _pack(tiles: Sequence[Mapping[str, Any]], cols: int) -> tuple[list[tuple[int, int]], int, int]:
    """First free place in reading order for each tile: positions, row count, empty cells."""
    taken: set[tuple[int, int]] = set()

    def cells(c: int, r: int, size: Sequence[int]) -> set[tuple[int, int]]:
        return {(c + i, r + j) for i in range(size[0]) for j in range(size[1])}

    places: dict[int, tuple[int, int]] = {}
    for n in sorted(range(len(tiles)), key=lambda n: "at" not in tiles[n]):  # fixed places first
        size, at = tiles[n]["size"], tiles[n].get("at")
        if size[0] > cols or (at and at[0] + size[0] > cols):
            raise _bad(f"Tile {n + 1} runs past the board's {cols} columns.", "Narrow the tile, move it, or raise cols.", "bento_layout")
        if at:
            if cells(*at, size) & taken:
                raise _bad(f"Tile {n + 1} is placed on top of another tile.", "Move it, or leave at out.", "bento_layout")
            c, r = at
        else:
            c, r = next((c, r) for r in range(10_000) for c in range(cols - size[0] + 1) if not cells(c, r, size) & taken)
        places[n] = (c, r)
        taken |= cells(c, r, size)
    rows = max(r for _, r in taken) + 1
    return [places[n] for n in range(len(tiles))], rows, rows * cols - len(taken)


# --------------------------------------------------------------------------- #
# The card
# --------------------------------------------------------------------------- #


class BentoCard:
    """A rendered board. ``summary()`` reports it, ``save()`` writes PNG, SVG, PDF or HTML."""

    def __init__(self, fig: Any, spec: dict[str, Any], tiles: list[dict[str, Any]], report: Mapping[str, Any],
                 advisories: list[dict[str, Any]]) -> None:
        self.fig, self._spec, self.tiles = fig, spec, tiles
        self.issues = list(report["issues"])
        self.advisories = advisories
        self.ship = bool(report["ship"])
        self.saved_path: Path | None = None

    @property
    def ok(self) -> bool:
        return not any(i.get("severity") == "error" for i in self.issues)

    @property
    def facts(self) -> list[str]:
        return [f for t in self.tiles for f in t["facts"]]

    @property
    def headline(self) -> str:
        """The board's title tile, else the first thing it says."""
        texts = [str(s["text"]) for s in self._spec["tiles"] if s["kind"] == "title"]
        return " ".join((texts or self.facts or ["Board"])[0].split())

    @property
    def alt_text(self) -> str:
        parts = [str(s.get("text") or s.get("title") or "") for s in self._spec["tiles"]]
        said = [": ".join(x for x in (head, "; ".join(t["facts"])) if x) for head, t in zip(parts, self.tiles)]
        return ". ".join(" ".join(s.split()).rstrip(".") for s in said if s) + "."

    def to_spec(self) -> dict[str, Any]:
        """The JSON spec that rebuilds this board."""
        if any(t["kind"] == "draw" for t in self._spec["tiles"]):
            raise _bad("A board with a draw tile cannot be written as JSON.", "Use the built-in tile kinds to get a spec.")
        return json.loads(json.dumps({"kind": "bento", **self._spec}, default=float))

    def summary(self) -> dict[str, Any]:
        out = {
            "ok": self.ok, "ship": self.ship, "kind": "bento", "style": self._spec["style"],
            "pixels": [W, round(self.fig.get_figheight() * 100)], "tiles": self.tiles, "facts": self.facts,
            "issues": self.issues, "advisories": self.advisories, "alt_text": self.alt_text,
        }
        if self.saved_path:
            out["path"] = str(self.saved_path)
        return out

    def save(self, path: str | Path, *, scale: float = 4 / 3) -> dict[str, Any]:
        """Write PNG, SVG, PDF or HTML. A PNG carries its spec, so ``bento_from_json`` can reopen it."""
        out = Path(path)
        if out.suffix.lower() not in {".png", ".svg", ".pdf", ".html"}:
            raise _bad(f"A board cannot be saved as {out.suffix or 'a file with no extension'!r}.", "Use .png, .svg, .pdf or .html.")
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".html":
            page = (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{html.escape(self.headline)}</title></head>'
                    f'<body style="margin:0;background:{STYLES[self._spec["style"]]["ground"]}">{self.to_html(scale=scale)}</body></html>\n')
            out.write_text(page, encoding="utf-8")
            self.saved_path = out.resolve()
            return self.summary()
        self.fig.savefig(out, dpi=100 * scale, facecolor=self.fig.get_facecolor())
        if out.suffix.lower() == ".png":
            text = {"mintfig:alt_text": self.alt_text}
            if not any(t["kind"] == "draw" for t in self._spec["tiles"]):
                text["mintfig:bento"] = json.dumps(self.to_spec(), ensure_ascii=False)
            _embed_png_text(out, text)
        self.saved_path = out.resolve()
        return self.summary()

    def to_png(self, *, scale: float = 1.0) -> bytes:
        buffer = io.BytesIO()
        self.fig.savefig(buffer, format="png", dpi=100 * scale, facecolor=self.fig.get_facecolor())
        return buffer.getvalue()

    def to_html(self, *, scale: float = 1.0, png: bytes | None = None) -> str:
        """The board as one ``<img>`` with its alt text and the picture inside it."""
        data = base64.b64encode(png or self.to_png(scale=scale)).decode("ascii")
        return (f'<img class="mf-bento" alt="{html.escape(self.alt_text, quote=True)}" '
                f'style="display:block;width:100%;height:auto" src="data:image/png;base64,{data}">')

    def to_text(self) -> str:
        """What the board says, one fact a line."""
        return "\n".join([self.headline, *(f"  {f}" for f in self.facts if f != self.headline)])

    def _repr_png_(self) -> bytes:
        return self.to_png()


def bento(
    tiles: Sequence[Mapping[str, Any]],
    *,
    style: str = "keynote",
    cols: int = 12,
    aspect: str = "landscape",
    accent: Sequence[str] | None = None,
    source: str | None = None,
    out: str | Path | None = None,
) -> BentoCard:
    """Build a keynote-style board: rounded tiles, one fact or one small chart in each.

    Parameters
    ----------
    tiles
        Dicts with a ``kind`` (``stat`` by default; see :data:`KINDS`) and that kind's fields.
        ``size=[columns, rows]`` sets the tile's share of the grid. Tiles fill the board in
        reading order; ``at=[column, row]`` pins one in place.
    style
        ``"keynote"`` (black, silver numbers, spectrum glow), ``"sheet"`` (light gray, one
        gradient across the board) or ``"dashboard"`` (white cards, teal to blue).
    cols
        Columns in the grid. Rows follow from the tiles and share the board's height.
    aspect
        ``"landscape"`` (16:9), ``"tall"`` (about 4:3), ``"square"`` or ``"portrait"`` (4:5).
    accent
        Two or more hex colors that replace the style's gradient.
    source
        Where the numbers come from, printed under the tiles.
    out
        Save here as well (``.png``, ``.svg``, ``.pdf`` or ``.html``).
    """
    from .figcheck import check

    for value, options, what in ((style, STYLES, "style"), (aspect, ASPECTS, "aspect")):
        if value not in options:
            raise _bad(f"Unknown bento {what} {value!r}.", f"Use one of: {', '.join(options)}.")
    if isinstance(tiles, (str, Mapping)) or not isinstance(tiles, Sequence) or not tiles:
        raise _bad("bento() needs a non-empty list of tiles.", 'Pass [{"kind": "stat", "value": "42", "label": "..."}].')
    if type(cols) is not int or not 1 <= cols <= 24:
        raise _bad(f"cols must be a whole number from 1 to 24, got {cols!r}.", "12 suits most boards.")
    look = dict(STYLES[style])
    if accent is not None:
        from matplotlib.colors import is_color_like

        if isinstance(accent, str) or len(accent) < 2 or not all(is_color_like(c) for c in accent):
            raise _bad("accent is a gradient of two or more colors.", 'Pass accent=["#2FE0C2", "#2C5FDB"].')
        look["accent"] = tuple(accent)
        look["flat"] = _readable(ramp(accent, 0.7), look["tile"], ink=look["ink"])

    specs = [_checked(t, n) for n, t in enumerate(tiles, 1)]
    places, rows, empty = _pack(specs, cols)
    board = Board(cols=cols, rows=rows, height=ASPECTS[aspect], footer=34 if source else 0,
                  **{k: look[k] for k in ("ground", "tile", "ink", "muted", "edge", "radius")})
    if board.h / rows < 60:
        raise _bad(f"{rows} rows are too many for a {aspect} board.", "Use fewer rows, more cols, or a taller aspect.", "bento_layout")
    pen, done = _Pen(board, look), []
    for n, (spec, (c, r)) in enumerate(zip(specs, places), 1):
        place = board.tile(c, r, *spec["size"])
        try:
            facts = KINDS[spec["kind"]][0](pen, place, spec)
        except ExplainError as exc:
            raise ExplainError(f"Tile {n} ({spec['kind']}): {exc.message}", fix_hint=exc.fix_hint, rule=exc.rule) from None
        done.append({"kind": spec["kind"], "at": [c, r], "size": spec["size"], "facts": facts})
    if source:
        size = pen.fit(source, 19, "regular", W - 60)
        board.text(24, board.h - 17, source, size, board.muted, weight="regular")

    advisories = []
    if empty:
        advisories.append({"rule": "bento_gap", "severity": "info", "message": f"{empty} grid cells are empty.",
                           "fix_hint": f"Resize tiles so they fill {cols} columns by {rows} rows."})
    if not source:
        advisories.append({"rule": "bento_source", "severity": "info", "message": "The board does not say where its numbers come from.",
                           "fix_hint": "Pass source=."})
    kept = {"tiles": specs, "style": style, "cols": cols, "aspect": aspect,
            **({"accent": list(accent)} if accent else {}), **({"source": source} if source else {})}
    card = BentoCard(board.fig, kept, done, check(board.fig, width="slide", dpi=100), advisories)
    if out is not None:
        card.save(out)
    return card


def _readable(color: str, ground: str, *, ink: str) -> str:
    """``color`` moved toward the ink until text in it reads on ``ground`` (WCAG 4.5:1)."""
    from matplotlib.colors import to_rgb

    def light(c: str) -> float:
        r, g, b = ((v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in to_rgb(c))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    for step in range(11):
        shade = ramp((color, ink), step / 10)
        hi, lo = sorted((light(shade), light(ground)), reverse=True)
        if (hi + 0.05) / (lo + 0.05) >= 4.5:
            return shade
    return ink


# --------------------------------------------------------------------------- #
# JSON & CLI
# --------------------------------------------------------------------------- #

EXAMPLE_BENTO_SPEC: dict[str, Any] = {
    "style": "keynote",
    "tiles": [
        {"kind": "title", "text": "Release 2.0", "label": "Example numbers", "size": [8, 2]},
        {"kind": "stat", "above": "Up to", "value": "3.1×", "label": "faster cold start", "size": [4, 2]},
        {"kind": "bars", "title": "Every stage got faster", "note": "Seconds, lower is better", "size": [6, 3],
         "values": {"Load": [1.2, 3.4], "Parse": [0.8, 1.9], "Render": [0.5, 1.1]}, "names": ["2.0", "1.0"]},
        {"kind": "ring", "title": "Tests that pass", "values": {"2.0": 0.98, "1.0": 0.91}, "size": [3, 3]},
        {"kind": "stat", "value": 412, "label": "issues closed", "size": [3, 3]},
    ],
    "source": "Synthetic example",
}


def bento_from_json(spec: Mapping[str, Any] | str | Path) -> BentoCard:
    """Rebuild a board from a spec dict, a ``.json`` file, or a PNG saved by :meth:`BentoCard.save`."""
    if isinstance(spec, (str, Path)):
        path = Path(spec)
        if path.suffix.lower() == ".png":
            text = read_png_text(path).get("mintfig:bento")
            if text is None:
                raise _bad(f"{path.name} does not carry a bento spec.", "Use a PNG saved by mint.bento without draw tiles.")
        else:
            text = path.read_text(encoding="utf-8")
        spec = json.loads(text)
    if not isinstance(spec, Mapping):
        raise _bad("A bento spec is a JSON object.", "`mintfig bento --example` prints one.")
    known = {"tiles", "style", "cols", "aspect", "accent", "source"}
    if unknown := sorted(set(spec) - known - {"kind"}):
        raise _bad(f"A bento spec has no {unknown[0]!r} field.", f"Fields: {', '.join(sorted(known))}.")
    return bento(spec.get("tiles") or [], **{k: v for k, v in spec.items() if k in known - {"tiles"}})


def cli_bento(argv: Sequence[str] | None = None) -> int:
    """``mintfig bento``: a JSON spec in, a board out."""
    parser = argparse.ArgumentParser(prog="mintfig bento", description="Render a keynote-style board of tiles from a JSON spec.")
    parser.add_argument("spec", nargs="?", help="Bento JSON file, a PNG saved by mint.bento, or '-' for stdin.")
    parser.add_argument("--out", "-o", help="Output path (.png, .svg, .pdf or .html).")
    parser.add_argument("--style", choices=sorted(STYLES), help="Override the spec's style.")
    parser.add_argument("--example", action="store_true", help="Print an example spec and exit.")
    args = parser.parse_args(argv)
    if args.example:
        print(json.dumps(EXAMPLE_BENTO_SPEC, indent=2, ensure_ascii=False))
        return 0
    if not args.spec:
        parser.print_help()
        return 2
    try:
        spec: Any = args.spec
        if spec == "-":
            spec = json.loads(sys.stdin.read())
        elif args.style and not spec.lower().endswith(".png"):
            spec = json.loads(Path(spec).read_text(encoding="utf-8"))
        elif args.style:
            spec = json.loads(read_png_text(spec).get("mintfig:bento", "null"))
        if args.style and isinstance(spec, Mapping):
            spec = {**spec, "style": args.style}
        card = bento_from_json(spec)
        summary = card.save(args.out) if args.out else card.summary()
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["ship"] else 1
