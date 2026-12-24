"""Vector pictograms for workflow schematics, drawn on a unit square in a look's colours.

Every glyph is a few filled shapes with one dark outline weight, so a row of them reads as a
set. Coordinates run 0 to 1 with the origin at the bottom left.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path

from .looks import lighten, mix

__all__ = ["GLYPHS", "draw_glyph"]


class Pen:
    """Draws in unit coordinates onto an axes, scaled and moved to its spot."""

    def __init__(self, ax: Any, x: float, y: float, size: float, color: str, accent: str, lw: float) -> None:
        self.ax, self.x, self.y, self.s, self.lw = ax, x, y, size, lw
        self.main, self.accent = color, accent
        self.edge = mix(color, "#0F1419", 0.55)
        self.pale, self.soft = lighten(color, 0.80), lighten(color, 0.45)
        self.out: list[Any] = []

    def p(self, pts: Any) -> np.ndarray:
        return np.asarray(pts, float) * self.s + (self.x, self.y)

    def add(self, patch: Any) -> None:
        self.ax.add_patch(patch)
        self.out.append(patch)

    def _kw(self, face: str | None, edge: str | None, lw: float, z: float) -> dict[str, Any]:
        return {"facecolor": face or "none", "edgecolor": edge or "none", "linewidth": self.lw * lw if edge else 0, "zorder": 3 + z, "joinstyle": "round", "clip_on": False}

    def poly(self, pts: Any, face: str | None = None, edge: str | None = "", lw: float = 1.0, z: float = 0) -> None:
        self.add(Polygon(self.p(pts), closed=True, **self._kw(face, self.edge if edge == "" else edge, lw, z)))

    def circle(self, x: float, y: float, r: float, face: str | None = None, edge: str | None = "", lw: float = 1.0, z: float = 0) -> None:
        kw = self._kw(face, self.edge if edge == "" else edge, lw, z)
        kw.pop("joinstyle")
        self.add(Circle(tuple(self.p((x, y))), r * self.s, **kw))

    def oval(self, x: float, y: float, w: float, h: float, face: str | None = None, edge: str | None = "", angle: float = 0, lw: float = 1.0, z: float = 0) -> None:
        kw = self._kw(face, self.edge if edge == "" else edge, lw, z)
        kw.pop("joinstyle")
        self.add(Ellipse(tuple(self.p((x, y))), w * self.s, h * self.s, angle=angle, **kw))

    def box(self, x: float, y: float, w: float, h: float, r: float = 0.05, face: str | None = None, edge: str | None = "", lw: float = 1.0, z: float = 0) -> None:
        kw = self._kw(face, self.edge if edge == "" else edge, lw, z)
        if r <= 0:
            self.add(Rectangle(tuple(self.p((x, y))), w * self.s, h * self.s, **kw))
            return
        self.add(FancyBboxPatch(tuple(self.p((x + r, y + r))), (w - 2 * r) * self.s, (h - 2 * r) * self.s, boxstyle=f"round,pad={r * self.s},rounding_size={r * self.s}", mutation_aspect=1, **kw))

    def line(self, pts: Any, color: str | None = None, lw: float = 1.0, z: float = 1) -> None:
        q = self.p(pts)
        self.add(PathPatch(Path(q), facecolor="none", edgecolor=color or self.edge, linewidth=self.lw * lw, capstyle="round", joinstyle="round", zorder=3 + z, clip_on=False))

    def smooth(self, pts: Any, face: str | None = None, edge: str | None = "", lw: float = 1.0, z: float = 0) -> None:
        """A closed curve through ``pts``."""
        q = np.asarray(pts, float)
        n = len(q)
        t = np.linspace(0, 1, 10, endpoint=False)[:, None]
        out = []
        for i in range(n):
            a, b, c, d = q[i - 1], q[i], q[(i + 1) % n], q[(i + 2) % n]
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
        self.poly(np.concatenate(out), face, edge, lw, z)


def _cell(p: Pen) -> None:
    a = np.linspace(0, 2 * np.pi, 11, endpoint=False)
    r = 0.44 + 0.035 * np.cos(3 * a + 0.6) + 0.02 * np.sin(5 * a)
    p.smooth(np.column_stack([0.5 + r * np.cos(a), 0.5 + 0.92 * r * np.sin(a)]), p.pale)
    p.circle(0.55, 0.53, 0.17, p.soft, z=1)
    p.circle(0.59, 0.56, 0.06, p.main, None, z=2)
    for x, y, g in ((0.27, 0.62, 30), (0.33, 0.29, -35), (0.71, 0.27, 20)):
        p.oval(x, y, 0.15, 0.07, p.accent, angle=g, lw=0.7, z=1)


def _bacteria(p: Pen) -> None:
    for x, y, g, c in ((0.36, 0.64, 35, p.soft), (0.62, 0.36, -20, p.pale)):
        d = np.array([math.cos(math.radians(g)), math.sin(math.radians(g))])
        n = np.array([-d[1], d[0]])
        a = np.linspace(-np.pi / 2, np.pi / 2, 14)
        cap = [(0.15 + 0.12 * math.cos(q), 0.12 * math.sin(q)) for q in a] + [(-0.15 - 0.12 * math.cos(q), -0.12 * math.sin(q)) for q in a]
        p.poly([np.array([x, y]) + u * d + v * n for u, v in cap], c)
        s = np.linspace(0, 1, 26)
        p.line([np.array([x, y]) - d * (0.27 + 0.26 * q) + n * 0.045 * math.sin(q * 11) for q in s], lw=0.8)
        for u in (-0.1, 0.03, 0.14):
            q = np.array([x, y]) + u * d + 0.02 * n
            p.circle(q[0], q[1], 0.024, p.accent, None, z=1)


def _dna(p: Pen) -> None:
    t = np.linspace(0, 1, 90)
    a, b = 0.5 + 0.21 * np.cos(2 * np.pi * 1.25 * t + 0.4), 0.5 - 0.21 * np.cos(2 * np.pi * 1.25 * t + 0.4)
    y = 0.05 + 0.90 * t
    for i in range(5, 88, 8):
        if abs(a[i] - b[i]) > 0.07:
            mid = (a[i] + b[i]) / 2
            p.line([(a[i], y[i]), (mid, y[i])], p.accent, 1.3, z=0)
            p.line([(mid, y[i]), (b[i], y[i])], p.soft, 1.3, z=0)
    p.line(np.column_stack([a, y]), p.edge, 3.4)
    p.line(np.column_stack([a, y]), p.main, 2.0, z=1.1)
    p.line(np.column_stack([b, y]), p.edge, 3.4, z=1.2)
    p.line(np.column_stack([b, y]), p.soft, 2.0, z=1.3)


def _protein(p: Pen) -> None:
    pts = [(0.24, 0.30, 0.17), (0.42, 0.58, 0.20), (0.64, 0.36, 0.19), (0.72, 0.65, 0.16), (0.34, 0.80, 0.12), (0.52, 0.22, 0.14)]
    for x, y, r in pts:
        p.circle(x, y, r, p.soft)
    for x, y, r in pts:
        p.circle(x, y, r - 0.018, p.pale, None, z=1)
    p.circle(0.42, 0.58, 0.075, p.accent, z=2, lw=0.7)
    p.circle(0.64, 0.36, 0.05, p.main, z=2, lw=0.7)


def _person(p: Pen) -> None:
    p.poly([(0.16, 0.04), (0.18, 0.26), (0.30, 0.42), (0.50, 0.46), (0.70, 0.42), (0.82, 0.26), (0.84, 0.04)], p.soft)
    p.circle(0.5, 0.70, 0.20, p.pale, z=1)


def _people(p: Pen) -> None:
    for x, y, s, c in ((0.20, 0.10, 0.62, p.pale), (0.62, 0.10, 0.62, p.pale), (0.36, 0.0, 0.80, p.soft)):
        u = lambda a, x=x, y=y, s=s: [(x + (q - 0.18) * s * 0.55, y + r * s) for q, r in a]
        p.poly(u([(0.10, 0.04), (0.14, 0.30), (0.32, 0.46), (0.50, 0.49), (0.68, 0.46), (0.86, 0.30), (0.90, 0.04)]), c, z=1 if s > 0.7 else 0)
        cx, cy = u([(0.5, 0.72)])[0]
        p.circle(cx, cy, 0.17 * s, c, z=1.5 if s > 0.7 else 0.5)


def _tube(p: Pen) -> None:
    p.poly([(0.34, 0.88), (0.34, 0.34), (0.44, 0.08), (0.56, 0.08), (0.66, 0.34), (0.66, 0.88)], "white")
    p.poly([(0.355, 0.52), (0.355, 0.345), (0.45, 0.10), (0.55, 0.10), (0.645, 0.345), (0.645, 0.52)], p.main, None, z=1)
    p.box(0.28, 0.84, 0.44, 0.10, 0.03, p.soft, z=2)
    for y in (0.62, 0.70):
        p.line([(0.56, y), (0.64, y)], lw=0.7, z=2)


def _flask(p: Pen) -> None:
    p.poly([(0.40, 0.92), (0.40, 0.60), (0.12, 0.14), (0.16, 0.07), (0.84, 0.07), (0.88, 0.14), (0.60, 0.60), (0.60, 0.92)], "white")
    p.poly([(0.292, 0.40), (0.145, 0.15), (0.175, 0.095), (0.825, 0.095), (0.855, 0.15), (0.708, 0.40)], p.main, None, z=1)
    for x, y, r in ((0.42, 0.24, 0.045), (0.60, 0.19, 0.03), (0.55, 0.31, 0.025)):
        p.circle(x, y, r, p.pale, None, z=2)
    p.box(0.35, 0.89, 0.30, 0.07, 0.02, p.soft, z=2)


def _dish(p: Pen) -> None:
    p.oval(0.5, 0.40, 0.92, 0.46, p.soft)
    p.oval(0.5, 0.47, 0.92, 0.46, "white", z=1)
    p.oval(0.5, 0.47, 0.80, 0.37, p.pale, None, z=1.5)
    for x, y, r in ((0.34, 0.52, 0.05), (0.52, 0.42, 0.065), (0.68, 0.53, 0.045), (0.46, 0.57, 0.03), (0.63, 0.40, 0.03), (0.29, 0.42, 0.03)):
        p.oval(x, y, 2 * r, 1.3 * r, p.accent, lw=0.6, z=2)


def _microscope(p: Pen) -> None:
    p.box(0.18, 0.05, 0.64, 0.10, 0.03, p.main)
    a = np.linspace(-0.55, 1.35, 24)
    p.line([(0.44 + 0.30 * math.cos(q), 0.44 + 0.30 * math.sin(q)) for q in a], p.edge, 6.5, z=0)
    p.line([(0.44 + 0.30 * math.cos(q), 0.44 + 0.30 * math.sin(q)) for q in a], p.soft, 4.4, z=0.1)
    p.poly([(0.24, 0.62), (0.38, 0.55), (0.55, 0.90), (0.41, 0.97)], p.pale, z=1)
    p.poly([(0.21, 0.48), (0.30, 0.44), (0.36, 0.56), (0.27, 0.605)], p.main, z=1)
    p.box(0.16, 0.30, 0.34, 0.055, 0.015, p.accent, z=1)
    p.line([(0.62, 0.17), (0.62, 0.24)], p.edge, 4.0, z=0)


def _beam(p: Pen) -> None:
    p.box(0.02, 0.36, 0.30, 0.28, 0.04, p.main)
    p.poly([(0.32, 0.56), (0.32, 0.44), (0.62, 0.49), (0.62, 0.51)], p.accent, None, z=-0.5)
    p.poly([(0.62, 0.36), (0.76, 0.50), (0.62, 0.64), (0.48, 0.50)], p.pale, z=1)
    for g in (-28, -10, 10, 28):
        d = (math.cos(math.radians(g)), math.sin(math.radians(g)))
        p.line([(0.70 + 0.05 * d[0], 0.5 + 0.12 * d[1]), (0.70 + 0.27 * d[0], 0.5 + 0.52 * d[1])], p.accent, 1.1, z=0)


def _crystal(p: Pen) -> None:
    f = {(i, j, k): (0.17 + 0.44 * i + 0.22 * k, 0.12 + 0.44 * j + 0.20 * k) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    edges = [(a, b) for a in f for b in f if a < b and sum(abs(q - r) for q, r in zip(a, b, strict=True)) == 1]
    p.poly([f[0, 0, 0], f[1, 0, 0], f[1, 1, 0], f[0, 1, 0]], p.pale, None, z=-0.5)
    p.poly([f[1, 0, 0], f[1, 0, 1], f[1, 1, 1], f[1, 1, 0]], lighten(p.main, 0.62), None, z=-0.5)
    p.poly([f[0, 1, 0], f[1, 1, 0], f[1, 1, 1], f[0, 1, 1]], lighten(p.main, 0.9), None, z=-0.5)
    for a, b in edges:
        p.line([f[a], f[b]], lw=0.9, z=0)
    cx, cy = np.mean(list(f.values()), axis=0)
    p.circle(cx, cy, 0.105, p.accent, z=1)
    for q, (x, y) in f.items():
        p.circle(x, y, 0.062, p.main if q[2] == 0 else p.soft, z=1.5, lw=0.8)


def _network(p: Pen) -> None:
    cols = [(0.12, (0.25, 0.5, 0.75)), (0.5, (0.14, 0.38, 0.62, 0.86)), (0.88, (0.36, 0.64))]
    for (x0, a), (x1, b) in itertools.pairwise(cols):
        for y0 in a:
            for y1 in b:
                p.line([(x0, y0), (x1, y1)], p.soft, 0.6, z=0)
    for (x, ys), c in zip(cols, (p.pale, p.main, p.accent), strict=True):
        for y in ys:
            p.circle(x, y, 0.078, c, z=1, lw=0.9)


def _database(p: Pen) -> None:
    for y in (0.16, 0.40, 0.64):
        p.box(0.16, y, 0.68, 0.16, 0.0, p.soft, None, z=y)
        p.line([(0.16, y), (0.16, y + 0.17)], z=y + 0.01)
        p.line([(0.84, y), (0.84, y + 0.17)], z=y + 0.01)
        p.oval(0.5, y, 0.68, 0.17, p.soft, z=y - 0.01)
        p.oval(0.5, y + 0.17, 0.68, 0.17, p.pale if y > 0.6 else p.main, z=y + 0.02)
    p.circle(0.72, 0.30, 0.0, None, None)


def _chart(p: Pen) -> None:
    for x, h, c in ((0.20, 0.30, p.pale), (0.42, 0.50, p.soft), (0.64, 0.74, p.main)):
        p.box(x, 0.12, 0.16, h, 0.0, c)
    p.line([(0.10, 0.95), (0.10, 0.12), (0.93, 0.12)], lw=1.4)


def _droplet(p: Pen) -> None:
    a = np.linspace(-0.22 * np.pi, 1.22 * np.pi, 40)
    body = [(0.5 + 0.30 * math.cos(-q), 0.36 + 0.30 * math.sin(-q)) for q in a]
    p.poly([(0.5, 0.96), *[(x, y) for x, y in body]], p.soft)
    p.add(Wedge(tuple(p.p((0.5, 0.36))), 0.21 * p.s, 190, 262, width=0.05 * p.s, facecolor="white", linewidth=0, zorder=5))


def _chip(p: Pen) -> None:
    for q in (0.30, 0.43, 0.57, 0.70):
        for a, b in (((q, 0.05), (q, 0.95)), ((0.05, q), (0.95, q))):
            p.line([a, b], lw=1.2, z=0)
    p.box(0.17, 0.17, 0.66, 0.66, 0.06, p.main, z=1)
    p.box(0.32, 0.32, 0.36, 0.36, 0.03, p.accent, z=2)


def _battery(p: Pen) -> None:
    p.box(0.40, 0.85, 0.20, 0.10, 0.02, p.main)
    p.box(0.22, 0.05, 0.56, 0.82, 0.07, "white", z=0.5)
    for y, c in ((0.12, p.main), (0.35, p.soft), (0.58, p.pale)):
        p.box(0.29, y, 0.42, 0.18, 0.02, c, None, z=1)


def _leaf(p: Pen) -> None:
    t = np.linspace(0, 1, 30)
    up = np.column_stack([0.12 + 0.76 * t, 0.12 + 0.76 * t + 0.34 * np.sin(np.pi * t) ** 0.9])
    dn = np.column_stack([0.12 + 0.76 * t + 0.34 * np.sin(np.pi * t) ** 0.9, 0.12 + 0.76 * t])
    p.poly(np.vstack([up, dn[::-1]]), p.soft)
    p.line([(0.04, 0.04), (0.80, 0.80)], lw=1.2)
    for q in (0.32, 0.48, 0.64):
        p.line([(q, q), (q - 0.02, q + 0.19)], lw=0.7)
        p.line([(q, q), (q + 0.19, q - 0.02)], lw=0.7)


def _telescope(p: Pen) -> None:
    p.line([(0.48, 0.48), (0.30, 0.05)], lw=2.0, z=0)
    p.line([(0.48, 0.48), (0.66, 0.05)], lw=2.0, z=0)
    p.poly([(0.10, 0.42), (0.17, 0.27), (0.56, 0.45), (0.49, 0.60)], p.soft, z=1)
    p.poly([(0.46, 0.63), (0.56, 0.41), (0.92, 0.58), (0.82, 0.80)], p.main, z=1.2)
    for x, y, r in ((0.22, 0.84, 0.035), (0.46, 0.92, 0.022), (0.10, 0.66, 0.022)):
        p.poly([(x + (r if k % 2 else 2.4 * r) * math.cos(k * math.pi / 4 + math.pi / 2), y + (0.6 * r if k % 2 else 2.4 * r) * math.sin(k * math.pi / 4 + math.pi / 2)) for k in range(8)], p.accent, None)


def _robot(p: Pen) -> None:
    p.box(0.12, 0.04, 0.42, 0.11, 0.03, p.main)
    p.line([(0.33, 0.16), (0.26, 0.54), (0.62, 0.80), (0.80, 0.52)], p.edge, 8.0, z=0)
    p.line([(0.33, 0.16), (0.26, 0.54), (0.62, 0.80), (0.80, 0.52)], p.soft, 5.8, z=0.1)
    for x, y in ((0.33, 0.17), (0.26, 0.54), (0.62, 0.80)):
        p.circle(x, y, 0.078, p.accent, z=1)
    p.line([(0.71, 0.36), (0.71, 0.46), (0.89, 0.46), (0.89, 0.36)], lw=2.4, z=1)
    p.box(0.75, 0.20, 0.10, 0.18, 0.02, p.pale, z=0.5)


def _mouse(p: Pen) -> None:
    t = np.linspace(0, 1, 26)
    p.line(np.column_stack([0.14 - 0.12 * np.sin(2.6 * t), 0.24 + 0.46 * t]), p.edge, 2.0, z=-0.2)
    p.smooth([(0.10, 0.22), (0.16, 0.46), (0.40, 0.60), (0.64, 0.52), (0.82, 0.42), (0.96, 0.27), (0.86, 0.18), (0.50, 0.15), (0.22, 0.14)], p.soft)
    p.circle(0.66, 0.56, 0.115, p.pale, z=1)
    p.circle(0.66, 0.56, 0.055, p.accent, None, z=1.1)
    p.circle(0.81, 0.35, 0.022, p.edge, None, z=2)


def _virus(p: Pen) -> None:
    for k in range(11):
        a = 2 * math.pi * k / 11
        d = np.array([math.cos(a), math.sin(a)])
        p.line([0.5 + 0.28 * d, 0.5 + 0.42 * d], lw=1.6, z=0)
        p.circle(*(0.5 + 0.43 * d), 0.045, p.accent, z=0.5, lw=0.8)
    p.circle(0.5, 0.5, 0.30, p.soft, z=1)
    s = np.linspace(0, 1, 40)
    p.line(np.column_stack([0.34 + 0.32 * s, 0.5 + 0.10 * np.sin(s * 15)]), p.main, 1.8, z=2)


def _gear(p: Pen) -> None:
    pts = []
    for k in range(9):
        a = 2 * math.pi * k / 9
        for da, r in ((-0.20, 0.33), (-0.13, 0.45), (0.13, 0.45), (0.20, 0.33)):
            pts.append((0.5 + r * math.cos(a + da), 0.5 + r * math.sin(a + da)))
    p.poly(pts, p.soft)
    p.circle(0.5, 0.5, 0.15, "white", z=1)


def _document(p: Pen) -> None:
    p.poly([(0.18, 0.04), (0.18, 0.96), (0.62, 0.96), (0.82, 0.76), (0.82, 0.04)], "white")
    p.poly([(0.62, 0.96), (0.62, 0.76), (0.82, 0.76)], p.soft, z=1)
    for y, w in ((0.60, 0.46), (0.48, 0.38)):
        p.line([(0.28, y), (0.28 + w, y)], p.soft, 1.5)
    for x, h, c in ((0.30, 0.12, p.soft), (0.44, 0.20, p.main), (0.58, 0.27, p.accent)):
        p.box(x, 0.12, 0.10, h, 0, c, None, z=1)


def _wave(p: Pen) -> None:
    t = np.linspace(0, 1, 120)
    y = 0.5 + 0.36 * np.exp(-((t - 0.5) ** 2) / 0.045) * np.sin(2 * np.pi * 7 * t)
    p.line(np.column_stack([0.04 + 0.92 * t, y]), p.main, 2.0)


GLYPHS: dict[str, Callable[[Pen], None]] = {
    "cell": _cell, "bacteria": _bacteria, "virus": _virus, "dna": _dna, "protein": _protein, "mouse": _mouse, "person": _person, "people": _people,
    "tube": _tube, "flask": _flask, "dish": _dish, "droplet": _droplet, "leaf": _leaf, "microscope": _microscope, "beam": _beam, "telescope": _telescope,
    "wave": _wave, "crystal": _crystal, "battery": _battery, "chip": _chip, "robot": _robot, "network": _network, "database": _database,
    "gear": _gear, "chart": _chart, "document": _document,
}  # fmt: skip


def draw_glyph(ax: Any, name: str, x: float, y: float, size: float, color: str, accent: str, *, lw: float = 0.7) -> Sequence[Any]:
    """Draw glyph ``name`` in a ``size`` square whose lower-left corner is ``(x, y)`` (data units)."""
    pen = Pen(ax, x, y, size, color, accent, lw)
    GLYPHS[name](pen)
    return pen.out
