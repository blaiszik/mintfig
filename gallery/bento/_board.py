"""Bento boards: one 16:9 canvas of rounded tiles, each holding one fact or one small chart.

All coordinates are board pixels with y pointing down. Tiles sit on a grid of cells, and text
that would leave its tile raises instead of shipping.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, get_font_names
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Wedge
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image, ImageFilter

import mintfig as mint

OUT_DIR = Path(__file__).resolve().parents[1] / "output" / "bento"
W = 1920
PX = 72 / 100  # points per board pixel: the figure is drawn at 100 dpi
_HAVE = set(get_font_names())
FONT = next(f for f in ("Inter Display", "Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")
            if f in _HAVE)
Color = str | Sequence[str]  # one color, or the stops of a gradient


@dataclass(frozen=True)
class Tile:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


def ramp(stops: Sequence[str], t: Any) -> Any:
    """Colors along a gradient at ``t`` in 0..1: a hex string, or RGBA rows for an array."""
    colors = LinearSegmentedColormap.from_list("ramp", list(stops))(np.clip(t, 0, 1))
    return to_hex(colors) if np.ndim(t) == 0 else colors


class Board:
    """The canvas: ``tile`` lays out the grid, everything else draws in pixels."""

    def __init__(self, *, cols: int, rows: int, ground: str, tile: str, ink: str, muted: str,
                 edge: str = "none", radius: float = 24, gap: float = 16, footer: float = 34,
                 height: float = 1080) -> None:
        self.h = height
        self.cols, self.rows, self.gap, self.radius, self.footer = cols, rows, gap, radius, footer
        self.ground, self.fill, self.ink, self.muted, self.edge = ground, tile, ink, muted, edge
        self.fig = plt.figure(figsize=(W / 100, height / 100), dpi=100, facecolor=ground)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, W), ylim=(self.h, 0), xticks=[], yticks=[])
        self.ax.axis("off")
        self.ax.set_autoscale_on(False)

    # --- layout -----------------------------------------------------------------------------
    def tile(self, col: float, row: float, cols: float, rows: float, *, fill: str | None = None) -> Tile:
        g = self.gap
        cw, rh = (W - g) / self.cols, (self.h - g - self.footer) / self.rows
        t = Tile(g + col * cw, g + row * rh, cols * cw - g, rows * rh - g)
        self.box(t.x, t.y, t.w, t.h, fill or self.fill, self.radius, edge=self.edge)
        return t

    def box(self, x: float, y: float, w: float, h: float, color: Color, radius: float = 6, *,
            edge: str = "none", lw: float = 1.4, z: float = 1) -> FancyBboxPatch:
        r = min(radius, w / 2, h / 2)
        flat = isinstance(color, str)
        patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", zorder=z,
                               fc=color if flat else "none", ec=edge, lw=lw * PX)
        self.ax.add_patch(patch)
        if not flat:
            self.gradient(patch, color, (x, x + w, y, y + h), z=z)
        return patch

    # --- color ------------------------------------------------------------------------------
    def image(self, pixels: np.ndarray, x0: float, x1: float, y0: float, y1: float, *, z: float, clip: Any) -> None:
        im = self.ax.imshow(pixels, extent=(x0, x1, y1, y0), aspect="auto", interpolation="bilinear", zorder=z)
        im.set_clip_path(clip)
        self.ax.set(xlim=(0, W), ylim=(self.h, 0), xticks=[], yticks=[])

    def gradient(self, clip: Any, stops: Sequence[str], span: tuple[float, float, float, float], *,
                 z: float = 2, slant: float = 0.25, across: tuple[float, float] | None = None) -> None:
        """Fill ``clip`` left to right. ``across`` keys the color to the board, not the shape."""
        x0, x1, y0, y1 = span
        a, b = across or (x0, x1)
        xs, ys = np.linspace(x0, x1, 256), np.linspace(-0.5, 0.5, 32)
        at = np.clip((xs[None, :] - a) / (b - a) + slant * ys[:, None] * (y1 - y0) / (b - a), 0, 1)
        self.image(ramp(stops, at), x0, x1, y0, y1, z=z, clip=clip)

    def glow(self, shapes: Sequence[Any], stops: Sequence[str], tile: Tile, *, blur: float, strength: float = 1.0,
             z: float = 1.5) -> None:
        """Light spilling from ``shapes`` (paths in board pixels), kept inside ``tile``."""
        sheet = Figure(figsize=(tile.w / 100, tile.h / 100), dpi=100, facecolor="black")
        FigureCanvasAgg(sheet)
        ax = sheet.add_axes((0, 0, 1, 1), xlim=(tile.x, tile.right), ylim=(tile.bottom, tile.y))
        ax.axis("off")
        for path in shapes:
            ax.add_patch(PathPatch(path, fc="white", ec="none"))
        sheet.canvas.draw()
        mask = Image.fromarray(np.asarray(sheet.canvas.buffer_rgba())[..., 0]).filter(ImageFilter.GaussianBlur(blur))
        alpha = np.clip(np.asarray(mask, float) / 255 * strength, 0, 1)
        rgba = ramp(stops, np.tile(np.linspace(0, 1, alpha.shape[1]), (alpha.shape[0], 1)))
        rgba[..., 3] = alpha
        self.image(rgba, tile.x, tile.right, tile.y, tile.bottom, z=z, clip=self.clip(tile))

    def clip(self, t: Tile) -> FancyBboxPatch:
        return FancyBboxPatch((t.x, t.y), t.w, t.h, boxstyle=f"round,pad=0,rounding_size={self.radius}",
                              transform=self.ax.transData)

    # --- text -------------------------------------------------------------------------------
    def _font(self, weight: str) -> FontProperties:
        return FontProperties(family=FONT, weight=weight)

    def outline(self, text: str, x: float, baseline: float, size: float, *, weight: str = "bold",
                ha: str = "left") -> Any:
        """``text`` as a path in board pixels."""
        path = TextPath((0, 0), text, size=size, prop=self._font(weight))
        box = path.get_extents()
        left = {"left": x - box.x0, "center": x - (box.x0 + box.x1) / 2, "right": x - box.x1}[ha]
        return path.transformed(Affine2D().scale(1, -1).translate(left, baseline))

    def text(self, x: float, y: float, text: str, size: float = 22, color: Color | None = None, *,
             weight: str = "medium", ha: str = "left", within: Tile | None = None, z: float = 5,
             across: tuple[float, float] | None = None) -> Any:
        """One line on baseline ``y``; a list of colors makes gradient text. Returns its extent."""
        path = self.outline(text, x, y, size, weight=weight, ha=ha)
        box = path.get_extents()
        if within and (box.x0 < within.x + 8 or box.x1 > within.right - 8 or box.y0 < within.y + 4
                       or box.y1 > within.bottom - 4):
            raise ValueError(f"{text!r} at {size}px does not fit its {within.w:.0f}×{within.h:.0f} tile")
        color = color or self.ink
        if isinstance(color, str):
            self.ax.text(x, y, text, fontsize=size * PX, color=color, family=FONT, weight=weight,
                         ha=ha, va="baseline", zorder=z)
        else:
            clip = PathPatch(path, transform=self.ax.transData)
            self.gradient(clip, color, (box.x0 - 1, box.x1 + 1, box.y0 - 1, box.y1 + 1), z=z, across=across)
        return box

    def stack(self, tile: Tile, lines: Sequence[tuple], *, cy: float | None = None,
              across: tuple[float, float] | None = None) -> None:
        """Centered lines of ``(text, size, weight, color)``, spaced by their own size."""
        tall = [size * (1.02 if size > 48 else 1.3) for _, size, *_ in lines]
        top = (tile.y + tile.h / 2 if cy is None else cy) - sum(tall) / 2
        for (text, size, weight, color), lh in zip(lines, tall):
            self.text(tile.cx, top + lh / 2 + 0.36 * size, text, size, color, weight=weight, ha="center",
                      within=tile, across=across)
            top += lh

    # --- small charts -----------------------------------------------------------------------
    def arc(self, cx: float, cy: float, r: float, width: float, a0: float, a1: float, color: Color, *,
            z: float = 3) -> None:
        """Ring segment clockwise from ``a0`` to ``a1``, in degrees from 12 o'clock."""
        flat = isinstance(color, str)
        wedge = Wedge((cx, cy), r, a0 - 90, a1 - 90, width=width, fc=color if flat else "none", ec="none", zorder=z)
        self.ax.add_patch(wedge)
        if not flat:
            self.gradient(wedge, color, (cx - r, cx + r, cy - r, cy + r), z=z)

    def cuboid(self, project: Any, x: float, y: float, z0: float, dx: float, dy: float, dz: float,
               top: Any, left: Any, right: Any, *, order: float, edge: str = "white", lw: float = 0.8) -> None:
        """An isometric block: ``project(x, y, z)`` gives board pixels."""
        a, b, c, d = (x, y), (x + dx, y), (x + dx, y + dy), (x, y + dy)
        z1 = z0 + dz
        for corners, color in (
            ([(*d, z0), (*c, z0), (*c, z1), (*d, z1)], left),
            ([(*c, z0), (*b, z0), (*b, z1), (*c, z1)], right),
            ([(*a, z1), (*b, z1), (*c, z1), (*d, z1)], top),
        ):
            self.ax.add_patch(Polygon([project(*p) for p in corners], fc=color, ec=edge, lw=lw * PX,
                                      joinstyle="round", zorder=order))

    # --- output -----------------------------------------------------------------------------
    def ship(self, stem: str, source: str, out_dir: Path = OUT_DIR) -> dict[str, Any]:
        """Print the source line, audit at slide width, and save ``<stem>.png``."""
        page = Tile(0, 0, W, self.h)
        self.text(self.gap + 8, self.h - 17, source, 18, self.muted, weight="regular", within=page)
        report = mint.check(self.fig, width="slide", dpi=100)
        assert report["ship"] and not report["issues"], f"{stem}: {report['issues']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stem}.png"
        self.fig.savefig(path, dpi=400 / 3, facecolor=self.ground)
        plt.close(self.fig)
        print(f"OK  {path.name}")
        return {"path": str(path), "ship": True}


def iso(ox: float, oy: float, unit: float) -> Any:
    """Isometric projection with ground cell ``unit`` pixels, origin at the back corner."""
    return lambda x, y, z: (ox + (x - y) * unit * 0.866, oy + (x + y) * unit * 0.5 - z)
