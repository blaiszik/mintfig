"""The plate at true size on a page, with its legend set beneath: how a reader meets it."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.patches import Rectangle

from .engine import new_figure
from .looks import HAIR, INK, MUTED
from .typeset import tidy_text

if TYPE_CHECKING:
    from .api import Composition

__all__ = ["save_page"]

PAGE_W, PAGE_H = 210.0, 276.0


def save_page(plate: Composition, path: str | Path, *, dpi: int = 220) -> Path:
    """Write a page proof: body text is shown as grey lines, the figure and legend are real."""
    from PIL import Image

    from .api import _theme

    spec = plate.journal
    full = max(spec.widths_mm.values())
    page_w = max(PAGE_W, full + 24.0)
    margin = (page_w - full) / 2
    with _theme(plate.look).rc_context(spec):
        fig = new_figure(page_w, PAGE_H)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, page_w)
        ax.set_ylim(PAGE_H, 0)
        ax.axis("off")
        rng = np.random.default_rng(4)
        gap = 5.0
        cols = 2 if full < 150 or spec.widths_mm.get("single", 89) > 70 else 3
        col_w = (full - gap * (cols - 1)) / cols

        def text_lines(x: float, y0: float, y1: float, w: float) -> None:
            y, left = y0, int(rng.integers(5, 11))
            while y < y1 - 1.0:
                left -= 1
                short = left == 0
                ax.add_patch(Rectangle((x, y), w * (rng.uniform(0.3, 0.8) if short else 1.0), 1.15, facecolor="#E3E7EB", lw=0))
                y += 3.35
                if short:
                    left = int(rng.integers(6, 13))
                    y += 0.2

        ax.plot([margin, page_w - margin], [13, 13], color=INK, lw=0.8)
        ax.text(margin, 11.2, "Page proof", fontsize=8, fontweight="bold", color=INK, va="bottom")
        ax.text(page_w - margin, 11.2, f"{spec.display_name} column widths, figure at 100%", fontsize=6.5, color=MUTED, ha="right", va="bottom")

        buf = io.BytesIO()
        plate.figure.savefig(buf, format="png", dpi=max(dpi, 220), facecolor="white")
        img = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        w, h = plate.width_mm, plate.height_mm
        wide = w > col_w + 3
        x = margin + (full - w) / 2 if wide else margin
        top = 19.0
        ax.imshow(img, extent=(x, x + w, top + h, top), aspect="auto", interpolation="antialiased", zorder=2)
        ax.set_xlim(0, page_w)
        ax.set_ylim(PAGE_H, 0)
        y = top + h + 4.0
        y = _legend(fig, ax, plate, margin, y, full if wide else col_w, cols if wide else 1, gap, PAGE_H - 14.0)
        for c in range(cols):
            cx = margin + c * (col_w + gap)
            text_lines(cx, y + 5.0 if wide or c == 0 else top, PAGE_H - 14.0, col_w)
        ax.plot([margin, page_w - margin], [PAGE_H - 10, PAGE_H - 10], color=HAIR, lw=0.6)
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, facecolor="white")
    return target


def _legend(fig: Any, ax: Any, plate: Composition, x: float, y: float, width: float, cols: int, gap: float, floor: float) -> float:
    """Set the legend in ``cols`` balanced columns; bold lead and panel letters. Returns its foot."""
    from matplotlib.text import Text

    renderer = fig.canvas.get_renderer()
    fs = 7.0
    k = 25.4 / fig.dpi
    cache: dict[tuple[str, bool], float] = {}

    def size(word: str, bold: bool) -> float:
        if (word, bold) not in cache:
            t = Text(0, 0, tidy_text(word), fontsize=fs, fontweight="bold" if bold else "normal", figure=fig)
            cache[word, bold] = t.get_window_extent(renderer).width * k
        return cache[word, bold]

    space = size("n n", False) - 2 * size("n", False)
    col_w = (width - gap * (cols - 1)) / cols
    lines: list[list[list[tuple[str, bool]]]] = [[]]
    used = 0.0
    # A word is a run of (text, bold) parts with no space between them, so "**a**," stays whole.
    for run in _words("**Fig. 1 | **" + plate.caption_markdown):
        w = sum(size(t, b) for t, b in run)
        if lines[-1] and used + space + w > col_w:
            lines.append([])
            used = 0.0
        used += (space if lines[-1] else 0.0) + w
        lines[-1].append(run)
    step = 3.15
    room = max(1, int((floor - y) / step))
    per = min(room, -(-len(lines) // cols))
    for i, line in enumerate(lines[: per * cols]):
        c, r = divmod(i, per)
        cx, cy = x + c * (col_w + gap), y + r * step
        for run in line:
            for word, b in run:
                ax.text(cx, cy + 2.2, tidy_text(word), fontsize=fs, fontweight="bold" if b else "normal", va="baseline", ha="left", color=INK)
                cx += size(word, b)
            cx += space
    return y + per * step


def _words(markdown: str) -> list[list[tuple[str, bool]]]:
    """Split ``**bold** text`` at spaces, keeping bold and plain parts that touch together."""
    out: list[list[tuple[str, bool]]] = [[]]
    for i, piece in enumerate(markdown.split("**")):
        for j, word in enumerate(re.split(r"\s+", piece)):
            if j and out[-1]:
                out.append([])
            if word:
                out[-1].append((word, i % 2 == 1))
    return [run for run in out if run]
