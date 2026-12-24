"""Layout for :func:`mintfig.compose`: plan panel cells in mm, draw, measure, align.

Each panel gets a *cell* (its share of the page, header included) and an inner *box* (where
its axes sit). :func:`solve` draws every panel, measures what its labels really take, and
moves the boxes until labels fit their cells and neighbouring axes share edges. Labels
therefore cost space only where they exist, and never spill into the next panel.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from .._explain.core import ExplainError
from ..specs import JournalSpec, mm_to_in
from .looks import AXIS, SLATE, Look, readable
from .typeset import tidy_text

__all__ = ["Cell", "Form", "Frame", "Sizes", "new_figure", "plan_auto", "plan_mosaic", "solve"]

PT_PER_MM = 72.0 / 25.4
COL_GAP = 5.0
ROW_GAP = 4.0
EDGE = 0.8


@dataclass(frozen=True)
class Sizes:
    """Type sizes (pt) and strokes (pt) for one journal."""

    body: float
    tick: float
    small: float
    tag: float
    line: float
    axis: float
    floor: float

    @classmethod
    def of(cls, spec: JournalSpec) -> Sizes:
        return cls(
            body=spec.body_pt,
            tick=spec.tick_pt,
            small=max(spec.font_min_pt, spec.tick_pt - 0.5),
            tag=spec.panel_label_pt,
            line=max(1.1, spec.data_linewidth_pt),
            axis=max(spec.axes_linewidth_pt, spec.min_linewidth_pt),
            floor=spec.min_linewidth_pt,
        )


@dataclass(frozen=True)
class Cell:
    """A panel's place on the page: mm from the top-left corner."""

    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


@dataclass
class Form:
    """What a panel builder returns: how to draw it, and what it says."""

    kind: str
    draw: Callable[[Frame], None]
    #: Preferred width over height of the whole cell.
    aspect: float = 1.25
    title: str | None = None
    #: Sentences for the legend: what is shown, then how it was computed.
    legend: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    quantities: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    #: Names that need one colour across the whole plate, in order.
    entities: list[str] = field(default_factory=list)
    #: The data box keeps this width over height (images, embeddings).
    lock: float | None = None
    #: Where a locked box sits in the room it has: "left" or "center".
    anchor: str = "left"
    #: Pulls the planner toward giving it the largest cell.
    hero: bool = False
    #: The least height (mm) that suits it: axes, ticks and a header need about 40.
    least_h: float = 40.0
    #: The least width (mm) that leaves room for data beside its labels.
    least_w: float = 30.0
    #: Shares axis edges with its neighbours.
    align: bool = True
    #: A built mintfig Panel drawn by its own code (extension and chat kinds).
    hosted: Any = None


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #


def _flat(forms: Sequence[Form], width: float) -> tuple[list[float], float]:
    """Widths in proportion to the panels' shapes, but none under what its labels need while
    the row has room to give; and the height at which the shapes come out right."""
    room = width - COL_GAP * (len(forms) - 1)
    natural = room / sum(f.aspect for f in forms)
    if sum(f.least_w for f in forms) > room:
        return [natural * f.aspect for f in forms], natural
    fixed: dict[int, float] = {}
    while True:
        free = [i for i in range(len(forms)) if i not in fixed]
        scale = (room - sum(fixed.values())) / (sum(forms[i].aspect for i in free) or 1.0)
        short = [i for i in free if scale * forms[i].aspect < forms[i].least_w - 1e-9]
        if not short:
            return [fixed.get(i, scale * f.aspect) for i, f in enumerate(forms)], natural
        fixed.update({i: forms[i].least_w for i in short})


def _log2(ratio: float) -> float:
    return math.log(max(ratio, 1e-6)) / math.log(2.0)


def plan_auto(
    forms: Sequence[Form], width: float, max_height: float, *, hero: int | None = None, height: float | None = None
) -> tuple[list[Cell], float]:
    """Cells for ``forms`` in reading order, and the figure height.

    Tries every way to break the panels into rows, and every way to set a tall hero beside
    stacked partners, then keeps the plan that distorts the panels least, gives the hero the
    most room and stays a comfortable shape on the page.
    """
    n = len(forms)
    inner = width - 2 * EDGE
    narrow = width < 100
    row_lo, row_hi = (30.0, 58.0) if narrow else (34.0, 58.0)

    def flat_block(idx: Sequence[int], w: float) -> tuple[list[Cell], float, float]:
        widths, h = _flat([forms[i] for i in idx], w)
        is_hero = hero is not None and hero in idx
        lo, hi = min(row_lo, max(forms[i].least_h for i in idx)), (76.0 if is_hero else row_hi)
        fitted = min(max(h, lo), hi)
        stiff = 2.5 if any(forms[i].lock for i in idx) else 1.0
        cost = 1.6 * stiff * _log2(fitted / h) ** 2
        # A panel narrower than its labels can bear is worse than an odd shape.
        cost += sum(10.0 * _log2(forms[i].least_w / cw) ** 2 for i, cw in zip(idx, widths, strict=True) if cw < forms[i].least_w)
        cells, x = [], 0.0
        for cw in widths:
            cells.append(Cell(x, 0.0, cw, fitted))
            x += cw + COL_GAP
        return cells, fitted, cost

    def hero_block(idx: Sequence[int], w: float) -> list[tuple[list[Cell], float, float]]:
        lead, rest = idx[0], list(idx[1:])
        out = []
        for rows in range(2, min(3, len(rest)) + 1):
            for cut in _compositions(len(rest), rows):
                groups, at = [], 0
                for size in cut:
                    groups.append(rest[at : at + size])
                    at += size
                a = forms[lead].aspect
                # Side width s solves: hero (height H, width a·H) + gap + s = w, with
                # H = sum over rows of (s - gaps)/(row aspect) + row gaps.
                inv = sum(1.0 / sum(forms[i].aspect for i in g) for g in groups)
                lost = sum(COL_GAP * (len(g) - 1) / sum(forms[i].aspect for i in g) for g in groups)
                s = (w - COL_GAP - a * (ROW_GAP * (rows - 1) - lost)) / (1.0 + a * inv)
                if s < 32.0 or w - COL_GAP - s < 40.0:
                    continue
                natural = s * inv - lost + ROW_GAP * (rows - 1)
                for cap in (118.0, 98.0, 82.0):
                    h = min(max(natural, 30.0 * rows + ROW_GAP), cap)
                    if cap < 118.0 and h < cap:
                        break  # the panels already come out lower than this
                    stiff = 2.5 if forms[lead].lock else 1.0
                    cost = 1.6 * stiff * _log2(h / natural) ** 2 - 0.12
                    hw = w - COL_GAP - s
                    cells = {lead: Cell(0.0, 0.0, hw, h)}
                    y = 0.0
                    free = h - ROW_GAP * (rows - 1)
                    row_h = [(s - COL_GAP * (len(g) - 1)) / sum(forms[i].aspect for i in g) for g in groups]
                    scale = free / sum(row_h)
                    for g, rh in zip(groups, row_h, strict=True):
                        x = hw + COL_GAP
                        widths, _ = _flat([forms[i] for i in g], s)
                        cost += sum(10.0 * _log2(forms[i].least_w / cw) ** 2 for i, cw in zip(g, widths, strict=True) if cw < forms[i].least_w)
                        for i, cw in zip(g, widths, strict=True):
                            cells[i] = Cell(x, y, cw, rh * scale)
                            x += cw + COL_GAP
                        y += rh * scale + ROW_GAP
                    out.append(([cells[i] for i in idx], h, cost))
        return out

    best: tuple[float, list[Cell], float] | None = None
    limit = min(max_height, height or max_height) - 2 * EDGE
    for cut in _all_compositions(n):
        blocks: list[list[tuple[list[Cell], float, float]]] = []
        at = 0
        for size in cut:
            idx = list(range(at, at + size))
            at += size
            options = [flat_block(idx, inner)]
            if hero == idx[0] and size >= 3 and not narrow:
                options += hero_block(idx, inner)
            blocks.append(options)
        for pick in _product(blocks):
            total = sum(h for _, h, _ in pick) + ROW_GAP * (len(pick) - 1)
            cost = sum(c for _, _, c in pick)
            squeeze = min(1.0, (limit - ROW_GAP * (len(pick) - 1)) / (total - ROW_GAP * (len(pick) - 1)))
            if height is not None:
                squeeze = (limit - ROW_GAP * (len(pick) - 1)) / (total - ROW_GAP * (len(pick) - 1))
            cost += 3.0 * _log2(squeeze) ** 2
            shape = total * squeeze / width
            lo, hi = (0.9, 2.2) if narrow else (0.48, 0.88)
            cost += 0.9 * _log2(max(shape / hi, 1.0)) ** 2 + 0.5 * _log2(max(lo / shape, 1.0)) ** 2
            cells: list[Cell] = []
            y = EDGE
            for block, h, _ in pick:
                for c in block:
                    cells.append(Cell(c.x + EDGE, y + c.y * squeeze, c.w, c.h * squeeze))
                y += h * squeeze + ROW_GAP
            # Axes titles, ticks and a header take about 15 mm of height: leave room for data.
            cost += sum(9.0 * _log2(f.least_h / c.h) ** 2 for f, c in zip(forms, cells, strict=True) if c.h < f.least_h)
            areas = [c.w * c.h for c in cells]
            if hero is not None and n > 1:
                others = sorted(a for i, a in enumerate(areas) if i != hero)
                lead_ratio = areas[hero] / others[len(others) // 2]
                cost += 2.4 * _log2(max(2.4 / lead_ratio, 1.0)) ** 2
                cost += 0.6 * _log2(max(lead_ratio / 4.5, 1.0)) ** 2
            else:
                cost += 0.25 * float(np.std(np.log2(areas)))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, cells, y - ROW_GAP + EDGE)
    assert best is not None
    cells = _share_edges(best[1])
    return cells, round(best[2], 2)


def _compositions(n: int, k: int) -> list[tuple[int, ...]]:
    if k == 1:
        return [(n,)]
    return [(i, *rest) for i in range(1, n - k + 2) for rest in _compositions(n - i, k - 1)]


def _all_compositions(n: int) -> list[tuple[int, ...]]:
    return [c for k in range(1, n + 1) for c in _compositions(n, k)]


def _product(blocks: Sequence[Sequence[Any]]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = [()]
    for options in blocks:
        out = [(*head, opt) for head in out for opt in options]
    return out


def _share_edges(cells: list[Cell], reach: float = 7.0) -> list[Cell]:
    """Pull column boundaries of different rows that nearly line up onto one line."""
    cuts = sorted({round(c.x, 3) for c in cells if c.x > EDGE + 0.1})
    target: dict[float, float] = {}
    group: list[float] = []
    for cut in [*cuts, math.inf]:
        if group and cut - group[0] > reach:
            mean = sum(group) / len(group)
            target.update(dict.fromkeys(group, mean))
            group = []
        group.append(cut)
    out = []
    for c in cells:
        x = target.get(round(c.x, 3), c.x)
        nxt = round(c.right + COL_GAP, 3)
        close = min(cuts, key=lambda q: abs(q - nxt), default=None)
        right = target[close] - COL_GAP if close is not None and abs(close - nxt) < 0.01 else c.right
        out.append(Cell(x, c.y, right - x, c.h))
    return out


def parse_mosaic(layout: Any, keys: Sequence[str]) -> list[list[str]]:
    """``"aab|aac"``, ``["aab", "aac"]`` or ``[["a", "a", "b"], ...]`` as rows of keys."""
    if isinstance(layout, str):
        layout = [r for r in layout.replace("/", "|").replace("\n", "|").split("|") if r.strip()]
    rows = [list(r.replace(" ", "")) if isinstance(r, str) else [str(k) for k in r] for r in layout]
    rows = [[k.lower() for k in r] for r in rows]
    problem = None
    if not rows or not all(rows):
        problem = "The layout has an empty row."
    elif {k for r in rows for k in r if k != "."} != set(keys):
        problem = f"The layout names panels {sorted({k for r in rows for k in r if k != '.'})}, but the plate has {list(keys)}."
    if problem:
        raise ExplainError(
            problem,
            fix_hint='Name every panel once per cell it covers, a row per line, e.g. layout="aab|aac" '
            "(panel a spans two columns and two rows). Leave layout out to have it solved.",
            rule="bad_layout",
        )
    lcm = math.lcm(*(len(r) for r in rows))
    return [[k for k in r for _ in range(lcm // len(r))] for r in rows]


def plan_mosaic(
    rows: list[list[str]],
    forms: Mapping[str, Form],
    width: float,
    max_height: float,
    *,
    widths: Sequence[float] | None = None,
    heights: Sequence[float] | None = None,
    height: float | None = None,
) -> tuple[dict[str, Cell], float]:
    """Cells for an explicit mosaic; row heights come from the panels unless given."""
    ncols, nrows = len(rows[0]), len(rows)
    inner = width - 2 * EDGE
    if widths is not None and len(widths) != ncols:
        raise ExplainError(
            f"widths has {len(widths)} entries for a layout {ncols} columns wide.",
            fix_hint="Give one relative width per column of the widest row.",
            rule="bad_layout",
        )
    if heights is not None and len(heights) != nrows:
        raise ExplainError(
            f"heights has {len(heights)} entries for {nrows} rows.",
            fix_hint="Give one relative height per layout row.",
            rule="bad_layout",
        )
    shares = np.asarray(widths if widths is not None else [1.0] * ncols, float)
    edges = np.concatenate([[0.0], np.cumsum(shares / shares.sum())]) * (inner + COL_GAP)
    spans: dict[str, tuple[int, int, int, int]] = {}
    for key in forms:
        at = [(r, c) for r in range(nrows) for c in range(ncols) if rows[r][c] == key]
        r0, r1 = min(r for r, _ in at), max(r for r, _ in at)
        c0, c1 = min(c for _, c in at), max(c for _, c in at)
        if len(at) != (r1 - r0 + 1) * (c1 - c0 + 1):
            raise ExplainError(
                f"Panel {key!r} does not cover a rectangle in the layout.",
                fix_hint="Repeat a panel's letter over a full rectangle of cells.",
                rule="bad_layout",
            )
        spans[key] = (r0, r1, c0, c1)

    def cell_w(key: str) -> float:
        _, _, c0, c1 = spans[key]
        return float(edges[c1 + 1] - edges[c0] - COL_GAP)

    want = {k: min(max(cell_w(k) / forms[k].aspect, 28.0), 120.0) for k in forms}
    if heights is not None:
        rel = np.asarray(heights, float)
        base = max(
            (want[k] - ROW_GAP * (s[1] - s[0])) / rel[s[0] : s[1] + 1].sum() for k, s in spans.items()
        )
        row_h = rel * base
    else:
        row_h = np.zeros(nrows)
        for r in range(nrows):
            single = [want[k] for k, s in spans.items() if s[0] == s[1] == r]
            row_h[r] = (0.5 * max(single) + 0.5 * float(np.mean(single))) if single else 0.0
        for k, (r0, r1, _, _) in sorted(spans.items(), key=lambda kv: kv[1][1] - kv[1][0]):
            if r1 > r0:
                have = row_h[r0 : r1 + 1].sum() + ROW_GAP * (r1 - r0)
                if have < want[k]:
                    row_h[r0 : r1 + 1] += (want[k] - have) / (r1 - r0 + 1)
    room = (min(max_height, height or max_height)) - 2 * EDGE - ROW_GAP * (nrows - 1)
    if height is not None or row_h.sum() > room:
        row_h = row_h * room / row_h.sum()
    tops = np.concatenate([[0.0], np.cumsum(row_h + ROW_GAP)]) + EDGE
    cells = {
        k: Cell(EDGE + float(edges[c0]), float(tops[r0]), cell_w(k), float(tops[r1 + 1] - tops[r0] - ROW_GAP))
        for k, (r0, r1, c0, c1) in spans.items()
    }
    return cells, round(float(tops[-1]) - ROW_GAP + EDGE, 2)


# --------------------------------------------------------------------------- #
# Drawing surface
# --------------------------------------------------------------------------- #


class Frame:
    """One panel while it is drawn: axes placed in fractions of its box plus mm offsets."""

    def __init__(
        self, fig: Figure, key: str, cell: Cell, spec: JournalSpec, look: Look, colors: Mapping[str, str],
        *, control: str | None = None, focus: frozenset[str] = frozenset(), renderer: Any = None,
    ) -> None:  # fmt: skip
        self.fig, self.key, self.cell, self.spec, self.look = fig, key, cell, spec, look
        self.sizes = Sizes.of(spec)
        self.colors = colors
        self.control, self.focus = control, focus
        self.renderer = renderer
        self.header_mm = 0.0
        #: Inner box in mm from the top-left of the page: x, y (top), w, h.
        self.box = (cell.x, cell.y, cell.w, cell.h)
        self.placed: list[tuple[Axes, tuple[float, float, float, float], tuple[float, float, float, float]]] = []
        self._finish: list[Callable[[], Sequence[Any] | None]] = []
        self._late: list[Callable[[], Sequence[Any] | None]] = []
        self._made: list[Any] = []
        self.issues: list[dict[str, Any]] = []

    # -- axes ----------------------------------------------------------------

    def axes(
        self,
        frac: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        off: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        *,
        bare: bool = False,
        **kwargs: Any,
    ) -> Axes:
        """Axes from ``frac`` (left, bottom, right, top of the box) moved by ``off`` mm."""
        ax = self.fig.add_axes((0.1, 0.1, 0.5, 0.5), label=f"{self.key}{len(self.placed)}", **kwargs)
        ax._mintfig_panel_key = self.key  # type: ignore[attr-defined]
        self.placed.append((ax, frac, off))
        self._place_one(ax, frac, off)
        if bare:
            ax.set_axis_off()
        return ax

    def _place_one(self, ax: Axes, frac: Any, off: Any) -> None:
        x, y, w, h = self.box
        page_w, page_h = (float(v) * 25.4 for v in self.fig.get_size_inches())
        x0, x1 = x + frac[0] * w + off[0], x + frac[2] * w + off[2]
        top = y + h
        y0, y1 = top - (frac[1] * h + off[1]), top - (frac[3] * h + off[3])
        ax.set_position((x0 / page_w, 1 - y0 / page_h, max(x1 - x0, 0.5) / page_w, max(y0 - y1, 0.5) / page_h))

    def place(self, box: tuple[float, float, float, float]) -> None:
        self.box = box
        for ax, frac, off in self.placed:
            self._place_one(ax, frac, off)
        for art in self._made:
            art.remove()
        self._made = []
        for ax, _, _ in self.placed:
            ax.get_xlim(), ax.get_ylim()  # applies a pending autoscale before anything is measured
        for fn in (*self._finish, *self._late):
            self._made.extend(a for a in (fn() or ()) if a is not None)
        for ax, _, _ in self.placed:
            for t in (*ax.texts, ax.xaxis.label, ax.yaxis.label):
                clean = tidy_text(t.get_text())
                if clean != t.get_text():
                    t.set_text(clean)

    def finish(self, fn: Callable[[], Sequence[Any] | None], *, late: bool = False) -> None:
        """Run ``fn`` whenever the box moves; it returns the artists to redo next time.

        ``late`` ones run last: they need the axis limits the others may still change."""
        (self._late if late else self._finish).append(fn)

    # -- geometry ------------------------------------------------------------

    def mm_size(self, ax: Axes) -> tuple[float, float]:
        pos = ax.get_position()
        fw, fh = self.fig.get_size_inches()
        return float(pos.width * fw * 25.4), float(pos.height * fh * 25.4)

    def per_mm(self, ax: Axes) -> tuple[float, float]:
        """Data units per mm along x and y (linear axes)."""
        w, h = self.mm_size(ax)
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        return (x1 - x0) / w, (y1 - y0) / h

    def text_mm(self, text: str, size: float, weight: str = "normal", style: str = "normal") -> tuple[float, float]:
        """Width and height a string takes, in mm."""
        from matplotlib.text import Text

        t = Text(0, 0, tidy_text(text), fontsize=size, fontweight=weight, fontstyle=style, figure=self.fig)
        bb = t.get_window_extent(self.renderer)
        k = 25.4 / self.fig.dpi
        return float(bb.width * k), float(bb.height * k)

    def extent(self) -> Bbox | None:
        """What the panel really covers (mm from the page's top-left; y grows downward)."""
        boxes = [b for ax, _, _ in self.placed if ax.get_visible() and (b := ax.get_tightbbox(self.renderer)) is not None]
        boxes = [b for b in boxes if np.isfinite(b.extents).all()]
        if not boxes:
            return None
        u = Bbox.union(boxes)
        k = 25.4 / self.fig.dpi
        page_h = float(self.fig.get_figheight()) * 25.4
        return Bbox.from_extents(u.x0 * k, page_h - u.y1 * k, u.x1 * k, page_h - u.y0 * k)

    # -- colour --------------------------------------------------------------

    def color(self, name: str, default: str | None = None) -> str:
        return self.colors.get(name) or default or self.look.cats[0]

    @property
    def plain(self) -> str:
        """For marks that belong to no condition: the lead colour, unless a condition on the plate has it."""
        lead = self.look.cats[0]
        return SLATE if lead in self.colors.values() else lead

    def ink_of(self, name: str) -> str:
        """The entity's colour, dark enough to be text."""
        return readable(self.color(name))

    def style_axes(self, ax: Axes, *, x: str | None = None, y: str | None = None) -> None:
        ax.tick_params(length=2.0, width=self.sizes.axis, pad=2.0, labelsize=self.sizes.tick, color=AXIS)
        if x:
            ax.set_xlabel(x, fontsize=self.sizes.body, labelpad=2.5)
        if y:
            ax.set_ylabel(y, fontsize=self.sizes.body, labelpad=2.5)

    def note(self, rule: str, message: str, fix: str, severity: str = "warning", blocks: bool = False) -> None:
        self.issues.append(
            {"rule": rule, "severity": severity, "message": message, "fix_hint": fix, "blocks_ship": blocks, "panel": self.key}
        )


def new_figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(mm_to_in(width), mm_to_in(height)), dpi=200, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _shared(values: Mapping[str, float], where: Mapping[str, float], reach: float) -> dict[str, float]:
    """Panels whose cells share an edge take the largest margin among those close to theirs."""
    out = dict(values)
    for edge in {round(v, 1) for v in where.values()}:
        group = sorted((k for k in values if abs(where[k] - edge) < 0.3), key=lambda k: -values[k])
        while group:
            lead = values[group[0]]
            near = [k for k in group if lead - values[k] <= reach]
            out.update(dict.fromkeys(near, lead))
            group = [k for k in group if k not in near]
    return out


class PanelTooSmall(ExplainError):
    """A panel's labels leave no room for its data; ``short`` names the :class:`Form` minimum to raise."""

    def __init__(self, key: str, short: str, message: str) -> None:
        super().__init__(message, fix_hint="Shorten its item names, give it more columns in layout=, or use a wider width=.", rule="panel_too_small")
        self.key, self.short = key, short


def solve(frames: Mapping[str, Frame], forms: Mapping[str, Form], *, rounds: int = 7) -> None:
    """Fit every frame's labels into its cell and line neighbouring axes up."""
    margins = {k: [8.0, 1.0, 7.0, 0.5] for k in frames}  # left, right, bottom, top
    for turn in range(rounds):
        for side, (reach, where) in enumerate(
            (
                (7.0, {k: f.cell.x for k, f in frames.items()}),
                (2.5, {k: f.cell.right for k, f in frames.items()}),
                (7.0, {k: f.cell.bottom for k, f in frames.items()}),
                (5.0, {k: f.cell.y + f.header_mm for k, f in frames.items()}),
            )
        ):
            joined = {k: margins[k][side] for k in frames if forms[k].align}
            for k, v in _shared(joined, where, reach).items():
                margins[k][side] = v
        for k, f in frames.items():
            c, (ml, mr, mb, mt) = f.cell, margins[k]
            w, h = c.w - ml - mr, c.h - f.header_mm - mb - mt
            if w < 9 or h < 8:
                raise PanelTooSmall(
                    k, "least_w" if w < 9 else "least_h",
                    f"Panel {k} ({forms[k].kind}) has {max(w, 0):.0f} × {max(h, 0):.0f} mm left for its data after labels.",
                )  # fmt: skip
            x, y = c.x + ml, c.y + f.header_mm + mt
            lock = forms[k].lock
            if lock:
                lw = min(w, h * lock)
                lh = lw / lock
                if forms[k].anchor == "center":
                    x += (w - lw) / 2
                    y += (h - lh) / 2
                w, h = lw, lh
            f.place((x, y, w, h))
        worst = 0.0
        for k, f in frames.items():
            ext = f.extent()
            if ext is None:
                continue
            x, y, w, h = f.box
            need = [x - ext.x0, ext.x1 - (x + w), ext.y1 - (y + h), y - ext.y0]
            for side, v in enumerate(need):
                v = max(0.0, v) + (0.15 if side < 3 else 0.0)
                old = margins[k][side]
                # Grow at once; give room back only while the layout is still settling.
                if v > old + 0.05 or (turn < rounds - 3 and v < old - 0.05):
                    worst = max(worst, abs(v - old))
                    margins[k][side] = v
        if worst < 0.12 and turn > 0:
            break
