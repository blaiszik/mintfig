"""A measured critique of a plate: what an art editor would send back, with numbers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .looks import separation

if TYPE_CHECKING:
    from .api import Composition

__all__ = ["ReviewReport", "review_composition"]


@dataclass
class ReviewReport:
    """Design findings with the measurements behind them."""

    findings: list[dict[str, str]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": self.findings, "metrics": self.metrics}

    def __str__(self) -> str:
        m = self.metrics
        head = f"{m['panels']} panels, {m['empty_pct']}% of the page unused, largest panel {m['hero_ratio']}× the median, {m['named_colors']} named colors, {m['words']} words"
        return "\n".join([head, *(f"- {f['message']} {f['fix_hint']}" for f in self.findings)])


def review_composition(plate: Composition) -> ReviewReport:
    r = ReviewReport()

    def say(rule: str, message: str, fix: str, panel: str | None = None) -> None:
        r.findings.append({"rule": rule, "message": message, "fix_hint": fix, **({"panel": panel} if panel else {})})

    cells = plate.cells
    n = len(plate.keys)
    area = {k: c.w * c.h for k, c in cells.items()}
    ordered = sorted(area.values())
    ratio = ordered[-1] / float(np.median(ordered[:-1])) if n > 1 else 1.0

    # Empty page: 4 mm tiles outside every plot with no ink at all.
    rgb = np.asarray(plate.figure.canvas.buffer_rgba())[..., :3].min(axis=2)
    tile = max(4, int(plate.figure.dpi / 25.4 * 4))
    h, w = (s - s % tile for s in rgb.shape)
    inked = (rgb[:h, :w].reshape(h // tile, tile, w // tile, tile) < 245).any(axis=(1, 3))
    for ax in plate.figure.axes:  # room inside a plot is where data could be, so it is not waste
        if ax.axison and ax.get_visible():
            b = ax.get_window_extent().extents
            top = plate.figure.bbox.height
            inked[max(0, int((top - b[3]) // tile)) : int((top - b[1]) // tile) + 1, max(0, int(b[0] // tile)) : int(b[2] // tile) + 1] = True
    empty = 100 * (1 - float(inked.mean()))

    texts = [t for t in plate.figure.findobj(lambda a: hasattr(a, "get_text") and a.get_visible()) if t.get_text().strip()]
    words = sum(len([q for q in t.get_text().split() if any(ch.isalpha() for ch in q)]) for t in texts)
    named = [c for k, c in plate.colors.items() if any(k in f.entities for f in plate.forms.values())]
    r.metrics = {
        "panels": n, "size_mm": [round(plate.width_mm, 1), round(plate.height_mm, 1)], "hero_ratio": round(ratio, 1), "empty_pct": round(empty),
        "words": words, "named_colors": len(set(named)),
    }  # fmt: skip

    if n >= 4 and ratio < 1.45:
        say("no_hero", f"All {n} panels carry about the same weight (largest is {ratio:.1f}× the median).", 'Mark the panel that proves the takeaway with "hero": true.')
    if empty > 52:
        say("sparse", f"{empty:.0f}% of the page is unused.", "Use a narrower width= or a smaller height=, or give locked panels (maps, embeddings) narrower cells.")
    if words > 45 * n + 40:
        say("wordy", f"The plate prints {words} words.", "Move definitions and conditions to the legend; keep names and numbers.")
    groups = [[plate.colors[e] for e in f.entities if e in plate.colors] for f in plate.forms.values()]
    tight = [(k, separation(g)) for k, g in zip(plate.keys, groups, strict=True) if len(g) > 1]
    if tight:
        key, worst = min(tight, key=lambda q: q[1])
        r.metrics["color_separation"] = round(worst, 3)
        if worst < 0.05 and not plate._args.get("focus"):
            say("colors_close", f"Panel {key} uses colors that a color-blind reader cannot tell apart (OKLab distance {worst:.3f}).", "Merge groups, name control= or focus=, or label marks directly.", key)
    if len(set(named)) > 8:
        say("many_colors", f"{len(set(named))} named colors compete for attention.", "Use focus= to keep color for the two or three that carry the message.")
    for k in plate.keys:
        frame, form = plate._frames[k], plate.forms[k]
        if form.hosted is not None or not frame.placed:
            continue
        ax = frame.placed[0][0]
        if not ax.axison:
            continue
        for axis, side in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            labels = [t.get_text() for t in axis.get_ticklabels() if t.get_text().strip()]
            numeric = bool(labels) and all(any(ch.isdigit() for ch in s) and not any(ch.isalpha() for ch in s.replace("mathdefault", "")) for s in labels)
            if numeric and not axis.label.get_text().strip():
                say("axis_untitled", f"The {side} axis of panel {k} has no title.", f'Pass {side}_label= and its unit, e.g. "{side}_label": "Time", "{"x_unit" if side == "x" else "unit"}": "h".', k)
        if any("(n = " in s and "per group)" in s for s in form.legend) and form.kind in {"groups", "bars"} and not any(ch.isalpha() for ch in _after_n(form.legend)):
            say("n_undefined", f"Panel {k} gives n but not what one observation is.", 'Pass n_of="mice" (or cells, films, independent runs).', k)
    kinds = [f.kind for f in plate.forms.values()]
    if n >= 4 and len(set(kinds)) == 1:
        say("one_form", f"All {n} panels are {kinds[0]}.", "One larger panel, or small multiples, may say it better.")
    return r


def _after_n(legend: list[str]) -> str:
    text = " ".join(legend)
    return text.split("(n = ", 1)[1].split(")", 1)[0].replace("per group", "")
