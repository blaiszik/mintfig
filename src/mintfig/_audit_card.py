"""Before/after audit card: an offending chart, the verdict that blocks it, and its fix.

:func:`before_after` composes one :class:`~mintfig.Explanation` from three things a
reviewer already has: the offending Matplotlib figure, its :func:`mintfig.check`
result, and the replacement built with :func:`mintfig.explain`. The offending chart
is shown as an exhibit (a raster of a foreign figure, framed), the replacement's
panels are redrawn natively at the card's size and typography, and each finding is
set in the theme's type. The card is itself a mintfig figure: it has a ship gate,
claim checks, and a spec that round-trips through :func:`mintfig.load`.

:func:`bar_inflation` measures how much a truncated value axis exaggerates bars, so
a "2.5x taller" quoted anywhere is computed from the chart's own axis limits.
"""

from __future__ import annotations

import base64
import dataclasses
import io
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._explain.core import PT_TO_MM, ExplainError, Panel, _Ctx, _plain

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ._explain.layout import Explanation

__all__ = ["bar_inflation", "before_after", "exhibit", "findings"]

_LINE = 1.26  # line height as a multiple of font size (as in mint.explain)

#: Reader-facing names for the rules a before/after card usually shows; others are
#: made readable from the rule id, which is always printed beside the name.
_RULE_TITLES: dict[str, str] = {
    "bar_baseline_nonzero": "Bars do not start at zero",
    "claim_number_mismatch": "The headline number is not in the data",
    "claim_number_unverified": "The headline number cannot be checked",
    "eval_missing_uncertainty": "A close comparison has no uncertainty",
    "eval_claim_inside_noise": "The claimed win is inside the noise",
    "eval_linear_multidecade_cost": "Costs spanning decades on a linear axis",
    "text_overlaps": "Labels overlap",
    "small_at_chat_size": "Text too small at reading size",
    "banned_colormap": "A misleading colormap",
}


# --------------------------------------------------------------------------- #
# bar_inflation
# --------------------------------------------------------------------------- #


def _bar_axes(target: Any) -> Axes:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if isinstance(target, Axes):
        return target
    if isinstance(target, Figure):
        with_bars = [ax for ax in target.axes if _bars(ax)]
        if len(with_bars) == 1:
            return with_bars[0]
        raise ExplainError(
            f"bar_inflation() needs one Axes with bars; the figure has {len(with_bars)}.",
            fix_hint="Pass the Axes that holds the bars, e.g. bar_inflation(ax).",
        )
    raise ExplainError(
        f"bar_inflation() takes a Matplotlib Axes or Figure, got {type(target).__name__}.",
        fix_hint="Pass the Axes that holds the bars.",
    )


def _bars(ax: Axes) -> list[tuple[Any, str]]:
    """Every bar patch with its orientation ("v" or "h") from the Axes' bar containers."""
    from matplotlib.container import BarContainer

    out: list[tuple[Any, str]] = []
    for cont in ax.containers:
        if isinstance(cont, BarContainer):
            orient = "h" if getattr(cont, "orientation", "vertical") == "horizontal" else "v"
            out.extend((patch, orient) for patch in cont.patches)
    return out


def _category_names(axis: Any, positions: Sequence[float]) -> list[str | None]:
    ticks = list(axis.get_majorticklocs())
    try:
        labels = list(axis.get_major_formatter().format_ticks(ticks))
    except Exception:  # noqa: BLE001 - a formatter that cannot run leaves the bars unnamed
        return [None] * len(positions)
    out: list[str | None] = []
    for pos in positions:
        near = min(range(len(ticks)), key=lambda i: abs(ticks[i] - pos)) if ticks else None
        out.append(str(labels[near]).strip() or None if near is not None and abs(ticks[near] - pos) < 0.5 else None)
    return out


def bar_inflation(target: Axes | Figure) -> dict[str, Any]:
    """How much a bar chart's value axis exaggerates its bars.

    Bars encode value by length from the baseline. When the value axis starts above
    zero, the drawn lengths stop being proportional to the values. Returns a dict:

    ``axis_min`` / ``axis_max``
        The value-axis limits.
    ``drawn_ratio``
        Longest visible bar length over the shortest, as drawn on this axis.
    ``true_ratio``
        Largest bar value over the smallest (what the lengths would show from zero).
    ``inflation``
        ``drawn_ratio / true_ratio``: 1.0 for an honest axis.
    ``longest`` / ``shortest``
        The category names of those bars (``None`` when the ticks do not name them).
    ``values``
        ``{name: value}`` of every bar in drawing order.

    Call it after ``set_ylim`` (``set_xlim`` for horizontal bars) and before writing
    the title, so the title can quote the number the axis actually draws.
    """
    ax = _bar_axes(target)
    bars = _bars(ax)
    if not bars:
        raise ExplainError(
            "bar_inflation() found no bars on this Axes.",
            fix_hint="Draw the bars with ax.bar(...) or ax.barh(...) first.",
        )
    orient = bars[0][1]
    lo_lim, hi_lim = sorted(ax.get_ylim() if orient == "v" else ax.get_xlim())
    values: list[float] = []
    drawn: list[float] = []
    centers: list[float] = []
    for patch, _ in bars:
        if orient == "v":
            base, length, center = patch.get_y(), patch.get_height(), patch.get_x() + patch.get_width() / 2
        else:
            base, length, center = patch.get_x(), patch.get_width(), patch.get_y() + patch.get_height() / 2
        top = base + length
        values.append(float(top))
        drawn.append(max(0.0, min(top, hi_lim) - max(base, lo_lim)))
        centers.append(float(center))
    names = _category_names(ax.xaxis if orient == "v" else ax.yaxis, centers)
    keyed = [nm if nm is not None else f"bar {i + 1}" for i, nm in enumerate(names)]
    visible = [i for i, d in enumerate(drawn) if d > 0]
    if len(visible) < 2:
        raise ExplainError(
            "bar_inflation() needs at least two bars with visible length.",
            fix_hint="Check the value-axis limits: bars below the axis minimum draw no length.",
        )
    i_long = max(visible, key=lambda i: drawn[i])
    i_short = min(visible, key=lambda i: drawn[i])
    drawn_ratio = drawn[i_long] / drawn[i_short]
    true_ratio = values[i_long] / values[i_short] if values[i_short] else float("inf")
    return {
        "axis_min": float(lo_lim),
        "axis_max": float(hi_lim),
        "drawn_ratio": float(drawn_ratio),
        "true_ratio": float(true_ratio),
        "inflation": float(drawn_ratio / true_ratio) if true_ratio else float("inf"),
        "longest": names[i_long],
        "shortest": names[i_short],
        "values": dict(zip(keyed, values, strict=True)),
    }


# --------------------------------------------------------------------------- #
# exhibit: a framed raster of a foreign figure
# --------------------------------------------------------------------------- #


def _png_bytes(image: Any) -> bytes:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if isinstance(image, (Figure, Axes)):
        from .figcheck import _AggCanvas, _resolve_figure

        fig = _resolve_figure(image)
        buf = io.BytesIO()
        with _AggCanvas(fig):
            fig.savefig(buf, format="png", dpi=220, facecolor=fig.get_facecolor(),
                        edgecolor="none", bbox_inches="tight", pad_inches=0.06)  # fmt: skip
        return buf.getvalue()
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, str):
        text = image.split(",", 1)[1] if image.startswith("data:") else image
        try:
            return base64.b64decode(text, validate=True)
        except ValueError as exc:
            raise ExplainError(
                "exhibit(image=...) is not a Figure, PNG bytes, or base64 PNG text.",
                fix_hint="Pass the Matplotlib Figure itself; the spec stores it as base64 PNG.",
            ) from exc
    raise ExplainError(
        f"exhibit(image=...) got {type(image).__name__}.",
        fix_hint="Pass a Matplotlib Figure (or the PNG bytes of one).",
    )


def exhibit(
    image: Any,
    *,
    title: str | None = None,
    label: str | None = None,
    quantities: Sequence[Mapping[str, Any]] | None = None,
    describe: str | None = None,
    fit: str | None = None,
    height_mm: float | None = None,
) -> Panel:
    """Show another figure as a framed exhibit inside a mintfig layout.

    ``image`` is a Matplotlib Figure or Axes (rasterized at 220 dpi, tight), PNG bytes,
    or base64 PNG text (how the spec stores it). The exhibit is evidence *about* a
    chart, not data: its own issues do not count against the card. ``quantities``
    states numbers measured from the exhibit (see ``Panel.quantities``), e.g. the
    bar-length ratio from :func:`bar_inflation`, so a takeaway can quote them.

    ``fit="row"`` lets the exhibit share its row with a chart: the row takes the
    neighbour's natural height (at least 0.7 of the exhibit's own), the exhibit is
    scaled to span from the neighbour's measure line to the row's bottom, and the
    neighbours are stretched to end on that same bottom edge. When a row follows, the
    common bottom moves down so the gap to it matches the gap under the header.
    ``height_mm`` fixes the plot height (mm at the target's base scale) instead.
    """
    if fit not in (None, "row"):
        raise ExplainError(f"exhibit(fit={fit!r}) must be None or 'row'.", fix_hint="Use fit='row'.")
    import numpy as np
    from PIL import Image

    png = _png_bytes(image)
    with Image.open(io.BytesIO(png)) as im:
        rgba = np.asarray(im.convert("RGBA"))
    aspect = float(rgba.shape[0]) / float(max(1, rgba.shape[1]))
    encoded = base64.b64encode(png).decode("ascii")
    qty = [dict(q) for q in (quantities or ())]

    def _height_mm(cell_w_mm: float, _m: Any, _s: Any, _t: Any) -> float:
        if height_mm is not None:
            return float(height_mm)
        return float(cell_w_mm) * aspect * (_ROW_FIT_FLOOR if fit == "row" else 1.0)

    def _draw(ctx: _Ctx, ax: Axes) -> Any:
        ax.imshow(rgba, aspect="equal", interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(ctx.theme.axis)
            spine.set_linewidth(0.8 * ctx.sizes.scale)
        if fit != "row":
            return None
        ax.set_anchor("NW")
        return lambda: _fit_row(ctx, ax)

    panel = Panel(
        kind="audit.exhibit",
        title=title,
        label=label,
        unit=None,
        spec={
            "image": encoded,
            "title": title,
            "label": label,
            "quantities": qty or None,
            "describe": describe,
            "fit": fit,
            "height_mm": None if height_mm is None else round(float(height_mm), 3),
        },
        facts=[],
        describe=describe or "Exhibit: an image of another figure",
        _height_mm=_height_mm,
        _draw=_draw,
        quantities=qty,
    )
    panel._exhibit_aspect = aspect  # type: ignore[attr-defined]
    return panel


#: With ``fit="row"`` the row is at least this share of the exhibit's natural height, so
#: a short neighbour never shrinks the exhibit's text below legibility.
_ROW_FIT_FLOOR = 0.7


def _fit_row(ctx: _Ctx, ax: Axes) -> None:
    """Align an exhibit with the panels beside it (``exhibit(fit="row")``), from geometry.

    Top: the top of the first measure line of a neighbour (else the plot top), never
    above the exhibit's own title. Bottom: the row's plot bottom, pulled down by the
    difference between the row gap and the header gap when another row follows. The
    neighbours' axes are stretched to the same bottom; the exhibit is scaled to fit.
    """
    from ._explain.core import _MARGIN_MM, _ROW_GAP_MM

    fig = ctx.fig
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.bbox.width, fig.bbox.height
    own = ax.get_position(original=True)
    x0, x1, top, bottom = own.x0 * fig_w, own.x1 * fig_w, own.y1 * fig_h, own.y0 * fig_h
    key = getattr(ax, "_mintfig_panel_key", None)
    siblings = [
        other for other in fig.axes
        if other is not ax and getattr(other, "_mintfig_panel_key", key) != key
        and other.get_position(original=True).y0 * fig_h < top
        and other.get_position(original=True).y1 * fig_h > bottom
    ]  # fmt: skip
    if not siblings:
        return
    s = ctx.sizes.scale
    px_per_mm = fig.dpi / 25.4
    later_row = any(other.get_position(original=True).y1 * fig_h < bottom for other in fig.axes)
    header_gap_mm = (2.5 if ctx.sizes.compact else 4.0) * s
    row_gap_mm = (4.0 if ctx.sizes.compact else _ROW_GAP_MM) * s
    drop = max(0.0, row_gap_mm - header_gap_mm) * px_per_mm if later_row else 0.0
    new_bottom = bottom - drop

    head_texts = []
    for text in fig.texts:
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.y0 >= top - 0.5 and box.y0 < top + 40.0 * px_per_mm:
            head_texts.append((text, box))
    own_head = [box for _, box in head_texts if x0 - 1.0 <= box.x0 < x1]
    own_floor = min((box.y0 for box in own_head), default=top) - _MARGIN_MM * 0.5 * s * px_per_mm
    measure_tops = []
    for other in siblings:
        pos = other.get_position(original=True)
        sx0, sx1 = pos.x0 * fig_w, pos.x1 * fig_w
        measure_tops.extend(
            box.y1 for text, box in head_texts
            if max(x1, sx0 - 60.0 * px_per_mm) <= box.x0 < sx1
            and abs(text.get_fontsize() - ctx.sizes.small) < 0.01
        )  # fmt: skip
    new_top = min(max(measure_tops, default=top), own_floor)
    new_top = max(new_top, top)

    ax.set_position([x0 / fig_w, new_bottom / fig_h, (x1 - x0) / fig_w, (new_top - new_bottom) / fig_h])
    # what before_after() needs to size the row so the full-width exhibit fills it exactly
    ax._mintfig_row_fit = {  # type: ignore[attr-defined]
        "extra_mm": ((new_top - top) + (bottom - new_bottom)) / px_per_mm,
        "row_mm": (top - bottom) / px_per_mm,
        "width_mm": (x1 - x0) / px_per_mm,
    }
    for other in siblings:
        # the neighbour's labels below its axes (ticks, axis title) end on the common bottom
        pos = other.get_position(original=True)
        tight = other.get_tightbbox(renderer)
        hang = pos.y0 * fig_h - (tight.y0 if tight is not None else pos.y0 * fig_h)
        target = new_bottom + max(hang, 0.0)
        if target < pos.y0 * fig_h:
            other.set_position([pos.x0, target / fig_h, pos.width, pos.y1 - target / fig_h])


# --------------------------------------------------------------------------- #
# findings: a check verdict set in the theme's type
# --------------------------------------------------------------------------- #


def _rule_title(rule: str) -> str:
    return _RULE_TITLES.get(rule) or (rule.replace("_", " ").strip().capitalize() or "Finding")


def _finding_rows(issues: Sequence[Mapping[str, Any]], show: str) -> list[dict[str, Any]]:
    rows = []
    for raw in issues:
        blocks = bool(raw.get("blocks_ship", raw.get("severity") == "error"))
        if show == "blocking" and not blocks:
            continue
        rows.append({
            "rule": str(raw.get("rule") or "finding"),
            "severity": str(raw.get("severity") or "warning"),
            "blocks_ship": blocks,
            "message": " ".join(str(raw.get("message") or "").split()),
        })  # fmt: skip
    rows.sort(key=lambda r: not r["blocks_ship"])
    return rows


def _verdict_text(ship: bool, rows: Sequence[Mapping[str, Any]]) -> str:
    n_block = sum(1 for r in rows if r["blocks_ship"])
    n_warn = len(rows) - n_block
    parts = [f"ship = {ship}"]
    if n_block:
        parts.append(f"{n_block} blocking finding{'s' if n_block != 1 else ''}")
    if n_warn:
        parts.append(f"{n_warn} warning{'s' if n_warn != 1 else ''}")
    return "mint.check: " + ", ".join(parts)


def findings(
    issues: Sequence[Mapping[str, Any]],
    *,
    ship: bool,
    title: str | None = None,
    show: str = "all",
    columns: int = 1,
) -> Panel:
    """A :func:`mintfig.check` verdict set as readable text: each finding's name, rule id
    and message, blocking findings first. ``show="blocking"`` drops the warnings.
    ``columns=2`` flows the findings into two columns (for a full-width row)."""
    if show not in {"all", "blocking"}:
        raise ExplainError(
            f"findings(show={show!r}) must be 'all' or 'blocking'.",
            fix_hint="Use show='blocking' to list only what stops the figure from shipping.",
        )
    if columns not in (1, 2):
        raise ExplainError("findings(columns=...) must be 1 or 2.", fix_hint="Use columns=2 for a wide row.")
    rows = _finding_rows(issues, show)
    if not rows:
        raise ExplainError(
            "findings() got no findings to show.",
            fix_hint="Pass the issues of a check that failed, or show='all' to include warnings.",
        )
    verdict = title or _verdict_text(bool(ship), rows)
    gap_pt = 5.0

    def _layout(cell_w_mm: float, measure: Any, sizes: Any) -> list[list[dict[str, Any]]]:
        """Each column: blocks of wrapped lines (head line, then message lines)."""
        col_gap_pt = 14.0 * sizes.scale
        cell_pt = cell_w_mm * sizes.scale / PT_TO_MM
        col_pt = (cell_pt - col_gap_pt * (columns - 1)) / columns
        blocks = []
        for r in rows:
            head = _rule_title(r["rule"])
            tag = ("blocks ship" if r["blocks_ship"] else "warning") + f" · {r['rule']}"
            blocks.append({
                "head": head,
                "tag": tag,
                "head_w": measure.width_pt(head, sizes.body, "bold"),
                "lines": measure.wrap(r["message"], col_pt, sizes.small),
                "blocks": r["blocks_ship"],
                "col_pt": col_pt,
                "col_gap_pt": col_gap_pt,
            })  # fmt: skip
        if columns == 1 or len(blocks) < 2:
            return [blocks]
        # split in reading order so the columns are as even as possible (ties: left taller)
        heights = [_block_pt(b, sizes) for b in blocks]
        split = min(
            range(1, len(blocks)),
            key=lambda k: (abs(sum(heights[:k]) - sum(heights[k:])), -k),
        )
        return [blocks[:split], blocks[split:]]

    def _block_pt(block: Mapping[str, Any], sizes: Any) -> float:
        return sizes.body * _LINE + len(block["lines"]) * sizes.small * _LINE

    def _height_mm(cell_w_mm: float, measure: Any, sizes: Any, _t: Any) -> float:
        cols = _layout(cell_w_mm, measure, sizes)
        tallest = max(
            sum(_block_pt(b, sizes) for b in col) + gap_pt * sizes.scale * max(len(col) - 1, 0)
            for col in cols
        )
        return (tallest + 2.0 * sizes.scale) * PT_TO_MM / sizes.scale

    def _draw(ctx: _Ctx, ax: Axes) -> None:
        sz, theme = ctx.sizes, ctx.theme
        ax.set_axis_off()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        cols = _layout(ctx.cell_width_mm, ctx.measure, sz)
        for ci, col in enumerate(cols):
            x_pt = ci * (col[0]["col_pt"] + col[0]["col_gap_pt"]) if col else 0.0
            y_pt = 0.0
            for bi, block in enumerate(col):
                if bi:
                    y_pt += gap_pt * sz.scale
                ax.annotate(
                    _plain(block["head"], theme), (0.0, 1.0), xycoords="axes fraction",
                    xytext=(x_pt, -y_pt), textcoords="offset points", ha="left", va="top",
                    fontsize=sz.body, fontweight="bold",
                    color=theme.ink if block["blocks"] else theme.muted, annotation_clip=False,
                )  # fmt: skip
                ax.annotate(
                    _plain(block["tag"], theme), (0.0, 1.0), xycoords="axes fraction",
                    xytext=(x_pt + block["head_w"] + 6.0, -y_pt - 0.12 * sz.body),
                    textcoords="offset points", ha="left", va="top", fontsize=sz.small,
                    color=theme.muted, annotation_clip=False,
                )  # fmt: skip
                y_pt += sz.body * _LINE
                for line in block["lines"]:
                    ax.annotate(
                        _plain(line, theme), (0.0, 1.0), xycoords="axes fraction",
                        xytext=(x_pt, -y_pt), textcoords="offset points", ha="left", va="top",
                        fontsize=sz.small, color=theme.ink if block["blocks"] else theme.muted,
                        annotation_clip=False,
                    )  # fmt: skip
                    y_pt += sz.small * _LINE

    facts = [f"{_rule_title(r['rule'])} ({r['rule']}): {r['message']}" for r in rows]
    return Panel(
        kind="audit.findings",
        title=verdict,
        label=None,
        unit=None,
        spec={
            "issues": rows,
            "ship": bool(ship),
            "title": title,
            "show": show if show != "all" else None,
            "columns": columns if columns != 1 else None,
        },
        facts=facts,
        describe=f"{verdict}: " + "; ".join(_rule_title(r["rule"]) for r in rows),
        _height_mm=_height_mm,
        _draw=_draw,
        alt_facts=facts,
    )


# --------------------------------------------------------------------------- #
# before_after
# --------------------------------------------------------------------------- #


_SENTENCE_STARTS = frozenset(
    {"The", "A", "An", "All", "Every", "Each", "Both", "Most", "No", "None", "Only", "Our", "This",
     "These", "Those", "Its", "Their", "Neither", "Either", "Some", "Many", "Few"}
)  # fmt: skip


def _lead_lower(text: str) -> str:
    """Lower-case a sentence's first word after a colon ("After: the ..."), never a name or acronym."""
    first = text.split(" ", 1)[0]
    if first in _SENTENCE_STARTS:
        return text[:1].lower() + text[1:]
    return text


def _check_parts(check: Any) -> tuple[bool, list[Mapping[str, Any]]]:
    if not isinstance(check, Mapping) or "issues" not in check:
        raise ExplainError(
            "before_after(check=...) needs the result of mint.check(fig).",
            fix_hint="Run report = mint.check(fig, strict_claims=True) and pass report.",
        )
    ship = bool(getattr(check, "ship", check.get("ship")))
    return ship, [i for i in check.get("issues") or () if isinstance(i, Mapping)]


def before_after(
    before: Figure | Axes,
    check: Mapping[str, Any],
    after: Explanation,
    *,
    takeaway: str | None = None,
    subtitle: str | None = None,
    source: str | None = None,
    note: str | None = None,
    kicker: str | None = None,
    before_title: str | None = None,
    after_title: str | None = None,
    quantities: Sequence[Mapping[str, Any]] | None = None,
    show: str = "all",
    style: Any = None,
    width: str | float = "slide",
    strict_claims: bool | None = None,
) -> Explanation:
    """Compose a before/after audit card: the offending chart, its verdict, the fix.

    Parameters
    ----------
    before:
        The offending Matplotlib Figure (or Axes). It is shown as a framed exhibit.
    check:
        ``mint.check(before, ...)``: its verdict and each finding are set in readable
        type below the two charts, blocking findings first (``show="blocking"`` drops
        warnings).
    after:
        The replacement :class:`~mintfig.Explanation`. Its panels are redrawn natively
        beside the exhibit; its takeaway becomes their title unless ``after_title=``.
    takeaway:
        The card's claim, e.g. what the bad chart exaggerated and by how much. Default:
        a sentence naming the number of blocking findings.
    quantities:
        Numbers measured from the offending chart that the takeaway quotes, as
        ``Panel.quantities`` mappings (``{"name": "taller", "value": 2.5, "how": "ratio"}``);
        build them from :func:`bar_inflation` so the claim check can verify them.
    style:
        Theme of the card; default the replacement's theme, so both read in one voice.
    width:
        ``"slide"`` (default) gives the two charts room side by side.

    Returns the card as an :class:`~mintfig.Explanation` (``save``, ``summary``,
    ``to_spec`` and the ship gate work as for any figure).
    """
    from .explainer import explain

    ship, issues = _check_parts(check)
    after_panels = list(getattr(after, "panels", {}).values())
    if not after_panels:
        raise ExplainError(
            "before_after(after=...) needs the replacement Explanation from mint.explain.",
            fix_hint="Build the fix with mint.explain(...) and pass the result.",
        )
    if len(after_panels) > 3:
        raise ExplainError(
            f"before_after() can show a replacement of up to 3 panels; it has {len(after_panels)}.",
            fix_hint="Pass a replacement with the one or two panels that carry its claim.",
        )
    rows = _finding_rows(issues, show)
    n_block = sum(1 for r in rows if r["blocks_ship"])
    card_takeaway = takeaway or (
        f"mint.check blocks the original chart on {n_block} finding{'s' if n_block != 1 else ''} "
        "that the rebuilt figure fixes"
    )
    a_title = after_title if after_title is not None else f"After: {_lead_lower(after.takeaway)}"
    b_title = before_title if before_title is not None else "Before: the chart as published"
    first = after_panels[0]
    first = dataclasses.replace(first, title=a_title, spec={**first.spec, "title": a_title})
    panels = [
        exhibit(before, title=b_title, quantities=quantities, describe="The offending chart, as published",
                fit="row"),
        first,
        *after_panels[1:],
        findings(issues, ship=ship, show=show, columns=2 if len(rows) > 2 else 1),
    ]
    keys = [chr(ord("a") + i) for i in range(len(panels))]
    layout = [[keys[0], keys[1]], *[[k] for k in keys[2:-1]], [keys[-1]]]
    options: dict[str, Any] = {
        "kicker": kicker, "subtitle": subtitle, "source": source, "note": note, "layout": layout,
        "width": width, "style": style if style is not None else after.theme.name,
        "palette": getattr(after, "palette", None), "accent": getattr(after, "accent", None),
        "strict_claims": strict_claims,
    }  # fmt: skip
    card = explain(card_takeaway, *panels, **options)
    # The top row takes the replacement's natural height. When the full-width exhibit is
    # taller than the space that leaves it, rebuild with the row as tall as the exhibit
    # needs (the replacement's rows spread to fill it) rather than shrink the exhibit.
    fit = getattr(card.axes.get(keys[0]), "_mintfig_row_fit", None)
    if fit:
        need_mm = fit["width_mm"] * panels[0]._exhibit_aspect - fit["extra_mm"]  # type: ignore[attr-defined]
        if need_mm > fit["row_mm"] + 0.3:
            import matplotlib.pyplot as plt

            plt.close(card.fig)
            panels[0] = exhibit(
                before, title=b_title, quantities=quantities, describe="The offending chart, as published",
                fit="row", height_mm=need_mm / _sizes_scale(card),
            )  # fmt: skip
            card = explain(card_takeaway, *panels, **options)
    return card


def _sizes_scale(card: Explanation) -> float:
    """The type scale the card was laid out at (``_height_mm`` values are at scale 1)."""
    from ._explain.core import _Sizes

    return _Sizes.from_spec(card.spec, card.theme, card.density).scale


def _register() -> None:
    from ._explain.layout import _BUILDERS, register_kind

    if "audit.exhibit" not in _BUILDERS:
        register_kind("audit.exhibit", exhibit, positional=("image",))
    if "audit.findings" not in _BUILDERS:
        register_kind("audit.findings", findings, positional=("issues", "ship"))


_register()
