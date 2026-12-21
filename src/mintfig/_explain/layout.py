"""Layout engine, Explanation, Summary, explain(), load(), and JSON spec entry points."""

from __future__ import annotations

import contextvars
import json
import math
import re
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import dates as mdates
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure, SubFigure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
)
from matplotlib.transforms import Bbox

from ..specs import JournalSpec, get_spec, mm_to_in
from ..style import EDITORIAL_MONO_FONTS, _installed_font_stack, pin_text_fonts
from ..themes import (
    EXPLAIN_PALETTES,
    MINTFIG_THEME,
    THEME_ALIASES,
    THEMES,
    ExplainPalette,
    Theme,
    apply_accent,
    apply_palette,
    get_theme,
)
from .change import change
from .compare import compare, share
from .core import (
    _ADJUSTMENTS,
    _COL_GAP_MM,
    _HAS_DIGIT,
    _ILLUSTRATIVE_CUE,
    _LINE,
    _MARGIN_MM,
    _ROW_GAP_MM,
    _STRICT,
    _TOPIC_TITLE,
    _VISUAL_DEFECT_RULES,
    COMFORTABLE_PANELS,
    DISPLAY_WIDTH_PX,
    KINDS,
    MAX_PANELS,
    MAX_TITLE_LINES,
    MIN_TEXT_PX,
    PT_TO_MM,
    ExplainError,
    Panel,
    _bracket_candidates,
    _cover_with_ticks,
    _Ctx,
    _date_formatter,
    _fit_axes,
    _glyph_issue,
    _GlyphCapture,
    _guarded,
    _has_items,
    _is_strict,
    _issue,
    _labels_collide,
    _Measure,
    _measure_text,
    _missing_glyphs,
    _pairs,
    _plain,
    _record_adjustment,
    _Sizes,
    _text_color,
    _tick_label,
    _tick_label_boxes,
    _value_axis,
)
from .distribution import distribution, histogram
from .flow import flow
from .forest import forest
from .matrix import matrix
from .relate import relate
from .timeline import timeline
from .trend import trend
from .waterfall import waterfall

# --------------------------------------------------------------------------- #
# table
# --------------------------------------------------------------------------- #


@_guarded("table", aliases={"measure": "label"})
def table(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Any]] | Sequence[Sequence[Any]],
    *,
    columns: Sequence[str] | None = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    units: Mapping[str, str] | None = None,
    highlight: str | Sequence[str] | None = None,
    baseline: str | None = None,
    bold_best: bool | str | Mapping[str, str] = False,
    sort: str | None = None,
    align: Mapping[str, str] | None = None,
    fmt: str | Mapping[str, str] | None = None,
    bars: str | Sequence[str] | None = None,
    interval: Mapping[str, Any] | None = None,
    interval_label: str | None = None,
    spark: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    group_by: str | None = None,
    highlight_col: str | None = None,
    highlight_col_color: str | None = None,
    highlight_col_fill: str | None = None,
    row_best: str | Sequence[str] | Mapping[str, str] | None = None,
    row_best_cols: Sequence[str] | None = None,
    row_best_fill: tuple[str, str] | Sequence[str] | None = None,
    sublabel_col: str | None = None,
    grid: str = "booktabs",
) -> Panel:
    """Exact lookup table or scorecard with booktabs/box rules, editorial styling and in-cell graphics."""
    for arg_name, arg_val in (
        ("units", units),
        ("align", align),
        ("interval", interval),
        ("spark", spark),
    ):
        if arg_val is not None and not isinstance(arg_val, Mapping):
            raise ExplainError(
                f"table({arg_name}=...) must be a mapping keyed by column name, got {type(arg_val).__name__}.",
                fix_hint=f'Pass a dict for {arg_name}=, e.g. {arg_name}={{"Score": ...}}.',
            )
    from .._table import table as _build_table

    return _build_table(
        rows,
        columns=columns,
        title=title,
        label=label,
        unit=unit,
        units=units,
        highlight=highlight,
        baseline=baseline,
        bold_best=bold_best,
        sort=sort,
        align=align,
        fmt=fmt,
        bars=bars,
        interval=interval,
        interval_label=interval_label,
        spark=spark,
        group_by=group_by,
        highlight_col=highlight_col,
        highlight_col_color=highlight_col_color,
        highlight_col_fill=highlight_col_fill,
        row_best=row_best,
        row_best_cols=row_best_cols,
        row_best_fill=row_best_fill,
        sublabel_col=sublabel_col,
        grid=grid,
    )


# --------------------------------------------------------------------------- #
# custom
# --------------------------------------------------------------------------- #


@_guarded("custom", aliases={"measure": "label"})
def custom(
    draw: Callable[[Axes], None],
    *,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    height_mm: float = 48.0,
    describe: str = "Custom panel",
) -> Panel:
    """Escape hatch: draw anything on a house-styled Axes when no form fits.

    The built-in rules do not apply inside ``draw``; preflight still does.
    """
    if not callable(draw):
        raise ExplainError(
            "custom(draw) must be a function taking an Axes.", fix_hint="Pass def draw(ax): ..."
        )

    def _draw(ctx: _Ctx, ax: Axes) -> None:
        _value_axis(ax, ctx.sizes, ctx.theme)
        draw(ax)

    return Panel(
        kind="custom",
        title=title,
        label=label,
        unit=unit,
        spec={"title": title, "label": label, "unit": unit},
        facts=[],
        describe=describe,
        _height_mm=lambda _w, _m, _s, _t: float(height_mm),
        stretch=True,
        _draw=_draw,
    )


# --------------------------------------------------------------------------- #
# Layout and the Explanation object
# --------------------------------------------------------------------------- #


def _auto_layout(keys: list[str]) -> list[list[str]]:
    n = len(keys)
    if n <= 2:
        return [keys]
    if n == 3:
        return [[keys[0], keys[0]], [keys[1], keys[2]]]
    if n % 2 == 0:
        return [keys[i : i + 2] for i in range(0, n, 2)]
    return [[keys[0], keys[0]], *[keys[i : i + 2] for i in range(1, n, 2)]]


def _validate_layout(layout: Sequence[Sequence[str]], keys: list[str]) -> list[list[str]]:
    rows = [[str(k) for k in row] for row in layout]
    seen: list[str] = []
    for row in rows:
        if not row:
            raise ExplainError(
                "layout has an empty row.", fix_hint='e.g. layout=[["a"], ["b", "c"]].'
            )
        collapsed = [k for i, k in enumerate(row) if i == 0 or row[i - 1] != k]
        if len(set(collapsed)) != len(collapsed):
            raise ExplainError(
                f"layout row {row!r} repeats a panel non-contiguously.",
                fix_hint="Repeat a key only side by side to make that panel wider.",
            )
        for key in collapsed:
            if key in seen:
                raise ExplainError(
                    f"layout places panel {key!r} in more than one row.",
                    fix_hint="Each panel occupies one row; rows are stacked top to bottom.",
                )
            seen.append(key)
    if sorted(seen) != sorted(keys):
        raise ExplainError(
            f"layout uses panels {sorted(seen)!r} but the figure has {sorted(keys)!r}.",
            fix_hint="Panels are keyed a, b, c ... in the order passed; list each exactly once.",
        )
    return rows


#: Named colour slots for ``explain(colors=...)``: an index into the theme's validated
#: series palette, so a pinned colour stays colour-blind and grayscale safe in every style.
COLOR_SLOTS: dict[str, int] = {"blue": 0, "red": 1, "green": 2, "amber": 3}


#: Forms that draw every item in its entity colour when the registry names it, even in a
#: panel with highlight= (waterfall, flow, timeline, table and relate keep their own
#: encodings for items they do not highlight).
_ONE_COLOUR_KINDS = frozenset({"compare", "share", "change", "trend", "distribution", "forest"})


def _entity_key(name: object) -> str:
    return str(name).strip()


def _word_colours(panel_colors: Sequence[Mapping[str, str]], theme: Theme) -> dict[str, str]:
    """Entity name -> its drawn colour, for colouring names in the takeaway and titles.

    Ink (baselines) and colours shared by two names (palette overflow) are left out."""
    found: dict[str, str] = {}
    for colours in panel_colors:
        for name, col in colours.items():
            key = _entity_key(name)
            if key and col != theme.ink:
                found.setdefault(key, col)
    shared = {c for c in found.values() if list(found.values()).count(c) > 1}
    return {k: c for k, c in found.items() if c not in shared}


#: Group names that are also ordinary words in a sentence ("regressed after v2.3"): a
#: coloured "after" in the takeaway would point at nothing, so these are never coloured.
_ORDINARY_WORDS = frozenset(
    {
        "after", "all", "before", "both", "each", "high", "low", "mean", "median",
        "new", "none", "old", "other", "others", "rest", "same", "total",
    }
)


#: Two-letter English words: a group named "is" or "on" is never matched in a sentence.
_TWO_LETTER_WORDS = frozenset(
    {
        "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is",
        "it", "me", "my", "no", "of", "ok", "on", "or", "so", "to", "up", "us", "we",
    }
)


def _nameable(name: str) -> bool:
    """A name that can be told apart from the words around it in a sentence: three or
    more characters, or two ("xl", "v3") that are not an English word; never one of
    ``_ORDINARY_WORDS``."""
    low = name.lower()
    if low in _ORDINARY_WORDS or len(name) < 2:
        return False
    return len(name) >= 3 or low not in _TWO_LETTER_WORDS


def _name_pattern(name: str) -> str:
    """Regex for ``name`` as written or with its first letter's case changed."""
    head = f"[{name[0].upper()}{name[0].lower()}]" if name[0].isalpha() else re.escape(name[0])
    return head + re.escape(name[1:])


def _name_runs(text: str, colours: Mapping[str, str]) -> list[tuple[str, str | None]]:
    """``text`` cut into runs: each whole-word entity name with its colour.

    A name matches as written or with its first letter's case changed ("Checkout" at
    the start of a sentence); one-letter names, two-letter English words ("is") and the
    names in ``_ORDINARY_WORDS`` are left alone, since they are also ordinary words."""

    def _norm(word: str) -> str:
        return word[:1].lower() + word[1:]

    names = sorted((k for k in colours if _nameable(k)), key=len, reverse=True)
    if not names:
        return [(text, None)]
    by_norm = {_norm(k): colours[k] for k in names}
    alternatives = "|".join(_name_pattern(k) for k in names)
    runs: list[tuple[str, str | None]] = []
    pos = 0
    for m in re.finditer(rf"(?<!\w)(?:{alternatives})(?!\w)", text):
        if m.start() > pos:
            runs.append((text[pos : m.start()], None))
        runs.append((m.group(0), by_norm[_norm(m.group(0))]))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], None))
    return runs or [(text, None)]


#: Forms drawn in one colour unless told what to emphasise: explain() infers their
#: emphasis from the takeaway (trend, relate and grouped compare colour every series
#: already, so their names are coloured without inference).
_INFER_EMPHASIS_KINDS = frozenset({"compare", "distribution", "forest", "matrix"})
#: Names that are the reference wherever they appear in a takeaway ("+0.13 over baseline").
_REFERENCE_NAMES = frozenset({"baseline", "control", "base", "reference", "incumbent"})
#: A name right after one of these is the reference the subject is measured against.
_AGAINST = re.compile(
    r"(?:\bover|\bvs\.?|\bversus|\bthan|\bagainst|\brelative to|\bcompared (?:to|with)|\bfrom)"
    r"\s+(?:the\s+)?$",
    re.IGNORECASE,
)
#: Category names that are also everyday words in a takeaway ("a large gain", "the best
#: run"): they count only when quoted, since the sentence may not mean the category.
_COMMON_NAMES = _ORDINARY_WORDS | _REFERENCE_NAMES | frozenset(
    {
        "bad", "best", "big", "bottom", "current", "default", "down", "early", "fast",
        "first", "full", "good", "half", "huge", "large", "last", "late", "least", "less",
        "long", "main", "medium", "more", "most", "off", "only", "out", "short", "slow",
        "small", "standard", "tiny", "top", "worst",
    }
)


def _infer_emphasis(takeaway: str, panel: Panel) -> dict[str, Any] | None:
    """``{"highlight": [...], "baseline": name}`` for a one-colour panel whose takeaway
    names a strict subset of its categories as whole words; None otherwise.

    A named category after "over", "vs", "than" (or called "baseline"/"control") is the
    reference, given as ``baseline`` when the form takes one; the others are the subject
    (``highlight``). Nothing is inferred when the caller passed ``highlight=`` or
    ``baseline=``, when every category is named, or from a name that is also an
    everyday word ("small", "new") unless the takeaway quotes it."""
    if panel.kind not in _INFER_EMPHASIS_KINDS or panel.emphasis_given:
        return None
    if panel.kind == "matrix":
        if panel.spec.get("highlight") is not None:
            return None
        rows = [str(r) for r in panel.spec.get("rows") or []]
        cols = [str(c) for c in panel.spec.get("cols") or []]
        categories = list(dict.fromkeys([*rows, *cols]))
        takes_baseline = False
    else:
        if panel.color_mode != "uniform":
            return None
        categories = [str(n) for n in panel.color_items]
        takes_baseline = True
    subjects: list[str] = []
    references: list[str] = []
    mentioned = 0
    for name in categories:
        hits = list(re.finditer(rf"(?<!\w){_name_pattern(name)}(?!\w)", takeaway)) if name else []
        mentioned += bool(hits)
        if not hits or not _nameable(name):
            continue
        against = any(_AGAINST.search(takeaway[: m.start()]) for m in hits)
        is_reference = takes_baseline and (name.lower() in _REFERENCE_NAMES or against)
        quoted = any(
            m.start() > 0 and takeaway[m.start() - 1] in "'\"`\N{LEFT SINGLE QUOTATION MARK}"
            "\N{LEFT DOUBLE QUOTATION MARK}"
            for m in hits
        )
        named_reference = is_reference and name.lower() in _REFERENCE_NAMES
        if name.lower() in _COMMON_NAMES and not quoted and not named_reference:
            continue
        (references if is_reference else subjects).append(name)
    if not (subjects or references) or mentioned >= len(categories):
        return None  # nothing to go on, or every item named: no subset to emphasise
    if panel.kind == "matrix":
        row_hits = [r for r in rows if r in subjects]
        col_hits = [c for c in cols if c in subjects]
        cells = [[r, c] for r in row_hits for c in col_hits if r != c]
        return {"highlight": cells or list(subjects), "baseline": None}
    return {"highlight": subjects or None, "baseline": references[0] if references else None}


def _with_inferred_emphasis(takeaway: str, panel: Panel) -> Panel:
    """``panel`` rebuilt with the emphasis its takeaway implies (see ``_infer_emphasis``);
    ``panel`` itself when nothing is inferred or the rebuilt form refuses it."""
    inferred = _infer_emphasis(takeaway, panel)
    if inferred is None:
        return panel
    spec = {**panel.to_spec(), **{k: v for k, v in inferred.items() if v is not None}}
    try:
        rebuilt = panel_from_spec(spec)
    except ExplainError:
        return panel
    rebuilt.inferred_emphasis = {k: v for k, v in inferred.items() if v is not None}
    return rebuilt


def _text_line(
    fig: Figure,
    x: float,
    y: float,
    line: str,
    theme: Theme,
    colours: Mapping[str, str],
    **kw: Any,
) -> list[Any]:
    """Draw one wrapped line (va="top" at figure fraction ``x``, ``y``); entity names in it
    take their contrast-safe text colour. Each later run is anchored to the previous
    run's right edge, so the line keeps its measured width at any dpi."""
    from matplotlib.text import Annotation

    runs = _name_runs(line, colours)
    ink = kw.pop("color")
    if len(runs) == 1:
        return [fig.text(x, y, _plain(line, theme), color=ink, **kw)]

    def _col(col: str | None) -> str:
        if col is None:
            return ink
        return _text_color(col, background=theme.background, ink=theme.ink)

    drawn = [fig.text(x, y, _plain(runs[0][0], theme), color=_col(runs[0][1]), **kw)]
    rest = {k: v for k, v in kw.items() if k not in {"ha", "va"}}
    for run, col in runs[1:]:
        art = Annotation(
            _plain(run, theme),
            xy=(1.0, 0.0),
            xycoords=drawn[-1],
            ha="left",
            va="bottom",
            color=_col(col),
            annotation_clip=False,
            **rest,
        )
        # Kept with the figure's other texts (as fig.text would), not in fig.artists.
        art.set_figure(fig)
        fig.texts.append(art)
        art._remove_method = fig.texts.remove  # type: ignore[attr-defined]
        drawn.append(art)
    return drawn


_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _normalize_hex_color(raw: str) -> str | None:
    """Normalize ``#RGB`` or ``#RRGGBB`` to uppercase ``#RRGGBB``, else ``None``."""
    cleaned = raw.strip()
    if not _HEX_COLOR_RE.fullmatch(cleaned):
        return None
    if len(cleaned) == 4:
        r, g, b = cleaned[1], cleaned[2], cleaned[3]
        return f"#{r}{r}{g}{g}{b}{b}".upper()
    return cleaned.upper()


def _pinned_colors(colors: object, theme: Theme) -> dict[str, str]:
    """Read ``explain(colors={name: slot_or_hex})`` into ``{name: hex}``."""
    if colors is None:
        return {}
    slots = ", ".join(f'"{s}"' for s in COLOR_SLOTS)
    hint = (
        f"Pass colors={{name: slot_or_hex}} with slot one of {slots} or a #HEX color, e.g. "
        'colors={"no retrieval": "red", "full model": "#1F5A9D"}. Named slots resolve to the '
        "style's validated palette (colour-blind and grayscale separated)."
    )
    if not _has_items(colors):
        raise ExplainError(
            f"explain(colors=...) must map names to colour slots or #HEX strings, got {type(colors).__name__}.",
            fix_hint=hint,
            rule="bad_colors",
        )
    out: dict[str, str] = {}
    used: dict[str, str] = {}
    for name, slot in _pairs(colors):
        key = _entity_key(name)
        if not isinstance(slot, str):
            raise ExplainError(
                f"explain(colors[{key!r}]) = {slot!r} is not a colour slot or #HEX string.",
                fix_hint=hint,
                rule="bad_colors",
            )
        word = slot.strip().lower()
        if word in COLOR_SLOTS:
            resolved = theme.series_colors[COLOR_SLOTS[word] % len(theme.series_colors)].upper()
            token = word
        else:
            hex_val = _normalize_hex_color(slot)
            if hex_val is None:
                raise ExplainError(
                    f"explain(colors[{key!r}]) = {slot!r} is not a colour slot or #HEX string.",
                    fix_hint=hint,
                    rule="bad_colors",
                )
            resolved = hex_val
            token = hex_val
        if resolved in used:
            raise ExplainError(
                f"explain(colors=...) gives {used[resolved]!r} and {key!r} the same colour {token!r}; "
                "one colour must mean one thing.",
                fix_hint=f"Give each pinned name its own slot ({slots}) or distinct #HEX colour; "
                "leave the rest unpinned (they take the figure's own colours).",
                rule="bad_colors",
            )
        used[resolved] = key
        out[key] = resolved
    return out


def _colour_registry(
    panels: Sequence[Panel], theme: Theme, pinned: Mapping[str, str]
) -> tuple[list[dict[str, str]], str, list[dict[str, Any]]]:
    """One colour per named entity across the whole figure.

    Entities are the names a panel emphasises (highlighted items, then trend series and
    relate groups that are coloured by default) plus ``pinned`` names, each group in
    order of first appearance. Each gets one colour from one pool: the accent order when any panel has a
    highlight, else the series order, with the uniform default colour moved last when some
    panel still draws in it. Returns per-panel ``{name: colour}`` maps (keys are the
    panel's own names), the uniform colour, and issues.
    """
    # Highlighted names first (they are what the takeaway is about and get the warm
    # accent), then names coloured by default (trend series, relate groups); each in
    # order of first appearance across the panels.
    # A baseline (control, "before") is drawn in ink wherever it appears, unless pinned:
    # it never takes a palette colour, so a control is never the red one.
    baselines = {
        _entity_key(p.color_baseline)
        for p in panels
        if p.color_baseline and _entity_key(p.color_baseline) not in pinned
    }
    entities: list[str] = []
    for modes in (("highlight",), ("series",)):
        for panel in panels:
            if panel.color_mode not in modes:
                continue
            for name in panel.color_focus:
                key = _entity_key(name)
                if key and key not in entities and key not in baselines:
                    entities.append(key)
    known = set(entities) | set(pinned)

    def _uniform(panel: Panel) -> bool:
        if not panel.uses_default:
            return False
        if panel.color_mode == "series":
            return True  # an unnamed single series
        return not any(_entity_key(nm) in known for nm in panel.color_items)

    any_highlight = any(p.color_mode == "highlight" for p in panels)
    base = list(theme.accent_colors) if any_highlight else list(theme.series_colors)
    base += [c for c in theme.series_colors if c not in base]
    default = theme.default_color
    pool = [c for c in base if c not in pinned.values()]
    if any(_uniform(p) for p in panels) and default in pool and not (any_highlight and pool[0] == default):
        pool = [c for c in pool if c != default] + [default]

    registry: dict[str, str] = dict(pinned)
    registry.update({key: theme.ink for key in baselines})
    known |= baselines
    overflow: list[str] = []
    for key in entities:
        if key in registry:
            continue
        if pool:
            registry[key] = pool.pop(0)
        else:
            overflow.append(key)

    taken = set(registry.values())
    uniform = default
    if default in taken:  # a pinned or fifth entity took it: use a free colour if one is left
        uniform = next((c for c in base if c not in taken), default)

    per_panel: list[dict[str, str]] = []
    for panel in panels:
        colours: dict[str, str] = {}
        if panel.color_mode != "none":
            wanted = (
                list(panel.color_focus)
                if panel.color_mode in {"highlight", "series"}
                else [nm for nm in panel.color_items if _entity_key(nm) in known]
            )
            if panel.color_mode == "series":
                # coloured by default: entities pinned elsewhere keep their colour too
                wanted = list(dict.fromkeys(wanted))
            if panel.color_baseline and panel.color_baseline not in wanted:
                wanted.append(panel.color_baseline)
            for name in wanted:
                key = _entity_key(name)
                if key in registry:
                    colours[name] = registry[key]
            for name in wanted:  # overflow: a colour not used elsewhere in this panel
                if name not in colours and _entity_key(name):
                    free = [c for c in base if c not in colours.values()]
                    colours[name] = free[0] if free else base[0]
        per_panel.append(colours)

    # One colour per entity: a name drawn in its colour (or in ink, as a baseline) in any
    # panel is drawn so in a highlight panel too; only the highlighted names carry the
    # emphasis there, and names coloured nowhere stay grey context.
    drawn: dict[str, str] = {}
    for colours in per_panel:
        for name, col in colours.items():
            key = _entity_key(name)
            if registry.get(key) == col:
                drawn.setdefault(key, col)
    for panel, colours in zip(panels, per_panel, strict=True):
        if panel.color_mode == "highlight" and panel.kind in _ONE_COLOUR_KINDS:
            for name in panel.color_items:
                key = _entity_key(name)
                if name not in colours and key in drawn:
                    colours[name] = drawn[key]

    issues: list[dict[str, Any]] = []
    if overflow:
        named = [*list(registry)[: len(base)], *overflow]
        issues.append(
            _issue(
                "colour_reused_across_panels",
                "warning",
                f"{len(named)} names need colour across the panels "
                f"({', '.join(map(repr, named[:8]))}) but the palette has {len(base)} "
                f"colours; {', '.join(map(repr, overflow))} reuse a colour that means "
                "something else in another panel.",
                "Highlight fewer names (the ones the takeaway is about), or split the "
                "argument into two figures.",
            )
        )
    return per_panel, uniform, issues


#: Plot height cap (mm at scale 1) for a full-width trend/relate in a multi-row figure.
_FULL_ROW_STRETCH_MM = 44.0
#: How much a bar-like panel may grow to fill a row set by a taller neighbour.
_ROW_GROWTH = 1.3
#: Narrowest plot area (mm at scale 1) a panel may be left with after its labels fit.
_MIN_PLOT_MM = 20.0


def _check_plot_width(fig: Figure, panel: Panel, ax: Axes, rect: Bbox, scale: float) -> None:
    """Refuse a panel whose labels leave a sliver of plot (end labels in a narrow cell)."""
    if panel.kind in {"matrix", "custom", "table"} or panel.kind in _EXTENSION_KINDS:
        return
    px_per_mm = float(fig.dpi) / 25.4
    plot_mm = ax.get_window_extent(fig.canvas.get_renderer()).width / px_per_mm
    # Lines and scatters need room to show a shape; bars, dots and slopes less so.
    least = _MIN_PLOT_MM if panel.stretch or panel.kind == "trend" else 0.4 * _MIN_PLOT_MM
    floor = min(least * scale, 0.42 * rect.width / px_per_mm)
    if plot_mm + 0.05 < floor:
        hint = 'Use fewer columns (e.g. layout=[["a", "a"], ["b", "c"]] gives one panel the full width), shorten the item or series names'
        if panel.kind == "trend":
            hint += ", or pass end_values=False to drop the numbers at the line ends"
        raise ExplainError(
            f"The labels leave only {plot_mm:.0f} mm of plot area (at least {floor:.0f} mm is "
            "needed to read the data).",
            fix_hint=hint + ".",
            rule="panel_too_small",
        )


def _fit_ticks(fig: Figure, ax: Axes, which: str = "xy") -> None:
    """Thin tick labels that would touch ("8001,200 1,600") on every axis of ``ax``.

    Runs after layout, so the decision uses the measured label widths and the final
    axes size. A "nice number" locator gets fewer bins; a date locator fewer ticks;
    fixed ticks (log decades, measured x positions, categories) keep a greedy subset
    counted back from the last label, so the end of the range stays labelled.
    """
    renderer = fig.canvas.get_renderer()
    for axis, horizontal in ((ax.xaxis, True), (ax.yaxis, False)):
        if not axis.get_visible() or axis.axis_name not in which:
            continue
        size = max((t.label1.get_fontsize() for t in axis.get_major_ticks()[:1]), default=8.0)
        gap = 0.55 * size * fig.dpi / 72.0
        for _ in range(8):
            boxes = _tick_label_boxes(axis, renderer)
            if len(boxes) < 2 or not _labels_collide(boxes, horizontal, gap):
                break
            locator = axis.get_major_locator()
            if isinstance(locator, MaxNLocator) and len(boxes) > 2:
                nbins = locator._nbins if isinstance(locator._nbins, int) else len(boxes)
                # Fewer bins on round steps keep both ends labelled ("0 1,000 2,000").
                locator.set_params(nbins=max(1, min(nbins, len(boxes)) - 1), steps=[1, 2, 5, 10])
                continue
            if isinstance(locator, mdates.AutoDateLocator) and len(boxes) > 2:
                fewer = mdates.AutoDateLocator(minticks=2, maxticks=max(2, len(boxes) - 1))
                fewer.set_axis(axis)
                lo_v, hi_v = sorted(axis.get_view_interval())
                # Day-of-month labels ("15 Sep") are wide: when the locator cannot go below
                # the current count, fall through to the greedy subset instead of looping.
                if len(fewer.tick_values(mdates.num2date(lo_v), mdates.num2date(hi_v))) < len(
                    boxes
                ):
                    axis.set_major_locator(fewer)
                    axis.set_major_formatter(_date_formatter(fewer))
                    continue
            # Greedy subset from the end: keep a label when it clears the last one kept.
            ordered = sorted(boxes, key=lambda lb: lb[1].x0 if horizontal else lb[1].y0)
            kept: list[tuple[float, Bbox]] = [ordered[-1]]
            for loc, box in reversed(ordered[:-1]):
                prev = kept[-1][1]
                room = (prev.x0 - box.x1) if horizontal else (prev.y0 - box.y1)
                if room >= gap:
                    kept.append((loc, box))
            keep = [loc for loc, _ in kept]
            old = axis.get_major_formatter()
            span = abs(float(np.diff(axis.get_view_interval())[0])) or 1.0
            # A formatter that labels ticks as a set (concise dates) keeps the labels it
            # gave in context; called one value at a time it would print a bare year.
            shown: dict[float, str] = {}
            if isinstance(old, mdates.ConciseDateFormatter):
                locs = [float(v) for v in axis.get_majorticklocs()]
                shown = dict(zip(locs, old.format_ticks(locs), strict=True))

            def _subset(
                v: float,
                pos: Any,
                old: Any = old,
                keep: list[float] = keep,
                span: float = span,
                shown: dict[float, str] = shown,
            ) -> str:
                for k in keep:
                    if abs(v - k) <= 1e-9 * max(abs(k), span):
                        return shown.get(k) or old(v, pos)
                return ""

            axis.set_major_formatter(FuncFormatter(_subset))
            break
        cover = getattr(ax, "_mintfig_cover", None)
        bracket = getattr(ax, "_mintfig_bracket", None)
        if (
            bracket is not None
            and horizontal
            and axis.get_scale() == "linear"
            and _bracket_with_ticks(fig, axis, *bracket)
        ):
            continue
        if cover is not None and horizontal and axis.get_scale() == "linear":
            _cover_with_ticks(axis, *cover)


def _bracket_with_ticks(
    fig: Figure, axis: Any, lo: float, hi: float, max_ticks: int, minus: str
) -> bool:
    """Round ticks that bracket [lo, hi]: at least three, the lowest at or below every
    observation and the highest at or above it, on the nice step that widens the axis
    least among those whose labels fit (see ``_bracket_candidates``). Returns False when
    no step fits, leaving the caller's fallback in charge."""
    span = (hi - lo) or abs(hi) or 1.0
    renderer = fig.canvas.get_renderer()
    size = max((t.label1.get_fontsize() for t in axis.get_major_ticks()[:1]), default=8.0)
    gap = 0.55 * size * fig.dpi / 72.0
    set_lim = axis.axes.set_xlim if axis.axis_name == "x" else axis.axes.set_ylim
    old_lim = axis.get_view_interval()
    old_locator, old_formatter = axis.get_major_locator(), axis.get_major_formatter()
    for ticks in _bracket_candidates(lo, hi, max_ticks):
        count = len(ticks)
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(
            FuncFormatter(lambda v, _p, m=minus, a=axis: _tick_label(v, m, a))
        )
        # Dots on an end tick stay whole: the view reaches 3% of the span past the data.
        margin = 0.03 * span
        set_lim(min(ticks[0], lo - margin), max(ticks[-1], hi + margin))
        boxes = _tick_label_boxes(axis, renderer)
        if len(boxes) == count and not _labels_collide(boxes, True, gap):
            return True
    axis.set_major_locator(old_locator)
    axis.set_major_formatter(old_formatter)
    set_lim(*old_lim)
    return False


#: Which tick labels of each form are numbers or dates that may be thinned (never names).
_TICK_AXES = {
    "trend": "xy",
    "relate": "xy",
    "distribution": "x",
    "compare": "x",
    "timeline": "x",
    "forest": "x",
}


#: Mathtext draws a superscript or subscript at this fraction of its parent's size.
_SCRIPT_SHRINK = 0.7


def _script_depth(text: str) -> int:
    """Deepest superscript/subscript nesting inside the ``$...$`` parts of ``text``.

    ``"µm$^{2}$"`` is 1, ``"$e^{x^{2}}$"`` is 2, plain text (or escaped ``\\$``) is 0.
    """
    parts = re.split(r"(?<!\\)\$", text)
    deepest = 0
    for math_part in parts[1::2]:
        stack: list[int] = []  # depth of each open brace group
        depth = 0
        pending = False  # the next token or group is a script
        for ch in math_part:
            if ch in "^_":
                pending = True
                continue
            if ch == "{":
                stack.append(depth)
                if pending:
                    depth += 1
                    deepest = max(deepest, depth)
                pending = False
                continue
            if ch == "}":
                depth = stack.pop() if stack else 0
                continue
            if pending and not ch.isspace():
                deepest = max(deepest, depth + 1)
                pending = False
    return deepest


class Summary(dict):  # type: ignore[type-arg]
    """What :meth:`Explanation.save` returns: a plain dict that prints as indented JSON.

    Keys: ``schema_version``, ``ok``, ``style``, ``path``, ``size_px``, ``size_mm``,
    ``display``, ``takeaway``, ``panels`` (key, kind, title, facts), ``narrative``
    (L1–L4 semantic narrative), ``alt_text``, ``colors``, ``issues`` and ``rendered``. ``display`` holds ``width_px`` (the chat
    width the sizes refer to), ``min_text_px`` (smallest font size at that width,
    counting each text at its own size) and ``min_script_px``: the smallest
    mathtext superscript or subscript at that width (drawn at about 70% of its
    label's size, 49% when nested), or ``None`` when the figure has no scripts.
    The ``min_text_px`` floor does not apply to scripts. ``display.height_px`` is the
    display height at that width. ``deliver`` says how to put the figure in a reply:
    ``markdown`` (image link, once a .png/.svg is saved), ``caption`` (one sentence),
    ``text`` (plain rendering for a code block) and ``html`` (path, once saved as .html).

    ``str(summary)`` (and ``print``) is a compact JSON view: ok, ship, path, takeaway,
    deliver, issues, and per panel key, kind, title, the first three facts and a
    ``more_facts`` count. ``json.dumps(summary)`` is the full form.
    """

    def compact(self) -> dict[str, Any]:
        """The subset an agent reads first; the dict itself keeps every key."""
        panels = []
        for panel in self.get("panels") or []:
            facts = list(panel.get("facts") or [])
            panels.append(
                {
                    "key": panel.get("key"),
                    "kind": panel.get("kind"),
                    "title": panel.get("title"),
                    "facts": facts[:_COMPACT_FACTS],
                    "more_facts": max(0, len(facts) - _COMPACT_FACTS),
                }
            )
        return {
            "ok": self.get("ok"),
            "ship": self.get("ship"),
            "path": self.get("path"),
            "takeaway": self.get("takeaway"),
            "deliver": self.get("deliver"),
            "issues": self.get("issues", []),
            "panels": panels,
        }

    def __str__(self) -> str:
        return json.dumps(self.compact(), indent=2, ensure_ascii=False)


#: Facts per panel in the compact summary view.
_COMPACT_FACTS = 3

#: Facts that describe how numbers were read, not what they show: never a caption.
_CAPTION_SKIP = (
    "intervals read as",
    "from unrounded values",
    "points missing",
    " rows \N{MULTIPLICATION SIGN} ",
)
_CAPTION_STOPWORDS = {
    "than", "that", "this", "with", "from", "into", "over", "after", "before", "about",
    "their", "there", "where", "which", "while", "most", "more", "less", "only", "same",
    "each", "every", "both", "stays", "still", "when", "what", "were", "have", "been",
}


def _delivery_kind(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in {".png", ".svg"}:
        return "image"
    if suffix in {".html", ".htm"}:
        return "html"
    return None


def _reader_path(path: Path) -> str:
    """Relative to the working directory when the file is under it, else absolute."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _markdown_target(path: str) -> str:
    return f"<{path}>" if re.search(r"[\s()]", path) else path


def _claimed_caption(takeaway: str, panels: Mapping[str, Panel]) -> str | None:
    """The fact segments that print the takeaway's numbers (under the derivations the
    epistemic audit uses: as stated, or a fraction x100), joined into one sentence.

    Facts are split at "; "; a later segment ("−0.08 vs full model (0.82)") is prefixed
    with its item ("no retrieval: 0.74 ..." -> "no retrieval"). At most two segments, the
    one covering most claims first; ties go to the earlier panel and fact. None when no
    fact prints a claimed number.
    """
    from ..epistemic import claim_numbers, fact_states

    claims = claim_numbers(takeaway)
    if not claims:
        return None
    candidates: list[tuple[set[int], str, Panel]] = []
    for panel in panels.values():
        for fact in panel.facts:
            if any(skip in fact for skip in _CAPTION_SKIP):
                continue
            segments = fact.split("; ")
            subject = segments[0].split(": ", 1)[0] if ": " in segments[0] else None
            for k, segment in enumerate(segments):
                hits = {i for i, claim in enumerate(claims) if fact_states(claim, segment)}
                if not hits:
                    continue
                text = f"{subject} {segment}" if (k and subject) else segment
                candidates.append((hits, text, panel))
    chosen: list[tuple[str, Panel]] = []
    covered: set[int] = set()
    while candidates and len(chosen) < 2:
        hits, text, panel = max(candidates, key=lambda c: len(c[0] - covered))
        if not hits - covered:
            break
        covered |= hits
        chosen.append((text, panel))
    if not chosen:
        return None
    sentence = "; ".join(text for text, _ in chosen)
    for text, panel in chosen:
        label = panel.spec.get("error_label") or panel.spec.get("band_label")
        if label and "\N{EN DASH}" in text and str(label) not in sentence:
            sentence = f"{sentence} ({label})"
    return _as_sentence(sentence)


def _caption(takeaway: str, panels: Mapping[str, Panel]) -> str | None:
    """One sentence for under the figure: the facts that print the takeaway's numbers
    (:func:`_claimed_caption`), else the one fact sharing the most names and numbers
    with the takeaway.

    Ties go to the earlier panel and the earlier fact. A fact quoting interval bounds
    names the interval (``error_label=`` / ``band_label=``).
    """
    claimed = _claimed_caption(takeaway, panels)
    if claimed is not None:
        return claimed
    words = {
        w
        for w in re.findall(r"[a-z][a-z\-]+", takeaway.lower())
        if len(w) > 3 and w not in _CAPTION_STOPWORDS
    }
    numbers = set(re.findall(r"\d+(?:\.\d+)?", takeaway))
    best: tuple[str, Panel] | None = None
    best_score = -1
    for panel in panels.values():
        for fact in panel.facts:
            if any(skip in fact for skip in _CAPTION_SKIP):
                continue
            low = fact.lower()
            score = sum(1 for w in words if w in low) + 2 * len(
                numbers & set(re.findall(r"\d+(?:\.\d+)?", fact))
            )
            if score > best_score:
                best, best_score = (fact, panel), score
    if best is None:
        first = next(iter(panels.values()), None)
        return _as_sentence(first.describe) if first is not None and first.describe else None
    fact, panel = best
    label = panel.spec.get("error_label") or panel.spec.get("band_label")
    if label and "\N{EN DASH}" in fact and str(label) not in fact:
        fact = f"{fact} ({label})"
    return _as_sentence(fact)


def _as_sentence(text: str) -> str:
    text = " ".join(str(text).split())
    if re.match(r"[a-z]+\b", text):
        text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


#: Target display width (CSS px) when rendering for a narrow IDE sidebar (Cursor / VS Code).
NARROW_DISPLAY_WIDTH_PX = 450
#: Target display width (CSS px) when rendering a presentation / blog-hero slide.
SLIDE_DISPLAY_WIDTH_PX = 1280
#: Visual/legibility defect rules propagated from ``mint.check`` on wrapped Matplotlib figures.
_BYO_DEFECT_RULES: frozenset[str] = frozenset({"text_too_small", "text_clipped"})


def _blocks_ship(issue: Mapping[str, Any]) -> bool:
    """The one rule ``ship`` applies: an error, or a visual/legibility defect, blocks it."""
    rule = issue.get("rule")
    return (
        issue.get("severity") == "error"
        or rule in _VISUAL_DEFECT_RULES
        or rule in _BYO_DEFECT_RULES
    )


class Explanation:
    """A rendered message-first figure plus what an agent needs to hand it over."""

    def __init__(
        self,
        *,
        fig: Figure,
        spec: JournalSpec,
        theme: Theme = MINTFIG_THEME,
        palette: str | None = None,
        accent: str | None = None,
        takeaway: str,
        kicker: str | None = None,
        subtitle: str | None,
        source: str | None,
        note: str | None,
        panels: dict[str, Panel],
        axes: dict[str, Axes],
        layout: list[list[str]],
        width: str | float,
        issues: list[dict[str, Any]],
        colors: dict[str, str] | None = None,
        color_names: bool = True,
        density: str = "regular",
        strict: bool = True,
        adjustments: Sequence[str] = (),
        advisories: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.fig = fig
        self.colors = colors
        self.color_names = color_names
        self.density = density
        #: Colour slot of every named entity in the figure ({"no retrieval": "red"}); pass
        #: it as ``colors=`` to the next figure to keep the same colours.
        self.entity_colors: dict[str, str] = {}
        self.spec = spec
        self.theme = theme
        self.palette = palette
        self.accent = accent
        self.takeaway = takeaway
        self.kicker = kicker
        self.subtitle = subtitle
        self.source = source
        self.note = note
        self.panels = panels
        self.axes = axes
        self.layout = layout
        self.width = width
        self.issues = issues
        self.strict = strict
        self.adjustments = list(adjustments)
        self.advisories = list(advisories)
        self.saved_path: Path | None = None
        self.saved_px: tuple[int, int] | None = None
        #: Last image (.png/.svg) and .html written, for ``summary()["deliver"]``.
        self._delivered: dict[str, Path] = {}

    @property
    def display_width_px(self) -> int:
        w = self.width.strip().lower() if isinstance(self.width, str) else ""
        if w == "slide":
            return SLIDE_DISPLAY_WIDTH_PX
        if w == "narrow":
            return NARROW_DISPLAY_WIDTH_PX
        return DISPLAY_WIDTH_PX

    def __getitem__(self, key: str) -> Axes:
        return self.axes[key]

    @property
    def width_mm(self) -> float:
        return float(self.fig.get_figwidth()) * 25.4

    @property
    def height_mm(self) -> float:
        return float(self.fig.get_figheight()) * 25.4

    @property
    def ok(self) -> bool:
        return not any(issue["severity"] == "error" for issue in self.issues)

    @property
    def ship(self) -> bool:
        """True when the figure has no errors and no visual/legibility defects.

        Advisory polish warnings (e.g. ``many_items``, ``too_tall``,
        ``fit_on_weak_relationship``) do not block ``ship``.
        """
        return not any(_blocks_ship(issue) for issue in self.issues)

    @property
    def min_text_px(self) -> float:
        """Smallest text height in pixels when the figure is shown at ``display_width_px``."""
        from matplotlib.text import Text

        sizes = [
            float(t.get_fontsize())
            for t in self.fig.findobj(Text)
            if t.get_visible() and t.get_text().strip()
        ]
        px_per_pt = self.display_width_px / (float(self.fig.get_figwidth()) * 72.0)
        return round(min(sizes, default=0.0) * px_per_pt, 1)

    @property
    def min_script_px(self) -> float | None:
        """Smallest mathtext superscript/subscript height in pixels at display width."""
        from matplotlib.text import Text

        sizes = [
            float(t.get_fontsize()) * _SCRIPT_SHRINK**depth
            for t in self.fig.findobj(Text)
            if t.get_visible() and (depth := _script_depth(t.get_text()))
        ]
        if not sizes:
            return None
        px_per_pt = self.display_width_px / (float(self.fig.get_figwidth()) * 72.0)
        return round(min(sizes) * px_per_pt, 1)

    @property
    def alt_text(self) -> str:
        parts = [self.takeaway.rstrip(".") + "."]
        for key, panel in self.panels.items():
            lead = f"Panel {key}: " if len(self.panels) > 1 else ""
            body = panel.describe
            if panel.title:
                body = f"{panel.title.rstrip('.')}. {body}"
            said = panel.alt_facts if panel.alt_facts is not None else panel.facts[:1]
            if said:
                body += "".join(f". {fact}" for fact in said)
            parts.append(f"{lead}{body}.")
        if self.source:
            parts.append(f"Source: {self.source.rstrip('.')}.")
        return " ".join(parts)

    def to_spec(self) -> dict[str, Any]:
        """JSON-serialisable spec that ``mintfig explain`` renders back to the same figure."""
        out: dict[str, Any] = {"takeaway": self.takeaway}
        for key in ("kicker", "subtitle", "source", "note"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.theme.name != "mintfig":
            out["style"] = self.theme.name
        if self.palette:
            out["palette"] = self.palette
        if self.accent:
            out["accent"] = self.accent
        if self.spec.name != "screen":
            out["target"] = self.spec.name
        if self.width != "chat":
            out["width"] = self.width
        if self.colors:
            out["colors"] = dict(self.colors)
        if not self.color_names:
            out["color_names"] = False
        if self.density != "regular":
            out["density"] = self.density
        out["layout"] = self.layout
        out["panels"] = [panel.to_spec() for panel in self.panels.values()]
        return out

    def summary(self) -> Summary:
        """What to check before showing the figure: facts to verify the claim, and issues to fix."""
        from ..epistemic import build_narrative

        out: dict[str, Any] = {
            "schema_version": "0.2",
            "ok": self.ok,
            "ship": self.ship,
            "style": self.theme.name,
            "palette": self.palette or "default",
            "path": str(self.saved_path) if self.saved_path else None,
            "size_px": list(self.saved_px) if self.saved_px else None,
            "size_mm": [round(self.width_mm, 1), round(self.height_mm, 1)],
            "display": {
                "width_px": self.display_width_px,
                "height_px": round(
                    self.display_width_px
                    * float(self.fig.get_figheight())
                    / float(self.fig.get_figwidth())
                ),
                "min_text_px": self.min_text_px,
                "min_script_px": self.min_script_px,
            },
            "takeaway": self.takeaway,
            "panels": [
                {"key": key, "kind": p.kind, "title": p.title, "facts": p.facts}
                for key, p in self.panels.items()
            ],
            "narrative": build_narrative(
                self.takeaway,
                self.panels,
                subtitle=self.subtitle,
                source=self.source,
            ),
            "alt_text": self.alt_text,
            "colors": dict(self.entity_colors),
            # Each issue says whether it alone keeps ``ship`` false (the same rule).
            "issues": [{**issue, "blocks_ship": _blocks_ship(issue)} for issue in self.issues],
            "rendered": self.saved_path is not None,
            "deliver": self._deliver(),
        }
        inferred = {k: p.inferred_emphasis for k, p in self.panels.items() if p.inferred_emphasis}
        if inferred:
            # Emphasis read from the takeaway, not passed: say so, and how to change it.
            out["emphasis_inferred"] = {
                key: {
                    **found,
                    "fix_hint": "Pass highlight= (and baseline=) on the panel to choose the "
                    "emphasis yourself; highlight=[] draws every item alike.",
                }
                for key, found in inferred.items()
            }
        if not self.strict:
            out["strict"] = False
            out["adjustments"] = list(self.adjustments)
        if not self.strict or self.advisories:
            out["advisories"] = [{**issue, "blocks_ship": False} for issue in self.advisories]
        return Summary(out)

    def _deliver(self) -> dict[str, Any]:
        """How to put the figure in front of the reader, per surface."""
        delivered = dict(self._delivered)
        if self.saved_path is not None:  # also set directly by the CLI's .html path
            kind = _delivery_kind(self.saved_path)
            if kind and kind not in delivered:
                delivered[kind] = self.saved_path
        image = delivered.get("image")
        markdown = None
        if image is not None:
            alt = self.takeaway.replace("\\", "\\\\").replace("]", "\\]")
            markdown = f"![{alt}]({_markdown_target(_reader_path(image))})"
        html = delivered.get("html")
        return {
            "markdown": markdown,
            "caption": _caption(self.takeaway, self.panels),
            "text": self.to_text(),
            "html": _reader_path(html) if html is not None else None,
        }

    def to_text(
        self,
        width: int | str = 72,
        ascii_only: bool = False,
        *,
        color: bool | None = None,
        mode: str | None = None,
        high_res: bool = False,
    ) -> str:
        """Render a terminal/text view of this figure.

        Defaults (``width=72, color=False, high_res=False``) emit plain, escape-free
        text safe for Markdown code blocks. Pass ``mode="matrix"`` for high-resolution
        2×4 Unicode dot-matrix charts with 24-bit ANSI colors (respecting ``NO_COLOR``),
        ``mode="ascii"`` for pure ASCII, or ``width="auto"`` to match the active terminal.
        """
        import os
        import shutil

        from ..terminal import render_terminal

        if isinstance(width, str) and width.strip().lower() == "auto":
            cols = shutil.get_terminal_size((80, 24)).columns
            resolved_width = max(56, min(132, int(cols)))
        else:
            resolved_width = int(width)

        use_ascii = bool(ascii_only)
        use_high_res = bool(high_res)
        use_color: bool

        if mode is not None:
            mode_norm = mode.strip().lower()
            if mode_norm not in {"matrix", "unicode", "ascii"}:
                raise ValueError(
                    f"Unknown text mode {mode!r}. Choose one of: 'matrix', 'unicode', 'ascii'."
                )
            if mode_norm == "matrix":
                use_high_res = True
                use_ascii = False
                if color is None:
                    use_color = not bool(os.environ.get("NO_COLOR"))
                else:
                    use_color = bool(color)
            elif mode_norm == "ascii":
                use_ascii = True
                use_high_res = False
                use_color = bool(color) if color is not None else False
            else:
                use_high_res = bool(high_res) and not use_ascii
                use_color = bool(color) if color is not None else False
        else:
            use_high_res = bool(high_res) and not use_ascii
            use_color = bool(color) if color is not None else False

        return render_terminal(
            self,
            width=resolved_width,
            color=use_color,
            ascii_only=use_ascii,
            high_res=use_high_res,
        )

    def show(
        self,
        *,
        mode: str = "auto",
        width: int | str | None = None,
        color: bool | None = None,
        high_res: bool | None = None,
    ) -> None:
        """Show the figure where it runs: rich display in a notebook, an inline PNG in a
        terminal with an image protocol (Kitty, iTerm2, WezTerm, Ghostty), 2×4 dot-matrix ANSI
        (``mode="matrix"``), or ``to_text()``."""
        import os
        import shutil
        import sys

        from ..terminal import detect_graphics_protocol, in_notebook, show_in_terminal

        if mode == "auto" and in_notebook():
            from IPython.display import display

            display(self)
            return

        if width is None:
            resolved_width = 78 if mode != "auto" else 72
        elif isinstance(width, str) and width.strip().lower() == "auto":
            cols = shutil.get_terminal_size((80, 24)).columns
            resolved_width = max(56, min(132, int(cols)))
        else:
            resolved_width = int(width)

        if mode == "auto":
            protocol = detect_graphics_protocol()
            if protocol in {"kitty", "iterm2"} and sys.stdout.isatty():
                print(show_in_terminal(self, mode=protocol))
                return
            if color is None and high_res is None and width is None:
                print(self.to_text())
                return
            use_color = (
                bool(color)
                if color is not None
                else (sys.stdout.isatty() and not bool(os.environ.get("NO_COLOR")))
            )
            print(
                show_in_terminal(
                    self,
                    mode="auto",
                    width=resolved_width,
                    color=use_color,
                    high_res=high_res,
                )
            )
            return

        if color is None:
            use_color = False if mode == "ascii" else not bool(os.environ.get("NO_COLOR"))
        else:
            use_color = bool(color)

        print(
            show_in_terminal(
                self,
                mode=mode,
                width=resolved_width,
                color=use_color,
                high_res=high_res,
            )
        )

    def save(
        self,
        path: str | Path,
        *,
        scale: float = 2.0,
        write_spec: bool = False,
        embed: bool = True,
        compact: bool = False,
        log: bool = True,
    ) -> Summary:
        """Write the figure (PNG, SVG, PDF or HTML by suffix) and return :meth:`summary`.

        PNGs for the screen target are ``DISPLAY_WIDTH_PX * scale`` pixels wide
        (1400 px by default: crisp on high-density displays at chat width).
        ``write_spec=True`` also writes ``<name>.json``, the reproducible spec.
        A PNG carries its own spec, takeaway and alt text as text chunks
        (``mintfig:spec``, ``mintfig:takeaway``, ``mintfig:alt_text``) so
        :func:`load` can rebuild it later; ``embed=False`` leaves them out.
        For ``.html`` output, ``compact=True`` writes a single minified SVG with a
        transparent flush background and live host theme sync for inline chat embeds.
        When an opt-in ``.mintfig/`` lab notebook exists in the project (created via
        ``mintfig log --init``), ``log=True`` quietly appends this figure to it;
        pass ``log=False`` (or set ``MINTFIG_NO_LOG=1``) to skip.
        The figure is written even when ``ok`` is false (``rendered`` says so).
        """
        from ..export import save_figure

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in {".html", ".htm"}:
            out.write_text(self.to_html(interactive=True, compact=compact), encoding="utf-8")
            self.saved_path = out.resolve()
            self.saved_px = None
            self._delivered["html"] = self.saved_path
            if write_spec:
                out.with_suffix(".json").write_text(
                    json.dumps(self.to_spec(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            summ = self.summary()
            if log:
                self._maybe_log_notebook(out, summ)
                self._maybe_record_memory(out, summ, write_spec=write_spec)
            return summ
        if self.spec.name == "screen":
            dpi = round(self.display_width_px * float(scale) / float(self.fig.get_figwidth()))
        else:
            dpi = int(self.spec.dpi_combo)
        with self.theme.rc_context(self.spec), _GlyphCapture() as glyph_log:
            save_figure(self.fig, out, journal=self.spec, dpi=dpi)
        late = glyph_log.missing()
        if late and not any(i["rule"] == "glyph_missing" for i in self.issues):
            self.issues.append(_glyph_issue(late))
        self.saved_path = out.resolve()
        if _delivery_kind(out) == "image":
            self._delivered["image"] = self.saved_path
        if out.suffix.lower() == ".png":
            self.saved_px = (
                round(self.fig.get_figwidth() * dpi),
                round(self.fig.get_figheight() * dpi),
            )
            if embed:
                _embed_png_text(
                    out,
                    {
                        "mintfig:spec": json.dumps(self.to_spec(), ensure_ascii=False),
                        "mintfig:takeaway": self.takeaway,
                        "mintfig:alt_text": self.alt_text,
                    },
                )
        else:
            self.saved_px = None
        if write_spec:
            out.with_suffix(".json").write_text(
                json.dumps(self.to_spec(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        summ = self.summary()
        if log:
            self._maybe_log_notebook(out, summ)
            self._maybe_record_memory(out, summ, write_spec=write_spec)
        return summ

    def _maybe_log_notebook(self, saved: Path, summ: Summary) -> None:
        import contextlib

        with contextlib.suppress(Exception):
            from ..notebook import log_explanation

            log_explanation(self, saved, summary=summ)

    def _maybe_record_memory(self, saved: Path, summ: Summary, *, write_spec: bool = False) -> None:
        import contextlib

        with contextlib.suppress(Exception):
            from ..memory import record_explanation

            record_explanation(self, saved, summary=summ, write_spec=write_spec)

    def preflight(self) -> Any:
        """Run mintfig's full preflight on the figure under the target's style."""
        from ..preflight import preflight_figure

        with self.theme.rc_context(self.spec), _GlyphCapture():
            return preflight_figure(self.fig, self.spec)

    def bundle(self, out_dir: str | Path, **kwargs: Any) -> Any:
        """Export the full manuscript bundle (PDF, SVG, proof sheet, sidecar) for this figure."""
        from ..bundle import bundle_figure

        kwargs.setdefault("takeaway", self.takeaway)
        kwargs.setdefault("takeaway_subtitle", self.subtitle)
        kwargs.setdefault(
            "panel_notes", {k: p.title for k, p in self.panels.items() if p.title} or None
        )
        kwargs.setdefault("caption", self.alt_text)
        with self.theme.rc_context(self.spec):
            return bundle_figure(self.fig, out_dir, journal=self.spec, **kwargs)

    def save_pr_card(
        self,
        out_dir: str | Path,
        *,
        name: str = "figure",
        repo_prefix: str | None = None,
        light_style: str | None = None,
        dark_style: str = "dark",
        include_facts: bool = True,
        include_reproduce: bool = True,
        sep: str = ".",
    ) -> dict[str, Any]:
        """Render light + dark PNGs and ready-to-paste GitHub PR Markdown into ``out_dir``."""
        from ..pr_card import save_pr_card as _save_pr_card

        return _save_pr_card(
            self,
            out_dir,
            name=name,
            repo_prefix=repo_prefix,
            light_style=light_style,
            dark_style=dark_style,
            include_facts=include_facts,
            include_reproduce=include_reproduce,
            sep=sep,
        )

    def to_poster(
        self,
        *,
        aspect: str | tuple[float, float] = "square",
        points: str | Sequence[Any] | None = None,
        kicker: str | None = None,
        subtitle: str | None = None,
        author: str | None = None,
        tagline: str | None = None,
        style: str | Theme | None = None,
        palette: str | ExplainPalette | None = None,
        accent: str | None = None,
        color_names: bool = False,
    ) -> Any:
        """Frame this figure as a Swiss editorial :class:`~mintfig.PosterCard`."""
        from ..poster import poster as _build_poster

        resolved_style: str | Theme
        if style is not None:
            resolved_style = style
        elif self.theme.name == "mintfig":
            resolved_style = "swiss"
        else:
            resolved_style = self.theme

        return _build_poster(
            self.takeaway,
            *[p.to_spec() for p in self.panels.values()],
            kicker=kicker if kicker is not None else self.kicker,
            subtitle=subtitle if subtitle is not None else self.subtitle,
            points=points,
            author=author if author is not None else self.source,
            tagline=tagline if tagline is not None else self.note,
            aspect=aspect,
            layout=self.layout,
            style=resolved_style,
            palette=palette if palette is not None else self.palette,
            accent=accent if accent is not None else self.accent,
            colors=self.colors or self.entity_colors or None,
            color_names=color_names,
        )

    def save_poster(
        self,
        path: str | Path,
        *,
        aspect: str | tuple[float, float] = "square",
        points: str | Sequence[Any] | None = None,
        kicker: str | None = None,
        subtitle: str | None = None,
        author: str | None = None,
        tagline: str | None = None,
        style: str | Theme | None = None,
        palette: str | ExplainPalette | None = None,
        accent: str | None = None,
        color_names: bool = False,
        scale: float = 2.0,
        embed: bool = True,
        write_spec: bool = False,
        compact: bool = False,
    ) -> dict[str, Any]:
        """Render and save this figure as a Swiss editorial poster card (PNG, SVG, PDF, or HTML)."""
        import matplotlib.pyplot as plt

        card = self.to_poster(
            aspect=aspect,
            points=points,
            kicker=kicker,
            subtitle=subtitle,
            author=author,
            tagline=tagline,
            style=style,
            palette=palette,
            accent=accent,
            color_names=color_names,
        )
        try:
            return card.save(
                path,
                scale=scale,
                embed=embed,
                write_spec=write_spec,
                compact=compact,
            )
        finally:
            plt.close(card.fig)

    def to_html(self, interactive: bool = True, *, compact: bool = False) -> str:
        """Render a self-contained interactive HTML document for this figure.

        Pass ``compact=True`` for a lean single-layout minified SVG with transparent
        flush background and live host theme sync (``themechange`` / ``.light`` / ``.dark``).
        """
        from ..interactive import render_html

        return render_html(self, interactive=interactive, compact=compact)

    def to_terminal(
        self,
        width: int | str = 78,
        color: bool = True,
        ascii_only: bool = False,
        *,
        high_res: bool = False,
    ) -> str:
        """Render a terminal-friendly Unicode, Braille, or ASCII view of this figure."""
        import shutil

        from ..terminal import render_terminal

        if isinstance(width, str) and width.strip().lower() == "auto":
            cols = shutil.get_terminal_size((80, 24)).columns
            resolved_width = max(56, min(132, int(cols)))
        else:
            resolved_width = int(width)
        return render_terminal(
            self,
            width=resolved_width,
            color=color,
            ascii_only=ascii_only,
            high_res=high_res,
        )

    def _repr_html_(self) -> str:
        """Rich interactive HTML fragment for Jupyter and notebook outputs."""
        from ..interactive import render_html_fragment

        return render_html_fragment(self)

    def _repr_png_(self) -> bytes:
        import io

        buffer = io.BytesIO()
        with self.theme.rc_context(self.spec), _GlyphCapture():
            self.fig.savefig(buffer, format="png", dpi=160)
        return buffer.getvalue()


#: Preflight checks phrase their hints for the publication path (Plate, rcParams).
#: On an explain figure the agent can only change explain arguments, so say those.
_EXPLAIN_PREFLIGHT_HINTS: dict[str, str] = {
    "font_sizes": "Text sizes are fixed by mint.explain; this comes from a custom() panel: set "
    "fontsize >= 7 in its draw function, or use a built-in form.",
    "font_family": "Fonts come from style=; use the default style='mintfig', or set the "
    "fontfamily inside a custom() panel to a sans-serif font.",
    "text_overlaps": "Two labels in this panel touch. Shorten the item names, end labels or "
    "event text (end_values=False drops the numbers at line ends); show fewer items or "
    'series; give the panel a full-width row with layout=[["a"], ["b", "c"]]; or drop a panel '
    "and move it to a second figure.",
    "canvas_clipping": "Text runs off the image edge. Shorten the longest name or label (or "
    'end_values=False on a trend); give the panel a full-width row with layout=[["a"], ["b"]]; '
    "or drop a panel so the rest get more width.",
    "hairline_strokes": "This comes from a custom() panel: draw lines at linewidth >= 0.5.",
    "colormaps": "Use matrix() for a heat table, or a perceptual colormap such as 'viridis' "
    "inside custom().",
    "layout_collapse": "Give the panel more room: a full-width row via layout=, fewer panels, "
    "or shorter names.",
    "color_separation": "Name fewer series in highlight= (others turn grey), or pass facet=True.",
    "clarity_metadata": "Name what is measured with label= and unit= (and x_label= on trend), "
    'e.g. label="p99 latency", unit="ms".',
    "bar_baseline_nonzero": "Bars must start at zero: use compare() (zero=True), or zero=False "
    "for a dot plot.",
    "chartjunk_hints": "Built-in forms label the data directly; remove legends, frames and 3-D "
    "effects from custom() panels.",
    "text_on_data": "Shorten labels, name fewer items in highlight=, or give the panel a "
    'full-width row with layout=[["a"], ["b"]].',
    "vector_fonts": "Save as .png for chat; for print use target= with a journal name.",
    "file_size": "Save as .png for chat; reduce points in custom() panels.",
}


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if not data.startswith(_PNG_SIGNATURE):
        raise ExplainError(
            "The file is not a PNG.",
            fix_hint="Pass a PNG written by Explanation.save(), or a .json spec.",
        )
    chunks: list[tuple[bytes, bytes]] = []
    pos = len(_PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        chunks.append((kind, data[pos + 8 : pos + 8 + length]))
        pos += 12 + length
        if kind == b"IEND":
            break
    return chunks


def _embed_png_text(path: Path, entries: Mapping[str, str]) -> None:
    """Insert uncompressed iTXt chunks before IEND; image data (IDAT) is left byte-identical."""
    data = path.read_bytes()
    end = data.rfind(b"IEND") - 4
    if end < len(_PNG_SIGNATURE):
        return
    extra = b""
    for key, text in entries.items():
        body = key.encode("latin-1") + b"\x00\x00\x00" + b"\x00" + b"\x00" + text.encode("utf-8")
        chunk_type = b"iTXt"
        crc = zlib.crc32(chunk_type + body) & 0xFFFFFFFF
        extra += len(body).to_bytes(4, "big") + chunk_type + body + crc.to_bytes(4, "big")
    path.write_bytes(data[:end] + extra + data[end:])


def read_png_text(path: str | Path) -> dict[str, str]:
    """The ``mintfig:*`` text chunks of a PNG written by :meth:`Explanation.save`."""
    out: dict[str, str] = {}
    for kind, body in _png_chunks(Path(path).read_bytes()):
        if kind == b"iTXt":
            key, _, rest = body.partition(b"\x00")
            # compression flag, method, then language tag and translated keyword (NUL-ended)
            flag = rest[0:1]
            rest = rest[2:]
            _lang, _, rest = rest.partition(b"\x00")
            _tkey, _, text = rest.partition(b"\x00")
            if flag == b"\x01":
                text = zlib.decompress(text)
            out[key.decode("latin-1")] = text.decode("utf-8")
        elif kind == b"tEXt":
            key, _, text = body.partition(b"\x00")
            out[key.decode("latin-1")] = text.decode("latin-1")
    return {k: v for k, v in out.items() if k.startswith("mintfig:")}


def load(
    path: str | Path | Mapping[str, Any],
    *,
    out: str | Path | None = None,
    strict: bool = True,
    strict_claims: bool | None = None,
) -> Explanation:
    """Rebuild an :class:`Explanation` from a mintfig PNG, a ``.json`` spec file, or a spec dict.

    ``out=`` saves the rebuilt figure; ``strict=False`` auto-adjusts soft limits.
    """
    if isinstance(path, Mapping):
        return explain_from_spec(path, out=out, strict=strict, strict_claims=strict_claims)
    source = Path(path)
    if not source.exists():
        raise ExplainError(
            f"{source} does not exist.",
            fix_hint="Pass the path of a PNG written by Explanation.save() or a .json spec.",
        )
    if source.suffix.lower() == ".json":
        try:
            spec = json.loads(source.read_text("utf-8"))
        except json.JSONDecodeError as exc:
            raise ExplainError(
                f"{source} is not valid JSON ({exc}).",
                fix_hint="Fix the JSON, or pass the PNG the figure was saved as.",
            ) from exc
        return explain_from_spec(spec, out=out, strict=strict, strict_claims=strict_claims)
    text = read_png_text(source)
    if "mintfig:spec" not in text:
        raise ExplainError(
            f"{source.name} carries no mintfig spec.",
            fix_hint="Only PNGs written by Explanation.save() (embed=True, the default) carry "
            "their spec; otherwise load the .json written with save(..., write_spec=True).",
        )
    return explain_from_spec(json.loads(text["mintfig:spec"]), out=out, strict=strict, strict_claims=strict_claims)


_LATEX_DOLLAR = re.compile(r"\$[^$\n]*(?:\\[A-Za-z]+|[\^_])[^$\n]*\$")


def _latex_issues(
    texts: Sequence[str | None], panel_map: Mapping[str, Panel]
) -> list[dict[str, Any]]:
    """Warn when caller text contains Matplotlib-style $...$ LaTeX markup."""
    hits: list[str] = []
    for text in texts:
        if isinstance(text, str):
            hits.extend(_LATEX_DOLLAR.findall(text))
    for panel in panel_map.values():
        for val in (
            panel.title,
            panel.label,
            panel.unit,
            panel.spec.get("x_label"),
            panel.spec.get("y_label"),
        ):
            if isinstance(val, str):
                hits.extend(_LATEX_DOLLAR.findall(val))
    if not hits:
        return []
    shown = ", ".join(repr(h) for h in list(dict.fromkeys(hits))[:3])
    return [
        _issue(
            "latex_markup",
            "warning",
            f"Literal LaTeX math ({shown}) is drawn as plain characters in mint.explain.",
            "Write Unicode directly (e.g. R², µm, ×10⁻³, °C, χ²); $...$ is not parsed as math.",
        )
    ]


def _takeaway_issues(takeaway: str) -> list[dict[str, Any]]:
    words = takeaway.split()
    if len(words) < 4 or (_TOPIC_TITLE.search(takeaway) and not _HAS_DIGIT.search(takeaway)):
        return [
            _issue(
                "takeaway_is_a_topic",
                "warning",
                f"The takeaway {takeaway!r} reads like a topic, not a conclusion.",
                'State what the reader should conclude, with the number: "Checkout p99 tripled '
                'after the v2.3 deploy", not "Latency by service".',
            )
        ]
    return []


#: ``explain(density=)`` values.
_DENSITIES = ("regular", "compact")
#: A figure taller than this (px at display width) should show at least
#: :data:`_LOW_DENSITY_VALUES` values, or be a sentence or a table.
_LOW_DENSITY_PX = 320
_LOW_DENSITY_VALUES = 8


def _count_numbers(obj: Any) -> int:
    """Finite numbers in a (nested) list or mapping from a panel spec."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return 0
    if isinstance(obj, Mapping):
        return sum(_count_numbers(v) for v in obj.values())
    if isinstance(obj, Sequence):
        return sum(_count_numbers(v) for v in obj)
    try:
        return 1 if math.isfinite(float(obj)) else 0
    except (TypeError, ValueError):
        return 0


def _plotted_values(panel: Panel) -> int | None:
    """How many values a panel plots (None: unknown, e.g. a custom panel).

    Each observation of a distribution and each point of a line counts on its own."""
    spec, kind = panel.spec, panel.kind
    if kind == "compare":  # an interval draws its two bounds as well
        bounds = [spec.get("error"), spec.get("inner_error")]
        values = _count_numbers(spec.get("values"))
        return values + sum(2 * values for b in bounds if b is not None)
    if kind == "share":
        return _count_numbers(spec.get("parts"))
    if kind == "trend":  # a band draws a low and a high bound at each banded point
        series = spec.get("series") if isinstance(spec.get("series"), Mapping) else {}
        band = spec.get("band")
        banded = (list(band) if isinstance(band, Mapping) else list(series)) if band else []
        bounds = 2 * sum(_count_numbers(series.get(nm)) for nm in banded)
        return _count_numbers(series) + _count_numbers(spec.get("points")) + bounds
    if kind == "change":
        return _count_numbers(spec.get("before")) + _count_numbers(spec.get("after"))
    if kind in {"distribution", "histogram"}:
        return _count_numbers(spec.get("groups", spec.get("values")))
    if kind == "relate":
        return _count_numbers(spec.get("y"))
    if kind == "matrix":
        return _count_numbers(spec.get("values"))
    if kind == "table":
        return _count_numbers(spec.get("rows"))
    if kind == "waterfall":  # each step shows its delta and the level it reaches
        steps = _count_numbers(spec.get("steps"))
        return 2 * steps + (spec.get("start") is not None) + (spec.get("show_total") is not False)
    if kind in {"timeline", "flow"}:  # a span has a start and an end; a stage one count
        items = spec.get("spans" if kind == "timeline" else "stages")
        per = 2 if kind == "timeline" else 1
        return per * len(items) if isinstance(items, Sequence) else None
    if kind == "forest":  # each item has estimate + lower/upper bounds
        n_data = _count_numbers(spec.get("data"))
        return 3 * n_data + (3 if spec.get("pooled") is not None else 0)
    return None


#: Rules that suggest a different form, or note a takeaway number the audit could not
#: check, rather than flag a defect. They go to ``summary["advisories"]``, never
#: ``issues``, so they block neither ``ok`` nor a no-warnings check.
_ADVISORY_RULES: frozenset[str] = frozenset({"low_density", "claim_number_unverified"})


def _low_density_issue(result: Explanation) -> dict[str, Any] | None:
    """``low_density``: a tall figure that plots fewer values than a sentence could hold."""
    counts = [_plotted_values(p) for p in result.panels.values()]
    if any(c is None for c in counts):
        return None
    total = sum(c for c in counts if c is not None)
    width = result.display_width_px
    height = width * float(result.fig.get_figheight()) / float(result.fig.get_figwidth())
    if height <= _LOW_DENSITY_PX or total >= _LOW_DENSITY_VALUES:
        return None
    return _issue(
        "low_density",
        "warning",
        f"The figure is {height:.0f} px tall at {width} px wide but plots only {total} "
        f"value{'s' if total != 1 else ''}.",
        'Use density="compact", a mint.table for the exact numbers, or state them in one '
        "sentence instead of a figure.",
    )


#: The rendered axis that carries a panel's ``label`` and ``unit``, by kind (the same
#: convention as the briefing's across-figure ``scales_differ``).
_VALUE_AXIS = {
    "compare": "x",
    "waterfall": "x",
    "distribution": "x",
    "forest": "x",
    "trend": "y",
    "change": "y",
    "relate": "y",
}


def _value_range(
    result: Explanation, key: str, panel: Panel
) -> tuple[float, float, str, bool] | None:
    """``(low, high, scale, drawn)`` of one panel's rendered value axis, or None;
    ``drawn`` is False when the axis is hidden (labelled bars)."""
    axis = _VALUE_AXIS.get(panel.kind)
    ax = result.axes.get(key)
    if axis is None or ax is None:
        return None
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    scale = ax.get_xscale() if axis == "x" else ax.get_yscale()
    drawn = (ax.xaxis if axis == "x" else ax.yaxis).get_visible()
    lo, hi = sorted((float(lo), float(hi)))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return lo, hi, scale, drawn


def _scales_differ_issues(result: Explanation) -> list[dict[str, Any]]:
    """``scales_differ``: two panels of one figure plot the same ``label`` and unit on
    value axes with different ranges, or one log and one linear. Advice only.

    A panel whose value axis is hidden (labelled bars) has no range to read: it is
    compared only with a panel of its own kind, whose marks it is measured against."""
    seen: list[tuple[str, Panel, tuple[str, str], tuple[float, float, str]]] = []
    for key, panel in result.panels.items():
        label = (panel.label or "").strip()
        rng = _value_range(result, key, panel) if label else None
        if rng is not None:
            seen.append((key, panel, (label.casefold(), (panel.unit or "").strip()), rng))
    out: list[dict[str, Any]] = []
    for i, (ka, pa, ida, ra) in enumerate(seen):
        for kb, pb, idb, rb in seen[i + 1 :]:
            if ida != idb or (not (ra[3] and rb[3]) and pa.kind != pb.kind):
                continue
            what = f"{pa.label}" + (f" ({pa.unit})" if pa.unit else "")
            if ra[2] != rb[2]:
                message = (
                    f"Panels {ka} and {kb} both plot {what}, panel {ka} on a {ra[2]} axis "
                    f"({_short(ra[0])}\N{EN DASH}{_short(ra[1])}) and panel {kb} on a {rb[2]} "
                    f"axis ({_short(rb[0])}\N{EN DASH}{_short(rb[1])})."
                )
            else:
                tol = 0.01 * max(ra[1] - ra[0], rb[1] - rb[0])
                if all(math.isclose(x, y, abs_tol=tol) for x, y in zip(ra[:2], rb[:2], strict=True)):
                    continue
                message = (
                    f"Panels {ka} and {kb} both plot {what} but over different ranges: "
                    f"{_short(ra[0])}\N{EN DASH}{_short(ra[1])} in panel {ka}, "
                    f"{_short(rb[0])}\N{EN DASH}{_short(rb[1])} in panel {kb}; readers will "
                    "compare them by eye."
                )
            out.append(
                _issue(
                    "scales_differ",
                    "warning",
                    message,
                    "Put them in one faceted panel (facet=), which shares one scale, or give "
                    "both panels matching limits (the same data extent, zero= and log= on both).",
                    panel=kb,
                )
            )
    return out


def _short(v: float) -> str:
    return f"{float(f'{v:.4g}'):g}"


def _too_tall_issue(
    row_plans: Sequence[Mapping[str, Any]],
    panel_map: Mapping[str, Panel],
    height_mm: float,
    min_mm: float,
    width_mm: float,
    spec: JournalSpec,
) -> dict[str, Any]:
    """The ``too_tall`` warning: the tallest panel, and one concrete way to fit."""
    px = DISPLAY_WIDTH_PX / width_mm
    heights = {
        c["key"]: (plan["head_mm"] + c["plot_mm"], plan["head_mm"] + c["min_mm"])
        for plan in row_plans
        for c in plan["cells"]
    }
    tallest = max(heights, key=lambda k: heights[k][0])
    kind = panel_map[tallest].kind
    over = min_mm - spec.max_height_mm
    message = (
        f"The figure is {height_mm:.0f} mm tall (about {height_mm * px:.0f} px at chat width); "
        f"even with every panel at its minimum readable height it needs {min_mm:.0f} mm, "
        f"more than fits on one screen ({spec.max_height_mm:.0f} mm). The tallest is panel "
        f"{tallest} ({kind}), {heights[tallest][0]:.0f} mm."
    )
    keys = [[c["key"] for c in plan["cells"]] for plan in row_plans]
    layout_now = [list(row) for row in keys]
    options: list[str] = []
    # Two stacked single-panel rows side by side save the shorter one's height.
    pairs = [
        (min(heights[keys[i][0]][1], heights[keys[i + 1][0]][1]), i)
        for i in range(len(keys) - 1)
        if len(keys[i]) == 1 and len(keys[i + 1]) == 1
    ]
    if pairs:
        saved, i = max(pairs)
        if saved >= over:
            merged = [*layout_now[:i], [keys[i][0], keys[i + 1][0]], *layout_now[i + 2 :]]
            options.append(f"put panels {keys[i][0]} and {keys[i + 1][0]} side by side: layout={merged!r}")
    if len(panel_map) > 1:
        options.append(
            f"drop panel {tallest} and state its key numbers in note=, or split the figure "
            "into two, each with its own takeaway (e.g. "
            + ", ".join(k for k in panel_map if k != tallest)
            + f" in one, {tallest} in the other)"
        )
    else:
        options.append(
            "shorten it: fewer items or rows, a shorter takeaway, subtitle and note, or show the "
            "top 10 and say so in the title"
        )
    hint = "; or ".join(options)
    return _issue("too_tall", "warning", message, hint[0].upper() + hint[1:] + ".")


#: ``strict_claims=`` of the :func:`explain` call being built (``None``: the environment).
_STRICT_CLAIMS: contextvars.ContextVar[bool | None] = contextvars.ContextVar("mintfig_strict_claims", default=None)
_SKIP_AUDIT: contextvars.ContextVar[bool] = contextvars.ContextVar("mintfig_skip_audit", default=False)


@_guarded("explain")
def explain(
    takeaway: str,
    *panels: Panel | Mapping[str, Any] | Figure | Axes | SubFigure,
    kicker: str | None = None,
    subtitle: str | None = None,
    source: str | None = None,
    note: str | None = None,
    layout: Sequence[Sequence[str]] | None = None,
    target: str | JournalSpec = "screen",
    width: str | float = "chat",
    style: str | Theme | None = None,
    palette: str | ExplainPalette | None = None,
    accent: str | None = None,
    colors: Mapping[str, str] | None = None,
    color_names: bool = True,
    density: str = "regular",
    strict: bool = True,
    out: str | Path | None = None,
    strict_claims: bool | None = None,
) -> Explanation:
    """Build a message-first figure: one takeaway sentence and the panels that prove it.

    Parameters
    ----------
    takeaway:
        The conclusion, as a sentence, ideally with its number. It becomes the title.
    panels:
        One to six panels from :func:`compare`, :func:`trend`, :func:`change`,
        :func:`distribution`, :func:`relate`, :func:`share`, :func:`matrix` or
        :func:`custom` (or their dict specs). Use several only when the argument
        has steps; panels are keyed ``a``, ``b``, ``c`` in order.
    kicker:
        Optional short editorial eyebrow label rendered in crisp uppercase above
        the takeaway headline (e.g. ``"Performance · Checkout Service"``).
    subtitle:
        Optional context line under the title (scope, period, population).
    source, note:
        Footer lines: where the numbers came from, and any caveat (synthetic,
        estimated, n, what an interval means).
    layout:
        Rows of panel keys, e.g. ``[["a"], ["b", "c"]]``; repeat a key within a
        row to widen it. Defaults: two panels side by side, three as one wide
        row above two, four as a 2x2.
    target, width:
        Spec and width preset. The default (``"screen"``, ``"chat"``) is sized
        for a ~700 px chat column; pass a journal name for print.
    style:
        Visual surface theme: ``"mintfig"`` (default), ``"bold"``, ``"editorial"``, ``"sketch"``,
        or a custom :class:`Theme`. Changes surface aesthetics only, never rules.
    colors:
        Pin a name to a colour slot so it keeps its colour across figures in one
        conversation: ``{"no retrieval": "red"}``. Slots are ``"blue"``, ``"red"``,
        ``"green"`` and ``"amber"``, resolved from the style's validated palette.
        Within one figure a name always has one colour; pinned names are fixed
        entries of that registry.
    color_names:
        Draw entity names in the takeaway and panel titles in their figure colour
        (default); ``False`` keeps the words in ink. A one-colour ``compare``,
        ``distribution``, ``forest`` or ``matrix`` panel given no ``highlight=`` or
        ``baseline=`` takes its emphasis from the takeaway when it names some (not all)
        of the items: those in the accent, a reference after "over"/"vs" (or named
        "baseline"/"control") in ink. ``summary()["emphasis_inferred"]`` says what was
        inferred; pass ``highlight=`` yourself (``highlight=[]`` for none) to override.
    density:
        ``"regular"`` (default) or ``"compact"``: thinner bars, tighter rows and smaller
        gaps at the same type sizes, for a sparse figure in a chat reply.
    out:
        If given, the figure is saved there immediately.
    strict_claims:
        ``True`` makes a takeaway number the data contradicts an error that blocks
        ``ship``; by default it is a warning in ``issues``. ``None`` reads the
        ``MINTFIG_STRICT_CLAIMS`` environment variable.
    """
    if style is None or palette is None:
        from ..themes import resolve_default_palette, resolve_default_style

        if style is None:
            style = resolve_default_style()
        if palette is None:
            palette = resolve_default_palette()

    tok_claims = _STRICT_CLAIMS.set(strict_claims)
    try:
        effective_strict = bool(strict) and _is_strict()
        local_adjustments: list[str] = list(_ADJUSTMENTS.get() or [])
        if not effective_strict:
            tok_s = _STRICT.set(False)
            tok_a = _ADJUSTMENTS.set(local_adjustments)
            try:
                return _explain_impl(
                    takeaway,
                    *panels,
                    kicker=kicker,
                    subtitle=subtitle,
                    source=source,
                    note=note,
                    layout=layout,
                    target=target,
                    width=width,
                    style=style,
                    palette=palette,
                    accent=accent,
                    colors=colors,
                    color_names=color_names,
                    density=density,
                    strict=False,
                    adjustments=local_adjustments,
                    out=out,
                )
            finally:
                _STRICT.reset(tok_s)
                _ADJUSTMENTS.reset(tok_a)
        return _explain_impl(
            takeaway,
            *panels,
            kicker=kicker,
            subtitle=subtitle,
            source=source,
            note=note,
            layout=layout,
            target=target,
            width=width,
            style=style,
            palette=palette,
            accent=accent,
            colors=colors,
            color_names=color_names,
            density=density,
            strict=True,
            adjustments=local_adjustments,
            out=out,
        )
    finally:
        _STRICT_CLAIMS.reset(tok_claims)


def _explain_impl(
    takeaway: str,
    *panels: Panel | Mapping[str, Any] | Figure | Axes | SubFigure,
    kicker: str | None = None,
    subtitle: str | None = None,
    source: str | None = None,
    note: str | None = None,
    layout: Sequence[Sequence[str]] | None = None,
    target: str | JournalSpec = "screen",
    width: str | float = "chat",
    style: str | Theme = "mintfig",
    palette: str | ExplainPalette | None = None,
    accent: str | None = None,
    colors: Mapping[str, str] | None = None,
    color_names: bool = True,
    density: str = "regular",
    strict: bool = True,
    adjustments: list[str] | None = None,
    out: str | Path | None = None,
) -> Explanation:
    adj = adjustments if adjustments is not None else []
    density = density.strip().lower() if isinstance(density, str) else density
    if density not in _DENSITIES:
        if not strict:
            _record_adjustment(f"explain(density={density!r}): fell back to 'regular'")
            density = "regular"
        else:
            raise ExplainError(
                f"explain(density={density!r}) is not a density.",
                fix_hint='Use density="regular" (default) or "compact" (tighter rows and gaps).',
                rule="bad_density",
            )
    color_names = bool(color_names)
    try:
        theme = get_theme(style)
    except (TypeError, ValueError) as exc:
        if not strict:
            theme = MINTFIG_THEME
            _record_adjustment(f"explain(style={style!r}): fell back to 'mintfig'")
        else:
            aliases = ", ".join(sorted(THEME_ALIASES))
            raise ExplainError(
                str(exc),
                fix_hint=f"Use one of: {', '.join(THEMES)} (aliases: {aliases}).",
                rule="unknown_style",
            ) from exc
    try:
        theme, palette_name = apply_palette(theme, palette)
    except (TypeError, ValueError) as exc:
        if not strict:
            palette_name = None
            _record_adjustment(f"explain(palette={palette!r}): fell back to 'default'")
        else:
            raise ExplainError(
                str(exc),
                fix_hint=f"Use one of: {', '.join(EXPLAIN_PALETTES)}.",
                rule="unknown_palette",
            ) from exc
    try:
        theme, accent_hex = apply_accent(theme, accent)
    except ValueError as exc:
        if not strict:
            accent_hex = None
            _record_adjustment(f"explain(accent={accent!r}): ignored invalid accent color")
        else:
            raise ExplainError(
                str(exc),
                fix_hint="Pass a valid hex/CSS color string such as accent='#D97757'.",
                rule="invalid_accent",
            ) from exc

    built: list[Panel] = []
    single_panel = len(panels) == 1
    for item in panels:
        if isinstance(item, Panel):
            built.append(item)
        elif isinstance(item, Mapping):
            built.append(panel_from_spec(item))
        elif isinstance(item, (Figure, Axes, SubFigure)):
            from ..byo import figure_to_panel

            check_claim = takeaway if (single_panel and isinstance(takeaway, str) and takeaway.strip()) else ""
            built.append(
                figure_to_panel(item, width=width, claim=check_claim, strict_claims=_STRICT_CLAIMS.get())
            )
        else:
            raise ExplainError(
                f"explain() panels must come from mint.compare/trend/... or be a Matplotlib Figure/Axes, got {type(item).__name__}.",
                fix_hint="e.g. mint.explain('...', mint.compare({...}), mint.trend(x, {...})) or mint.explain('...', fig).",
            )
    if not built:
        raise ExplainError(
            "explain() needs at least one panel.",
            fix_hint="Add evidence, e.g. mint.compare({'a': 3, 'b': 1}).",
        )
    if len(built) > MAX_PANELS:
        if not strict:
            _record_adjustment(f"explain(): trimmed {len(built)} panels to first {MAX_PANELS}")
            built = built[:MAX_PANELS]
        else:
            raise ExplainError(
                f"explain() got {len(built)} panels; more than {MAX_PANELS} cannot be read in one figure.",
                fix_hint=f"explain() takes at most {MAX_PANELS} panels ({COMFORTABLE_PANELS} read "
                "comfortably): split the argument into two figures, each with its own takeaway, or "
                "fold related panels into one (trend(facet=True), a matrix()).",
                rule="too_many_panels",
            )
    if not isinstance(takeaway, str) or not takeaway.strip():
        if not strict:
            fallback = next(
                (p.title for p in built if p.title),
                next((p.facts[0] for p in built if p.facts), "Summary"),
            )
            takeaway = str(fallback)
            _record_adjustment("explain(): used first panel title/fact as takeaway")
        else:
            raise ExplainError(
                "explain() needs a takeaway sentence as its first argument.",
                fix_hint="Write the one thing the reader should conclude, then choose panels that show it.",
                rule="takeaway_missing",
            )
    takeaway = " ".join(takeaway.split())
    # Emphasis follows the headline: a one-colour panel whose takeaway names some of its
    # items draws those in the accent (and a named reference in ink). Reported in
    # summary()["emphasis_inferred"]; an explicit highlight=/baseline= always wins.
    built = [_with_inferred_emphasis(takeaway, p) for p in built]
    kicker_clean =" ".join(str(kicker).split()) if (kicker is not None and str(kicker).strip()) else None

    pinned = _pinned_colors(colors, theme)
    panel_colors, uniform_color, colour_issues = _colour_registry(built, theme, pinned)
    word_colours = _word_colours(panel_colors, theme) if color_names else {}

    spec = get_spec(target)
    if spec.name == "screen" and isinstance(width, str):
        known_widths = {k.lower() for k in spec.widths_mm}
        if width.strip().lower() not in known_widths:
            raise ExplainError(
                f"explain(width={width!r}) is not a screen width.",
                fix_hint=f'Use width="narrow" ({NARROW_DISPLAY_WIDTH_PX} px sidebar), "chat" '
                f'({DISPLAY_WIDTH_PX} px, default), "slide" ({SLIDE_DISPLAY_WIDTH_PX} px), or a '
                "number of millimetres (140 is the chat width).",
                rule="bad_width",
            )
    keys = [chr(ord("a") + i) for i in range(len(built))]
    panel_map = dict(zip(keys, built, strict=True))
    is_narrow = isinstance(width, str) and width.strip().lower() == "narrow"
    if layout is not None:
        rows = _validate_layout(layout, keys)
    elif is_narrow and len(keys) > 1:
        rows = [[k] for k in keys]
    else:
        rows = _auto_layout(keys)

    issues: list[dict[str, Any]] = list(_takeaway_issues(takeaway))
    issues.extend(_latex_issues((kicker_clean, takeaway, subtitle, source, note), panel_map))
    issues.extend(colour_issues)
    if len(built) > COMFORTABLE_PANELS:
        issues.append(
            _issue(
                "many_panels",
                "warning",
                f"{len(built)} panels is a lot for one glance in a conversation.",
                "Keep the panels the takeaway needs; move the rest to a follow-up figure.",
            )
        )
    if theme.warn_unless_illustrative:
        provenance = " ".join(t for t in (source, note) if t)
        if not _ILLUSTRATIVE_CUE.search(provenance):
            issues.append(
                _issue(
                    "sketch_on_measured_data",
                    "warning",
                    "style='sketch' signals a conceptual sketch, but source/note does not mark "
                    "these numbers as illustrative or synthetic.",
                    "Use style='mintfig', 'editorial', or 'bold' for measured data, or note in "
                    "source=/note= that the values are illustrative or synthetic.",
                )
            )

    with theme.rc_context(spec), _GlyphCapture() as glyph_log:
        sizes = _Sizes.from_spec(spec, theme, density)
        compact = sizes.compact
        if is_narrow and spec.name == "screen":
            # Keep smallest text >= 12 px at 450 px sidebar width while tightening
            # the headline slightly so takeaways wrap cleanly within 92 mm.
            sizes = _Sizes(
                scale=sizes.scale,
                title=min(sizes.title, max(sizes.body + 1.5, round(sizes.title * 0.92, 1))),
                body=sizes.body,
                small=sizes.small,
                foot=max(sizes.foot, 7.0),
                density=density,
            )
        s = sizes.scale
        measure = _Measure(theme)
        width_mm = float(spec.resolve_width_mm(width))
        margin = _MARGIN_MM * s
        # density="compact" tightens the vertical rhythm only: widths (and so wrapping) and
        # type sizes stay as they are.
        margin_y = (2.5 if compact else _MARGIN_MM) * s
        row_gap = (4.0 if compact else _ROW_GAP_MM) * s
        content_mm = width_mm - 2 * margin
        content_pt = content_mm / PT_TO_MM

        def _line_mm(size: float) -> float:
            return size * _LINE * PT_TO_MM

        def _measure_line_mm(line: str) -> float:
            return _line_mm(sizes.small) * (1.22 if "$" in _plain(line, theme) else 1.0)

        title_family = (
            _installed_font_stack(theme.title_family, require_bold=(theme.sketch is None))
            if theme.title_family is not None
            else None
        )
        title_lines = measure.wrap(
            takeaway,
            content_pt,
            sizes.title,
            theme.title_weight,
            family=title_family,
            balance=True,
        )
        if len(title_lines) > MAX_TITLE_LINES:
            # Gently nudge headline font size down by 0.5-1.0 pt (staying within the
            # 11 px display floor and above body size) so borderline 4-line takeaways
            # fit cleanly on 3 lines before raising takeaway_too_long.
            w_key = width.strip().lower() if isinstance(width, str) else ""
            disp_px = (
                SLIDE_DISPLAY_WIDTH_PX
                if w_key == "slide"
                else (NARROW_DISPLAY_WIDTH_PX if w_key == "narrow" else DISPLAY_WIDTH_PX)
            )
            min_title_pt = max(
                sizes.body + 0.5,
                (MIN_TEXT_PX * (width_mm / 25.4 * 72.0) / disp_px) if spec.name == "screen" else 0.0,
            )
            for step_pt in (0.5, 1.0):
                cand_pt = round(sizes.title - step_pt, 2)
                if cand_pt < min_title_pt:
                    continue
                cand_lines = measure.wrap(
                    takeaway,
                    content_pt,
                    cand_pt,
                    theme.title_weight,
                    family=title_family,
                    balance=True,
                )
                if len(cand_lines) <= MAX_TITLE_LINES:
                    sizes = _Sizes(
                        scale=sizes.scale,
                        title=cand_pt,
                        body=sizes.body,
                        small=sizes.small,
                        foot=sizes.foot,
                        density=sizes.density,
                    )
                    title_lines = cand_lines
                    break
        if len(title_lines) > MAX_TITLE_LINES:
            if not strict:
                if len(title_lines) > MAX_TITLE_LINES + 2:
                    ell = theme.ellipsis
                    title_lines = [*title_lines[: MAX_TITLE_LINES + 1], title_lines[MAX_TITLE_LINES + 1] + ell]
                _record_adjustment(
                    f"explain(): wrapped long takeaway onto {len(title_lines)} lines"
                )
            else:
                raise ExplainError(
                    f"The takeaway is {len(takeaway)} characters and wraps to {len(title_lines)} lines.",
                    fix_hint=f"The takeaway may wrap to at most {MAX_TITLE_LINES} lines: cut it to "
                    "one sentence (about 100 characters); move scope and caveats to subtitle= and "
                    "note=.",
                    rule="takeaway_too_long",
                )
        kicker_display = kicker_clean.upper() if kicker_clean else None
        kicker_family = (
            _installed_font_stack(EDITORIAL_MONO_FONTS, require_bold=False)
            if theme.kicker_mono
            else None
        )
        kicker_weight = "normal" if theme.kicker_mono else "bold"
        kicker_lines = (
            measure.wrap(
                kicker_display,
                content_pt,
                sizes.foot,
                kicker_weight,
                family=kicker_family,
            )
            if kicker_display
            else []
        )
        subtitle_lines = measure.wrap(subtitle, content_pt, sizes.body) if subtitle else []
        footer_text = [t for t in (note, f"Source: {source}" if source else None) if t]
        footer_lines = [ln for t in footer_text for ln in measure.wrap(t, content_pt, sizes.foot)]

        flag_h_mm = (theme.top_flag_lw * s * PT_TO_MM) if theme.top_flag else 0.0
        top_rule_pad = (
            (flag_h_mm + 2.2 * s)
            if theme.top_flag
            else (2.2 * s if theme.top_rule else 0.0)
        )
        kicker_mm = (
            len(kicker_lines) * _line_mm(sizes.foot) + (0.6 if compact else 0.9) * s
            if kicker_lines
            else 0.0
        )
        header_mm = (
            top_rule_pad
            + kicker_mm
            + len(title_lines) * _line_mm(sizes.title)
            + len(subtitle_lines) * _line_mm(sizes.body)
        )
        header_gap = (2.5 if compact else 4.0) * s
        footer_rule_pad = 2.0 * s if (theme.footer_rule and footer_lines) else 0.0
        footer_mm = footer_rule_pad + len(footer_lines) * _line_mm(sizes.foot)
        footer_gap = (2.5 if compact else 3.5) * s if footer_lines else 0.0

        multi = len(built) > 1
        paren_tags = getattr(spec, "panel_label_style", "plain") == "paren"
        letter_pt = (
            measure.width_pt("(a)" if paren_tags else "a", sizes.body, "bold") + sizes.body * 0.75
            if multi
            else 0.0
        )

        # Per-row geometry (mm)
        row_plans: list[dict[str, Any]] = []
        for row in rows:
            order = [k for i, k in enumerate(row) if i == 0 or row[i - 1] != k]
            unit_mm = (content_mm - _COL_GAP_MM * s * (len(row) - 1)) / len(row)
            cells: list[dict[str, Any]] = []
            x_mm = margin
            for key in order:
                span = row.count(key)
                cell_w = unit_mm * span + _COL_GAP_MM * s * (span - 1)
                panel = panel_map[key]
                head_lines = (
                    measure.wrap(
                        panel.title,
                        cell_w / PT_TO_MM - letter_pt,
                        sizes.body,
                        "bold",
                        balance=True,
                    )
                    if panel.title
                    else ([""] if multi else [])
                )
                inline_unit_panel = (
                    theme.inline_y_ticks
                    and panel.kind == "trend"
                    and not panel.spec.get("facet")
                    and not panel.spec.get("log")
                    and bool(panel.unit)
                )
                measure_text = (
                    panel.label if inline_unit_panel else _measure_text(panel.label, panel.unit)
                )
                if panel.measure_note:
                    measure_text = (
                        f"{measure_text}; {panel.measure_note}"
                        if measure_text
                        else panel.measure_note
                    )
                measure_lines = (
                    measure.wrap(measure_text, cell_w / PT_TO_MM - letter_pt, sizes.small)
                    if measure_text
                    else []
                )
                head_mm = len(head_lines) * _line_mm(sizes.body) + sum(
                    _measure_line_mm(ln) for ln in measure_lines
                )
                if head_mm:
                    head_mm += (1.2 if compact else 2.2) * s
                cells.append(
                    {
                        "key": key,
                        "x": x_mm,
                        "w": cell_w,
                        "head_lines": head_lines,
                        "measure_lines": measure_lines,
                        "head_mm": head_mm,
                        "plot_mm": panel._height_mm(cell_w / s, measure, sizes, theme) * s,
                    }
                )
                floor = panel._min_height_mm
                cells[-1]["min_mm"] = min(
                    cells[-1]["plot_mm"],
                    floor(cell_w / s, measure, sizes, theme) * s if floor else cells[-1]["plot_mm"],
                )
                x_mm += cell_w + _COL_GAP_MM * s
            if len(rows) > 1 and len(cells) == 1 and panel_map[cells[0]["key"]].stretch:
                # A full-width line or scatter panel in a multi-row figure would set the
                # tallest row of the figure; cap it so three panels stay on one screen.
                cells[0]["plot_mm"] = min(cells[0]["plot_mm"], _FULL_ROW_STRETCH_MM * s)
                cells[0]["min_mm"] = min(cells[0]["min_mm"], cells[0]["plot_mm"])
            row_plans.append(
                {
                    "cells": cells,
                    "head_mm": max(c["head_mm"] for c in cells),
                    "plot_mm": max(c["plot_mm"] for c in cells),
                }
            )

        def _height_at(squeeze: float) -> float:
            """Figure height with every panel ``squeeze`` (0..1) of the way to its minimum."""
            body = sum(
                r["head_mm"]
                + max(c["plot_mm"] - squeeze * (c["plot_mm"] - c["min_mm"]) for c in r["cells"])
                for r in row_plans
            ) + row_gap * (len(row_plans) - 1)
            return margin_y + header_mm + header_gap + body + footer_gap + footer_mm + margin_y

        natural_mm = _height_at(0.0)
        height_mm = natural_mm
        squeeze = 0.0
        limit_mm = spec.max_height_mm
        if natural_mm > limit_mm + 0.5 and _height_at(1.0) <= limit_mm + 0.5:
            # Too tall for one screen at natural size, but it fits with the panels nearer
            # their minimum readable height: compress just enough, not a warning.
            lo, hi = 0.0, 1.0
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if _height_at(mid) <= limit_mm else (mid, hi)
            squeeze = hi
            for plan in row_plans:
                for cell in plan["cells"]:
                    cell["plot_mm"] -= squeeze * (cell["plot_mm"] - cell["min_mm"])
                plan["plot_mm"] = max(c["plot_mm"] for c in plan["cells"])
            height_mm = _height_at(0.0)

        fig = Figure(
            figsize=(mm_to_in(width_mm), mm_to_in(height_mm)),
            dpi=150,
            facecolor=theme.background,
        )
        FigureCanvasAgg(fig)
        fig._mintfig_journal = spec.name  # type: ignore[attr-defined]
        px_per_mm = float(fig.dpi) / 25.4

        def _fx(mm: float) -> float:
            return mm / width_mm

        def _fy(mm_from_top: float) -> float:
            return 1.0 - mm_from_top / height_mm

        cursor = margin_y
        if theme.top_rule or theme.top_flag:
            rule_y = _fy(cursor + flag_h_mm) if theme.top_flag else _fy(cursor + 0.3 * s)
            if theme.top_rule:
                fig.add_artist(
                    Line2D(
                        [_fx(margin), _fx(width_mm - margin)],
                        [rule_y, rule_y],
                        transform=fig.transFigure,
                        color=theme.top_rule_color or theme.ink,
                        linewidth=max(theme.top_rule_lw * s, spec.min_linewidth_pt),
                        solid_capstyle="butt",
                    )
                )
            if theme.top_flag:
                flag_w_mm = min(max(theme.top_flag_width_mm * s, 0.0), content_mm)
                flag_patch = Rectangle(
                    (_fx(margin), rule_y),
                    flag_w_mm / width_mm,
                    flag_h_mm / height_mm,
                    transform=fig.transFigure,
                    facecolor=theme.top_flag_color or theme.top_rule_color or theme.ink,
                    edgecolor="none",
                    clip_on=False,
                    zorder=5,
                )
                flag_patch.set_figure(fig)
                flag_patch._mintfig_top_flag = True  # type: ignore[attr-defined]
                fig.patches.append(flag_patch)
            cursor += top_rule_pad

        if kicker_lines:
            kicker_base_color = theme.top_flag_color or theme.panel_tag_color or theme.muted
            kicker_color = _text_color(
                kicker_base_color,
                background=theme.background,
                ink=theme.ink,
            )
            for line in kicker_lines:
                k_kw: dict[str, Any] = {
                    "ha": "left",
                    "va": "top",
                    "fontsize": sizes.foot,
                    "fontweight": kicker_weight,
                    "color": kicker_color,
                }
                if kicker_family is not None:
                    k_kw["fontfamily"] = kicker_family
                k_art = fig.text(
                    _fx(margin),
                    _fy(cursor),
                    _plain(line, theme),
                    **k_kw,
                )
                k_art._mintfig_kicker = True  # type: ignore[attr-defined]
                cursor += _line_mm(sizes.foot)
            cursor += (0.6 if compact else 0.9) * s

        for line in title_lines:
            title_kw: dict[str, Any] = {
                "ha": "left",
                "va": "top",
                "fontsize": sizes.title,
                "fontweight": theme.title_weight,
                "color": theme.ink,
            }
            if title_family is not None:
                title_kw["fontfamily"] = list(title_family)
            for t_art in _text_line(fig, _fx(margin), _fy(cursor), line, theme, word_colours, **title_kw):
                # mint.check reads the claim from these: every line and run, in order.
                t_art._mintfig_headline = True  # type: ignore[attr-defined]
                if theme.allow_serif_title:
                    t_art._mintfig_allow_serif = True  # type: ignore[attr-defined]
            cursor += _line_mm(sizes.title)
        for line in subtitle_lines:
            fig.text(
                _fx(margin),
                _fy(cursor + 0.3 * s),
                _plain(line, theme),
                ha="left",
                va="top",
                fontsize=sizes.body,
                color=theme.muted,
            )
            cursor += _line_mm(sizes.body)
        cursor += header_gap

        axes: dict[str, Axes] = {}
        finishers: list[tuple[str, Panel, Callable[[], None]]] = []
        tick_axes: list[tuple[Axes, str]] = []
        contexts: list[tuple[str, _Ctx, int]] = []
        for plan in row_plans:
            row_top = cursor
            for cell in plan["cells"]:
                key = cell["key"]
                panel = panel_map[key]
                text_x = cell["x"] + letter_pt * PT_TO_MM
                y_mm = row_top
                if multi:
                    tag = fig.text(
                        _fx(cell["x"]),
                        _fy(y_mm),
                        f"({key})" if paren_tags else key,
                        ha="left",
                        va="top",
                        fontsize=sizes.body,
                        fontweight="bold",
                        color=theme.resolved_panel_tag_color,
                    )
                    tag._mintfig_panel_label = True  # type: ignore[attr-defined]
                for line in cell["head_lines"]:
                    if line:
                        _text_line(
                            fig,
                            _fx(text_x),
                            _fy(y_mm),
                            line,
                            theme,
                            word_colours,
                            ha="left",
                            va="top",
                            fontsize=sizes.body,
                            fontweight="bold",
                            color=theme.ink,
                        )
                    y_mm += _line_mm(sizes.body)
                for line in cell["measure_lines"]:
                    fig.text(
                        _fx(text_x),
                        _fy(y_mm + 0.2 * s),
                        _plain(line, theme),
                        ha="left",
                        va="top",
                        fontsize=sizes.small,
                        color=theme.muted,
                    )
                    y_mm += _measure_line_mm(line)

                plot_top = row_top + plan["head_mm"]
                # Bar-like panels keep their own pitch instead of fattening to
                # match a taller neighbour in the same row.
                plot_mm = (
                    plan["plot_mm"]
                    if panel.stretch
                    else min(plan["plot_mm"], cell["plot_mm"] * _ROW_GROWTH)
                )
                rect = Bbox.from_extents(
                    cell["x"] * px_per_mm,
                    (height_mm - plot_top - plot_mm) * px_per_mm,
                    (cell["x"] + cell["w"]) * px_per_mm,
                    (height_mm - plot_top) * px_per_mm,
                )
                ctx = _Ctx(
                    fig=fig,
                    sizes=sizes,
                    key=key,
                    cell_width_mm=cell["w"] / s,
                    measure=measure,
                    theme=theme,
                    measure_label=_measure_text(panel.label, panel.unit) or "(see measure_unnamed)",
                    colors=panel_colors[keys.index(key)],
                    uniform_color=uniform_color,
                    takeaway=takeaway,
                    spec=spec,
                )
                ax = ctx.tag(fig.add_axes([0.1, 0.1, 0.5, 0.5]))
                _fit_axes(fig, ax, rect)
                try:
                    finish = panel._draw(ctx, ax)
                    frames = panel._frames(ctx, ax, rect) if panel._frames else [(ax, rect)]
                    for frame_ax, frame_rect in frames:
                        _fit_axes(fig, frame_ax, frame_rect)
                        _check_plot_width(fig, panel, frame_ax, frame_rect, s)
                except ExplainError as exc:
                    if (
                        not strict
                        and layout is None
                        and len(built) > 1
                        and rows != [[k] for k in keys]
                        and exc.rule in {"panel_too_small", "matrix_cells_too_small", "table_too_wide"}
                    ):
                        _record_adjustment(
                            "layout: stacked panels into full-width rows so every label fits"
                        )
                        return _explain_impl(
                            takeaway,
                            *built,
                            kicker=kicker_clean,
                            subtitle=subtitle,
                            source=source,
                            note=note,
                            layout=[[k] for k in keys],
                            target=target,
                            width=width,
                            style=style,
                            palette=palette,
                            accent=accent,
                            colors=colors,
                            color_names=color_names,
                            density=density,
                            strict=False,
                            adjustments=adj,
                            out=out,
                        )
                    raise ExplainError(
                        f"Panel {key} ({panel.kind}): {exc.message}",
                        fix_hint=exc.fix_hint,
                        rule=exc.rule,
                    ) from exc
                which = _TICK_AXES.get(panel.kind, "")
                if which:
                    tick_axes.extend((frame_ax, which) for frame_ax, _ in frames)
                if callable(finish):
                    finishers.append((key, panel, finish))
                finishers.extend((key, panel, extra) for extra in ctx.finishers)
                issues.extend({**issue, "panel": key} for issue in (*panel.issues, *ctx.issues))
                contexts.append((key, ctx, len(ctx.issues)))
                has_measure = bool(
                    panel.label
                    or panel.unit
                    or (
                        panel.kind == "timeline"
                        and (panel.spec.get("x_label") or panel.spec.get("unit"))
                    )
                )
                if panel.kind in KINDS and panel.kind != "table" and not has_measure:
                    issues.append(
                        _issue(
                            "measure_unnamed",
                            "warning",
                            f"Panel {key} ({panel.kind}) does not say what is measured.",
                            'Pass label= and unit=, e.g. label="p99 latency", unit="ms".',
                            panel=key,
                        )
                    )
                axes[key] = frames[0][0]
            cursor = row_top + plan["head_mm"] + plan["plot_mm"] + row_gap

        y_mm = height_mm - margin_y - footer_mm
        if theme.footer_rule and footer_lines:
            frule_y = _fy(y_mm + 0.3 * s)
            fig.add_artist(
                Line2D(
                    [_fx(margin), _fx(width_mm - margin)],
                    [frule_y, frule_y],
                    transform=fig.transFigure,
                    color=theme.footer_rule_color or theme.grid,
                    linewidth=max(theme.footer_rule_lw * s, spec.min_linewidth_pt),
                    solid_capstyle="butt",
                )
            )
            y_mm += footer_rule_pad
        for line in footer_lines:
            fig.text(
                _fx(margin),
                _fy(y_mm),
                _plain(line, theme),
                ha="left",
                va="top",
                fontsize=sizes.foot,
                color=theme.muted,
            )
            y_mm += _line_mm(sizes.foot)

        for key, panel, finish in finishers:
            try:
                finish()
            except ExplainError as exc:
                if (
                    not strict
                    and layout is None
                    and len(built) > 1
                    and rows != [[k] for k in keys]
                    and exc.rule in {"panel_too_small", "matrix_cells_too_small", "table_too_wide"}
                ):
                    _record_adjustment(
                        "layout: stacked panels into full-width rows so every label fits"
                    )
                    return _explain_impl(
                        takeaway,
                        *built,
                        kicker=kicker_clean,
                        subtitle=subtitle,
                        source=source,
                        note=note,
                        layout=[[k] for k in keys],
                        target=target,
                        width=width,
                        style=style,
                        palette=palette,
                        accent=accent,
                        colors=colors,
                        color_names=color_names,
                        density=density,
                        strict=False,
                        adjustments=adj,
                        out=out,
                    )
                raise ExplainError(
                    f"Panel {key} ({panel.kind}): {exc.message}",
                    fix_hint=exc.fix_hint,
                    rule=exc.rule,
                ) from exc
        for tick_ax, which in tick_axes:
            _fit_ticks(fig, tick_ax, which)
        # Text draws in the font it was measured with, inside this context or not.
        pin_text_fonts(fig)
        for key, ctx, seen in contexts:  # warnings raised while finishing the layout
            issues.extend({**issue, "panel": key} for issue in ctx.issues[seen:])

        result = Explanation(
            fig=fig,
            spec=spec,
            theme=theme,
            palette=palette_name,
            accent=accent_hex,
            takeaway=takeaway,
            kicker=kicker_clean,
            subtitle=subtitle,
            source=source,
            note=note,
            panels=panel_map,
            axes=axes,
            layout=rows,
            width=width,
            issues=issues,
            colors={k: str(v) for k, v in _pairs(colors)} if colors else None,
            color_names=color_names,
            density=density,
            strict=strict,
            adjustments=adj,
        )
        slot_of = {theme.series_colors[i].upper(): slot for slot, i in COLOR_SLOTS.items()}
        for panel_map_colors in panel_colors:
            for name, col in panel_map_colors.items():
                key = _entity_key(name)
                col_up = col.upper()
                used = set(result.entity_colors.values())
                if col_up in slot_of and key not in result.entity_colors and slot_of[col_up] not in used:
                    result.entity_colors[key] = slot_of[col_up]  # overflow reuse is left out
                elif key in pinned and key not in result.entity_colors and pinned[key].upper() == col_up:
                    result.entity_colors[key] = col_up

        if height_mm > spec.max_height_mm + 0.5:
            issues.append(
                _too_tall_issue(row_plans, panel_map, height_mm, _height_at(1.0), width_mm, spec)
            )
        low = _low_density_issue(result)
        if low is not None:
            issues.append(low)
        issues.extend(_scales_differ_issues(result))
        if spec.name == "screen" and result.min_text_px < MIN_TEXT_PX:
            issues.append(
                _issue(
                    "small_at_chat_size",
                    "warning",
                    f"The smallest text is {result.min_text_px:.1f} px when shown "
                    f"{result.display_width_px} px wide (floor {MIN_TEXT_PX:.0f} px).",
                    'Use width="chat" for a 700 px chat column, width="narrow" for a 450 px IDE sidebar, or width="slide" for a 1280 px presentation/blog hero.',
                )
            )

        missing = _missing_glyphs(fig)
        for ch in glyph_log.missing():
            missing.setdefault(ch, "")
        if missing:
            issues.append(_glyph_issue(missing))

        if not _SKIP_AUDIT.get():
            from matplotlib.text import Text as _MplText

            from ..audit import audit_figure, audit_to_issues
            from ..preflight import preflight_figure

            angled_headers = {
                t.get_text()
                for t in fig.findobj(_MplText)
                if getattr(t, "_mintfig_angled_header", False) and t.get_text()
            }
            report = preflight_figure(fig, spec)
            for check in report.issues:
                if check.rule == "dimensions":
                    continue  # height is reported above as too_tall, in chat terms
                if check.rule == "font_family" and spec.name == "screen" and theme.hand_family:
                    continue  # a notebook theme sets its text in a book serif on purpose
                if check.rule == "text_overlaps" and angled_headers:
                    ov = check.details.get("overlaps") or []
                    mod = check.details.get("moderate_overlaps") or []
                    real_ov = [
                        o
                        for o in (*ov, *mod)
                        if not (o.get("text_a") in angled_headers and o.get("text_b") in angled_headers)
                    ]
                    if not real_ov:
                        continue
                issues.append(
                    {
                        "rule": check.rule,
                        "severity": "error" if check.status == "fail" else "warning",
                        "panel": check.panel,
                        "message": check.message,
                        "fix_hint": _EXPLAIN_PREFLIGHT_HINTS.get(check.rule, check.fix_hint),
                    }
                )
            audit = audit_figure(fig, allow_ascii_minus=(theme.minus_sign == "-"))
            if angled_headers and audit.get("overlaps"):
                angled_pairs = {
                    f"{a!r} / {b!r}" for a in angled_headers for b in angled_headers
                }
                audit["overlaps"] = [o for o in audit["overlaps"] if o not in angled_pairs]
            existing_rules = {str(i.get("rule", "")) for i in issues}
            issues.extend(audit_to_issues(audit, existing_rules=existing_rules))

            from ..epistemic import audit_epistemic

            # A takeaway number the data contradicts is ``claim_number_mismatch``: a warning by
            # default, an error that blocks ``ship`` with strict_claims; one the audit cannot
            # check is ``claim_number_unverified``, an advisory.
            issues.extend(audit_epistemic(takeaway, panel_map, strict_claims=_STRICT_CLAIMS.get()))
            # Suggestions about the form and unchecked numbers, not defects: reported apart
            # from ``issues`` in every mode, so a clean figure reads as clean.
            result.advisories = [i for i in issues if i["rule"] in _ADVISORY_RULES]
            issues[:] = [i for i in issues if i["rule"] not in _ADVISORY_RULES]
            if not strict:
                # a contradicted takeaway number is a finding even when it does not block
                actionable = [i for i in issues if _blocks_ship(i) or i["rule"] == "claim_number_mismatch"]
                advisory = [i for i in issues if i not in actionable]
                result.issues = actionable
                result.advisories = [*result.advisories, *advisory]

    if out is not None:
        result.save(out)
    return result


# --------------------------------------------------------------------------- #
# JSON spec entry points
# --------------------------------------------------------------------------- #

_BUILDERS: dict[str, Callable[..., Panel]] = {
    "compare": compare,
    "trend": trend,
    "change": change,
    "distribution": distribution,
    "histogram": histogram,
    "relate": relate,
    "share": share,
    "matrix": matrix,
    "table": table,
    "waterfall": waterfall,
    "timeline": timeline,
    "flow": flow,
    "forest": forest,
}
_POSITIONAL: dict[str, tuple[str, ...]] = {
    "compare": ("values",),
    "trend": ("x",),  # series may be replaced by points=
    "change": ("before", "after"),
    "distribution": ("groups",),
    "histogram": ("values",),
    "relate": ("x", "y"),
    "share": ("parts",),
    "matrix": ("values",),
    "table": ("rows",),
    "waterfall": ("steps",),
    "timeline": ("spans",),
    "flow": ("stages",),
    "forest": ("data",),
}
_BUILTIN_KINDS: tuple[str, ...] = tuple(_BUILDERS)

# --------------------------------------------------------------------------- #
# Extension panel kinds (``register_kind``) and the ``mintfig.panels`` entry points
# --------------------------------------------------------------------------- #

#: Entry-point group a package uses to provide a panel namespace: an entry point named
#: ``ns`` is imported the first time a spec names an ``ns.<kind>`` panel.
PANEL_ENTRY_POINT_GROUP = "mintfig.panels"
_EXTENSION_KINDS: set[str] = set()
_LOADED_NAMESPACES: set[str] = set()
_EXTENSION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*")


def register_kind(
    name: str,
    builder: Callable[..., Panel],
    *,
    positional: Sequence[str] = (),
    replace: bool = False,
) -> None:
    """Make ``builder`` a panel kind that specs, ``load``, ``edit`` and the MCP server accept.

    ``name`` is namespaced with one dot (``"matter.xrd"``); ``positional`` names the
    arguments a spec must carry. Extension panels are free-form like ``custom``: they
    draw their own axes, and mintfig's per-form rules do not apply inside them.
    """
    if not isinstance(name, str) or not _EXTENSION_NAME.fullmatch(name):
        raise ExplainError(
            f"register_kind({name!r}): an extension kind is namespaced with one dot.",
            fix_hint='Use "<namespace>.<kind>", e.g. register_kind("matter.xrd", xrd).',
            rule="bad_kind_name",
        )
    if name in _BUILTIN_KINDS or name == "custom":
        raise ExplainError(
            f"register_kind({name!r}) would shadow a built-in kind.",
            fix_hint="Pick a namespaced name such as 'mypkg.chart'.",
            rule="bad_kind_name",
        )
    if not callable(builder):
        raise ExplainError(
            f"register_kind({name!r}) needs a callable builder that returns a Panel.",
            fix_hint="Pass the function that builds the panel.",
            rule="bad_kind_name",
        )
    if name in _BUILDERS and not replace:
        raise ExplainError(
            f"Panel kind {name!r} is already registered.",
            fix_hint="Pass replace=True to swap in a new builder.",
            rule="kind_taken",
        )
    _BUILDERS[name] = builder
    _POSITIONAL[name] = tuple(str(p) for p in positional)
    _EXTENSION_KINDS.add(name)


def registered_kinds() -> tuple[str, ...]:
    """Every kind a spec may name: the built-ins first, then extension kinds sorted."""
    return (*_BUILTIN_KINDS, *sorted(_EXTENSION_KINDS))


def _load_panel_namespace(namespace: str | None = None) -> None:
    """Import the ``mintfig.panels`` entry point named ``namespace`` (all when None), once."""
    from importlib import import_module
    from importlib.metadata import entry_points

    # Kinds mintfig's own modules register on import (diff.flip_ledger, audit.exhibit,
    # iconic.stripes ...).
    for ns, module in {
        "diff": "mintfig.diff",
        "audit": "mintfig._audit_card",
        "iconic": "mintfig.iconic",
    }.items():
        if namespace in (None, ns):
            import_module(module)
    for ep in entry_points(group=PANEL_ENTRY_POINT_GROUP):
        if (namespace is not None and ep.name != namespace) or ep.name in _LOADED_NAMESPACES:
            continue
        _LOADED_NAMESPACES.add(ep.name)
        try:
            ep.load()
        except Exception as exc:  # a broken plugin must not take mintfig down with it
            if namespace is not None:
                raise ExplainError(
                    f"The {PANEL_ENTRY_POINT_GROUP} entry point {ep.name!r} ({ep.value}) failed "
                    f"to import: {exc}.",
                    fix_hint=f"Reinstall the package that provides {ep.value}, or fix the error above.",
                    rule="panel_plugin_failed",
                ) from exc
    if namespace is not None:
        _LOADED_NAMESPACES.add(namespace)


def panel_from_spec(spec: Mapping[str, Any]) -> Panel:
    """Build one panel from its dict form, e.g. ``{"kind": "compare", "values": {...}}``."""
    options = dict(spec)
    kind = options.pop("kind", None)
    if kind == "histogram" and "values" not in options and "groups" in options:
        options["values"] = options.pop("groups")
    if (
        kind not in _BUILDERS
        and isinstance(kind, str)
        and _EXTENSION_NAME.fullmatch(kind)
        and kind.split(".")[0] not in _LOADED_NAMESPACES
    ):
        _load_panel_namespace(kind.split(".")[0])
    if kind not in _BUILDERS:
        hint = f"Use one of: {', '.join(registered_kinds())}."
        if isinstance(kind, str) and "." in kind:
            hint = (
                f"No installed package registers {kind!r} (entry-point group "
                f"{PANEL_ENTRY_POINT_GROUP!r}, name {kind.split('.')[0]!r}). " + hint
            )
        raise ExplainError(f"Unknown panel kind {kind!r}.", fix_hint=hint)
    missing = [name for name in _POSITIONAL[kind] if name not in options]
    if missing:
        raise ExplainError(
            f"A {kind} panel needs {', '.join(map(repr, missing))}.",
            fix_hint=f"Required keys for {kind}: {', '.join(_POSITIONAL[kind])}.",
        )
    try:
        return _BUILDERS[kind](**options)
    except TypeError as exc:
        where = (
            f"help() of the {kind} builder"
            if kind in _EXTENSION_KINDS
            else f"`mintfig explain --example` or help(mintfig.{kind})"
        )
        raise ExplainError(
            f"Invalid options for a {kind} panel: {exc}.",
            fix_hint=f"See {where}.",
        ) from exc


def explain_from_spec(
    spec: Mapping[str, Any],
    *,
    out: str | Path | None = None,
    strict: bool = True,
    strict_claims: bool | None = None,
) -> Explanation:
    """Render a whole figure from its JSON spec (the inverse of :meth:`Explanation.to_spec`)."""
    options = dict(spec)
    takeaway = options.pop("takeaway", "")
    panels = options.pop("panels", None)
    if not isinstance(panels, Sequence) or isinstance(panels, (str, bytes)) or not panels:
        raise ExplainError(
            'The spec needs a "panels" list.',
            fix_hint='e.g. {"takeaway": "...", "panels": [{"kind": "compare", "values": {...}}]}.',
        )
    allowed = {
        "kicker",
        "subtitle",
        "source",
        "note",
        "layout",
        "target",
        "width",
        "style",
        "palette",
        "accent",
        "colors",
        "color_names",
        "density",
        "strict",
        "strict_claims",
    }
    unknown = sorted(set(options) - allowed)
    if unknown:
        if not (strict and _is_strict()):
            for k in unknown:
                options.pop(k, None)
        else:
            raise ExplainError(
                f"Unknown top-level key(s) {unknown!r}.",
                fix_hint=f"Allowed: takeaway, panels, {', '.join(sorted(allowed))}.",
            )
    spec_strict = options.pop("strict", strict)
    effective_strict = bool(spec_strict) and bool(strict) and _is_strict()
    if strict_claims is not None:
        options["strict_claims"] = strict_claims
    return explain(takeaway, *panels, out=out, strict=effective_strict, **options)


EXAMPLE_SPEC: dict[str, Any] = {
    "takeaway": "Checkout is the slow service: its p99 is 4x the next worst",
    "subtitle": "API p99 latency by service, week of 16 Nov",
    "source": "synthetic example data",
    "panels": [
        {
            "kind": "compare",
            "title": "Checkout stands alone",
            "label": "p99 latency",
            "unit": "ms",
            "values": {
                "checkout": 1840,
                "search": 460,
                "auth": 310,
                "catalog": 280,
                "cart": 240,
                "profile": 120,
            },
            "highlight": "checkout",
        },
        {
            "kind": "trend",
            "title": "It regressed after the v2.3 deploy",
            "label": "p99 latency",
            "unit": "ms",
            "x_label": "Week",
            "x": [1, 2, 3, 4, 5, 6, 7, 8],
            "series": {
                "checkout": [540, 560, 550, 570, 980, 1400, 1700, 1840],
                "search": [450, 470, 455, 465, 460, 450, 470, 460],
                "auth": [300, 310, 305, 315, 300, 320, 305, 310],
            },
            "highlight": "checkout",
            "events": {"4": "v2.3 deploy"},
        },
    ],
}
