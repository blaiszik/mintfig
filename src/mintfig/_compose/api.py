"""``mint.compose``: a journal plate from one JSON-able call."""

from __future__ import annotations

import io
import json
import math
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from .._explain.core import ExplainError, Panel
from ..specs import JournalSpec, get_spec
from ..style import pin_text_fonts
from ..themes import MINTFIG_THEME
from .engine import (
    Cell,
    Form,
    Frame,
    PanelTooSmall,
    Sizes,
    new_figure,
    parse_mosaic,
    plan_auto,
    plan_mosaic,
    solve,
)
from .looks import INK, Look, get_look
from .registry import COMMON, FORMS, Fields, FormInfo, fail
from .typeset import tidy_text

__all__ = ["Composition", "compose", "form_catalog", "recompose"]

#: A private, ancillary, safe-to-copy PNG chunk. Every decoder skips it; a text chunk this
#: large makes Pillow refuse the whole file (its limit for text is 1 MB).
SPEC_CHUNK = b"mfGc"
MAX_EMBED = 3_000_000
_PLATE_ARGS = (
    "journal", "width", "height", "layout", "widths", "heights", "look", "colors", "control", "focus", "source", "note", "strict_claims",
)  # fmt: skip


_END_LABELED = {"lines", "dose", "survival", "stack"}


def _load_forms() -> dict[str, FormInfo]:
    if "groups" not in FORMS:
        from . import forms_fields, forms_scheme, forms_stats  # noqa: F401
    return FORMS


def _lookup(kind: str) -> FormInfo | None:
    forms = _load_forms()
    if kind in forms:
        return forms[kind]
    return next((i for i in forms.values() if kind in i.aliases), None)


def form_catalog(kind: str | None = None) -> dict[str, Any]:
    """Every panel form with the question it answers and its arguments (JSON-able)."""
    forms = _load_forms()
    if kind is not None:
        info = _lookup(kind)
        if info is None:
            raise fail(f"Unknown panel kind {kind!r}.", f"Use one of: {', '.join(forms)}.", "unknown_kind")
        return {"kind": info.name, "question": info.question, "aliases": list(info.aliases), "args": dict(info.args), "common": dict(COMMON)}
    return {
        "kinds": {i.name: {"question": i.question, "args": list(i.args)} for i in forms.values()},
        "common": dict(COMMON),
    }


# --------------------------------------------------------------------------- #
# Panels in
# --------------------------------------------------------------------------- #


def _split(args: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for a in args:
        if isinstance(a, (list, tuple)):
            out += _split(a)
        elif hasattr(a, "panels") and hasattr(a, "takeaway"):  # a mint.explain figure
            panels = a.panels.values() if isinstance(a.panels, Mapping) else a.panels
            out += list(panels)
        else:
            out.append(a)
    return out


def _build(panel: Any, base: Path | None, spec: JournalSpec, look: Look) -> tuple[Form, Any]:
    """One panel in any accepted shape -> its form and the JSON-able spec to rebuild it."""
    if isinstance(panel, (str, Path)):
        from .auto import panel_for

        panel = panel_for(panel, base=base)
    if isinstance(panel, Panel):
        native = _lookup(panel.kind) if "." not in panel.kind else None
        if native is not None:
            try:
                want = _from_chat(panel, native)
                return native.build(Fields(native, want, base)), {"kind": native.name, **want}
            except ExplainError:
                pass  # its arguments mean something only the chat form knows: host it
        return _host(panel, spec, look), panel.to_spec()
    if not isinstance(panel, Mapping):
        raise fail(
            f"A panel must be an object with a kind, a data file or a mintfig panel, not {type(panel).__name__}.",
            'e.g. {"kind": "groups", "groups": {"Control": [..], "Treated": [..]}, "y_label": "Biomass", "unit": "µg"}.',
        )
    if "kind" not in panel:
        if set(panel) <= {"data", "title", "hero", "file"} and isinstance(panel.get("data", panel.get("file")), (str, Path)):
            from .auto import panel_for

            auto = panel_for(panel.get("data", panel.get("file")), base=base)
            return _build({**auto, **{k: v for k, v in panel.items() if k in {"title", "hero"}}} if isinstance(auto, Mapping) else auto, base, spec, look)
        raise fail("A panel needs a kind.", f"Use one of: {', '.join(_load_forms())}, or matter.* kinds with mintmatter installed.", "missing_argument")
    kind = str(panel["kind"])
    info = _lookup(kind)
    if info is not None:
        form = info.build(Fields(info, panel, base))
        _common(form, panel)
        return form, {**panel, "kind": info.name}
    if "." not in kind:
        import difflib

        names = list(_load_forms())
        near = difflib.get_close_matches(kind, [*names, *(a for i in FORMS.values() for a in i.aliases)], n=1)
        raise fail(
            f"Unknown panel kind {kind!r}.",
            (f"Did you mean {near[0]!r}? " if near else "") + f"Forms: {', '.join(names)}. matter.* kinds come with mintmatter.",
            "unknown_kind",
        )
    from .._explain.layout import panel_from_spec

    built = panel_from_spec({k: v for k, v in panel.items() if k not in {"hero", "aspect", "legend", "note"}})
    form = _host(built, spec, look)
    _common(form, panel)
    return form, dict(panel)


def _common(form: Form, panel: Mapping[str, Any]) -> None:
    if panel.get("aspect") is not None:
        form.aspect = float(np.clip(float(panel["aspect"]), 0.3, 6.0))
    if panel.get("hero"):
        form.hero = True
    if panel.get("legend"):
        form.legend = [str(panel["legend"])]
    if panel.get("note"):
        form.legend = [*form.legend, str(panel["note"])]


#: Chat-panel arguments that a journal form does without: emphasis is a plate setting here.
_CHAT_ONLY = {"highlight", "baseline", "end_values", "sort", "direction", "show_values", "facet", "style", "color_by"}


def _from_chat(panel: Panel, info: FormInfo) -> dict[str, Any]:
    out = {k: v for k, v in panel.spec.items() if v is not None and k not in _CHAT_ONLY}
    if panel.title:
        out["title"] = panel.title
    unknown = [k for k in out if k not in info.args and k not in COMMON]
    if unknown:
        raise fail(f"{panel.kind} uses {unknown[0]}.", "It is drawn by its own code.")
    return out


# --------------------------------------------------------------------------- #
# Hosting mintfig and mintmatter panels
# --------------------------------------------------------------------------- #


def _theme(look: Look) -> Any:
    seq, div = look.seq_stops, look.div_stops
    return _PlateTheme(**{f.name: getattr(_base_theme(look, seq, div), f.name) for f in fields(MINTFIG_THEME)})


class _PlateTheme(type(MINTFIG_THEME)):  # type: ignore[misc]
    """The chat theme in a look's colours, with upright subscripts.

    Hinting is off: macOS Helvetica's own instructions divide by zero under 11 pixels per em,
    which made low-resolution previews fail, and unhinted glyphs keep their true widths."""

    def rc_params(self, spec: JournalSpec) -> dict[str, Any]:
        return {**super().rc_params(spec), "mathtext.default": "regular", "text.hinting": "none"}


def _base_theme(look: Look, seq: Sequence[str], div: Sequence[str]) -> Any:
    return replace(
        MINTFIG_THEME, series_colors=look.cats[:4], accent_colors=look.cats[:3], ink=INK, seq_stops=seq,
        div_low=(div[0], div[1]), div_high=(div[3], div[4]), div_mid=div[2],
    )  # fmt: skip


def _host(panel: Panel, spec: JournalSpec, look: Look) -> Form:
    from .._explain.core import _Measure, _Sizes

    theme = _theme(look)
    sizes = _Sizes.from_spec(spec, theme)
    with theme.rc_context(spec):
        w = 62.0
        try:
            h = float(panel._height_mm(w / sizes.scale, _Measure(theme), sizes, theme)) * sizes.scale
        except ExplainError:
            w, h = 120.0, 60.0
    text = panel.describe.strip().rstrip(".") if panel.describe else ""
    form = Form(
        panel.kind, lambda fr: None, aspect=float(np.clip(w / (h + 6.0), 0.6, 2.6)), title=panel.title, legend=[text] if text else [],
        facts=list(panel.facts), quantities=list(panel.quantities), issues=list(panel.issues), align=False, hosted=panel,
        entities=list(panel.color_focus) if panel.color_mode in {"series", "highlight"} else [],
    )  # fmt: skip
    return form


def _draw_hosted(frame: Frame, panel: Panel, theme: Any, takeaway: str, spec: JournalSpec) -> list[dict[str, Any]]:
    """Run a panel's own drawing code inside its cell."""
    from matplotlib.transforms import Bbox

    from .._explain.core import _Ctx, _fit_axes, _Measure, _Sizes
    from .._explain.layout import _measure_text

    sizes = _Sizes.from_spec(spec, theme)
    fig, c = frame.fig, frame.cell
    px = fig.dpi / 25.4
    page_h = fig.get_figheight() * 25.4
    rect = Bbox.from_extents(c.x * px, (page_h - c.bottom) * px, c.right * px, (page_h - c.y - frame.header_mm - 0.6) * px)
    ctx = _Ctx(
        fig=fig, sizes=sizes, key=frame.key, cell_width_mm=c.w / sizes.scale, measure=_Measure(theme), theme=theme,
        measure_label=_measure_text(panel.label, panel.unit) or "(see measure_unnamed)", colors=dict(frame.colors), takeaway=takeaway, spec=spec,
    )  # fmt: skip
    before = set(map(id, fig.axes))
    ax = ctx.tag(fig.add_axes((0.1, 0.1, 0.5, 0.5)))
    _fit_axes(fig, ax, rect)
    try:
        finish = panel._draw(ctx, ax)
        parts = panel._frames(ctx, ax, rect) if panel._frames else [(ax, rect)]
        for part_ax, part_rect in parts:
            _fit_axes(fig, part_ax, part_rect)
    except ExplainError as exc:
        raise ExplainError(f"Panel {frame.key} ({panel.kind}): {exc.message}", fix_hint=exc.fix_hint, rule=exc.rule) from exc
    for fn in (finish, *ctx.finishers):
        if callable(fn):
            fn()
    for a in fig.axes:
        if id(a) not in before:
            a._mintfig_panel_key = frame.key  # type: ignore[attr-defined]
    return list(ctx.issues)


# --------------------------------------------------------------------------- #
# The call
# --------------------------------------------------------------------------- #


def _resolve_width(spec: JournalSpec, width: Any, n: int) -> float:
    presets = dict(spec.widths_mm)
    if width is None:
        want = 0.0 if n == 1 else 114.0 if n == 2 else 1e9
        ordered = sorted(presets.values())
        if n == 1:
            return next((w for w in ordered if w >= 80), ordered[-1])
        return next((w for w in ordered if w >= want), ordered[-1])
    if isinstance(width, str):
        if width in presets:
            return float(presets[width])
        try:
            width = float(width.lower().removesuffix("mm"))
        except ValueError:
            raise fail(f"{spec.display_name} has no width {width!r}.", f"Use mm, or one of: {', '.join(presets)}.", "unknown_width") from None
    if not 30 <= float(width) <= 600:
        raise fail(f"width={width} mm is not a page width.", f"{spec.display_name} columns: {', '.join(f'{k} {v:g} mm' for k, v in presets.items())}.", "unknown_width")
    return float(width)


def _palette(forms: Sequence[Form], look: Look, given: Mapping[str, str], control: str | None, focus: frozenset[str]) -> dict[str, str]:
    """One colour per named thing for the whole plate."""
    from matplotlib.colors import to_hex

    names = list(dict.fromkeys(e for f in forms for e in f.entities))
    out: dict[str, str] = {}
    for k, v in given.items():
        try:
            out[str(k)] = to_hex(v)
        except ValueError:
            raise fail(f"colors: {v!r} is not a color.", 'Use hex, e.g. {"Control": "#7A8591"}.') from None
    free = [n for n in names if n not in out]
    if focus:
        quiet = [n for n in free if n not in focus and n != control]
        greys = ["#A3ADB8", "#C3CAD2", "#8E99A5", "#D3D9DF", "#B3BCC6", "#99A4AF"]
        out.update({n: greys[i % len(greys)] for i, n in enumerate(quiet)})
        free = [n for n in free if n in focus or n == control]
    if control is not None and control in free:
        out[control] = "#66717D" if focus else look.neutral
        free.remove(control)
    taken = {v.lower() for v in out.values()}
    pool = [c for c in look.many(len(free) + len(taken)) if c.lower() not in taken]
    out.update(zip(free, pool, strict=False))
    return out


def _draw(
    by_key: Mapping[str, Form], cells: Mapping[str, Cell], page_w: float, page_h: float, spec: JournalSpec, palette: Look, names: dict[str, str],
    control: str | None, focus: frozenset[str], theme: Any, takeaway: str,
) -> tuple[Any, dict[str, Frame], list[dict[str, Any]]]:  # fmt: skip
    """Draw every panel into its cell and settle the axes."""
    keys = list(by_key)
    issues: list[dict[str, Any]] = []
    with theme.rc_context(spec):
        fig = new_figure(page_w, page_h)
        fig._mintfig_journal = spec.name  # type: ignore[attr-defined]
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        frames = {
            k: Frame(fig, k, cells[k], spec, palette, names, control=control, focus=focus, renderer=renderer) for k in keys
        }
        for k in keys:
            _header(frames[k], by_key[k], spec, tagged=len(keys) > 1)
        native = {k: f for k, f in frames.items() if by_key[k].hosted is None}
        for k, f in native.items():
            try:
                by_key[k].draw(f)
            except ExplainError as exc:
                raise ExplainError(f"Panel {k} ({by_key[k].kind}): {exc.message}", fix_hint=exc.fix_hint, rule=exc.rule) from exc
        if native:
            solve(native, by_key)
        for k, f in frames.items():
            if by_key[k].hosted is not None:
                issues += [{**i, "panel": k} for i in _draw_hosted(f, by_key[k].hosted, theme, takeaway, spec)]
            issues += [{**i, "panel": k} for i in (*by_key[k].issues, *f.issues)]
        pin_text_fonts(fig)
        fig.canvas.draw()
    return fig, frames, issues


def compose(
    takeaway: Any = "",
    *panels: Any,
    journal: str | JournalSpec | None = None,
    width: float | str | None = None,
    height: float | None = None,
    layout: Any = None,
    widths: Sequence[float] | None = None,
    heights: Sequence[float] | None = None,
    look: str | Look | None = None,
    colors: Mapping[str, str] | None = None,
    control: str | None = None,
    focus: str | Sequence[str] | None = None,
    source: str | None = None,
    note: str | None = None,
    strict_claims: bool | None = None,
    base: str | Path | None = None,
    out: str | Path | None = None,
) -> Composition:
    """Draw a finished journal plate: exact width, solved layout, computed statistics, legend.

    ``takeaway`` is the sentence the figure proves; it opens the legend and its numbers are
    checked against the data. ``panels`` are objects such as ``{"kind": "groups", "data":
    "assay.csv", "group": "arm", "value": "od"}``, data files (the form is chosen from their
    columns), ``mint.*`` panels, or mintmatter ``matter.*`` kinds. Leave ``layout`` out to have
    it solved; mark the panel that matters with ``"hero": true``.

    ``control`` names the reference condition (drawn in grey everywhere) and ``focus`` the ones
    that carry the message (the rest go quiet). ``look`` is atlas (default), ember, lagoon,
    orchid or mineral.

    ``journal`` defaults to Nature and sets page widths, type sizes and panel letters.

    Returns a :class:`Composition`; read ``.ship`` and ``.issues`` before using it, and
    ``.caption`` for the drafted legend. A single mapping (or a ``.json`` path) holding all of
    this under ``takeaway``/``panels`` works too; settings given beside it win.
    """
    if not panels and (isinstance(takeaway, Mapping) or (isinstance(takeaway, (str, Path)) and str(takeaway).lower().endswith(".json"))):
        given = {
            "journal": journal, "width": width, "height": height, "layout": layout, "widths": widths, "heights": heights, "look": look, "colors": colors,
            "control": control, "focus": focus, "source": source, "note": note, "strict_claims": strict_claims,
        }  # fmt: skip
        return compose_from_spec(takeaway, base=base, out=out, **{k: v for k, v in given.items() if v is not None})
    items = _split(panels)
    if not isinstance(takeaway, str):
        items = [*_split([takeaway]), *items]
        takeaway = ""
    if not items:
        raise fail("compose needs at least one panel.", 'compose("What the figure shows", {"kind": "lines", ...}, "assay.csv").', "missing_argument")
    if len(items) > 12:
        raise fail(f"{len(items)} panels do not fit one page legibly.", "Split the figure; 4 to 8 panels read best.", "too_many_panels")
    spec, palette = get_spec(journal or "nature"), get_look(look or "atlas")
    home = Path(base) if base is not None else None
    keys = [chr(97 + i) for i in range(len(items))]
    forms: list[Form] = []
    raw: list[Any] = []
    for key, item in zip(keys, items, strict=True):
        try:
            form, back = _build(item, home, spec, palette)
        except ExplainError as exc:
            raise ExplainError(f"Panel {key}: {exc.message}", fix_hint=exc.fix_hint, rule=exc.rule) from exc
        if form.kind in _END_LABELED and len(form.entities) > 1:  # names printed at the line ends take their own width
            form.least_w = max(form.least_w, 34.0 + 1.15 * max(map(len, form.entities)))
        forms.append(form)
        raw.append(back)
    page_w = _resolve_width(spec, width, len(items))
    limit = float(spec.max_height_mm or 230.0)
    if height is not None and height > limit:
        raise fail(f"height={height:g} mm is taller than {spec.display_name} allows ({limit:g} mm).", "Use a smaller height=, or leave it out.", "figure_too_tall")
    by_key = dict(zip(keys, forms, strict=True))
    wanted = frozenset([focus] if isinstance(focus, str) else focus or ())
    known = {e for f in forms for e in f.entities}
    for arg, names in (("control", [control] if control else []), ("focus", list(wanted)), ("colors", list(colors or ()))):
        for n in names:
            if n not in known:
                raise fail(f"{arg} names {n!r}, which no panel shows.", f"Names on this plate: {', '.join(sorted(known)) or 'none'}.", "unknown_name")
    names = _palette(forms, palette, colors or {}, control, wanted)
    theme = _theme(palette)
    for attempt in range(6):
        if layout is not None:
            cells, page_h = plan_mosaic(parse_mosaic(layout, keys), by_key, page_w, limit, widths=widths, heights=heights, height=height)
        else:
            lead = next((i for i, f in enumerate(forms) if f.hero), None)
            plan, page_h = plan_auto(forms, page_w, limit, hero=lead, height=height)
            cells = dict(zip(keys, plan, strict=True))
        if height is not None:
            page_h = float(height)
        try:
            fig, frames, issues = _draw(by_key, cells, page_w, page_h, spec, palette, names, control, wanted, theme, takeaway)
            break
        except PanelTooSmall as exc:
            if layout is not None or attempt == 5:
                raise
            # Its labels turned out longer than the form guessed: ask for more room and plan again.
            cell, form = cells[exc.key], by_key[exc.key]
            setattr(form, exc.short, 1.3 * max(getattr(form, exc.short), cell.w if exc.short == "least_w" else cell.h))
    plate = Composition(
        takeaway=takeaway.strip(), figure=fig, journal=spec, look=palette, width_mm=page_w, height_mm=page_h, keys=keys, forms=by_key, cells=cells,
        colors=names, source=source, note=note, issues=issues, _raw=raw, _frames=frames, _base=home,
        _args={
            "journal": spec.name, "width": width, "height": height, "layout": layout, "widths": widths, "heights": heights, "look": palette.name,
            "colors": dict(colors) if colors else None, "control": control, "focus": focus, "source": source, "note": note, "strict_claims": strict_claims,
        },
    )  # fmt: skip
    plate._audit(strict_claims)
    if out is not None:
        plate.save(out)
    return plate


def _header(frame: Frame, form: Form, spec: JournalSpec, *, tagged: bool) -> None:
    """Panel letter and short title on one baseline at the top-left of the cell."""
    sizes: Sizes = frame.sizes
    fig, c = frame.fig, frame.cell
    page_w, page_h = (float(v) * 25.4 for v in fig.get_size_inches())
    cap = sizes.tag / 72 * 25.4 * 0.74
    base = c.y + cap
    x = c.x
    if tagged:
        letter = frame.key.upper() if spec.panel_label_case == "upper" else frame.key
        shown = f"({letter})" if spec.panel_label_style == "paren" else letter
        tag = fig.text(x / page_w, 1 - base / page_h, shown, fontsize=sizes.tag, fontweight=spec.panel_label_weight, ha="left", va="baseline", color="black")
        tag._mintfig_panel_label = True  # type: ignore[attr-defined]
        tag._mintfig_panel_key = frame.key  # type: ignore[attr-defined]
        x += frame.text_mm(shown, sizes.tag, spec.panel_label_weight)[0] + 1.7
        frame.header_mm = cap + 1.1
    if form.title:
        lines: list[str] = []
        room = c.right - x
        for word in form.title.split():
            trial = f"{lines[-1]} {word}" if lines else word
            if lines and frame.text_mm(trial, sizes.body)[0] <= room:
                lines[-1] = trial
            else:
                lines.append(word)
        if len(lines) > 2:
            frame.note("long_title", f"The title of panel {frame.key} takes {len(lines)} lines.", "Keep panel titles under about 40 characters; the legend carries the rest.")
        step = sizes.body / 72 * 25.4 * 1.16
        for i, line in enumerate(lines):
            t = fig.text(x / page_w, 1 - (base + i * step) / page_h, tidy_text(line), fontsize=sizes.body, ha="left", va="baseline", color=INK)
            t._mintfig_panel_key = frame.key  # type: ignore[attr-defined]
        frame.header_mm = cap + step * (len(lines) - 1) + 2.0


# --------------------------------------------------------------------------- #
# The result
# --------------------------------------------------------------------------- #


@dataclass
class Composition:
    """A drawn plate with its legend, facts and checks."""

    takeaway: str
    figure: Any
    journal: JournalSpec
    look: Look
    width_mm: float
    height_mm: float
    keys: list[str]
    forms: dict[str, Form]
    cells: dict[str, Cell]
    colors: dict[str, str]
    source: str | None = None
    note: str | None = None
    issues: list[dict[str, Any]] = field(default_factory=list)
    report: Any = None
    _raw: list[Any] = field(default_factory=list, repr=False)
    _args: dict[str, Any] = field(default_factory=dict, repr=False)
    _frames: dict[str, Frame] = field(default_factory=dict, repr=False)
    _base: Path | None = field(default=None, repr=False)

    # -- words ---------------------------------------------------------------

    def _legend(self, bold: tuple[str, str]) -> str:
        from ..bundle import _ensure_sentence, _format_panel_key_for_journal

        a, b = bold
        parts = [f"{a}{_ensure_sentence(self.takeaway)}{b}"] if self.takeaway else []
        seen: set[str] = set()
        for k in self.keys:
            form = self.forms[k]
            says = [s.strip() for s in form.legend if s and s.strip()]
            if form.title and says and form.title.lower() not in says[0].lower() and form.hosted is None:
                says[0] = f"{form.title.rstrip('.')}. {says[0]}" if not says[0].lower().startswith(form.title.lower()) else says[0]
            elif form.title and form.hosted is not None and not (says and _bare(says[0]).startswith(_bare(form.title))):
                says.insert(0, form.title)
            # A definition stated for one panel need not be repeated for the next.
            fresh = [s for s in says if s not in seen]
            seen.update(says)
            body = " ".join(_ensure_sentence(s) for s in fresh) or _ensure_sentence(form.title or form.kind)
            if len(self.keys) > 1:
                tag = _format_panel_key_for_journal(k, self.journal)
                parts.append(f"{a}{tag}{b}{' ' if tag.endswith(')') else ', '}{body}")
            else:
                parts.append(body)
        if self.note:
            parts.append(_ensure_sentence(self.note))
        if self.source:
            parts.append(_ensure_sentence(f"Source: {self.source}"))
        return " ".join(parts)

    @property
    def caption(self) -> str:
        """The drafted figure legend, in the journal's panel-letter style."""
        return self._legend(("", ""))

    @property
    def caption_markdown(self) -> str:
        return self._legend(("**", "**"))

    @property
    def facts(self) -> dict[str, list[str]]:
        return {k: list(self.forms[k].facts) for k in self.keys}

    # -- checks --------------------------------------------------------------

    def _audit(self, strict_claims: bool | None) -> None:
        from ..epistemic import audit_epistemic
        from ..preflight import preflight_figure

        self.report = preflight_figure(self.figure, self.journal, strict=False)
        for check in self.report.checks:
            if check.status in {"fail", "warn"} and check.rule != "clarity_metadata":
                self.issues.append({**check.to_issue_dict(), "blocks_ship": check.status == "fail"})
        if self.takeaway:
            shown = {k: _as_panel(self.forms[k]) for k in self.keys}
            self.issues += audit_epistemic(self.takeaway, shown, strict_claims=strict_claims)
        else:
            self.issues.append(
                {"rule": "no_takeaway", "severity": "warning", "blocks_ship": False, "message": "The plate does not say what it shows.",
                 "fix_hint": 'Pass the finding as the first argument: compose("Treatment halves biofilm mass", ...).'}
            )  # fmt: skip

    @property
    def ship(self) -> bool:
        """True when nothing found blocks submission."""
        return not any(i.get("blocks_ship") for i in self.issues)

    def review(self) -> Any:
        """Measured design critique: hierarchy, white space, colour, density. See ``ReviewReport``."""
        from .review import review_composition

        return review_composition(self)

    # -- out -----------------------------------------------------------------

    def to_spec(self) -> dict[str, Any]:
        """Everything needed to draw the plate again; ``compose(spec)`` is the inverse."""
        spec: dict[str, Any] = {"takeaway": self.takeaway, "panels": [_plain(p) for p in self._raw]}
        spec.update({k: _plain(v) for k, v in self._args.items() if v is not None})
        return spec

    def png(self, dpi: int = 300, *, spec: bool = True) -> bytes:
        """PNG bytes, with the spec embedded (unless ``spec=False``) so the picture can be edited later."""
        buf = io.BytesIO()
        with _theme(self.look).rc_context(self.journal):
            self.figure.savefig(buf, format="png", dpi=dpi, facecolor="white")
        return _embed(buf.getvalue(), self.to_spec()) if spec else buf.getvalue()

    def _repr_png_(self) -> bytes:
        return self.png(200)

    def save(self, path: str | Path, *, dpi: int | None = None) -> Path:
        """Write ``.png``, ``.pdf``, ``.svg`` or ``.tiff`` at the exact page width."""
        from ..export import save_figure

        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with _theme(self.look).rc_context(self.journal):
            save_figure(self.figure, target, spec=self.journal, dpi=dpi)
        if target.suffix.lower() == ".png":
            target.write_bytes(_embed(target.read_bytes(), self.to_spec()))
        return target

    def bundle(self, out_dir: str | Path, *, preview_dpi: int = 300) -> Path:
        """A submission folder: PDF, SVG, PNG, legend, spec, checks and a colour-blind proof."""
        from ..bundle import bundle_figure

        folder = Path(out_dir).expanduser()
        with _theme(self.look).rc_context(self.journal):
            bundle_figure(
                self.figure, folder, journal=self.journal, report=self.report, caption=self.caption, takeaway=self.takeaway or None, preview_dpi=preview_dpi
            )
        (folder / "legend.md").write_text(self.caption_markdown + "\n", encoding="utf-8")
        (folder / "compose.json").write_text(json.dumps(self.to_spec(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        preview = folder / "preview.png"
        if preview.exists():
            preview.write_bytes(_embed(preview.read_bytes(), self.to_spec()))
        return folder

    def save_page(self, path: str | Path, *, dpi: int = 220) -> Path:
        """The plate as a reader meets it: at size on a two-column page, legend beneath."""
        from .proofpage import save_page

        return save_page(self, path, dpi=dpi)

    def summary(self) -> dict[str, Any]:
        """What an agent needs to decide the next step (JSON-able)."""
        return {
            "ship": self.ship,
            "takeaway": self.takeaway,
            "journal": self.journal.name,
            "size_mm": [round(self.width_mm, 1), round(self.height_mm, 1)],
            "look": self.look.name,
            "panels": {
                k: {"kind": self.forms[k].kind, "title": self.forms[k].title, "mm": [round(self.cells[k].w, 1), round(self.cells[k].h, 1)], "facts": self.forms[k].facts[:8]}
                for k in self.keys
            },
            "caption": self.caption,
            "issues": self.issues,
        }

    def __repr__(self) -> str:
        kinds = ", ".join(f"{k} {self.forms[k].kind}" for k in self.keys)
        state = "ship" if self.ship else f"{sum(bool(i.get('blocks_ship')) for i in self.issues)} blocking issue(s)"
        return f"<Composition {self.width_mm:g} × {self.height_mm:g} mm for {self.journal.display_name}: {kinds}; {state}>"


def _bare(text: str) -> str:
    """Letters and digits only, with subscripts as plain digits: for comparing two titles."""
    import unicodedata

    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def _as_panel(form: Form) -> Any:
    if form.hosted is not None:
        return form.hosted
    return Panel(
        kind=f"compose.{form.kind}", title=form.title, label=None, unit=None, spec={}, facts=list(form.facts), describe=" ".join(form.legend),
        _height_mm=lambda *a: 0.0, _draw=lambda *a: None, quantities=[{k: v for k, v in q.items() if v is not None} for q in form.quantities if math.isfinite(q["value"])],
    )  # fmt: skip


def _plain(v: Any) -> Any:
    """JSON-able copy: arrays to lists, paths to strings, NaN to null."""
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if hasattr(v, "to_dict") and hasattr(v, "columns"):
        return {str(c): _plain(v[c].tolist()) for c in v.columns}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, Path):
        return str(v)
    return v if v is None or isinstance(v, (str, int, float, bool)) else str(v)


def _embed(png: bytes, spec: Mapping[str, Any]) -> bytes:
    """Add the spec, compressed, in a chunk of its own at the end of the file."""
    packed = zlib.compress(json.dumps(spec, separators=(",", ":")).encode("ascii"), 9)
    if len(packed) > MAX_EMBED or not png.endswith(b"IEND\xaeB`\x82"):
        return png
    chunk = struct.pack(">I", len(packed)) + SPEC_CHUNK + packed + struct.pack(">I", zlib.crc32(SPEC_CHUNK + packed))
    return png[:-12] + chunk + png[-12:]


def _extract(png: bytes) -> dict[str, Any] | None:
    at = 8
    while at + 8 <= len(png):
        size = struct.unpack(">I", png[at : at + 4])[0]
        if png[at + 4 : at + 8] == SPEC_CHUNK:
            text = zlib.decompressobj().decompress(png[at + 8 : at + 8 + size], 256 * 1024 * 1024)
            return json.loads(text)  # type: ignore[no-any-return]
        at += size + 12
    return None


def compose_from_spec(spec: Any, *, base: str | Path | None = None, out: str | Path | None = None, **changes: Any) -> Composition:
    """Draw from ``{"takeaway": ..., "panels": [...], ...}``: a mapping, a ``.json`` file, or a
    PNG that ``Composition.save`` wrote."""
    if isinstance(spec, (str, Path)):
        path = Path(spec).expanduser()
        if not path.is_file():
            raise fail(f"{spec} does not exist.", "Pass a .json spec, or a PNG saved by compose.", "data_file_missing")
        base = base if base is not None else path.parent
        if path.suffix.lower() == ".png":
            found = _extract(path.read_bytes())
            if found is None:
                raise fail(f"{path.name} carries no compose spec.", "Only PNGs saved by Composition.save() or .bundle() do.", "no_embedded_spec")
            spec = found
        else:
            try:
                spec = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise fail(f"{path.name} is not valid JSON: {exc}.", "Fix the file.", "bad_json") from exc
    if not isinstance(spec, Mapping):
        raise fail("A compose spec must be an object.", 'e.g. {"takeaway": "...", "panels": [{"kind": "lines", ...}]}.')
    options = {**spec, **changes}
    panels = options.pop("panels", None)
    takeaway = options.pop("takeaway", "")
    if not isinstance(panels, Sequence) or isinstance(panels, str) or not panels:
        raise fail("The spec needs panels.", '"panels": [{"kind": "groups", ...}, ...].', "missing_argument")
    unknown = [k for k in options if k not in _PLATE_ARGS]
    if unknown:
        raise fail(f"Unknown plate setting {unknown[0]!r}.", f"Settings: takeaway, panels, {', '.join(_PLATE_ARGS)}.", "unknown_argument")
    return compose(str(takeaway or ""), *panels, base=base, out=out, **options)


def recompose(
    source: Any, *, panel: Mapping[str, Mapping[str, Any]] | None = None, base: str | Path | None = None, out: str | Path | None = None, **changes: Any
) -> Composition:
    """Redraw a plate with changes: ``recompose("fig1.png", look="ember", journal="science")``.

    ``source`` is a Composition, its spec, a ``.json`` file or a PNG it saved. ``panel`` edits
    single panels by letter: ``panel={"b": {"log": True}}``. Relative data files are looked up
    in ``base``, which defaults to where the plate or its spec came from.
    """
    if isinstance(source, Composition):
        spec, base = source.to_spec(), base or source._base
    elif isinstance(source, Mapping):
        spec = dict(source)
    else:
        path = Path(source).expanduser()
        base = base or path.parent
        if not path.is_file():
            raise fail(f"{source} does not exist.", "Pass a Composition, a spec, or a PNG saved by compose.", "data_file_missing")
        found = _extract(path.read_bytes()) if path.suffix.lower() == ".png" else json.loads(path.read_text(encoding="utf-8"))
        if found is None:
            raise fail(f"{path.name} carries no compose spec.", "Only PNGs saved by Composition.save() or .bundle() do.", "no_embedded_spec")
        spec = dict(found)
    items = [dict(p) if isinstance(p, Mapping) else p for p in spec["panels"]]
    for key, edit in (panel or {}).items():
        i = ord(str(key).lower()) - 97 if len(str(key)) == 1 else -1
        if not 0 <= i < len(items):
            raise fail(f"There is no panel {key!r}.", f"Panels: {', '.join(chr(97 + j) for j in range(len(items)))}.")
        items[i] = {k: v for k, v in {**items[i], **edit}.items() if v is not None}
    spec["panels"] = items
    return compose_from_spec(spec, base=base, out=out, **changes)


