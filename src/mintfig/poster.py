"""Swiss editorial poster cards (``mint.poster`` / ``exp.save_poster``).

Wraps any 1–4 ``mintfig`` panels (or an existing :class:`~mintfig.Explanation`)
into a minimalist gallery-style poster card inspired by Swiss design-system
cards:

- Pure white (or dark-theme) canvas with generous architectural margins
- Tracked uppercase monospace eyebrow kicker (e.g. ``TIP / SOLVED ALPHA``)
- Bold geometric sans-serif takeaway headline and relaxed editorial subtitle
- Vertically centered hero visual zone holding any ``mintfig`` panel(s)
- Optional borderless ``01 / 02 / 03`` numbered takeaway strip across the bottom
- Quiet dual-corner footer (left: ``author`` / ``source``; right: ``tagline`` / ``note``)

Supports ``square`` (1:1), ``portrait`` (4:5), and ``landscape`` (16:9) aspect
ratios across PNG (with embedded ``mintfig:spec``), SVG, PDF, and standalone
HTML outputs, plus light/dark pairs via :meth:`PosterCard.save_pair`.

Exports:
- :func:`poster` — construct a :class:`PosterCard`
- :class:`PosterCard` — ``.save()``, ``.save_pair()``, ``.to_html()``, ``.to_markdown()``, ``.to_text()``
- :func:`poster_from_json` — build a :class:`PosterCard` from a JSON spec mapping or file
- :func:`cli_poster` — standalone CLI entry point for ``mintfig poster``
"""

from __future__ import annotations

import argparse
import html
import io
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from ._explain.core import (
    _COL_GAP_MM,
    _LINE,
    _ROW_GAP_MM,
    _VISUAL_DEFECT_RULES,
    MIN_TEXT_PX,
    PT_TO_MM,
    ExplainError,
    Panel,
    _Ctx,
    _fit_axes,
    _glyph_issue,
    _GlyphCapture,
    _issue,
    _Measure,
    _measure_text,
    _missing_glyphs,
    _plain,
    _Sizes,
    _text_color,
)
from ._explain.layout import (
    _ADVISORY_RULES,
    _TICK_AXES,
    Explanation,
    _auto_layout,
    _colour_registry,
    _embed_png_text,
    _fit_ticks,
    _latex_issues,
    _name_runs,
    _pinned_colors,
    _reader_path,
    _text_line,
    _validate_layout,
    _word_colours,
    load,
    panel_from_spec,
)
from .card import _blend_hex, _format_ref, _resolve_pair_paths, _wrap_capped
from .specs import JournalSpec, get_spec, mm_to_in
from .style import (
    EDITORIAL_MONO_FONTS,
    EDITORIAL_SANS_FONTS,
    _installed_font_stack,
    hand_text,
    pin_text_fonts,
)
from .themes import (
    EXPLAIN_PALETTES,
    THEME_ALIASES,
    THEMES,
    ExplainPalette,
    Theme,
    apply_accent,
    apply_palette,
    contrast_ratio,
    get_theme,
    relative_luminance,
)

__all__ = [
    "ASPECT_PRESETS",
    "EXAMPLE_POSTER_SPEC",
    "PosterCard",
    "cli_poster",
    "poster",
    "poster_from_json",
]

#: Named poster aspect presets: ``(width_mm, height_mm, display_width_px)``.
ASPECT_PRESETS: dict[str, tuple[float, float, int]] = {
    "square": (180.0, 180.0, 800),
    "portrait": (180.0, 225.0, 800),
    "landscape": (224.0, 126.0, 960),
}

_ASPECT_ALIASES: dict[str, str] = {
    "1:1": "square",
    "1x1": "square",
    "card": "square",
    "instagram": "square",
    "4:5": "portrait",
    "4x5": "portrait",
    "vertical": "portrait",
    "editorial": "portrait",
    "linkedin": "portrait",
    "16:9": "landscape",
    "16x9": "landscape",
    "wide": "landscape",
    "slide": "landscape",
    "og": "landscape",
}

_MAX_POSTER_PANELS = 4
_MAX_POSTER_POINTS = 4
#: Headline sizes tried, largest first.
_HEADLINE_PTS: tuple[float, ...] = (27.0, 25.5, 24.0, 22.5, 21.0, 20.0, 19.0, 17.5, 16.0, 15.0, 14.0, 13.0, 12.0)
#: How far a bar-like panel (one that keeps its row pitch) may grow to fill the hero zone.
_MAX_BAR_GROWTH = 2.0

#: Example JSON specification for ``mintfig poster --example``.
EXAMPLE_POSTER_SPEC: dict[str, Any] = {
    "kicker": "BENCHMARK / CHECKOUT SERVICE",
    "takeaway": "Connection pooling cuts checkout p99 by 38% across all regions",
    "subtitle": (
        "Reusing warm TLS sessions eliminates handshake spikes under burst traffic, "
        "bringing p99 below the 300 ms SLO without adding instances."
    ),
    "aspect": "square",
    "style": "swiss",
    "author": "@mintfig",
    "tagline": "Clear data, step by step",
    "panels": [
        {
            "kind": "compare",
            "title": "p99 latency by service",
            "label": "p99 latency",
            "unit": "ms",
            "values": {
                "checkout (pooled)": 248,
                "checkout (before)": 402,
                "payment": 195,
                "cart": 142,
                "catalog": 98,
            },
            "highlight": "checkout (pooled)",
            "baseline": "checkout (before)",
        }
    ],
    "points": [
        {
            "title": "38% lower tail latency",
            "body": "Checkout p99 drops from 402 ms to 248 ms across five production clusters.",
        },
        {
            "title": "Zero extra hardware",
            "body": "Warm pools absorb traffic bursts on existing replicas with flat CPU.",
        },
        {
            "title": "Headroom under SLO",
            "body": "Every core endpoint stays comfortably below the 300 ms target budget.",
        },
    ],
}


# --------------------------------------------------------------------------- #
# Normalization & token helpers
# --------------------------------------------------------------------------- #


def _resolve_aspect(aspect: str | tuple[float, float] | Sequence[float]) -> tuple[str, float, float, int]:
    """Resolve an aspect preset name or explicit ``(width_mm, height_mm)`` pair."""
    if isinstance(aspect, str):
        key = aspect.strip().lower().replace(" ", "_").replace("-", "_")
        canonical = _ASPECT_ALIASES.get(key, key)
        if canonical in ASPECT_PRESETS:
            w, h, disp = ASPECT_PRESETS[canonical]
            return canonical, w, h, disp
        valid = ", ".join(ASPECT_PRESETS)
        aliases = ", ".join(sorted(_ASPECT_ALIASES))
        raise ExplainError(
            f"Unknown poster aspect {aspect!r}.",
            fix_hint=f"Use aspect={valid} (aliases: {aliases}), or pass (width_mm, height_mm).",
            rule="bad_aspect",
        )
    if isinstance(aspect, Sequence) and not isinstance(aspect, (str, bytes)) and len(aspect) == 2:
        try:
            w_mm = float(aspect[0])
            h_mm = float(aspect[1])
        except (TypeError, ValueError) as exc:
            raise ExplainError(
                f"Custom poster aspect must be two positive numbers in mm, got {aspect!r}.",
                fix_hint="Pass aspect='square', 'portrait', 'landscape', or (width_mm, height_mm).",
                rule="bad_aspect",
            ) from exc
        if not (math.isfinite(w_mm) and math.isfinite(h_mm) and w_mm >= 100.0 and h_mm >= 80.0):
            raise ExplainError(
                f"Custom poster dimensions must be >= (100, 80) mm, got ({w_mm}, {h_mm}).",
                fix_hint="Use aspect='square' (180x180 mm), 'portrait' (180x225 mm), or 'landscape' (224x126 mm).",
                rule="bad_aspect",
            )
        disp = max(640, min(1280, round(w_mm / 180.0 * 800)))
        return f"{round(w_mm)}x{round(h_mm)}", w_mm, h_mm, disp
    raise ExplainError(
        f"poster(aspect=...) must be a preset name or (width_mm, height_mm), got {type(aspect).__name__}.",
        fix_hint="Use aspect='square', 'portrait', or 'landscape'.",
        rule="bad_aspect",
    )


def _poster_tokens(theme: Theme) -> dict[str, Any]:
    """Compute crisp Swiss editorial poster surface tokens from ``theme``."""
    is_dark = relative_luminance(theme.background) < 0.2
    bg = theme.background
    ink = theme.ink

    # Subtle neutral kicker / index / footer gray that always passes WCAG AA >= 4.5:1.
    meta_cand = _blend_hex(theme.muted, bg, 0.12 if not is_dark else 0.08)
    meta = (
        meta_cand
        if contrast_ratio(meta_cand, bg) >= 4.5
        else _text_color(theme.muted, background=bg, ink=ink)
    )
    body_muted = (
        theme.muted
        if contrast_ratio(theme.muted, bg) >= 4.5
        else _text_color(theme.muted, background=bg, ink=ink)
    )
    divider = _blend_hex(bg, ink, 0.07 if not is_dark else 0.14)
    accent = theme.accent_colors[0] if theme.accent_colors else theme.default_color

    return {
        "is_dark": is_dark,
        "bg": bg,
        "ink": ink,
        "muted": body_muted,
        "meta": meta,
        "divider": divider,
        "accent": accent,
    }


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split()).strip()
    return text or None


def _normalize_points(
    points: str | Sequence[Any] | None,
    panels: Sequence[Panel],
) -> list[dict[str, str]]:
    """Normalize ``points`` into ``[{index, title, body}, ...]`` (0 to 4 items)."""
    if points is None:
        return []
    if isinstance(points, str):
        if points.strip().lower() == "auto":
            return _auto_points_from_panels(panels)
        raise ExplainError(
            f"poster(points={points!r}) string value is not supported.",
            fix_hint='Pass points="auto", None, or a list of (title, body) tuples / dicts.',
            rule="poster_points_invalid",
        )
    if not isinstance(points, Sequence) or isinstance(points, (bytes, bytearray)):
        raise ExplainError(
            f"poster(points=...) must be a sequence, 'auto', or None; got {type(points).__name__}.",
            fix_hint='Pass points=[("Short title", "Concise supporting note."), ...].',
            rule="poster_points_invalid",
        )

    out: list[dict[str, str]] = []
    for idx, raw in enumerate(points):
        default_num = f"{idx + 1:02d}"
        if isinstance(raw, Mapping):
            num = _clean_text(raw.get("index") or raw.get("num") or raw.get("label")) or default_num
            title = _clean_text(raw.get("title") or raw.get("heading"))
            body = _clean_text(raw.get("body") or raw.get("text") or raw.get("description"))
            if not title and not body:
                raise ExplainError(
                    f"poster() point #{idx + 1} is empty.",
                    fix_hint='Provide {"title": "...", "body": "..."} for each point.',
                    rule="poster_points_invalid",
                )
            out.append({"index": num, "title": title or "", "body": body or ""})
        elif isinstance(raw, (tuple, list)) and len(raw) == 2:
            title = _clean_text(raw[0]) or ""
            body = _clean_text(raw[1]) or ""
            if not title and not body:
                continue
            out.append({"index": default_num, "title": title, "body": body})
        elif isinstance(raw, str):
            text = _clean_text(raw)
            if not text:
                continue
            if ":" in text and len(text.split(":", 1)[0]) <= 36:
                head, rest = text.split(":", 1)
                out.append({"index": default_num, "title": head.strip(), "body": rest.strip()})
            else:
                out.append({"index": default_num, "title": "", "body": text})
        else:
            raise ExplainError(
                f"poster() point #{idx + 1} must be a dict, (title, body) tuple, or string; got {type(raw).__name__}.",
                fix_hint='Pass points=[("The exact colour", "Your tints ship as designed."), ...].',
                rule="poster_points_invalid",
            )
    if len(out) > _MAX_POSTER_POINTS:
        raise ExplainError(
            f"poster() accepts at most {_MAX_POSTER_POINTS} numbered takeaway columns (got {len(out)}).",
            fix_hint="Keep the 2–3 sharpest takeaways so each column breathes cleanly.",
            rule="poster_points_too_many",
        )
    return out


def _auto_points_from_panels(panels: Sequence[Panel]) -> list[dict[str, str]]:
    """Derive up to 3 grounded numbered takeaway columns from computed panel ``facts``."""
    raw_facts: list[tuple[str | None, str]] = []
    for panel in panels:
        for fact in panel.facts:
            cleaned = _clean_text(fact)
            if cleaned:
                raw_facts.append((panel.title, cleaned))

    selected: list[dict[str, str]] = []
    seen_bodies: set[str] = set()
    for p_title, fact in raw_facts:
        key = fact.lower()
        if key in seen_bodies:
            continue
        seen_bodies.add(key)
        title, body = _split_fact_into_point(fact, fallback_title=p_title)
        selected.append(
            {
                "index": f"{len(selected) + 1:02d}",
                "title": title,
                "body": body,
            }
        )
        if len(selected) >= 3:
            break
    return selected


def _split_fact_into_point(fact: str, *, fallback_title: str | None = None) -> tuple[str, str]:
    """Turn a computed fact sentence into a concise (title, body) pair without inventing numbers."""
    text = fact.strip()
    # Cleanly lift "the other series, <Name>, <rest>" emitted by trend()
    m_other = re.match(r"^the other series,\s*([^,]+),\s*(.+)$", text, flags=re.IGNORECASE)
    if m_other:
        name = m_other.group(1).strip()
        rest = m_other.group(2).strip()
        return name, f"{name} {rest}"
    # Pattern: "Label: rest of fact"
    if ": " in text:
        head, rest = text.split(": ", 1)
        if 3 <= len(head) <= 34 and rest.strip():
            title = head.strip()
            return title[0].upper() + title[1:], rest.strip()
    # Pattern: "Clause; detail" or "Clause — detail"
    for sep in ("; ", " — ", " – "):
        if sep in text:
            head, rest = text.split(sep, 1)
            if 4 <= len(head) <= 36 and rest.strip():
                title = head.strip()
                return title[0].upper() + title[1:], rest.strip()
    # Otherwise lift a short capitalized lead or fall back to panel title
    if fallback_title and len(fallback_title) <= 34:
        return fallback_title, text
    words = text.split()
    if len(words) >= 6:
        lead = " ".join(words[:3]).rstrip(",;:")
        if len(lead) <= 32:
            title = lead[0].upper() + lead[1:]
            return title, text
    return "Key finding", text


def _resolve_panels_arg(
    panels: Sequence[Panel | Mapping[str, Any] | Explanation],
) -> list[Panel]:
    """Resolve Panel objects, JSON panel specs, or an Explanation into a flat Panel list."""
    out: list[Panel] = []
    for idx, item in enumerate(panels):
        if isinstance(item, Explanation):
            out.extend(item.panels.values())
        elif isinstance(item, Panel):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(panel_from_spec(item))
        else:
            raise ExplainError(
                f"poster() panel #{idx + 1} must be a mintfig Panel, panel spec dict, or Explanation; "
                f"got {type(item).__name__}.",
                fix_hint="Pass mint.compare(...), mint.trend(...), or call exp.to_poster(...).",
                rule="poster_panel_invalid",
            )
    if not out:
        raise ExplainError(
            "poster() needs at least one mintfig Panel (or an Explanation).",
            fix_hint="Pass a panel such as mint.compare(...) or call exp.to_poster(...).",
            rule="poster_no_panels",
        )
    if len(out) > _MAX_POSTER_PANELS:
        raise ExplainError(
            f"poster() accepts at most {_MAX_POSTER_PANELS} panels (got {len(out)}).",
            fix_hint="Keep 1–2 hero panels on a poster card so the canvas stays spacious and scannable.",
            rule="poster_too_many_panels",
        )
    return out


# --------------------------------------------------------------------------- #
# PosterCard result class
# --------------------------------------------------------------------------- #


class PosterCard:
    """A rendered Swiss editorial poster card with PNG, SVG, PDF, HTML, and pair exports."""

    def __init__(
        self,
        *,
        fig: Figure,
        spec: JournalSpec,
        theme: Theme,
        palette: str | None,
        accent: str | None,
        takeaway: str,
        kicker: str | None,
        subtitle: str | None,
        author: str | None,
        tagline: str | None,
        points: list[dict[str, str]],
        panels: dict[str, Panel],
        axes: dict[str, Axes],
        layout: list[list[str]],
        aspect: str,
        width_mm: float,
        height_mm: float,
        display_width_px: int,
        colors: dict[str, str] | None,
        color_names: bool,
        panel_titles: bool = True,
        issues: list[dict[str, Any]],
    ) -> None:
        self.fig = fig
        self.spec = spec
        self.theme = theme
        self.palette = palette
        self.accent = accent
        self.takeaway = takeaway
        self.kicker = kicker
        self.subtitle = subtitle
        self.author = author
        self.tagline = tagline
        self.points = points
        self.panels = panels
        self.axes = axes
        self.layout = layout
        self.aspect = aspect
        self._width_mm = float(width_mm)
        self._height_mm = float(height_mm)
        self._display_width_px = int(display_width_px)
        self.colors = colors
        self.color_names = color_names
        self.panel_titles = panel_titles
        self.issues = issues
        #: Suggestions that do not count against the figure, such as unverified numbers.
        self.advisories: list[dict[str, Any]] = []
        self.strict_claims: bool | None = None
        self.saved_path: Path | None = None
        self.saved_px: tuple[int, int] | None = None

    def __getitem__(self, key: str) -> Axes:
        return self.axes[key]

    @property
    def display_width_px(self) -> int:
        return self._display_width_px

    @property
    def width_mm(self) -> float:
        return float(self.fig.get_figwidth()) * 25.4

    @property
    def height_mm(self) -> float:
        return float(self.fig.get_figheight()) * 25.4

    @property
    def ok(self) -> bool:
        return not any(i.get("severity") == "error" for i in self.issues)

    @property
    def ship(self) -> bool:
        return not any(
            i.get("severity") == "error" or i.get("rule") in _VISUAL_DEFECT_RULES
            for i in self.issues
        )

    @property
    def min_text_px(self) -> float:
        from matplotlib.text import Text

        sizes = [
            float(t.get_fontsize())
            for t in self.fig.findobj(Text)
            if t.get_visible() and t.get_text().strip()
        ]
        px_per_pt = self.display_width_px / (float(self.fig.get_figwidth()) * 72.0)
        return round(min(sizes, default=0.0) * px_per_pt, 1)

    @property
    def alt_text(self) -> str:
        parts: list[str] = []
        if self.kicker:
            parts.append(f"{self.kicker}.")
        parts.append(self.takeaway.rstrip(".") + ".")
        for key, panel in self.panels.items():
            lead = f"Panel {key}: " if len(self.panels) > 1 else ""
            body = panel.describe
            if panel.title:
                body = f"{panel.title.rstrip('.')}. {body}"
            said = panel.alt_facts if panel.alt_facts is not None else panel.facts[:1]
            if said:
                body += "".join(f". {f}" for f in said)
            parts.append(f"{lead}{body}.")
        if self.points:
            pt_summary = "; ".join(
                f"{p['index']} {p['title']}: {p['body']}".strip(": ")
                for p in self.points
            )
            parts.append(f"Key points: {pt_summary}.")
        if self.author:
            parts.append(f"Author: {self.author}.")
        return " ".join(parts)

    def to_spec(self) -> dict[str, Any]:
        """Return a JSON-serializable spec that :func:`poster_from_json` rebuilds cleanly."""
        out: dict[str, Any] = {"takeaway": self.takeaway}
        if self.kicker:
            out["kicker"] = self.kicker
        if self.subtitle:
            out["subtitle"] = self.subtitle
        if self.author:
            out["author"] = self.author
        if self.tagline:
            out["tagline"] = self.tagline
        if self.points:
            out["points"] = [dict(p) for p in self.points]
        if self.aspect != "square":
            out["aspect"] = self.aspect
        if self.theme.name != "swiss":
            out["style"] = self.theme.name
        if self.palette:
            out["palette"] = self.palette
        if self.accent:
            out["accent"] = self.accent
        if self.colors:
            out["colors"] = dict(self.colors)
        if self.color_names:
            out["color_names"] = True
        if not self.panel_titles:
            out["panel_titles"] = False
        if self.strict_claims is not None:
            out["strict_claims"] = self.strict_claims
        out["layout"] = self.layout
        out["panels"] = [panel.to_spec() for panel in self.panels.values()]
        return out

    def summary(self) -> dict[str, Any]:
        """Structured agent-facing summary with ``ok``, ``ship``, ``facts``, and ``issues``."""
        facts: list[str] = []
        panel_summaries: list[dict[str, Any]] = []
        for key, panel in self.panels.items():
            facts.extend(panel.facts)
            panel_summaries.append(
                {
                    "key": key,
                    "kind": panel.kind,
                    "title": panel.title,
                    "facts": list(panel.facts),
                }
            )
        out: dict[str, Any] = {
            "ok": self.ok,
            "ship": self.ship,
            "kind": "poster",
            "aspect": self.aspect,
            "takeaway": self.takeaway,
            "style": self.theme.name,
            "size_mm": [round(self.width_mm, 1), round(self.height_mm, 1)],
            "display_width_px": self.display_width_px,
            "min_text_px": self.min_text_px,
            "panels": panel_summaries,
            "points": [dict(p) for p in self.points],
            "facts": facts,
            "issues": list(self.issues),
            "advisories": list(self.advisories),
            "alt_text": self.alt_text,
        }
        if self.saved_path is not None:
            out["path"] = str(self.saved_path)
            out["reader_path"] = _reader_path(self.saved_path)
        if self.saved_px is not None:
            out["pixels"] = list(self.saved_px)
        return out

    def save(
        self,
        path: str | Path,
        *,
        scale: float = 2.0,
        embed: bool = True,
        write_spec: bool = False,
        compact: bool = False,
    ) -> dict[str, Any]:
        """Save this poster card as PNG, SVG, PDF, or self-contained HTML."""
        from .export import save_figure

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()

        if suffix in {".html", ".htm"}:
            out.write_text(self.to_html(compact=compact), encoding="utf-8")
            self.saved_path = out.resolve()
            self.saved_px = None
            if write_spec:
                out.with_suffix(".json").write_text(
                    json.dumps(self.to_spec(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            return self.summary()

        dpi = round(self.display_width_px * float(scale) / float(self.fig.get_figwidth()))
        with self.theme.rc_context(self.spec), _GlyphCapture() as glyph_log:
            save_figure(self.fig, out, journal=self.spec, dpi=dpi)
        late = glyph_log.missing()
        if late and not any(i.get("rule") == "glyph_missing" for i in self.issues):
            self.issues.append(_glyph_issue(late))

        self.saved_path = out.resolve()
        if suffix == ".png":
            self.saved_px = (
                round(self.fig.get_figwidth() * dpi),
                round(self.fig.get_figheight() * dpi),
            )
            if embed:
                _embed_png_text(
                    out,
                    {
                        "mintfig:poster": json.dumps(self.to_spec(), ensure_ascii=False),
                        "mintfig:spec": json.dumps(self.to_spec(), ensure_ascii=False),
                        "mintfig:takeaway": self.takeaway,
                        "mintfig:alt_text": self.alt_text,
                    },
                )
        else:
            self.saved_px = None

        if write_spec:
            out.with_suffix(".json").write_text(
                json.dumps(self.to_spec(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return self.summary()

    def _rerender(self, *, style: str) -> PosterCard:
        return poster(
            self.takeaway,
            *[p.to_spec() for p in self.panels.values()],
            kicker=self.kicker,
            subtitle=self.subtitle,
            points=[dict(p) for p in self.points] if self.points else None,
            author=self.author,
            tagline=self.tagline,
            aspect=self.aspect if self.aspect in ASPECT_PRESETS else (self._width_mm, self._height_mm),
            layout=self.layout,
            style=style,
            palette=self.palette,
            accent=self.accent,
            colors=self.colors,
            color_names=self.color_names,
            panel_titles=self.panel_titles,
            strict_claims=self.strict_claims,
        )

    def save_pair(
        self,
        stem_or_dir: str | Path,
        *,
        name: str = "poster",
        repo_prefix: str | None = None,
        light_style: str | None = None,
        dark_style: str = "obsidian",
        scale: float = 2.0,
    ) -> dict[str, Any]:
        """Save ``<stem>_light.png`` + ``<stem>_dark.png`` and return GitHub ``<picture>`` Markdown."""
        import matplotlib.pyplot as plt

        light_path, dark_path = _resolve_pair_paths(stem_or_dir, name=name)
        if light_style is not None:
            resolved_light = light_style
        elif relative_luminance(self.theme.background) < 0.2 or self.theme.name == dark_style:
            resolved_light = "swiss"
        else:
            resolved_light = self.theme.name

        owned_figs: list[Figure] = []
        try:
            if resolved_light == self.theme.name:
                light_card = self
            else:
                light_card = self._rerender(style=resolved_light)
                owned_figs.append(light_card.fig)

            if dark_style == self.theme.name:
                dark_card = self
            else:
                dark_card = self._rerender(style=dark_style)
                owned_figs.append(dark_card.fig)

            light_summary = light_card.save(light_path, scale=scale)
            dark_summary = dark_card.save(dark_path, scale=scale)

            light_ref = _format_ref(light_path, repo_prefix)
            dark_ref = _format_ref(dark_path, repo_prefix)
            alt_escaped = html.escape(light_card.alt_text, quote=True)
            light_ref_escaped = html.escape(light_ref, quote=True)
            dark_ref_escaped = html.escape(dark_ref, quote=True)

            md_lines = [
                f"**{self.takeaway}**",
                "",
                "<picture>",
                f'  <source media="(prefers-color-scheme: dark)" srcset="{dark_ref_escaped}">',
                f'  <source media="(prefers-color-scheme: light)" srcset="{light_ref_escaped}">',
                f'  <img alt="{alt_escaped}" src="{light_ref_escaped}" width="{self.display_width_px}">',
                "</picture>",
            ]
            if self.points:
                md_lines.extend(["", "<details>", "<summary>Key points</summary>", ""])
                for pt in self.points:
                    head = f"**{pt['title']}** — " if pt["title"] else ""
                    md_lines.append(f"- `{pt['index']}` {head}{pt['body']}")
                md_lines.append("</details>")
            markdown = "\n".join(md_lines)

            return {
                "ok": bool(light_summary["ok"] and dark_summary["ok"]),
                "ship": bool(light_summary["ship"] and dark_summary["ship"]),
                "light": str(light_path.resolve()),
                "dark": str(dark_path.resolve()),
                "light_path": str(light_path.resolve()),
                "dark_path": str(dark_path.resolve()),
                "light_ref": light_ref,
                "dark_ref": dark_ref,
                "light_style": resolved_light,
                "dark_style": dark_style,
                "markdown": markdown,
                "light_summary": light_summary,
                "dark_summary": dark_summary,
                "issues": {
                    "light": list(light_summary["issues"]),
                    "dark": list(dark_summary["issues"]),
                },
            }
        finally:
            for fig in owned_figs:
                plt.close(fig)

    def _render_svg_string(self) -> str:
        buf = io.StringIO()
        with self.theme.rc_context(self.spec), _GlyphCapture():
            self.fig.savefig(buf, format="svg")
        raw = buf.getvalue()
        raw = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"^\s*<!DOCTYPE[^>]*>\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*<metadata>.*?</metadata>", "", raw, flags=re.DOTALL)
        # Ensure responsive sizing inside HTML wrappers while preserving viewBox.
        raw = re.sub(
            r"<svg\b([^>]*?)\swidth=\"[^\"]+\"\s+height=\"[^\"]+\"",
            r'<svg\1 style="width:100%;height:auto;display:block;"',
            raw,
            count=1,
        )
        return raw.strip()

    def to_html(self, *, compact: bool = False) -> str:
        """Render a self-contained HTML gallery document embedding the crisp vector poster."""
        svg = self._render_svg_string()
        tokens = _poster_tokens(self.theme)
        is_dark = tokens["is_dark"]
        page_bg = "#0A0C10" if is_dark else "#F4F5F7"
        card_border = "rgba(255,255,255,0.08)" if is_dark else "rgba(11,13,18,0.08)"
        card_shadow = (
            "0 24px 64px rgba(0,0,0,0.45)"
            if is_dark
            else "0 18px 48px rgba(15,23,42,0.08), 0 2px 6px rgba(15,23,42,0.04)"
        )
        title_esc = html.escape(self.takeaway)
        alt_esc = html.escape(self.alt_text, quote=True)
        max_w = self.display_width_px

        if compact:
            return (
                f'<div class="mf-poster" role="img" aria-label="{alt_esc}" '
                f'style="max-width:{max_w}px;margin:0 auto;border-radius:12px;overflow:hidden;'
                f'border:1px solid {card_border};background:{tokens["bg"]};">'
                f"{svg}</div>"
            )

        spec_json = json.dumps(self.to_spec(), indent=2, ensure_ascii=False)
        spec_esc = html.escape(spec_json)
        meta_fg = tokens["meta"]

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 32px 20px;
    background: {page_bg};
    color: {tokens["ink"]};
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 100vh;
  }}
  .mf-poster-stage {{
    width: 100%;
    max-width: {max_w}px;
  }}
  .mf-poster-frame {{
    background: {tokens["bg"]};
    border: 1px solid {card_border};
    border-radius: 14px;
    box-shadow: {card_shadow};
    overflow: hidden;
  }}
  .mf-poster-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    color: {meta_fg};
    padding: 0 4px;
  }}
  .mf-poster-meta details {{
    text-align: right;
  }}
  .mf-poster-meta summary {{
    cursor: pointer;
    user-select: none;
  }}
  .mf-poster-spec {{
    text-align: left;
    margin-top: 10px;
    padding: 12px 14px;
    border-radius: 8px;
    border: 1px solid {card_border};
    background: {tokens["bg"]};
    color: {tokens["ink"]};
    overflow-x: auto;
    font-size: 11px;
    line-height: 1.45;
  }}
</style>
</head>
<body>
  <main class="mf-poster-stage">
    <figure class="mf-poster-frame" role="img" aria-label="{alt_esc}" style="margin:0;">
      {svg}
    </figure>
    <div class="mf-poster-meta">
      <span>mintfig poster · {html.escape(self.aspect)} · {html.escape(self.theme.name)}</span>
      <details>
        <summary>spec</summary>
        <pre class="mf-poster-spec">{spec_esc}</pre>
      </details>
    </div>
  </main>
</body>
</html>
"""

    def to_markdown(self, *, image_ref: str | None = None) -> str:
        """Render a clean Markdown summary of this poster card."""
        lines: list[str] = []
        if self.kicker:
            lines.append(f"`{self.kicker}`")
            lines.append("")
        lines.append(f"### {self.takeaway}")
        if self.subtitle:
            lines.extend(["", self.subtitle])
        if image_ref:
            lines.extend(["", f"![{self.alt_text}]({image_ref})"])
        if self.points:
            lines.append("")
            for pt in self.points:
                head = f"**{pt['title']}** — " if pt["title"] else ""
                lines.append(f"- `{pt['index']}` {head}{pt['body']}")
        footer_parts = [p for p in (self.author, self.tagline) if p]
        if footer_parts:
            lines.extend(["", f"*{' · '.join(footer_parts)}*"])
        return "\n".join(lines)

    def to_text(self, width: int = 72) -> str:
        """Render a crisp plain-text terminal summary of this poster card."""
        w = max(48, min(110, int(width)))
        rule = "─" * w
        lines: list[str] = [rule]
        if self.kicker:
            lines.append(self.kicker.upper())
        lines.append(self.takeaway)
        if self.subtitle:
            lines.append(self.subtitle)
        lines.append(rule)
        for key, panel in self.panels.items():
            prefix = f"[{key}] " if len(self.panels) > 1 else ""
            if panel.title:
                lines.append(f"{prefix}{panel.title}")
            for fact in panel.facts[:3]:
                lines.append(f"  · {fact}")
        if self.points:
            lines.append(rule)
            for pt in self.points:
                head = f"{pt['title']} — " if pt["title"] else ""
                lines.append(f"{pt['index']}  {head}{pt['body']}")
        footer_parts = [p for p in (self.author, self.tagline) if p]
        if footer_parts:
            lines.append(rule)
            lines.append("  ·  ".join(footer_parts))
        lines.append(rule)
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        return self.to_html(compact=True)

    def _repr_png_(self) -> bytes:
        buf = io.BytesIO()
        with self.theme.rc_context(self.spec), _GlyphCapture():
            self.fig.savefig(buf, format="png", dpi=160)
        return buf.getvalue()


# --------------------------------------------------------------------------- #
# Layout & drawing engine
# --------------------------------------------------------------------------- #


def poster(
    takeaway: str,
    *panels: Panel | Mapping[str, Any] | Explanation,
    kicker: str | None = None,
    subtitle: str | None = None,
    points: str | Sequence[Any] | None = None,
    author: str | None = None,
    tagline: str | None = None,
    source: str | None = None,
    note: str | None = None,
    aspect: str | tuple[float, float] = "square",
    layout: Sequence[Sequence[str]] | None = None,
    style: str | Theme = "swiss",
    palette: str | ExplainPalette | None = None,
    accent: str | None = None,
    colors: Mapping[str, str] | None = None,
    color_names: bool = False,
    panel_titles: bool = True,
    strict_claims: bool | None = None,
    out: str | Path | None = None,
) -> PosterCard:
    """Build a Swiss editorial poster card framing 1–4 ``mintfig`` panels.

    Parameters
    ----------
    takeaway:
        Bold headline sentence at the top of the poster.
    panels:
        One to four ``mintfig`` :class:`~mintfig.Panel` instances, JSON panel
        specs, or an existing :class:`~mintfig.Explanation`.
    kicker:
        Optional short uppercase monospace eyebrow label above the headline
        (e.g. ``"TIP / SOLVED ALPHA"`` or ``"BENCHMARK / CHECKOUT"``).
    subtitle:
        Optional 1–3 line editorial deck directly under the headline.
    points:
        Optional bottom numbered takeaway strip (``01``, ``02``, ``03``, up to 4
        columns). Accepts a sequence of ``(title, body)`` tuples, dicts with
        ``title``/``body`` (and optional ``index``), strings, ``"auto"`` to derive
        up to 3 grounded points from panel ``facts``, or ``None`` to omit.
    author:
        Left-aligned quiet footer label (e.g. ``"@handle"`` or team name).
        Falls back to ``source`` when omitted.
    tagline:
        Right-aligned quiet footer label (e.g. ``"Colour mastery, step by step"``).
        Falls back to ``note`` when omitted.
    source, note:
        Convenience aliases for ``author`` (left footer) and ``tagline`` (right
        footer) matching :func:`mintfig.explain`.
    aspect:
        Canvas ratio preset: ``"square"`` (1:1, default), ``"portrait"`` (4:5),
        ``"landscape"`` (16:9), or an explicit ``(width_mm, height_mm)`` tuple.
    layout:
        Optional panel row grid (e.g. ``[["a", "b"]]``). Defaults to
        :func:`mintfig.explain`'s automatic layout.
    style:
        Visual theme name or :class:`~mintfig.themes.Theme` (default ``"swiss"``;
        supports dark themes like ``"obsidian"``, ``"dark"``, ``"pine"``).
    palette:
        Optional explain color palette override.
    accent:
        Optional primary accent hex color override (e.g. ``"#2666EF"``).
    colors:
        Optional pinned entity-to-color-slot mapping.
    color_names:
        Highlight named entities in the headline using their panel color
        (default ``False`` for pure Swiss carbon headlines).
    panel_titles:
        ``False`` drops the title and measure line above each panel, for a hero panel the
        headline and subtitle already describe (default ``True``).
    strict_claims:
        ``True`` blocks ``ship`` when the data contradicts a number in the headline
        (default: the ``MINTFIG_STRICT_CLAIMS`` environment variable, else a warning).
    out:
        If provided, immediately save the poster to this path (PNG/SVG/PDF/HTML).
    """
    if not isinstance(takeaway, str) or not takeaway.strip():
        raise ExplainError(
            "poster() needs a non-empty takeaway headline string.",
            fix_hint='Pass a bold one-sentence takeaway, e.g. poster("Solved alpha keeps brand colour", panel).',
            rule="takeaway_missing",
        )
    takeaway_clean = " ".join(takeaway.split())
    kicker_clean = _clean_text(kicker)
    subtitle_clean = _clean_text(subtitle)
    author_clean = _clean_text(author) or _clean_text(source)
    tagline_clean = _clean_text(tagline) or _clean_text(note)

    built_panels = _resolve_panels_arg(panels)
    aspect_name, width_mm, height_mm, disp_px = _resolve_aspect(aspect)
    norm_points = _normalize_points(points, built_panels)

    try:
        theme = get_theme(style)
    except (TypeError, ValueError) as exc:
        aliases = ", ".join(sorted(THEME_ALIASES))
        raise ExplainError(
            str(exc),
            fix_hint=f"Use one of: {', '.join(THEMES)} (aliases: {aliases}).",
            rule="unknown_style",
        ) from exc

    try:
        theme, palette_name = apply_palette(theme, palette)
    except (TypeError, ValueError) as exc:
        raise ExplainError(
            str(exc),
            fix_hint=f"Use one of: {', '.join(EXPLAIN_PALETTES)}.",
            rule="unknown_palette",
        ) from exc

    try:
        theme, accent_hex = apply_accent(theme, accent)
    except ValueError as exc:
        raise ExplainError(
            str(exc),
            fix_hint="Pass a valid hex/CSS color string such as accent='#2666EF'.",
            rule="invalid_accent",
        ) from exc

    tokens = _poster_tokens(theme)
    pinned = _pinned_colors(colors, theme)
    panel_colors, uniform_color, colour_issues = _colour_registry(built_panels, theme, pinned)
    word_colours = _word_colours(panel_colors, theme) if color_names else {}

    keys = [chr(ord("a") + i) for i in range(len(built_panels))]
    panel_map = dict(zip(keys, built_panels, strict=True))
    panel_color_map = dict(zip(keys, panel_colors, strict=True))
    rows = _validate_layout(layout, keys) if layout is not None else _auto_layout(keys)

    issues: list[dict[str, Any]] = []
    issues.extend(
        _latex_issues(
            (kicker_clean, takeaway_clean, subtitle_clean, author_clean, tagline_clean),
            panel_map,
        )
    )
    issues.extend(colour_issues)

    spec = get_spec("screen")
    is_landscape = height_mm < width_mm * 0.78

    with theme.rc_context(spec), _GlyphCapture() as glyph_log:
        measure = _Measure(theme)
        raw_sans = _installed_font_stack(
            theme.body_family or EDITORIAL_SANS_FONTS, require_bold=True
        )
        raw_title = _installed_font_stack(
            theme.title_family or EDITORIAL_SANS_FONTS, require_bold=(theme.sketch is None)
        )
        # Keep primary bold-capable family + DejaVu Sans glyph fallback to avoid findfont
        # bold warnings if a single-weight-only font (e.g. Inter-Regular) sits mid-stack.
        sans_family = [raw_sans[0], *([f for f in ("DejaVu Sans",) if f != raw_sans[0]])]
        title_family = [raw_title[0], *([f for f in ("DejaVu Sans",) if f != raw_title[0]])]
        # A theme with a handwritten face pens its kicker; the others set it in mono capitals.
        hand = hand_text(theme)
        mono_family = hand.get("fontfamily") or _installed_font_stack(EDITORIAL_MONO_FONTS, require_bold=False)

        # Architectural Swiss margins (proportional to canvas size)
        margin_x = round(width_mm * 0.064, 2)
        margin_top = round(height_mm * (0.062 if not is_landscape else 0.068), 2)
        margin_bot = round(height_mm * (0.048 if not is_landscape else 0.056), 2)
        content_mm = width_mm - 2.0 * margin_x
        content_pt = content_mm / PT_TO_MM

        # Scale typography gently for wider landscape canvases while keeping >= 11 px everywhere.
        px_per_pt = disp_px / (width_mm / 25.4 * 72.0)
        min_legible_pt = math.ceil((MIN_TEXT_PX + 0.5) / px_per_pt * 10.0) / 10.0

        kicker_pt = max(min_legible_pt, 7.8 if theme.hand_family is None else 11.0)
        subtitle_pt = max(min_legible_pt + 1.0, 9.6 if not is_landscape else 9.2)
        point_idx_pt = max(min_legible_pt, 7.6)
        point_title_pt = max(min_legible_pt + 0.8, 9.2 if not is_landscape else 8.8)
        point_body_pt = max(min_legible_pt + 0.2, 8.2 if not is_landscape else 7.9)
        footer_pt = max(min_legible_pt, 7.8)

        sizes = _Sizes(
            scale=1.0,
            title=max(10.0, subtitle_pt + 0.4),
            body=max(min_legible_pt + 0.8, 8.8),
            small=max(min_legible_pt + 0.2, 8.0),
            foot=max(min_legible_pt, 7.6),
            density="regular",
        )

        def _line_mm(pt: float, factor: float = _LINE) -> float:
            return pt * factor * PT_TO_MM

        # 1. Measure Header (Kicker + Headline + Subtitle)
        kicker_display = kicker_clean.upper() if kicker_clean and theme.hand_family is None else kicker_clean
        kicker_lines = (
            _wrap_capped(
                measure,
                kicker_display,
                content_pt,
                kicker_pt,
                "normal",
                max_lines=1,
                ellipsis=theme.ellipsis,
            )
            if kicker_display
            else []
        )
        # The headline is the poster's largest type: take the biggest size whose balanced
        # lines fit the measure and stay within their share of the canvas height.
        max_hl_lines = 2 if is_landscape else 3
        headline_cap_mm = height_mm * (0.17 if is_landscape else 0.15)
        headline_lines: list[str] = []
        for cand_pt in _HEADLINE_PTS:
            headline_pt = cand_pt
            headline_lines = measure.wrap(
                takeaway_clean, content_pt, cand_pt, theme.title_weight, family=title_family, balance=True, bind=True
            )
            if (
                len(headline_lines) <= max_hl_lines
                and len(headline_lines) * _line_mm(cand_pt, 1.19) <= headline_cap_mm
            ):
                break
        if len(headline_lines) > max_hl_lines:
            headline_lines = _wrap_capped(
                measure,
                takeaway_clean,
                content_pt,
                headline_pt,
                theme.title_weight,
                max_lines=max_hl_lines,
                ellipsis=theme.ellipsis,
            )

        # Subtitle uses ~88% width for clean editorial measure (matches reference poster).
        sub_measure_pt = content_pt * (0.90 if not is_landscape else 0.84)
        subtitle_lines = (
            _wrap_capped(
                measure,
                subtitle_clean,
                sub_measure_pt,
                subtitle_pt,
                "normal",
                max_lines=2 if is_landscape else 3,
                ellipsis=theme.ellipsis,
            )
            if subtitle_clean
            else []
        )
        # Same number of lines, evenly filled: no orphaned last word.
        if subtitle_clean and " ".join(subtitle_lines) == subtitle_clean:
            subtitle_lines = measure.wrap(
                subtitle_clean, sub_measure_pt, subtitle_pt, family=sans_family, balance=True, bind=True
            )

        kicker_h = (len(kicker_lines) * _line_mm(kicker_pt, 1.25) + 2.4) if kicker_lines else 0.0
        headline_h = len(headline_lines) * _line_mm(headline_pt, 1.19)
        subtitle_gap = 3.4 if subtitle_lines else 0.0
        subtitle_h = len(subtitle_lines) * _line_mm(subtitle_pt, 1.42) if subtitle_lines else 0.0
        header_bottom_mm = margin_top + kicker_h + headline_h + subtitle_gap + subtitle_h

        # 2. Measure Footer (dual-corner left author / right tagline)
        has_footer = bool(author_clean or tagline_clean)
        # A long credit wraps beside the tagline instead of running under it.
        tag_pt = measure.width_pt(tagline_clean, footer_pt, family=sans_family) if tagline_clean else 0.0
        author_lines = (
            measure.wrap(
                author_clean, max(content_pt - tag_pt - 14.0, content_pt * 0.45), footer_pt,
                family=sans_family, balance=True,
            )
            if author_clean
            else []
        )
        footer_h = max(1, len(author_lines)) * _line_mm(footer_pt, 1.30) if has_footer else 0.0
        footer_top_mm = height_mm - margin_bot - footer_h

        # 3. Measure Bottom Numbered Takeaway Strip (01 / 02 / 03)
        point_layouts: list[dict[str, Any]] = []
        points_h = 0.0
        points_gap_above_footer = (9.5 if not is_landscape else 5.2) if (norm_points and has_footer) else 0.0
        if norm_points:
            n_pts = len(norm_points)
            col_gap = 8.5 if n_pts <= 3 else 6.0
            col_w = (content_mm - col_gap * (n_pts - 1)) / n_pts
            col_pt = col_w / PT_TO_MM
            max_col_h = 0.0
            for i, pt in enumerate(norm_points):
                t_lines = (
                    _wrap_capped(
                        measure,
                        pt["title"],
                        col_pt,
                        point_title_pt,
                        "bold",
                        max_lines=2,
                        ellipsis=theme.ellipsis,
                    )
                    if pt["title"]
                    else []
                )
                b_lines = (
                    _wrap_capped(
                        measure,
                        pt["body"],
                        col_pt,
                        point_body_pt,
                        "normal",
                        max_lines=2 if is_landscape else 3,
                        ellipsis=theme.ellipsis,
                    )
                    if pt["body"]
                    else []
                )
                col_h = _line_mm(point_idx_pt, 1.15) + 1.5
                if t_lines:
                    col_h += len(t_lines) * _line_mm(point_title_pt, 1.22) + (1.2 if b_lines else 0.0)
                if b_lines:
                    col_h += len(b_lines) * _line_mm(point_body_pt, 1.38)
                max_col_h = max(max_col_h, col_h)
                point_layouts.append(
                    {
                        "x": margin_x + i * (col_w + col_gap),
                        "w": col_w,
                        "index": pt["index"],
                        "title_lines": t_lines,
                        "body_lines": b_lines,
                    }
                )
            points_h = max_col_h

        points_top_mm = footer_top_mm - points_gap_above_footer - points_h

        # 4. Compute Hero Zone (generous whitespace above & below, vertically centered!)
        hero_pad_top = 7.0 if not is_landscape else 4.8
        hero_pad_bot = 7.0 if not is_landscape else 4.8
        hero_zone_top = header_bottom_mm + hero_pad_top
        hero_zone_bot = points_top_mm - hero_pad_bot
        hero_avail_mm = max(28.0, hero_zone_bot - hero_zone_top)

        # Measure each panel row's natural height + panel header lines
        col_gap_mm = _COL_GAP_MM
        row_gap_mm = _ROW_GAP_MM
        row_plans: list[dict[str, Any]] = []
        panel_meta: dict[str, dict[str, Any]] = {}

        for row in rows:
            # Group adjacent repeated keys (same span semantics as mint.explain)
            spans: list[tuple[str, int]] = []
            for k in row:
                if spans and spans[-1][0] == k:
                    spans[-1] = (k, spans[-1][1] + 1)
                else:
                    spans.append((k, 1))
            total_slots = sum(span for _, span in spans)
            n_cells = len(spans)
            cell_unit_mm = (content_mm - col_gap_mm * (n_cells - 1)) / total_slots

            row_head_mm = 0.0
            row_plot_mm = 0.0
            cells: list[dict[str, Any]] = []
            x_cursor = margin_x
            for k, span in spans:
                cell_w = cell_unit_mm * span
                cell_pt = cell_w / PT_TO_MM
                pnl = panel_map[k]
                head_lines = (
                    measure.wrap(pnl.title, cell_pt, sizes.body, "bold", family=sans_family)
                    if pnl.title and panel_titles
                    else []
                )
                inline_unit = (
                    theme.inline_y_ticks
                    and pnl.kind == "trend"
                    and not pnl.spec.get("facet")
                    and not pnl.spec.get("log")
                    and bool(pnl.unit)
                )
                m_text = (
                    pnl.label
                    if inline_unit
                    else _measure_text(pnl.label, pnl.unit)
                )
                if pnl.measure_note:
                    m_text = f"{m_text}; {pnl.measure_note}" if m_text else pnl.measure_note
                m_lines = (
                    measure.wrap(m_text, cell_pt, sizes.small, family=sans_family)
                    if m_text and panel_titles
                    else []
                )
                h_mm = len(head_lines) * _line_mm(sizes.body, 1.22) + len(m_lines) * _line_mm(
                    sizes.small, 1.22
                )
                if h_mm:
                    h_mm += 2.0
                nat_plot_mm = float(pnl._height_mm(cell_w, measure, sizes, theme))
                row_head_mm = max(row_head_mm, h_mm)
                row_plot_mm = max(row_plot_mm, nat_plot_mm)
                cell_info = {
                    "key": k,
                    "panel": pnl,
                    "x": x_cursor,
                    "w": cell_w,
                    "head_lines": head_lines,
                    "measure_text": m_text,
                    "measure_lines": m_lines,
                    "head_mm": h_mm,
                }
                cells.append(cell_info)
                panel_meta[k] = cell_info
                x_cursor += cell_w + col_gap_mm

            row_plans.append(
                {
                    "cells": cells,
                    "head_mm": row_head_mm,
                    "plot_mm": row_plot_mm,
                }
            )

        total_heads_mm = sum(r["head_mm"] for r in row_plans) + row_gap_mm * max(0, len(row_plans) - 1)
        total_nat_plots_mm = sum(r["plot_mm"] for r in row_plans)
        avail_plots_mm = max(20.0, hero_avail_mm - total_heads_mm)

        # Compress panels taller than the hero zone; otherwise grow them into it.
        if total_nat_plots_mm > avail_plots_mm:
            plot_scale = avail_plots_mm / max(total_nat_plots_mm, 1e-6)
        else:
            # Panels that stretch (lines, scatters, iconic forms) own the whole hero zone.
            # Bar-like panels keep a pitch the eye can follow, so their growth is capped.
            stretchy = any(cell["panel"].stretch for rp in row_plans for cell in rp["cells"])
            target_fill = (
                avail_plots_mm if stretchy else min(avail_plots_mm, total_nat_plots_mm * _MAX_BAR_GROWTH)
            )
            plot_scale = max(1.0, target_fill / max(total_nat_plots_mm, 1e-6))

        for rp in row_plans:
            rp["final_plot_mm"] = max(18.0, rp["plot_mm"] * plot_scale)

        hero_used_mm = total_heads_mm + sum(r["final_plot_mm"] for r in row_plans)
        # Vertically center the hero block inside the available hero zone!
        hero_start_mm = hero_zone_top + max(0.0, (hero_avail_mm - hero_used_mm) * 0.46)

        # 5. Create Figure & Render
        fig = Figure(figsize=(mm_to_in(width_mm), mm_to_in(height_mm)), facecolor=tokens["bg"])
        FigureCanvasAgg(fig)
        px_per_mm = float(fig.dpi) / 25.4

        def _fx(x_mm: float) -> float:
            return x_mm / width_mm

        def _fy(y_mm: float) -> float:
            return 1.0 - y_mm / height_mm

        # Render Header
        cursor = margin_top
        if kicker_lines:
            for line in kicker_lines:
                k_art = fig.text(
                    _fx(margin_x),
                    _fy(cursor),
                    _plain(line, theme),
                    ha="left",
                    va="top",
                    fontsize=kicker_pt,
                    fontweight=hand.get("fontweight", "normal"),
                    fontfamily=mono_family,
                    color=tokens["meta"] if theme.hand_family is None else theme.accent_colors[1],
                )
                k_art._mintfig_kicker = True  # type: ignore[attr-defined]
                cursor += _line_mm(kicker_pt, 1.25)
            cursor += 2.4

        for line in headline_lines:
            if word_colours:
                runs = _name_runs(line, word_colours)
                _text_line(
                    fig,
                    margin_x,
                    cursor,
                    runs,
                    width_mm,
                    height_mm,
                    fontsize=headline_pt,
                    fontweight=theme.title_weight,
                    default_color=tokens["ink"],
                    measure=measure,
                    theme=theme,
                    family=title_family,
                )
            else:
                fig.text(
                    _fx(margin_x),
                    _fy(cursor),
                    _plain(line, theme),
                    ha="left",
                    va="top",
                    fontsize=headline_pt,
                    fontweight=theme.title_weight,
                    fontfamily=title_family,
                    color=tokens["ink"],
                )
            cursor += _line_mm(headline_pt, 1.19)

        if subtitle_lines:
            cursor += subtitle_gap
            for line in subtitle_lines:
                fig.text(
                    _fx(margin_x),
                    _fy(cursor),
                    _plain(line, theme),
                    ha="left",
                    va="top",
                    fontsize=subtitle_pt,
                    fontweight="normal",
                    fontfamily=sans_family,
                    color=tokens["muted"],
                )
                cursor += _line_mm(subtitle_pt, 1.42)

        # Render Hero Panels
        axes_map: dict[str, Axes] = {}
        panel_cursor = hero_start_mm
        for r_idx, rp in enumerate(row_plans):
            row_head = rp["head_mm"]
            row_plot = rp["final_plot_mm"]
            for cell in rp["cells"]:
                k = cell["key"]
                pnl: Panel = cell["panel"]
                cx = cell["x"]
                cw = cell["w"]

                y_head = panel_cursor
                for h_line in cell["head_lines"]:
                    fig.text(
                        _fx(cx),
                        _fy(y_head),
                        _plain(h_line, theme),
                        ha="left",
                        va="top",
                        fontsize=sizes.body,
                        fontweight="bold",
                        fontfamily=sans_family,
                        color=tokens["ink"],
                    )
                    y_head += _line_mm(sizes.body, 1.22)
                for m_line in cell["measure_lines"]:
                    fig.text(
                        _fx(cx),
                        _fy(y_head + 0.15),
                        _plain(m_line, theme),
                        ha="left",
                        va="top",
                        fontsize=sizes.small,
                        fontfamily=sans_family,
                        color=tokens["muted"],
                    )
                    y_head += _line_mm(sizes.small, 1.22)

                plot_top = panel_cursor + row_head
                rect = Bbox.from_extents(
                    cx * px_per_mm,
                    (height_mm - plot_top - row_plot) * px_per_mm,
                    (cx + cw) * px_per_mm,
                    (height_mm - plot_top) * px_per_mm,
                )
                ctx = _Ctx(
                    fig=fig,
                    sizes=sizes,
                    key=k,
                    cell_width_mm=cw,
                    measure=measure,
                    theme=theme,
                    measure_label=cell["measure_text"] or "(see measure_unnamed)",
                    colors=panel_color_map[k],
                    uniform_color=uniform_color,
                    takeaway=takeaway_clean,
                )
                ax = ctx.tag(fig.add_axes([0.1, 0.1, 0.5, 0.5]))
                _fit_axes(fig, ax, rect)
                finish = pnl._draw(ctx, ax)
                frames = pnl._frames(ctx, ax, rect) if pnl._frames else [(ax, rect)]
                for frame_ax, frame_rect in frames:
                    _fit_axes(fig, frame_ax, frame_rect)
                if callable(finish):
                    finish()
                for extra in ctx.finishers:
                    extra()
                which = _TICK_AXES.get(pnl.kind, "")
                if which:
                    for frame_ax, _ in frames:
                        _fit_ticks(fig, frame_ax, which)

                issues.extend({**iss, "panel": k} for iss in (*pnl.issues, *ctx.issues))
                axes_map[k] = frames[0][0]

            panel_cursor += row_head + row_plot + (row_gap_mm if r_idx < len(row_plans) - 1 else 0.0)

        # Render Bottom 01 / 02 / 03 Numbered Takeaway Strip (borderless Swiss grid)
        for pl in point_layouts:
            px_mm = pl["x"]
            y_pt = points_top_mm
            fig.text(
                _fx(px_mm),
                _fy(y_pt),
                _plain(pl["index"], theme),
                ha="left",
                va="top",
                fontsize=point_idx_pt,
                fontweight=hand.get("fontweight", "normal"),
                fontfamily=mono_family,
                color=tokens["meta"],
            )
            y_pt += _line_mm(point_idx_pt, 1.15) + 1.5
            for t_line in pl["title_lines"]:
                fig.text(
                    _fx(px_mm),
                    _fy(y_pt),
                    _plain(t_line, theme),
                    ha="left",
                    va="top",
                    fontsize=point_title_pt,
                    fontweight="bold",
                    fontfamily=sans_family,
                    color=tokens["ink"],
                )
                y_pt += _line_mm(point_title_pt, 1.22)
            if pl["title_lines"] and pl["body_lines"]:
                y_pt += 1.2
            for b_line in pl["body_lines"]:
                fig.text(
                    _fx(px_mm),
                    _fy(y_pt),
                    _plain(b_line, theme),
                    ha="left",
                    va="top",
                    fontsize=point_body_pt,
                    fontweight="normal",
                    fontfamily=sans_family,
                    color=tokens["muted"],
                )
                y_pt += _line_mm(point_body_pt, 1.38)

        # Render Quiet Dual-Corner Footer
        if has_footer:
            for line_no, author_line in enumerate(author_lines):
                fig.text(
                    _fx(margin_x),
                    _fy(footer_top_mm + line_no * _line_mm(footer_pt, 1.30)),
                    _plain(author_line, theme),
                    ha="left",
                    va="top",
                    fontsize=footer_pt,
                    fontweight="normal",
                    fontfamily=sans_family,
                    color=tokens["meta"],
                )
            if tagline_clean:
                fig.text(
                    _fx(width_mm - margin_x),
                    _fy(footer_top_mm),
                    _plain(tagline_clean, theme),
                    ha="right",
                    va="top",
                    fontsize=footer_pt,
                    fontweight="normal",
                    fontfamily=sans_family,
                    color=tokens["meta"],
                )

        pin_text_fonts(fig)

        result = PosterCard(
            fig=fig,
            spec=spec,
            theme=theme,
            palette=palette_name,
            accent=accent_hex if accent is not None else None,
            takeaway=takeaway_clean,
            kicker=kicker_clean,
            subtitle=subtitle_clean,
            author=author_clean,
            tagline=tagline_clean,
            points=norm_points,
            panels=panel_map,
            axes=axes_map,
            layout=rows,
            aspect=aspect_name,
            width_mm=width_mm,
            height_mm=height_mm,
            display_width_px=disp_px,
            colors=dict(colors) if colors else None,
            color_names=bool(color_names),
            panel_titles=bool(panel_titles),
            issues=issues,
        )

        # Visual & legibility self-audit
        if result.min_text_px < MIN_TEXT_PX:
            issues.append(
                _issue(
                    "small_at_chat_size",
                    "warning",
                    f"The smallest text is {result.min_text_px:.1f} px when shown "
                    f"{result.display_width_px} px wide (floor {MIN_TEXT_PX:.0f} px).",
                    "Use aspect='square', 'portrait', or 'landscape' with concise labels.",
                )
            )

        missing = _missing_glyphs(fig)
        for ch in glyph_log.missing():
            missing.setdefault(ch, "")
        if missing:
            issues.append(_glyph_issue(missing))

        from .audit import audit_figure, audit_to_issues

        audit = audit_figure(fig, allow_ascii_minus=(theme.minus_sign == "-"))
        existing_rules = {str(i.get("rule", "")) for i in issues}
        issues.extend(audit_to_issues(audit, existing_rules=existing_rules))

        from .epistemic import audit_epistemic

        # The headline answers to the data here exactly as it does in explain().
        issues.extend(audit_epistemic(takeaway_clean, panel_map, strict_claims=strict_claims))
        result.strict_claims = strict_claims
        result.advisories = [i for i in issues if i["rule"] in _ADVISORY_RULES]
        issues[:] = [i for i in issues if i["rule"] not in _ADVISORY_RULES]

    if out is not None:
        result.save(out)
    return result


# --------------------------------------------------------------------------- #
# JSON & CLI helpers
# --------------------------------------------------------------------------- #


def poster_from_json(spec_dict: Mapping[str, Any] | str | Path) -> PosterCard:
    """Build a :class:`PosterCard` from a JSON spec mapping, JSON file path, or mintfig PNG."""
    data: Mapping[str, Any]
    if isinstance(spec_dict, (str, Path)):
        p = Path(spec_dict)
        if p.suffix.lower() == ".png":
            exp = load(p)
            return exp.to_poster()
        raw = p.read_text(encoding="utf-8")
        loaded = json.loads(raw)
        if not isinstance(loaded, Mapping):
            raise ExplainError(
                f"Poster JSON file {p} must contain a JSON object.",
                fix_hint="Run `mintfig poster --example` to see a valid poster spec.",
                rule="poster_spec_invalid",
            )
        data = loaded
    elif isinstance(spec_dict, Mapping):
        data = spec_dict
    else:
        raise ExplainError(
            f"poster_from_json() expected a dict or file path, got {type(spec_dict).__name__}.",
            fix_hint="Pass a JSON spec dict or path to a .json file.",
            rule="poster_spec_invalid",
        )

    takeaway = data.get("takeaway")
    if not isinstance(takeaway, str) or not takeaway.strip():
        raise ExplainError(
            "Poster JSON spec requires a non-empty 'takeaway' string.",
            fix_hint='Add "takeaway": "One-sentence headline" to the spec.',
            rule="takeaway_missing",
        )

    raw_panels = data.get("panels")
    if raw_panels is None and "panel" in data:
        raw_panels = [data["panel"]]
    if not isinstance(raw_panels, Sequence) or isinstance(raw_panels, (str, bytes)) or not raw_panels:
        raise ExplainError(
            "Poster JSON spec requires a non-empty 'panels' list (or single 'panel' dict).",
            fix_hint='Pass "panels": [{"kind": "compare", ...}].',
            rule="poster_no_panels",
        )

    aspect_val = data.get("aspect", "square")
    if isinstance(aspect_val, list) and len(aspect_val) == 2:
        aspect_arg: str | tuple[float, float] = (float(aspect_val[0]), float(aspect_val[1]))
    else:
        aspect_arg = aspect_val

    return poster(
        takeaway,
        *raw_panels,
        kicker=data.get("kicker"),
        subtitle=data.get("subtitle"),
        points=data.get("points"),
        author=data.get("author"),
        tagline=data.get("tagline"),
        source=data.get("source"),
        note=data.get("note"),
        aspect=aspect_arg,
        layout=data.get("layout"),
        style=data.get("style", "swiss"),
        palette=data.get("palette"),
        accent=data.get("accent"),
        colors=data.get("colors"),
        color_names=bool(data.get("color_names", False)),
        panel_titles=bool(data.get("panel_titles", True)),
        strict_claims=data.get("strict_claims"),
    )


def cli_poster(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``mintfig poster``."""
    parser = argparse.ArgumentParser(
        prog="mintfig poster",
        description="Render a Swiss editorial poster card from a JSON spec or saved mintfig PNG.",
    )
    parser.add_argument(
        "spec",
        nargs="?",
        help="Path to a poster/explain JSON spec file, saved mintfig PNG, or '-' for stdin.",
    )
    parser.add_argument("--out", "-o", help="Output file path (.png, .svg, .pdf, or .html).")
    parser.add_argument(
        "--aspect",
        default=None,
        help="Canvas aspect ratio: square (1:1, default), portrait (4:5), or landscape (16:9).",
    )
    parser.add_argument("--style", default=None, help="Visual theme (default: swiss; e.g. obsidian, dark).")
    parser.add_argument("--palette", default=None, help="Explain color palette override.")
    parser.add_argument("--accent", default=None, help="Primary accent hex color override (e.g. #2666EF).")
    parser.add_argument("--kicker", default=None, help="Uppercase monospace eyebrow label override.")
    parser.add_argument("--subtitle", default=None, help="Subtitle / deck override.")
    parser.add_argument("--author", default=None, help="Left footer author / handle override.")
    parser.add_argument("--tagline", default=None, help="Right footer tagline override.")
    parser.add_argument(
        "--points-auto",
        action="store_true",
        help="Auto-derive up to 3 numbered 01/02/03 takeaways from computed panel facts.",
    )
    parser.add_argument(
        "--pair",
        action="store_true",
        help="Save both light and dark PNGs (<stem>_light.png & <stem>_dark.png) and print GitHub <picture> Markdown.",
    )
    parser.add_argument(
        "--dark-style",
        default="obsidian",
        help="Dark theme for --pair (default: obsidian).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Retina pixel scale factor for PNG output (default: 2.0).",
    )
    parser.add_argument("--write-spec", action="store_true", help="Write companion .json spec file.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON summary to stdout.")
    parser.add_argument(
        "--example",
        action="store_true",
        help="Print a complete example poster JSON spec to stdout and exit.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.example:
        print(json.dumps(EXAMPLE_POSTER_SPEC, indent=2, ensure_ascii=False))
        return 0

    if not args.spec:
        parser.print_help()
        return 2

    try:
        if args.spec == "-":
            spec_data: dict[str, Any] = json.loads(sys.stdin.read())
        else:
            p = Path(args.spec)
            if p.suffix.lower() == ".png":
                exp = load(p)
                spec_data = exp.to_spec()
            else:
                spec_data = json.loads(p.read_text(encoding="utf-8"))

        if not isinstance(spec_data, dict):
            raise ExplainError("Input spec must be a JSON object.")

        # Apply CLI overrides cleanly
        if args.aspect is not None:
            spec_data["aspect"] = args.aspect
        if args.style is not None:
            spec_data["style"] = args.style
        elif "style" not in spec_data:
            spec_data["style"] = "swiss"
        if args.palette is not None:
            spec_data["palette"] = args.palette
        if args.accent is not None:
            spec_data["accent"] = args.accent
        if args.kicker is not None:
            spec_data["kicker"] = args.kicker
        if args.subtitle is not None:
            spec_data["subtitle"] = args.subtitle
        if args.author is not None:
            spec_data["author"] = args.author
        if args.tagline is not None:
            spec_data["tagline"] = args.tagline
        if args.points_auto:
            spec_data["points"] = "auto"

        card_obj = poster_from_json(spec_data)

        if args.pair:
            target_out = args.out or "poster"
            res = card_obj.save_pair(
                target_out,
                dark_style=args.dark_style,
                scale=args.scale,
            )
            if args.as_json:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print(res["markdown"])
            return 0 if res["ship"] else 1

        if args.out:
            summ = card_obj.save(args.out, scale=args.scale, write_spec=args.write_spec)
        else:
            summ = card_obj.summary()

        if args.as_json:
            print(json.dumps(summ, indent=2, ensure_ascii=False))
        else:
            print(card_obj.to_text())
            if args.out:
                print(f"Saved poster -> {summ.get('path')}")
        return 0 if summ["ship"] else 1
    except (ExplainError, OSError, ValueError, json.JSONDecodeError) as exc:
        if args.as_json:
            payload: dict[str, Any] = {"ok": False, "ship": False, "error": str(exc)}
            if isinstance(exc, ExplainError) and exc.fix_hint:
                payload["fix_hint"] = exc.fix_hint
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
            if isinstance(exc, ExplainError) and exc.fix_hint:
                print(f"hint: {exc.fix_hint}", file=sys.stderr)
        return 2
