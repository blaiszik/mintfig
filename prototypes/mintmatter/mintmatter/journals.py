"""Journal profiles and one-argument transformation for chemistry & materials journals.

Supports: ``nature`` (Nature / Nature Materials / Nature Energy / Nature Catalysis),
``science`` (Science / Science Advances), ``jacs`` (JACS / ACS Nano / Chem. Mater.),
``adv_mater`` (Advanced Materials / Angew. Chem.), ``rsc`` (EES / Chem. Sci. / JMCA),
and ``prb`` (Phys. Rev. B / PRL / PRX).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import mintfig as mint
from mintfig.specs import JOURNALS as MINTFIG_JOURNALS, JournalSpec

TagFormat = Literal["lower", "upper", "paren_lower"]


@dataclass(frozen=True)
class JournalProfile:
    """Complete publisher geometry, panel-tag convention, and default surface style."""

    name: str
    display_name: str
    spec: JournalSpec
    default_style: str
    tag_format: TagFormat
    default_dpi: int = 500
    notes: str = ""


MATTER_JOURNALS: dict[str, JournalProfile] = {
    "nature": JournalProfile(
        name="nature",
        display_name="Nature Portfolio (Nature Materials / Energy / Catalysis)",
        spec=MINTFIG_JOURNALS["nature"],
        default_style="prism",
        tag_format="lower",
        default_dpi=500,
        notes="89 mm single / 120 mm 1.5-col / 183 mm double; bold lowercase tags a, b",
    ),
    "science": JournalProfile(
        name="science",
        display_name="Science (AAAS)",
        spec=MINTFIG_JOURNALS["science"],
        default_style="paper",
        tag_format="upper",
        default_dpi=600,
        notes="55 mm single / 120 mm 2-col / 184 mm full; bold uppercase tags A, B",
    ),
    "jacs": JournalProfile(
        name="jacs",
        display_name="JACS / ACS (Chem. Mater., ACS Nano, ACS Energy Lett.)",
        spec=JournalSpec(
            name="jacs",
            display_name="JACS (ACS)",
            widths_mm={"single": 82.5, "mid": 127.0, "double": 177.8, "full": 177.8},
            max_height_mm=210.0,
            max_page_height_mm=240.0,
            font_family=("Helvetica", "Arial", "DejaVu Sans"),
            font_min_pt=5.0,
            font_max_pt=8.0,
            body_pt=7.0,
            tick_pt=6.5,
            legend_pt=6.5,
            panel_label_pt=8.5,
            panel_label_case="lower",
            dpi_photo=300,
            dpi_combo=600,
            dpi_line=1200,
            default_palette="nature",
        ),
        default_style="monograph",
        tag_format="paren_lower",
        default_dpi=600,
        notes="82.5 mm (3.25 in) single / 177.8 mm (7.0 in) double; tags (a), (b)",
    ),
    "adv_mater": JournalProfile(
        name="adv_mater",
        display_name="Advanced Materials (Wiley / Angew. Chem.)",
        spec=JournalSpec(
            name="adv_mater",
            display_name="Advanced Materials (Wiley)",
            widths_mm={"single": 86.0, "mid": 125.0, "double": 180.0, "full": 180.0},
            max_height_mm=220.0,
            max_page_height_mm=245.0,
            font_family=("Helvetica", "Arial", "DejaVu Sans"),
            font_min_pt=5.5,
            font_max_pt=8.0,
            body_pt=7.0,
            tick_pt=6.5,
            legend_pt=6.5,
            panel_label_pt=8.5,
            panel_label_case="lower",
            dpi_photo=300,
            dpi_combo=600,
            dpi_line=1200,
            default_palette="nature",
        ),
        default_style="folio",
        tag_format="lower",
        default_dpi=600,
        notes="86 mm single / 180 mm double; editorial serif headline + bold lowercase tags",
    ),
    "rsc": JournalProfile(
        name="rsc",
        display_name="Royal Society of Chemistry (EES / Chem. Sci. / JMCA)",
        spec=JournalSpec(
            name="rsc",
            display_name="RSC Journals",
            widths_mm={"single": 83.0, "mid": 125.0, "double": 171.0, "full": 171.0},
            max_height_mm=220.0,
            max_page_height_mm=233.0,
            font_family=("Helvetica", "Arial", "DejaVu Sans"),
            font_min_pt=5.5,
            font_max_pt=8.0,
            body_pt=7.0,
            tick_pt=6.5,
            legend_pt=6.5,
            panel_label_pt=8.5,
            panel_label_case="lower",
            dpi_photo=300,
            dpi_combo=600,
            dpi_line=1200,
            default_palette="nature",
        ),
        default_style="nordic",
        tag_format="lower",
        default_dpi=600,
        notes="83 mm single / 171 mm double; clean cool-slate Nordic styling",
    ),
    "prb": JournalProfile(
        name="prb",
        display_name="Physical Review B / PRL (APS)",
        spec=JournalSpec(
            name="prb",
            display_name="APS (PRB / PRL)",
            widths_mm={"single": 86.0, "mid": 128.0, "double": 178.0, "full": 178.0},
            max_height_mm=210.0,
            max_page_height_mm=235.0,
            font_family=("Helvetica", "Arial", "DejaVu Sans"),
            font_min_pt=5.5,
            font_max_pt=8.0,
            body_pt=7.0,
            tick_pt=6.5,
            legend_pt=6.5,
            panel_label_pt=8.5,
            panel_label_case="lower",
            dpi_photo=300,
            dpi_combo=600,
            dpi_line=1200,
            default_palette="nature",
        ),
        default_style="editorial",
        tag_format="paren_lower",
        default_dpi=600,
        notes="86 mm single / 178 mm double; tags (a), (b)",
    ),
}

JOURNAL_ALIASES: dict[str, str] = {
    "nature_materials": "nature",
    "nature_energy": "nature",
    "nature_catalysis": "nature",
    "npg": "nature",
    "acs": "jacs",
    "chem_mater": "jacs",
    "acs_nano": "jacs",
    "wiley": "adv_mater",
    "angew": "adv_mater",
    "am": "adv_mater",
    "ees": "rsc",
    "chem_sci": "rsc",
    "aps": "prb",
    "prl": "prb",
}


def get_journal(name: str) -> JournalProfile:
    """Resolve a journal profile name or alias (e.g. 'jacs', 'adv_mater', 'nature', 'science')."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = JOURNAL_ALIASES.get(key, key)
    if key not in MATTER_JOURNALS:
        valid = ", ".join(sorted(MATTER_JOURNALS))
        raise ValueError(f"Unknown journal {name!r}. Valid journals: {valid}")
    return MATTER_JOURNALS[key]


def _apply_panel_tag_format(exp: mint.Explanation, tag_format: TagFormat) -> None:
    """Restyle ``mint.explain`` panel tag artists ('a', 'b', ...) to match publisher rules."""
    if tag_format == "lower":
        return
    for txt in exp.fig.texts:
        raw = txt.get_text().strip()
        if len(raw) == 1 and "a" <= raw <= "h" and txt.get_fontweight() in ("bold", 700, "semibold"):
            if tag_format == "upper":
                txt.set_text(raw.upper())
            elif tag_format == "paren_lower":
                txt.set_text(f"({raw})")
                tx, ty = txt.get_position()
                # Nudge the companion panel title slightly right so '(a)' never crowds it
                for other in exp.fig.texts:
                    if other is txt:
                        continue
                    ox, oy = other.get_position()
                    if abs(oy - ty) < 0.008 and 0.004 < (ox - tx) < 0.045:
                        other.set_position((ox + 0.011, oy))


def render(
    takeaway: str,
    *panels: Any,
    journal: str | None = None,
    columns: str = "double",
    style: str | None = None,
    palette: str | None = None,
    width: str | None = None,
    kicker: str | None = None,
    subtitle: str | None = None,
    source: str | None = None,
    layout: Sequence[Sequence[str]] | None = None,
    density: str = "regular",
) -> mint.Explanation:
    """Render any ``mintmatter`` / ``mintfig`` panels into a journal-ready ``mint.Explanation``.

    Pass ``journal="nature"|"science"|"jacs"|"adv_mater"|"rsc"|"prb"`` to transform the
    exact same panels into that publisher's column preset, panel-tag convention, and
    recommended editorial style — or override ``style=`` (e.g. ``"obsidian"`` for talks).
    """
    profile = get_journal(journal) if journal else None
    resolved_style = style or (profile.default_style if profile else "folio")

    if width is not None:
        resolved_width = width
    elif profile is not None:
        w_mm = profile.spec.resolve_width_mm(columns)
        resolved_width = "chat" if w_mm <= 130.0 else "slide"
    else:
        resolved_width = "slide"

    kicker_txt = kicker
    if profile is not None and kicker_txt is not None and profile.name.upper() not in kicker_txt.upper():
        w_mm = profile.spec.resolve_width_mm(columns)
        kicker_txt = f"{kicker_txt} · {profile.spec.display_name.upper()} ({w_mm:.0f} mm)"

    kwargs: dict[str, Any] = {
        "style": resolved_style,
        "width": resolved_width,
        "kicker": kicker_txt,
        "subtitle": subtitle,
        "source": source,
        "density": density,
    }
    if palette is not None:
        kwargs["palette"] = palette
    if layout is not None:
        kwargs["layout"] = layout

    exp = mint.explain(takeaway, *panels, **kwargs)
    if profile is not None:
        _apply_panel_tag_format(exp, profile.tag_format)
        exp._mintmatter_journal = profile  # type: ignore[attr-defined]
        exp._mintmatter_columns = columns  # type: ignore[attr-defined]
    return exp
