"""Journal physical specifications for publication-ready scientific figures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

MM_PER_INCH: float = 25.4


def mm_to_in(mm: float) -> float:
    """Convert millimeters to inches."""
    return float(mm) / MM_PER_INCH


def in_to_mm(inches: float) -> float:
    """Convert inches to millimeters."""
    return float(inches) * MM_PER_INCH


@dataclass(frozen=True)
class JournalSpec:
    """Immutable physical, typographic, and export specification for a journal."""

    name: str
    display_name: str
    widths_mm: dict[str, float]
    max_height_mm: float
    max_page_height_mm: float
    font_family: tuple[str, ...]
    font_min_pt: float
    font_max_pt: float
    body_pt: float
    tick_pt: float
    legend_pt: float
    panel_label_pt: float
    panel_label_case: Literal["lower", "upper"]
    panel_label_weight: str = "bold"
    # "plain" renders tags as a / A; "paren" renders (a) / (A).
    panel_label_style: Literal["plain", "paren"] = "plain"
    axes_linewidth_pt: float = 0.5
    data_linewidth_pt: float = 0.9
    min_linewidth_pt: float = 0.25
    tick_length_pt: float = 2.5
    dpi_photo: int = 300
    dpi_combo: int = 500
    dpi_line: int = 1000
    default_palette: str = "nature"
    # Empty by default so custom JournalSpec instances do not inherit a
    # verification or version claim from built-in publisher presets.
    spec_version: str = ""
    # ISO date the spec was last checked against the publisher's guidelines;
    # empty means unverified (custom specs must not inherit a verification claim).
    last_verified: str = ""
    source_url: str = ""

    def resolve_width_mm(self, width: str | float) -> float:
        """Resolve a column preset name or explicit positive millimeter width."""
        if isinstance(width, str):
            key = width.strip().lower()
            lookup = {k.lower(): v for k, v in self.widths_mm.items()}
            if key not in lookup:
                valid = ", ".join(sorted(self.widths_mm.keys()))
                raise ValueError(
                    f"Unknown width preset {width!r} for {self.display_name}. "
                    f"Valid presets: {valid}"
                )
            return float(lookup[key])
        if isinstance(width, bool) or not isinstance(width, (int, float)):
            raise TypeError(
                f"width must be a preset name (str) or positive float in mm, got {type(width).__name__}"
            )
        val = float(width)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"width must be a finite positive number in mm, got {width!r}")
        return val


JOURNALS: dict[str, JournalSpec] = {
    "nature": JournalSpec(
        name="nature",
        display_name="Nature Portfolio",
        widths_mm={
            "single": 89.0,
            "mid": 120.0,
            "1.5col": 120.0,
            "double": 183.0,
            "full": 183.0,
        },
        max_height_mm=170.0,
        max_page_height_mm=247.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=5.0,
        font_max_pt=7.0,
        body_pt=6.5,
        tick_pt=6.0,
        legend_pt=6.0,
        panel_label_pt=8.0,
        panel_label_case="lower",
        dpi_photo=300,
        dpi_combo=500,
        dpi_line=1000,
        default_palette="nature",
        spec_version="2025.1",
        last_verified="2026-11-23",
        source_url="https://www.nature.com/nature/for-authors/final-submission",
    ),
    # Science (AAAS). Publisher rules from "Instructions for preparing an initial manuscript"
    # and "... a revised manuscript" on science.org: printed width "will usually be 5.7 cm
    # (... 1 column), 12.1 cm (... 2 columns), or 18.4 cm (... 3 columns)"; lettering "about
    # 7 points (2.5 mm) high, and not smaller than 5 points"; line widths "minimum of 0.5
    # point at the final reduced size"; capital part labels, "10 pt and bold"; images and
    # non-vector line art >= 300 dpi at final size. The linked 2025 "Guide to Preparing
    # Figures" PDF adds "Labels are 6 to 9 points" and "Panel parts are 10-point Bold", but
    # draws a two-column grid (1 column = 21p3 picas, 9 cm; 2 columns = 43p4 picas, 18.3 cm)
    # that disagrees with the HTML pages. single/double/full follow the HTML instructions;
    # the guide's grid is kept as the guide-1col / guide-2col presets.
    "science": JournalSpec(
        name="science",
        display_name="Science (AAAS)",
        widths_mm={
            "single": 57.0,  # 5.7 cm (2.24 in.), 1 column
            "double": 121.0,  # 12.1 cm (4.76 in.), 2 columns
            "2col": 121.0,
            "full": 184.0,  # 18.4 cm (7.24 in.), 3 columns
            "3col": 184.0,
            "guide-1col": 90.0,  # 2025 figure guide: 1 column = 21p3 picas (9 cm)
            "guide-2col": 183.0,  # 2025 figure guide: 2 columns = 43p4 picas (18.3 cm)
        },
        max_height_mm=180.0,  # house default; Science states no maximum depth
        max_page_height_mm=230.0,  # house default
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,  # guide: 6-9 pt (the HTML floor of 5 pt is looser)
        font_max_pt=9.0,
        body_pt=7.0,  # "about 7 points"
        tick_pt=6.0,  # house default
        legend_pt=6.5,  # house default
        panel_label_pt=10.0,
        panel_label_case="upper",
        min_linewidth_pt=0.5,  # HTML rule; the 2025 guide's 0.28 pt floor is looser
        dpi_photo=300,
        dpi_combo=600,  # house default above the 300 dpi floor
        dpi_line=1200,  # house default; Science asks >= 300 dpi, "preferably higher"
        default_palette="science",
        spec_version="2026.1",
        last_verified="2026-11-29",
        source_url="https://www.science.org/content/page/instructions-preparing-revised-manuscript",
    ),
    # Science Advances. Publisher rules from its own "Guide to Preparing Figures" (2026 PDF,
    # linked from the information-for-authors page): "Figures should default to widths of 1
    # column (3.55 in, 9 cm, or 21 picas, 3 points) or 2 columns (7.25 in, 18.4 cm, ...)";
    # a figure narrower than 2 columns "should not exceed 5.67 in, 14.4 cm"; "no deeper than
    # the page height (9 in, 22.75 cm ...)", with "a maximum depth of 7.8 in, 19.9 cm" to fit
    # the legend; "Panel part labels are 9 point bold, capitalized"; "Default label font size
    # is 8 points"; "Minimum font size is 6 points"; "minimum line weight is .28 point";
    # photographic and raster images >= 300 dpi; black-and-white line art >= 1200 dpi.
    "science_advances": JournalSpec(
        name="science_advances",
        display_name="Science Advances",
        widths_mm={
            "single": 90.0,  # 1 column, 9 cm (3.55 in.)
            "mid": 144.0,  # widest figure short of 2 columns, 14.4 cm (5.67 in.)
            "double": 184.0,  # 2 columns, 18.4 cm (7.25 in.)
            "full": 184.0,
        },
        max_height_mm=199.0,  # recommended depth that leaves room for the legend
        max_page_height_mm=227.5,  # page height, 22.75 cm (9 in.)
        # The guide prefers Myriad; the Helvetica/Arial stack is a house default.
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,
        font_max_pt=8.0,  # house default: the guide's default label size
        body_pt=8.0,
        tick_pt=7.0,  # house default
        legend_pt=7.0,  # house default
        panel_label_pt=9.0,
        panel_label_case="upper",
        min_linewidth_pt=0.28,
        dpi_photo=300,
        dpi_combo=600,  # house default; the guide asks >= 300 dpi for embedded images
        dpi_line=1200,
        default_palette="science",
        spec_version="2026.1",
        last_verified="2026-11-29",
        source_url=(
            "https://www.science.org/cms/asset/a720088d-4243-48fb-92d8-14a24f180a0f/"
            "sciadv_guide_to_preparing_figures_2026.pdf"
        ),
    ),
    "cell": JournalSpec(
        name="cell",
        display_name="Cell Press",
        widths_mm={
            "single": 85.0,
            "mid": 114.0,
            "1.5col": 114.0,
            "double": 174.0,
            "full": 174.0,
        },
        max_height_mm=200.0,
        max_page_height_mm=230.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,
        font_max_pt=8.0,
        body_pt=7.0,
        tick_pt=6.0,
        legend_pt=6.5,
        panel_label_pt=8.5,
        panel_label_case="upper",
        dpi_photo=300,
        dpi_combo=500,
        dpi_line=1000,
        default_palette="nature_muted",
        spec_version="2025.1",
        last_verified="2026-11-23",
        source_url="https://www.cell.com/figureguidelines",
    ),
    "pnas": JournalSpec(
        name="pnas",
        display_name="PNAS",
        widths_mm={
            "single": 87.0,
            "mid": 114.0,
            "1.5col": 114.0,
            "double": 178.0,
            "full": 178.0,
        },
        max_height_mm=200.0,
        max_page_height_mm=225.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,
        font_max_pt=10.0,
        body_pt=7.0,
        tick_pt=6.5,
        legend_pt=6.5,
        panel_label_pt=9.0,
        panel_label_case="upper",
        dpi_photo=300,
        dpi_combo=600,
        dpi_line=1200,
        default_palette="nature_muted",
        spec_version="2025.1",
        last_verified="2026-11-23",
        source_url="https://www.pnas.org/author-center/submitting-your-manuscript",
    ),
    "neurips": JournalSpec(
        name="neurips",
        display_name="NeurIPS",
        widths_mm={
            "half": 67.0,
            "single": 67.0,
            "mid": 111.8,
            "double": 139.7,
            "full": 139.7,
        },
        max_height_mm=180.0,
        max_page_height_mm=228.6,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,
        font_max_pt=10.0,
        body_pt=7.5,
        tick_pt=6.5,
        legend_pt=6.5,
        panel_label_pt=8.5,
        panel_label_case="lower",
        dpi_photo=300,
        dpi_combo=500,
        dpi_line=1000,
        default_palette="nature_muted",
        spec_version="2025.1",
        last_verified="2026-11-23",
        source_url="https://neurips.cc/Conferences/2025/PaperInformation/StyleFiles",
    ),
    # ACS journals (JACS, Chem. Mater., ACS Nano, ACS Energy Lett.). Publisher rules from the
    # shared "Appendix 2: Preparing Graphics" of the ACS author guidelines (same text for
    # coden=jacsat and coden=cmatex): single column up to 240 pt; double column 300-504 pt;
    # max depth 660 pt including caption (12 pt per caption line); lettering >= 4.5 pt;
    # lines >= 0.5 pt; Helvetica or Arial; line art 1200 dpi, grayscale 600, color 300.
    "acs": JournalSpec(
        name="acs",
        display_name="ACS Publications",
        widths_mm={
            "single": 84.6,  # 240 pt (3.33 in.)
            "double": 177.8,  # 504 pt (7 in.); any width from 105.8 mm (300 pt) is allowed
            "full": 177.8,
        },
        max_height_mm=210.0,  # house default: 660 pt minus room for a ~5-line caption
        max_page_height_mm=232.8,  # 660 pt (9.167 in.) including the caption
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=4.5,
        font_max_pt=8.0,  # house default; ACS sets no maximum
        body_pt=7.0,  # house default
        tick_pt=6.0,  # house default
        legend_pt=6.0,  # house default
        panel_label_pt=8.0,  # house default
        panel_label_case="lower",  # house default; ACS sets no tag style
        panel_label_style="paren",  # house default, common in ACS journals
        min_linewidth_pt=0.5,
        dpi_photo=600,  # 600 grayscale / 300 color; the stricter value is kept
        dpi_combo=600,  # house default; ACS does not list combination art
        dpi_line=1200,
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-11-29",
        source_url="https://researcher-resources.acs.org/publish/author_guidelines?coden=jacsat",
    ),
    # Wiley-VCH, Advanced Materials. Publisher rules from the Adv. Mater. author guidelines
    # ("Guide for Authors" and "Graphics" tabs): images are typeset "one column wide (8.5 cm
    # ...) or two columns wide (17.8 cm ...)" and "the maximum width of an image is 17.8 cm";
    # "Axis labels and symbols should be 10 to 12 point at the intended reproduction size
    # (one column width ...)", and the same 10-12 pt applies to scale-bar text and insets;
    # panel labels in "lower-case letters (a,b,c...) in a 12 point sans-serif typeface", top
    # left; bitmaps >= 300 dpi; vector art saved as a bitmap >= 1200 dpi. Wiley Author
    # Services ("Guidelines for Preparing Figures"): line art 600 dpi, and a figure with both
    # line art and images follows the line-art rule. Angewandte is not covered.
    "wiley": JournalSpec(
        name="wiley",
        display_name="Wiley-VCH (Advanced Materials)",
        widths_mm={
            "single": 85.0,
            "double": 178.0,
            "full": 178.0,
        },
        max_height_mm=200.0,  # house default; Adv. Mater. states no maximum depth
        max_page_height_mm=230.0,  # house default
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=10.0,
        font_max_pt=12.0,
        body_pt=10.0,  # house default at the floor of the 10-12 pt rule
        tick_pt=10.0,  # house default
        legend_pt=10.0,  # house default
        panel_label_pt=12.0,
        panel_label_case="lower",
        panel_label_weight="bold",  # house default; Wiley names only size and typeface
        panel_label_style="plain",
        dpi_photo=300,
        dpi_combo=600,
        dpi_line=1200,
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-11-29",
        source_url="https://advanced.onlinelibrary.wiley.com/hub/journal/15214095/author-guidelines",
    ),
    # RSC journals (Chem. Sci. and EES checked; each journal's author guidelines carry the
    # same "Figures, graphics and images" text): "Images should fit within either single
    # column (8.3 cm) or double column (17.1 cm) width, and must be no longer than 23.3 cm";
    # figures as TIFF "with a resolution of 600 dpi or greater"; photographs "minimum 600
    # dpi". Text must only be "clearly legible"; RSC states no font sizes, line widths or
    # sub-figure label style for figures (its chemical-structure settings give 7 pt
    # Arial/Helvetica atom labels and 0.5 pt bonds).
    "rsc": JournalSpec(
        name="rsc",
        display_name="Royal Society of Chemistry",
        widths_mm={
            "single": 83.0,
            "double": 171.0,
            "full": 171.0,
        },
        max_height_mm=210.0,  # house default: leaves room for the caption on the page
        max_page_height_mm=233.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,  # house default
        font_max_pt=8.0,  # house default
        body_pt=7.0,  # house default
        tick_pt=6.0,  # house default
        legend_pt=6.0,  # house default
        panel_label_pt=8.0,  # house default
        panel_label_case="lower",  # house default
        panel_label_style="paren",  # house default, matches RSC "Fig. 1 (a)" captions
        dpi_photo=600,
        dpi_combo=600,
        dpi_line=1200,  # house default above the 600 dpi floor
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-11-29",
        source_url=(
            "https://www.rsc.org/publishing/publish-with-us/publish-a-journal-article/"
            "chemical-science"
        ),
    ),
    # Physical Review journals (PRB, PRL, PRX). Publisher rules from the APS Journals Style
    # Guide for Authors (Nov 2024), section S "Figures": single column "8.5 cm or 3 3/8 in.",
    # "1.5 or 2 columns" for detailed figures; symbol width and lettering height >= 2 mm;
    # lines >= 0.18 mm (0.5 pt); resolution "preferably 600 dpi or higher"; "Label subfigures
    # (a), (b), etc." The 2-column width and page depth are not in the guide; they come from
    # APS's REVTeX 4.2f class (aps10pt: \textwidth 42.5pc, \textheight 56pc).
    "aps": JournalSpec(
        name="aps",
        display_name="APS Physical Review",
        widths_mm={
            "single": 85.7,  # 3 3/8 in. (the guide also rounds it to 8.5 cm)
            "mid": 128.6,  # 1.5 columns, derived as 1.5 x single
            "double": 179.3,  # 2 columns = REVTeX \textwidth 510 pt
            "full": 179.3,
        },
        max_height_mm=210.0,  # house default: leaves room for the caption
        max_page_height_mm=236.1,  # REVTeX \textheight 672 pt
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        # 2 mm lettering (cap) height needs 8 pt in Helvetica/Arial (cap height 0.716 em).
        font_min_pt=8.0,
        font_max_pt=10.0,  # house default; APS sets no maximum
        body_pt=9.0,  # house default
        tick_pt=8.0,  # house default
        legend_pt=8.0,  # house default
        panel_label_pt=9.0,  # house default
        panel_label_case="lower",
        panel_label_style="paren",
        min_linewidth_pt=0.5,
        dpi_photo=600,
        dpi_combo=600,
        dpi_line=1200,  # house default above the 600 dpi preference
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-11-29",
        source_url=(
            "https://res.cloudinary.com/apsphysics/image/upload/v1736779890/"
            "APS_Journals_Style_Guide_Authors_Nov2024_ua91lv.pdf"
        ),
    ),
    # AAS Journals (ApJ, ApJL, ApJS, AJ, PSJ). AASTeX twocolumn single column ~88 mm (3.5 in.),
    # double column ~178 mm (7.0 in.); vector preferred or >= 300 dpi raster; 6-8 pt readable text.
    "aas": JournalSpec(
        name="aas",
        display_name="AAS Journals (ApJ, AJ, ApJL, ApJS)",
        widths_mm={
            "single": 88.0,
            "mid": 132.0,
            "double": 178.0,
            "full": 178.0,
        },
        max_height_mm=220.0,
        max_page_height_mm=240.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.0,
        font_max_pt=9.0,
        body_pt=8.0,
        tick_pt=7.0,
        legend_pt=7.0,
        panel_label_pt=9.0,
        panel_label_case="lower",
        panel_label_style="paren",
        min_linewidth_pt=0.4,
        dpi_photo=300,
        dpi_combo=600,
        dpi_line=1000,
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-12-05",
        source_url="https://journals.aas.org/graphics-guide/",
    ),
    # MNRAS (Oxford University Press / Royal Astronomical Society). Single column 84 mm,
    # double column 180 mm; ~8 pt lettering, >= 0.3 pt lines, >= 400 dpi raster / 800 dpi combo.
    "mnras": JournalSpec(
        name="mnras",
        display_name="MNRAS (Oxford University Press)",
        widths_mm={
            "single": 84.0,
            "mid": 130.0,
            "double": 180.0,
            "full": 180.0,
        },
        max_height_mm=220.0,
        max_page_height_mm=240.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=6.5,
        font_max_pt=9.5,
        body_pt=8.0,
        tick_pt=7.0,
        legend_pt=7.0,
        panel_label_pt=9.0,
        panel_label_case="lower",
        panel_label_style="paren",
        min_linewidth_pt=0.3,
        dpi_photo=300,
        dpi_combo=800,
        dpi_line=1200,
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-12-05",
        source_url="https://academic.oup.com/mnras/pages/General_Instructions",
    ),
    # AIP Publishing (APL, JAP, JCP, Phys. Fluids, Rev. Sci. Instrum.). Official author guide:
    # single column 8.5 cm (3.37 in.), double column 17.0 cm (6.69 in.), max depth 21.1 cm,
    # minimum 8 pt lettering, minimum 0.5 pt line weight, >= 600 dpi recommended.
    "aip": JournalSpec(
        name="aip",
        display_name="AIP Publishing (APL, JAP, JCP)",
        widths_mm={
            "single": 85.0,
            "mid": 127.5,
            "double": 170.0,
            "full": 170.0,
        },
        max_height_mm=200.0,
        max_page_height_mm=211.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=8.0,
        font_max_pt=10.0,
        body_pt=9.0,
        tick_pt=8.0,
        legend_pt=8.0,
        panel_label_pt=9.0,
        panel_label_case="lower",
        panel_label_style="paren",
        min_linewidth_pt=0.5,
        dpi_photo=600,
        dpi_combo=600,
        dpi_line=1200,
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-12-05",
        source_url="https://pubs.aip.org/aip/authors/preparing-your-manuscript",
    ),
    # Social / Blog / GitHub PR editorial cards (16:9 widescreen & blog widths at retina DPI).
    "social": JournalSpec(
        name="social",
        display_name="Social / Blog / GitHub Card",
        widths_mm={
            "card": 160.0,
            "single": 160.0,
            "blog": 180.0,
            "double": 203.2,  # 8.0 in. -> 1600 px at 200 dpi / 1200 px at 150 dpi
            "wide": 203.2,
            "full": 203.2,
        },
        max_height_mm=130.0,
        max_page_height_mm=150.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=8.0,
        font_max_pt=14.0,
        body_pt=9.5,
        tick_pt=8.5,
        legend_pt=8.5,
        panel_label_pt=10.5,
        panel_label_case="lower",
        axes_linewidth_pt=0.7,
        data_linewidth_pt=1.5,
        dpi_photo=200,
        dpi_combo=220,
        dpi_line=250,
        default_palette="nature",
        spec_version="2026.1",
        last_verified="2026-12-05",
        source_url="",
    ),
    "screen": JournalSpec(
        name="screen",
        display_name="Screen / Chat Review",
        widths_mm={
            "narrow": 92.0,
            "chat": 140.0,
            "single": 140.0,
            "wide": 180.0,
            "double": 180.0,
            "full": 180.0,
            "slide": 240.0,
        },
        max_height_mm=135.0,
        max_page_height_mm=160.0,
        font_family=("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"),
        font_min_pt=7.0,
        font_max_pt=12.0,
        body_pt=8.5,
        tick_pt=7.5,
        legend_pt=7.5,
        panel_label_pt=10.0,
        panel_label_case="lower",
        axes_linewidth_pt=0.6,
        data_linewidth_pt=1.2,
        dpi_photo=200,
        dpi_combo=220,
        dpi_line=300,
        default_palette="nature_muted",
        spec_version="0.3",
        last_verified="2026-11-23",
        source_url="",
    ),
}


def get_spec(journal: str | JournalSpec) -> JournalSpec:
    """Return a JournalSpec from a journal identifier or pass through an existing spec."""
    if isinstance(journal, JournalSpec):
        return journal
    if not isinstance(journal, str):
        raise TypeError(f"journal must be a str or JournalSpec, got {type(journal).__name__}")
    key = journal.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in JOURNALS:
        valid = ", ".join(sorted(JOURNALS.keys()))
        raise ValueError(f"Unknown journal {journal!r}. Available journals: {valid}")
    return JOURNALS[key]
