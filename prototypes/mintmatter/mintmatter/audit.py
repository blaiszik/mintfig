"""Domain-specific materials & chemistry audit rules layered on top of ``mint.check``."""

from __future__ import annotations

import re
from typing import Any

from matplotlib.figure import Figure

import mintfig as mint

_REVERSED_AXIS_HINTS = (
    ("ftir", re.compile(r"\bwavenumber\b|cm\^?-?1|cm⁻¹", re.IGNORECASE)),
    ("xps", re.compile(r"\bbinding\s+energy\b", re.IGNORECASE)),
    ("nmr", re.compile(r"\bchemical\s+shift\b|\bppm\b", re.IGNORECASE)),
)
_XRD_AXIS_RE = re.compile(r"2\s*(?:θ|\\theta|theta)", re.IGNORECASE)
_RADIATION_RE = re.compile(r"Cu\s*K|Mo\s*K|Co\s*K|Cr\s*K|λ\s*=|lambda\s*=|synchrotron|Å|nm", re.IGNORECASE)
_PARITY_RE = re.compile(r"\b(?:dft|predicted|pred|mlip|true|reference|calculated|computed)\b", re.IGNORECASE)
_FERMI_RE = re.compile(r"E\s*[−\-]\s*E[_$]?\{?F\}?|E_F|Fermi", re.IGNORECASE)
_CV_X_RE = re.compile(r"\bpotential\b|\bE\s*/\s*V\b|\(V\)", re.IGNORECASE)
_CV_Y_RE = re.compile(r"\bcurrent\b|\bj\s*/|\bmA\s*cm|μA", re.IGNORECASE)
_REF_ELECTRODE_RE = re.compile(r"vs\.?\s*(?:RHE|SHE|NHE|SCE|Ag/AgCl|Hg/HgO|Li/Li|Fc/Fc)", re.IGNORECASE)
_NYQUIST_X_RE = re.compile(r"Z'|Z_?real|Re\s*\(Z\)", re.IGNORECASE)
_NYQUIST_Y_RE = re.compile(r"-?−?Z''|Z_?imag|Im\s*\(Z\)", re.IGNORECASE)
_XPS_CALIB_RE = re.compile(r"C\s*1s|Au\s*4f|284\.8|84\.0|calibrat|Fermi", re.IGNORECASE)
_RIETVELD_DIFF_RE = re.compile(r"Y_?\{?obs\}?\s*[−\-]\s*Y_?\{?calc\}?|R_?\{?wp\}?|diff|residual", re.IGNORECASE)
_MICROGRAPH_RE = re.compile(r"\b(?:hrtem|stem|tem|sem|afm|eds|edx|micrograph)\b", re.IGNORECASE)
_SCALEBAR_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:nm|µm|μm|um|pm|Å)\b")
_BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral"})


def check_matter(
    fig_or_exp: Figure | mint.Explanation,
    claim: str | None = None,
    *,
    width: str = "chat",
) -> dict[str, Any]:
    """Run ``mint.check`` plus 10 materials & chemistry journal-reviewer rules."""
    fig = fig_or_exp.fig if hasattr(fig_or_exp, "fig") else fig_or_exp
    base = mint.check(fig, claim, width=width) if not hasattr(fig_or_exp, "summary") else fig_or_exp.summary()
    issues: list[dict[str, Any]] = list(base.get("issues", []))

    for idx, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        xlabel = ax.get_xlabel() or ""
        ylabel = ax.get_ylabel() or ""
        title = ax.get_title() or ""
        ax_txt = " ".join([xlabel, ylabel, title, *(t.get_text() for t in ax.texts)])
        all_txt = " ".join([ax_txt, *(t.get_text() for t in fig.texts)])
        domain = getattr(ax, "_mintchem_domain", "")
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        aspect = ax.get_aspect()

        # Check banned rainbow/jet colormaps on images & collections (even if axis is off)
        for artist in [*ax.images, *ax.collections]:
            cmap = getattr(artist, "cmap", None)
            cname = getattr(cmap, "name", "") if cmap is not None else ""
            if cname.lower() in _BANNED_CMAPS:
                issues.append(
                    {
                        "rule": "matter_banned_colormap",
                        "severity": "error",
                        "blocks_ship": True,
                        "message": f"Axes {idx} uses perceptual-distorting colormap {cname!r} on a micrograph/map.",
                        "fix_hint": "Switch to 'gray', 'viridis', 'cividis', 'inferno', or a CVD-safe sequential ramp.",
                    }
                )
                break

        # Microscopy scale-bar check
        if (domain == "micrograph" or (ax.images and _MICROGRAPH_RE.search(title + " " + xlabel))) and not getattr(ax, "_mintchem_has_scalebar", False):
            has_sb = any(getattr(t, "_mintfig_scalebar", False) for t in ax.texts) or bool(_SCALEBAR_RE.search(ax_txt))
            if not has_sb:
                issues.append(
                    {
                        "rule": "matter_micrograph_missing_scalebar",
                        "severity": "error",
                        "blocks_ship": True,
                        "message": f"Axes {idx} displays a microscopy image without a calibrated scale bar (nm / µm).",
                        "fix_hint": "Add a calibrated scale bar (e.g. via mintmatter.micrograph(..., nm_per_px=..., scalebar_nm=...)).",
                    }
                )

        if not ax.axison:
            continue

        # Reversed-axis spectroscopy convention (FTIR / XPS / NMR)
        for mod, pat in _REVERSED_AXIS_HINTS:
            if pat.search(xlabel) and x1 > x0:
                issues.append(
                    {
                        "rule": "matter_axis_not_reversed",
                        "severity": "error",
                        "blocks_ship": True,
                        "message": f"Axes {idx} plots {mod.upper()} x-axis ascending ({x0:.0f}→{x1:.0f}); {mod.upper()} convention requires high-to-low.",
                        "fix_hint": f"Call ax.invert_xaxis() or ax.set_xlim({x1:g}, {x0:g}).",
                    }
                )
                break

        # Parity plot square aspect + matched x/y limits
        is_parity = domain == "parity" or (
            bool(_PARITY_RE.search(xlabel)) and bool(_PARITY_RE.search(ylabel)) and xlabel != ylabel
        )
        if is_parity:
            span = max(abs(x1 - x0), abs(y1 - y0), 1e-9)
            lim_mismatch = abs(x0 - y0) > 0.05 * span or abs(x1 - y1) > 0.05 * span
            aspect_bad = aspect not in ("equal", 1, 1.0)
            if lim_mismatch or aspect_bad:
                issues.append(
                    {
                        "rule": "matter_parity_not_square",
                        "severity": "error",
                        "blocks_ship": True,
                        "message": f"Axes {idx} looks like a parity plot with {'mismatched x/y limits' if lim_mismatch else 'non-1:1 aspect ratio'}.",
                        "fix_hint": "Set identical xlim/ylim and call ax.set_aspect('equal', adjustable='box').",
                    }
                )

        # Nyquist EIS 1:1 equal aspect ratio
        is_nyquist = domain == "nyquist" or (bool(_NYQUIST_X_RE.search(xlabel)) and bool(_NYQUIST_Y_RE.search(ylabel)))
        if is_nyquist and aspect not in ("equal", 1, 1.0):
            issues.append(
                {
                    "rule": "matter_nyquist_not_equal",
                    "severity": "error",
                    "blocks_ship": True,
                    "message": f"Axes {idx} plots a Nyquist EIS diagram without 1:1 equal aspect, distorting semicircles and R_ct.",
                    "fix_hint": "Call ax.set_aspect('equal', adjustable='box') so Z' and −Z'' share identical physical scaling.",
                }
            )

        # XRD radiation source / wavelength
        if domain in {"xrd", "rietveld"} or _XRD_AXIS_RE.search(xlabel):
            if not _RADIATION_RE.search(all_txt):
                issues.append(
                    {
                        "rule": "matter_xrd_missing_radiation",
                        "severity": "warning",
                        "blocks_ship": False,
                        "message": f"Axes {idx} plots 2θ without stating radiation source or wavelength (e.g. Cu Kα).",
                        "fix_hint": "Include 'Cu Kα (λ = 1.5406 Å)' or the X-ray wavelength in the x-label or subtitle.",
                    }
                )

        # Rietveld difference curve
        if ("rietveld" in title.lower() or domain == "rietveld") and not getattr(ax, "_mintchem_has_diff", False):
            if not _RIETVELD_DIFF_RE.search(all_txt):
                issues.append(
                    {
                        "rule": "matter_rietveld_missing_diff",
                        "severity": "warning",
                        "blocks_ship": False,
                        "message": f"Axes {idx} is titled as a Rietveld refinement without a difference curve (Y_obs − Y_calc) or R_wp.",
                        "fix_hint": "Plot Y_obs − Y_calc below the Bragg ticks and annotate R_wp and χ².",
                    }
                )

        # Band structure Fermi reference
        if domain == "band_structure" or ("band" in title.lower() and "ev" in ylabel.lower()):
            if not getattr(ax, "_mintchem_has_fermi", False) and not _FERMI_RE.search(ylabel + " " + all_txt):
                issues.append(
                    {
                        "rule": "matter_band_missing_fermi",
                        "severity": "warning",
                        "blocks_ship": False,
                        "message": f"Axes {idx} plots electronic bands without referencing the Fermi level (E − E_F).",
                        "fix_hint": "Shift energies by E_F, label y-axis 'E − E_F (eV)', and draw a dashed line at 0 eV.",
                    }
                )

        # CV reference electrode
        is_cv = domain == "cv" or (bool(_CV_X_RE.search(xlabel)) and bool(_CV_Y_RE.search(ylabel)))
        if is_cv and not _REF_ELECTRODE_RE.search(all_txt):
            issues.append(
                {
                    "rule": "matter_cv_missing_reference",
                    "severity": "warning",
                    "blocks_ship": False,
                    "message": f"Axes {idx} plots cyclic voltammetry without specifying a reference electrode scale.",
                    "fix_hint": "State the reference scale on the x-axis (e.g. 'Potential E / V vs. RHE' or 'vs. Fc/Fc⁺').",
                }
            )

        # XPS calibration standard
        if domain == "xps" or re.search(r"\bbinding\s+energy\b", xlabel, re.IGNORECASE):
            if not getattr(ax, "_mintchem_xps_calibrated", False) and not _XPS_CALIB_RE.search(all_txt):
                issues.append(
                    {
                        "rule": "matter_xps_missing_calibration",
                        "severity": "warning",
                        "blocks_ship": False,
                        "message": f"Axes {idx} plots XPS binding energy without stating the charging calibration reference.",
                        "fix_hint": "State the calibration reference (e.g. 'calibrated to C 1s = 284.8 eV' or Au 4f).",
                    }
                )

    blocking = [i for i in issues if i.get("blocks_ship")]
    return {
        **base,
        "issues": issues,
        "ship": bool(base.get("ship", True)) and not blocking,
        "matter_rules_checked": [
            "matter_banned_colormap",
            "matter_micrograph_missing_scalebar",
            "matter_axis_not_reversed",
            "matter_parity_not_square",
            "matter_nyquist_not_equal",
            "matter_xrd_missing_radiation",
            "matter_rietveld_missing_diff",
            "matter_band_missing_fermi",
            "matter_cv_missing_reference",
            "matter_xps_missing_calibration",
        ],
    }


# Backwards-compatible alias
check_chem = check_matter
