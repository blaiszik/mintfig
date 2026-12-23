"""Spectroscopy panels: FTIR/Raman/NMR spectra and publication-grade XPS peak deconvolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes

from mintfig.themes import Theme

from ._style import annotate_box, clean_axes, make_matter_panel

_REVERSED_MODALITIES = frozenset({"ftir", "ir", "xps", "nmr"})
_DEFAULT_XLABELS = {
    "ftir": "Wavenumber (cm⁻¹)",
    "ir": "Wavenumber (cm⁻¹)",
    "raman": "Raman shift (cm⁻¹)",
    "xps": "Binding energy (eV)",
    "nmr": "Chemical shift δ (ppm)",
}


def spectrum(
    x: Sequence[float],
    series: Mapping[str, Sequence[float]],
    *,
    modality: str = "ftir",
    highlight: str | None = None,
    bands: Sequence[tuple[float, float, str]] = (),
    peaks: Sequence[tuple[float, str]] = (),
    xlabel: str | None = None,
    ylabel: str = "Absorbance (a.u.)",
    offset: float = 0.0,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic ``mintfig.Panel`` for FTIR, Raman, XPS, or NMR spectra."""
    mod = modality.lower().strip()
    x_arr = np.asarray(x, dtype=float)
    reversed_x = mod in _REVERSED_MODALITIES
    x_lbl = xlabel or _DEFAULT_XLABELS.get(mod, "Energy / shift")
    names = list(series.keys())
    focus = highlight if highlight in series else (names[-1] if names else None)
    facts = [
        f"{mod.upper()} spectrum across {float(np.max(x_arr)):.0f}–{float(np.min(x_arr)):.0f}",
        f"{len(names)} trace(s): {', '.join(names)}",
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=False)
        ax._mintchem_domain = f"spectrum_{mod}"  # type: ignore[attr-defined]

        for lo, hi, lbl in bands:
            ax.axvspan(min(lo, hi), max(lo, hi), color=theme.grid, alpha=0.50, zorder=1)
            ax.text(
                0.5 * (lo + hi), 0.965, lbl, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.8, color=theme.muted, fontweight="bold", zorder=5,
            )

        y_max = 0.0
        curves: dict[str, np.ndarray] = {}
        legend_entries: list[tuple[str, str, bool]] = []
        for i, (name, raw_y) in enumerate(series.items()):
            y_arr = np.asarray(raw_y, dtype=float) + i * offset
            curves[name] = y_arr
            y_max = max(y_max, float(np.nanmax(y_arr)))
            is_focus = name == focus
            col = theme.accent_colors[0] if is_focus else theme.muted
            ax.plot(x_arr, y_arr, color=col, linewidth=1.65 if is_focus else 1.15, alpha=0.96 if is_focus else 0.72, zorder=4 if is_focus else 3)
            if is_focus and offset == 0.0:
                ax.fill_between(x_arr, 0.0, y_arr, color=col, alpha=0.10, zorder=2)
            legend_entries.append((name, col, is_focus))

        for j, (name, col, is_focus) in enumerate(reversed(legend_entries)):
            ax.text(
                0.50, 0.86 - j * 0.10, f"──  {name}", transform=ax.transAxes,
                color=col, fontsize=8.2, fontweight="bold" if is_focus else "normal", ha="center", va="top", zorder=6,
            )

        if focus and focus in curves:
            fy = curves[focus]
            for px, plbl in peaks:
                idx = int(np.argmin(np.abs(x_arr - px)))
                py = float(fy[idx])
                ax.scatter([px], [py], s=18, color=theme.accent_colors[0], zorder=6)
                ax.text(px, py + 0.055 * max(y_max, 1.0), plbl, ha="center", va="bottom", fontsize=7.9, color=theme.ink, fontweight="bold", zorder=6)

        x_lo, x_hi = float(np.min(x_arr)), float(np.max(x_arr))
        ax.set_xlim(x_hi, x_lo) if reversed_x else ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-0.04 * max(y_max, 1.0), max(y_max, 1.0) * 1.38)
        ax.set_xlabel(x_lbl, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        if offset > 0:
            ax.set_yticks([])

    return make_matter_panel(
        _draw,
        title=title or f"{mod.upper()} spectroscopy",
        label=ylabel,
        height_mm=height_mm,
        describe=f"{mod.upper()} spectrum with standard axis orientation",
        facts=facts,
        measure_note=f"reversed {x_lbl.lower()} axis (standard {mod.upper()} convention)" if reversed_x else None,
    )


def xps(
    binding_energy: Sequence[float],
    raw_counts: Sequence[float],
    background: Sequence[float],
    components: Mapping[str, Sequence[float]],
    *,
    core_level: str = "Ti 2p",
    calibration: str = "C 1s = 284.8 eV",
    background_type: str = "Shirley",
    doublet_splitting: tuple[float, float, str] | None = None,
    peak_labels: Sequence[tuple[float, str, int]] = (),
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic *Chem. Mater.* / *JACS*-grade XPS deconvolution panel."""
    be = np.asarray(binding_energy, dtype=float)
    raw = np.asarray(raw_counts, dtype=float)
    bg = np.asarray(background, dtype=float)
    comp_map = {k: np.asarray(v, dtype=float) for k, v in components.items()}
    envelope = bg.copy()
    for vals in comp_map.values():
        envelope = envelope + vals

    peak_max = max(float(np.nanmax(raw)), float(np.nanmax(envelope)), 1e-9)
    raw_n, bg_n, env_n = raw / peak_max, bg / peak_max, envelope / peak_max
    comp_n = {k: v / peak_max for k, v in comp_map.items()}

    areas = {k: float(abs(np.trapezoid(v, be))) for k, v in comp_map.items()}
    tot_area = max(sum(areas.values()), 1e-12)
    area_shares = {k: 100.0 * a / tot_area for k, a in areas.items()}

    facts = [
        f"{core_level} XPS ({background_type} bg, calibrated to {calibration})",
        ", ".join(f"{k}: {s:.0f}%" for k, s in area_shares.items()),
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=False)
        ax._mintchem_domain = "xps"  # type: ignore[attr-defined]
        ax._mintchem_xps_calibrated = bool(calibration)  # type: ignore[attr-defined]

        colors = list(theme.series_colors)
        for idx, (name, vals) in enumerate(comp_n.items()):
            col = colors[idx % len(colors)]
            ax.fill_between(be, bg_n, bg_n + vals, color=col, alpha=0.25, zorder=2)
            ax.plot(be, bg_n + vals, color=col, linewidth=1.15, zorder=3)

        ax.plot(be, bg_n, color=theme.muted, linewidth=0.95, linestyle="--", zorder=3)

        stride = max(1, len(be) // 130)
        ax.scatter(
            be[::stride], raw_n[::stride], s=12,
            facecolor="none", edgecolor=theme.ink, linewidth=0.65, alpha=0.72, zorder=4,
        )
        ax.plot(be, env_n, color=theme.ink, linewidth=1.35, zorder=5)

        if doublet_splitting is not None:
            e_hi, e_lo, lbl = doublet_splitting
            y_br = 1.13
            ax.annotate("", xy=(e_lo, y_br), xytext=(e_hi, y_br), arrowprops={"arrowstyle": "<->", "color": theme.ink, "lw": 0.9}, zorder=6)
            ax.text(0.5 * (e_hi + e_lo), y_br + 0.035, lbl, ha="center", va="bottom", fontsize=7.9, color=theme.ink, fontweight="bold", zorder=6)

        for pe, plbl, color_idx in peak_labels:
            idx = int(np.argmin(np.abs(be - pe)))
            col = colors[color_idx % len(colors)]
            ax.text(pe, float(env_n[idx]) + 0.045, plbl, ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold", zorder=7)

        key_lines = [f"{core_level} · {background_type} bg", f"Calib: {calibration}"]
        for name, share in area_shares.items():
            key_lines.append(f"{name}: {share:.0f}%")
        annotate_box(ax, "\n".join(key_lines), (0.025, 0.98), theme, ha="left", va="top", fontsize=7.4)

        ax.set_xlim(float(np.max(be)) + 0.6, float(np.min(be)))
        ax.set_ylim(-0.04, 1.32)
        ax.set_yticks([])
        ax.set_xlabel("Binding energy (eV)", fontsize=8.5)
        ax.set_ylabel("Intensity (a.u.)", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or f"{core_level} XPS peak deconvolution",
        label="Intensity (a.u.)",
        height_mm=height_mm,
        describe=f"{core_level} XPS deconvolution ({background_type} bg; {calibration})",
        facts=facts,
        measure_note=f"reversed BE axis; {background_type} background; calibrated to {calibration}",
    )
