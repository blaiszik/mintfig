"""Electrochemistry panels: IUPAC Cyclic Voltammetry (CV) and 1:1 Nyquist EIS plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes

from mintfig.themes import Theme

from ._style import annotate_box, clean_axes, make_matter_panel


def cv(
    curves: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    reference_electrode: str = "vs. RHE",
    scan_rate: str = "50 mV s⁻¹",
    electrolyte: str = "0.1 M KOH",
    current_unit: str = "mA cm⁻²",
    highlight: str | None = None,
    arrow_indices: tuple[int, int] | None = None,
    e_half: float | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic IUPAC Cyclic Voltammetry ``mintfig.Panel``."""
    names = list(curves.keys())
    focus = highlight if highlight in curves else (names[-1] if names else None)

    facts = [f"IUPAC CV ({reference_electrode}, {scan_rate}, {electrolyte})"]
    if focus:
        _, j_f = curves[focus]
        facts.append(f"{focus}: peak anodic {float(np.max(j_f)):+.2f} / cathodic {float(np.min(j_f)):+.2f} {current_unit}")

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=True)
        ax._mintchem_domain = "cv"  # type: ignore[attr-defined]
        ax._mintchem_ref_electrode = reference_electrode  # type: ignore[attr-defined]

        ax.axhline(0.0, color=theme.axis, linewidth=0.75, linestyle=":", zorder=1)
        all_e: list[float] = []
        all_j: list[float] = []
        for name, (raw_e, raw_j) in curves.items():
            e_arr = np.asarray(raw_e, dtype=float)
            j_arr = np.asarray(raw_j, dtype=float)
            all_e.extend(e_arr.tolist())
            all_j.extend(j_arr.tolist())
            is_focus = name == focus
            col = theme.accent_colors[0] if is_focus else theme.muted
            ax.plot(e_arr, j_arr, color=col, linewidth=1.7 if is_focus else 1.15, alpha=0.98 if is_focus else 0.72, zorder=5 if is_focus else 3)

            if is_focus and len(e_arr) > 20:
                idx_f, idx_r = arrow_indices if arrow_indices else (len(e_arr) // 5, (3 * len(e_arr)) // 4)
                for idx in (idx_f, idx_r):
                    i0 = max(0, min(len(e_arr) - 3, idx))
                    ax.annotate(
                        "",
                        xy=(e_arr[i0 + 2], j_arr[i0 + 2]),
                        xytext=(e_arr[i0], j_arr[i0]),
                        arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.3, "mutation_scale": 11},
                        zorder=6,
                    )

        if e_half is not None:
            ax.axvline(e_half, color=theme.accent_colors[0], linewidth=0.85, linestyle="--", alpha=0.65, zorder=2)
            ax.text(
                e_half + 0.02, 0.05, f"E$_{{1/2}}$ = {e_half:.2f} V",
                transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                fontsize=7.7, color=theme.accent_colors[0], fontweight="bold", zorder=6,
            )

        key_lines = [f"IUPAC · {scan_rate} · {electrolyte}"]
        for name in names:
            key_lines.append(f"{'━━' if name == focus else '──'} {name}")
        annotate_box(ax, "\n".join(key_lines), (0.03, 0.97), theme, ha="left", va="top", fontsize=7.5)

        ax.text(0.98, 0.94, "Anodic (+)", transform=ax.transAxes, ha="right", va="top", fontsize=7.4, color=theme.muted)
        ax.text(0.98, 0.06, "Cathodic (−)", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color=theme.muted)

        e_span = max(max(all_e) - min(all_e), 1e-6)
        j_span = max(max(all_j) - min(all_j), 1e-6)
        ax.set_xlim(min(all_e) - 0.05 * e_span, max(all_e) + 0.05 * e_span)
        ax.set_ylim(min(all_j) - 0.14 * j_span, max(all_j) + 0.20 * j_span)
        ax.set_xlabel(f"Potential E / V {reference_electrode}", fontsize=8.5)
        ax.set_ylabel(f"Current density j / {current_unit}", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or "Cyclic voltammetry (IUPAC)",
        label="Current density j",
        unit=current_unit,
        height_mm=height_mm,
        describe=f"IUPAC cyclic voltammetry ({reference_electrode}, {scan_rate})",
        facts=facts,
        measure_note=f"IUPAC convention (oxidation up/right); {scan_rate} in {electrolyte}",
    )


def nyquist(
    series: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    fits: Mapping[str, tuple[Sequence[float], Sequence[float]]] = (),
    freq_markers: Mapping[str, Sequence[tuple[float, float, str]]] = (),
    unit: str = "Ω cm²",
    highlight: str | None = None,
    rct_summary: Sequence[str] = (),
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic strictly 1:1 equal-aspect Nyquist EIS ``mintfig.Panel``."""
    names = list(series.keys())
    focus = highlight if highlight in series else (names[-1] if names else None)
    facts = [f"Nyquist EIS (1:1 aspect, {unit}) across {', '.join(names)}", *rct_summary]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=True, grid_y=True)
        ax._mintchem_domain = "nyquist"  # type: ignore[attr-defined]

        all_x: list[float] = [0.0]
        all_y: list[float] = [0.0]
        for name, (raw_zr, raw_nzi) in series.items():
            zr = np.asarray(raw_zr, dtype=float)
            nzi = np.asarray(raw_nzi, dtype=float)
            all_x.extend(zr.tolist())
            all_y.extend(nzi.tolist())
            is_focus = name == focus
            col = theme.accent_colors[0] if is_focus else theme.muted

            ax.scatter(
                zr, nzi, s=22 if is_focus else 16,
                facecolor=col if is_focus else theme.background,
                edgecolor=col, linewidth=1.0, alpha=0.92 if is_focus else 0.78,
                zorder=5 if is_focus else 3,
            )
            if name in fits:
                fzr, fnzi = fits[name]
                ax.plot(fzr, fnzi, color=col, linewidth=1.35 if is_focus else 1.0, zorder=4 if is_focus else 2)
            else:
                ax.plot(zr, nzi, color=col, linewidth=1.0, alpha=0.45, zorder=2)

            span_x = max(max(all_x), 1.0)
            span_y = max(max(all_y), 1.0)
            for fx, fy, flbl in freq_markers.get(name, ()):
                ax.scatter([fx], [fy], s=36, color=theme.ink, zorder=6)
                if fx < span_x * 0.25:
                    tx, ty, ha = fx + span_x * 0.16, fy + span_y * 0.56, "left"
                elif fx > span_x * 0.80:
                    tx, ty, ha = fx + span_x * 0.045, fy + span_y * 0.16, "left"
                else:
                    tx, ty, ha = fx + span_x * 0.03, fy + span_y * 0.14, "left"
                ax.annotate("", xy=(fx, fy), xytext=(tx, ty - span_y * 0.02), arrowprops={"arrowstyle": "-", "color": theme.ink, "lw": 0.75}, zorder=6)
                ax.text(
                    tx, ty, flbl, ha=ha, va="bottom", fontsize=7.4, color=theme.ink, fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": theme.background, "edgecolor": "none", "alpha": 0.90},
                    zorder=7,
                )

        lines = [f"{'●' if n == focus else '○'} {n}" for n in names]
        lines.extend(rct_summary)
        annotate_box(ax, "\n".join(lines), (0.03, 0.97), theme, ha="left", va="top", fontsize=7.5)

        x_max = max(all_x) * 1.20
        y_max = max(all_y) * 1.28
        ax.set_xlim(0.0, x_max)
        ax.set_ylim(0.0, max(y_max, x_max * 0.52))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Z' / {unit}", fontsize=8.5)
        ax.set_ylabel(f"−Z'' / {unit}", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or "Electrochemical impedance (Nyquist)",
        label="Imaginary impedance −Z''",
        unit=unit,
        height_mm=height_mm,
        describe=f"1:1 equal-aspect Nyquist EIS plot ({unit})",
        facts=facts,
        measure_note="1:1 equal aspect ratio; symbols: measured, lines: Randles-CPE fit",
    )
