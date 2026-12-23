"""Powder X-ray diffraction (XRD) & Rietveld refinement panel."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes

from mintfig.themes import Theme

from ._style import annotate_box, clean_axes, make_matter_panel


def xrd(
    two_theta: Sequence[float],
    intensity: Sequence[float],
    *,
    calculated: Sequence[float] | None = None,
    gof: Mapping[str, float] | None = None,
    radiation: str = "Cu Kα (λ = 1.5406 Å)",
    peaks: Sequence[tuple[float, str]] = (),
    reference_sticks: Sequence[tuple[float, float]] = (),
    reference_label: str = "Bragg positions",
    impurity_peaks: Sequence[tuple[float, str]] = (),
    xlim: tuple[float, float] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
) -> object:
    """Return a style-agnostic ``mintfig.Panel`` for powder XRD or full Rietveld refinement."""
    tt = np.asarray(two_theta, dtype=float)
    inten = np.asarray(intensity, dtype=float)
    scale = max(float(np.nanmax(inten)), 1e-9) / 100.0
    norm_obs = inten / scale
    norm_calc = np.asarray(calculated, dtype=float) / scale if calculated is not None else None
    is_rietveld = norm_calc is not None

    top_idx = int(np.nanargmax(norm_obs))
    facts = [
        f"strongest reflection at 2θ = {tt[top_idx]:.2f}° ({radiation})",
        f"{len(peaks)} indexed reflections",
    ]
    if is_rietveld and gof:
        facts.append("Rietveld refinement (" + ", ".join(f"{k}={v:.2f}" for k, v in gof.items()) + ")")

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=False)
        ax._mintchem_domain = "rietveld" if is_rietveld else "xrd"  # type: ignore[attr-defined]
        ax._mintchem_radiation = radiation  # type: ignore[attr-defined]
        ax._mintchem_has_diff = is_rietveld  # type: ignore[attr-defined]

        x_lo, x_hi = xlim if xlim else (float(tt[0]), float(tt[-1]))
        x_span = x_hi - x_lo

        if is_rietveld and norm_calc is not None:
            stride = max(1, len(tt) // 170)
            ax.scatter(
                tt[::stride],
                norm_obs[::stride],
                s=11,
                facecolor="none",
                edgecolor=theme.ink,
                linewidth=0.65,
                alpha=0.72,
                zorder=3,
            )
            calc_col = theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#CD4324"
            ax.plot(tt, norm_calc, color=calc_col, linewidth=1.25, zorder=4)

            diff = norm_obs - norm_calc
            diff_offset = -24.0
            ax.axhline(diff_offset, color=theme.grid, linewidth=0.7, linestyle=":", zorder=1)
            ax.plot(tt, diff + diff_offset, color=theme.accent_colors[0], linewidth=0.95, alpha=0.90, zorder=3)
            ax.text(
                x_hi - x_span * 0.01,
                diff_offset - 5.0,
                "Y$_{obs}$ − Y$_{calc}$",
                ha="right",
                va="top",
                fontsize=7.6,
                color=theme.accent_colors[0],
                zorder=6,
            )

            if reference_sticks:
                for sx, _ in reference_sticks:
                    ax.vlines(float(sx), -6.0, -13.5, color=theme.accent_colors[0], linewidth=1.15, zorder=3)

            lines = ["○ Y_obs   — Y_calc", f"│ {reference_label}"]
            if gof:
                gof_parts = []
                for k, v in gof.items():
                    if k.lower() in {"rwp", "r_wp"}:
                        gof_parts.append(f"R$_w$$_p$ = {v:.1f}%")
                    elif k.lower() in {"rp", "r_p"}:
                        gof_parts.append(f"R$_p$ = {v:.1f}%")
                    elif k.lower() in {"chi2", "gof"}:
                        gof_parts.append(f"χ² = {v:.2f}")
                    else:
                        gof_parts.append(f"{k} = {v:.2f}")
                lines.append(" · ".join(gof_parts))
            annotate_box(ax, "\n".join(lines), (0.985, 0.97), theme, ha="right", va="top", fontsize=7.5)
            y_min = -40.0
        else:
            ax.plot(tt, norm_obs, color=theme.ink, linewidth=1.25, zorder=4)
            ax.fill_between(tt, 0.0, norm_obs, color=theme.accent_colors[0], alpha=0.09, zorder=2)
            y_min = -4.0
            if reference_sticks:
                y_min = -28.0
                ax.axhline(0.0, color=theme.axis, linewidth=0.75, zorder=3)
                max_sh = max(max(float(h) for _, h in reference_sticks), 1e-9)
                for sx, sh in reference_sticks:
                    ax.vlines(float(sx), 0.0, -22.0 * (float(sh) / max_sh), color=theme.accent_colors[0], linewidth=1.35, zorder=3)
                ax.text(
                    0.985, 0.96, f"│ {reference_label}", transform=ax.transAxes,
                    fontsize=8.0, color=theme.accent_colors[0], fontweight="bold", ha="right", va="top", zorder=6,
                )

        placed: list[tuple[float, float]] = []
        for pos, hkl in sorted(peaks, key=lambda p: p[0]):
            idx = int(np.argmin(np.abs(tt - pos)))
            y_peak = float(norm_obs[idx])
            y_lbl = y_peak + 5.5
            for px, py in placed:
                if abs(pos - px) < x_span * 0.085 and abs(y_lbl - py) < 12.5:
                    y_lbl = max(y_lbl, py + 12.5)
            placed.append((pos, y_lbl))
            if y_lbl - y_peak > 9.5:
                ax.plot([pos, pos], [y_peak + 1.8, y_lbl - 2.0], color=theme.context_line, linewidth=0.65, zorder=3)
            ax.text(pos, y_lbl, hkl, ha="center", va="bottom", fontsize=7.8, color=theme.ink, fontweight="bold", zorder=6)

        imp_col = theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#CD4324"
        for pos, tag in impurity_peaks:
            idx = int(np.argmin(np.abs(tt - pos)))
            y_peak = float(norm_obs[idx])
            ax.scatter([pos], [y_peak + 4.5], marker="v", s=24, color=imp_col, zorder=6)
            tx = pos - x_span * 0.045
            ax.annotate("", xy=(pos, y_peak + 7.5), xytext=(tx, y_peak + 44.0), arrowprops={"arrowstyle": "-", "color": imp_col, "lw": 0.75}, zorder=6)
            ax.text(tx, y_peak + 45.5, tag, ha="center", va="bottom", fontsize=7.9, color=imp_col, fontweight="bold", zorder=7)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_min, 124.0)
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50", "100"])
        ax.set_xlabel(f"2θ (deg) · {radiation}", fontsize=8.5)
        ax.set_ylabel("Relative intensity (%)", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or ("Rietveld powder XRD refinement" if is_rietveld else "Powder X-ray diffraction pattern"),
        label="Relative intensity (%)",
        unit="%",
        height_mm=height_mm,
        describe=f"{'Rietveld refinement' if is_rietveld else 'Powder XRD'} ({radiation})",
        facts=facts,
        measure_note=(
            f"{radiation}; observed circles, calculated line, Bragg ticks, and residual"
            if is_rietveld
            else f"{radiation}; normalized to strongest reflection"
        ),
    )
