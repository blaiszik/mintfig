"""Electronic structure panels: Band structure + aligned projected DOS (pDOS)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes

from mintfig.themes import Theme

from ._style import clean_axes, make_matter_panel


def band_dos(
    k_dist: Sequence[float],
    bands: Sequence[Sequence[float]],
    *,
    k_ticks: Sequence[tuple[float, str]],
    dos_energy: Sequence[float] | None = None,
    pdos: Mapping[str, Sequence[float]] | None = None,
    fermi: float = 0.0,
    ylim: tuple[float, float] = (-3.5, 4.5),
    band_gap: tuple[float, float, float, str] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
) -> object:
    """Return a style-agnostic ``mintfig.Panel`` for band structure + aligned pDOS."""
    k_arr = np.asarray(k_dist, dtype=float)
    band_arrs = [np.asarray(b, dtype=float) - float(fermi) for b in bands]
    dos_e = np.asarray(dos_energy, dtype=float) - float(fermi) if dos_energy is not None else None
    pdos_map = {k: np.asarray(v, dtype=float) for k, v in (pdos or {}).items()}

    facts: list[str] = [f"{len(band_arrs)} bands across {'–'.join(lbl for _, lbl in k_ticks)}"]
    if band_gap is not None:
        _, vbm, cbm, gap_lbl = band_gap
        facts.append(f"band gap: {cbm - vbm:.2f} eV ({gap_lbl.replace(chr(10), ' ')})")

    def _draw(ax: Axes, theme: Theme) -> None:
        has_dos = dos_e is not None and bool(pdos_map)
        if has_dos:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_axis_off()
            ax_b = ax.inset_axes([0.0, 0.0, 0.67, 1.0])
            ax_d = ax.inset_axes([0.75, 0.0, 0.25, 1.0])
        else:
            ax_b, ax_d = ax, None

        clean_axes(ax_b, theme, grid_x=False, grid_y=False)
        ax_b._mintchem_domain = "band_structure"  # type: ignore[attr-defined]
        ax_b._mintchem_has_fermi = True  # type: ignore[attr-defined]

        if band_gap is not None:
            kx, vbm, cbm, gap_lbl = band_gap
            ax_b.axhspan(vbm, cbm, color=theme.accent_colors[0], alpha=0.09, zorder=1)
            ax_b.annotate(
                "",
                xy=(kx, cbm),
                xytext=(kx, vbm),
                arrowprops={"arrowstyle": "<->", "color": theme.accent_colors[0], "lw": 1.2, "shrinkA": 0, "shrinkB": 0},
                zorder=6,
            )
            k_mid = 0.5 * (k_arr[0] + k_arr[-1])
            on_left = kx > k_mid
            offset_k = (k_arr[-1] - k_arr[0]) * 0.03
            ax_b.text(
                kx - offset_k if on_left else kx + offset_k,
                0.5 * (vbm + cbm),
                gap_lbl,
                color=theme.accent_colors[0],
                fontsize=8.2,
                fontweight="bold",
                va="center",
                ha="right" if on_left else "left",
                bbox={"boxstyle": "round,pad=0.20", "facecolor": theme.background, "edgecolor": "none", "alpha": 0.90},
                zorder=7,
            )

        for pos, _ in k_ticks:
            ax_b.axvline(pos, color=theme.grid, linewidth=0.7, zorder=1)
        ax_b.axhline(0.0, color=theme.ink, linewidth=0.85, linestyle="--", alpha=0.75, zorder=2)

        val_color = theme.ink
        cond_color = theme.accent_colors[0]
        for b in band_arrs:
            is_cond = float(np.nanmin(b)) >= -0.05
            ax_b.plot(
                k_arr,
                b,
                color=cond_color if is_cond else val_color,
                linewidth=1.35 if is_cond else 1.15,
                alpha=0.95 if is_cond else 0.84,
                zorder=4,
            )

        ax_b.set_xlim(float(k_arr[0]), float(k_arr[-1]))
        ax_b.set_ylim(*ylim)
        lo_tick = int(np.ceil(ylim[0]))
        hi_tick = int(np.floor(ylim[1]))
        ax_b.set_yticks(list(range(lo_tick, hi_tick + 1)))
        ax_b.set_xticks([pos for pos, _ in k_ticks])
        ax_b.set_xticklabels([lbl for _, lbl in k_ticks], fontsize=8.6)
        ax_b.set_ylabel("E − E$_F$ (eV)", fontsize=8.6)
        ax_b.text(
            0.025,
            (0.0 - ylim[0]) / (ylim[1] - ylim[0]) + 0.025,
            "E$_F$",
            transform=ax_b.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.0,
            color=theme.muted,
            fontstyle="italic",
            bbox={"boxstyle": "round,pad=0.10", "facecolor": theme.background, "edgecolor": "none", "alpha": 0.85},
            zorder=7,
        )

        if ax_d is not None and dos_e is not None:
            clean_axes(ax_d, theme, grid_x=False, grid_y=False)
            ax_d.axhline(0.0, color=theme.ink, linewidth=0.85, linestyle="--", alpha=0.75, zorder=2)
            if band_gap is not None:
                ax_d.axhspan(band_gap[1], band_gap[2], color=theme.accent_colors[0], alpha=0.09, zorder=1)

            total = np.zeros_like(dos_e)
            for vals in pdos_map.values():
                total = total + vals
            ax_d.plot(total, dos_e, color=theme.context_line, linewidth=0.9, zorder=2)
            ax_d.fill_betweenx(dos_e, 0.0, total, color=theme.context_fill, alpha=0.24, zorder=1)

            colors = list(theme.series_colors)
            max_dos = max(float(np.nanmax(total)), 1e-6)
            y_span = max(float(ylim[1] - ylim[0]), 1e-6)
            y_pad = 0.12 * y_span
            min_sep = 0.20 * y_span
            label_y_slots: list[float] = []
            for idx, (orb, vals) in enumerate(pdos_map.items()):
                col = colors[idx % len(colors)]
                ax_d.plot(vals, dos_e, color=col, linewidth=1.35, zorder=4)
                ax_d.fill_betweenx(dos_e, 0.0, vals, color=col, alpha=0.20, zorder=3)
                peak_idx = int(np.nanargmax(vals))
                py = max(ylim[0] + y_pad, min(ylim[1] - y_pad, float(dos_e[peak_idx])))
                for prev_y in label_y_slots:
                    if abs(py - prev_y) < min_sep:
                        py = prev_y + (min_sep * 1.1 if py >= prev_y else -min_sep * 1.1)
                py = max(ylim[0] + y_pad, min(ylim[1] - y_pad, py))
                label_y_slots.append(py)
                ax_d.text(
                    max_dos * 1.08, py, orb, color=col, fontsize=7.9, fontweight="bold",
                    ha="left", va="center",
                    bbox={"boxstyle": "round,pad=0.10", "facecolor": theme.background, "edgecolor": "none", "alpha": 0.92},
                    zorder=6,
                )

            ax_d.set_xlim(0.0, max_dos * 1.85)
            ax_d.set_ylim(*ylim)
            ax_d.set_yticklabels([])
            ax_d.tick_params(axis="y", length=0)
            ax_d.set_xticks([])
            ax_d.set_xlabel("pDOS", fontsize=8.3)

    return make_matter_panel(
        _draw,
        title=title or "Electronic band structure and projected DOS",
        label="E − E_F (eV)",
        unit="eV",
        height_mm=height_mm,
        describe="Electronic band structure with aligned projected density of states",
        facts=facts,
        measure_note="referenced to Fermi level (E − E_F = 0 eV)",
    )
