"""MLIP / materials-ML parity plot with 1:1 square aspect, density colorbar, and residual inset."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes

from mintfig.themes import Theme

from ._style import annotate_box, clean_axes, make_matter_panel, seq_cmap


def parity(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    xlabel: str = "DFT reference (eV/Å)",
    ylabel: str = "MLIP prediction (eV/Å)",
    unit: str = "eV/Å",
    error_scale: float = 1000.0,
    error_unit: str = "meV/Å",
    gridsize: int = 34,
    show_residual_inset: bool = True,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic DFT-vs-MLIP parity ``mintfig.Panel``."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    err_scaled = err * error_scale
    mae = float(np.mean(np.abs(err_scaled)))
    rmse = float(np.sqrt(np.mean(err_scaled**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    facts = [f"MAE = {mae:.1f} {error_unit}, RMSE = {rmse:.1f} {error_unit}, R² = {r2:.4f} (n = {len(yt):,})"]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=True, grid_y=True)
        ax._mintchem_domain = "parity"  # type: ignore[attr-defined]

        lo = float(min(np.min(yt), np.min(yp)))
        hi = float(max(np.max(yt), np.max(yp)))
        span = max(hi - lo, 1e-6)
        lim = (lo - 0.06 * span, hi + 0.06 * span)

        cmap = seq_cmap(theme, "mintmatter_parity")
        hb = None
        if len(yt) >= 150:
            hb = ax.hexbin(
                yt, yp, gridsize=gridsize, extent=(lim[0], lim[1], lim[0], lim[1]),
                cmap=cmap, mincnt=1, bins="log", linewidths=0.45, zorder=3,
            )
        else:
            ax.scatter(yt, yp, s=22, color=theme.accent_colors[0], alpha=0.72, edgecolors="none", zorder=3)

        ax.plot([lim[0], lim[1]], [lim[0], lim[1]], color=theme.ink, linewidth=1.1, linestyle="--", zorder=5)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)

        annotate_box(
            ax,
            f"MAE  {mae:.1f} {error_unit}\nRMSE {rmse:.1f} {error_unit}\nR²     {r2:.4f}\nn = {len(yt):,}",
            (0.04, 0.96), theme, ha="left", va="top", fontsize=7.9,
        )

        if show_residual_inset and len(err_scaled) >= 30:
            ins = ax.inset_axes([0.56, 0.09, 0.40, 0.28])
            ins.set_facecolor(theme.background)
            for s in ("top", "right", "left"):
                ins.spines[s].set_visible(False)
            ins.spines["bottom"].set_color(theme.axis)
            ins.spines["bottom"].set_linewidth(0.6)
            bound = max(float(np.percentile(np.abs(err_scaled), 99)), mae * 2.5, 1.0)
            ins.hist(np.clip(err_scaled, -bound, bound), bins=22, color=theme.accent_colors[0], alpha=0.68, edgecolor="none")
            ins.axvline(0.0, color=theme.ink, lw=0.75, ls="--")
            ins.set_yticks([])
            ins.set_xlim(-bound, bound)
            ins.tick_params(axis="x", labelsize=7.0, length=2.0, colors=theme.muted)
            ins.set_title(f"Residual ({error_unit})", fontsize=7.2, color=theme.muted, pad=2.0)

        if hb is not None:
            cax = ax.inset_axes([1.03, 0.12, 0.045, 0.76])
            cbar = ax.figure.colorbar(hb, cax=cax)
            cbar.outline.set_edgecolor(theme.grid)
            cbar.outline.set_linewidth(0.6)
            cbar.ax.tick_params(labelsize=7.2, length=2.0, colors=theme.muted)
            cbar.set_label("log₁₀ count", fontsize=7.5, color=theme.muted, labelpad=3.0)

    return make_matter_panel(
        _draw,
        title=title or "DFT vs MLIP parity",
        label=ylabel,
        unit=unit,
        height_mm=height_mm,
        describe=f"Parity plot with 1:1 aspect ratio and residual inset (MAE={mae:.1f} {error_unit}, R²={r2:.4f})",
        facts=facts,
        measure_note="1:1 square axes; log hexbin density; inset shows prediction residual",
    )
