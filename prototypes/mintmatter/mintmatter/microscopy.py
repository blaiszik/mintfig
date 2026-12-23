"""Microscopy image panel (HRTEM / SEM / AFM / EDS) with calibrated scale bar & live 2D FFT inset."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from PIL import Image

from mintfig.themes import Theme

from ._style import make_matter_panel

_BANNED_CMAPS = frozenset({"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral"})


def micrograph(
    image: np.ndarray | str | Path,
    *,
    nm_per_px: float,
    scalebar_nm: float = 2.0,
    scalebar_unit: str = "nm",
    cmap: str = "gray",
    fft_inset: bool = False,
    fft_label: str = "FFT",
    d_spacing: tuple[tuple[float, float], tuple[float, float], str] | None = None,
    zoom_box: tuple[int, int, int, int] | None = None,
    title: str | None = None,
    height_mm: float = 66.0,
) -> object:
    """Return a publication-grade microscopy ``mintfig.Panel`` with calibrated scale bar.

    Supports NumPy arrays or image file paths, computes a live 2D FFT diffraction inset in
    pure NumPy when ``fft_inset=True``, and rejects non-perceptual colormaps (jet/rainbow).
    """
    if cmap.lower() in _BANNED_CMAPS:
        raise ValueError(f"Colormap {cmap!r} is banned for microscopy/EDS; use 'gray', 'viridis', 'cividis', or 'inferno'.")

    if isinstance(image, (str, Path)):
        arr = np.asarray(Image.open(image).convert("L"), dtype=float)
    else:
        arr = np.asarray(image, dtype=float)
    h, w = arr.shape[:2]
    fov_w = w * nm_per_px
    fov_h = h * nm_per_px

    facts = [
        f"micrograph {w}×{h} px (FOV {fov_w:.1f} × {fov_h:.1f} {scalebar_unit}; scale bar {scalebar_nm:g} {scalebar_unit})",
    ]
    if d_spacing is not None:
        facts.append(f"measured lattice spacing: {d_spacing[2]}")

    def _draw(ax: Axes, theme: Theme) -> None:
        ax.set_facecolor("#0C0E10")
        # Render grayscale intensity micrographs (TEM/SEM) as direct RGB so they are
        # treated as images rather than false-color scalar maps requiring a colorbar.
        if arr.ndim == 2 and cmap in ("gray", "grey", "Greys_r"):
            lo = float(np.nanmin(arr))
            hi = float(np.nanmax(arr))
            norm = np.clip((arr - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
            rgb = np.stack([norm, norm, norm], axis=-1)
            ax.imshow(rgb, origin="upper", interpolation="bicubic", aspect="equal")
        else:
            ax.imshow(arr, cmap=cmap, origin="upper", interpolation="bicubic", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(theme.axis)
            sp.set_linewidth(0.7)
        ax._mintchem_domain = "micrograph"  # type: ignore[attr-defined]
        ax._mintchem_has_scalebar = True  # type: ignore[attr-defined]
        ax._mintfig_has_scalebar = True  # type: ignore[attr-defined]

        # Calibrated scale bar in bottom-left with high-contrast dark backing
        bar_px = scalebar_nm / max(nm_per_px, 1e-9)
        pad_x = w * 0.05
        pad_y = h * 0.08
        y_bar = h - pad_y
        # Subtle dark backing pill behind scale bar & label so it reads cleanly over bright grains
        ax.add_patch(
            Rectangle(
                (pad_x - w * 0.02, y_bar - h * 0.115),
                bar_px + w * 0.04,
                h * 0.145,
                facecolor="#000000",
                edgecolor="none",
                alpha=0.58,
                zorder=5,
            )
        )
        ax.plot([pad_x, pad_x + bar_px], [y_bar, y_bar], color="#FFFFFF", linewidth=2.6, solid_capstyle="butt", zorder=6)
        lbl = f"{scalebar_nm:g} {scalebar_unit}"
        t_sb = ax.text(
            pad_x + 0.5 * bar_px,
            y_bar - h * 0.028,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#FFFFFF",
            zorder=7,
        )
        t_sb._mintfig_scalebar = True  # type: ignore[attr-defined]

        # Optional lattice-spacing d-spacing caliper directly on atomic fringes
        if d_spacing is not None:
            (x0, y0), (x1, y1), d_lbl = d_spacing
            col = theme.accent_colors[0] if cmap != "gray" else "#4FE3B8"
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops={"arrowstyle": "<->", "color": col, "lw": 1.35, "shrinkA": 0, "shrinkB": 0},
                zorder=7,
            )
            t_d = ax.text(
                0.5 * (x0 + x1),
                min(y0, y1) - h * 0.04,
                d_lbl,
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=col,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#0B0E11", "edgecolor": "none", "alpha": 0.78},
                zorder=8,
            )
            t_d._mintfig_scalebar = True  # type: ignore[attr-defined]

        # Optional live 2D FFT diffraction inset in top-right corner
        if fft_inset and arr.ndim == 2:
            win = np.outer(np.hanning(h), np.hanning(w))
            fft2 = np.fft.fftshift(np.fft.fft2((arr - np.mean(arr)) * win))
            power = np.log1p(np.abs(fft2))
            # Crop central 38% of reciprocal space where low-index Bragg spots sit
            cy, cx = h // 2, w // 2
            rh, rw = max(12, int(h * 0.19)), max(12, int(w * 0.19))
            crop = power[cy - rh : cy + rh, cx - rw : cx + rw]
            ins = ax.inset_axes([0.66, 0.62, 0.31, 0.34])
            ins.imshow(crop, cmap="inferno", origin="upper", interpolation="bilinear")
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_color("#FFFFFF")
                sp.set_linewidth(0.85)
            t_fft = ins.text(
                0.08,
                0.90,
                fft_label,
                transform=ins.transAxes,
                ha="left",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color="#FFFFFF",
                zorder=8,
            )
            t_fft._mintfig_scalebar = True  # type: ignore[attr-defined]

        # Optional zoomed ROI inset
        elif zoom_box is not None:
            zx, zy, zw, zh = zoom_box
            col = "#4FE3B8"
            ax.add_patch(Rectangle((zx, zy), zw, zh, facecolor="none", edgecolor=col, linewidth=1.2, zorder=6))
            ins = ax.inset_axes([0.66, 0.62, 0.31, 0.34])
            ins.imshow(arr[zy : zy + zh, zx : zx + zw], cmap=cmap, origin="upper", interpolation="bicubic")
            ins.set_xticks([])
            ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_color(col)
                sp.set_linewidth(1.0)

    return make_matter_panel(
        _draw,
        title=title or "Microscopy image",
        height_mm=height_mm,
        describe=f"Calibrated micrograph ({scalebar_nm:g} {scalebar_unit} scale bar)",
        facts=facts,
        measure_note=f"calibrated scale bar ({scalebar_nm:g} {scalebar_unit})" + ("; inset: 2D FFT" if fft_inset else ""),
    )
