"""Catalysis panels: Free-energy reaction coordinate diagrams and Sabatier volcano plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes

from mintfig.themes import Theme

from ._style import clean_axes, make_matter_panel


def reaction_profile(
    steps: Sequence[str],
    pathways: Mapping[str, Sequence[float]],
    *,
    highlight: str | None = None,
    rds: tuple[str, int, str] | None = None,
    unit: str = "eV",
    conditions: str = "U = 0 V vs. RHE, 298 K",
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic stepwise free-energy reaction profile ``mintfig.Panel``."""
    step_list = list(steps)
    names = list(pathways.keys())
    focus = highlight if highlight in pathways else (names[-1] if names else None)

    facts: list[str] = []
    for name, energies in pathways.items():
        arr = np.asarray(energies, dtype=float)
        diffs = np.diff(arr)
        max_up = float(np.max(diffs)) if len(diffs) else 0.0
        facts.append(f"{name}: max uphill step {max_up:+.2f} {unit}")

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=True)
        ax._mintchem_domain = "reaction_profile"  # type: ignore[attr-defined]

        slab_half = 0.24
        n_steps = len(step_list)
        xs = np.arange(n_steps, dtype=float)
        ax.axhline(0.0, color=theme.axis, linewidth=0.75, linestyle=":", zorder=1)

        all_vals: list[float] = [0.0]
        for name, raw_e in pathways.items():
            vals = np.asarray(raw_e, dtype=float)
            all_vals.extend(vals.tolist())
            is_focus = name == focus
            col = theme.accent_colors[0] if is_focus else theme.muted
            z = 5 if is_focus else 3

            for i in range(n_steps):
                ax.plot([xs[i] - slab_half, xs[i] + slab_half], [vals[i], vals[i]], color=col, lw=2.6 if is_focus else 1.8, alpha=0.98 if is_focus else 0.72, solid_capstyle="butt", zorder=z)
                if i + 1 < n_steps:
                    ax.plot([xs[i] + slab_half, xs[i + 1] - slab_half], [vals[i], vals[i + 1]], color=col, lw=1.05 if is_focus else 0.85, ls="--", alpha=0.78 if is_focus else 0.58, zorder=z - 1)

            if is_focus:
                for i in range(n_steps):
                    lbl_v = "0.00" if abs(vals[i]) < 1e-9 else f"{vals[i]:+.2f}".replace("-", "−")
                    if -0.22 < vals[i] < 0.0:
                        ty, va = 0.06, "bottom"
                    elif i == n_steps - 1:
                        ty, va = vals[i] - 0.14, "top"
                    else:
                        ty, va = vals[i] + 0.09, "bottom"
                    ax.text(xs[i], ty, lbl_v, ha="center", va=va, fontsize=7.6, color=col, fontweight="bold", zorder=7)

        if rds is not None:
            path_name, step_idx, rds_lbl = rds
            if path_name in pathways and 0 <= step_idx < n_steps - 1:
                arr = np.asarray(pathways[path_name], dtype=float)
                y0, y1 = float(arr[step_idx]), float(arr[step_idx + 1])
                x_mid = 0.5 * (xs[step_idx] + xs[step_idx + 1])
                rds_col = theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#CD4324"
                ax.annotate("", xy=(x_mid, y1), xytext=(x_mid, y0), arrowprops={"arrowstyle": "<->", "color": rds_col, "lw": 1.25, "shrinkA": 1, "shrinkB": 1}, zorder=6)
                lbl_y = min(y0, y1) - 0.24
                ax.text(x_mid - 0.05, lbl_y, rds_lbl, ha="center", va="top", fontsize=7.6, color=rds_col, fontweight="bold", zorder=8)
                ax.annotate("", xy=(x_mid, min(y0, y1) - 0.02), xytext=(x_mid - 0.05, lbl_y + 0.03), arrowprops={"arrowstyle": "-", "color": rds_col, "lw": 0.75}, zorder=6)

        for j, name in enumerate(names):
            is_focus = name == focus
            col = theme.accent_colors[0] if is_focus else theme.muted
            ax.text(0.025, 0.96 - j * 0.09, f"━━  {name}", transform=ax.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold" if is_focus else "normal", color=col, zorder=7)

        y_lo, y_hi = min(all_vals), max(all_vals)
        pad = max(0.35, (y_hi - y_lo) * 0.24)
        ax.set_xlim(-0.55, n_steps - 0.45)
        ax.set_ylim(y_lo - pad * 1.15, y_hi + pad * 1.25)
        ax.set_xticks(xs)
        ax.set_xticklabels(step_list, fontsize=8.2)
        ax.set_xlabel("Reaction coordinate", fontsize=8.5)
        ax.set_ylabel(f"Free energy ΔG ({unit})", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or "Reaction free-energy diagram",
        label=f"ΔG ({unit})",
        unit=unit,
        height_mm=height_mm,
        describe=f"Stepwise free-energy reaction coordinate ({conditions})",
        facts=facts,
        measure_note=f"{conditions}; horizontal bars are intermediates",
    )


def volcano(
    descriptor_x: Sequence[float],
    volcano_y: Sequence[float],
    catalysts: Sequence[tuple[float, float, str, bool]],
    *,
    apex_x: float,
    xlabel: str = "Binding descriptor ΔG(*OH) (eV)",
    ylabel: str = "Negative overpotential −η_OER (V)",
    left_regime: str = "Strong binding\n(desorption limited)",
    right_regime: str = "Weak binding\n(activation limited)",
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic Sabatier activity volcano ``mintfig.Panel``."""
    vx = np.asarray(descriptor_x, dtype=float)
    vy = np.asarray(volcano_y, dtype=float)
    best = max(catalysts, key=lambda c: c[1])
    facts = [
        f"volcano apex at descriptor = {apex_x:.2f} eV; top candidate: {best[2]} ({best[1]:.2f})",
        f"{len(catalysts)} catalysts compared",
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=True)
        ax._mintchem_domain = "volcano"  # type: ignore[attr-defined]

        ax.plot(vx, vy, color=theme.context_line, linewidth=1.6, linestyle="--", zorder=2)
        y_base_fill = float(np.min(vy)) - 0.06 * max(float(np.max(vy) - np.min(vy)), 1e-6)
        ax.fill_between(vx, y_base_fill, vy, color=theme.grid, alpha=0.35, zorder=1)
        apex_y = float(np.interp(apex_x, vx, vy))
        ax.plot([apex_x, apex_x], [y_base_fill, apex_y], color=theme.accent_colors[0], linewidth=0.95, linestyle=":", alpha=0.85, zorder=2)

        ax.text(0.03, 0.96, left_regime, transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=theme.muted, fontstyle="italic", zorder=5)
        ax.text(0.97, 0.96, right_regime, transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=theme.muted, fontstyle="italic", zorder=5)

        x_span = max(float(np.max(vx) - np.min(vx)), 1e-6)
        y_span = max(float(np.max(vy) - np.min(vy)), 1e-6)
        placed: list[tuple[float, float]] = []
        for cx, cy, lbl, is_exp in sorted(catalysts, key=lambda c: c[0]):
            is_hi = highlight is not None and lbl == highlight
            col = theme.accent_colors[0] if is_hi else (theme.ink if is_exp else theme.accent_colors[1])
            ax.scatter(
                [cx], [cy], s=64 if is_hi else 40, marker="o" if is_exp else "D",
                facecolor=col if is_exp else theme.background,
                edgecolor=theme.background if is_exp else col,
                linewidth=1.1 if is_exp else 1.35, zorder=6 if is_hi else 5,
            )
            if abs(cx - apex_x) < 0.08 * x_span:
                tx, ty, ha, va = cx, cy + 0.08 * y_span, "center", "bottom"
            elif cx < apex_x:
                # Far-left points sit cleanly below/right of curve to stay clear of left_regime note
                if (cx - float(np.min(vx))) < 0.22 * x_span:
                    tx, ty, ha, va = cx + 0.035 * x_span, cy - 0.06 * y_span, "left", "top"
                else:
                    tx, ty, ha, va = cx - 0.035 * x_span, cy + 0.07 * y_span, "right", "bottom"
            else:
                # Far-right points sit cleanly below/left of curve to stay clear of right_regime note
                if (float(np.max(vx)) - cx) < 0.25 * x_span:
                    tx, ty, ha, va = cx - 0.035 * x_span, cy - 0.06 * y_span, "right", "top"
                else:
                    tx, ty, ha, va = cx + 0.035 * x_span, cy + 0.07 * y_span, "left", "bottom"
            for px, py in placed:
                if abs(tx - px) < 0.14 * x_span and abs(ty - py) < 0.12 * y_span:
                    ty = py + (0.14 * y_span if va == "bottom" else -0.14 * y_span)
            placed.append((tx, ty))
            ax.text(
                tx, ty, lbl, ha=ha, va=va, fontsize=7.6,
                fontweight="bold" if is_hi else "normal",
                color=col if is_hi else theme.ink,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": theme.background, "edgecolor": "none", "alpha": 0.90},
                zorder=7,
            )

        ax.text(
            0.50, 0.03, "● exp.   ◇ DFT   -- Sabatier limit",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2, color=theme.muted, zorder=6,
        )

        ax.set_xlim(float(np.min(vx)) - 0.05 * x_span, float(np.max(vx)) + 0.05 * x_span)
        y_all = list(vy) + [c[1] for c in catalysts]
        ax.set_ylim(min(y_all) - 0.30 * y_span, max(y_all) + 0.44 * y_span)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or "Sabatier activity volcano",
        label=ylabel.replace("$", ""),
        height_mm=height_mm,
        describe="Sabatier volcano plot with scaling-relation limbs and candidate catalysts",
        facts=facts,
        measure_note="dashed curve: theoretical scaling limit; apex marks optimal binding",
    )
