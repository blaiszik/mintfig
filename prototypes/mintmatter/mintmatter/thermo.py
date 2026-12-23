"""Thermodynamics panels: Binary convex hull and Gibbs ternary phase diagram (pure NumPy)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon

from mintfig.themes import Theme

from ._style import annotate_box, clean_axes, make_matter_panel


def _lower_convex_hull_2d(xs: np.ndarray, ys: np.ndarray) -> list[int]:
    order = sorted(range(len(xs)), key=lambda i: (float(xs[i]), float(ys[i])))
    hull: list[int] = []
    for idx in order:
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (xs[i2] - xs[i1]) * (ys[idx] - ys[i1]) - (ys[i2] - ys[i1]) * (xs[idx] - xs[i1])
            if cross <= 1e-12:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def convex_hull(
    x: Sequence[float],
    formation_energy: Sequence[float],
    *,
    labels: Sequence[str] = (),
    endmembers: tuple[str, str] = ("A", "B"),
    threshold_ev: float | None = 0.05,
    highlight: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic ``mintfig.Panel`` for a binary thermodynamic convex hull."""
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(formation_energy, dtype=float)
    lbls = list(labels) if labels else [f"x={v:.2f}" for v in xs]

    hull_idx = _lower_convex_hull_2d(xs, ys)
    hull_set = set(hull_idx)
    hx, hy = xs[hull_idx], ys[hull_idx]
    hull_interp = np.interp(xs, hx, hy)
    e_hull = ys - hull_interp

    deepest = int(np.argmin(ys))
    facts = [
        f"{len(hull_idx)} stable phases on hull; deepest: {lbls[deepest]} ({ys[deepest]:.3f} eV/atom)",
        f"{len(xs) - len(hull_idx)} metastable entries",
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=False, grid_y=True)
        ax._mintchem_domain = "convex_hull"  # type: ignore[attr-defined]

        if threshold_ev is not None and threshold_ev > 0:
            ax.fill_between(hx, hy, hy + threshold_ev, color=theme.accent_colors[0], alpha=0.12, zorder=1)
            anchor_x = 0.22
            anchor_y = float(np.interp(anchor_x, hx, hy)) + threshold_ev * 0.55
            ax.annotate(
                "",
                xy=(anchor_x, anchor_y),
                xytext=(0.14, 0.36),
                textcoords="axes fraction",
                arrowprops={"arrowstyle": "->", "color": theme.accent_colors[0], "lw": 0.8},
                zorder=6,
            )
            ax.text(
                0.03,
                0.31,
                f"≤ {threshold_ev * 1000:.0f} meV/atom\nsynthesizable band",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.8,
                color=theme.accent_colors[0],
                fontstyle="italic",
                zorder=7,
            )

        ax.axhline(0.0, color=theme.axis, linewidth=0.75, linestyle=":", zorder=2)
        ax.plot(hx, hy, color=theme.ink, linewidth=1.6, zorder=3)

        for i in range(len(xs)):
            if i in hull_set:
                continue
            within = threshold_ev is not None and e_hull[i] <= threshold_ev
            col = theme.accent_colors[1] if within else theme.context_line
            ax.plot([xs[i], xs[i]], [hull_interp[i], ys[i]], color=col, linewidth=0.8, linestyle="--", alpha=0.75, zorder=2)
            ax.scatter([xs[i]], [ys[i]], s=34, facecolor=theme.background, edgecolor=col, linewidth=1.35, zorder=5)
            if lbls[i] and within:
                ax.text(xs[i], ys[i] + 0.025, lbls[i], ha="center", va="bottom", fontsize=7.9, color=col, fontweight="bold", zorder=6)

        placed_hull: list[tuple[float, float]] = []
        for i in hull_idx:
            is_hi = highlight is not None and lbls[i] == highlight
            col = theme.accent_colors[0] if is_hi else theme.ink
            ax.scatter([xs[i]], [ys[i]], s=64 if is_hi else 46, color=col, edgecolor=theme.background, linewidth=0.9, zorder=6)
            if 0.0 < xs[i] < 1.0:
                tx, ty, ha = float(xs[i]), float(ys[i]) - 0.028, "center"
                for px, py in placed_hull:
                    if abs(tx - px) < 0.09 and abs(ty - py) < 0.06:
                        tx, ty, ha = float(xs[i]) + 0.035, float(ys[i]) - 0.010, "left"
                placed_hull.append((tx, ty))
                ax.text(tx, ty, lbls[i], ha=ha, va="top", fontsize=8.1, fontweight="bold" if is_hi else "normal", color=col, zorder=7)

        y_lo = float(np.min(ys))
        y_hi = max(float(np.max(ys)), 0.02)
        pad = max(0.08, (y_hi - y_lo) * 0.24)
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(y_lo - pad, y_hi + pad * 0.55)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels([endmembers[0], "0.25", "0.50", "0.75", endmembers[1]], fontsize=8.5)
        ax.set_xlabel(f"Composition x in {endmembers[0]}$_{{1-x}}${endmembers[1]}$_x$", fontsize=8.5)
        ax.set_ylabel("Formation energy ΔH$_f$ (eV/atom)", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or f"{endmembers[0]}–{endmembers[1]} binary convex hull",
        label="Formation energy (eV/atom)",
        unit="eV/atom",
        height_mm=height_mm,
        describe=f"Binary thermodynamic convex hull for {endmembers[0]}–{endmembers[1]}",
        facts=facts,
        measure_note="0 K DFT formation energy; filled markers lie on the stable hull",
    )


def _bary_to_xy(a: float, b: float, c: float) -> tuple[float, float]:
    s = a + b + c
    a, b, c = a / s, b / s, c / s
    return (b + 0.5 * c, (np.sqrt(3.0) / 2.0) * c)


def ternary(
    points: Sequence[tuple[float, float, float, str, bool]],
    *,
    corners: tuple[str, str, str] = ("A", "B", "C"),
    tie_lines: Sequence[tuple[int, int]] = (),
    highlight_region: Sequence[tuple[float, float, float]] = (),
    highlight_label: str | None = None,
    highlight_point: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic Gibbs ternary phase diagram ``mintfig.Panel``."""
    coords = [_bary_to_xy(a, b, c) for a, b, c, _, _ in points]
    stable_count = sum(1 for *_, st in points if st)
    facts = [f"{'-'.join(corners)} ternary diagram: {stable_count} stable phases, {len(points) - stable_count} metastable"]
    if highlight_point:
        facts.append(f"highlighted phase: {highlight_point}")

    def _draw(ax: Axes, theme: Theme) -> None:
        ax.set_facecolor(theme.background)
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")
        ax._mintchem_domain = "ternary"  # type: ignore[attr-defined]

        h_tri = float(np.sqrt(3.0) / 2.0)
        for t in (0.2, 0.4, 0.6, 0.8):
            p1, p2 = _bary_to_xy(t, 1 - t, 0), _bary_to_xy(t, 0, 1 - t)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=theme.grid, lw=0.45, zorder=1)
            p1, p2 = _bary_to_xy(1 - t, t, 0), _bary_to_xy(0, t, 1 - t)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=theme.grid, lw=0.45, zorder=1)
            p1, p2 = _bary_to_xy(1 - t, 0, t), _bary_to_xy(0, 1 - t, t)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=theme.grid, lw=0.45, zorder=1)
            if t in (0.4, 0.8):
                bx, by = _bary_to_xy(1 - t, t, 0)
                ax.text(bx, by - 0.024, f"{int(round(t * 100))}%", ha="center", va="top", fontsize=7.0, color=theme.muted)

        if len(highlight_region) >= 3:
            poly_xy = [_bary_to_xy(a, b, c) for a, b, c in highlight_region]
            ax.add_patch(
                Polygon(poly_xy, closed=True, facecolor=theme.accent_colors[0], edgecolor=theme.accent_colors[0], alpha=0.16, linewidth=1.0, zorder=2)
            )
            if highlight_label:
                cx = float(np.mean([p[0] for p in poly_xy]))
                cy = float(np.mean([p[1] for p in poly_xy]))
                ax.annotate("", xy=(cx, cy), xytext=(0.14, h_tri * 0.72), arrowprops={"arrowstyle": "->", "color": theme.accent_colors[0], "lw": 0.9}, zorder=6)
                ax.text(0.12, h_tri * 0.72, highlight_label, ha="right", va="center", fontsize=7.9, color=theme.accent_colors[0], fontweight="bold", zorder=7)

        ax.plot([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, h_tri, 0.0], color=theme.ink, lw=1.2, zorder=3)
        for i, j in tie_lines:
            ax.plot([coords[i][0], coords[j][0]], [coords[i][1], coords[j][1]], color=theme.axis, lw=0.9, zorder=3)

        ax.text(-0.04, -0.05, corners[0], ha="right", va="top", fontsize=9.2, fontweight="bold", color=theme.ink)
        ax.text(1.04, -0.05, corners[1], ha="left", va="top", fontsize=9.2, fontweight="bold", color=theme.ink)
        ax.text(0.50, h_tri + 0.04, corners[2], ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=theme.ink)

        interior_idx = 0
        for (a, b, c, lbl, is_stable), (px, py) in zip(points, coords, strict=True):
            is_hi = highlight_point is not None and lbl == highlight_point
            if is_stable:
                col = theme.accent_colors[0] if is_hi else theme.ink
                ax.scatter([px], [py], s=64 if is_hi else 42, color=col, edgecolor=theme.background, linewidth=0.85, zorder=6)
            else:
                col = theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#CD4324"
                ax.scatter([px], [py], s=36, facecolor=theme.background, edgecolor=col, linewidth=1.3, zorder=5)

            if max(a, b, c) >= 0.999 or not lbl:
                continue
            if c < 0.02:
                ax.text(px, py - 0.048, lbl, ha="center", va="top", fontsize=8.0, color=theme.ink, zorder=7)
            elif b < 0.02:
                ax.text(px - 0.045, py + 0.01, lbl, ha="right", va="center", fontsize=8.0, color=theme.ink, zorder=7)
            elif a < 0.02:
                ax.text(px + 0.045, py + 0.01, lbl, ha="left", va="center", fontsize=8.0, color=theme.ink, zorder=7)
            else:
                slot_y = h_tri * (0.50 - interior_idx * 0.17)
                interior_idx += 1
                ax.annotate("", xy=(px, py), xytext=(0.98, slot_y), arrowprops={"arrowstyle": "-", "color": col if is_hi else theme.context_line, "lw": 0.75}, zorder=6)
                ax.text(1.00, slot_y, lbl, ha="left", va="center", fontsize=8.0, fontweight="bold" if is_hi else "normal", color=col if is_hi else theme.ink, zorder=8)

        ax.set_xlim(-0.22, 1.32)
        ax.set_ylim(-0.14, h_tri + 0.14)

    return make_matter_panel(
        _draw,
        title=title or f"{'–'.join(corners)} ternary phase diagram",
        label="Mole fraction",
        height_mm=height_mm,
        describe=f"Gibbs ternary phase diagram for {'–'.join(corners)}",
        facts=facts,
        measure_note="filled: stable on hull; hollow: metastable; lines: 0 K tie-lines",
    )


def isotherm(
    p_rel: Sequence[float],
    uptake_ads: Sequence[float],
    *,
    uptake_des: Sequence[float] | None = None,
    comparison: tuple[str, Sequence[float], Sequence[float]] | None = None,
    gas: str = "N₂ (77 K)",
    series_label: str = "MOF-5",
    unit: str = "cm³ (STP) g⁻¹",
    bet_summary: str | None = None,
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a style-agnostic BET / porous-material gas sorption isotherm ``mintfig.Panel``."""
    px = np.asarray(p_rel, dtype=float)
    qa = np.asarray(uptake_ads, dtype=float)
    qd = np.asarray(uptake_des, dtype=float) if uptake_des is not None else None
    facts = [f"{gas} sorption isotherm for {series_label}: max uptake {float(np.max(qa)):.0f} {unit}"]
    if bet_summary:
        facts.append(bet_summary.replace("\n", "; "))

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=True, grid_y=True)
        ax._mintchem_domain = "isotherm"  # type: ignore[attr-defined]
        col = theme.accent_colors[0]

        if comparison is not None:
            c_lbl, c_x, c_y = comparison
            ax.plot(c_x, c_y, color=theme.context_line, lw=1.25, ls="--", zorder=2)
            ax.scatter(c_x[::2], c_y[::2], s=18, facecolor=theme.background, edgecolor=theme.muted, lw=0.95, zorder=3)
            ax.text(float(c_x[-1]) - 0.02, float(c_y[-1]) - 0.045 * float(np.max(qa)), c_lbl, ha="right", va="top", fontsize=7.6, color=theme.muted, zorder=5)

        ax.plot(px, qa, color=col, lw=1.7, zorder=4)
        ax.scatter(px, qa, s=26, facecolor=col, edgecolor=theme.background, lw=0.7, zorder=5)
        if qd is not None:
            ax.plot(px, qd, color=col, lw=1.1, ls=":", alpha=0.85, zorder=3)
            ax.scatter(px[1::2], qd[1::2], s=24, facecolor=theme.background, edgecolor=col, lw=1.1, zorder=6)

        ax.fill_between(px, 0.0, qa, color=col, alpha=0.09, zorder=1)
        ax.text(float(px[-1]) - 0.02, float(qa[-1]) + 0.03 * float(np.max(qa)), f"{series_label} ({float(np.max(qa)):.0f})", ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=col, zorder=6)

        if bet_summary:
            annotate_box(ax, bet_summary, (0.97, 0.63), theme, ha="right", va="center", fontsize=7.6)

        # Clean inline symbol key (filled = adsorption, hollow = desorption)
        key_txt = "● adsorption   ○ desorption" if qd is not None else "● adsorption"
        ax.text(0.97, 0.05, key_txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color=theme.muted, zorder=6)

        ax.set_xlim(-0.02, 1.03)
        ax.set_ylim(0.0, float(np.max(qa)) * 1.18)
        ax.set_xlabel(f"Relative pressure P / P₀ ({gas})", fontsize=8.5)
        ax.set_ylabel(f"Uptake ({unit})", fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or f"{gas} adsorption–desorption isotherm",
        label="N₂ uptake (STP)",
        unit="cm³/g",
        height_mm=height_mm,
        describe=f"Porous-material {gas} sorption isotherm ({series_label})",
        facts=facts,
        measure_note=f"filled: adsorption; hollow: desorption; {gas}",
    )
