"""Creative multi-modal materials & chemistry panels (zero extra dependencies).

- ``arrhenius()`` — Dual-axis Arrhenius conductivity plot (bottom 1000/T K⁻¹,
  top nonlinear T °C, activation energy E_a fits, target benchmark band).
- ``ashby()`` — Materials-selection Ashby log–log property chart with translucent
  family envelopes, diagonal merit-index guidelines, and hero materials.
- ``operando_contour()`` — Synchronized galvanostatic voltage curve + 2D operando
  in-situ XRD/spectroscopy contour map (Nature Energy / JACS battery standard).
- ``chem_space()`` — AI-guided discovery / SAR Pareto landscape with candidate
  density contours, synthesis target window, Pareto frontier, and top hits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Ellipse, Rectangle
from mintfig.themes import Theme

from ._style import annotate_box, clean_axes, is_dark_theme, make_matter_panel


# --------------------------------------------------------------------------- #
# 1. Dual-Axis Arrhenius Ionic Conductivity Plot (1000/T + Top °C Axis)
# --------------------------------------------------------------------------- #
def arrhenius(
    series: Mapping[str, tuple[Sequence[float], Sequence[float], float]],
    *,
    highlight: str | None = None,
    target_sigma: tuple[float, str] | None = (10.0, "Liquid electrolyte (10 mS cm⁻¹)"),
    ylabel: str = "Ionic conductivity σ (mS cm⁻¹)",
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a dual-axis Arrhenius plot (bottom ``1000/T`` in K⁻¹, top ``T`` in °C).

    Parameters
    ----------
    series:
        ``{name: (temps_celsius, sigma_mS_cm, Ea_eV)}``.
    """
    names = list(series.keys())
    focus = highlight if highlight in series else (names[-1] if names else None)
    facts = [
        f"Arrhenius conductivity across {len(names)} materials: "
        + ", ".join(f"{n} (E_a={series[n][2]:.2f} eV)" for n in names)
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=True, grid_y=True)
        ax._mintchem_domain = "arrhenius"  # type: ignore[attr-defined]

        all_inv_t: list[float] = []
        all_sig: list[float] = []

        if target_sigma is not None:
            t_val, t_lbl = target_sigma
            ax.axhline(t_val, color=theme.accent_colors[0], lw=0.95, ls="--", alpha=0.75, zorder=2)
            ax.axhspan(t_val, t_val * 35.0, color=theme.accent_colors[0], alpha=0.06, zorder=1)
            ax.text(0.97, 0.96, t_lbl, transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=theme.accent_colors[0], fontweight="bold", zorder=6)

        pal = [theme.accent_colors[0], theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#CD4324", theme.muted, "#64748B"]
        non_focus_i = 0
        legend_rows: list[tuple[str, str, bool]] = []
        for name, (t_c, sig, ea_ev) in series.items():
            tc = np.asarray(t_c, dtype=float)
            inv_t = 1000.0 / (tc + 273.15)
            sv = np.asarray(sig, dtype=float)
            all_inv_t.extend(inv_t.tolist())
            all_sig.extend(sv.tolist())

            is_focus = name == focus
            if is_focus:
                col = pal[0]
            else:
                non_focus_i += 1
                col = pal[min(non_focus_i, len(pal) - 1)]

            order = np.argsort(inv_t)
            ax.plot(inv_t[order], sv[order], color=col, lw=1.8 if is_focus else 1.2, zorder=5 if is_focus else 3)
            ax.scatter(
                inv_t, sv,
                s=34 if is_focus else 22,
                marker="o" if is_focus else "s",
                facecolor=col if is_focus else theme.background,
                edgecolor=theme.background if is_focus else col,
                linewidth=0.8 if is_focus else 1.15,
                zorder=6 if is_focus else 4,
            )
            legend_rows.append((f"{'●' if is_focus else '□'} {name} ({ea_ev:.2f} eV)", col, is_focus))

        # Place clean stacked legend in wide-open bottom-left quadrant (zero curve crossings!)
        for j, (txt_l, col_l, is_f) in enumerate(legend_rows):
            ax.text(
                0.04, 0.25 - j * 0.088, txt_l, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.4, fontweight="bold" if is_f else "normal",
                color=col_l, zorder=7,
            )

        ax.set_yscale("log")
        x_lo = min(all_inv_t) - 0.14
        x_hi = max(all_inv_t) + 0.16
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(min(all_sig) * 0.32, max(max(all_sig), target_sigma[0] if target_sigma else 1.0) * 5.2)
        ax.set_xlabel("1000 / T (K⁻¹)", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)

        def invt_to_c(x: np.ndarray) -> np.ndarray:
            return 1000.0 / np.maximum(x, 0.1) - 273.15

        def c_to_invt(t_c: np.ndarray) -> np.ndarray:
            return 1000.0 / np.maximum(t_c + 273.15, 1.0)

        sec = ax.secondary_xaxis("top", functions=(invt_to_c, c_to_invt))
        cand_ticks = [t for t in (150, 100, 60, 25, 0, -20) if x_lo <= 1000.0 / (t + 273.15) <= x_hi]
        sec.set_xticks(cand_ticks)
        sec.set_xticklabels([f"{t}°C".replace("-", "−") for t in cand_ticks], fontsize=7.3, color=theme.muted)
        sec.spines["top"].set_color(theme.axis)
        sec.spines["top"].set_linewidth(0.6)
        sec.tick_params(axis="x", length=3.0, width=0.6, colors=theme.muted)

    return make_matter_panel(
        _draw,
        title=title or "Arrhenius ionic conductivity",
        label="σ (mS cm⁻¹)",
        unit="mS/cm",
        height_mm=height_mm,
        describe="Dual-axis Arrhenius log-conductivity plot (1000/T bottom, °C top)",
        facts=facts,
        measure_note="log₁₀ σ vs. 1000/T; top axis: T (°C); values in parentheses: E_a",
    )


# --------------------------------------------------------------------------- #
# 2. Materials-Selection Ashby Chart (Log-Log Family Envelopes + Merit Slopes)
# --------------------------------------------------------------------------- #
def ashby(
    families: Sequence[tuple[str, float, float, float, float, float, str]],
    *,
    highlights: Sequence[tuple[str, float, float, str | None]] = (),
    merit_lines: Sequence[tuple[float, float, str]] = (),
    xlabel: str = "Density ρ (Mg m⁻³)",
    ylabel: str = "Young's modulus E (GPa)",
    xlim: tuple[float, float] = (0.04, 22.0),
    ylim: tuple[float, float] = (0.02, 1200.0),
    title: str | None = None,
    height_mm: float = 68.0,
) -> object:
    """Return a classic Mike Ashby log–log materials-selection chart ``mintfig.Panel``.

    Parameters
    ----------
    families:
        List of ``(name, log10_x_center, log10_y_center, width_dec, height_dec, angle_deg, color_hex)``
        drawn in log₁₀ coordinate space with crisp translucent envelopes.
    highlights:
        Hero materials ``(label, x_val, y_val, color_or_None)``.
    merit_lines:
        Diagonal Ashby performance-index lines ``(slope, log10_intercept, label)``.
    """
    facts = [f"Ashby property chart comparing {len(families)} material families and {len(highlights)} hero materials"]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=True, grid_y=True)
        ax._mintchem_domain = "ashby"  # type: ignore[attr-defined]
        dark = is_dark_theme(theme)

        lx0, lx1 = np.log10(xlim[0]), np.log10(xlim[1])
        ly0, ly1 = np.log10(ylim[0]), np.log10(ylim[1])

        # Diagonal iso-merit index guidelines clipped strictly inside (lx0, lx1) × (ly0, ly1)
        from matplotlib.collections import LineCollection

        xs_line = np.linspace(lx0, lx1, 200)
        merit_segs: list[np.ndarray] = []
        for m_idx, m_item in enumerate(merit_lines):
            if len(m_item) == 5:
                slope, intercept, mlbl, lx_custom, ha_custom = m_item  # type: ignore[misc]
            elif len(m_item) == 4:
                slope, intercept, mlbl, lx_custom = m_item  # type: ignore[misc]
                ha_custom = "left"
            else:
                slope, intercept, mlbl = m_item  # type: ignore[misc]
                lx_custom = None
                ha_custom = "left"
            ys_line = slope * xs_line + intercept
            in_box = (ys_line >= ly0) & (ys_line <= ly1)
            if np.count_nonzero(in_box) >= 2:
                merit_segs.append(np.column_stack([xs_line[in_box], ys_line[in_box]]))
            if lx_custom is not None:
                lx_lbl = float(lx_custom)
                ly_lbl = slope * lx_lbl + intercept
            else:
                frac_x = 0.04 + m_idx * 0.42
                lx_lbl = lx0 + frac_x * (lx1 - lx0)
                ly_lbl = slope * lx_lbl + intercept
            if ly_lbl > ly1 - 0.35:
                ly_lbl = ly1 - 0.42
                lx_lbl = (ly_lbl - intercept) / max(slope, 1e-6)
            if ly_lbl < ly0 + 0.35:
                ly_lbl = ly0 + 0.42
                lx_lbl = (ly_lbl - intercept) / max(slope, 1e-6)
            dx_pad = -0.08 if ha_custom == "right" else 0.0
            t_m = ax.text(
                lx_lbl + dx_pad, ly_lbl + 0.14, mlbl,
                ha=ha_custom, va="bottom", fontsize=7.1, fontstyle="italic", color=theme.muted,
                zorder=4,
            )
            t_m._mintfig_heatmap_text = True  # type: ignore[attr-defined]
        if merit_segs:
            ax.add_collection(
                LineCollection(merit_segs, colors=theme.context_line, linewidths=0.85, linestyles="--", alpha=0.68, zorder=1.5)
            )

        # Translucent Ashby material-family bubbles
        for fam_name, cx, cy, w_dec, h_dec, ang, col_hex in families:
            ax.add_patch(
                Ellipse(
                    (cx, cy), width=w_dec, height=h_dec, angle=ang,
                    facecolor=col_hex, edgecolor=col_hex,
                    alpha=0.22 if not dark else 0.28, linewidth=1.15, zorder=2.5,
                )
            )
            ax.add_patch(
                Ellipse(
                    (cx, cy), width=w_dec, height=h_dec, angle=ang,
                    facecolor="none", edgecolor=col_hex, alpha=0.82, linewidth=1.0, zorder=3,
                )
            )
            t_f = ax.text(
                cx, cy, fam_name, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color=col_hex if not dark else theme.ink, zorder=4,
            )
            t_f._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Highlighted hero materials breaking out of classical envelopes
        for h_item in highlights:
            if len(h_item) == 6:
                h_name, hx, hy, h_col, dx_d, dy_d = h_item  # type: ignore[misc]
            else:
                h_name, hx, hy, h_col = h_item  # type: ignore[misc]
                dx_d, dy_d = (0.0, 0.22)
            col = h_col or theme.accent_colors[0]
            lx_h, ly_h = float(np.log10(hx)), float(np.log10(hy))
            ax.scatter([lx_h], [ly_h], s=74, marker="*", facecolor=col, edgecolor=theme.background, linewidth=0.7, zorder=7)
            tx_h, ty_h = lx_h + dx_d, ly_h + dy_d
            if abs(dx_d) > 0.08 or abs(dy_d) > 0.28:
                ax.annotate("", xy=(lx_h, ly_h), xytext=(tx_h, ty_h), arrowprops={"arrowstyle": "-", "color": col, "lw": 0.75}, zorder=6)
            ha = "center" if abs(dx_d) < 0.05 else ("left" if dx_d > 0 else "right")
            va = "bottom" if dy_d >= 0 else "top"
            ax.text(
                tx_h, ty_h, h_name, ha=ha, va=va,
                fontsize=7.6, fontweight="bold", color=col,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": theme.background, "edgecolor": col, "linewidth": 0.65, "alpha": 0.94},
                zorder=8,
            )

        ax.set_xlim(lx0, lx1)
        ax.set_ylim(ly0, ly1)
        # Format clean powers-of-10 tick labels on log10 coordinates
        x_ticks = [p for p in (-1, 0, 1) if lx0 <= p <= lx1]
        y_ticks = [p for p in (-1, 0, 1, 2, 3) if ly0 <= p <= ly1]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{10**p:g}" for p in x_ticks], fontsize=8.0)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{10**p:g}" for p in y_ticks], fontsize=8.0)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or "Ashby materials-selection chart",
        label=ylabel,
        height_mm=height_mm,
        describe="Log-log Ashby property map with family envelopes and performance indices",
        facts=facts,
        measure_note="log–log axes; dashed diagonals: iso-merit performance indices",
    )


# --------------------------------------------------------------------------- #
# 3. Synchronized Operando In-Situ XRD Heatmap + Voltage Curve (Nature Energy)
# --------------------------------------------------------------------------- #
def operando_contour(
    two_theta: Sequence[float],
    scan_time: Sequence[float],
    intensity_2d: np.ndarray,
    voltage: Sequence[float],
    *,
    peak_annotations: Sequence[tuple[float, float, str]] = (),
    voltage_label: str = "E (V vs. Li/Li⁺)",
    radiation: str = "Cu Kα",
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a synchronized galvanostatic voltage + 2D operando XRD contour ``mintfig.Panel``."""
    tt = np.asarray(two_theta, dtype=float)
    st = np.asarray(scan_time, dtype=float)
    z2d = np.asarray(intensity_2d, dtype=float)
    volt = np.asarray(voltage, dtype=float)
    facts = [
        f"Operando XRD ({radiation}, 2θ {tt.min():.1f}–{tt.max():.1f}°) synced to voltage ({volt.min():.2f}–{volt.max():.2f} V)"
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        ax.set_facecolor(theme.background)
        ax.set_axis_off()
        ax._mintchem_domain = "operando"  # type: ignore[attr-defined]
        dark = is_dark_theme(theme)

        # Left 24%: rotated galvanostatic voltage profile; Right 68%: operando 2D XRD map (clear gutter!)
        ax_v = ax.inset_axes([0.0, 0.0, 0.24, 1.0])
        ax_m = ax.inset_axes([0.32, 0.0, 0.68, 1.0], sharey=ax_v)

        clean_axes(ax_v, theme, grid_x=True, grid_y=False)
        ax_v.plot(volt, st, color=theme.accent_colors[0], lw=1.7, zorder=4)
        ax_v.fill_betweenx(st, float(np.min(volt)) - 0.1, volt, color=theme.accent_colors[0], alpha=0.10, zorder=2)
        ax_v.set_xlim(float(np.min(volt)) - 0.10, float(np.max(volt)) + 0.10)
        ax_v.set_ylim(float(st.min()), float(st.max()))
        ax_v.set_xticks([3.8, 4.4])
        ax_v.set_xlabel(voltage_label, fontsize=7.5)
        ax_v.set_ylabel("Cycle time (h)", fontsize=8.0)
        ax_v.tick_params(labelsize=7.3)

        # Render smooth RGB operando map (perceptual cividis/teal-amber ramp without colorbar clutter)
        lo, hi = float(np.nanpercentile(z2d, 2)), float(np.nanpercentile(z2d, 99.5))
        norm = np.clip((z2d - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        cmap = LinearSegmentedColormap.from_list(
            "operando_mint",
            ["#0B161B", "#14495C", "#1F8A70", "#E5B242", "#FFF3C4"] if dark else ["#F4F7F6", "#99D5C9", "#1B7A6E", "#193855", "#0B1622"],
        )
        rgb = cmap(norm)[..., :3]
        ax_m.imshow(
            rgb,
            extent=(float(tt.min()), float(tt.max()), float(st.min()), float(st.max())),
            origin="lower",
            aspect="auto",
            interpolation="bicubic",
        )
        for sp in ("top", "right"):
            ax_m.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax_m.spines[sp].set_color(theme.axis)
            ax_m.spines[sp].set_linewidth(0.7)
        ax_m.tick_params(axis="y", labelleft=False, length=0)
        ax_m.tick_params(axis="x", labelsize=7.5, colors=theme.muted)
        ax_m.set_xticks(np.round(np.linspace(float(tt.min()) + 0.2, float(tt.max()) - 0.2, 3), 1))
        ax_m.set_xlabel(f"2θ (deg) · {radiation}", fontsize=8.0)

        for px, py, plbl in peak_annotations:
            t_p = ax_m.text(
                px, py, plbl, ha="center", va="center",
                fontsize=7.3, fontweight="bold",
                color="#FFFFFF" if dark else theme.ink,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "#0B161B" if dark else theme.background, "edgecolor": "none", "alpha": 0.84},
                zorder=7,
            )
            t_p._mintfig_heatmap_text = True  # type: ignore[attr-defined]

    return make_matter_panel(
        _draw,
        title=title or "Operando XRD & voltage profile",
        label="2θ (deg)",
        height_mm=height_mm,
        describe="Synchronized galvanostatic voltage curve and 2D operando XRD intensity map",
        facts=facts,
        measure_note="left: voltage profile; right: synchronized operando XRD intensity",
    )


# --------------------------------------------------------------------------- #
# 4. AI-Guided Materials / Drug Discovery Pareto Landscape
# --------------------------------------------------------------------------- #
def chem_space(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    *,
    highlights: Sequence[tuple[str, float, float]] = (),
    target_box: tuple[float, float, float, float, str] | None = None,
    maximize_x: bool = True,
    maximize_y: bool = True,
    xlabel: str = "Objective 1",
    ylabel: str = "Objective 2",
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a high-throughput screening / multi-objective Pareto landscape ``mintfig.Panel``."""
    xv = np.asarray(x_vals, dtype=float)
    yv = np.asarray(y_vals, dtype=float)

    # Compute true non-dominated Pareto front across all candidates + highlights
    all_x = np.concatenate([xv, np.array([h[1] for h in highlights], dtype=float)]) if highlights else xv
    all_y = np.concatenate([yv, np.array([h[2] for h in highlights], dtype=float)]) if highlights else yv
    sx = all_x if maximize_x else -all_x
    sy = all_y if maximize_y else -all_y
    order = np.argsort(-sx)
    pareto_idx: list[int] = []
    best_y = -np.inf
    for idx in order:
        if sy[idx] > best_y:
            pareto_idx.append(int(idx))
            best_y = float(sy[idx])
    px_front = all_x[pareto_idx]
    py_front = all_y[pareto_idx]
    f_ord = np.argsort(px_front)
    px_front, py_front = px_front[f_ord], py_front[f_ord]

    facts = [
        f"{len(xv):,} screened candidates; {len(pareto_idx)} Pareto-optimal hits"
        + (f"; highlighted: {', '.join(h[0] for h in highlights)}" if highlights else "")
    ]

    def _draw(ax: Axes, theme: Theme) -> None:
        clean_axes(ax, theme, grid_x=True, grid_y=True)
        ax._mintchem_domain = "chem_space"  # type: ignore[attr-defined]
        col = theme.accent_colors[0]
        hi_col = theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#CD4324"

        # Shaded synthesis target window
        if target_box is not None:
            tx0, ty0, tx1, ty1, t_lbl = target_box
            ax.add_patch(
                Rectangle(
                    (tx0, ty0), tx1 - tx0, ty1 - ty0,
                    facecolor=col, edgecolor=col, alpha=0.09, linewidth=0.90, linestyle="--", zorder=1.5,
                )
            )
            # Place target label cleanly inside the calmer top/bottom corner without hitting frontier lines
            t_x = tx0 + 0.05 * (tx1 - tx0)
            t_y = (ty0 + 0.05 * (ty1 - ty0)) if (maximize_x and maximize_y) else (ty1 - 0.04 * (ty1 - ty0))
            t_va = "bottom" if (maximize_x and maximize_y) else "top"
            t_win = ax.text(t_x, t_y, t_lbl, ha="left", va=t_va, fontsize=7.1, fontweight="bold", color=col, zorder=5)
            t_win._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Candidate cloud (clean muted semi-transparent points)
        ax.scatter(xv, yv, s=11, color=theme.context_line, alpha=0.38, edgecolor="none", zorder=2)

        # Crisp non-dominated Pareto step/curve frontier
        ax.plot(px_front, py_front, color=col, lw=1.65, ls="-", zorder=4)
        ax.scatter(px_front, py_front, s=22, facecolor=theme.background, edgecolor=col, lw=1.1, zorder=5)

        # Highlighted experimentally synthesized hits (supports explicit (lbl, x, y, dx_frac, dy_frac))
        x_span = max(float(np.ptp(all_x)), 1e-6)
        y_span = max(float(np.ptp(all_y)), 1e-6)
        for k, h_item in enumerate(highlights):
            if len(h_item) == 5:
                h_lbl, hx, hy, dx_f, dy_f = h_item  # type: ignore[misc]
                dx, dy = dx_f * x_span, dy_f * y_span
            else:
                h_lbl, hx, hy = h_item  # type: ignore[misc]
                dx = (-0.12 if hx > float(np.median(all_x)) else 0.14) * x_span
                dy = (0.08 if k % 2 == 0 else -0.10) * y_span
            ax.scatter([hx], [hy], s=62, facecolor=hi_col, edgecolor=theme.background, lw=0.9, zorder=7)
            ha = "right" if dx < 0 else "left"
            va = "center"
            ax.annotate("", xy=(hx, hy), xytext=(hx + dx, hy + dy), arrowprops={"arrowstyle": "-", "color": hi_col, "lw": 0.75}, zorder=6)
            t_hi = ax.text(
                hx + dx, hy + dy, h_lbl, ha=ha, va=va,
                fontsize=7.5, fontweight="bold", color=hi_col,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": theme.background, "edgecolor": "none", "alpha": 0.92},
                zorder=8,
            )
            t_hi._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        ax.text(0.03, 0.04, f"n = {len(xv):,} screened · — Pareto front", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3, color=theme.muted, zorder=6)
        ax.set_xlim(float(np.min(all_x)) - 0.06 * x_span, float(np.max(all_x)) + 0.08 * x_span)
        ax.set_ylim(float(np.min(all_y)) - 0.14 * y_span, float(np.max(all_y)) + 0.14 * y_span)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)

    return make_matter_panel(
        _draw,
        title=title or "Multi-objective discovery Pareto frontier",
        label=ylabel,
        height_mm=height_mm,
        describe=f"High-throughput screening Pareto landscape ({len(xv):,} candidates)",
        facts=facts,
        measure_note="grey: virtual candidates; line: Pareto frontier; accent: synthesized leads",
    )
