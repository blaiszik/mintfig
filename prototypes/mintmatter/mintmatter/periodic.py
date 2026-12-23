"""Publication-grade 18-column Periodic Table heatmap (pure NumPy/Matplotlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch

from mintfig.themes import Theme

from ._style import make_matter_panel, pick_contrast_ink, seq_cmap

ELEMENTS: tuple[tuple[str, int, int, int], ...] = (
    ("H", 1, 0, 0), ("He", 2, 0, 17),
    ("Li", 3, 1, 0), ("Be", 4, 1, 1), ("B", 5, 1, 12), ("C", 6, 1, 13), ("N", 7, 1, 14), ("O", 8, 1, 15), ("F", 9, 1, 16), ("Ne", 10, 1, 17),
    ("Na", 11, 2, 0), ("Mg", 12, 2, 1), ("Al", 13, 2, 12), ("Si", 14, 2, 13), ("P", 15, 2, 14), ("S", 16, 2, 15), ("Cl", 17, 2, 16), ("Ar", 18, 2, 17),
    ("K", 19, 3, 0), ("Ca", 20, 3, 1), ("Sc", 21, 3, 2), ("Ti", 22, 3, 3), ("V", 23, 3, 4), ("Cr", 24, 3, 5), ("Mn", 25, 3, 6), ("Fe", 26, 3, 7), ("Co", 27, 3, 8), ("Ni", 28, 3, 9), ("Cu", 29, 3, 10), ("Zn", 30, 3, 11), ("Ga", 31, 3, 12), ("Ge", 32, 3, 13), ("As", 33, 3, 14), ("Se", 34, 3, 15), ("Br", 35, 3, 16), ("Kr", 36, 3, 17),
    ("Rb", 37, 4, 0), ("Sr", 38, 4, 1), ("Y", 39, 4, 2), ("Zr", 40, 4, 3), ("Nb", 41, 4, 4), ("Mo", 42, 4, 5), ("Tc", 43, 4, 6), ("Ru", 44, 4, 7), ("Rh", 45, 4, 8), ("Pd", 46, 4, 9), ("Ag", 47, 4, 10), ("Cd", 48, 4, 11), ("In", 49, 4, 12), ("Sn", 50, 4, 13), ("Sb", 51, 4, 14), ("Te", 52, 4, 15), ("I", 53, 4, 16), ("Xe", 54, 4, 17),
    ("Cs", 55, 5, 0), ("Ba", 56, 5, 1), ("Hf", 72, 5, 3), ("Ta", 73, 5, 4), ("W", 74, 5, 5), ("Re", 75, 5, 6), ("Os", 76, 5, 7), ("Ir", 77, 5, 8), ("Pt", 78, 5, 9), ("Au", 79, 5, 10), ("Hg", 80, 5, 11), ("Tl", 81, 5, 12), ("Pb", 82, 5, 13), ("Bi", 83, 5, 14), ("Po", 84, 5, 15), ("At", 85, 5, 16), ("Rn", 86, 5, 17),
    ("Fr", 87, 6, 0), ("Ra", 88, 6, 1), ("Rf", 104, 6, 3), ("Db", 105, 6, 4), ("Sg", 106, 6, 5), ("Bh", 107, 6, 6), ("Hs", 108, 6, 7), ("Mt", 109, 6, 8), ("Ds", 110, 6, 9), ("Rg", 111, 6, 10), ("Cn", 112, 6, 11), ("Nh", 113, 6, 12), ("Fl", 114, 6, 13), ("Mc", 115, 6, 14), ("Lv", 116, 6, 15), ("Ts", 117, 6, 16), ("Og", 118, 6, 17),
    ("La", 57, 7, 3), ("Ce", 58, 7, 4), ("Pr", 59, 7, 5), ("Nd", 60, 7, 6), ("Pm", 61, 7, 7), ("Sm", 62, 7, 8), ("Eu", 63, 7, 9), ("Gd", 64, 7, 10), ("Tb", 65, 7, 11), ("Dy", 66, 7, 12), ("Ho", 67, 7, 13), ("Er", 68, 7, 14), ("Tm", 69, 7, 15), ("Yb", 70, 7, 16), ("Lu", 71, 7, 17),
    ("Ac", 89, 8, 3), ("Th", 90, 8, 4), ("Pa", 91, 8, 5), ("U", 92, 8, 6), ("Np", 93, 8, 7), ("Pu", 94, 8, 8), ("Am", 95, 8, 9), ("Cm", 96, 8, 10), ("Bk", 97, 8, 11), ("Cf", 98, 8, 12), ("Es", 99, 8, 13), ("Fm", 100, 8, 14), ("Md", 101, 8, 15), ("No", 102, 8, 16), ("Lr", 103, 8, 17),
)


def _rgb_to_hex(rgba: tuple[float, ...]) -> str:
    r, g, b = (int(round(c * 255)) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def periodic_table(
    values: Mapping[str, float],
    *,
    label: str = "Value",
    unit: str = "",
    fmt: str = ".0f",
    vmin: float | None = None,
    vmax: float | None = None,
    highlight: Sequence[str] = (),
    include_f_block: bool = True,
    title: str | None = None,
    height_mm: float = 72.0,
) -> object:
    """Return a style-agnostic 18-column Periodic Table heatmap ``mintfig.Panel``."""
    hi_set = set(highlight)
    valid = {k: float(v) for k, v in values.items() if np.isfinite(v)}
    lo = float(vmin) if vmin is not None else min(valid.values(), default=0.0)
    hi = float(vmax) if vmax is not None else max(valid.values(), default=1.0)
    if hi <= lo:
        hi = lo + 1.0

    top_el = max(valid.items(), key=lambda kv: kv[1]) if valid else ("—", 0.0)
    bot_el = min(valid.items(), key=lambda kv: kv[1]) if valid else ("—", 0.0)
    u_sfx = f" {unit}" if unit else ""
    facts = [f"{len(valid)} elements mapped; highest: {top_el[0]} ({top_el[1]:{fmt}}{u_sfx}), lowest: {bot_el[0]} ({bot_el[1]:{fmt}}{u_sfx})"]

    def _draw(ax: Axes, theme: Theme) -> None:
        ax.set_facecolor(theme.background)
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")
        ax._mintchem_domain = "periodic_table"  # type: ignore[attr-defined]

        cmap = seq_cmap(theme, "mintmatter_ptable")
        norm = Normalize(vmin=lo, vmax=hi)
        gap_y = 0.45
        max_row = 9.0 + gap_y if include_f_block else 7.0

        def _row_y(r: int) -> float:
            return max_row - 1.0 - (r + (gap_y if r >= 7 else 0.0))

        for sym, _z, r, c in ELEMENTS:
            if not include_f_block and r >= 7:
                continue
            y = _row_y(r)
            has_val = sym in valid
            if has_val:
                face_hex = _rgb_to_hex(cmap(norm(valid[sym])))
                ink_col = pick_contrast_ink(face_hex, theme)
            else:
                face_hex = theme.grid
                ink_col = theme.muted

            is_hi = sym in hi_set
            ax.add_patch(
                FancyBboxPatch(
                    (c + 0.06, y + 0.06), 0.88, 0.88,
                    boxstyle="round,pad=0.0,rounding_size=0.10",
                    facecolor=face_hex,
                    edgecolor=theme.accent_colors[1] if is_hi else theme.background,
                    linewidth=1.5 if is_hi else 0.6,
                    alpha=1.0 if has_val else 0.45,
                    zorder=4 if is_hi else 2,
                )
            )
            t_sym = ax.text(
                c + 0.50, y + (0.64 if has_val else 0.50), sym,
                ha="center", va="center", fontsize=8.2,
                fontweight="bold" if has_val else "normal", color=ink_col, zorder=5,
            )
            t_sym._mintfig_heatmap_text = True  # type: ignore[attr-defined]
            if has_val:
                t_val = ax.text(
                    c + 0.50, y + 0.24, f"{valid[sym]:{fmt}}",
                    ha="center", va="center", fontsize=7.0, color=ink_col, alpha=0.94, zorder=5,
                )
                t_val._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        bar_x0, bar_w = 3.2, 7.6
        bar_y = _row_y(1) + 0.35
        n_steps = 60
        for i in range(n_steps):
            frac = i / (n_steps - 1)
            ax.add_patch(FancyBboxPatch((bar_x0 + frac * bar_w, bar_y), bar_w / n_steps + 0.02, 0.34, boxstyle="square,pad=0", facecolor=cmap(frac), edgecolor="none", zorder=3))
        ax.text(bar_x0, bar_y + 0.50, f"{label}{f' ({unit})' if unit else ''}", ha="left", va="bottom", fontsize=8.2, fontweight="bold", color=theme.ink, zorder=5)
        ax.text(bar_x0, bar_y - 0.14, f"{lo:{fmt}}", ha="left", va="top", fontsize=7.6, color=theme.muted)
        ax.text(bar_x0 + bar_w * 0.5, bar_y - 0.14, f"{0.5 * (lo + hi):{fmt}}", ha="center", va="top", fontsize=7.6, color=theme.muted)
        ax.text(bar_x0 + bar_w, bar_y - 0.14, f"{hi:{fmt}}", ha="right", va="top", fontsize=7.6, color=theme.muted)

        if include_f_block:
            ax.text(2.8, _row_y(7) + 0.5, "La–Lu", ha="right", va="center", fontsize=7.5, color=theme.muted)
            ax.text(2.8, _row_y(8) + 0.5, "Ac–Lr", ha="right", va="center", fontsize=7.5, color=theme.muted)

        ax.set_xlim(-0.15, 18.15)
        ax.set_ylim(-0.15, max_row + 0.15)

    return make_matter_panel(
        _draw,
        title=title or f"Periodic table: {label}",
        label=label,
        unit=unit or None,
        height_mm=height_mm,
        describe=f"Periodic table heatmap of {label}",
        facts=facts,
        measure_note="grey tiles: no data; CVD-safe sequential ramp",
    )
