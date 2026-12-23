"""Late-bound theme and panel helpers bridging mintmatter with mintfig."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb

import mintfig as mint
from mintfig._explain.core import Panel
from mintfig.themes import Theme, contrast_ratio, get_theme


def resolve_theme(style: str | Theme = "folio") -> Theme:
    return style if isinstance(style, Theme) else get_theme(style)


def is_dark_theme(theme: Theme) -> bool:
    r, g, b = to_rgb(theme.background)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 0.45


def seq_cmap(theme: Theme, name: str = "mintmatter_seq") -> LinearSegmentedColormap:
    """Build a CVD-safe sequential colormap matching the active mintfig theme."""
    return LinearSegmentedColormap.from_list(name, list(theme.seq_stops), N=256)


def clean_axes(ax: Axes, theme: Theme, *, grid_x: bool = False, grid_y: bool = True) -> None:
    """Apply crisp editorial despining and theme-matched ticks/gridlines."""
    ax.set_facecolor(theme.background)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(theme.axis_lw)
    ax.tick_params(colors=theme.ink, labelsize=8.5, length=3.0, width=theme.axis_lw)
    ax.xaxis.label.set_color(theme.ink)
    ax.yaxis.label.set_color(theme.ink)
    ax.grid(False)
    if grid_y:
        ax.yaxis.grid(True, color=theme.grid, linewidth=theme.grid_lw, linestyle=theme.grid_style)
    if grid_x:
        ax.xaxis.grid(True, color=theme.grid, linewidth=theme.grid_lw, linestyle=theme.grid_style)
    ax.set_axisbelow(True)


def annotate_box(
    ax: Axes,
    text: str,
    xy: tuple[float, float],
    theme: Theme,
    *,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 8.0,
    color: str | None = None,
    bold: bool = False,
) -> None:
    """Place a clean, high-contrast callout box in axes-fraction coordinates."""
    ax.text(
        xy[0],
        xy[1],
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=color or theme.ink,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": theme.background,
            "edgecolor": theme.grid,
            "linewidth": 0.7,
            "alpha": 0.94,
        },
        zorder=8,
    )


def pick_contrast_ink(bg_hex: str, theme: Theme) -> str:
    """Choose white or theme ink for maximum WCAG contrast over a colored fill."""
    return "#FFFFFF" if contrast_ratio("#FFFFFF", bg_hex) >= contrast_ratio(theme.ink, bg_hex) else theme.ink


def make_matter_panel(
    draw_with_theme: Callable[[Axes, Theme], None],
    *,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    height_mm: float = 64.0,
    describe: str = "Materials & chemistry panel",
    facts: list[str] | None = None,
    measure_note: str | None = None,
) -> Panel:
    """Build a style-agnostic ``mintfig.Panel`` whose draw callback receives ``ctx.theme`` live.

    This allows the exact same panel objects to be rendered in any journal preset or
    ``mintfig`` theme (light or dark) without reconstructing the panels.
    """

    def _draw(ctx: Any, ax: Axes) -> None:
        draw_with_theme(ax, ctx.theme)

    panel = Panel(
        kind="custom",
        title=title,
        label=label,
        unit=unit,
        spec={"title": title, "label": label, "unit": unit},
        facts=list(facts or []),
        describe=describe,
        _height_mm=lambda _w, _m, _s, _t: float(height_mm),
        stretch=True,
        _draw=_draw,
        measure_note=measure_note,
    )
    return panel
