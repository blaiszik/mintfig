"""Colour looks: every colour a plate uses, designed together.

A look holds a categorical set, a sequential map, a diverging map and a multi-hue ``field``
map for images and surfaces, all drawn from the same few hues, so a heatmap, a scatter and a
3-D landscape on one plate read as one figure. Maps are built in OKLab with an even lightness
ramp: equal steps in the data are equal steps in lightness, in colour and in greyscale.

The categorical sets keep each look's two signature hues and move the rest until the first
four, six and eight colours stay apart (OKLab distance at least 0.10, 0.09 and 0.06) in normal
vision, deuteranopia and protanopia alike; ``tests/test_compose.py`` holds them to that.
"""

from __future__ import annotations

import colorsys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex, to_rgb

__all__ = ["LOOKS", "Look", "get_look", "lighten", "mix", "readable", "separation"]

INK = "#16191D"
MUTED = "#5B6570"
AXIS = "#2B3036"
HAIR = "#D9DEE4"
#: Marks that belong to no condition, on a plate where every colour is a condition's.
SLATE = "#46515E"

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


def _to_oklab(rgb: np.ndarray) -> np.ndarray:
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.cbrt(lin @ _M1.T) @ _M2.T


def _from_oklab(lab: np.ndarray) -> np.ndarray:
    lin = ((lab @ np.linalg.inv(_M2).T) ** 3) @ np.linalg.inv(_M1).T
    lin = np.clip(lin, 0.0, 1.0)
    return np.clip(np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055), 0, 1)


def lightness(color: str) -> float:
    """OKLab lightness, 0 (black) to 1 (white)."""
    return float(_to_oklab(np.array([to_rgb(color)]))[0, 0])


def mix(a: str, b: str, t: float) -> str:
    """``a`` moved a fraction ``t`` of the way to ``b`` in OKLab."""
    lab = _to_oklab(np.array([to_rgb(a), to_rgb(b)]))
    return to_hex(_from_oklab((lab[0] * (1 - t) + lab[1] * t)[None])[0])


def lighten(color: str, t: float) -> str:
    return mix(color, "#FFFFFF", t)


def readable(color: str, *, floor: float = 4.5) -> str:
    """``color`` darkened just enough to be text on white at WCAG ``floor``."""
    from ..themes import contrast_ratio

    out, t = color, 0.0
    while contrast_ratio(out) < floor and t < 0.9:
        t += 0.05
        out = mix(color, "#101418", t)
    return out


def _ramp(name: str, stops: tuple[str, ...], n: int = 256) -> ListedColormap:
    """Stops interpolated in OKLab, then re-spaced so lightness is linear in the data."""
    lab = _to_oklab(np.array([to_rgb(s) for s in stops]))
    t = np.linspace(0, 1, len(stops))
    fine = np.linspace(0, 1, 2048)
    path = np.stack([_smooth(t, lab[:, k], fine) for k in range(3)], axis=1)
    light = path[:, 0]
    rising = light[-1] > light[0]
    mono = np.maximum.accumulate(light) if rising else np.minimum.accumulate(light)
    want = np.linspace(mono[0], mono[-1], n)
    pos = np.interp(want, mono + fine * 1e-9, fine) if rising else np.interp(-want, -mono + fine * 1e-9, fine)
    out = np.stack([np.interp(pos, fine, path[:, k]) for k in range(3)], axis=1)
    out[:, 0] = want
    return ListedColormap(_from_oklab(out), name=name)


def _smooth(t: np.ndarray, v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Monotone (Fritsch–Carlson) cubic through the stops: no overshoot, no kinks."""
    h, d = np.diff(t), np.diff(v) / np.diff(t)
    m = np.concatenate([[d[0]], 0.5 * (d[1:] + d[:-1]), [d[-1]]])
    m[1:-1] = np.where(d[1:] * d[:-1] <= 0, 0.0, m[1:-1])
    for i in range(len(d)):
        if d[i] == 0:
            m[i] = m[i + 1] = 0.0
            continue
        a, b = m[i] / d[i], m[i + 1] / d[i]
        s = a * a + b * b
        if s > 9:
            m[i], m[i + 1] = 3 / np.sqrt(s) * a * d[i], 3 / np.sqrt(s) * b * d[i]
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(d) - 1)
    u = (x - t[i]) / h[i]
    return (
        (2 * u**3 - 3 * u**2 + 1) * v[i]
        + (u**3 - 2 * u**2 + u) * h[i] * m[i]
        + (-2 * u**3 + 3 * u**2) * v[i + 1]
        + (u**3 - u**2) * h[i] * m[i + 1]
    )


@dataclass(frozen=True)
class Look:
    """A named set of colours for a whole plate."""

    name: str
    description: str
    cats: tuple[str, ...]
    seq_stops: tuple[str, ...]
    div_stops: tuple[str, ...]
    field_stops: tuple[str, ...]
    neutral: str = "#8A95A1"
    faint: str = "#C9D0D8"
    ink: str = INK
    muted: str = MUTED

    @property
    def seq(self) -> ListedColormap:
        """Light to dark, one hue: densities, counts, concentrations."""
        return _look_cmap(self.name, "seq")

    @property
    def div(self) -> LinearSegmentedColormap | ListedColormap:
        """Cool to warm through near-white: signed quantities."""
        return _look_cmap(self.name, "div")

    @property
    def field(self) -> ListedColormap:
        """Dark to light, several hues: images, fields and surfaces."""
        return _look_cmap(self.name, "field")

    @property
    def up(self) -> str:
        """The colour of increase: the warm end of ``div``."""
        return self.div_stops[-2]

    @property
    def down(self) -> str:
        return self.div_stops[1]

    def many(self, n: int) -> list[str]:
        """``n`` categorical colours: the set, then lighter and darker relatives of it."""
        out = list(self.cats)
        for shift in (0.38, -0.34, 0.6):
            if len(out) >= n:
                break
            out += [lighten(c, shift) if shift > 0 else mix(c, "#0E1216", -shift) for c in self.cats]
        k = 0
        while len(out) < n:  # far beyond what colour can separate; the review says so
            out.append(to_hex(colorsys.hls_to_rgb((k * 0.618) % 1, 0.5, 0.45)))
            k += 1
        return out[:n]


@lru_cache(maxsize=64)
def _look_cmap(name: str, which: str) -> ListedColormap:
    look = LOOKS[name]
    if which == "div":
        lo = _ramp("lo", look.div_stops[:3], 128).colors
        hi = _ramp("hi", look.div_stops[2:], 128).colors
        return ListedColormap(np.concatenate([lo, hi]), name=f"mint_{name}_div")
    return _ramp(f"mint_{name}_{which}", getattr(look, f"{which}_stops"))


LOOKS: dict[str, Look] = {
    look.name: look
    for look in (
        Look(
            "atlas",
            "Deep blue against vermilion with teal and amber: the all-round default.",
            cats=("#1C5595", "#D4472F", "#008F82", "#E3A12C", "#6E55CF", "#62AEDB", "#904C3D", "#3C4654"),
            seq_stops=("#F5F8FC", "#BDD5EC", "#6FA5D6", "#2C6BAE", "#123A6B"),
            div_stops=("#133F73", "#3F7FBE", "#F7F7F6", "#DE6247", "#8E2016"),
            field_stops=("#0B1533", "#1B3F7F", "#1E7E98", "#57B79A", "#C3DB9A", "#FBF6D9"),
        ),
        Look(
            "ember",
            "Crimson, slate and saffron: heat, energy and clinical outcomes.",
            cats=("#B02A30", "#2D4A6D", "#E89739", "#5E8F86", "#815B94", "#DCA09B", "#5C93BC", "#6A5B4F"),
            seq_stops=("#FDF7F2", "#F8CFB0", "#EC9468", "#C94A3B", "#701C2C"),
            div_stops=("#1D3757", "#537FA8", "#F8F6F3", "#DB6A45", "#8A1C22"),
            field_stops=("#150B26", "#51174F", "#A52A4A", "#E2633A", "#F6B25A", "#FDF3CB"),
        ),
        Look(
            "lagoon",
            "Teal, coral and navy: life science and imaging.",
            cats=("#0B7285", "#E8694A", "#2B3A67", "#8BC3A8", "#E0A600", "#9D464E", "#5FB3CE", "#717F84"),
            seq_stops=("#F3FAFA", "#B3DFDD", "#5CB6B8", "#167C8C", "#0A3F52"),
            div_stops=("#0B4A5B", "#2F93A1", "#F6F8F7", "#EA8061", "#A33A24"),
            field_stops=("#071A2C", "#0D4560", "#137E85", "#4FB58E", "#B9DC8C", "#FAF8CF"),
        ),
        Look(
            "orchid",
            "Violet, rose and lagoon blue: neuroscience, quantum and AI.",
            cats=("#54378F", "#E0566F", "#6EC2BA", "#EDAA45", "#323B54", "#A78ACC", "#A84E2F", "#677496"),
            seq_stops=("#F9F6FC", "#D7C7EA", "#A785CE", "#6F48A8", "#34185F"),
            div_stops=("#2F1E66", "#7560B0", "#F8F6F8", "#E27083", "#9A1F41"),
            field_stops=("#100A2E", "#3B1C75", "#842C8E", "#D04C7D", "#F6946B", "#FDEBC0"),
        ),
        Look(
            "mineral",
            "Pine, copper and lapis: materials, geology and climate.",
            cats=("#26594F", "#C5652F", "#3E6FA7", "#D9B23F", "#95797C", "#8DB08C", "#8C7BA8", "#463D31"),
            seq_stops=("#F7F8F2", "#CFDCC0", "#8FB48F", "#467A6A", "#173F3C"),
            div_stops=("#174542", "#4E8F83", "#F7F6F2", "#D2854E", "#84371A"),
            field_stops=("#0D1B1E", "#1D4746", "#47785A", "#9C9E4E", "#E2BE6B", "#FBF1D3"),
        ),
    )
}


def separation(colors: Sequence[str]) -> float:
    """The smallest OKLab distance between any two ``colors``, in normal vision,
    deuteranopia or protanopia, whichever is worst."""
    from ..palettes import simulate_cvd

    rgb = np.array([to_rgb(c) for c in colors])
    if len(rgb) < 2:
        return 1.0
    worst = 1.0
    for view in (rgb, *(simulate_cvd(rgb[None], k)[0] for k in ("deuteranopia", "protanopia"))):
        lab = _to_oklab(np.clip(view, 0, 1))
        d = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
        worst = min(worst, float(d[np.triu_indices(len(rgb), 1)].min()))
    return worst


def get_look(name: str | Look) -> Look:
    if isinstance(name, Look):
        return name
    key = str(name).strip().lower()
    if key not in LOOKS:
        from .._explain.core import ExplainError

        raise ExplainError(
            f"Unknown look {name!r}.",
            fix_hint=f"Use one of: {', '.join(LOOKS)}.",
            rule="unknown_look",
        )
    return LOOKS[key]
