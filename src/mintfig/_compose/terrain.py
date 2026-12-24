"""A small height-field renderer: shaded, shadowed 3-D landscapes in plain NumPy.

Matplotlib's 3-D surfaces are flat polygons with visible seams. This draws the surface per
pixel: for every screen column it finds the first point along the line of sight (a running
maximum, then a binary search), so there are no gaps, no sorting errors and no mesh lines.
Light, soft cast shadows, ambient occlusion and contour lines are baked into a texture first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .looks import _from_oklab, _to_oklab


def resample(z: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Catmull–Rom resampling: passes through the data, smooth in between."""

    def along(a: np.ndarray, n: int) -> np.ndarray:
        m = a.shape[0]
        t = np.linspace(0, m - 1, n)
        i = np.clip(t.astype(int), 0, max(m - 2, 0))
        f = (t - i).reshape((-1,) + (1,) * (a.ndim - 1))
        p0, p1 = a[np.clip(i - 1, 0, m - 1)], a[i]
        p2, p3 = a[np.clip(i + 1, 0, m - 1)], a[np.clip(i + 2, 0, m - 1)]
        return 0.5 * (2 * p1 + (p2 - p0) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f**2 + (3 * p1 - p0 - 3 * p2 + p3) * f**3)

    return np.asarray(along(along(z, ny).T, nx).T)


def blur(z: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur with mirrored edges."""
    r = max(1, int(3 * radius))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / radius) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        z = np.moveaxis(z, axis, 0)
        pad = np.pad(z, ((min(r, z.shape[0] - 1),) * 2, (0, 0)), mode="reflect")
        if pad.shape[0] < z.shape[0] + 2 * r:
            pad = np.pad(pad, ((r - min(r, z.shape[0] - 1),) * 2, (0, 0)), mode="edge")
        c = np.cumsum(np.vstack([np.zeros((1, pad.shape[1])), pad]), axis=0) if radius > 24 else None
        if c is not None:  # three box passes stand in for a very wide Gaussian
            w = 2 * r // 3 + 1
            out = pad
            for _ in range(3):
                q = np.pad(out, ((w // 2, w // 2), (0, 0)), mode="edge")
                s = np.cumsum(np.vstack([np.zeros((1, q.shape[1])), q]), axis=0)
                out = (s[w:] - s[:-w])[: pad.shape[0]] / w
            z = out[r : r + z.shape[0]]
        else:
            z = sum(k[j] * pad[j : j + z.shape[0]] for j in range(2 * r + 1))  # type: ignore[assignment]
        z = np.moveaxis(z, 0, axis)
    return z


def _bilinear(a: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    r, c = np.clip(r, 0, h - 1.001), np.clip(c, 0, w - 1.001)
    i, j = r.astype(np.int32), c.astype(np.int32)
    f, g = r - i, c - j
    if a.ndim == 3:
        f, g = f[..., None], g[..., None]
    return np.asarray((a[i, j] * (1 - g) + a[i, j + 1] * g) * (1 - f) + (a[i + 1, j] * (1 - g) + a[i + 1, j + 1] * g) * f)


@dataclass
class Scene:
    """A rendered landscape and the camera that made it."""

    image: np.ndarray
    height: np.ndarray
    span_y: float
    relief: float
    base: float
    azimuth: float
    elevation: float
    frame: tuple[float, float, float, float]

    @property
    def aspect(self) -> float:
        x0, x1, y0, y1 = self.frame
        return (x1 - x0) / (y1 - y0)

    def project(self, x: Any, y: Any, z: Any = None) -> np.ndarray:
        """Domain fractions (0–1) and height fraction (None: on the surface) to image fractions."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        h = self.at(x, y) if z is None else np.asarray(z, float)
        wx, wy, wz = x - 0.5, (y - 0.5) * self.span_y, h * self.relief
        ca, sa = math.cos(self.azimuth), math.sin(self.azimuth)
        u = wx * ca - wy * sa
        v = wx * sa + wy * ca
        s = v * math.sin(self.elevation) + wz * math.cos(self.elevation)
        x0, x1, y0, y1 = self.frame
        return np.stack([(u - x0) / (x1 - x0), (s - y0) / (y1 - y0)], axis=-1)

    def at(self, x: Any, y: Any) -> np.ndarray:
        h, w = self.height.shape
        return _bilinear(self.height, np.asarray(y, float) * (h - 1), np.asarray(x, float) * (w - 1))

    def visible(self, x: Any, y: Any, lift: float = 0.012) -> np.ndarray:
        """Whether surface points are in front of everything along the line of sight."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        z = self.at(x, y) * self.relief + lift
        # March toward the viewer: at horizontal distance d the sight line is d·tan(el) higher.
        d = np.linspace(0.004, 1.5, 260)[:, None]
        px = x + d * -math.sin(self.azimuth)
        py = y + d * -math.cos(self.azimuth) / self.span_y
        inside = (px >= 0) & (px <= 1) & (py >= 0) & (py <= 1)
        ground = self.at(np.clip(px, 0, 1), np.clip(py, 0, 1)) * self.relief
        return np.asarray(~((ground > z + d * math.tan(self.elevation)) & inside).any(axis=0))


def render(
    z: np.ndarray,
    cmap: Any,
    *,
    width_px: int = 1400,
    span_y: float = 1.0,
    relief: float = 0.34,
    azimuth: float = 38.0,
    elevation: float = 36.0,
    levels: int = 14,
    base: float = 0.05,
    color: np.ndarray | None = None,
    supersample: int = 2,
    grid: int = 760,
    cap: float | None = None,
) -> Scene:
    """Render heights ``z`` (rows = y from the front, columns = x), coloured by height or ``color``.

    ``cap`` levels heights off above a value, for energies that run away at the edges."""
    z = np.asarray(z, float)
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    z = np.where(np.isfinite(z), z, lo)
    fine = resample(z, max(int(grid * min(span_y, 1.6)), 80), grid)
    if cap is not None and cap < hi:  # level off smoothly toward the cap, no cliff edge
        soft = 0.035 * (cap - lo)
        fine = cap - soft * np.logaddexp(0, (cap - fine) / soft)
        lo, hi = float(fine.min()), cap
    h = np.clip((fine - lo) / ((hi - lo) or 1.0), 0, 1)
    ny, nx = h.shape
    dx, dy = 1.0 / (nx - 1), span_y / (ny - 1)
    wz = h * relief

    # -- light, baked on the surface ------------------------------------------
    gy, gx = np.gradient(wz, dy, dx)
    norm = np.sqrt(gx**2 + gy**2 + 1)
    az, el = math.radians(azimuth), math.radians(elevation)
    toward = az + math.radians(118.0)  # light from the upper left of the picture
    alt = math.radians(36.0)
    lx, ly, lz = -math.sin(toward) * math.cos(alt), -math.cos(toward) * math.cos(alt), math.sin(alt)
    lx, ly = -lx, -ly
    diffuse = np.clip((-gx * lx - gy * ly + lz) / norm, 0, 1)
    rr, cc = np.mgrid[0:ny, 0:nx].astype(np.float32)
    coarse = 4
    r4, c4 = rr[::coarse, ::coarse], cc[::coarse, ::coarse]
    low = wz[::coarse, ::coarse]
    over = np.zeros_like(low)
    run = math.hypot(lx, ly)
    for s in np.geomspace(0.012, 0.9, 40):
        r, c = r4 + s * ly / run / dy, c4 + s * lx / run / dx
        ok = (r >= 0) & (r <= ny - 1) & (c >= 0) & (c <= nx - 1)
        rise = _bilinear(wz, r, c) - low - s * lz / run
        over = np.maximum(over, np.where(ok, np.clip(rise / (0.012 + 0.10 * s), 0, 1), 0))
    shadow = np.clip(resample(blur(over, 1.6), ny, nx), 0, 1)
    hollow = sum(np.clip((blur(wz, q * nx) - wz) / (q * 1.5), -0.25, 1) for q in (0.012, 0.035, 0.08)) / 3
    open_sky = np.clip(1 - 0.95 * hollow, 0.45, 1.08)
    lit = (0.50 + 0.10 * (1 / norm)) * open_sky + 0.62 * diffuse * (1 - 0.72 * shadow)

    # -- colour ---------------------------------------------------------------
    paint = h if color is None else np.clip(resample(color, ny, nx), 0, 1)
    lab = _to_oklab(np.asarray(cmap(paint))[..., :3])
    gain = np.clip(lit, 0.25, 1.25)
    lab[..., 0] = np.clip(lab[..., 0] * (0.46 + 0.54 * gain) + 0.03, 0, 0.99)
    lab[..., 1:] *= (0.94 - 0.16 * np.abs(gain - 0.85))[..., None]
    lab[..., 2] += 0.016 * (diffuse * (1 - shadow) - 0.5)  # warm light, cool shade
    half = np.array([-math.sin(az) * math.cos(el) + lx, -math.cos(az) * math.cos(el) + ly, math.sin(el) + lz])
    half /= np.linalg.norm(half)
    spec = np.clip((-gx * half[0] - gy * half[1] + half[2]) / norm, 0, 1) ** 42 * (1 - shadow)
    lab[..., 0] = np.clip(lab[..., 0] + 0.10 * spec, 0, 1)
    tex = _from_oklab(lab)
    if levels:
        slope = np.hypot(*np.gradient(h)) + 1e-9
        t = h * levels
        dist = np.abs(t - np.round(t)) / (slope * levels)
        edge = np.clip(1.55 - dist, 0, 1) * (np.round(t) > 0) * np.clip(slope * levels * 60, 0, 1)
        tex = tex * (1 - 0.34 * edge[..., None]) + np.array([0.04, 0.06, 0.10]) * 0.34 * edge[..., None]

    # -- camera ---------------------------------------------------------------
    ca, sa, se, ce = math.cos(az), math.sin(az), math.sin(el), math.cos(el)
    cx, cy = np.array([-0.5, 0.5, 0.5, -0.5]), np.array([-0.5, -0.5, 0.5, 0.5]) * span_y
    cu, cv = cx * ca - cy * sa, cx * sa + cy * ca
    u0, u1 = float(cu.min()), float(cu.max())
    w = width_px * supersample
    u = np.linspace(u0, u1, w)
    depth = np.linspace(float(cv.min()), float(cv.max()), max(700, int(1.1 * w * (cv.max() - cv.min()) / (u1 - u0) * 0.8)))
    uu, vv = np.meshgrid(u, depth)
    px, py = uu * ca + vv * sa + 0.5, (-uu * sa + vv * ca) / span_y + 0.5
    inside = (px >= 0) & (px <= 1) & (py >= 0) & (py <= 1)
    tall = np.where(inside, _bilinear(wz, np.clip(py, 0, 1) * (ny - 1), np.clip(px, 0, 1) * (nx - 1)), 0.0)
    far = -9.0
    sy = np.where(inside, vv * se + tall * ce, far)
    first = np.argmax(inside, axis=0)
    some = inside.any(axis=0)
    front = depth[first]
    env = np.maximum.accumulate(sy, axis=0)
    y0 = float((cv.min()) * se - base * ce)
    y1 = float(env[-1][some].max())
    rows = max(2, round(w * (y1 - y0) / (u1 - u0)))
    ys = np.linspace(y0, y1, rows)

    # First depth whose running maximum reaches each pixel, for all columns in one search.
    big = 20.0
    keyed = (env + np.arange(w)[None, :] * big).T.ravel()
    want = (ys[:, None] + np.arange(w)[None, :] * big).T.ravel()
    at = np.searchsorted(keyed, want).reshape(w, rows).T - np.arange(w)[None, :] * depth.size
    hit = (at < depth.size) & some[None, :]
    at = np.clip(at, 1, depth.size - 1)
    col = np.broadcast_to(np.arange(w)[None, :], at.shape)
    a, b = sy[at - 1, col], sy[at, col]
    frac = np.where(a > far + 1, np.clip((ys[:, None] - a) / np.where(b - a == 0, 1, b - a), 0, 1), 1.0)
    vhit = depth[at - 1] + frac * (depth[1] - depth[0])
    gx_, gy_ = u[None, :] * ca + vhit * sa + 0.5, (-u[None, :] * sa + vhit * ca) / span_y + 0.5
    rgb = _bilinear(tex, np.clip(gy_, 0, 1) * (ny - 1), np.clip(gx_, 0, 1) * (nx - 1))

    # -- cut faces ------------------------------------------------------------
    top_front = sy[first, np.arange(w)]
    foot = front * se - base * ce
    wall = (ys[:, None] < top_front[None, :]) & (ys[:, None] >= foot[None, :]) & some[None, :]
    level = np.clip((ys[:, None] - front[None, :] * se) / ce / relief, 0, 1)
    fx, fy = u * ca + front * sa, -u * sa + front * ca
    left_face = np.abs(fx + 0.5) < np.abs(fy + 0.5 * span_y)
    shade = np.where(left_face, 0.86, 0.97)[None, :]
    lw = _to_oklab(np.asarray(cmap(level * 0.96))[..., :3])
    # Pale, muted strata: the cut shows the height scale without outweighing the surface.
    lw[..., 0] = (0.70 + 0.25 * lw[..., 0]) * shade
    lw[..., 1:] *= 0.34
    rgb = np.where(wall[..., None], _from_oklab(lw), rgb)
    alpha = np.where((hit & (ys[:, None] >= top_front[None, :])) | wall, 1.0, 0.0)

    # -- supersampling down, premultiplied so edges stay clean ----------------
    k = supersample
    rows -= rows % k
    prem = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=-1)[:rows]
    small = prem.reshape(rows // k, k, w // k, k, 4).mean(axis=(1, 3))
    a_ = small[..., 3:]
    out = np.concatenate([np.divide(small[..., :3], a_, out=np.ones_like(small[..., :3]), where=a_ > 0), a_], axis=-1)
    return Scene(np.clip(out, 0, 1), h, span_y, relief, base, az, el, (u0, u1, y0, float(ys[rows - 1])))


__all__ = ["Scene", "blur", "render", "resample"]
