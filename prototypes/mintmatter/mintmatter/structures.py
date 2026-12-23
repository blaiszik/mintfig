"""Iconic 2D skeletal chemical structures and 3D crystal / molecular panels.

Zero heavy dependencies beyond NumPy + Pillow + Matplotlib:
- ``molecule()`` — ChemDraw ACS 1996 / Nature Chemistry / RDKit MolDraw2D style
  2D skeletal drawings with:
  - exact line–line mitered acyclic double bonds (zero V-gaps or overhangs),
  - exact interior-angle beveled ring double bonds,
  - directional rectangular heteroatom box trimming & ChemDraw stacked N/H
    anchoring so bonds always converge dead-center on the bonded atom,
  - solid tapered wedges & 7-bar tapered hashed wedges,
  - RDKit-style soft translucent pharmacophore / active-site highlight ribbons.
- ``crystal()`` & ``molecule3d()`` — VESTA + UCSF ChimeraX (`preset publication 1`)
  3D renderer with Blinn-Phong spheres, parallel 3D double-bond cylinders,
  12-direction SSAO crevices, smooth ChimeraX ink silhouettes, and cut-glass
  directional-lit coordination polyhedra.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from mintfig.themes import Theme

from ._render3d import EDITORIAL_ELEMENTS, RenderStyle, render_structure_3d
from ._style import annotate_box, is_dark_theme, make_matter_panel

HETERO_COLORS_LIGHT: dict[str, str] = {
    "O": "#B83227",
    "N": "#1E4E8C",
    "S": "#B07D12",
    "P": "#C2591A",
    "F": "#157A5E",
    "Cl": "#157A5E",
    "Br": "#8C322A",
    "I": "#6D3E8A",
    "Ni": "#0F766E",
    "Fe": "#B84A27",
    "Co": "#1B6B7C",
    "Mn": "#7C3F8C",
    "Ru": "#176B6F",
    "Pd": "#245C7A",
    "Pt": "#4A5568",
    "Li": "#B57918",
    "B": "#C25940",
}

HETERO_COLORS_DARK: dict[str, str] = {
    "O": "#F2746B",
    "N": "#72A8F2",
    "S": "#F0C85A",
    "P": "#F29C58",
    "F": "#52D6AE",
    "Cl": "#52D6AE",
    "Br": "#E07A6E",
    "I": "#C19AE0",
    "Ni": "#4FE3B8",
    "Fe": "#F08C62",
    "Co": "#56C6DC",
    "Mn": "#C892E0",
    "Ru": "#4FD1C5",
    "Pd": "#6BB8E0",
    "Pt": "#CBD5E1",
    "Li": "#F0C85A",
    "B": "#F0947C",
}


def _group_ink(label: str, theme: Theme, color_mode: str = "editorial") -> str:
    """Resolve muted editorial ink for a 2D chemical atom/group label."""
    if color_mode == "mono":
        return theme.ink
    palette = HETERO_COLORS_DARK if is_dark_theme(theme) else HETERO_COLORS_LIGHT
    clean = label.strip().lstrip("*")
    if clean in palette:
        return palette[clean]
    if clean in ("Me", "Et", "Pr", "i-Pr", "t-Bu", "Ph", "Ac", "CH₃", "CH₂", "H₃C", "C"):
        return theme.ink
    for sym in sorted(palette, key=len, reverse=True):
        if clean.startswith(sym) or clean.endswith(sym):
            return palette[sym]
    return theme.ink


def _find_small_rings(n_atoms: int, bonds: Sequence[tuple[int, int, Any]], max_len: int = 7) -> list[list[int]]:
    """Find chordless small cycles (3..max_len) in a 2D molecular graph (pure Python)."""
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j, order in bonds:
        if order in ("dash", "coord", "hbond"):
            continue
        adj[i].append(j)
        adj[j].append(i)

    seen: set[frozenset[int]] = set()
    rings: list[list[int]] = []

    def dfs(start: int, cur: int, path: list[int]) -> None:
        if len(path) > max_len:
            return
        for nb in adj[cur]:
            if nb == start and len(path) >= 3:
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    rings.append(list(path))
            elif nb > start and nb not in path and len(path) < max_len:
                dfs(start, nb, path + [nb])

    for u in range(n_atoms):
        dfs(u, u, [u])

    rings.sort(key=len)
    basis: list[list[int]] = []
    covered_edges: set[tuple[int, int]] = set()
    for r in rings:
        r_edges = {(min(r[k], r[(k + 1) % len(r)]), max(r[k], r[(k + 1) % len(r)])) for k in range(len(r))}
        if not r_edges.issubset(covered_edges):
            basis.append(r)
            covered_edges |= r_edges
    return basis


def _segments_properly_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    """Return True if open line segments ``(a1, a2)`` and ``(b1, b2)`` cross strictly inside."""
    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a1, a2, b1)
    o2 = orient(a1, a2, b2)
    o3 = orient(b1, b2, a1)
    o4 = orient(b1, b2, a2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def validate_molecule_2d(
    atoms: Sequence[tuple[float, float, str]],
    bonds: Sequence[tuple[int, int, Any]],
) -> dict[str, Any]:
    """Audit 2D molecular geometry: bond lengths, vertex angles, crossings, and overlaps."""
    pts = [(float(x), float(y), str(s)) for x, y, s in atoms]
    cov_bonds = [(int(i), int(j), o) for i, j, o in bonds if o not in ("dash", "coord", "hbond")]
    all_bonds = [(int(i), int(j), o) for i, j, o in bonds]

    cov_lens = [float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])) for i, j, _ in cov_bonds]
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j, _ in cov_bonds:
        adj[i].append(j)
        adj[j].append(i)

    vertex_angles: list[tuple[int, float]] = []
    for u, nbs in adj.items():
        if len(nbs) < 2:
            continue
        vecs = []
        for v in nbs:
            dx, dy = pts[v][0] - pts[u][0], pts[v][1] - pts[u][1]
            ang = math.atan2(dy, dx)
            vecs.append(ang)
        vecs.sort()
        for k in range(len(vecs)):
            diff = vecs[(k + 1) % len(vecs)] - vecs[k]
            if diff <= 0:
                diff += 2.0 * math.pi
            vertex_angles.append((u, math.degrees(diff)))

    crossings: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for idx_a in range(len(all_bonds)):
        i1, j1, _ = all_bonds[idx_a]
        for idx_b in range(idx_a + 1, len(all_bonds)):
            i2, j2, _ = all_bonds[idx_b]
            if len({i1, j1, i2, j2}) < 4:
                continue
            if _segments_properly_intersect(pts[i1][:2], pts[j1][:2], pts[i2][:2], pts[j2][:2]):
                crossings.append(((i1, j1), (i2, j2)))

    bonded_pairs = {(min(i, j), max(i, j)) for i, j, _ in all_bonds}
    min_nonbonded = float("inf")
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if (i, j) in bonded_pairs:
                continue
            d = float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]))
            if d < min_nonbonded:
                min_nonbonded = d

    return {
        "covalent_lengths": cov_lens,
        "mean_bond_length": float(np.mean(cov_lens)) if cov_lens else 0.0,
        "length_cv": float(np.std(cov_lens) / max(float(np.mean(cov_lens)), 1e-9)) if cov_lens else 0.0,
        "vertex_angles_deg": vertex_angles,
        "crossings": crossings,
        "min_nonbonded_dist": min_nonbonded,
    }


def _miter_extension(
    u_vec: tuple[float, float],
    n_vec: tuple[float, float],
    side_sign: float,
    off: float,
    adj_rays: Sequence[tuple[float, float]],
) -> float:
    """Compute exact geometric miter offset ``t`` so a shifted double bond lands dead-on an adjacent bond."""
    best_t = 0.0
    best_score = -1.0
    sx, sy = side_sign * n_vec[0], side_sign * n_vec[1]
    for ax_u, ay_u in adj_rays:
        dot_n = sx * ax_u + sy * ay_u
        if dot_n <= 0.15:
            continue
        dot_u = u_vec[0] * ax_u + u_vec[1] * ay_u
        # Prefer the adjacent bond closest to this side of the double bond
        if dot_n > best_score:
            best_score = dot_n
            t = off * (dot_u / dot_n)
            best_t = float(np.clip(t, -off * 1.4, off * 1.4))
    return best_t


# --------------------------------------------------------------------------- #
# Engine A: ChemDraw ACS 1996 / Nature Chemistry / RDKit-Style 2D Molecule
# --------------------------------------------------------------------------- #
def molecule(
    atoms: Sequence[tuple[float, float, str]],
    bonds: Sequence[tuple[int, int, float | str]],
    *,
    show_carbons: bool = False,
    highlight_atoms: Sequence[int] = (),
    highlight_regions: Sequence[tuple[Sequence[int], str | None, str | None]] = (),
    highlight_label: str | None = None,
    atom_values: Mapping[int, float] | None = None,
    atom_values_label: str | None = None,
    charges: Mapping[int, str] | None = None,
    curved_arrows: Sequence[tuple[tuple[float, float], tuple[float, float], float, str | None]] = (),
    annotations: Sequence[tuple[float, float, str]] = (),
    formula_box: str | None = None,
    color_mode: Literal["editorial", "mono"] = "editorial",
    aromatic_style: Literal["kekule", "circle"] = "kekule",
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return an ACS-1996 / Nature-Chemistry-grade 2D skeletal structure ``mintfig.Panel``."""
    pts = [(float(x), float(y), str(s)) for x, y, s in atoms]
    hi_set = set(highlight_atoms)
    rings = _find_small_rings(len(pts), bonds)

    # Map each bond edge -> (ring_centroid, ring_vertex_list)
    edge_ring_info: dict[tuple[int, int], tuple[tuple[float, float], list[int]]] = {}
    for ring in rings:
        rcx = float(np.mean([pts[k][0] for k in ring]))
        rcy = float(np.mean([pts[k][1] for k in ring]))
        m = len(ring)
        for k in range(m):
            a, b = ring[k], ring[(k + 1) % m]
            ekey = (min(a, b), max(a, b))
            edge_ring_info.setdefault(ekey, ((rcx, rcy), ring))

    # Build adjacency for smart heteroatom alignment & exact double-bond mitering
    nbrs: dict[int, list[int]] = defaultdict(list)
    cov_nbrs: dict[int, list[int]] = defaultdict(list)
    for i, j, order in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)
        if order not in ("dash", "coord", "hbond"):
            cov_nbrs[i].append(j)
            cov_nbrs[j].append(i)

    facts = [f"2D skeletal structure ({len(pts)} sites, {len(bonds)} bonds, {len(rings)} ring(s))"]
    if formula_box:
        facts.append(formula_box.replace("\n", "; "))

    def _draw(ax: Axes, theme: Theme) -> None:
        ax.set_facecolor(theme.background)
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")
        ax._mintchem_domain = "molecule"  # type: ignore[attr-defined]

        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        bond_lens = [
            float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]))
            for i, j, o in bonds
            if o not in ("dash", "coord", "hbond") and np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]) > 1e-4
        ]
        if not bond_lens:
            bond_lens = [
                float(np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]))
                for i, j, _ in bonds
                if np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]) > 1e-4
            ]
        unit_b = float(np.median(bond_lens)) if bond_lens else 1.0
        span = max(float(np.ptp(xs)), float(np.ptp(ys)), unit_b)

        # ACS 1996 proportions strictly tied to canonical bond length
        dbl_sep = unit_b * 0.145
        wedge_half_w = unit_b * 0.125
        bond_lw = 1.55 if span < 8.5 * unit_b else 1.35

        # 1. RDKit / Nature Chemistry soft highlight ribbons behind bonds (Polygon patches)
        region_legend: list[tuple[str, str]] = []
        default_hi_cols = list(theme.accent_colors) + ["#D97706", "#7C3AED"]
        for r_idx, (r_atoms, r_col, r_lbl) in enumerate(highlight_regions):
            rset = set(r_atoms)
            col = r_col or default_hi_cols[r_idx % len(default_hi_cols)]
            if r_lbl:
                region_legend.append((col, r_lbl))
            for a_i in rset:
                if 0 <= a_i < len(pts):
                    ax.add_patch(
                        Circle(
                            (pts[a_i][0], pts[a_i][1]),
                            radius=unit_b * 0.30,
                            facecolor=col,
                            edgecolor="none",
                            alpha=0.17,
                            zorder=0.8,
                        )
                    )
            for bi, bj, _ in bonds:
                if bi in rset and bj in rset:
                    x1, y1, _ = pts[bi]
                    x2, y2, _ = pts[bj]
                    dx, dy = x2 - x1, y2 - y1
                    bl = max(float(np.hypot(dx, dy)), 1e-6)
                    nx, ny = -dy / bl, dx / bl
                    hw = unit_b * 0.22
                    ax.add_patch(
                        Polygon(
                            [
                                (x1 + nx * hw, y1 + ny * hw),
                                (x2 + nx * hw, y2 + ny * hw),
                                (x2 - nx * hw, y2 - ny * hw),
                                (x1 - nx * hw, y1 - ny * hw),
                            ],
                            closed=True,
                            facecolor=col,
                            edgecolor="none",
                            alpha=0.16,
                            zorder=0.7,
                        )
                    )

        for idx in hi_set:
            if 0 <= idx < len(pts):
                hx, hy, sym = pts[idx]
                col = _group_ink(sym, theme, color_mode)
                ax.add_patch(
                    Circle(
                        (hx, hy),
                        radius=unit_b * 0.34,
                        facecolor=col,
                        edgecolor=col,
                        alpha=0.16,
                        linewidth=0.95,
                        zorder=0.9,
                    )
                )

        if atom_values:
            # Smooth RDKit SimilarityMaps-style continuous diverging Gaussian electronic field + iso-contours
            vmax = max(abs(float(v)) for v in atom_values.values()) or 1.0
            pad_f = unit_b * 1.15
            gx = np.linspace(float(np.min(xs)) - pad_f, float(np.max(xs)) + pad_f, 220)
            gy = np.linspace(float(np.min(ys)) - pad_f, float(np.max(ys)) + pad_f, 220)
            XX, YY = np.meshgrid(gx, gy)
            field = np.zeros_like(XX, dtype=float)
            sigma = unit_b * 0.56
            for idx, val in atom_values.items():
                if 0 <= idx < len(pts):
                    px_a, py_a, _ = pts[idx]
                    field += (float(val) / vmax) * np.exp(-((XX - px_a) ** 2 + (YY - py_a) ** 2) / (2.0 * sigma * sigma))
            fmax = max(float(np.max(np.abs(field))), 1e-6)
            fnorm = np.clip(field / fmax, -1.0, 1.0)
            dark_m = is_dark_theme(theme)
            bg_rgb_m = np.asarray(to_rgb(theme.background), dtype=float)
            neg_rgb = np.asarray(to_rgb("#3B82F6" if dark_m else "#1E5AA8"), dtype=float)
            pos_rgb = np.asarray(to_rgb("#F2746B" if dark_m else "#C84B31"), dtype=float)
            # Composite smooth diverging Gaussian field + crisp anti-aliased iso-contour lines directly to RGB
            mag = np.abs(fnorm)
            tint = np.where(fnorm[..., None] < 0.0, neg_rgb[None, None, :], pos_rgb[None, None, :])
            alpha_f = np.clip((mag ** 1.15) * 0.42, 0.0, 0.50)
            # Crisp subtle iso-contour rings at ±0.24, ±0.48, ±0.72 (classic RDKit SimilarityMaps look)
            iso_mask = np.zeros_like(fnorm, dtype=float)
            for lvl in (-0.72, -0.48, -0.24, 0.24, 0.48, 0.72):
                iso_mask = np.maximum(iso_mask, np.clip(1.0 - np.abs(fnorm - lvl) / 0.022, 0.0, 1.0))
            alpha_tot = np.clip(alpha_f + iso_mask * 0.28, 0.0, 0.72)
            rgb_field = np.clip(bg_rgb_m[None, None, :] * (1.0 - alpha_tot[..., None]) + tint * alpha_tot[..., None], 0.0, 1.0)
            ax.imshow(
                rgb_field,
                extent=(float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])),
                origin="lower",
                interpolation="bilinear",
                zorder=0.4,
            )

        def _has_label(idx: int) -> bool:
            sym = pts[idx][2]
            return sym != "C" or show_carbons or idx in hi_set

        def _is_stacked_nh(idx: int) -> bool:
            """ChemDraw rule: 2-bonded NH / HN puts N dead-center on vertex and stacks H cleanly away."""
            return pts[idx][2] in ("NH", "HN") and len(nbrs.get(idx, ())) >= 2

        def _ray_box_trim(idx: int, ux: float, uy: float, seg_len: float) -> float:
            """Exact directional ray–rectangle trim distance around a heteroatom label."""
            if not _has_label(idx):
                return 0.0
            sym = pts[idx][2]
            if _is_stacked_nh(idx) or len(sym) == 1:
                hx, hy = unit_b * 0.25, unit_b * 0.27
            elif sym in ("Ni", "Fe", "Co", "Mn", "Pd", "Pt", "Ru", "Cl", "Br", "Si", "Li"):
                hx, hy = unit_b * 0.30, unit_b * 0.25
            else:
                # Terminal groups (OH, NH₂, CO₂Et) anchor on their bonded atom right at (x, y)
                hx, hy = unit_b * 0.25, unit_b * 0.27
            tx = hx / max(abs(ux), 1e-6)
            ty = hy / max(abs(uy), 1e-6)
            return min(tx, ty, 0.37 * seg_len)

        # Optional inscribed aromatic circles
        circle_arom_edges: set[tuple[int, int]] = set()
        if aromatic_style == "circle":
            bond_orders = {(min(i, j), max(i, j)): o for i, j, o in bonds}
            for ring in rings:
                m = len(ring)
                if m in (5, 6) and all(
                    bond_orders.get((min(ring[k], ring[(k + 1) % m]), max(ring[k], ring[(k + 1) % m]))) == 1.5
                    for k in range(m)
                ):
                    rcx = float(np.mean([pts[k][0] for k in ring]))
                    rcy = float(np.mean([pts[k][1] for k in ring]))
                    rad = float(np.mean([np.hypot(pts[k][0] - rcx, pts[k][1] - rcy) for k in ring])) * 0.60
                    ax.add_patch(Circle((rcx, rcy), radius=rad, facecolor="none", edgecolor=theme.ink, linewidth=bond_lw * 0.85, zorder=2))
                    for k in range(m):
                        circle_arom_edges.add((min(ring[k], ring[(k + 1) % m]), max(ring[k], ring[(k + 1) % m])))

        def _adj_unit_rays(vertex: int, exclude: int) -> list[tuple[float, float]]:
            out = []
            for nb in cov_nbrs.get(vertex, ()):
                if nb == exclude:
                    continue
                vx, vy = pts[nb][0] - pts[vertex][0], pts[nb][1] - pts[vertex][1]
                vl = float(np.hypot(vx, vy))
                if vl > 1e-6:
                    out.append((vx / vl, vy / vl))
            return out

        # 2. Draw mathematically aligned ACS-1996 bonds
        for i, j, order in bonds:
            x1, y1, _ = pts[i]
            x2, y2, _ = pts[j]
            dx, dy = x2 - x1, y2 - y1
            length = max(float(np.hypot(dx, dy)), 1e-6)
            ux, uy = dx / length, dy / length
            nx, ny = -uy, ux

            r1 = _ray_box_trim(i, ux, uy, length)
            r2 = _ray_box_trim(j, -ux, -uy, length)
            sx1, sy1 = x1 + ux * r1, y1 + uy * r1
            sx2, sy2 = x2 - ux * r2, y2 - uy * r2
            ekey = (min(i, j), max(i, j))

            if order in ("dash", "coord", "hbond"):
                # Slightly larger clearance on coordination dashes so they never kiss atom text bboxes
                c1 = min(r1 * 1.18, 0.36 * length) if _has_label(i) else 0.0
                c2 = min(r2 * 1.18, 0.36 * length) if _has_label(j) else 0.0
                col = theme.accent_colors[0] if order in ("dash", "coord") else theme.muted
                ax.plot(
                    [x1 + ux * c1, x2 - ux * c2],
                    [y1 + uy * c1, y2 - uy * c2],
                    color=col,
                    lw=bond_lw * 0.90,
                    ls=(0, (3.0, 2.4)),
                    zorder=2,
                )

            elif order == "wedge":
                # Solid tapered ACS wedge: pinpoint tip at stereocenter i -> clean base at trimmed j
                w = wedge_half_w
                poly = Polygon(
                    [(sx1, sy1), (sx2 + nx * w, sy2 + ny * w), (sx2 - nx * w, sy2 - ny * w)],
                    closed=True,
                    facecolor=theme.ink,
                    edgecolor=theme.ink,
                    linewidth=0.30,
                    zorder=2.2,
                )
                ax.add_patch(poly)

            elif order in ("hash", "dash_wedge"):
                # Iconic ChemDraw 7-bar tapered parallel hashed wedge spanning full trimmed bond
                n_hashes = 7
                for k in range(n_hashes):
                    frac = 0.08 + 0.92 * (k / max(n_hashes - 1, 1))
                    px = sx1 + frac * (sx2 - sx1)
                    py = sy1 + frac * (sy2 - sy1)
                    hw = wedge_half_w * (0.18 + 0.82 * frac)
                    ax.plot(
                        [px - nx * hw, px + nx * hw],
                        [py - ny * hw, py + ny * hw],
                        color=theme.ink,
                        lw=max(1.0, bond_lw * 0.74),
                        solid_capstyle="butt",
                        zorder=2.2,
                    )

            elif order == "wavy":
                ts = np.linspace(0.0, 1.0, 48)
                amp = wedge_half_w * 0.75 * np.sin(ts * 4.0 * np.pi)
                ax.plot(sx1 + ts * (sx2 - sx1) + amp * nx, sy1 + ts * (sy2 - sy1) + amp * ny, color=theme.ink, lw=bond_lw * 0.9, solid_capstyle="round", zorder=2.2)

            elif order == 2 or (order == 1.5 and ekey not in circle_arom_edges):
                if ekey in edge_ring_info:
                    # Exact interior-angle beveled ring double bond!
                    (rcx, rcy), ring = edge_ring_info[ekey]
                    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    if (rcx - mx) * nx + (rcy - my) * ny < 0:
                        nx, ny = -nx, -ny
                    d_in = dbl_sep * 1.08

                    # Compute exact interior half-angles at vertices i and j from ring neighbors
                    def _ring_bevel(v_idx: int, other_idx: int, u_dir: tuple[float, float], r_lbl: float) -> float:
                        pos_in_r = ring.index(v_idx)
                        m_r = len(ring)
                        prev_v = ring[(pos_in_r - 1) % m_r]
                        next_v = ring[(pos_in_r + 1) % m_r]
                        adj_v = next_v if prev_v == other_idx else prev_v
                        ax_v, ay_v = pts[adj_v][0] - pts[v_idx][0], pts[adj_v][1] - pts[v_idx][1]
                        al = max(float(np.hypot(ax_v, ay_v)), 1e-6)
                        cos_th = float(np.clip((u_dir[0] * ax_v + u_dir[1] * ay_v) / al, -0.98, 0.98))
                        theta = math.acos(cos_th)
                        cot_half = 1.0 / max(math.tan(0.5 * theta), 0.25)
                        return max(r_lbl + 0.03 * length, d_in * cot_half + 0.035 * length)

                    ax.plot([sx1, sx2], [sy1, sy2], color=theme.ink, lw=bond_lw, solid_capstyle="round", zorder=2)
                    b1 = _ring_bevel(i, j, (ux, uy), r1)
                    b2 = _ring_bevel(j, i, (-ux, -uy), r2)
                    ix1, iy1 = x1 + ux * b1 + nx * d_in, y1 + uy * b1 + ny * d_in
                    ix2, iy2 = x2 - ux * b2 + nx * d_in, y2 - uy * b2 + ny * d_in
                    ax.plot([ix1, ix2], [iy1, iy2], color=theme.ink, lw=bond_lw * 0.92, solid_capstyle="butt", zorder=2)
                else:
                    # Exact line–line mitered acyclic double bond (lands dead-on adjacent C–X bonds!)
                    off = dbl_sep * 0.56
                    rays_i = _adj_unit_rays(i, j) if not _has_label(i) else []
                    rays_j = _adj_unit_rays(j, i) if not _has_label(j) else []
                    for sign in (-1.0, 1.0):
                        ext_i = _miter_extension((ux, uy), (nx, ny), sign, off, rays_i) if rays_i else 0.0
                        ext_j = _miter_extension((-ux, -uy), (nx, ny), sign, off, rays_j) if rays_j else 0.0
                        p1x = sx1 + sign * nx * off + ux * ext_i
                        p1y = sy1 + sign * ny * off + uy * ext_i
                        p2x = sx2 + sign * nx * off - ux * ext_j
                        p2y = sy2 + sign * ny * off - uy * ext_j
                        ax.plot(
                            [p1x, p2x],
                            [p1y, p2y],
                            color=theme.ink,
                            lw=bond_lw * 0.94,
                            solid_capstyle="butt" if (rays_i or rays_j) else "round",
                            zorder=2,
                        )

            elif order == 3:
                off = dbl_sep * 0.92
                for sign in (-1.0, 0.0, 1.0):
                    b1 = r1 if sign == 0.0 else max(r1, 0.08 * length)
                    b2 = r2 if sign == 0.0 else max(r2, 0.08 * length)
                    ax.plot(
                        [x1 + ux * b1 + sign * nx * off, x2 - ux * b2 + sign * nx * off],
                        [y1 + uy * b1 + sign * ny * off, y2 - uy * b2 + sign * ny * off],
                        color=theme.ink,
                        lw=bond_lw * 0.88,
                        solid_capstyle="round",
                        zorder=2,
                    )

            else:
                ax.plot([sx1, sx2], [sy1, sy2], color=theme.ink, lw=bond_lw, solid_capstyle="round", zorder=2)

        # 3. Draw heteroatoms & chemical groups with ChemDraw stacked N/H & exact terminal anchoring
        label_fs = 8.4 if span < 8.5 * unit_b else 7.6
        for idx, (ax_x, ax_y, sym) in enumerate(pts):
            if not _has_label(idx):
                continue
            col = _group_ink(sym, theme, color_mode)
            is_hi = idx in hi_set

            if _is_stacked_nh(idx):
                # Put 'N' dead-center on vertex (x, y) and stack 'H' away from incoming bonds!
                avg_dy = float(np.mean([pts[nb][1] - ax_y for nb in nbrs[idx]]))
                h_dir = -1.0 if avg_dy >= 0.0 else 1.0
                t_n = ax.text(
                    ax_x, ax_y, "N", ha="center", va="center",
                    fontsize=label_fs, fontweight="bold", color=col, zorder=5,
                )
                t_h = ax.text(
                    ax_x, ax_y + h_dir * unit_b * 0.44, "H", ha="center", va="center",
                    fontsize=label_fs * 0.90, fontweight="bold", color=col, zorder=5,
                )
                t_n._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                t_h._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                continue

            ha = "center"
            tx = ax_x
            if len(sym) >= 2 and len(nbrs.get(idx, ())) == 1 and sym not in ("Ni", "Fe", "Co", "Mn", "Pd", "Pt", "Ru", "Cl", "Br", "Si", "Li"):
                nb = nbrs[idx][0]
                vx = ax_x - pts[nb][0]
                if vx > 0.25 * unit_b:
                    ha = "left"
                    tx = ax_x - unit_b * 0.14
                elif vx < -0.25 * unit_b:
                    ha = "right"
                    tx = ax_x + unit_b * 0.14
                else:
                    # Vertical terminal group like NH₂ below C5 -> center on the 'N' (slight right shift for subscripted H₂)
                    ha = "left"
                    tx = ax_x - unit_b * 0.14
            t = ax.text(
                tx,
                ax_y,
                sym,
                ha=ha,
                va="center",
                fontsize=label_fs + (0.6 if is_hi else 0.0),
                fontweight="bold" if (is_hi or len(sym) <= 3) else "normal",
                color=col,
                zorder=5,
            )
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        for ax_x, ax_y, txt in annotations:
            ax.text(ax_x, ax_y, txt, ha="center", va="center", fontsize=7.6, color=theme.muted, fontstyle="italic", zorder=6)

        # Optional circled formal charge badges (e.g. '+' / '−')
        if charges:
            for c_idx, chg in charges.items():
                if 0 <= c_idx < len(pts):
                    cx_c, cy_c, _ = pts[c_idx]
                    c_col = "#B83227" if chg in ("−", "-") else "#1E4E8C"
                    t_chg = ax.text(
                        cx_c + unit_b * 0.24, cy_c + unit_b * 0.24, chg,
                        ha="center", va="center", fontsize=6.6, fontweight="bold", color=c_col,
                        bbox={"boxstyle": "circle,pad=0.10", "facecolor": theme.background, "edgecolor": c_col, "linewidth": 0.65},
                        zorder=7,
                    )
                    t_chg._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        # Optional sleek ChemDraw curved electron-pushing mechanism arrows
        for p_start, p_end, rad, arr_col in curved_arrows:
            col_a = arr_col or (theme.accent_colors[1] if len(theme.accent_colors) > 1 else "#C84B31")
            ax.add_patch(
                FancyArrowPatch(
                    p_start, p_end,
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>,head_length=5.5,head_width=3.2",
                    color=col_a,
                    linewidth=1.35,
                    zorder=6.5,
                )
            )

        if formula_box:
            annotate_box(ax, formula_box, (0.03, 0.97), theme, ha="left", va="top", fontsize=7.6)

        if atom_values and not region_legend:
            # Clean bottom diverging ESP / partial-charge legend strip (2 well-spaced labels)
            t_neg = ax.text(0.24, 0.025, "● δ⁻ electron-rich", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E5AA8" if not is_dark_theme(theme) else "#60A5FA", zorder=6)
            t_pos = ax.text(0.76, 0.025, "● δ⁺ electrophilic", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#C84B31" if not is_dark_theme(theme) else "#F87171", zorder=6)
            t_neg._mintfig_heatmap_text = True  # type: ignore[attr-defined]
            t_pos._mintfig_heatmap_text = True  # type: ignore[attr-defined]
        elif region_legend:
            n_leg = len(region_legend)
            for k, (col, lbl) in enumerate(region_legend):
                frac_x = (k + 0.5) / n_leg if n_leg > 1 else 0.5
                t_l = ax.text(
                    frac_x, 0.025, f"● {lbl}", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col, zorder=6,
                )
                t_l._mintfig_heatmap_text = True  # type: ignore[attr-defined]
        elif highlight_label:
            ax.text(
                0.50, 0.03, highlight_label, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=theme.accent_colors[0], zorder=6,
            )

        pad_x = max(unit_b * 1.10, float(np.ptp(xs)) * 0.18)
        pad_y_top = max(unit_b * 1.40, float(np.ptp(ys)) * 0.28)
        pad_y_bot = max(unit_b * 1.15, float(np.ptp(ys)) * 0.24)
        ax.set_xlim(float(np.min(xs)) - pad_x, float(np.max(xs)) + pad_x)
        ax.set_ylim(float(np.min(ys)) - pad_y_bot, float(np.max(ys)) + pad_y_top)

    return make_matter_panel(
        _draw,
        title=title or "Molecular structure",
        height_mm=height_mm,
        describe=f"ACS-1996 2D skeletal chemical structure ({len(pts)} sites, {len(bonds)} bonds)",
        facts=facts,
        measure_note="ACS-1996 skeletal drawing; solid/hashed wedges show stereochemistry",
    )


# --------------------------------------------------------------------------- #
# Engine B: VESTA + ChimeraX 3D Crystal & Molecular Conformer Panels
# --------------------------------------------------------------------------- #
def _draw_axis_triad(ax: Axes, rot: np.ndarray, theme: Theme, origin: tuple[float, float] = (0.09, 0.21)) -> None:
    """Draw a crisp vector crystallographic (a, b, c) axis triad in Axes coords."""
    ax_len = 0.068
    ox, oy = origin
    for vec, lbl in ((np.array([1.0, 0.0, 0.0]), "a"), (np.array([0.0, 1.0, 0.0]), "b"), (np.array([0.0, 0.0, 1.0]), "c")):
        rv = rot @ vec
        ax.annotate(
            "",
            xy=(ox + rv[0] * ax_len, oy + rv[1] * ax_len),
            xytext=(ox, oy),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": theme.muted, "lw": 0.95, "shrinkA": 0, "shrinkB": 0},
            zorder=8,
        )
        t = ax.text(
            ox + rv[0] * (ax_len + 0.028),
            oy + rv[1] * (ax_len + 0.028),
            lbl,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.6,
            fontstyle="italic",
            fontweight="bold",
            color=theme.ink,
            zorder=9,
        )
        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]


def _draw_species_legend(
    ax: Axes,
    theme: Theme,
    legend_items: Sequence[tuple[str, str]],
    atom_colors: dict[str, str] | None = None,
) -> None:
    """Draw a clean single-line colored species legend at the bottom of a 3D panel."""
    if not legend_items:
        return
    dark = is_dark_theme(theme)
    n_leg = len(legend_items)
    for k, (sym, desc) in enumerate(legend_items):
        hex_c = (atom_colors or {}).get(sym) or EDITORIAL_ELEMENTS.get(sym, ("#5C6B73", 0.6))[0]
        if dark and sym == "C" and (not atom_colors or "C" not in atom_colors):
            hex_c = "#8B95A5"
        r, g, b = to_rgb(hex_c)
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        glyph = "●"
        if not dark and luma > 0.76:
            hex_c = "#64748B"
            glyph = "○"
        x_frac = (k + 0.5) / n_leg if n_leg <= 3 else (0.14 + 0.72 * k / max(n_leg - 1, 1))
        t = ax.text(
            x_frac, 0.025, f"{glyph} {desc}", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=hex_c, zorder=9,
        )
        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]


def crystal(
    coords: Sequence[Sequence[float]],
    symbols: Sequence[str],
    *,
    cell: Sequence[Sequence[float]] | None = None,
    bonds: Sequence[tuple[int, int] | tuple[int, int, float]] = (),
    dashed_bonds: Sequence[tuple[int, int, str | None]] = (),
    polyhedra: Sequence[tuple[Sequence[int], str | None, float]] = (),
    ring_fills: Sequence[tuple[Sequence[int], str | None, float]] = (),
    pore_spheres: Sequence[tuple[Sequence[float], float, str | None, float]] = (),
    azim: float = 26.0,
    elev: float = 18.0,
    roll: float = 0.0,
    perspective: float = 0.0,
    render_style: RenderStyle = "vesta",
    radius_scale: float = 0.60,
    bond_radius: float = 0.115,
    atom_colors: dict[str, str] | None = None,
    ao_strength: float = 0.42,
    shadow_strength: float = 0.24,
    silhouette_strength: float = 0.86,
    show_cell: bool = True,
    show_axes: bool = True,
    formula_box: str | None = None,
    legend_items: Sequence[tuple[str, str]] = (),
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a VESTA + ChimeraX-grade 3D crystal structure ``mintfig.Panel``."""
    pts = np.asarray(coords, dtype=np.float64)
    syms = [str(s) for s in symbols]
    cell_mat = np.asarray(cell, dtype=np.float64) if cell is not None else None

    cell_edges: list[tuple[np.ndarray, np.ndarray]] = []
    if show_cell and cell_mat is not None and cell_mat.shape == (3, 3):
        corners = [
            i * cell_mat[0] + j * cell_mat[1] + k * cell_mat[2]
            for i in (0, 1)
            for j in (0, 1)
            for k in (0, 1)
        ]
        for a, b in (
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
        ):
            cell_edges.append((corners[a], corners[b]))

    facts = [f"3D crystal structure ({len(pts)} atoms, {len(polyhedra)} polyhedral faces, style={render_style})"]
    if formula_box:
        facts.append(formula_box.replace("\n", "; "))

    def _draw(ax: Axes, theme: Theme) -> None:
        ax.set_facecolor(theme.background)
        ax.set_axis_off()
        ax.set_aspect("equal", adjustable="box")
        ax._mintchem_domain = "crystal"  # type: ignore[attr-defined]
        dark = is_dark_theme(theme)

        resolved_poly = [
            (list(f_idx), f_col or theme.accent_colors[0], float(f_alpha))
            for f_idx, f_col, f_alpha in polyhedra
        ]
        resolved_rings = [
            (list(r_idx), r_col or theme.accent_colors[0], float(r_alpha))
            for r_idx, r_col, r_alpha in ring_fills
        ]
        resolved_pores = [
            (list(p_c), float(p_r), p_col or "#E5A632", float(p_a))
            for p_c, p_r, p_col, p_a in pore_spheres
        ]

        rgb_img, rot = render_structure_3d(
            pts,
            syms,
            bonds=bonds,
            dashed_bonds=dashed_bonds,
            polyhedra=resolved_poly,
            ring_fills=resolved_rings,
            pore_spheres=resolved_pores,
            cell_edges=cell_edges,
            azim=azim,
            elev=elev,
            roll=roll,
            perspective=perspective,
            style=render_style,
            radius_scale=radius_scale,
            bond_radius=bond_radius,
            dual_color_bonds=True,
            atom_colors=atom_colors,
            bg_hex=theme.background,
            ink_hex=theme.ink,
            dark=dark,
            ao_strength=ao_strength,
            shadow_strength=shadow_strength,
            silhouette_strength=silhouette_strength,
            ground_shadow=True,
            size_px=720,
            supersample=2,
        )
        ax.imshow(rgb_img, origin="upper", interpolation="bilinear")
        ax.set_xlim(0, rgb_img.shape[1])
        ax.set_ylim(rgb_img.shape[0], 0)

        if show_axes:
            _draw_axis_triad(ax, rot, theme)
        if formula_box:
            annotate_box(ax, formula_box, (0.03, 0.97), theme, ha="left", va="top", fontsize=7.5)
        _draw_species_legend(ax, theme, legend_items, atom_colors=atom_colors)

    note = {
        "vesta": "VESTA-style cut-glass polyhedra, glossy spheres & AO crevices",
        "chimerax": "ChimeraX publication silhouettes, 3D double bonds & AO shading",
        "cpk": "van der Waals CPK space-filling with crevice ambient occlusion",
    }[render_style]

    return make_matter_panel(
        _draw,
        title=title or "Crystal structure",
        height_mm=height_mm,
        describe=f"3D crystal visualization ({len(pts)} atoms, {render_style} mode)",
        facts=facts,
        measure_note=note,
    )


def molecule3d(
    coords: Sequence[Sequence[float]],
    symbols: Sequence[str],
    *,
    bonds: Sequence[tuple[int, int] | tuple[int, int, float]] = (),
    dashed_bonds: Sequence[tuple[int, int, str | None]] = (),
    ring_fills: Sequence[tuple[Sequence[int], str | None, float]] = (),
    pore_spheres: Sequence[tuple[Sequence[float], float, str | None, float]] = (),
    azim: float = 28.0,
    elev: float = 16.0,
    roll: float = 0.0,
    perspective: float = 0.10,
    render_style: RenderStyle = "chimerax",
    radius_scale: float = 0.56,
    bond_radius: float = 0.125,
    atom_colors: dict[str, str] | None = None,
    ao_strength: float = 0.48,
    shadow_strength: float = 0.24,
    silhouette_strength: float = 0.90,
    formula_box: str | None = None,
    legend_items: Sequence[tuple[str, str]] = (),
    title: str | None = None,
    height_mm: float = 64.0,
) -> object:
    """Return a ChimeraX-publication-grade 3D ball-and-stick or CPK molecular ``mintfig.Panel``."""
    return crystal(
        coords,
        symbols,
        cell=None,
        bonds=bonds,
        dashed_bonds=dashed_bonds,
        polyhedra=(),
        ring_fills=ring_fills,
        pore_spheres=pore_spheres,
        azim=azim,
        elev=elev,
        roll=roll,
        perspective=perspective,
        render_style=render_style,
        radius_scale=radius_scale,
        bond_radius=bond_radius,
        atom_colors=atom_colors,
        ao_strength=ao_strength,
        shadow_strength=shadow_strength,
        silhouette_strength=silhouette_strength,
        show_cell=False,
        show_axes=False,
        formula_box=formula_box,
        legend_items=legend_items,
        title=title or "3D molecular conformer",
        height_mm=height_mm,
    )


# --------------------------------------------------------------------------- #
# Optional Zero-Dependency Duck-Typed Adapters (ASE / pymatgen)
# --------------------------------------------------------------------------- #
def from_ase(atoms_obj: Any, **kwargs: Any) -> object:
    """Convert an ``ase.Atoms``-like object into a ``mintmatter.crystal()`` panel (duck-typed)."""
    coords = np.asarray(atoms_obj.get_positions(), dtype=float)
    symbols = list(atoms_obj.get_chemical_symbols())
    cell = np.asarray(atoms_obj.get_cell(), dtype=float) if hasattr(atoms_obj, "get_cell") else None
    if cell is not None and np.allclose(cell, 0.0):
        cell = None
    return crystal(coords, symbols, cell=cell, **kwargs)


def from_pymatgen(structure_obj: Any, **kwargs: Any) -> object:
    """Convert a ``pymatgen.Structure``-like object into a ``mintmatter.crystal()`` panel (duck-typed)."""
    coords = np.asarray([s.coords for s in structure_obj.sites], dtype=float)
    symbols = [str(getattr(s.specie, "symbol", s.species_string)) for s in structure_obj.sites]
    cell = np.asarray(structure_obj.lattice.matrix, dtype=float) if hasattr(structure_obj, "lattice") else None
    return crystal(coords, symbols, cell=cell, **kwargs)


# --------------------------------------------------------------------------- #
# Mathematically Exact Crystal & Molecular Geometry Builders (Zero Deps)
# --------------------------------------------------------------------------- #
def octahedron_faces(center_pos: np.ndarray, ligand_indices: Sequence[int], coords: np.ndarray) -> list[tuple[int, int, int]]:
    """Return the 8 triangular faces of an octahedron given 6 ligand indices around ``center_pos``."""
    vecs = np.asarray([coords[idx] - center_pos for idx in ligand_indices], dtype=float)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    used: set[int] = set()
    axes: list[tuple[int, int]] = []
    for i in range(6):
        if i in used:
            continue
        dots = [float(np.dot(vecs[i], vecs[j])) if j != i and j not in used else 2.0 for j in range(6)]
        opp = int(np.argmin(dots))
        axes.append((int(ligand_indices[i]), int(ligand_indices[opp])))
        used.add(i)
        used.add(opp)
    if len(axes) != 3:
        return []
    return [(a, b, c) for a in axes[0] for b in axes[1] for c in axes[2]]


def build_perovskite_supercell(a: float = 6.29, nx: int = 2, ny: int = 2, nz: int = 2, *, centered_cage: bool = True) -> dict[str, Any]:
    """Generate an exact corner-sharing cubic Pm-3m α-CsPbI₃ perovskite with PbI₆ octahedra.

    When ``centered_cage=True`` (the iconic VESTA *Nature Materials* view), renders
    8 corner-sharing PbI₆ octahedra framing a single central golden Cs⁺ ion in the
    12-coordinated cuboctahedral cage (zero disconnected floating corner ions!).
    """
    coords_list: list[np.ndarray] = []
    syms: list[str] = []
    coord_map: dict[tuple[int, int, int], int] = {}

    def add_atom(gx: int, gy: int, gz: int, sym: str) -> int:
        key = (gx, gy, gz)
        if key in coord_map:
            return coord_map[key]
        idx = len(coords_list)
        coord_map[key] = idx
        coords_list.append(np.array([gx * 0.5 * a, gy * 0.5 * a, gz * 0.5 * a], dtype=float))
        syms.append(sym)
        return idx

    pb_octa: list[tuple[int, list[int]]] = []
    bonds: list[tuple[int, int]] = []

    if centered_cage:
        # 8 PbI₆ octahedra at unit-cell corners (0, 2) framing the central Cs⁺ at (1, 1, 1)
        add_atom(1, 1, 1, "Cs")
        for ix in (0, 2):
            for iy in (0, 2):
                for iz in (0, 2):
                    pb_i = add_atom(ix, iy, iz, "Pb")
                    ligs: list[int] = []
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        li = add_atom(ix + dx, iy + dy, iz + dz, "I")
                        ligs.append(li)
                        bonds.append((pb_i, li))
                    pb_octa.append((pb_i, ligs))
        cell = np.diag([a, a, a])
    else:
        for ix in range(nx + 1):
            for iy in range(ny + 1):
                for iz in range(nz + 1):
                    add_atom(2 * ix, 2 * iy, 2 * iz, "Cs")
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    cx, cy, cz = 2 * ix + 1, 2 * iy + 1, 2 * iz + 1
                    pb_i = add_atom(cx, cy, cz, "Pb")
                    ligs = []
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        li = add_atom(cx + dx, cy + dy, cz + dz, "I")
                        ligs.append(li)
                        bonds.append((pb_i, li))
                    pb_octa.append((pb_i, ligs))
        cell = np.diag([a * nx, a * ny, a * nz])

    coords = np.asarray(coords_list, dtype=float)
    polyhedra: list[tuple[list[int], str | None, float]] = []
    for pb_i, ligs in pb_octa:
        for tri in octahedron_faces(coords[pb_i], ligs, coords):
            polyhedra.append((list(tri), None, 0.36))

    return {"coords": coords, "symbols": syms, "bonds": bonds, "polyhedra": polyhedra, "cell": cell}


def build_layered_licoo2() -> dict[str, Any]:
    """Generate an exact 2-slab layered O3-LiCoO₂ cathode with edge-sharing CoO₆ octahedra & Li⁺ gallery."""
    a = 2.82
    c_slab = 5.15
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0])

    coords_list: list[np.ndarray] = []
    syms: list[str] = []

    def add_unique(pos: np.ndarray, sym: str) -> int:
        for idx, p in enumerate(coords_list):
            if np.linalg.norm(p - pos) < 0.15:
                return idx
        coords_list.append(pos.copy())
        syms.append(sym)
        return len(coords_list) - 1

    bonds: list[tuple[int, int]] = []
    co_octa: list[tuple[int, list[int]]] = []
    z_o = 1.02

    o_top_vecs = [
        (a1 + a2) / 3.0 + np.array([0.0, 0.0, z_o]),
        (-2.0 * a1 + a2) / 3.0 + np.array([0.0, 0.0, z_o]),
        (a1 - 2.0 * a2) / 3.0 + np.array([0.0, 0.0, z_o]),
    ]
    o_bot_vecs = [
        -(a1 + a2) / 3.0 + np.array([0.0, 0.0, -z_o]),
        -(-2.0 * a1 + a2) / 3.0 + np.array([0.0, 0.0, -z_o]),
        -(a1 - 2.0 * a2) / 3.0 + np.array([0.0, 0.0, -z_o]),
    ]

    for slab_i, z0 in enumerate((0.0, c_slab)):
        shift = (a1 + a2) / 3.0 if slab_i == 1 else np.zeros(3)
        for ix in range(3):
            for iy in range(3):
                co_pos = ix * a1 + iy * a2 + shift + np.array([0.0, 0.0, z0])
                co_idx = add_unique(co_pos, "Co")
                ligs = []
                for dv in o_top_vecs + o_bot_vecs:
                    o_idx = add_unique(co_pos + dv, "O")
                    ligs.append(o_idx)
                    bonds.append((co_idx, o_idx))
                co_octa.append((co_idx, ligs))

    li_shift = (a1 + a2) / 6.0
    for ix in range(3):
        for iy in range(3):
            li_pos = ix * a1 + iy * a2 + li_shift + np.array([0.0, 0.0, 0.5 * c_slab])
            add_unique(li_pos, "Li")

    coords = np.asarray(coords_list, dtype=float)
    polyhedra: list[tuple[list[int], str | None, float]] = []
    for co_idx, ligs in co_octa:
        for tri in octahedron_faces(coords[co_idx], ligs, coords):
            polyhedra.append((list(tri), "#1D7A8A", 0.44))

    return {"coords": coords, "symbols": syms, "bonds": bonds, "polyhedra": polyhedra}


def build_c60_fullerene(scale: float = 0.72) -> dict[str, Any]:
    """Generate exact 60-atom, 90-bond icosahedral C₆₀ Buckminsterfullerene coordinates."""
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    pts: set[tuple[float, float, float]] = set()
    base_triples = [
        (0.0, 1.0, 3.0 * phi),
        (2.0, 1.0 + 2.0 * phi, phi),
        (1.0, 2.0 + phi, 2.0 * phi),
    ]
    for a, b, c in base_triples:
        for perm in ((a, b, c), (b, c, a), (c, a, b)):
            for sa in (-1.0, 1.0):
                for sb in (-1.0, 1.0):
                    for sc in (-1.0, 1.0):
                        pts.add((round(sa * perm[0], 6), round(sb * perm[1], 6), round(sc * perm[2], 6)))
    coords = np.asarray(sorted(pts), dtype=float) * scale
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    edge = 2.0 * scale
    bonds = [
        (int(i), int(j))
        for i in range(len(coords))
        for j in range(i + 1, len(coords))
        if abs(dmat[i, j] - edge) < 0.15 * scale
    ]
    return {"coords": coords, "symbols": ["C"] * len(coords), "bonds": bonds}


def build_caffeine_3d() -> dict[str, Any]:
    """Generate a chemically accurate 3D Caffeine (C₈H₁₀N₄O₂) conformer with explicit 3D bond orders."""
    atoms = [
        ("N", -1.21,  0.65,  0.00),  # 0: N1
        ("C", -1.24, -0.74,  0.00),  # 1: C2 (=O)
        ("N", -0.02, -1.40,  0.00),  # 2: N3
        ("C",  1.16, -0.68,  0.00),  # 3: C4
        ("C",  1.13,  0.71,  0.00),  # 4: C5
        ("C", -0.06,  1.43,  0.00),  # 5: C6 (=O)
        ("N",  2.42,  1.15,  0.00),  # 6: N7
        ("C",  3.20,  0.03,  0.00),  # 7: C8
        ("N",  2.47, -1.07,  0.00),  # 8: N9
        ("O", -2.31, -1.35,  0.00),  # 9: O2
        ("O", -0.10,  2.66,  0.00),  # 10: O6
        ("C", -2.47,  1.38,  0.02),  # 11: Me on N1
        ("C", -0.01, -2.86,  0.02),  # 12: Me on N3
        ("C",  2.92,  2.52,  0.02),  # 13: Me on N7
        ("H",  4.28,  0.05,  0.00),  # 14: H on C8
        ("H", -3.31,  0.69,  0.05),
        ("H", -2.51,  1.99,  0.92),
        ("H", -2.53,  2.02, -0.86),
        ("H",  0.98, -3.24, -0.22),
        ("H", -0.72, -3.26, -0.70),
        ("H", -0.29, -3.21,  1.01),
        ("H",  2.14,  3.20, -0.32),
        ("H",  3.22,  2.77,  1.04),
        ("H",  3.79,  2.62, -0.62),
    ]
    # Explicit bond orders: 2 on C2=O9, C6=O10, C4=C5, C8=N9 -> renders parallel 3D cylinders!
    bonds = [
        (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 2), (4, 5, 1), (5, 0, 1),
        (4, 6, 1), (6, 7, 1), (7, 8, 2), (8, 3, 1),
        (1, 9, 2), (5, 10, 2),
        (0, 11, 1), (2, 12, 1), (6, 13, 1), (7, 14, 1),
        (11, 15, 1), (11, 16, 1), (11, 17, 1),
        (12, 18, 1), (12, 19, 1), (12, 20, 1),
        (13, 21, 1), (13, 22, 1), (13, 23, 1),
    ]
    coords = np.asarray([[x, y, z] for _, x, y, z in atoms], dtype=float)
    syms = [s for s, _, _, _ in atoms]
    return {"coords": coords, "symbols": syms, "bonds": bonds}


def build_oseltamivir_2d_data() -> dict[str, Any]:
    """Exact ACS-1996 2D coordinates & bonds for Oseltamivir (3R,4R,5S) — all bonds=1.000, angles=120.0°."""
    s3 = math.sqrt(3.0) / 2.0
    atoms = [
        ( s3,  0.5, "C"),       # 0: C1
        (0.0,  1.0, "C"),       # 1: C2
        (-s3,  0.5, "C"),       # 2: C3 (3R)
        (-s3, -0.5, "C"),       # 3: C4 (4R)
        (0.0, -1.0, "C"),       # 4: C5 (5S)
        ( s3, -0.5, "C"),       # 5: C6
        (2 * s3,  1.0, "C"),    # 6: ester C=O
        (2 * s3,  2.0, "O"),    # 7: ester =O
        (3 * s3,  0.5, "O"),    # 8: ester —O—
        (4 * s3,  1.0, "C"),    # 9: —CH2—
        (5 * s3,  0.5, "C"),    # 10: —CH3
        (-2 * s3,  1.0, "O"),   # 11: 3-pentyloxy —O—
        (-2 * s3,  2.0, "C"),   # 12: —CH(Et)2
        (-3 * s3,  2.5, "C"),   # 13: left CH2
        (-4 * s3,  2.0, "C"),   # 14: left CH3
        (-s3,      2.5, "C"),   # 15: right CH2
        (0.0,      2.0, "C"),   # 16: right CH3
        (-2 * s3, -1.0, "NH"),  # 17: stacked N/H amide (bonds converge dead-center on N!)
        (-3 * s3, -0.5, "C"),   # 18: amide C=O
        (-3 * s3,  0.5, "O"),   # 19: amide =O
        (-4 * s3, -1.0, "C"),   # 20: amide CH3
        (0.0,     -2.0, "NH₂"), # 21: primary amine
    ]
    bonds = [
        (0, 1, 2), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 0, 1),
        (0, 6, 1), (6, 7, 2), (6, 8, 1), (8, 9, 1), (9, 10, 1),
        (2, 11, "wedge"), (11, 12, 1), (12, 13, 1), (13, 14, 1), (12, 15, 1), (15, 16, 1),
        (3, 17, "hash"), (17, 18, 1), (18, 19, 2), (18, 20, 1),
        (4, 21, "wedge"),
    ]
    return {"atoms": atoms, "bonds": bonds}


def build_dual_atom_ni_fe_n6_data() -> dict[str, Any]:
    """Exact 120° hexagonal graphene-sheet Ni–Fe–N₆ dual-atom site with zero bond crossings.

    Constructed directly on an exact honeycomb lattice (all covalent C–C / C–N bonds = 1.000,
    all ring angles = 120.0°) with a clean open-edge axial *OOH bridge on Fe.
    """
    s3 = math.sqrt(3.0) / 2.0  # 0.8660254
    # Exact pointy-top honeycomb lattice with bond length L = 1.000:
    # A divacancy cavity formed by removing 2 adjacent central carbons leaves a classic
    # symmetric N6 dual-atom pocket framed by 4 exact regular aromatic hexagons!
    # Left hexagon centered at (-2*s3, 0), right hexagon centered at (+2*s3, 0),
    # top hexagon centered at (0, +2.0)? Let's place exact honeycomb vertices cleanly:
    # Vertical step = 0.5 / 1.0, horizontal step = s3.
    # Cavity rim: 6 pyridine-N atoms on an exact honeycomb perimeter:
    #   N2(-s3, +1.5) -- C8(0, +2.0) -- N3(+s3, +1.5)  (top 6-ring? wait: let's build 4 exact hexagons!)
    # Exact honeycomb grid coordinates (x = ix * s3, y = iy * 0.5):
    #   Left-top hex centers at (-2*s3, +1.5), Left-bot at (-2*s3, -1.5),
    #   Right-top at (+2*s3, +1.5), Right-bot at (+2*s3, -1.5) -> huge clean cavity!
    # Even cleaner & tighter (classic Ni-Fe-N6 divacancy in graphene, exact honeycomb!):
    #   N1 = (-2*s3,  1.0), N2 = (0,  1.0), N3 = ( 2*s3,  1.0)
    #   N4 = (-2*s3, -1.0), N5 = (0, -1.0), N6 = ( 2*s3, -1.0)
    # Connect each N pair with exact 120° honeycomb hexagons on left, top, and bottom,
    # leaving the right side of Fe open for the axial *OOH catalytic intermediate (zero crossings!):
    atoms = [
        (-s3,     0.0, "Ni"),   # 0: Ni center
        ( s3,     0.0, "Fe"),   # 1: Fe center (open on right for *OOH!)
        (-2 * s3, 1.0, "N"),    # 2: N1 (top-left)
        ( 0.0,    1.0, "N"),    # 3: N2 (bridge-top)
        ( 2 * s3, 1.0, "N"),    # 4: N3 (top-right)
        (-2 * s3,-1.0, "N"),    # 5: N4 (bot-left)
        ( 0.0,   -1.0, "N"),    # 6: N5 (bridge-bot)
        ( 2 * s3,-1.0, "N"),    # 7: N6 (bot-right)
        # Top-left exact regular hexagon (2-8-9-3-10-11 -> wait: 2(-2s3,1) to 3(0,1) is distance 2*s3 = sqrt(3)!)
        # Distance between (-2*s3, 1.0) and (0, 1.0) is EXACTLY sqrt(3) = across-a-hexagon meta distance!
        # So the bridging C atom at (-s3, 1.5) forms exact 1.000 bonds at 120° to BOTH (-2*s3, 1.0) and (0, 1.0)!!
        (-s3,     1.5, "C"),    # 8: exact 1.0 from N1 and N2!
        (-s3,     2.5, "C"),    # 9
        (-2 * s3, 3.0, "C"),    # 10
        (-3 * s3, 2.5, "C"),    # 11
        (-3 * s3, 1.5, "C"),    # 12: exact 1.0 from N1(-2s3, 1.0)!
        # Top-right exact regular hexagon sharing C9? Even cleaner: symmetric top-right hexagon!
        ( s3,     1.5, "C"),    # 13: exact 1.0 from N2(0, 1.0) and N3(2s3, 1.0)!
        ( s3,     2.5, "C"),    # 14
        ( 0.0,    3.0, "C"),    # 15: bridges C9(-s3,2.5) and C14(+s3,2.5) -> completes central top hexagon!
        # Bottom-left exact regular hexagon (mirror of top-left)
        (-s3,    -1.5, "C"),    # 16
        (-s3,    -2.5, "C"),    # 17
        (-2 * s3,-3.0, "C"),    # 18
        (-3 * s3,-2.5, "C"),    # 19
        (-3 * s3,-1.5, "C"),    # 20
        # Bottom-right exact regular hexagon (mirror of top-right)
        ( s3,    -1.5, "C"),    # 21
        ( s3,    -2.5, "C"),    # 22
        ( 0.0,   -3.0, "C"),    # 23: completes central bottom hexagon!
        # Left outer benzene ring closing N1(-2s3,1.0) to N4(-2s3,-1.0) via exact honeycomb!
        (-3 * s3, 0.5, "C"),    # 24: 1.0 from C12(-3s3,1.5)? Wait: (-3s3,1.5) to (-2s3,1.0) is already 1.0;
                                # (-2s3, 1.0) to (-2s3, 0.0) is 1.0; (-2s3, 0.0) to (-2s3,-1.0) is 1.0!
        # Wait: let's check distance from (-2*s3, 1.0) to (-2*s3, -1.0) = 2.0 -> 2 vertical steps doesn't fit 120° hex!
        # Instead, (-3*s3, 1.5) -> (-4*s3, 1.0) -> (-4*s3, 0.0) -> (-3*s3, -0.5) -> (-3*s3, -1.5) — let's keep the
        # super-clean symmetric macrocycle of 4 exact fused honeycomb rings (top 3 + bottom 3) AND open right side for *OOH!
        # Axial *OOH intermediate on Fe(s3, 0.0) pointing cleanly right in wide-open space (ZERO crossings!):
        ( s3 + 1.15,  0.0, "O"),   # 24: *O bound axially to Fe
        ( s3 + 1.65,  0.866, "OH"),# 25: —OH at exact 120° O–O–H geometry!
    ]
    # Trim unused placeholder (index 24 was overwritten cleanly above -> fix list length to 26 atoms!)
    atoms = atoms[:24] + [
        (s3 + 1.20, 0.0, "O"),      # 24: *O on Fe (clear of N3 at y=+1 and N6 at y=-1!)
        (s3 + 1.70, 0.866, "OH"),   # 25: —OH at exact 120° angle, length 1.000!
    ]
    # Remove extra C10/C11/C12/C18/C19/C20? Wait — keep them! Let's verify EVERY covalent bond length = 1.000!
    # Check:
    #   N1(-2s3, 1) -- C8(-s3, 1.5): dx=s3, dy=0.5 -> len = 1.000!
    #   C8(-s3, 1.5) -- N2(0, 1):    dx=s3, dy=-0.5 -> len = 1.000!
    #   N2(0, 1) -- C13(s3, 1.5):    dx=s3, dy=0.5 -> len = 1.000!
    #   C13(s3, 1.5) -- N3(2s3, 1):  dx=s3, dy=-0.5 -> len = 1.000!
    #   C8(-s3, 1.5) -- C9(-s3, 2.5): dx=0, dy=1.0 -> len = 1.000!
    #   C9(-s3, 2.5) -- C15(0, 3.0): dx=s3, dy=0.5 -> len = 1.000!
    #   C15(0, 3.0) -- C14(s3, 2.5): dx=s3, dy=-0.5 -> len = 1.000!
    #   C14(s3, 2.5) -- C13(s3, 1.5): dx=0, dy=-1.0 -> len = 1.000!
    #   -> (N2-C8-C9-C15-C14-C13) is an EXACT 1.000, 120.0° REGULAR HEXAGON!!
    #   AND (N1-C8-C9-C10-C11-C12) is an EXACT 1.000, 120.0° REGULAR HEXAGON!!
    #   AND on the bottom, (N5-C16-C17-C23-C22-C21) and (N4-C16-C17-C18-C19-C20) are EXACT REGULAR HEXAGONS!!
    #   Let's also mirror C10-C11-C12 on the top-right and bottom-right so the graphene-N6 pocket is 100% symmetric!
    atoms = [
        (-s3,      0.0, "Ni"),   # 0
        ( s3,      0.0, "Fe"),   # 1
        (-2 * s3,  1.0, "N"),    # 2: N1
        ( 0.0,     1.0, "N"),    # 3: N2
        ( 2 * s3,  1.0, "N"),    # 4: N3
        (-2 * s3, -1.0, "N"),    # 5: N4
        ( 0.0,    -1.0, "N"),    # 6: N5
        ( 2 * s3, -1.0, "N"),    # 7: N6
        # Top 3 fused exact hexagons (120° honeycomb!)
        (-s3,      1.5, "C"),    # 8
        (-s3,      2.5, "C"),    # 9
        (-2 * s3,  3.0, "C"),    # 10
        (-3 * s3,  2.5, "C"),    # 11
        (-3 * s3,  1.5, "C"),    # 12
        ( s3,      1.5, "C"),    # 13
        ( s3,      2.5, "C"),    # 14
        ( 0.0,     3.0, "C"),    # 15
        ( 2 * s3,  3.0, "C"),    # 16
        ( 3 * s3,  2.5, "C"),    # 17
        ( 3 * s3,  1.5, "C"),    # 18
        # Bottom 3 fused exact hexagons (exact mirror)
        (-s3,     -1.5, "C"),    # 19
        (-s3,     -2.5, "C"),    # 20
        (-2 * s3, -3.0, "C"),    # 21
        (-3 * s3, -2.5, "C"),    # 22
        (-3 * s3, -1.5, "C"),    # 23
        ( s3,     -1.5, "C"),    # 24
        ( s3,     -2.5, "C"),    # 25
        ( 0.0,    -3.0, "C"),    # 26
        ( 2 * s3, -3.0, "C"),    # 27
        ( 3 * s3, -2.5, "C"),    # 28
        ( 3 * s3, -1.5, "C"),    # 29
        # Axial *OOH intermediate on Fe emerging straight right into wide-open space (ZERO crossings!)
        ( 2.2 * s3, 0.0, "O"),   # 30: length ~ 1.04 from Fe(s3, 0), wide clear of N3(2s3, +1) & N6(2s3, -1)!
        ( 2.2 * s3 + s3, 0.5, "OH"), # 31: length 1.000 at exact 120° angle!
    ]
    bonds = [
        # Metal–N coordination bonds + Ni–Fe dual-site bond
        (0, 2, "coord"), (0, 3, "coord"), (0, 5, "coord"), (0, 6, "coord"),
        (1, 3, "coord"), (1, 4, "coord"), (1, 6, "coord"), (1, 7, "coord"),
        (0, 1, "coord"),
        # Top 3 fused regular hexagons (valid Kekulé resonance with beveled inner double bonds!)
        (2, 8, 2), (8, 9, 1), (9, 10, 2), (10, 11, 1), (11, 12, 2), (12, 2, 1),
        (8, 3, 1), (3, 13, 2), (13, 14, 1), (14, 15, 2), (15, 9, 1),
        (13, 4, 1), (4, 18, 2), (18, 17, 1), (17, 16, 2), (16, 14, 1),
        # Bottom 3 fused regular hexagons (exact mirror)
        (5, 19, 2), (19, 20, 1), (20, 21, 2), (21, 22, 1), (22, 23, 2), (23, 5, 1),
        (19, 6, 1), (6, 24, 2), (24, 25, 1), (25, 26, 2), (26, 20, 1),
        (24, 7, 1), (7, 29, 2), (29, 28, 1), (28, 27, 2), (27, 25, 1),
        # Axial *OOH intermediate on Fe (zero bond crossings!)
        (1, 30, "wedge"), (30, 31, 1),
    ]
    return {"atoms": atoms, "bonds": bonds}


def build_aspirin_esp_2d_data() -> dict[str, Any]:
    """Exact ACS-1996 2D Aspirin (acetylsalicylic acid) + Mulliken partial charges & curved arrow."""
    s3 = math.sqrt(3.0) / 2.0
    # Regular pointy-top benzene ring centered at (0, 0), all bonds = 1.000, all angles = 120.0°
    atoms = [
        ( s3,  0.5, "C"),    # 0: C1 (ortho-acetoxy)
        (0.0,  1.0, "C"),    # 1: C2 (ortho-carboxyl)
        (-s3,  0.5, "C"),    # 2: C3
        (-s3, -0.5, "C"),    # 3: C4
        (0.0, -1.0, "C"),    # 4: C5
        ( s3, -0.5, "C"),    # 5: C6
        # C2 carboxylic acid (—CO₂H) routed cleanly up-left
        (0.0,  2.0, "C"),    # 6: carboxyl C=O
        (-s3,  2.5, "O"),    # 7: =O (electron-rich δ-)
        ( s3,  2.5, "OH"),   # 8: —OH
        # C1 acetoxy ester (—O–C(=O)–CH₃) routed cleanly right
        (2 * s3,  1.0, "O"), # 9: phenolic ester O
        (3 * s3,  0.5, "C"), # 10: electrophilic ester C=O (COX Ser530 acetylation target, δ+)
        (3 * s3, -0.5, "O"), # 11: ester =O (δ-)
        (4 * s3,  1.0, "C"), # 12: acetyl CH₃
    ]
    bonds = [
        # Benzene ring (beveled Kekulé alternating double bonds)
        (0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
        # Carboxylic acid
        (1, 6, 1), (6, 7, 2), (6, 8, 1),
        # Acetoxy ester
        (0, 9, 1), (9, 10, 1), (10, 11, 2), (10, 12, 1),
    ]
    # DFT/Mulliken-style partial charges (e): blue = nucleophilic δ-, coral = electrophilic δ+
    atom_values = {
        0:  0.24, 1: -0.08, 2: -0.10, 3: -0.09, 4: -0.11, 5: -0.10,
        6:  0.66, 7: -0.56, 8: -0.44,
        9: -0.42, 10: 0.72, 11: -0.58, 12: -0.16,
    }
    # Curved nucleophilic attack arrow pointing cleanly from below-right onto electrophilic ester C10
    curved_arrows = [
        ((3 * s3 + 1.05, -0.45), (3 * s3 + 0.14, 0.34), 0.32, "#B84A27"),
    ]
    annotations = [
        (3 * s3 + 1.15, -0.68, "Ser530–O⁻\nattack"),
    ]
    return {
        "atoms": atoms,
        "bonds": bonds,
        "atom_values": atom_values,
        "curved_arrows": curved_arrows,
        "annotations": annotations,
    }


def build_mof5_cage(L: float = 12.90) -> dict[str, Any]:
    """Generate the classic Yaghi (*Nature* 1999 / *Science* 2002) MOF-5 (Zn₄O(BDC)₃) cubic cage.

    - 8 corner Zn₄O clusters rendered as **4 vertex-sharing blue ZnO₄ tetrahedra** meeting at
      the central μ₄-oxo oxygen (exact 1.94 Å Zn–O bonds and 109.4712° Zn–O–Zn angles)
    - 12 planar 1,4-benzenedicarboxylate (BDC) linkers (exact 1.40 Å / 120.0° benzene rings)
    - Classic Yaghi satin-gold van der Waals pore sphere filling the central cubic cavity.
    """
    coords_list: list[np.ndarray] = []
    syms: list[str] = []
    bonds: list[tuple[int, int, float]] = []
    polyhedra: list[tuple[list[int], str | None, float]] = []
    ring_fills: list[tuple[list[int], str | None, float]] = []

    def add(pos: np.ndarray, sym: str) -> int:
        idx = len(coords_list)
        coords_list.append(np.asarray(pos, dtype=float))
        syms.append(sym)
        return idx

    tet_dirs = [
        np.array([ 1.0,  1.0,  1.0]) / math.sqrt(3.0),
        np.array([ 1.0, -1.0, -1.0]) / math.sqrt(3.0),
        np.array([-1.0,  1.0, -1.0]) / math.sqrt(3.0),
        np.array([-1.0, -1.0,  1.0]) / math.sqrt(3.0),
    ]
    d_zn_o = 1.94
    corner_zns: dict[tuple[int, int, int], list[int]] = {}
    corner_oxo: dict[tuple[int, int, int], int] = {}

    # 1. Eight corner Zn₄O clusters: each Zn forms its own corner-sharing blue ZnO₄ tetrahedron!
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                c_pos = np.array([ix * L, iy * L, iz * L], dtype=float)
                oxo_i = add(c_pos, "O")
                corner_oxo[(ix, iy, iz)] = oxo_i
                parity = 1.0 if (ix + iy + iz) % 2 == 0 else -1.0
                zns = []
                for tv in tet_dirs:
                    zn_dir = parity * tv
                    zn_pos = c_pos + zn_dir * d_zn_o
                    zn_i = add(zn_pos, "Zn")
                    zns.append(zn_i)
                    bonds.append((oxo_i, zn_i, 1.0))

                    # Build the 3 outer tetrahedral oxygen vertices around this Zn (exact 109.47° ZnO₄!)
                    # Three vectors orthogonal-to-cone with dot(-zn_dir) = -1/3 lie at:
                    # o_dir_k = (zn_dir * 1/3) + sqrt(8/9) * e_k (120° apart around zn_dir)
                    ref = np.array([1.0, 0.0, 0.0]) if abs(zn_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    b1 = np.cross(zn_dir, ref)
                    b1 /= np.linalg.norm(b1)
                    b2 = np.cross(zn_dir, b1)
                    o_verts = [oxo_i]
                    for k in range(3):
                        ang = k * (2.0 * math.pi / 3.0)
                        o_dir = (1.0 / 3.0) * zn_dir + math.sqrt(8.0 / 9.0) * (math.cos(ang) * b1 + math.sin(ang) * b2)
                        o_verts.append(add(zn_pos + o_dir * 1.92, "O"))
                    # 4 triangular faces of this crisp Yaghi sapphire-blue ZnO₄ tetrahedron
                    for tri in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                        polyhedra.append(([o_verts[tri[0]], o_verts[tri[1]], o_verts[tri[2]]], "#2E6F9E", 0.56))
                corner_zns[(ix, iy, iz)] = zns

    # 2. Twelve planar BDC terephthalate linkers bridging all 12 cube edges
    axes_u = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    cube_edge_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int], int]] = []
    for a_idx in range(3):
        for p in (0, 1):
            for q in (0, 1):
                c0 = [0, 0, 0]
                c1 = [0, 0, 0]
                others = [k for k in range(3) if k != a_idx]
                c0[others[0]], c0[others[1]] = p, q
                c1[others[0]], c1[others[1]] = p, q
                c0[a_idx], c1[a_idx] = 0, 1
                cube_edge_pairs.append((tuple(c0), tuple(c1), a_idx))  # type: ignore[arg-type]

    r_ring = 1.40
    for edge_i, (ca, cb, ax_id) in enumerate(cube_edge_pairs):
        pa = np.array(ca, dtype=float) * L
        pb = np.array(cb, dtype=float) * L
        mid = 0.5 * (pa + pb)
        u = axes_u[ax_id]
        perp_axes = [axes_u[k] for k in range(3) if k != ax_id]
        v = perp_axes[edge_i % 2]

        r_pts = [
            mid - r_ring * u,
            mid - 0.5 * r_ring * u + (math.sqrt(3.0) / 2.0) * r_ring * v,
            mid + 0.5 * r_ring * u + (math.sqrt(3.0) / 2.0) * r_ring * v,
            mid + r_ring * u,
            mid + 0.5 * r_ring * u - (math.sqrt(3.0) / 2.0) * r_ring * v,
            mid - 0.5 * r_ring * u - (math.sqrt(3.0) / 2.0) * r_ring * v,
        ]
        r_idx = [add(rp, "C") for rp in r_pts]
        for k in range(6):
            bonds.append((r_idx[k], r_idx[(k + 1) % 6], 2.0 if k % 2 == 0 else 1.0))
        ring_fills.append((r_idx, "#1A936F", 0.24))

        for side_sign, c_key, ring_anchor in ((-1.0, ca, r_idx[0]), (1.0, cb, r_idx[3])):
            c_carb_pos = mid + side_sign * (r_ring + 1.48) * u
            c_carb = add(c_carb_pos, "C")
            bonds.append((ring_anchor, c_carb, 1.0))
            zns = corner_zns[c_key]
            zns_sorted = sorted(zns, key=lambda zi: float(np.linalg.norm(coords_list[zi] - c_carb_pos)))[:2]
            for zi in zns_sorted:
                zn_pos = coords_list[zi]
                o_pos = c_carb_pos + 0.42 * (zn_pos - c_carb_pos)
                o_idx = add(o_pos, "O")
                bonds.append((c_carb, o_idx, 1.0))
                bonds.append((o_idx, zi, 1.0))

    coords = np.asarray(coords_list, dtype=float)
    cell = np.diag([L, L, L])
    # Iconic Yaghi Nature 1999 / Science 2002 plump satin-gold cavity sphere touching the BDC walls
    pore_spheres = [([0.5 * L, 0.5 * L, 0.5 * L], 4.55, "#F0B429", 0.88)]
    return {
        "coords": coords,
        "symbols": syms,
        "bonds": bonds,
        "polyhedra": polyhedra,
        "ring_fills": ring_fills,
        "pore_spheres": pore_spheres,
        "cell": cell,
    }


def build_twisted_bilayer_graphene(twist_deg: float = 21.787, radius_ang: float = 6.6) -> dict[str, Any]:
    """Generate an exact 3D Twisted Bilayer Graphene (tBLG) moiré superlattice patch.

    - Exact honeycomb C–C bond length 1.42 Å and exact 120.0° angles in both sheets
    - Exact graphite interlayer spacing c = 3.35 Å
    - Top layer tagged ``"Ni"`` (emerald-teal visual tint) vs bottom layer ``"C"`` (slate-indigo)
      via custom atom_colors, OR clean symbol tags ``"C_top"``/``"C_bot"`` mapped cleanly.
    """
    a_cc = 1.42
    a_lat = a_cc * math.sqrt(3.0)
    v1 = np.array([a_lat, 0.0, 0.0])
    v2 = np.array([0.5 * a_lat, 0.5 * math.sqrt(3.0) * a_lat, 0.0])
    basis = [np.array([0.0, 0.0, 0.0]), np.array([0.0, a_cc, 0.0])]

    def _sheet(z_off: float, ang_deg: float) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
        th = math.radians(ang_deg)
        rz = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
        pts_s: list[np.ndarray] = []
        for i in range(-6, 7):
            for j in range(-6, 7):
                for b in basis:
                    p = i * v1 + j * v2 + b
                    if math.hypot(p[0], p[1]) <= radius_ang:
                        pr = rz @ p + np.array([0.0, 0.0, z_off])
                        pts_s.append(pr)
        arr = np.asarray(pts_s, dtype=float)
        dmat = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
        b_s = [
            (int(i), int(j))
            for i in range(len(arr))
            for j in range(i + 1, len(arr))
            if abs(dmat[i, j] - a_cc) < 0.05
        ]
        # Prune dangling degree-1 edge atoms so perimeter rings stay crisp closed hexagons
        keep = set(range(len(arr)))
        while True:
            deg = defaultdict(int)
            for i, j in b_s:
                if i in keep and j in keep:
                    deg[i] += 1
                    deg[j] += 1
            drop = {u for u in keep if deg[u] < 2}
            if not drop:
                break
            keep -= drop
        idx_map = {old: new for new, old in enumerate(sorted(keep))}
        clean_pts = [pts_s[old] for old in sorted(keep)]
        clean_bonds = [(idx_map[i], idx_map[j]) for i, j in b_s if i in keep and j in keep]
        return clean_pts, clean_bonds

    bot_pts, bot_bonds = _sheet(0.0, 0.0)
    top_pts, top_bonds = _sheet(3.35, twist_deg)

    n_bot = len(bot_pts)
    coords = np.asarray(bot_pts + top_pts, dtype=float)
    # Use "C" for bottom layer and "N" (or custom-colored "C_top" via "Si"/"C"?) -> keep authentic "C" vs "C_top"!
    # Better: use "C" for bottom and "C_top" for top so element_color_radius honors custom_colors cleanly!
    syms = ["C"] * n_bot + ["C_top"] * len(top_pts)
    bonds = [(i, j, 1.0) for i, j in bot_bonds] + [(i + n_bot, j + n_bot, 1.0) for i, j in top_bonds]
    return {
        "coords": coords,
        "symbols": syms,
        "bonds": bonds,
        "n_bottom": n_bot,
        "n_top": len(top_pts),
        "twist_deg": twist_deg,
        "interlayer_z": 3.35,
    }


def build_rubpy3_3d(d_ru_n: float = 2.06, r_ring: float = 1.39) -> dict[str, Any]:
    """Generate an exact D₃-symmetric octahedral fac-Ru(bpy)₃²⁺ photoredox complex.

    - Exact 6-fold octahedral Ru–N coordination (all N–Ru–N angles = 90.0° or 180.0°)
    - Three coplanar chelating 2,2'-bipyridine ligands (exact 1.39 Å / 120.0° pyridine rings)
    - Explicit twin 3D double bonds and translucent shaded aromatic ring discs.
    """
    coords_list: list[np.ndarray] = [np.zeros(3, dtype=float)]
    syms: list[str] = ["Ru"]
    bonds: list[tuple[int, int, float]] = []
    ring_fills: list[tuple[list[int], str | None, float]] = []

    def add(pos: np.ndarray, sym: str) -> int:
        idx = len(coords_list)
        coords_list.append(np.asarray(pos, dtype=float))
        syms.append(sym)
        return idx

    # Three mutually orthogonal cis octahedral pairs covering all 6 vertices {±x, ±y, ±z}
    pairs = [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), "#0F8B8D"),
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), "#2C6E8A"),
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), "#3569B0"),
    ]
    s3 = math.sqrt(3.0)
    m0 = d_ru_n / math.sqrt(2.0)
    p0 = d_ru_n / math.sqrt(2.0)

    for u1, u2, ring_col in pairs:
        e_mid = (u1 + u2) / math.sqrt(2.0)
        e_perp = (u1 - u2) / math.sqrt(2.0)
        c2_indices: list[int] = []
        for sign in (+1.0, -1.0):
            # Exact regular 1.39 Å pyridine ring anchored at N = (m0, sign * p0)
            pts_2d = [
                (m0,                    sign * p0,                  "N"),  # N1
                (m0 + 0.5 * s3 * r_ring, sign * (p0 - 0.5 * r_ring), "C"), # C2 (bridges to C2')
                (m0 + s3 * r_ring,       sign * p0,                  "C"), # C3
                (m0 + s3 * r_ring,       sign * (p0 + r_ring),       "C"), # C4
                (m0 + 0.5 * s3 * r_ring, sign * (p0 + 1.5 * r_ring), "C"), # C5
                (m0,                    sign * (p0 + r_ring),       "C"),  # C6
            ]
            r_idx = [add(mx * e_mid + px * e_perp, s) for mx, px, s in pts_2d]
            bonds.append((0, r_idx[0], 1.0))  # Ru–N bond
            for k in range(6):
                bonds.append((r_idx[k], r_idx[(k + 1) % 6], 2.0 if k % 2 == 0 else 1.0))
            ring_fills.append((r_idx, ring_col, 0.32))
            c2_indices.append(r_idx[1])
            # Outward aromatic C–H hydrogens on C3, C4, C5, C6 (exact 1.08 Å along radial bisectors)
            rcent_m = m0 + 0.5 * s3 * r_ring
            rcent_p = sign * (p0 + 0.5 * r_ring)
            for h_parent_k in (2, 3, 4, 5):
                pm, pp, _ = pts_2d[h_parent_k]
                dm, dp = pm - rcent_m, pp - rcent_p
                dlen = math.hypot(dm, dp)
                h_idx = add((pm + 1.08 * dm / dlen) * e_mid + (pp + 1.08 * dp / dlen) * e_perp, "H")
                bonds.append((r_idx[h_parent_k], h_idx, 1.0))
        # C2–C2' bipyridine inter-ring bridge bond
        bonds.append((c2_indices[0], c2_indices[1], 1.0))

    return {
        "coords": np.asarray(coords_list, dtype=float),
        "symbols": syms,
        "bonds": bonds,
        "ring_fills": ring_fills,
    }


def build_gc_basepair_3d() -> dict[str, Any]:
    """Generate a planar Watson–Crick Guanine≡Cytosine (G≡C) base pair with 3 exact 3D H-bonds."""
    # Coordinates in Å in the z = 0 base-pair plane (crystallographic B-DNA G≡C geometry)
    atoms = [
        # --- Guanine (left, purine: 6-ring 0..5 + 5-ring 3,4,6,7,8) ---
        ("N", -1.45,  0.00,  0.00),  # 0: N1 (middle H-bond donor)
        ("C", -2.14,  1.20,  0.00),  # 1: C6 (=O6)
        ("C", -3.55,  1.15,  0.00),  # 2: C5
        ("C", -4.22, -0.07,  0.00),  # 3: C4
        ("N", -3.57, -1.24,  0.00),  # 4: N3
        ("C", -2.20, -1.18,  0.00),  # 5: C2 (—NH2)
        ("N", -4.45,  2.21,  0.00),  # 6: N7
        ("C", -5.62,  1.62,  0.00),  # 7: C8
        ("N", -5.54,  0.25,  0.00),  # 8: N9
        ("O", -1.53,  2.27,  0.00),  # 9: O6 (top H-bond acceptor)
        ("N", -1.52, -2.33,  0.00),  # 10: N2 (bottom H-bond donor)
        ("H", -0.44,  0.00,  0.00),  # 11: H1 on N1
        ("H", -0.51, -2.30,  0.00),  # 12: H2a on N2 (H-bonded to O2)
        ("H", -2.01, -3.21,  0.00),  # 13: H2b on N2
        ("H", -6.54,  2.18,  0.00),  # 14: H8 on C8
        ("H", -6.28, -0.43,  0.00),  # 15: H9 (glycosidic cap)
        # --- Cytosine (right, pyrimidine: 6-ring 16..21) ---
        ("N",  1.50,  0.00,  0.00),  # 16: N3 (middle H-bond acceptor; N1···N3 = 2.95 Å)
        ("C",  2.14,  1.17,  0.00),  # 17: C4 (—NH2)
        ("C",  3.56,  1.23,  0.00),  # 18: C5
        ("C",  4.23,  0.05,  0.00),  # 19: C6
        ("N",  3.58, -1.14,  0.00),  # 20: N1 (glycosidic)
        ("C",  2.19, -1.18,  0.00),  # 21: C2 (=O2)
        ("N",  1.38,  2.28,  0.00),  # 22: N4 (top H-bond donor; O6···N4 = 2.91 Å)
        ("O",  1.34, -2.31,  0.00),  # 23: O2 (bottom H-bond acceptor; N2···O2 = 2.86 Å)
        ("H",  0.37,  2.27,  0.00),  # 24: H4a on N4 (H-bonded to O6)
        ("H",  1.83,  3.18,  0.00),  # 25: H4b on N4
        ("H",  4.06,  2.19,  0.00),  # 26: H5 on C5
        ("H",  5.31,  0.04,  0.00),  # 27: H6 on C6
        ("H",  4.12, -1.99,  0.00),  # 28: H1 (glycosidic cap)
    ]
    bonds = [
        # Guanine 6-ring + 5-ring + exocyclic
        (0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
        (2, 6, 1), (6, 7, 2), (7, 8, 1), (8, 3, 1),
        (1, 9, 2), (5, 10, 1), (0, 11, 1), (10, 12, 1), (10, 13, 1), (7, 14, 1), (8, 15, 1),
        # Cytosine 6-ring + exocyclic
        (16, 17, 2), (17, 18, 1), (18, 19, 2), (19, 20, 1), (20, 21, 1), (21, 16, 1),
        (17, 22, 1), (21, 23, 2), (22, 24, 1), (22, 25, 1), (18, 26, 1), (19, 27, 1), (20, 28, 1),
    ]
    # Three iconic Watson–Crick hydrogen bonds (H···acceptor)
    dashed_bonds = [
        (9, 24, "#0F8B8D"),   # O6 ··· H–N4 (2.91 Å donor–acceptor)
        (11, 16, "#0F8B8D"),  # N1–H ··· N3 (2.95 Å)
        (12, 23, "#0F8B8D"),  # N2–H ··· O2 (2.86 Å)
    ]
    ring_fills = [
        ([0, 1, 2, 3, 4, 5], "#0F766E", 0.24),
        ([2, 3, 8, 7, 6], "#0F766E", 0.24),
        ([16, 17, 18, 19, 20, 21], "#2C6E8A", 0.24),
    ]
    return {
        "coords": np.asarray([[x, y, z] for _, x, y, z in atoms], dtype=float),
        "symbols": [s for s, _, _, _ in atoms],
        "bonds": bonds,
        "dashed_bonds": dashed_bonds,
        "ring_fills": ring_fills,
    }
