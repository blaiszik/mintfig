"""Forms for matrices, images, embeddings and landscapes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm, to_rgb
from matplotlib.patches import Rectangle

from . import stats as st
from .engine import Form, Frame
from .forms_stats import _lower, series_key
from .looks import AXIS, INK, MUTED, lightness, mix, readable
from .marks import HALO, color_bar, hairline, point_labels, stroke, unit_label
from .registry import Fields, as_array, fail, form, load_array, num

_ORIENT = {"x_label": "x-axis title", "y_label": "y-axis title"}


# --------------------------------------------------------------------------- #
# embedding
# --------------------------------------------------------------------------- #


@form(
    "embedding",
    "Which groups exist in high-dimensional data? (UMAP, t-SNE or PCA maps with labels on the clusters)",
    {
        "x": "first coordinate or its column", "y": "second coordinate or its column",
        "group": "cluster names or their column", "color": "numbers (or their column) mapped to colour instead of clusters",
        "color_label": "colour bar title", "method": "printed on the corner arrows: UMAP (default), t-SNE, PC",
        "labels": "false hides the cluster names", "point": "dot diameter in points",
    },
    aliases=("umap", "tsne"),
)  # fmt: skip
def embedding(f: Fields) -> Form:
    x = f.column("x", ("umap1", "umap_1", "tsne1", "tsne_1", "pc1", "dim1", "x"))
    y = f.column("y", ("umap2", "umap_2", "tsne2", "tsne_2", "pc2", "dim2", "y"))
    assert x is not None and y is not None
    if x.size != y.size:
        raise fail(f"embedding: x has {x.size} values and y has {y.size}.", "Give one y per x.")
    col = f.column("color", need=False) if f.get("color") is not None else None
    grp = f.column("group", ("cluster", "celltype", "cell_type", "label", "leiden", "louvain", "class"), need=False, numeric=False) if col is None else None
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    names = sorted(set(grp[ok]), key=lambda k: -int((grp == k).sum())) if grp is not None else []
    dx, dy = float(np.ptp(x[ok])) or 1.0, float(np.ptp(y[ok])) or 1.0
    method = f.text("method") or _method(f)

    def draw(fr: Frame) -> None:
        ax = fr.axes(bare=True)
        ax.set_xlim(x[ok].min() - 0.05 * dx, x[ok].max() + 0.05 * dx)
        ax.set_ylim(y[ok].min() - 0.05 * dy, y[ok].max() + 0.05 * dy)
        w_mm = fr.cell.w
        dot = float(f.get("point", np.clip(w_mm * 72 / 25.4 / math.sqrt(n) * 0.40, 0.8, 4.0)))
        order = np.random.default_rng(1).permutation(np.nonzero(ok)[0])
        shared = {"linewidths": 0, "rasterized": n > 3000}
        if col is not None:
            order = np.argsort(np.where(ok, col, -np.inf))[-n:]
            ax.scatter(x[order], y[order], s=(dot + 0.75) ** 2, color=mix(fr.look.faint, "#5C6671", 0.45), zorder=1, **shared)
            pts = ax.scatter(x[order], y[order], s=dot**2, c=col[order], cmap=fr.look.field, vmin=np.nanpercentile(col, 1), vmax=np.nanpercentile(col, 99), zorder=2, **shared)
            color_bar(fr, pts, f.text("color_label") or f.text("title"), max_mm=16, right=1.0)
        elif grp is None:
            ax.scatter(x[order], y[order], s=dot**2, color=fr.plain, alpha=0.6, zorder=2, **shared)
        else:
            hue = {k: to_rgb(fr.color(k)) for k in names}
            rim = {k: to_rgb(mix(fr.color(k), "#12161B", 0.42)) for k in names}
            # A dark rim under all dots outlines each cloud without outlining every dot.
            ax.scatter(x[order], y[order], s=(dot + 0.75) ** 2, c=[rim[k] for k in grp[order]], zorder=1, **shared)
            ax.scatter(x[order], y[order], s=dot**2, c=[hue[k] for k in grp[order]], zorder=2, **shared)
            if f.flag("labels", True) and len(names) <= 24:
                _cluster_names(fr, ax, x, y, grp, names)

        def corner() -> list[Any]:
            w, h = fr.mm_size(ax)
            size, a = 6.0, {"arrowstyle": "-|>,head_width=0.10,head_length=0.18", "lw": 0.6, "color": AXIS, "shrinkA": 0, "shrinkB": 0}
            out = [
                ax.annotate("", (size / w, 0), (0, 0), xycoords="axes fraction", textcoords="axes fraction", arrowprops=a, annotation_clip=False),
                ax.annotate("", (0, size / h), (0, 0), xycoords="axes fraction", textcoords="axes fraction", arrowprops=a, annotation_clip=False),
                ax.text(0, -1.0 / h, f"{method}1", transform=ax.transAxes, fontsize=fr.sizes.small, va="top", ha="left", color=AXIS),
                ax.text(-1.0 / w, 0, f"{method}2", transform=ax.transAxes, fontsize=fr.sizes.small, va="bottom", ha="right", rotation=90, color=AXIS),
            ]
            return out

        fr.finish(corner)

    share = {k: 100 * float((grp[ok] == k).mean()) for k in names} if grp is not None else {}
    by = f"colored by {(f.text('color_label') or 'value')}" if col is not None else f"colored by {len(names)} clusters" if names else ""
    return Form(
        "embedding", draw, aspect=float(np.clip(dx / dy, 0.85, 1.3)), lock=float(np.clip(dx / dy, 0.8, 1.35)), anchor="center",
        title=f.text("title"), entities=names, align=False,
        legend=[f"{method} embedding of {n:,} points" + (f", {by}" if by else "")],
        facts=[f"{n:,} points"] + [f"{k}: {num(v)}% of points" for k, v in list(share.items())[:12]],
        quantities=[{"name": "share", "value": v, "unit": "%", "item": k} for k, v in share.items()]
        + ([{"name": "clusters", "value": float(len(names)), "aliases": ["populations", "groups", "states"]}] if names else []),
    )  # fmt: skip


def _method(f: Fields) -> str:
    got = (f.name_of("x", ("umap1", "umap_1", "tsne1", "tsne_1", "pc1")) or "").lower()
    return "t-SNE " if "tsne" in got else "PC" if got.startswith("pc") else "UMAP"


def _cluster_names(fr: Frame, ax: Any, x: np.ndarray, y: np.ndarray, grp: np.ndarray, names: Sequence[str]) -> None:
    """Names at each cluster's densest spot, nudged apart, in the cluster's own dark ink."""

    def put() -> list[Any]:
        w, h = fr.mm_size(ax)
        fs = fr.sizes.tick
        spots, sizes = [], []
        for k in names:
            sel = (grp == k) & np.isfinite(x) & np.isfinite(y)
            p = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([x[sel], y[sel]]))) * (w, h)
            bins, ex, ey = np.histogram2d(p[:, 0], p[:, 1], bins=[np.arange(-1, w + 3, 1.6), np.arange(-1, h + 3, 1.6)])
            pad = np.pad(bins, 1)
            soft = sum(pad[1 + a : pad.shape[0] - 1 + a, 1 + b : pad.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1))
            i, j = np.unravel_index(int(np.argmax(soft)), soft.shape)
            near = p[(np.abs(p[:, 0] - (ex[i] + 0.8)) < 2.4) & (np.abs(p[:, 1] - (ey[j] + 0.8)) < 2.4)]
            spots.append(near.mean(axis=0) if len(near) else p.mean(axis=0))
            sizes.append(fr.text_mm(k, fs, "bold"))
        at = np.array(spots)
        home = at.copy()
        for _ in range(120):
            moved = False
            for i in range(len(at)):
                for j in range(i + 1, len(at)):
                    ox = (sizes[i][0] + sizes[j][0]) / 2 + 0.8 - abs(at[i, 0] - at[j, 0])
                    oy = (sizes[i][1] + sizes[j][1]) / 2 + 0.3 - abs(at[i, 1] - at[j, 1])
                    if ox > 0 and oy > 0:
                        moved = True
                        k = 1 if oy < ox else 0
                        s = math.copysign(min(ox, oy) / 2 + 0.05, at[i, k] - at[j, k] or 1.0)
                        at[i, k] += s
                        at[j, k] -= s
            at += 0.02 * (home - at)
            if not moved:
                break
        half = np.array(sizes) / 2
        at = np.clip(at, half, np.array([w, h]) - half)
        out = [
            ax.text(p[0] / w, p[1] / h, k, transform=ax.transAxes, fontsize=fs, fontweight="bold", ha="center", va="center", zorder=9,
                    color=readable(mix(fr.color(k), "#12161B", 0.35), floor=7.0), path_effects=stroke(2.0)) for k, p in zip(names, at, strict=True)
        ]  # fmt: skip
        for t in out:
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]  # meant to sit on the data
        return out

    fr.finish(put)


# --------------------------------------------------------------------------- #
# volcano
# --------------------------------------------------------------------------- #


@form(
    "volcano",
    "Which features change, by how much, and how surely? (thresholds, counts, top names)",
    {
        "x": "log2 fold changes or their column", "p": "P or adjusted P values or their column", "names": "feature names or their column",
        "fold": "fold-change threshold on x (default 1)", "alpha": "significance threshold (default 0.05)",
        "top": "how many names to print (default 8), or a list of names", "p_label": "what p is (default adjusted P)", **_ORIENT,
        "up_label": "name of the right side", "down_label": "name of the left side", "italic": "false prints names upright",
    },
)  # fmt: skip
def volcano(f: Fields) -> Form:
    x = f.column("x", ("log2foldchange", "log2fc", "logfc", "lfc", "log2_fold_change", "effect", "diff"))
    p = f.column("p", ("padj", "adj_pval", "p_adj", "qvalue", "fdr", "pvalue", "p_value", "pval"))
    names = f.column("names", ("gene", "symbol", "feature", "protein", "name", "id"), need=False, numeric=False)
    assert x is not None and p is not None
    if x.size != p.size:
        raise fail(f"volcano: x has {x.size} values and p has {p.size}.", "Give one P value per fold change.")
    ok = np.isfinite(x) & np.isfinite(p)
    if ((p[ok] < 0) | (p[ok] > 1)).any():
        raise fail("volcano: p must lie between 0 and 1.", "Pass P values, not −log10 P.")
    tiny = float(p[ok & (p > 0)].min()) if (ok & (p > 0)).any() else 1e-300
    y = -np.log10(np.clip(p, tiny, 1))
    fold, alpha = float(f.get("fold", 1.0)), float(f.get("alpha", 0.05))
    cut = -math.log10(alpha)
    up, down = ok & (x >= fold) & (y >= cut), ok & (x <= -fold) & (y >= cut)
    top = f.get("top", 8)
    who: list[int] = []
    if names is not None:
        if isinstance(top, (list, tuple)):
            at = {str(k): i for i, k in enumerate(names)}
            who = [at[str(t)] for t in top if str(t) in at]
        else:
            score = np.where(up | down, np.abs(x) / np.nanmax(np.abs(x[ok])) + y / np.nanmax(y[ok]), -1)
            for side in (up, down):
                best = np.argsort(-np.where(side, score, -1))[: math.ceil(int(top) / 2)]
                who += [int(i) for i in best if side[i]]
    plab = f.text("p_label") or "adjusted P"

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        rest = ok & ~up & ~down
        ax.scatter(x[rest], y[rest], s=2.4, color=fr.look.faint, linewidths=0, zorder=2, rasterized=int(rest.sum()) > 3000)
        for side, c in ((down, fr.look.down), (up, fr.look.up)):
            ax.scatter(x[side], y[side], s=5.5, color=c, alpha=0.8, linewidths=0, zorder=3, rasterized=int(side.sum()) > 3000)
        if who:
            ax.scatter(x[who], y[who], s=9, c=[fr.look.up if up[i] else fr.look.down if down[i] else fr.look.neutral for i in who], edgecolors=INK, linewidths=0.5, zorder=4)
        lim = float(np.nanmax(np.abs(x[ok]))) * 1.08
        ax.set_xlim(-lim, lim)
        ax.set_ylim(0, float(y[ok].max()) * 1.10)
        for v in (-fold, fold):
            hairline(ax, x=v)
        hairline(ax, y=cut)
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 4, 5, 10], integer=lim > 2))
        lab = plab.replace("adjusted P", r"$\mathit{P}_{adj}$") if "adjusted P" in plab else plab.replace("P", r"$\mathit{P}$")
        fr.style_axes(ax, x=f.text("x_label") or "log$_2$ fold change", y=f.text("y_label") or f"−log$_{{10}}$ {lab}")

        def heads() -> list[Any]:
            _, h = fr.mm_size(ax)
            return [
                ax.text(0.0 if ha == "left" else 1.0, 1 + 0.6 / h, f"{label} {int(side.sum()):,}", transform=ax.transAxes, ha=ha, va="bottom", fontsize=fr.sizes.tick, color=readable(c))
                for side, c, ha, label in ((down, fr.look.down, "left", f.text("down_label") or "Down"), (up, fr.look.up, "right", f.text("up_label") or "Up"))
            ]

        fr.finish(heads)
        if who and names is not None:
            point_labels(fr, ax, [(float(x[i]), float(y[i]), str(names[i]), INK) for i in who], avoid=np.column_stack([x[up | down], y[up | down]]),
                         style="italic" if f.flag("italic", True) else "normal")  # fmt: skip

    n = int(ok.sum())
    hit = [f"{names[i]} ({'+' if x[i] > 0 else '−'}{abs(x[i]):.1f})" for i in who[:6]] if names is not None else []
    return Form(
        "volcano", draw, aspect=1.05, title=f.text("title"),
        legend=[f"Volcano plot of {n:,} features. Colored points pass |log2 fold change| ≥ {num(fold)} and {plab} < {num(alpha)} (dashed lines): {int(up.sum()):,} up and {int(down.sum()):,} down"],
        facts=[f"{int(up.sum()):,} up, {int(down.sum()):,} down of {n:,}"] + ([f"labelled: {', '.join(hit)}"] if hit else []),
        quantities=[{"name": "features up", "value": float(up.sum()), "aliases": ["up", "upregulated", "increased"]}, {"name": "features down", "value": float(down.sum()), "aliases": ["down", "downregulated", "decreased"]},
                    {"name": "features changed", "value": float((up | down).sum()), "aliases": ["changed", "differential", "significant"]}, {"name": "features", "value": float(n), "aliases": ["tested", "genes", "proteins"]}],
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# heatmap
# --------------------------------------------------------------------------- #


@form(
    "heatmap",
    "What structure does a table of values have? (clustered rows, diverging scale, named callouts)",
    {
        "values": "rows of numbers, or a file", "rows": "row names", "cols": "column names",
        "label": "what the colour shows", "unit": "its unit", "scale": "none (default) or row (z-score each row)",
        "center": "value drawn neutral; 0 is assumed when values change sign", "limit": "[low, high] or one symmetric limit",
        "cluster": "rows, cols, both, or none (default: none)", "row_groups": "a group name per row, drawn as a strip",
        "col_groups": "a group name per column, drawn as a strip", "mark": "row names to call out when there are too many to print",
        "annotate": "true prints the numbers, false never (default: when they fit)", "square": "true keeps cells square",
        "diverging": "true or false overrides the scale", **_ORIENT,
    },
    aliases=("matrix", "clustermap"),
)  # fmt: skip
def heatmap(f: Fields) -> Form:
    source = f.get("values", f.get("data"))
    if source is None:
        raise fail("heatmap needs values.", "Pass values=[[...], ...] or data=\"table.csv\".", "missing_argument")
    m, rn, cn = load_array(source, f.base)
    if m.ndim != 2:
        raise fail("heatmap needs a 2-D table.", "Use the field form for RGB images.")
    rows = [str(r) for r in (f.get("rows") or rn or [])]
    cols = [str(c) for c in (f.get("cols") or cn or [])]
    if (rows and len(rows) != m.shape[0]) or (cols and len(cols) != m.shape[1]):
        raise fail(f"heatmap: {len(rows)} row and {len(cols)} column names for a {m.shape[0]} × {m.shape[1]} table.", "Match the names to the table.")
    zed = f.choice("scale", ("none", "row"), "none") == "row"
    if zed:
        sd = np.nanstd(m, axis=1, ddof=1, keepdims=True)
        m = (m - np.nanmean(m, axis=1, keepdims=True)) / np.where(sd == 0, 1, sd)
    how = str(f.get("cluster", "none")).lower()
    if how not in {"rows", "cols", "both", "none", "true", "false"}:
        raise fail(f"heatmap: cluster={how!r} is not an option.", "Use rows, cols, both or none.")
    r_ord, r_tree = np.arange(m.shape[0]), []
    c_ord, c_tree = np.arange(m.shape[1]), []
    filled = np.where(np.isfinite(m), m, np.nanmean(m))
    if how in {"rows", "both", "true"} and 2 < m.shape[0] <= 1500:
        o, r_tree = st.linkage_order(filled)
        r_ord = np.asarray(o)
    if how in {"cols", "both", "true"} and 2 < m.shape[1] <= 1500:
        o, c_tree = st.linkage_order(filled.T)
        c_ord = np.asarray(o)
    m = m[r_ord][:, c_ord]
    rows, cols = [rows[i] for i in r_ord] if rows else [], [cols[i] for i in c_ord] if cols else []
    r_grp = [str(f.get("row_groups")[i]) for i in r_ord] if f.get("row_groups") is not None else None
    c_grp = [str(f.get("col_groups")[i]) for i in c_ord] if f.get("col_groups") is not None else None
    lo, hi = float(np.nanmin(m)), float(np.nanmax(m))
    center = f.get("center")
    signed = f.get("diverging")
    signed = bool(signed) if signed is not None else (center is not None or zed or (lo < 0 < hi and min(-lo, hi) > 0.12 * max(-lo, hi)))
    mid = float(center or 0.0)
    lim = f.get("limit")
    clipped = False
    if isinstance(lim, (list, tuple)):
        v0, v1 = map(float, lim)
    elif lim is not None:
        v0, v1 = mid - float(lim), mid + float(lim)
    elif signed:
        reach = float(np.nanpercentile(np.abs(m - mid), 99 if m.size > 200 else 100)) or 1.0
        v0, v1 = mid - reach, mid + reach
    else:
        v0, v1 = lo, hi if hi > lo else lo + 1
    clipped = lo < v0 - 1e-9 * abs(v0) or hi > v1 + 1e-9 * abs(v1)
    nr, nc = m.shape
    mark = [str(k) for k in (f.get("mark") or [])]
    unknown = [k for k in mark if k not in rows]
    if unknown:
        raise fail(f"heatmap: mark names {unknown[0]!r}, which is not a row.", "Use row names exactly as given.")
    cbar = ("Row z-score" + (f" of {f.text('label')}" if f.get("label") else "")) if zed else unit_label(f.text("label"), f.text("unit"))
    square = f.flag("square", nr == nc and nr <= 24)

    def draw(fr: Frame) -> None:
        tree = 4.2 if r_tree else 0.0
        strip = 1.5 if r_grp else 0.0
        left = tree + (strip + 0.6 if strip else 0.0) + (0.5 if tree and not strip else 0.0)
        up = (4.0 if c_tree else 0.0) + (2.1 if c_grp else 0.0)
        ax = fr.axes(off=(left, 0, 0, -up))
        cmap = (fr.look.div if signed else fr.look.seq).with_extremes(bad="#E4E7EA")
        norm: Normalize = TwoSlopeNorm(mid, min(v0, mid - 1e-9), max(v1, mid + 1e-9)) if signed else Normalize(v0, v1)
        small = nr * nc <= 1600
        if small:
            im = ax.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5, np.ma.masked_invalid(m), cmap=cmap, norm=norm, edgecolors="white", linewidth=0.5 if max(nr, nc) <= 30 else 0.0)
        else:
            im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xlim(-0.5, nc - 0.5)
        ax.set_ylim(nr - 0.5, -0.5)
        for s in ax.spines.values():
            s.set_visible(False)
        fr.style_axes(ax, x=f.text("x_label"), y=f.text("y_label") if not (left and f.get("y_label")) else None)
        ax.tick_params(length=0, pad=1.8)
        ax.yaxis.tick_right() if left else None
        ax.set_yticks([])
        ax.set_xticks([])

        def names() -> list[Any]:
            w, h = fr.mm_size(ax)
            fs, out = fr.sizes.tick, []
            _, th = fr.text_mm("Ag", fs)
            side = 1 if left else -1
            x_at, ha = ((1 + 1.2 / w), "left") if side > 0 else (-1.2 / w, "right")
            tall = h / nr
            italic = "normal"
            if rows and (tall >= th * 0.86 and not mark):
                out += [ax.text(x_at, 1 - (i + 0.5) / nr, rows[i], transform=ax.transAxes, fontsize=fs, ha=ha, va="center", fontstyle=italic) for i in range(nr)]
            elif mark:
                from ..annotations import _relax_positions_pt

                at = sorted((rows.index(k), k) for k in mark)
                want = np.array([h * (1 - (i + 0.5) / nr) for i, _ in at])
                got = _relax_positions_pt(want, th * 1.05, 0.0, h)
                for (_, k), y0, y1 in zip(at, want, got, strict=True):
                    xs = np.array([0.3, 1.0, 2.6, 3.2]) * side
                    base = w if side > 0 else 0.0
                    line = ax.plot((base + xs) / w, np.array([y0, y0, y1, y1]) / h, transform=ax.transAxes, color=AXIS, lw=0.45, clip_on=False)[0]
                    line._mintfig_leader = True  # type: ignore[attr-defined]
                    out += [line, ax.text((base + 3.8 * side) / w, y1 / h, k, transform=ax.transAxes, fontsize=fs, ha=ha, va="center")]
            if cols:
                slot = w / nc
                widest = max(fr.text_mm(c, fs)[0] for c in cols)
                if widest <= slot - 0.6:
                    out += [ax.text((j + 0.5) / nc, -1.0 / h, c, transform=ax.transAxes, fontsize=fs, ha="center", va="top") for j, c in enumerate(cols)]
                elif slot >= th * 0.86:
                    turn = 90 if slot < th * 1.7 else 45
                    out += [
                        ax.text((j + (0.5 if turn == 90 else 0.62)) / nc, -1.0 / h, c, transform=ax.transAxes, fontsize=fs, ha="center" if turn == 90 else "right", va="top", rotation=turn,
                                rotation_mode="default" if turn == 90 else "anchor") for j, c in enumerate(cols)
                    ]  # fmt: skip
            show = f.get("annotate")
            fits = tall >= th * 1.25 and w / nc >= fr.text_mm("−0.00", fs)[0] + 0.8
            if show or (show is None and fits and nr * nc <= 80):
                most = 0 if np.nanmax(np.abs(m)) >= 100 else 1 if np.nanmax(np.abs(m)) >= 10 else 2
                # No more decimals than the data came with: -2.0 stays -2.0, not -2.00.
                digits = next((d for d in range(most) if np.allclose(np.round(m, d), m, atol=1e-9, equal_nan=True)), most)
                for i in range(nr):
                    for j in range(nc):
                        if np.isfinite(m[i, j]):
                            shade = lightness(cmap(norm(m[i, j])))
                            t = ax.text(j, i, f"{m[i, j]:.{digits}f}".replace("-", "−"), ha="center", va="center", fontsize=fs, color="white" if shade < 0.66 else INK)
                            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                            out.append(t)
            return out

        fr.finish(names)
        if r_grp:
            _strip(fr, r_grp, vertical=True, off=(tree + 0.3, 0, tree + 0.3 + strip, -up))
        if c_grp:
            _strip(fr, c_grp, vertical=False, off=(left, -1.9, 0, -0.4))
        if r_tree:
            t = fr.axes((0, 0, 0, 1), (0, 0, tree, -up), bare=True)
            top = max(q[4] for q in r_tree) or 1.0
            for a, b, ha_, hb, hh in r_tree:
                t.plot([-ha_ / top, -hh / top, -hh / top, -hb / top], [a, a, b, b], color=MUTED, lw=0.45, solid_joinstyle="miter")
            t.set_ylim(nr - 0.5, -0.5)
            t.set_xlim(-1.02, 0)
        if c_tree:
            lift = 2.1 if c_grp else 0.0
            t = fr.axes((0, 1, 1, 1), (left, -up + lift, 0, 0), bare=True)
            top = max(q[4] for q in c_tree) or 1.0
            for a, b, ha_, hb, hh in c_tree:
                t.plot([a, a, b, b], [ha_ / top, hh / top, hh / top, hb / top], color=MUTED, lw=0.45, solid_joinstyle="miter")
            t.set_xlim(-0.5, nc - 0.5)
            t.set_ylim(0, 1.02)
        _bar_right(fr, im, cbar, names_room=lambda: _row_room(fr, rows if left else [], mark, nr))

    where = np.unravel_index(int(np.nanargmax(np.abs(m - mid) if signed else m)), m.shape)
    peak = f"strongest: {rows[where[0]] if rows else f'row {where[0] + 1}'}, {cols[where[1]] if cols else f'column {where[1] + 1}'} = {num(float(m[where]))}"
    what = (f.text("label") or "Values")
    say = f"{'Row z-scores of ' + what[0].lower() + what[1:] if zed else what} for {nr:,} rows and {nc:,} columns"
    if r_tree or c_tree:
        say += f"; {'rows and columns' if r_tree and c_tree else 'rows' if r_tree else 'columns'} ordered by average-linkage clustering of correlation distance"
    if clipped:
        say += f"; colors saturate at {num(v0)} and {num(v1)}"
    quant = []
    if nr * nc <= 400:
        quant = [{"name": what, "value": float(m[i, j]), "unit": f.text("unit"), "item": f"{rows[i] if rows else i + 1}, {cols[j] if cols else j + 1}"} for i in range(nr) for j in range(nc) if np.isfinite(m[i, j])]
    return Form(
        "heatmap", draw, aspect=1.12 if square else float(np.clip((nc * 5.5 + 26) / (min(nr, 40) * (3.2 if nr <= 20 else 1.9) + 16), 0.62, 2.2)),
        lock=nc / nr if square and not (r_tree or r_grp or c_tree or c_grp) else None, title=f.text("title"), legend=[say], facts=[f"{nr:,} × {nc:,}", peak], quantities=quant, align=False,
        entities=list(dict.fromkeys([*(r_grp or []), *(c_grp or [])])),
    )  # fmt: skip


def _row_room(fr: Frame, rows: Sequence[str], mark: Sequence[str], nr: int) -> float:
    names = mark or rows
    if not names:
        return 0.0
    widest = max(fr.text_mm(n, fr.sizes.tick)[0] for n in names)
    return widest + (4.6 if mark else 1.8)


def _bar_right(fr: Frame, mappable: Any, label: str | None, *, names_room: Any) -> None:
    """A colour bar clear of row names printed on the right."""
    room = names_room()
    cax = color_bar(fr, mappable, label, gap=1.8 + room, max_mm=22.0)
    cax.yaxis.set_label_position("right")


def _strip(fr: Frame, groups: Sequence[str], *, vertical: bool, off: tuple[float, float, float, float]) -> None:
    """A colour strip naming runs of rows or columns."""
    ax = fr.axes((0, 0, 0, 1) if vertical else (0, 1, 1, 1), off, bare=True)
    n = len(groups)
    for i, g in enumerate(groups):
        ax.add_patch(Rectangle((0, i) if vertical else (i, 0), 1, 1, facecolor=fr.color(g), lw=0, antialiased=False))
    ax.set_xlim(0, 1 if vertical else n)
    ax.set_ylim(*((n, 0) if vertical else (0, 1)))
    main = fr.placed[0][0]
    if vertical:
        series_key(fr, main, [(g, fr.color(g)) for g in dict.fromkeys(groups)])
    else:

        def tags() -> list[Any]:
            w, h = fr.mm_size(ax)
            runs = {g: [i for i, q in enumerate(groups) if q == g] for g in dict.fromkeys(groups)}
            fits = all(len(r) == r[-1] - r[0] + 1 and fr.text_mm(g, fr.sizes.tick)[0] <= len(r) * w / n for g, r in runs.items())
            if fits:
                return [ax.text((r[0] + r[-1] + 1) / 2, 1 + 0.6 / h, g, ha="center", va="bottom", fontsize=fr.sizes.tick, color=fr.ink_of(g)) for g, r in runs.items()]
            return []

        fr.finish(tags)
        room = fr.cell.w * 0.45 / max(len(set(groups)), 1)
        if any(fr.text_mm(g, fr.sizes.tick)[0] > room for g in groups):
            series_key(fr, ax, [(g, fr.color(g)) for g in dict.fromkeys(groups)])


# --------------------------------------------------------------------------- #
# dotplot
# --------------------------------------------------------------------------- #


@form(
    "dotplot",
    "Which marker is on in which group? (dot size = fraction or significance, colour = level)",
    {
        "color": "table of colour values: rows of numbers, or column (with data=)", "size": "table of dot sizes, or column (with data=)",
        "rows": "row names, or column", "cols": "column names, or column", "color_label": "what colour shows", "size_label": "what size shows",
        "center": "value drawn neutral (diverging scale)", **_ORIENT,
    },
    aliases=("bubble",),
)  # fmt: skip
def dotplot(f: Fields) -> Form:
    if isinstance(f.get("color"), str):
        r = f.column("rows", ("gene", "marker", "pathway", "term"), numeric=False)
        c = f.column("cols", ("cluster", "celltype", "cell_type", "group"), numeric=False)
        cv, sv = f.column("color"), f.column("size")
        assert r is not None and c is not None and cv is not None and sv is not None
        rows, cols = list(dict.fromkeys(r)), list(dict.fromkeys(c))
        col, size = (np.full((len(rows), len(cols)), np.nan) for _ in range(2))
        for i, j, a, b in zip(r, c, cv, sv, strict=True):
            col[rows.index(i), cols.index(j)] = a
            size[rows.index(i), cols.index(j)] = b
    else:
        if f.get("color") is None or f.get("size") is None:
            raise fail("dotplot needs color and size.", "Pass two tables of the same shape, or data= with column names.", "missing_argument")
        col, _, _ = load_array(f.get("color"), f.base)
        size, _, _ = load_array(f.get("size"), f.base)
        rows = [str(v) for v in f.get("rows") or range(1, col.shape[0] + 1)]
        cols = [str(v) for v in f.get("cols") or range(1, col.shape[1] + 1)]
    if col.shape != size.shape or col.shape != (len(rows), len(cols)):
        raise fail(f"dotplot: color is {col.shape}, size is {size.shape}, names are ({len(rows)}, {len(cols)}).", "Make them match.")
    big = float(np.nanmax(size)) or 1.0
    nr, nc = col.shape
    center = f.get("center")

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        jj, ii = np.meshgrid(np.arange(nc), np.arange(nr))
        norm: Normalize = Normalize(float(np.nanmin(col)), float(np.nanmax(col)))
        cmap = fr.look.seq
        if center is not None:
            reach = float(np.nanmax(np.abs(col - float(center))))
            norm, cmap = TwoSlopeNorm(float(center), float(center) - reach, float(center) + reach), fr.look.div
        dots = ax.scatter(jj.ravel(), ii.ravel(), c=col.ravel(), s=10, cmap=cmap, norm=norm, edgecolors=AXIS, linewidths=0.35, zorder=3)
        ax.set_xlim(-0.6, nc - 0.4)
        ax.set_ylim(nr - 0.4, -0.6)
        for i in range(nr):
            ax.axhline(i, color="#EDF0F3", lw=0.5, zorder=0)
        ax.set_yticks(range(nr), rows)
        fr.style_axes(ax, x=f.text("x_label"), y=f.text("y_label"))
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0, pad=2)
        from .marks import category_ticks

        category_ticks(fr, ax, cols)
        keys = _nice_steps(big)
        color_bar(fr, dots, f.text("color_label"), max_mm=18, gap=2.0)

        def resize() -> list[Any]:
            w, h = fr.mm_size(ax)
            d = min(w / (nc + 0.2), h / (nr + 0.2), 6.5) * 0.92 * 72 / 25.4
            dots.set_sizes((d * np.sqrt(np.clip(size.ravel(), 0, None) / big)) ** 2)
            mm = d / 72 * 25.4
            y = 1 + max(mm / 2 + 0.6, 2.0) / h
            name = f.text("size_label") or "Size"
            out: list[Any] = [ax.text(0, y, name, transform=ax.transAxes, fontsize=fr.sizes.tick, va="center", ha="left")]
            x = fr.text_mm(name, fr.sizes.tick)[0] + 1.8
            for v in keys:
                r = mm * math.sqrt(v / big)
                out.append(ax.scatter([(x + r / 2) / w], [y], s=(d * math.sqrt(v / big)) ** 2, transform=ax.transAxes, facecolors="#C6CDD5", edgecolors=AXIS, linewidths=0.35, clip_on=False))
                out.append(ax.text((x + r + 0.6) / w, y, num(v), transform=ax.transAxes, fontsize=fr.sizes.tick, va="center"))
                x += r + 0.6 + fr.text_mm(num(v), fr.sizes.tick)[0] + 1.8
            return out

        fr.finish(resize)

    i, j = np.unravel_index(int(np.nanargmax(col)), col.shape)
    return Form(
        "dotplot", draw, aspect=float(np.clip((nc * 5.0 + 26) / (nr * 4.2 + 14), 0.6, 2.2)), title=f.text("title"), align=False,
        legend=[f"Dot color shows {(f.text('color_label') or 'level').lower()} and dot area shows {(f.text('size_label') or 'size').lower()} for {nr} rows in {nc} columns"],
        facts=[f"highest: {rows[i]} in {cols[j]} = {num(float(col[i, j]))}"],
        quantities=[{"name": f.text("color_label") or "level", "value": float(col[a, b]), "item": f"{rows[a]}, {cols[b]}"} for a in range(min(nr, 20)) for b in range(min(nc, 20)) if np.isfinite(col[a, b])],
    )  # fmt: skip


def _nice_steps(top: float) -> list[float]:
    mag = 10 ** math.floor(math.log10(top))
    step = next(s * mag for s in (0.25, 0.5, 1, 2, 2.5, 5, 10) if top / (s * mag) <= 4.01)
    return [step * k for k in range(1, 5) if step * k <= top * 1.001]


# --------------------------------------------------------------------------- #
# field
# --------------------------------------------------------------------------- #


@form(
    "field",
    "What does a 2-D map or micrograph look like? (scale bar, contours, zoomed inset, labelled regions)",
    {
        "values": "2-D rows of numbers, an RGB image, or a file (.npy .csv .png .tif)", "extent": "[x0, x1, y0, y1] in data units",
        "label": "what the colour shows", "unit": "its unit", "x_unit": "unit of x and y; also the scale bar's unit",
        "pixel": "size of one pixel in x_unit (adds a scale bar)", "scale_bar": "bar length in x_unit; false hides it",
        "contours": "number of contour lines, or their levels", "zoom": "[x0, x1, y0, y1] region magnified in an inset",
        "marks": "[[x, y, 'label'], ...] points to name", "path": "[[x, y], ...] a line across the map",
        "diverging": "true for signed values", "limit": "[low, high]", "axes": "true or false draws axes (default: when extent is given)",
        "origin": "upper (images, default) or lower (maps, default with extent)", "cmap": "field (default), seq, div or gray", **_ORIENT,
    },
    aliases=("image", "map", "micrograph"),
)  # fmt: skip
def field(f: Fields) -> Form:
    source = f.get("values", f.get("data"))
    if source is None:
        raise fail("field needs values.", 'Pass values=[[...]] or data="scan.npy".', "missing_argument")
    z, _, _ = load_array(source, f.base)
    rgb = z.ndim == 3
    if rgb and z.shape[2] not in (3, 4):
        raise fail(f"field: a {z.shape} array is not an image.", "Pass one 2-D slice, or an RGB image.")
    if min(z.shape[:2]) < 2:
        raise fail("field needs at least 2 × 2 values.", "Pass a 2-D array.")
    ny, nx = z.shape[:2]
    px = f.get("pixel")
    ext = f.get("extent")
    if ext is not None:
        x0, x1, y0, y1 = map(float, ext)
    else:
        s = float(px or 1.0)
        x0, x1, y0, y1 = 0.0, nx * s, 0.0, ny * s
    up = f.choice("origin", ("upper", "lower"), "lower" if ext is not None else "upper") == "upper"
    show_axes = f.flag("axes", ext is not None)
    if up:
        z = z[::-1]
    lo, hi = (float(np.nanmin(z)), float(np.nanmax(z))) if not rgb else (0.0, 1.0)
    signed = f.flag("diverging")
    lim = f.get("limit")
    if lim:
        v0, v1 = map(float, lim)
    elif signed:
        v1 = float(np.nanpercentile(np.abs(z), 99.5))
        v0 = -v1
    else:
        v0, v1 = (float(np.nanpercentile(z, 0.2)), float(np.nanpercentile(z, 99.8))) if z.size > 5000 and not rgb else (lo, hi)
    zoom = [float(v) for v in f.get("zoom")] if f.get("zoom") else None
    physical = (x1 - x0) / (y1 - y0) if ext is None else None
    lock = float(np.clip(physical, 0.3, 4.0)) if physical else None

    def draw(fr: Frame) -> None:
        ax = fr.axes()
        name = f.choice("cmap", ("field", "seq", "div", "gray"), "div" if signed else "field")
        cmap = "gray" if name == "gray" else getattr(fr.look, name)
        smooth = "antialiased" if max(nx, ny) > 60 else "nearest"
        kw: dict[str, Any] = {} if rgb else {"cmap": cmap, "vmin": v0, "vmax": v1}
        im = ax.imshow(z, origin="lower", extent=(x0, x1, y0, y1), aspect="auto", interpolation=smooth, **kw)
        lev = f.get("contours")
        if lev and not rgb:
            levels = np.linspace(v0, v1, int(lev) + 2)[1:-1] if isinstance(lev, (int, float)) else sorted(map(float, lev))
            gx, gy = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx, y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
            ax.contour(gx, gy, z, levels=levels, colors="white", linewidths=0.5, alpha=0.75)
        if f.get("path"):
            pth = np.array(f.get("path"), float)
            ax.plot(pth[:, 0], pth[:, 1], color="white", lw=1.4, zorder=5, path_effects=stroke(2.4, "#101418"), solid_capstyle="round")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        unit = f.text("x_unit")
        if show_axes:
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            fr.style_axes(ax, x=unit_label(f.text("x_label"), unit), y=unit_label(f.text("y_label"), unit))
        else:
            ax.set_axis_off()
        # The inset takes the corner opposite its region; the bar takes the lower corner that neither uses.
        bar_left = zoom is not None and ((zoom[0] + zoom[1]) / 2 < (x0 + x1) / 2) == ((zoom[2] + zoom[3]) / 2 > (y0 + y1) / 2)
        dark = _corner_dark(im, z, rgb, "ll" if bar_left else "lr")
        ink = "white" if dark else INK
        bar = f.get("scale_bar")
        if (px or bar) and bar is not False:
            length = float(bar) if bar and bar is not True else _nice_bar(x1 - x0)

            def scale() -> list[Any]:
                w, h = fr.mm_size(ax)
                wide = length / (x1 - x0)
                at = 2.0 / w if bar_left else 1 - 2.0 / w - wide
                r = Rectangle((at, 2.0 / h), wide, 0.62 / h, transform=ax.transAxes, facecolor=ink, lw=0, zorder=7)
                ax.add_patch(r)
                return [r, ax.text(at + wide / 2, 3.2 / h, f"{num(length)} {unit or 'px'}", transform=ax.transAxes, ha="center", va="bottom", fontsize=fr.sizes.tick, color=ink, zorder=7)]

            fr.finish(scale)
        for mx, my, *text in f.get("marks") or []:
            ax.plot([mx], [my], "o", ms=4.2, mfc="white", mec=INK, mew=0.7, zorder=8)
            if text:
                ax.annotate(str(text[0]), (mx, my), xytext=(5, 0), textcoords="offset points", fontsize=fr.sizes.tick, va="center", color=INK, zorder=8, path_effects=HALO)
        if zoom:
            _zoom(fr, ax, z, (x0, x1, y0, y1), zoom, kw, smooth)
        if not rgb and f.text("label"):
            color_bar(fr, im, unit_label(f.text("label"), f.text("unit")), max_mm=24)

    what = f.text("label") or ("Image" if rgb else "Map")
    say = what + (f" over {num(x1 - x0)} × {num(y1 - y0)} {f.text('x_unit')}" if f.get("x_unit") else f" ({nx:,} × {ny:,} pixels)")
    if f.get("contours"):
        say += "; white lines are contours"
    if zoom:
        say += "; the inset magnifies the boxed region"
    if (px or f.get("scale_bar")) and f.get("scale_bar") is not False:
        length = float(f.get("scale_bar")) if f.get("scale_bar") not in (None, True) else _nice_bar(x1 - x0)
        say += f". Scale bar, {num(length)} {f.text('x_unit') or 'px'}"
    facts = [] if rgb else [f"range {num(lo)} to {num(hi)}{' ' + f.text('unit') if f.get('unit') else ''}, mean {num(float(np.nanmean(z)))}"]
    ratio = float(np.clip(lock or 1.15, 0.7, 2.4))
    return Form(
        "field", draw, aspect=ratio * (1.12 if f.get("label") else 1.0), lock=lock if not show_axes else None, title=f.text("title"), legend=[say], facts=facts, align=show_axes,
        quantities=[] if rgb else [{"name": what, "value": v, "unit": f.text("unit"), "aliases": [a]} for v, a in ((hi, "maximum"), (lo, "minimum"), (float(np.nanmean(z)), "mean"))],
    )  # fmt: skip


def _corner_dark(im: Any, z: np.ndarray, rgb: bool, corner: str) -> bool:
    ny, nx = z.shape[:2]
    part = z[: max(1, ny // 8), -max(1, nx // 4) :] if corner == "lr" else z[: max(1, ny // 8), : max(1, nx // 4)]
    c = part[..., :3].reshape(-1, 3) if rgb else im.cmap(im.norm(np.where(np.isfinite(part), part, 0)))[..., :3].reshape(-1, 3)
    return lightness(tuple(np.clip(np.mean(c, axis=0), 0, 1))) < 0.68  # type: ignore[arg-type]


def _nice_bar(span: float) -> float:
    want = span * 0.2
    mag = 10 ** math.floor(math.log10(want))
    return float(min((1, 2, 5, 10), key=lambda s: abs(math.log(s * mag / want))) * mag)


def _zoom(fr: Frame, ax: Any, z: np.ndarray, ext: tuple[float, float, float, float], zoom: Sequence[float], kw: Mapping[str, Any], smooth: str) -> None:
    """Magnify a region into the corner farthest from it, tied by hairlines."""
    x0, x1, y0, y1 = ext
    a0, a1, b0, b1 = zoom
    cx, cy = ((a0 + a1) / 2 - x0) / (x1 - x0), ((b0 + b1) / 2 - y0) / (y1 - y0)
    side = 0.42
    left, low = (0.0, 0.0) if cx > 0.5 else (1 - side, 0.0), 0.0 if cy > 0.5 else 1 - side
    ox = left[0]
    ny, nx = z.shape[:2]
    c0, c1 = (int(np.clip((v - x0) / (x1 - x0) * nx, 0, nx)) for v in (a0, a1))
    r0, r1 = (int(np.clip((v - y0) / (y1 - y0) * ny, 0, ny)) for v in (b0, b1))
    if c1 - c0 < 2 or r1 - r0 < 2:
        raise fail("field: the zoom region covers fewer than 2 pixels.", "Give zoom=[x0, x1, y0, y1] in data units.")
    inner = fr.axes((ox, low, ox + side, low + side), zorder=6)
    inner.imshow(z[r0:r1, c0:c1], origin="lower", aspect="auto", interpolation=smooth, **kw)
    inner.set_xticks([])
    inner.set_yticks([])
    for s in inner.spines.values():
        s.set_visible(True)
        s.set_color("white")
        s.set_linewidth(1.2)
    ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor="none", edgecolor="white", lw=0.9, zorder=5))
    near_x = ox if cx < 0.5 else ox + side
    fx = lambda v: x0 + v * (x1 - x0)
    fy = lambda v: y0 + v * (y1 - y0)
    edge = a1 if cx < 0.5 else a0
    for p, q in ((b0, low), (b1, low + side)):
        ax.plot([edge, fx(near_x)], [p, fy(q)], color="white", lw=0.6, alpha=0.9, zorder=5)


# --------------------------------------------------------------------------- #
# surface
# --------------------------------------------------------------------------- #


@form(
    "surface",
    "What shape does a landscape have? (rendered 3-D energy, fitness or loss surface, with a path and named states)",
    {
        "values": "2-D rows of heights (rows = y, columns = x), or a file", "x": "x values of the columns", "y": "y values of the rows",
        "label": "what height shows", "unit": "its unit", "cap": "heights level off above this value",
        "path": "[[x, y], ...] drawn on the surface", "marks": "[[x, y, 'label'], ...] states to name",
        "minima": "true, or a count: finds and marks the deepest basins", "relief": "height over width (default 0.34)", "azimuth": "viewing direction, 0 to 90 degrees (default: the one that hides least of path and marks)",
        "elevation": "viewing height in degrees (default 36, higher when marks would be hidden)", "levels": "contour lines on the surface (default 14, 0 = none)", **_ORIENT,
    },
    aliases=("landscape",),
)  # fmt: skip
def surface(f: Fields) -> Form:
    from . import terrain

    source = f.get("values", f.get("data"))
    if source is None:
        raise fail("surface needs values.", 'Pass values=[[...]] or data="grid.npy".', "missing_argument")
    z, rn, cn = load_array(source, f.base)
    if z.ndim != 2 or min(z.shape) < 4:
        raise fail("surface needs a 2-D grid of at least 4 × 4 heights.", "Rows are y, columns are x.")
    xs = as_array(f.get("x")) if f.get("x") is not None else _numeric(cn, z.shape[1])
    ys = as_array(f.get("y")) if f.get("y") is not None else _numeric(rn, z.shape[0])
    if xs.size != z.shape[1] or ys.size != z.shape[0]:
        raise fail(f"surface: {xs.size} x and {ys.size} y values for a {z.shape[0]} × {z.shape[1]} grid.", "One x per column, one y per row.")
    if ys[0] > ys[-1]:
        ys, z = ys[::-1], z[::-1]
    if xs[0] > xs[-1]:
        xs, z = xs[::-1], z[:, ::-1]
    cap = float(f.get("cap")) if f.get("cap") is not None else None
    to01 = lambda p: ((np.asarray(p, float)[..., 0] - xs[0]) / (xs[-1] - xs[0]), (np.asarray(p, float)[..., 1] - ys[0]) / (ys[-1] - ys[0]))
    marks = [(float(m[0]), float(m[1]), str(m[2]) if len(m) > 2 else "") for m in f.get("marks") or []]
    wells = _minima(z, xs, ys, 3 if f.get("minima") is True else int(f.get("minima"))) if f.get("minima") else []
    marks += [(a, b, chr(65 + i)) for i, (a, b, _) in enumerate(wells)]
    opts = {"relief": float(f.get("relief", 0.34)), "azimuth": float(f.get("azimuth", 38.0)), "elevation": float(f.get("elevation", 36.0))}
    if not 0 < opts["azimuth"] < 90:
        raise fail("surface: azimuth must lie between 0 and 90 degrees.", "Transpose or flip the grid to view another side.")
    levels = int(f.get("levels", 14))
    must_see = [m[:2] for m in marks for _ in range(8)] + [list(map(float, q[:2])) for q in f.get("path") or []]
    probe = None
    best = -1.0
    for el in (opts["elevation"],) if f.get("elevation") is not None else (36.0, 44.0, 52.0):
        for turn in (opts["azimuth"],) if f.get("azimuth") is not None else (38.0, 52.0, 26.0, 64.0):
            trial = terrain.render(z, _plain_map, width_px=60, supersample=1, grid=120, cap=cap, levels=0, relief=opts["relief"], azimuth=turn, elevation=el)
            seen = float(trial.visible(*to01(must_see)).mean()) if must_see else 1.0
            if seen > best + 0.02:
                best, probe = seen, trial
                opts.update(azimuth=turn, elevation=el)
    assert probe is not None
    lab = unit_label(f.text("label"), f.text("unit"))

    def draw(fr: Frame) -> None:
        ax = fr.axes(bare=True)
        px = int(np.clip(fr.cell.w / 25.4 * 340, 420, 1500))
        scene = terrain.render(z, fr.look.field, width_px=px, cap=cap, levels=levels, **opts)
        ax.imshow(scene.image, origin="lower", extent=(0, 1, 0, 1), aspect="auto", interpolation="antialiased", zorder=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if f.get("path"):
            pts = np.array(f.get("path"), float)
            if len(pts) < 60:
                t = np.linspace(0, len(pts) - 1, 240)
                pts = terrain.resample(np.column_stack([pts, pts]), 240, 4)[:, :2] if len(pts) > 2 else np.column_stack([np.interp(t, range(len(pts)), pts[:, k]) for k in (0, 1)])
            u, v = to01(pts)
            p, seen = scene.project(u, v), scene.visible(u, v)
            ax.plot(p[:, 0], p[:, 1], color="white", lw=0.8, alpha=0.55, dashes=(2, 1.6), zorder=3)
            shown = np.where(seen[:, None], p, np.nan)
            ax.plot(shown[:, 0], shown[:, 1], color="white", lw=1.7, zorder=4, path_effects=stroke(2.9, "#10141A"), solid_capstyle="round")
        if marks:
            u, v = to01([m[:2] for m in marks])
            p = scene.project(u, v)

            def flags() -> list[Any]:
                _, h = fr.mm_size(ax)
                out = []
                for (_, _, text), (a, b) in zip(marks, p, strict=True):
                    lift = 5.2 / h
                    out += ax.plot([a, a], [b, b + lift], color=INK, lw=0.7, zorder=6, path_effects=stroke(1.5))
                    out += ax.plot([a], [b], "o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=7)
                    if text:
                        out.append(ax.text(a, b + lift + 0.4 / h, text, ha="center", va="bottom", fontsize=fr.sizes.body, fontweight="bold" if len(text) < 3 else "normal", zorder=8, path_effects=stroke(2.0)))
                return out

            fr.finish(flags)
        _scene_axes(fr, ax, scene, xs, ys, f.text("x_label"), f.text("y_label"))
        if lab:
            from matplotlib.cm import ScalarMappable

            lo = float(np.nanmin(z))
            hi = cap if cap is not None else float(np.nanmax(z))
            color_bar(fr, ScalarMappable(Normalize(lo, hi), fr.look.field), lab, max_mm=20, gap=0.6, right=1.0)

    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    i, j = np.unravel_index(int(np.nanargmin(z)), z.shape)
    unit = f" {f.text('unit')}" if f.get("unit") else ""
    what = f.text("label") or "Height"
    say = [f"{what} as a function of {_lower(f.text('x_label') or 'x')} and {_lower(f.text('y_label') or 'y')}; contour lines are evenly spaced" if levels else f"{what} surface"]
    if cap is not None:
        say.append(f"Values above {num(cap)}{unit} are leveled off")
    if wells:
        say.append(f"{', '.join(chr(65 + k) for k in range(len(wells)))} mark the deepest local minima")
    if f.get("path"):
        say.append("The white line is the path discussed in the text; dashes show where it is hidden")
    return Form(
        "surface", draw, aspect=probe.aspect * 1.0, lock=probe.aspect, anchor="center", title=f.text("title"), legend=say, align=False, hero=bool(f.get("hero", False)),
        facts=[f"minimum {num(lo)}{unit} at ({num(float(xs[j]))}, {num(float(ys[i]))}); maximum {num(hi)}{unit}"] + [f"{chr(65 + k)}: {num(v)}{unit} at ({num(a)}, {num(b)})" for k, (a, b, v) in enumerate(wells)],
        quantities=[{"name": what, "value": v, "unit": f.text("unit"), "item": chr(65 + k)} for k, (_, _, v) in enumerate(wells)] + [{"name": what, "value": lo, "unit": f.text("unit"), "aliases": ["minimum"]}],
    )  # fmt: skip


def _plain_map(v: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(v, float)[..., None], 4, axis=-1)


def _numeric(names: Sequence[str] | None, n: int) -> np.ndarray:
    try:
        out = np.array([float(v) for v in names or ()])
        if out.size == n and (np.diff(out) != 0).all():
            return out
    except ValueError:
        pass
    return np.arange(n, dtype=float)


def _minima(z: np.ndarray, xs: np.ndarray, ys: np.ndarray, count: int) -> list[tuple[float, float, float]]:
    pad = np.pad(z, 1, constant_values=np.inf)
    ring = np.min([np.roll(np.roll(pad, a, 0), b, 1)[1:-1, 1:-1] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)], axis=0)
    at = np.argwhere((z < ring) & (np.arange(z.shape[0])[:, None] % (z.shape[0] - 1) > 0) & (np.arange(z.shape[1])[None, :] % (z.shape[1] - 1) > 0))
    at = sorted(at, key=lambda q: z[tuple(q)])[:count]
    return [(float(xs[j]), float(ys[i]), float(z[i, j])) for i, j in at]


def _scene_axes(fr: Frame, ax: Any, scene: Any, xs: np.ndarray, ys: np.ndarray, x_label: str | None, y_label: str | None) -> None:
    """Ticks and titles along the two front edges of the block's foot."""
    from matplotlib.ticker import MaxNLocator

    foot = -scene.base / scene.relief

    def put() -> list[Any]:
        w, h = fr.mm_size(ax)
        out: list[Any] = []
        for vals, name, edge, ha in (
            (xs, x_label, lambda t: scene.project(t, 0 * t, foot + 0 * t), "left"),
            (ys, y_label, lambda t: scene.project(0 * t, t, foot + 0 * t), "right"),
        ):
            ends = edge(np.array([0.0, 1.0])) * (w, h)
            along = ends[1] - ends[0]
            along /= np.hypot(*along)
            away = np.array([along[1], -along[0]])
            away = away if away[1] < 0 else -away
            ticks = [t for t in MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]).tick_values(vals[0], vals[-1]) if vals[0] <= t <= vals[-1]]
            deep = 0.0
            for t in ticks:
                p = edge(np.array([(t - vals[0]) / (vals[-1] - vals[0])]))[0] * (w, h)
                q = p + away * 0.9
                out += ax.plot([p[0] / w, q[0] / w], [p[1] / h, q[1] / h], color=AXIS, lw=fr.sizes.axis, clip_on=False, zorder=2)
                r = p + away * 1.5
                s = f"{t:g}".replace("-", "−")
                out.append(ax.text(r[0] / w, r[1] / h, s, fontsize=fr.sizes.tick, ha=ha if abs(away[0]) > 0.25 else "center", va="top" if abs(away[0]) < 0.8 else "center", clip_on=False))
                deep = max(deep, fr.text_mm(s, fr.sizes.tick)[0] * abs(away[0]) + fr.text_mm(s, fr.sizes.tick)[1] * abs(away[1]))
            if name:
                mid = ends.mean(axis=0) + away * (1.9 + deep + 1.7)
                angle = math.degrees(math.atan2(along[1], along[0]))
                angle = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle
                out.append(ax.text(mid[0] / w, mid[1] / h, name, fontsize=fr.sizes.body, rotation=angle, ha="center", va="center", rotation_mode="anchor", clip_on=False))
        return out

    fr.finish(put)


