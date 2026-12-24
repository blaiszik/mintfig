"""Starter plates: a finished figure, its spec and its data files, to overwrite with real data.

Every number here is synthetic, drawn from a fixed seed, and each legend says so.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .registry import fail

__all__ = ["BLUEPRINTS", "blueprint", "scaffold"]

NOTE = "All data are synthetic, for illustration"
Tables = dict[str, Any]


def _tidy(**cols: Any) -> dict[str, list[Any]]:
    return {k: [round(float(x), 4) if isinstance(x, (float, np.floating)) else (int(x) if isinstance(x, np.integer) else x) for x in v] for k, v in cols.items()}


def _smooth(noise: np.ndarray, size: float) -> np.ndarray:
    """Gaussian-blurred noise, scaled back to unit spread."""
    ky, kx = np.fft.fftfreq(noise.shape[0])[:, None], np.fft.rfftfreq(noise.shape[1])
    out = np.fft.irfft2(np.fft.rfft2(noise) * np.exp(-2 * (np.pi * size) ** 2 * (kx**2 + ky**2)), noise.shape)
    return np.asarray(out / out.std())


def _omics() -> tuple[dict[str, Any], Tables]:
    rng = np.random.default_rng(5)
    types = {
        "Excitatory": (0, 0, 900), "Inhibitory": (5.5, 2.5, 520), "Astrocyte": (-4.5, 4.2, 420), "Microglia": (-5.5, -3, 260),
        "Oligodendrocyte": (2.4, -5.2, 480), "OPC": (5.2, -3.0, 170), "Endothelial": (-0.8, 6.3, 130),
    }  # fmt: skip
    xs, ys, kinds = [], [], []
    for name, (cx, cy, n) in types.items():
        m = 3 if n > 400 else 2
        p = rng.normal(0, 0.95, (m, 2))[rng.integers(0, m, n)] + rng.normal(0, 0.55, (n, 2)) + [cx, cy]
        xs += p[:, 0].tolist()
        ys += p[:, 1].tolist()
        kinds += [name] * n
    g = 2600
    fold = np.concatenate([rng.normal(0, 0.42, g - 230), rng.normal(2.0, 0.65, 130), rng.normal(-1.8, 0.55, 100)])
    padj = np.where(np.abs(fold) > 1, 10 ** (-np.abs(fold) * rng.gamma(4, 1.0, g)), rng.uniform(0.02, 1, g))
    genes = [f"Gm{1000 + i}" for i in range(g)]
    rank = np.argsort(np.abs(fold) * np.log10(padj))
    up = [i for i in rank if fold[i] > 0][:8]
    down = [i for i in rank if fold[i] < 0][:5]
    for i, name in zip([*up, *down], ["Apoe", "Trem2", "Cst7", "Lpl", "Spp1", "Itgax", "Clec7a", "Axl", "P2ry12", "Tmem119", "Cx3cr1", "Sall1", "Siglech"], strict=True):
        genes[i] = name
    markers = ["Slc17a7", "Gad2", "Aqp4", "Csf1r", "Mbp", "Pdgfra", "Cldn5"]
    level = np.exp(rng.normal(-1, 0.5, (7, 7)))
    np.fill_diagonal(level, rng.uniform(2.2, 3.2, 7))
    share = np.clip(level / 3.2 * 90 + rng.normal(5, 6, (7, 7)), 2, 98)
    program = rng.normal(0, 0.8, (24, 12))
    program[:14, 6:] += 2.2
    program[14:, 6:] -= 1.7
    names = ["Apoe", "Trem2", "Cst7", "Lpl", "Spp1", "Itgax", "Clec7a", "Axl", "Ctsd", "Cd9", "Cd63", "Fabp5", "Gpnmb", "Tyrobp", "P2ry12", "Tmem119", "Cx3cr1", "Sall1", "Siglech", "Gpr34", "P2ry13", "Selplg", "Csmd3", "Slc2a5"]
    donors = [("C1", 7), ("C2", 8), ("C3", 7), ("D1", 17), ("D2", 19), ("D3", 16)]
    mix = [(d, t, v) for d, b in donors for t, v in zip(types, np.array([35, 20, 16, b, 17, 6, 4]) * rng.uniform(0.92, 1.08, 7), strict=True)]
    spec = {
        "takeaway": "Lipid-handling microglia expand with disease",
        "look": "lagoon",
        "journal": "nature",
        "panels": [
            {"kind": "embedding", "data": "cells.csv", "x": "umap1", "y": "umap2", "group": "cell_type", "hero": True, "title": "Cortical nuclei"},
            {"kind": "volcano", "data": "genes.csv", "x": "log2fc", "p": "padj", "names": "gene", "title": "Microglia, disease against control"},
            {"kind": "dotplot", "data": "markers.csv", "rows": "gene", "cols": "cell_type", "color": "mean_expression", "size": "percent", "color_label": "Mean expression", "size_label": "% of nuclei"},
            {"kind": "heatmap", "data": "program.csv", "scale": "row", "cluster": "rows", "mark": ["Apoe", "Trem2", "Spp1", "P2ry12", "Tmem119"], "col_groups": ["Control"] * 6 + ["Disease"] * 6, "label": "Expression"},
            {"kind": "stack", "data": "composition.csv", "sample": "donor", "part": "cell_type", "value": "nuclei", "y_label": "Nuclei (%)"},
        ],
    }
    return spec, {
        "cells.csv": _tidy(umap1=xs, umap2=ys, cell_type=kinds),
        "genes.csv": {"gene": genes, "log2fc": [round(float(v), 4) for v in fold], "padj": [float(f"{v:.3g}") for v in padj]},
        "markers.csv": _tidy(gene=[m for m in markers for _ in types], cell_type=list(types) * 7, mean_expression=level.ravel(), percent=share.ravel()),
        "program.csv": {"gene": names, **{f"S{i + 1}": program[:, i].round(3).tolist() for i in range(12)}},
        "composition.csv": _tidy(donor=[m[0] for m in mix], cell_type=[m[1] for m in mix], nuclei=[m[2] for m in mix]),
    }


def _microbiology() -> tuple[dict[str, Any], Tables]:
    rng = np.random.default_rng(3)
    t = np.linspace(0, 48, 17)
    strains = {"Wild type": (1.0, 14, 0.35), "ΔrpoS": (0.66, 18, 0.30), "ΔrpoS + pRpoS": (0.95, 15, 0.33)}
    growth = [(h, k, r + 1, top / (1 + np.exp(-rate * (h - lag))) + rng.normal(0, 0.03)) for k, (top, lag, rate) in strains.items() for r in range(6) for h in t]
    thick = [(k, v) for k, m in zip(strains, (42, 27.6, 40), strict=True) for v in rng.normal(m, 5, 24)]
    curli = rng.normal(32, 8, 60)
    linked = 14 + 0.86 * curli + rng.normal(0, 4.6, 60)
    level = [(k, v) for k, m in zip(strains, (4.1, 2.4, 3.8), strict=True) for v in rng.normal(m, 0.32, 4)]
    doses = np.logspace(-3, 2, 9)
    kill = [(d, c, r + 1, top / (1 + (e / d) ** 1.1) + rng.normal(0, 4)) for c, e, top in (("Compound 1", 0.2, 100), ("Compound 2", 6, 92)) for r in range(3) for d in doses]
    steps = [
        {"icon": "bacteria", "label": "Grow", "detail": "three strains", "then": "24 h"},
        {"icon": "dish", "label": "Seed biofilm", "detail": "flow cells"},
        {"icon": "microscope", "label": "Image", "detail": "confocal stacks"},
        {"icon": "chart", "label": "Quantify", "detail": "thickness, curli"},
    ]
    spec = {
        "takeaway": "Losing RpoS thins the biofilm by a third",
        "journal": "nature",
        "control": "Wild type",
        "panels": [
            {"kind": "schematic", "steps": steps},
            {"kind": "lines", "data": "growth.csv", "x": "hours", "y": "biomass", "group": "strain", "x_label": "Time", "x_unit": "h", "y_label": "Biomass", "unit": "OD$_{595}$", "title": "Biofilm growth", "n_of": "cultures"},
            {"kind": "groups", "data": "thickness.csv", "group": "strain", "value": "thickness", "y_label": "Biofilm thickness", "unit": "µm", "compare": "Wild type", "title": "Thickness at 24 h", "n_of": "fields of view"},
            {"kind": "scatter", "data": "curli.csv", "x": "curli", "y": "thickness", "fit": True, "x_label": "Curli intensity", "x_unit": "a.u.", "y_label": "Thickness", "unit": "µm", "title": "Curli predicts thickness"},
            {"kind": "bars", "data": "curli_level.csv", "name": "strain", "value": "curli", "y_label": "Curli", "unit": "a.u.", "compare": "Wild type", "n_of": "cultures"},
            {"kind": "dose", "data": "dose.csv", "dose": "dose", "response": "inhibition", "group": "compound", "dose_unit": "µM", "y_label": "Inhibition", "unit": "%", "potency": "IC50"},
        ],
    }
    return spec, {
        "growth.csv": _tidy(hours=[g[0] for g in growth], strain=[g[1] for g in growth], replicate=[g[2] for g in growth], biomass=[g[3] for g in growth]),
        "thickness.csv": _tidy(strain=[v[0] for v in thick], thickness=[v[1] for v in thick]),
        "curli.csv": _tidy(curli=curli, thickness=linked),
        "curli_level.csv": _tidy(strain=[v[0] for v in level], curli=[v[1] for v in level]),
        "dose.csv": _tidy(dose=[k[0] for k in kill], compound=[k[1] for k in kill], replicate=[k[2] for k in kill], inhibition=[k[3] for k in kill]),
    }


def _clinical() -> tuple[dict[str, Any], Tables]:
    rng = np.random.default_rng(11)
    n = 412
    arm = np.where(rng.permutation(n) < n // 2, "Treatment", "Placebo")
    time = rng.exponential(np.where(arm == "Treatment", 34.0, 19.0))
    leave = rng.uniform(14, 36, n)
    weeks = np.arange(0, 25, 4)
    marker = [(w, a, 48 * np.exp(-w / tau) + floor + rng.normal(0, 5)) for a, tau, floor in (("Treatment", 7, 12), ("Placebo", 60, 6)) for _ in range(40) for w in weeks]
    rows = [("Age < 65", 0.52, 0.38, 0.71, 228), ("Age ≥ 65", 0.63, 0.44, 0.90, 184), ("Female", 0.55, 0.39, 0.78, 198), ("Male", 0.58, 0.42, 0.80, 214),
            ("Stage II", 0.49, 0.32, 0.75, 170), ("Stage III", 0.61, 0.46, 0.81, 242), ("Prior therapy", 0.78, 0.53, 1.15, 121), ("Overall", 0.57, 0.45, 0.72, 412)]  # fmt: skip
    change = [(a, v) for a, m, s in (("Treatment", -38, 21), ("Placebo", -4, 20)) for v in rng.normal(m, s, 60)]
    events = {"Fatigue": (31, 24), "Nausea": (27, 15), "Rash": (18, 6), "Diarrhea": (15, 11), "Headache": (12, 13)}
    spec = {
        "takeaway": "Treatment nearly halves the risk of progression",
        "look": "ember",
        "journal": "nature",
        "control": "Placebo",
        "panels": [
            {"kind": "survival", "data": "survival.csv", "time": "months", "event": "event", "group": "arm", "x_label": "Time", "x_unit": "months", "y_label": "Progression-free survival (%)", "title": "Primary endpoint", "hero": True},
            {"kind": "forest", "data": "subgroups.csv", "name": "subgroup", "estimate": "hr", "low": "low", "high": "high", "n": "n", "effect_label": "Hazard ratio", "log": True, "favors": ["Favors treatment", "Favors placebo"], "title": "Prespecified subgroups"},
            {"kind": "lines", "data": "biomarker.csv", "x": "week", "y": "ctdna", "group": "arm", "x_label": "Week", "y_label": "ctDNA", "unit": "copies per ml", "title": "Circulating tumor DNA", "n_of": "patients"},
            {"kind": "groups", "data": "response.csv", "group": "arm", "value": "change", "compare": True, "reference": 0, "y_label": "Change in target lesions", "unit": "%", "title": "Best response", "n_of": "patients"},
            {"kind": "bars", "data": "events.csv", "name": "event", "group": "arm", "value": "percent", "y_label": "Patients", "unit": "%", "title": "Adverse events"},
        ],
    }
    return spec, {
        "survival.csv": _tidy(months=np.minimum(time, leave), event=(time <= leave).astype(int), arm=arm.tolist()),
        "subgroups.csv": _tidy(subgroup=[r[0] for r in rows], hr=[r[1] for r in rows], low=[r[2] for r in rows], high=[r[3] for r in rows], n=[r[4] for r in rows]),
        "biomarker.csv": _tidy(week=[m[0] for m in marker], arm=[m[1] for m in marker], ctdna=[max(0.0, m[2]) for m in marker]),
        "response.csv": _tidy(arm=[c[0] for c in change], change=[max(-100.0, c[1]) for c in change]),
        "events.csv": _tidy(event=[e for e in events for _ in "ab"], arm=["Treatment", "Placebo"] * 5, percent=[v for pair in events.values() for v in pair]),
    }


def _imaging() -> tuple[dict[str, Any], Tables]:
    rng = np.random.default_rng(21)

    def tissue(seed: int, load: float) -> np.ndarray:
        """Nuclei, a fibrous cytoplasm and bright puncta as an RGB fluorescence image."""
        r = np.random.default_rng(seed)
        m = 420
        yy, xx = np.mgrid[0:m, 0:m].astype(float)
        nuclei, body, spots = np.zeros((m, m)), np.zeros((m, m)), np.zeros((m, m))
        centres: list[tuple[float, float]] = []
        while len(centres) < 17:
            c = r.uniform(18, m - 18, 2)
            if all(np.hypot(*(c - q)) > 74 for q in centres):
                centres.append(tuple(c))
        # Filaments: the level lines of slowly varying noise, so they run, bend and merge.
        ridge = np.zeros((m, m))
        for _ in range(3):
            a = r.uniform(0, np.pi)
            drift = 9.0 * _smooth(r.normal(0, 1, (m, m)), 26) + 2.2 * _smooth(r.normal(0, 1, (m, m)), 9)
            ridge = np.maximum(ridge, r.uniform(0.6, 1.0) * np.abs(np.cos((xx * np.cos(a) + yy * np.sin(a)) / 4.6 + drift)) ** 9)
        for cx, cy in centres:
            a, ra, rb = r.uniform(0, np.pi), r.uniform(15, 20), r.uniform(11, 15)
            u, v = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a), -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
            d = np.hypot(u / ra, v / rb)
            nuclei = np.maximum(nuclei, r.uniform(0.75, 1.0) / (1 + np.exp((d - 1) * 14)))
            reach = np.hypot(u / (ra * 2.5), v / (rb * 2.6)) * (1 + 0.16 * np.sin(3 * np.arctan2(v, u) + r.uniform(0, 6)))
            body = np.maximum(body, 0.95 / (1 + np.exp((reach - 1) * 7)) * (1 - 0.55 / (1 + np.exp((d - 1.05) * 10))))
            for _ in range(r.poisson(load)):
                q, w = r.uniform(0, 2 * np.pi), r.uniform(1.25, 2.1)
                sx, sy = cx + w * ra * np.cos(q), cy + w * rb * np.sin(q)
                spots += r.uniform(0.6, 1.2) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * r.uniform(1.3, 2.4) ** 2))
        fibre = body * (0.24 + 0.90 * ridge)
        rgb = nuclei[..., None] * [0.16, 0.42, 1.0] + fibre[..., None] * [0.05, 0.62, 0.50] + np.clip(spots, 0, 1.2)[..., None] * [1.0, 0.30, 0.52]
        return np.clip(rgb + r.normal(0.012, 0.012, (m, m, 1)), 0, 1).round(2)

    minutes = np.arange(0, 61, 5)
    trace = [(t, c, max(0.0, top * (1 - np.exp(-t / tau)) + 3 + rng.normal(0, 1.5))) for c, top, tau in (("Vehicle", 5, 20), ("Bafilomycin", 26, 18)) for _ in range(12) for t in minutes]
    puncta = [(c, max(0.0, v)) for c, m, s in (("Vehicle", 7, 2.4), ("Bafilomycin", 25, 5.5), ("Washout", 11, 3.4)) for v in rng.normal(m, s, 46)]
    size = [(c, v) for c, m, s in (("Vehicle", 0.42, 0.09), ("Bafilomycin", 0.71, 0.14), ("Washout", 0.50, 0.10)) for v in rng.normal(m, s, 300) if v > 0]
    spec = {
        "takeaway": "Blocking acidification traps autophagosomes around the nucleus",
        "look": "orchid",
        "journal": "science",
        "control": "Vehicle",
        "panels": [
            {"kind": "field", "data": "vehicle.npy", "pixel": 0.18, "x_unit": "µm", "title": "Vehicle"},
            {"kind": "field", "data": "bafilomycin.npy", "pixel": 0.18, "x_unit": "µm", "zoom": [44, 62, 6, 24], "title": "Bafilomycin"},
            {"kind": "groups", "data": "puncta.csv", "group": "condition", "value": "puncta", "compare": "Vehicle", "y_label": "Puncta per cell", "title": "Count", "n_of": "cells"},
            {"kind": "lines", "data": "timecourse.csv", "x": "minutes", "y": "puncta", "group": "condition", "x_label": "Time", "x_unit": "min", "y_label": "Puncta per cell", "title": "Onset", "n_of": "cells"},
            {"kind": "ridges", "data": "diameter.csv", "group": "condition", "value": "diameter", "x_label": "Punctum diameter", "x_unit": "µm", "title": "Size"},
        ],
    }
    return spec, {
        "vehicle.npy": tissue(6, 3.0),
        "bafilomycin.npy": tissue(9, 17.0),
        "puncta.csv": _tidy(condition=[p[0] for p in puncta], puncta=[p[1] for p in puncta]),
        "timecourse.csv": _tidy(minutes=[p[0] for p in trace], condition=[p[1] for p in trace], puncta=[p[2] for p in trace]),
        "diameter.csv": _tidy(condition=[p[0] for p in size], diameter=[p[1] for p in size]),
    }


def _materials() -> tuple[dict[str, Any], Tables]:
    rng = np.random.default_rng(2)
    x, y = np.linspace(-1.5, 1.2, 120), np.linspace(-0.35, 2.0, 120)
    gx, gy = np.meshgrid(x, y)
    terms = [(-200, -1, 0, -10, 1, 0), (-100, -1, 0, -10, 0, 0.5), (-170, -6.5, 11, -6.5, -0.5, 1.5), (15, 0.7, 0.6, 0.7, -1, 1)]
    z = sum(k * np.exp(a * (gx - u) ** 2 + b * (gx - u) * (gy - v) + c * (gy - v) ** 2) for k, a, b, c, u, v in terms)
    true = rng.normal(-1.2, 0.8, 3000)
    m = 160
    qx, qy = np.meshgrid(np.linspace(0, 8, m), np.linspace(0, 8, m))
    height = rng.normal(0, 0.03, (m, m))
    for cx, cy, s, h in zip(rng.uniform(0, 8, 60), rng.uniform(0, 8, 60), rng.uniform(0.15, 0.7, 60), rng.uniform(0.3, 1, 60), strict=True):
        height += h * np.exp(-((qx - cx) ** 2 + (qy - cy) ** 2) / (2 * s * s))
    e = np.linspace(0, 10, 240)
    temps = (100, 200, 300, 400, 500, 600)
    spectra = {f"{k} K": np.exp(-((e - 4 - 0.004 * k) ** 2) / 0.08) * (1 - k / 900) + 0.5 * np.exp(-((e - 6.5) ** 2) / 0.2) * k / 600 + rng.normal(0, 0.006, e.size) for k in temps}
    metals = [("Pt(111)", 0.42, 0.31, 0.55, 20), ("Pd(111)", 0.18, -0.04, 0.39, 12), ("Rh(111)", -0.31, -0.49, -0.12, 15), ("Ni(111)", 0.05, -0.15, 0.24, 9), ("Cu(111)", 0.27, 0.11, 0.42, 14)]
    spec = {
        "takeaway": "The reaction crosses two barriers on its way to the product",
        "look": "mineral",
        "journal": "science",
        "note": "Panel A is the Müller–Brown model potential",
        "panels": [
            {"kind": "surface", "data": "energy.npy", "x": x.round(4).tolist(), "y": y.round(4).tolist(), "cap": 60, "label": "Energy", "unit": "a.u.", "x_label": "Reaction coordinate 1", "y_label": "Reaction coordinate 2", "hero": True, "title": "Potential energy surface",
             "path": [[-0.558, 1.442], [-0.70, 1.12], [-0.82, 0.62], [-0.50, 0.42], [-0.05, 0.467], [0.21, 0.29], [0.45, 0.10], [0.623, 0.028]],
             "marks": [[-0.558, 1.442, "Reactant"], [-0.05, 0.467, "Intermediate"], [0.623, 0.028, "Product"]]},
            {"kind": "scatter", "data": "parity.csv", "x": "dft", "y": "model", "identity": True, "x_label": "DFT energy", "x_unit": "eV", "y_label": "Predicted energy", "unit": "eV", "title": "Model against DFT"},
            {"kind": "ridges", "x": e.round(3).tolist(), "curves": {k: v.round(4).tolist() for k, v in spectra.items()}, "x_label": "Energy", "x_unit": "eV", "title": "Spectra on heating"},
            {"kind": "field", "data": "topography.npy", "pixel": 0.05, "x_unit": "µm", "label": "Height", "unit": "nm", "zoom": [1.0, 2.8, 5.0, 6.8], "title": "Surface topography"},
            {"kind": "forest", "data": "barriers.csv", "name": "surface", "estimate": "shift", "low": "low", "high": "high", "n": "n", "effect_label": "Shift in barrier (eV)", "favors": ["Faster", "Slower"], "title": "Barrier by metal"},
        ],
    }  # fmt: skip
    return spec, {
        "energy.npy": z.round(3),
        "parity.csv": _tidy(dft=true, model=true + rng.normal(0, 0.07, true.size)),
        "topography.npy": height.round(4),
        "barriers.csv": _tidy(surface=[r[0] for r in metals], shift=[r[1] for r in metals], low=[r[2] for r in metals], high=[r[3] for r in metals], n=[r[4] for r in metals]),
    }


def _ml() -> tuple[dict[str, Any], Tables]:
    rng = np.random.default_rng(8)
    batch = np.arange(1, 41)
    curves = []
    for name, rate, top in (("Active learning", 0.115, 95), ("Bayesian optimization", 0.065, 88), ("Random", 0.035, 70)):
        for run in range(8):
            y = 28 + (top - 28) * (1 - np.exp(-batch * rate * rng.uniform(0.62, 1.4))) + np.cumsum(rng.normal(0, 0.25, 40))
            curves += [(b, name, run + 1, v) for b, v in zip(batch, np.maximum.accumulate(y), strict=True)]
    films = [(k, v) for k, m, s in (("Random", 41, 9), ("Bayesian optimization", 60, 8), ("Active learning", 77, 7)) for v in rng.normal(m, s, 70)]
    true = rng.normal(1.8, 0.45, 420)
    angle = rng.uniform(0, 1, 900)
    latent = np.stack([np.cos(angle * 5) * (2 + angle * 2), np.sin(angle * 5) * (2 + angle * 2)], 1) + rng.normal(0, 0.32, (900, 2))
    steps = [
        {"icon": "robot", "label": "Synthesize", "detail": "96 films per day", "then": "4 h"},
        {"icon": "beam", "label": "Characterize", "detail": "XRD and optical", "then": "20 min"},
        {"icon": "database", "label": "Record", "detail": "open data store"},
        {"icon": "network", "label": "Learn", "detail": "deep ensemble"},
        {"icon": "chart", "label": "Choose", "detail": "expected improvement"},
    ]
    spec = {
        "takeaway": "Closing the loop finds better photoabsorbers in fewer batches",
        "look": "orchid",
        "journal": "nature",
        "control": "Random",
        "focus": ["Active learning"],
        "panels": [
            {"kind": "schematic", "steps": steps, "loop": "next batch, chosen without human input", "highlight": "Learn", "title": "The loop"},
            {"kind": "lines", "data": "campaigns.csv", "x": "batch", "y": "best", "group": "strategy", "x_label": "Batch", "y_label": "Best photocurrent", "unit": "% of limit", "n_of": "campaigns", "title": "Search efficiency", "hero": True},
            {"kind": "groups", "data": "films.csv", "group": "strategy", "value": "photocurrent", "compare": [["Bayesian optimization", "Active learning"]], "y_label": "Photocurrent", "unit": "% of limit", "n_of": "films", "title": "Final batches"},
            {"kind": "scatter", "data": "gap.csv", "x": "measured", "y": "predicted", "identity": True, "x_label": "Measured gap", "x_unit": "eV", "y_label": "Predicted gap", "unit": "eV", "title": "Held-out films"},
            {"kind": "embedding", "data": "latent.csv", "x": "z1", "y": "z2", "color": "gap", "color_label": "Band gap (eV)", "method": "PC", "title": "What the model learned"},
        ],
    }
    return spec, {
        "campaigns.csv": _tidy(batch=[c[0] for c in curves], strategy=[c[1] for c in curves], run=[c[2] for c in curves], best=[c[3] for c in curves]),
        "films.csv": _tidy(strategy=[f[0] for f in films], photocurrent=[f[1] for f in films]),
        "gap.csv": _tidy(measured=true, predicted=true + rng.normal(0, 0.08, true.size)),
        "latent.csv": _tidy(z1=latent[:, 0], z2=latent[:, 1], gap=1.1 + 1.4 * angle + rng.normal(0, 0.05, 900)),
    }


BLUEPRINTS: dict[str, tuple[str, Callable[[], tuple[dict[str, Any], Tables]]]] = {
    "omics": ("single-cell map, volcano, markers, clustered program, composition", _omics),
    "clinical": ("Kaplan–Meier, subgroup forest, biomarker course, response, adverse events", _clinical),
    "microbiology": ("workflow, growth curves, raincloud, correlation, replicates, dose response", _microbiology),
    "imaging": ("fluorescence images with a zoom, counts, time course, size distributions", _imaging),
    "materials": ("3-D energy surface with a path, parity, spectra, topography, effects", _materials),
    "ml": ("closed-loop schematic, search curves, distributions, parity, latent map", _ml),
}


def _get(name: str) -> tuple[dict[str, Any], Tables]:
    if name not in BLUEPRINTS:
        raise fail(f"No blueprint named {name!r}.", f"Use one of: {', '.join(BLUEPRINTS)}.", "unknown_blueprint")
    spec, files = BLUEPRINTS[name][1]()
    spec["note"] = f"{spec['note']}. {NOTE}" if spec.get("note") else NOTE
    return spec, files


def blueprint(name: str) -> dict[str, Any]:
    """The plate's spec with its data inside, ready for ``compose(spec)``."""
    spec, files = _get(name)
    for panel in spec["panels"]:
        if (src := panel.get("data")) in files:
            table = files[src]
            if isinstance(table, dict):
                panel["data"] = table
            else:
                del panel["data"]
                panel["values"] = table.tolist()
    return spec


def scaffold(name: str, folder: str | Path) -> list[Path]:
    """Write ``plate.json`` and its data files into ``folder``; nothing is overwritten."""
    spec, files = _get(name)
    root = Path(folder).expanduser()
    taken = [f for f in ("plate.json", *files) if (root / f).exists()]
    if taken:
        raise fail(f"{root / taken[0]} already exists.", "Choose an empty folder; a blueprint never overwrites files.", "file_exists")
    root.mkdir(parents=True, exist_ok=True)
    out = [root / "plate.json"]
    out[0].write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for file, table in files.items():
        path = root / file
        if isinstance(table, dict):
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(table)
                w.writerows(zip(*table.values(), strict=True))
        else:
            np.save(path, np.asarray(table, np.float32))
        out.append(path)
    return out
