"""mintmatter prototype gallery — 9 multi-journal, multi-style chemistry & materials plates.

Demonstrates:
1. 01_nature_perovskite_4panel.png   — Nature (`prism`, 2×2): VESTA/ChimeraX 2×2×1 α-CsPbI₃ supercell + HRTEM/FFT + DFT bands/pDOS + Rietveld XRD
2. 02_jacs_catalysis_with_molecule.png — JACS (`monograph` ivory, (a)/(b)/(c)): ACS-1996 Ni–Fe–N₆ dual-atom site + OER profile + volcano
3. 03_adv_mater_battery_4panel.png   — Advanced Materials (`folio`, 2×2): Li–Si hull + Li–P–S ternary + IUPAC CV + 1:1 Nyquist EIS
4. 04_science_xps_and_mlip.png       — Science (`paper`, A/B): Ti 2p XPS + MLIP parity w/ residual inset
5. 05_nature_chem_iconic_molecules.png — Nature Chemistry (`editorial` serif): ACS-1996 Oseltamivir (wedges, hashes, pharmacophore ribbons) + ChimeraX 3D Caffeine
6. 06_vesta_chimerax_3d_materials.png — Advanced Materials (`nordic`, 3-col): VESTA O3-LiCoO₂ slabs + ChimeraX C₆₀ fullerene + CPK Caffeine w/ crevice AO
7. 07_obsidian_dark_presentation.png — Dark slide (`obsidian`): Dark-mode VESTA perovskite supercell + DFT bands/pDOS
8. 08_rsc_nordic_periodic_table.png  — RSC (`nordic`): 18-column elemental bulk modulus periodic table
9. 09_journal_transform_comparison.png — Exact same 2 panels transformed across Nature → JACS → Science → PRB/APS
10. Console audit demo: 10-rule ``check_matter()`` catching 6 domain flaws on a raw Matplotlib figure.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

import mintmatter as mm

OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _gauss(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _voigt_approx(x: np.ndarray, mu: float, w: float, amp: float, eta: float = 0.35) -> np.ndarray:
    g = np.exp(-np.log(2.0) * ((x - mu) / w) ** 2)
    l = 1.0 / (1.0 + ((x - mu) / w) ** 2)
    return amp * ((1.0 - eta) * g + eta * l)


# --------------------------------------------------------------------------- #
# Reusable Iconic Structure & Analytical Panel Builders
# --------------------------------------------------------------------------- #
def make_perovskite_crystal(*, height_mm: float = 64.0) -> object:
    """Iconic VESTA + ChimeraX α-CsPbI₃: 8 corner-sharing PbI₆ octahedra framing a central Cs⁺ cage."""
    sup = mm.build_perovskite_supercell(a=6.29, centered_cage=True)
    return mm.crystal(
        sup["coords"],
        sup["symbols"],
        cell=sup["cell"],
        bonds=(),  # pure VESTA polyhedral mode: cut-glass octahedra without cluttered internal sticks
        polyhedra=sup["polyhedra"],
        azim=24.0,
        elev=18.0,
        render_style="vesta",
        radius_scale=0.60,
        ao_strength=0.44,
        silhouette_strength=0.84,
        formula_box="α-CsPbI₃ (Pm-3m)\na = 6.29 Å · Cs⁺ cage",
        legend_items=[("Cs", "Cs⁺ (A-site)"), ("Pb", "Pb (octahedra)"), ("I", "I⁻ (corners)")],
        title="Eight corner-sharing PbI₆ octahedra enclose the central Cs⁺ cage",
        height_mm=height_mm,
    )


def make_perovskite_hrtem(*, height_mm: float = 64.0) -> object:
    """Synthetic [001] HRTEM atomic-column micrograph with live 2D FFT inset."""
    rng = np.random.default_rng(7)
    n = 256
    nm_per_px = 0.032
    yy, xx = np.mgrid[0:n, 0:n]
    theta = np.deg2rad(11.0)
    u = (xx - n / 2) * np.cos(theta) + (yy - n / 2) * np.sin(theta)
    v = -(xx - n / 2) * np.sin(theta) + (yy - n / 2) * np.cos(theta)
    d_px = 0.629 / nm_per_px  # 6.29 Å = 0.629 nm
    cols_pb = (0.5 + 0.5 * np.cos(2 * np.pi * u / d_px)) * (0.5 + 0.5 * np.cos(2 * np.pi * v / d_px))
    cols_cs = (0.5 - 0.5 * np.cos(2 * np.pi * u / d_px)) * (0.5 - 0.5 * np.cos(2 * np.pi * v / d_px))
    env = 0.72 + 0.28 * np.exp(-((xx - n * 0.45) ** 2 + (yy - n * 0.48) ** 2) / (2.0 * (n * 0.48) ** 2))
    img = env * (0.14 + 0.72 * (cols_pb ** 1.35) + 0.34 * (cols_cs ** 1.5)) + rng.normal(0.0, 0.032, (n, n))
    img = np.clip(img, 0.0, 1.0)
    x0, y0 = 36.0, 74.0
    x1, y1 = x0 + 4 * d_px * np.cos(theta), y0 - 4 * d_px * np.sin(theta)
    return mm.micrograph(
        img,
        nm_per_px=nm_per_px,
        scalebar_nm=2.0,
        cmap="gray",
        d_spacing=((x0, y0), (x1, y1), "4×d₁₀₀ = 2.52 nm"),
        fft_inset=True,
        fft_label="FFT [001]",
        title="[001] HRTEM resolves 6.29 Å (100) fringes with single-crystal FFT",
        height_mm=height_mm,
    )


def make_perovskite_bands(*, height_mm: float = 64.0) -> object:
    k = np.linspace(0.0, 4.0, 260)
    vb1 = -0.02 - 1.45 * np.cos(np.pi * (k - 3.0) / 1.5) ** 2 - 0.25 * np.sin(np.pi * k) ** 2
    vb1 = vb1 - np.max(vb1)
    vb2 = -0.75 - 1.10 * np.sin(np.pi * k / 2.0) ** 2 - 0.35 * np.cos(np.pi * k / 1.2)
    vb3 = -1.35 - 0.85 * np.cos(np.pi * k / 1.4) ** 2 - 0.45 * np.sin(np.pi * k / 2.2)
    vb4 = -2.05 - 0.55 * np.cos(np.pi * k / 0.9) ** 2
    cb1 = 1.73 + 1.55 * (1.0 - np.exp(-1.8 * (k - 3.0) ** 2)) * (0.45 + 0.55 * np.sin(np.pi * k / 2.0) ** 2)
    cb1[np.argmin(np.abs(k - 3.0))] = 1.73
    cb2 = 2.65 + 0.65 * np.cos(np.pi * k / 1.1) ** 2 + 0.35 * np.sin(np.pi * k / 1.8)
    cb3 = 3.15 + 0.55 * np.sin(np.pi * k / 0.85) ** 2
    bands = np.vstack([vb4, vb3, vb2, vb1, cb1, cb2, cb3])
    e_grid = np.linspace(-3.4, 4.4, 300)
    dos_i = _gauss(e_grid, -1.65, 0.72, 1.0) + _gauss(e_grid, -0.55, 0.42, 0.65)
    dos_i[e_grid > 0.02] = 0.0
    dos_pbs = _gauss(e_grid, -0.45, 0.38, 0.22) + _gauss(e_grid, -2.55, 0.45, 0.16)
    dos_pbs[e_grid > 0.02] = 0.0
    dos_pbp = _gauss(e_grid, 2.75, 0.68, 0.85) + _gauss(e_grid, 3.65, 0.45, 0.55)
    dos_pbp[e_grid < 1.70] = 0.0
    return mm.band_dos(
        k, bands, k_ticks=[(0.0, "Γ"), (1.0, "X"), (2.0, "M"), (3.0, "R"), (4.0, "Γ")],
        dos_energy=e_grid,
        pdos={"I 5p": dos_i, "Pb 6s": dos_pbs, "Pb 6p": dos_pbp},
        band_gap=(3.0, 0.0, 1.73, "E_g = 1.73 eV\n(direct at R)"), ylim=(-3.3, 4.4),
        title="Direct 1.73 eV gap at R with I 5p / Pb 6p band edges",
        height_mm=height_mm,
    )


def make_perovskite_rietveld(*, height_mm: float = 64.0) -> object:
    rng = np.random.default_rng(11)
    tt = np.linspace(8.5, 46.0, 1200)
    peaks = [
        (14.08, 96.0, "(100)"), (19.96, 49.0, "(110)"), (24.52, 26.0, "(111)"),
        (28.38, 84.0, "(200)"), (31.82, 34.0, "(210)"), (34.96, 44.0, "(211)"),
        (40.62, 22.0, "(220)"), (43.22, 31.0, "(300)"),
    ]
    y_calc = 1.6 + 1.8 * np.exp(-(tt - 8.5) / 14.0)
    for pos, amp, _ in peaks:
        y_calc += _voigt_approx(tt, pos, 0.22, amp, eta=0.35)
    impurity = _voigt_approx(tt, 12.78, 0.26, 12.5, eta=0.3)
    y_obs = np.clip(y_calc + impurity + rng.normal(0.0, 0.7, tt.size), 0.0, None)
    return mm.xrd(
        tt, y_obs, calculated=y_calc, radiation="Cu Kα (λ = 1.5406 Å)",
        reference_sticks=[(p[0], p[1]) for p in peaks],
        reference_label="α-CsPbI₃ (Pm-3m)",
        peaks=[(p[0], p[2]) for p in peaks],
        impurity_peaks=[(12.78, "δ-phase")],
        gof={"R_wp": 4.2, "χ²": 1.38},
        title="Rietveld fit confirms Pm-3m phase (R_wp = 4.2%) with trace δ-phase",
        height_mm=height_mm,
    )


def make_dual_atom_molecule(*, height_mm: float = 64.0) -> object:
    """Exact 120° hexagonal ACS-1996 Ni–Fe–N₆ graphene dual-atom site with RDKit highlight ribbons."""
    data = mm.build_dual_atom_ni_fe_n6_data()
    return mm.molecule(
        data["atoms"],
        data["bonds"],
        highlight_regions=[
            ([0, 1, 2, 3, 4, 5, 6, 7], "#0F766E", "Ni–Fe–N₆ core"),
            ([1, 30, 31], "#C85A32", "*OOH intermediate"),
        ],
        formula_box="Ni–Fe–N₆ / graphene\nd(Ni–Fe) = 2.30 Å",
        title="Dual-atom Ni–Fe–N₆ active site geometry",
        height_mm=height_mm,
    )


def make_oseltamivir_2d(*, height_mm: float = 66.0) -> object:
    """Exact ACS-1996 2D Oseltamivir (Tamiflu) with beveled C=C, mitered C=O, solid/hashed wedges & stacked N/H."""
    data = mm.build_oseltamivir_2d_data()
    return mm.molecule(
        data["atoms"],
        data["bonds"],
        highlight_regions=[
            ([11, 12, 13, 14, 15, 16], "#0F766E", "Lipophilic 3-pentyloxy pocket"),
            ([3, 17, 18, 19, 4, 21], "#B84A27", "H-bond & salt-bridge triad"),
        ],
        formula_box="Oseltamivir (3R,4R,5S)\nC₁₆H₂₈N₂O₄ · ACS-1996",
        title="ACS-1996 2D stereochemistry with beveled rings & pharmacophores",
        height_mm=height_mm,
    )


def make_ti_xps(*, height_mm: float = 66.0) -> object:
    rng = np.random.default_rng(19)
    be = np.linspace(454.5, 468.0, 420)
    ti4_32 = _voigt_approx(be, 458.6, 0.56, 86.0, eta=0.30)
    ti4_12 = _voigt_approx(be, 464.3, 0.72, 43.0, eta=0.35)
    ti3_32 = _voigt_approx(be, 457.0, 0.62, 21.0, eta=0.35)
    ti3_12 = _voigt_approx(be, 462.7, 0.78, 10.5, eta=0.40)
    total_sig = ti4_32 + ti4_12 + ti3_32 + ti3_12
    cum = np.cumsum(total_sig)
    bg = 4.5 + 11.5 * (cum / max(float(cum[-1]), 1e-6))
    y_obs = bg + total_sig + rng.normal(0.0, 1.15, be.size)
    return mm.xps(
        be, y_obs, bg,
        components={"Ti⁴⁺": ti4_32 + ti4_12, "Ti³⁺ (O vac.)": ti3_32 + ti3_12},
        calibration="C 1s = 284.8 eV",
        doublet_splitting=(458.6, 464.3, "ΔE = 5.7 eV (2:1)"),
        peak_labels=[(458.6, "Ti⁴⁺ 2p₃/₂", 0), (464.3, "Ti⁴⁺ 2p₁/₂", 0), (456.8, "Ti³⁺", 1)],
        core_level="Ti 2p",
        title="Ti 2p deconvolution quantifies 22% surface Ti³⁺ defect states",
        height_mm=height_mm,
    )


def make_mlip_parity(*, height_mm: float = 66.0) -> object:
    rng = np.random.default_rng(42)
    f_dft = np.clip(rng.normal(0.0, 1.35, 4000), -4.5, 4.5)
    f_mlip = f_dft + rng.normal(0.0, 0.024, 4000) + rng.normal(0.0, 0.012, 4000) * (np.abs(f_dft) > 2.5)
    return mm.parity(
        f_dft, f_mlip,
        xlabel="DFT atomic force (eV/Å)", ylabel="MLIP predicted force (eV/Å)",
        error_scale=1000.0, error_unit="meV/Å", show_residual_inset=True,
        title="Force predictions track DFT within 20 meV/Å MAE",
        height_mm=height_mm,
    )


# --------------------------------------------------------------------------- #
# 9 Multi-Journal & Multi-Style Showcase Plates
# --------------------------------------------------------------------------- #
def build_01_nature_perovskite_4panel() -> tuple[Path, dict]:
    exp = mm.render(
        "α-CsPbI₃ combines cubic Pm-3m crystallinity with a direct 1.73 eV band gap",
        make_perovskite_crystal(),
        make_perovskite_hrtem(),
        make_perovskite_bands(),
        make_perovskite_rietveld(),
        journal="nature",
        columns="double",
        kicker="HALIDE PEROVSKITE CHARACTERIZATION",
        subtitle="VESTA-shaded α-CsPbI₃ cage, [001] HRTEM + live 2D FFT, DFT-PBE+SOC bands/pDOS, and Cu Kα Rietveld fit",
        source="Synthetic model data · mintmatter prototype (Nature double-column preset)",
    )
    out = OUT_DIR / "01_nature_perovskite_4panel.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_02_jacs_catalysis_with_molecule() -> tuple[Path, dict]:
    steps = ["* + H₂O", "*OH", "*O", "*OOH", "* + O₂"]
    pathways = {
        "RuO₂(110) benchmark": [0.00, -0.35, 0.12, 0.68, 0.00],
        "Ni–Fe–N₆ single-atom": [0.00, -0.10, 0.08, 0.34, 0.00],
    }
    p_rxn = mm.reaction_profile(
        steps, pathways, highlight="Ni–Fe–N₆ single-atom",
        rds=("Ni–Fe–N₆ single-atom", 2, "RDS\nΔG = +0.26 eV"),
        unit="eV", conditions="OER at U = 1.23 V vs. RHE, 298 K",
        title="Limiting barrier drops from 0.56 to 0.26 eV",
        height_mm=66.0,
    )
    desc = np.linspace(0.7, 2.3, 200)
    apex = 1.55
    volc_y = -0.30 - 0.85 * np.abs(desc - apex)
    catalysts = [
        (0.92, -0.84, "MnO₂", True), (1.18, -0.63, "IrO₂", True), (1.36, -0.47, "RuO₂", True),
        (1.56, -0.26, "Ni–Fe–N₆", True), (1.74, -0.48, "Co₃O₄", True),
        (1.98, -0.68, "NiO", False), (2.14, -0.82, "Fe₂O₃", False),
    ]
    p_volc = mm.volcano(
        desc, volc_y, catalysts, apex_x=apex,
        xlabel="Descriptor ΔG(*O) − ΔG(*OH) (eV)",
        ylabel="Negative overpotential −η_OER (V)",
        left_regime="Strong binding\n(*OOH limited)",
        right_regime="Weak binding\n(*OH limited)",
        highlight="Ni–Fe–N₆",
        title="Ni–Fe–N₆ sits at the OER volcano apex",
        height_mm=66.0,
    )

    exp = mm.render(
        "Dual-site Ni–Fe–N₆ stabilizes *OOH and halves the OER limiting barrier",
        make_dual_atom_molecule(height_mm=66.0),
        p_rxn,
        p_volc,
        layout=[["a", "b", "c"]],
        journal="jacs",
        columns="double",
        kicker="ELECTROCATALYSIS MECHANISM",
        subtitle="ACS-1996 active-site motif, DFT free-energy profile (U = 1.23 V vs. RHE), and OER activity volcano",
        source="Synthetic catalysis model · mintmatter prototype (JACS monograph preset)",
    )
    out = OUT_DIR / "02_jacs_catalysis_with_molecule.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_03_adv_mater_battery_4panel() -> tuple[Path, dict]:
    p_hull = mm.convex_hull(
        [0.0, 0.25, 0.50, 0.545, 0.62, 0.692, 0.786, 0.815, 0.88, 1.0],
        [0.0, -0.04, -0.21, -0.27, -0.19, -0.34, -0.38, -0.35, -0.14, 0.0],
        labels=["Si", "LiSi₃", "LiSi", "Li₁₂Si₇", "Li₁₃Si₈", "Li₉Si₄", "Li₁₅Si₄", "Li₂₂Si₅", "Li₇Si", "Li"],
        endmembers=("Si", "Li"), threshold_ev=0.05, highlight="Li₁₅Si₄",
        title="Li₁₅Si₄ anchors the 0 K Li–Si hull at −0.38 eV/atom",
        height_mm=64.0,
    )
    pts = [
        (1.0, 0.0, 0.0, "Li", True), (0.0, 1.0, 0.0, "P", True), (0.0, 0.0, 1.0, "S", True),
        (2 / 3, 0.0, 1 / 3, "Li₂S", True), (0.75, 0.25, 0.0, "Li₃P", True), (0.0, 2 / 7, 5 / 7, "P₂S₅", True),
        (3 / 8, 1 / 8, 4 / 8, "Li₃PS₄", True), (7 / 21, 3 / 21, 11 / 21, "Li₇P₃S₁₁", False), (0.50, 0.15, 0.35, "Li₁₀P₃S₇", False),
    ]
    ties = [(0, 3), (0, 4), (3, 4), (3, 6), (4, 6), (1, 4), (1, 6), (1, 5), (2, 5), (2, 6), (3, 2), (5, 6)]
    p_tern = mm.ternary(
        pts, corners=("Li", "P", "S"), tie_lines=ties,
        highlight_region=[(0.45, 0.10, 0.45), (0.28, 0.20, 0.52), (0.32, 0.10, 0.58)],
        highlight_label="Superionic\nglass window", highlight_point="Li₃PS₄",
        title="Li₃PS₄ sits on the Li₂S–P₂S₅ pseudo-binary tie-line",
        height_mm=64.0,
    )
    e_fwd = np.linspace(0.25, 1.15, 180)
    e_rev = np.linspace(1.15, 0.25, 180)
    e_loop = np.concatenate([e_fwd, e_rev])

    def _cv_j(amp: float, e_ox: float, e_red: float, cap: float) -> np.ndarray:
        jf = cap + _gauss(e_fwd, e_ox, 0.065, amp) - 0.15 * amp * np.exp(-((e_fwd - (e_ox + 0.18)) / 0.14) ** 2)
        jr = -cap - _gauss(e_rev, e_red, 0.065, amp) + 0.15 * amp * np.exp(-((e_rev - (e_red - 0.18)) / 0.14) ** 2)
        return np.concatenate([jf, jr])

    p_cv = mm.cv(
        {"Bare Ni foam": (e_loop, _cv_j(2.1, 0.78, 0.62, 0.16)), "Co-doped NiOOH": (e_loop, _cv_j(3.8, 0.73, 0.67, 0.24))},
        reference_electrode="vs. RHE", scan_rate="20 mV s⁻¹", electrolyte="1.0 M KOH",
        highlight="Co-doped NiOOH", arrow_indices=(60, 240), e_half=0.70,
        title="Co doping shrinks ΔE_p from 160 to 60 mV in IUPAC CV",
        height_mm=64.0,
    )
    freqs = np.logspace(4.5, -0.5, 42)
    omega = 2.0 * np.pi * freqs

    def _randles(rs: float, rct: float, cdl: float, sw: float) -> tuple[np.ndarray, np.ndarray]:
        zw = sw / np.sqrt(omega) * (1.0 - 1.0j)
        z = rs + 1.0 / (1.0 / (rct + zw) + 1.0j * omega * cdl)
        return z.real, z.imag

    rng = np.random.default_rng(77)
    z1_re, z1_im = _randles(3.2, 42.0, 2.2e-5, 0.75)
    z2_re, z2_im = _randles(3.0, 14.5, 3.8e-5, 0.55)
    idx_100 = int(np.argmin(np.abs(freqs - 100.0)))
    idx_1 = int(np.argmin(np.abs(freqs - 1.0)))
    idx_10k = int(np.argmin(np.abs(freqs - 1e4)))
    p_nyq = mm.nyquist(
        {
            "Bare Ni foam": (z1_re + rng.normal(0, 0.45, z1_re.size), -z1_im + rng.normal(0, 0.45, z1_im.size)),
            "Co-doped NiOOH": (z2_re + rng.normal(0, 0.25, z2_re.size), -z2_im + rng.normal(0, 0.25, z2_im.size)),
        },
        fits={"Bare Ni foam": (z1_re, -z1_im), "Co-doped NiOOH": (z2_re, -z2_im)},
        highlight="Co-doped NiOOH",
        freq_markers={
            "Bare Ni foam": [(float(z1_re[idx_100]), float(-z1_im[idx_100]), "100 Hz"), (float(z1_re[idx_1]), float(-z1_im[idx_1]), "1 Hz")],
            "Co-doped NiOOH": [(float(z2_re[idx_10k]), float(-z2_im[idx_10k]), "10 kHz")],
        },
        rct_summary=["R_ct: 42.0 → 14.5 Ω cm² (−65%)"],
        title="1:1 Nyquist EIS shows a 65% drop in charge-transfer resistance",
        height_mm=64.0,
    )
    exp = mm.render(
        "Phase-stable Li–P–S electrolytes and Co-doped NiOOH cut interfacial impedance by 65%",
        p_hull, p_tern, p_cv, p_nyq,
        journal="adv_mater",
        columns="double",
        kicker="SOLID-STATE BATTERY MATERIALS",
        subtitle="Thermodynamic hulls, ternary stability window, IUPAC voltammetry, and 1:1 Randles EIS",
        source="Synthetic energy-materials data · mintmatter prototype (Advanced Materials folio preset)",
    )
    out = OUT_DIR / "03_adv_mater_battery_4panel.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_04_science_xps_and_mlip() -> tuple[Path, dict]:
    exp = mm.render(
        "XPS confirms 22% surface Ti³⁺ defects while the MLIP matches DFT forces within 20 meV/Å",
        make_ti_xps(),
        make_mlip_parity(),
        journal="science",
        columns="full",
        kicker="SURFACE DEFECTS & MLIP VALIDATION",
        subtitle="Ti 2p Shirley deconvolution (C 1s = 284.8 eV) and 4,000 held-out atomic force components",
        source="Synthetic benchmark data · mintmatter prototype (Science full-width uppercase A/B preset)",
    )
    out = OUT_DIR / "04_science_xps_and_mlip.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_05_nature_chem_iconic_molecules() -> tuple[Path, dict]:
    """Iconic 2D ACS-1996 stereochemical molecule + ChimeraX AO/silhouette 3D ball-and-stick."""
    caf = mm.build_caffeine_3d()
    p_3d = mm.molecule3d(
        caf["coords"],
        caf["symbols"],
        bonds=caf["bonds"],
        azim=-24.0,
        elev=22.0,
        render_style="chimerax",
        radius_scale=0.62,
        bond_radius=0.145,
        ao_strength=0.46,
        silhouette_strength=0.92,
        formula_box="Caffeine (C₈H₁₀N₄O₂)\nChimeraX AO + silhouettes",
        legend_items=[("C", "C"), ("N", "N"), ("O", "O"), ("H", "H")],
        title="ChimeraX-style 3D ball-and-stick with ambient occlusion & silhouettes",
        height_mm=66.0,
    )
    exp = mm.render(
        "Pure-NumPy chemical rendering bridges ACS-1996 2D stereochemistry and ChimeraX 3D shading",
        make_oseltamivir_2d(height_mm=66.0),
        p_3d,
        journal="nature",
        style="editorial",
        columns="double",
        kicker="MOLECULAR STRUCTURE RENDERING",
        subtitle="Beveled ring double bonds, solid/hashed stereochemical wedges, pharmacophore ribbons, and ray-shaded AO conformers",
        source="Zero-dependency pure-NumPy engine · mintmatter prototype (editorial serif style)",
    )
    out = OUT_DIR / "05_nature_chem_iconic_molecules.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_06_vesta_chimerax_3d_materials() -> tuple[Path, dict]:
    """Three iconic 3D rendering styles side-by-side: VESTA polyhedra, ChimeraX cage, CPK space-filling."""
    lco = mm.build_layered_licoo2()
    p_lco = mm.crystal(
        lco["coords"],
        lco["symbols"],
        bonds=(),  # pure VESTA polyhedral mode: crisp edge-sharing CoO₆ slabs without cluttered interior sticks
        polyhedra=lco["polyhedra"],
        azim=18.0,
        elev=-78.0,
        render_style="vesta",
        radius_scale=0.60,
        ao_strength=0.42,
        silhouette_strength=0.82,
        show_cell=False,
        show_axes=True,
        formula_box="O3-LiCoO₂ (R-3m)\nLayered cathode slabs",
        legend_items=[("Co", "CoO₆ slabs"), ("O", "O"), ("Li", "Li⁺ gallery")],
        title="VESTA edge-sharing CoO₆ slabs & Li⁺ gallery",
        height_mm=68.0,
    )
    c60 = mm.build_c60_fullerene()
    p_c60 = mm.molecule3d(
        c60["coords"],
        c60["symbols"],
        bonds=c60["bonds"],
        azim=22.0,
        elev=16.0,
        render_style="chimerax",
        radius_scale=0.62,
        bond_radius=0.135,
        atom_colors={"C": "#1D7A8A"},
        ao_strength=0.54,
        silhouette_strength=0.92,
        formula_box="C₆₀ fullerene (I_h)\n60 atoms · 90 bonds",
        legend_items=[("C", "sp² carbon icosahedral cage")],
        title="ChimeraX AO & silhouette C₆₀ cage",
        height_mm=68.0,
    )
    caf = mm.build_caffeine_3d()
    p_cpk = mm.molecule3d(
        caf["coords"],
        caf["symbols"],
        bonds=caf["bonds"],
        azim=-24.0,
        elev=22.0,
        render_style="cpk",
        radius_scale=0.64,
        ao_strength=0.56,
        silhouette_strength=0.92,
        formula_box="Caffeine (CPK vdW)\nQuteMol/ChimeraX AO",
        legend_items=[("C", "C"), ("N", "N"), ("O", "O"), ("H", "H")],
        title="CPK van der Waals surface with crevice AO",
        height_mm=68.0,
    )
    exp = mm.render(
        "One Z-buffer engine spans VESTA polyhedra, ChimeraX silhouettes, and CPK surfaces",
        p_lco,
        p_c60,
        p_cpk,
        layout=[["a", "b", "c"]],
        journal="adv_mater",
        style="nordic",
        columns="double",
        kicker="3D STRUCTURE VISUALIZATION MODES",
        subtitle="Per-pixel Blinn-Phong lighting, multi-radius screen-space ambient occlusion, and depth-jump ink outlines",
        source="Exact analytical geometries · mintmatter prototype (nordic style)",
    )
    out = OUT_DIR / "06_vesta_chimerax_3d_materials.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_07_obsidian_dark_presentation() -> tuple[Path, dict]:
    """Dark keynote slide proving both 3D VESTA crystals and DFT bands adapt seamlessly to obsidian."""
    exp = mm.render(
        "Both 3D ray-shaded crystals and electronic structure panels adapt seamlessly to dark slides",
        make_perovskite_crystal(height_mm=66.0),
        make_perovskite_bands(height_mm=66.0),
        style="obsidian",
        kicker="DARK PRESENTATION THEME · OBSIDIAN",
        subtitle="Late-bound theme adaptation: identical crystal() and band_dos() panels rendered on #0D1513",
        source="Synthetic model data · mintmatter prototype (obsidian dark style)",
    )
    out = OUT_DIR / "07_obsidian_dark_presentation.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_08_rsc_nordic_periodic_table() -> tuple[Path, dict]:
    bulk_mod = {
        "Li": 11, "Be": 130, "B": 320, "C": 442, "Na": 6, "Mg": 45, "Al": 76, "Si": 100, "P": 11, "S": 8,
        "K": 3, "Ca": 17, "Sc": 57, "Ti": 110, "V": 160, "Cr": 160, "Mn": 120, "Fe": 170, "Co": 180,
        "Ni": 180, "Cu": 140, "Zn": 70, "Ga": 56, "Ge": 75, "As": 22, "Se": 8, "Rb": 3, "Sr": 12,
        "Y": 41, "Zr": 91, "Nb": 170, "Mo": 230, "Tc": 297, "Ru": 220, "Rh": 380, "Pd": 180, "Ag": 100,
        "Cd": 42, "In": 41, "Sn": 58, "Sb": 42, "Te": 65, "I": 8, "Cs": 2, "Ba": 10, "La": 28, "Ce": 22,
        "Pr": 29, "Nd": 32, "Sm": 38, "Eu": 8, "Gd": 38, "Tb": 39, "Dy": 41, "Ho": 40, "Er": 44, "Tm": 45,
        "Yb": 31, "Lu": 48, "Hf": 110, "Ta": 200, "W": 310, "Re": 370, "Os": 462, "Ir": 320, "Pt": 230,
        "Au": 180, "Tl": 43, "Pb": 46, "Bi": 31, "Th": 54, "U": 100,
    }
    p_pt = mm.periodic_table(
        bulk_mod, label="Bulk modulus K", unit="GPa",
        highlight=["Os", "C", "Rh", "Re"], vmin=0.0, vmax=470.0,
        title="Elemental bulk modulus peaks in the 5d platinum-group metals and diamond carbon",
        height_mm=88.0,
    )
    exp = mm.render(
        "Osmium (462 GPa) and diamond carbon (442 GPa) lead elemental incompressibility",
        p_pt,
        journal="rsc",
        columns="double",
        kicker="PERIODIC PROPERTY MAP",
        subtitle="Isothermal bulk modulus K (GPa) at ambient conditions; grey tiles denote gases or unmeasured actinides",
        source="Rounded reference values · mintmatter prototype (RSC nordic preset)",
    )
    out = OUT_DIR / "08_rsc_nordic_periodic_table.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_09_journal_transform_comparison() -> tuple[Path, dict]:
    """Render the EXACT same 2 Panel objects into Nature, JACS, Science, and PRB/APS."""
    p_xps = make_ti_xps(height_mm=60.0)
    p_xrd = make_perovskite_rietveld(height_mm=60.0)

    specs = [
        ("nature", "double", "NATURE PORTFOLIO (PRISM · LOWERCASE A, B · 183 MM)"),
        ("jacs", "double", "JACS / ACS (MONOGRAPH IVORY · (A), (B) · 177.8 MM)"),
        ("science", "full", "SCIENCE AAAS (PAPER · UPPERCASE A, B · 184 MM)"),
        ("prb", "double", "PRB / APS (EDITORIAL SERIF · (A), (B) · 178 MM)"),
    ]
    tmp_paths: list[Path] = []
    worst_rep: dict = {"ship": True, "issues": []}
    for j_name, cols, kick in specs:
        exp = mm.render(
            "One code path transforms the exact same panels across Nature, JACS, Science, and PRB",
            p_xps, p_xrd,
            journal=j_name, columns=cols, kicker=kick,
            source=f"journal='{j_name}' · identical Panel objects",
        )
        tp = OUT_DIR / f"_tmp_transform_{j_name}.png"
        exp.save(tp)
        rep = mm.check_matter(exp, width="slide")
        if not rep["ship"]:
            worst_rep = rep
        plt.close(exp.fig)
        tmp_paths.append(tp)

    imgs = [Image.open(p).convert("RGB") for p in tmp_paths]
    w_max = max(im.width for im in imgs)
    pad = 22
    h_tot = sum(im.height for im in imgs) + pad * (len(imgs) + 1)
    canvas = Image.new("RGB", (w_max + 2 * pad, h_tot), "#EAECE9")
    draw = ImageDraw.Draw(canvas)
    y = pad
    for im in imgs:
        x = (canvas.width - im.width) // 2
        canvas.paste(im, (x, y))
        draw.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline="#CBD2D9", width=2)
        y += im.height + pad

    out = OUT_DIR / "09_journal_transform_comparison.png"
    canvas.save(out)
    for p in tmp_paths:
        p.unlink(missing_ok=True)
    return out, worst_rep


def make_mof5_panel(*, height_mm: float = 66.0) -> object:
    mof = mm.build_mof5_cage(L=12.90)
    return mm.crystal(
        mof["coords"],
        mof["symbols"],
        cell=mof["cell"],
        bonds=mof["bonds"],
        polyhedra=mof["polyhedra"],
        ring_fills=mof["ring_fills"],
        pore_spheres=mof["pore_spheres"],
        azim=22.0,
        elev=16.0,
        perspective=0.10,
        render_style="vesta",
        radius_scale=0.58,
        bond_radius=0.135,
        ao_strength=0.42,
        shadow_strength=0.22,
        silhouette_strength=0.82,
        show_cell=False,
        show_axes=True,
        formula_box="MOF-5 · Zn₄O(BDC)₃\nFm-3m · pore Ø = 12.1 Å",
        legend_items=[("Zn", "Zn₄O clusters"), ("C", "BDC linkers"), ("Cs", "12 Å pore")],
        title="MOF-5 cubic cage encloses a 12.1 Å guest-accessible nanopore",
        height_mm=height_mm,
    )


def make_rubpy3_panel(*, height_mm: float = 66.0) -> object:
    ru = mm.build_rubpy3_3d()
    return mm.molecule3d(
        ru["coords"],
        ru["symbols"],
        bonds=ru["bonds"],
        ring_fills=ru["ring_fills"],
        azim=36.0,
        elev=28.0,
        perspective=0.12,
        render_style="chimerax",
        radius_scale=0.58,
        bond_radius=0.125,
        ao_strength=0.48,
        shadow_strength=0.26,
        silhouette_strength=0.90,
        formula_box="fac-[Ru(bpy)₃]²⁺ (D₃)\nd(Ru–N) = 2.06 Å",
        legend_items=[("Ru", "Ru²⁺"), ("N", "N"), ("C", "C"), ("H", "H")],
        title="Octahedral fac-[Ru(bpy)₃]²⁺ photoredox propeller",
        height_mm=height_mm,
    )


def build_10_nature_mof5_reticular_pore() -> tuple[Path, dict]:
    """Nature (`prism`) 2-panel reticular chemistry plate: 3D MOF-5 pore cage + 77 K N₂ BET isotherm."""
    p_rel = np.array([0.002, 0.006, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.48, 0.62, 0.76, 0.88, 0.96, 0.99])
    q_mof = 920.0 * (1.0 - np.exp(-p_rel / 0.018)) + 52.0 * p_rel + 18.0 * (p_rel ** 6)
    q_des = q_mof + 8.0 * np.exp(-((p_rel - 0.45) / 0.22) ** 2)
    q_ac = 310.0 * (1.0 - np.exp(-p_rel / 0.045)) + 45.0 * p_rel

    p_iso = mm.isotherm(
        p_rel,
        q_mof,
        uptake_des=q_des,
        comparison=("Activated carbon (355)", p_rel, q_ac),
        gas="N₂ (77 K)",
        series_label="MOF-5",
        bet_summary="Type-I microporous\nS_BET = 3,520 m² g⁻¹\nV_pore = 1.41 cm³ g⁻¹",
        title="Type-I N₂ isotherm confirms 3,520 m² g⁻¹ BET surface area",
        height_mm=66.0,
    )
    exp = mm.render(
        "MOF-5 combines a 12.1 Å open cubic pore with 3,520 m² g⁻¹ N₂ BET surface area",
        make_mof5_panel(height_mm=66.0),
        p_iso,
        journal="nature",
        columns="double",
        kicker="RETICULAR CHEMISTRY · POROUS FRAMEWORKS",
        subtitle="VESTA/ChimeraX Zn₄O(BDC)₃ cubic cage with central pore sphere and 77 K N₂ adsorption–desorption isotherm",
        source="Exact MOF-5 geometry & synthetic isotherm · mintmatter prototype (Nature prism preset)",
    )
    out = OUT_DIR / "10_nature_mof5_reticular_pore.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_11_jacs_photoredox_and_esp_map() -> tuple[Path, dict]:
    """JACS (`monograph` ivory, (a)/(b)) inorganic photoredox complex + 2D electronic ESP contour map."""
    asp = mm.build_aspirin_esp_2d_data()
    p_esp = mm.molecule(
        asp["atoms"],
        asp["bonds"],
        atom_values=asp["atom_values"],
        curved_arrows=asp["curved_arrows"],
        annotations=asp["annotations"],
        formula_box="Aspirin (C₉H₈O₄)\nDFT Mulliken ESP contour",
        title="2D electronic contour pinpoints electrophilic ester carbonyl",
        height_mm=66.0,
    )
    exp = mm.render(
        "ChimeraX 3D coordination propellers pair with ACS-1996 2D electronic reactivity maps",
        make_rubpy3_panel(height_mm=66.0),
        p_esp,
        journal="jacs",
        columns="double",
        kicker="COORDINATION & MECHANISTIC CHEMISTRY",
        subtitle="D₃-symmetric fac-[Ru(bpy)₃]²⁺ with shaded aromatic discs and Aspirin partial-charge iso-contours",
        source="Exact analytical geometries · mintmatter prototype (JACS monograph preset)",
    )
    out = OUT_DIR / "11_jacs_photoredox_and_esp_map.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_12_science_supramolecular_hbond_and_ftir() -> tuple[Path, dict]:
    """Science (`paper`, A/B): 3D Watson–Crick G≡C H-bonded base pair + reversed-axis FTIR."""
    gc = mm.build_gc_basepair_3d()
    p_gc = mm.molecule3d(
        gc["coords"],
        gc["symbols"],
        bonds=gc["bonds"],
        dashed_bonds=gc["dashed_bonds"],
        ring_fills=gc["ring_fills"],
        azim=-6.0,
        elev=18.0,
        perspective=0.08,
        render_style="chimerax",
        radius_scale=0.58,
        bond_radius=0.135,
        ao_strength=0.45,
        shadow_strength=0.22,
        silhouette_strength=0.90,
        formula_box="Guanine ≡ Cytosine (G≡C)\n3 H-bonds · 2.86–2.95 Å",
        legend_items=[("C", "C"), ("N", "N"), ("O", "O"), ("H", "H")],
        title="Triple hydrogen-bond recognition in planar G≡C pair",
        height_mm=66.0,
    )
    wn = np.linspace(1450.0, 3750.0, 700)
    # Free monomers vs H-bonded G≡C pair: diagnostic red-shift of ν(N–H) & ν(C=O)
    y_free = (
        0.04
        + _voigt_approx(wn, 3480.0, 38.0, 0.62)
        + _voigt_approx(wn, 3390.0, 34.0, 0.44)
        + _voigt_approx(wn, 1715.0, 22.0, 0.82)
        + _voigt_approx(wn, 1620.0, 26.0, 0.48)
    )
    y_pair = (
        0.04
        + _voigt_approx(wn, 3190.0, 75.0, 0.78)
        + _voigt_approx(wn, 3330.0, 48.0, 0.42)
        + _voigt_approx(wn, 1668.0, 26.0, 0.96)
        + _voigt_approx(wn, 1590.0, 24.0, 0.56)
    )
    p_ftir = mm.spectrum(
        wn,
        {"Free monomers": y_free, "H-bonded G≡C pair": y_pair},
        modality="ftir",
        highlight="H-bonded G≡C pair",
        peaks=[(3190.0, "ν(N–H) −290 cm⁻¹"), (1668.0, "ν(C=O) 1668")],
        ylabel="Absorbance (a.u.)",
        title="H-bond pairing redshifts ν(N–H) by 290 cm⁻¹ in FTIR",
        height_mm=66.0,
    )
    exp = mm.render(
        "Triple G≡C hydrogen bonding redshifts ν(N–H) by 290 cm⁻¹ and ν(C=O) by 47 cm⁻¹",
        p_gc,
        p_ftir,
        journal="science",
        columns="full",
        kicker="SUPRAMOLECULAR RECOGNITION & VIBRATIONAL SPECTROSCOPY",
        subtitle="ChimeraX 3D Watson–Crick G≡C pair with dashed H-bonds and reversed-axis FTIR absorbance",
        source="Crystallographic G≡C geometry & synthetic FTIR · mintmatter prototype (Science paper preset)",
    )
    out = OUT_DIR / "12_science_supramolecular_hbond_and_ftir.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_13_obsidian_3d_gallery_triptych() -> tuple[Path, dict]:
    """Dark keynote 3-panel showstopper (`obsidian`): MOF-5 pore | Ru(bpy)₃²⁺ propeller | C₆₀ cage."""
    c60 = mm.build_c60_fullerene()
    p_c60 = mm.molecule3d(
        c60["coords"],
        c60["symbols"],
        bonds=c60["bonds"],
        azim=22.0,
        elev=16.0,
        perspective=0.11,
        render_style="chimerax",
        radius_scale=0.62,
        bond_radius=0.135,
        atom_colors={"C": "#24A19C"},
        ao_strength=0.52,
        shadow_strength=0.26,
        silhouette_strength=0.90,
        formula_box="C₆₀ fullerene (I_h)\n60 atoms · 90 bonds",
        legend_items=[("C", "sp² carbon icosahedral cage")],
        title="C₆₀ fullerene with directional shadows",
        height_mm=68.0,
    )
    exp = mm.render(
        "Pure-NumPy Z-buffer ray shading scales seamlessly from porous MOFs to molecular cages",
        make_mof5_panel(height_mm=68.0),
        make_rubpy3_panel(height_mm=68.0),
        p_c60,
        layout=[["a", "b", "c"]],
        style="obsidian",
        kicker="DARK KEYNOTE SHOWCASE · OBSIDIAN 3D ENGINE",
        subtitle="Zero external 3D deps: Blinn-Phong + directional cast shadows + 12-dir SSAO + Fresnel glass pores",
        source="Exact analytical geometries · mintmatter prototype (obsidian dark triptych)",
    )
    out = OUT_DIR / "13_obsidian_3d_gallery_triptych.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_14_nature_energy_operando_cathode() -> tuple[Path, dict]:
    """Nature Energy (`prism`, 3-col mixed-modal): 3D O3-LiCoO₂ | Operando XRD+V | Dual-axis Arrhenius."""
    lco = mm.build_layered_licoo2()
    p_lco = mm.crystal(
        lco["coords"],
        lco["symbols"],
        bonds=(),
        polyhedra=lco["polyhedra"],
        azim=18.0,
        elev=-78.0,
        render_style="vesta",
        radius_scale=0.60,
        ao_strength=0.42,
        shadow_strength=0.25,
        silhouette_strength=0.82,
        show_cell=False,
        show_axes=True,
        formula_box="O3-LiCoO₂ (R-3m)\nLayered cathode",
        legend_items=[("Co", "CoO₆ slabs"), ("O", "O"), ("Li", "Li⁺")],
        title="Layered CoO₆ slabs host 2D Li⁺ diffusion",
        height_mm=68.0,
    )

    # Synchronized operando (003) XRD shift during 3.7 → 4.55 → 3.7 V galvanostatic cycle
    tt = np.linspace(17.8, 19.6, 160)
    t_hr = np.linspace(0.0, 10.0, 90)
    soc = np.where(t_hr <= 5.0, t_hr / 5.0, (10.0 - t_hr) / 5.0)
    volt = 3.75 + 0.55 * soc + 0.25 * (soc ** 3) + 0.04 * np.where(t_hr <= 5.0, 1.0, -1.0)
    # (003) peak shifts to lower 2θ (c-axis expansion) then jumps sharply to H1-3 phase above 4.45 V
    z2d = np.zeros((t_hr.size, tt.size), dtype=float)
    for k, s in enumerate(soc):
        pos_o3 = 18.96 - 0.52 * s
        w_h13 = float(np.clip((s - 0.78) / 0.22, 0.0, 1.0))
        z2d[k] = (
            0.06
            + (1.0 - 0.65 * w_h13) * _voigt_approx(tt, pos_o3, 0.075, 1.0)
            + 0.85 * w_h13 * _voigt_approx(tt, 19.28, 0.085, 1.0)
        )
    p_op = mm.operando_contour(
        tt, t_hr, z2d, volt,
        peak_annotations=[(18.98, 0.9, "O3 (003)"), (18.42, 4.1, "c-expansion"), (19.28, 5.2, "H1-3")],
        title="Operando (003) XRD tracks reversible c-axis expansion",
        height_mm=68.0,
    )

    # Dual-axis Arrhenius ionic conductivity across 3 solid electrolytes
    temps = np.array([100.0, 75.0, 50.0, 25.0, 0.0, -15.0])
    inv_t_k = 1.0 / (temps + 273.15)
    kb = 8.617333e-5

    def _arrh(sig_25: float, ea: float) -> np.ndarray:
        return sig_25 * np.exp(-(ea / kb) * (inv_t_k - 1.0 / 298.15))

    p_arrh = mm.arrhenius(
        {
            "LGPS": (temps, _arrh(12.2, 0.24), 0.24),
            "Li₆PS₅Cl": (temps, _arrh(3.4, 0.31), 0.31),
            "LLZO": (temps, _arrh(0.55, 0.36), 0.36),
        },
        highlight="LGPS",
        target_sigma=(10.0, "Liquid benchmark (10 mS cm⁻¹)"),
        title="LGPS surpasses liquid conductivity at 25 °C (E_a = 0.24 eV)",
        height_mm=68.0,
    )
    exp = mm.render(
        "Operando diffraction and Arrhenius kinetics pair with layered cathode crystallography",
        p_lco, p_op, p_arrh,
        layout=[["a", "b", "c"]],
        journal="nature",
        columns="double",
        kicker="SOLID-STATE IONICS · OPERANDO CHARACTERIZATION",
        subtitle="VESTA O3-LiCoO₂ slabs, synchronized operando XRD + galvanostatic voltage, and dual-axis Arrhenius conductivity",
        source="Synthetic battery characterization · mintmatter prototype (Nature prism 3-modal plate)",
    )
    out = OUT_DIR / "14_nature_energy_operando_cathode.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_15_science_twisted_graphene_moire() -> tuple[Path, dict]:
    """Science (`paper`, A/B/C mixed-modal): 3D Twisted Bilayer Graphene | STM Moiré + FFT | Flat Bands."""
    tblg = mm.build_twisted_bilayer_graphene(twist_deg=21.787, radius_ang=6.2)
    p_tblg = mm.molecule3d(
        tblg["coords"],
        tblg["symbols"],
        bonds=tblg["bonds"],
        azim=12.0,
        elev=14.0,
        perspective=0.06,
        render_style="chimerax",
        radius_scale=0.52,
        bond_radius=0.11,
        atom_colors={"C": "#4A5A78", "C_top": "#0F8B8D"},
        ao_strength=0.45,
        shadow_strength=0.28,
        silhouette_strength=0.86,
        formula_box="Twisted bilayer graphene\nθ = 21.8° · c = 3.35 Å",
        legend_items=[("C_top", "Top layer"), ("C", "Bottom layer")],
        title="Commensurate moiré bilayer heterostructure",
        height_mm=68.0,
    )

    # Synthetic calibrated STM LDOS micrograph showing 6-fold moiré superlattice bright AA sites + live 2D FFT
    rng = np.random.default_rng(29)
    n = 256
    nm_per_px = 0.16
    yy, xx = np.mgrid[0:n, 0:n]
    lam_px = 13.4 / nm_per_px  # 13.4 nm magic-angle moiré wavelength
    k_m = 4.0 * np.pi / (math.sqrt(3.0) * lam_px)
    # 3 hexagonal reciprocal lattice waves -> exact C6 bright AA stacking peaks!
    s = np.zeros((n, n), dtype=float)
    for ang in (0.0, np.pi / 3.0, 2.0 * np.pi / 3.0):
        s += np.cos(k_m * ((xx - n / 2) * np.cos(ang) + (yy - n / 2) * np.sin(ang)))
    stm = np.clip(0.18 + 0.72 * ((s + 1.5) / 4.5) ** 1.9 + rng.normal(0.0, 0.025, (n, n)), 0.0, 1.0)
    p_stm = mm.micrograph(
        stm,
        nm_per_px=nm_per_px,
        scalebar_nm=10.0,
        cmap="gray",
        d_spacing=((44.0, 118.0), (44.0 + lam_px, 118.0), "λ_M = 13.4 nm"),
        fft_inset=True,
        fft_label="Moiré FFT",
        title="STM resolves 13.4 nm AA moiré sites & C₆ FFT",
        height_mm=68.0,
    )

    # Ultra-flat magic-angle moiré bands pinned at E_F with sharp van Hove pDOS peak
    k = np.linspace(0.0, 3.0, 240)
    fb1 = 0.015 * np.cos(np.pi * k) + 0.01 * np.sin(2 * np.pi * k)
    fb2 = -0.015 * np.cos(np.pi * k) - 0.01 * np.sin(2 * np.pi * k)
    rem_c1 = 0.42 + 0.35 * (1.0 - np.exp(-2.2 * (k - 1.0) ** 2))
    rem_c2 = 0.65 + 0.32 * np.cos(np.pi * k / 1.5) ** 2
    rem_v1 = -0.42 - 0.35 * (1.0 - np.exp(-2.2 * (k - 1.0) ** 2))
    rem_v2 = -0.65 - 0.32 * np.cos(np.pi * k / 1.5) ** 2
    e_grid = np.linspace(-1.1, 1.1, 300)
    dos_flat = _gauss(e_grid, 0.0, 0.055, 1.0)
    dos_rem = _gauss(e_grid, 0.65, 0.20, 0.56) + _gauss(e_grid, -0.65, 0.20, 0.38)
    p_flat = mm.band_dos(
        k, np.vstack([rem_v2, rem_v1, fb2, fb1, rem_c1, rem_c2]),
        k_ticks=[(0.0, "K"), (1.0, "Γ"), (2.0, "M"), (3.0, "K'")],
        dos_energy=e_grid,
        pdos={"Flat band": dos_flat, "Remote": dos_rem},
        ylim=(-1.05, 1.05),
        title="Isolated flat bands peak sharply at E_F",
        height_mm=68.0,
    )
    exp = mm.render(
        "Twisted bilayer graphene hosts a 13.4 nm moiré superlattice and sharp flat-band DOS at E_F",
        p_tblg, p_stm, p_flat,
        layout=[["a", "b", "c"]],
        journal="science",
        columns="full",
        kicker="2D QUANTUM HETEROSTRUCTURES · MOIRÉ PHYSICS",
        subtitle="3D bilayer geometry, calibrated STM LDOS micrograph with 2D FFT, and moiré mini-band structure",
        source="Exact honeycomb bilayer & synthetic moiré model · mintmatter prototype (Science paper A/B/C)",
    )
    out = OUT_DIR / "15_science_twisted_graphene_moire.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_16_adv_mater_ashby_and_discovery_pareto() -> tuple[Path, dict]:
    """Advanced Materials (`folio`): Log-log Ashby property chart + AI-guided multi-objective Pareto front."""
    families = [
        ("Foams",       -0.68, -0.65, 0.85, 1.25,  38.0, "#8B95A5"),
        ("Polymers",     0.05,  0.32, 0.46, 0.72,  14.0, "#D97706"),
        ("Composites",   0.26,  1.40, 0.56, 0.62,  12.0, "#0F766E"),
        ("Metals",       0.86,  1.92, 0.56, 0.72,  10.0, "#2C6E8A"),
        ("Ceramics",     0.54,  2.42, 0.46, 0.56,   8.0, "#B84A27"),
    ]
    p_ashby = mm.ashby(
        families,
        highlights=[
            ("Carbon nanolattice", 0.24, 38.0, "#0F766E", 0.0, 0.48),
            ("Ti-6Al-4V", 4.43, 114.0, "#1E4E8C", 0.14, -1.05),
        ],
        merit_lines=[
            (1.0, 1.35, "E / ρ = const", -1.32, "left"),
            (2.0, 1.85, "E¹/² / ρ = const", 0.28, "right"),
        ],
        title="Architected carbon nanolattices breach the ultra-light stiffness frontier",
        height_mm=68.0,
    )

    rng = np.random.default_rng(108)
    n_cand = 1200
    x_stab = rng.beta(2.2, 3.0, n_cand) * 0.22  # E_hull (eV/atom, lower is better!)
    y_act = 0.55 + 2.8 * (x_stab ** 0.55) + rng.normal(0.0, 0.22, n_cand)
    y_act = np.clip(y_act, 0.3, 2.65)
    hits = [
        ("Ni₃MoN",       0.032, 1.98,  0.22,  0.14),
        ("Co₂FeP",       0.014, 1.62,  0.24, -0.02),
        ("Ir₀.₂Ru₀.₈O₂", 0.008, 1.38,  0.22, -0.18),
    ]
    p_par = mm.chem_space(
        x_stab, y_act,
        highlights=hits,
        target_box=(0.0, 1.35, 0.05, 2.35, "Synthesizable\nactive window"),
        maximize_x=False,
        maximize_y=True,
        xlabel="Energy above hull E_hull (eV/atom · lower is more stable)",
        ylabel="Log turnover frequency log₁₀(TOF / s⁻¹)",
        title="ML screening surfaces 3 stable high-TOF catalysts on the Pareto front",
        height_mm=68.0,
    )
    exp = mm.render(
        "Ashby property envelopes and ML Pareto frontiers map performance breakthroughs",
        p_ashby, p_par,
        journal="adv_mater",
        columns="double",
        kicker="MECHANICAL METAMATERIALS & AI DISCOVERY",
        subtitle="Log–log Ashby modulus–density map with merit indices and 1,200-candidate stability–activity frontier",
        source="Reference Ashby bounds & synthetic screening set · mintmatter prototype (Advanced Materials folio)",
    )
    out = OUT_DIR / "16_adv_mater_ashby_and_discovery_pareto.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def build_17_jacs_ai_drug_discovery_mixed_plate() -> tuple[Path, dict]:
    """JACS (`monograph` ivory, (a)/(b)/(c)): ACS-1996 2D Lead | Electronic ESP Map | SAR Pareto Front."""
    osel = mm.build_oseltamivir_2d_data()
    p_lead = mm.molecule(
        osel["atoms"],
        osel["bonds"],
        highlight_regions=[
            ([11, 12, 13, 14, 15, 16], "#0F766E", "Hydrophobic pocket"),
            ([3, 17, 18, 19, 4, 21], "#B84A27", "H-bond triad"),
        ],
        formula_box="Lead MM-41 (3R,4R,5S)\nMW 312.4 · cLogP 1.2",
        title="Stereochemical pharmacophore motif",
        height_mm=66.0,
    )
    asp = mm.build_aspirin_esp_2d_data()
    p_esp = mm.molecule(
        asp["atoms"],
        asp["bonds"],
        atom_values=asp["atom_values"],
        curved_arrows=asp["curved_arrows"],
        annotations=asp["annotations"],
        formula_box="Covalent warhead\nDFT Mulliken ESP",
        title="Electrophilic carbonyl reactivity contour",
        height_mm=66.0,
    )
    rng = np.random.default_rng(55)
    pic50 = np.clip(rng.normal(6.3, 0.95, 800), 4.2, 8.9)
    t_half = np.clip(125.0 - 11.5 * (pic50 - 5.0) + rng.normal(0.0, 22.0, 800), 8.0, 140.0)
    p_sar = mm.chem_space(
        pic50, t_half,
        highlights=[
            ("MM-19", 7.85, 118.0, -0.22,  0.07),
            ("MM-41", 8.65,  96.0, -0.20, -0.10),
        ],
        target_box=(7.5, 60.0, 9.2, 138.0, "Target window"),
        maximize_x=True,
        maximize_y=True,
        xlabel="Potency pIC₅₀ (−log₁₀ IC₅₀)",
        ylabel="Microsomal half-life t₁/₂ (min)",
        title="MM-41 clears both potency & stability targets",
        height_mm=66.0,
    )
    exp = mm.render(
        "Generative SAR optimization balances nanomolar potency (pIC₅₀ = 8.65) with 96 min stability",
        p_lead, p_esp, p_sar,
        layout=[["a", "b", "c"]],
        journal="jacs",
        columns="double",
        kicker="MEDICINAL CHEMISTRY · LEAD OPTIMIZATION",
        subtitle="ACS-1996 2D stereochemistry, Mulliken electronic reactivity map, and 800-compound potency–stability Pareto front",
        source="Synthetic SAR screening benchmark · mintmatter prototype (JACS monograph 3-modal plate)",
    )
    out = OUT_DIR / "17_jacs_ai_drug_discovery_mixed_plate.png"
    exp.save(out)
    rep = mm.check_matter(exp, width="slide")
    plt.close(exp.fig)
    return out, rep


def demo_audit_on_flawed_figure() -> None:
    """Demonstrate the 10-rule ``check_matter()`` audit catching real chemistry/materials errors."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    axes[0].imshow(np.random.default_rng(1).random((64, 64)), cmap="jet")
    axes[0].set_title("HRTEM image")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    be = np.linspace(454, 468, 120)
    axes[1].plot(be, np.exp(-((be - 458.6) / 0.8) ** 2))
    axes[1].set_xlabel("Binding energy (eV)")
    axes[1].set_ylabel("Counts")

    th = np.linspace(0, np.pi, 60)
    axes[2].plot(5 + 20 * (1 - np.cos(th)), 20 * np.sin(th), "o-")
    axes[2].set_xlabel("Z' (Ω cm²)")
    axes[2].set_ylabel("-Z'' (Ω cm²)")

    axes[3].plot(np.linspace(0, 1, 80), np.sin(np.linspace(0, 6, 80)))
    axes[3].set_xlabel("Potential (V)")
    axes[3].set_ylabel("Current density (mA cm⁻²)")
    axes[3].set_title("Cyclic voltammetry")

    rep = mm.check_matter(fig)
    plt.close(fig)
    print("\n=== check_matter() on a flawed 4-panel Matplotlib figure ===")
    print(f"  ship: {rep['ship']}")
    for issue in rep["issues"]:
        if issue["rule"].startswith("matter_"):
            flag = " [BLOCKS]" if issue["blocks_ship"] else ""
            print(f"  - {issue['rule']}{flag}: {issue['message']}")


def main() -> None:
    print("=== mintmatter prototype gallery (17 plates) ===")
    builders = [
        ("01_nature_4p", build_01_nature_perovskite_4panel),
        ("02_jacs_cat", build_02_jacs_catalysis_with_molecule),
        ("03_adv_mater", build_03_adv_mater_battery_4panel),
        ("04_science", build_04_science_xps_and_mlip),
        ("05_nat_chem", build_05_nature_chem_iconic_molecules),
        ("06_3d_modes", build_06_vesta_chimerax_3d_materials),
        ("07_obsidian", build_07_obsidian_dark_presentation),
        ("08_rsc_nordic", build_08_rsc_nordic_periodic_table),
        ("09_transforms", build_09_journal_transform_comparison),
        ("10_mof5_bet", build_10_nature_mof5_reticular_pore),
        ("11_jacs_esp", build_11_jacs_photoredox_and_esp_map),
        ("12_sci_gc_ir", build_12_science_supramolecular_hbond_and_ftir),
        ("13_obs_3d", build_13_obsidian_3d_gallery_triptych),
        ("14_operando", build_14_nature_energy_operando_cathode),
        ("15_moire_2d", build_15_science_twisted_graphene_moire),
        ("16_ashby_ml", build_16_adv_mater_ashby_and_discovery_pareto),
        ("17_drug_sar", build_17_jacs_ai_drug_discovery_mixed_plate),
    ]
    for label, fn in builders:
        out, rep = fn()
        codes = [i["rule"] for i in rep["issues"]]
        print(f"  {label:14s} -> {out.name:44s} ship={rep['ship']} issues={codes}")

    demo_audit_on_flawed_figure()


if __name__ == "__main__":
    main()
