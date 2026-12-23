# `mintmatter` (Prototype)

Zero-extra-dependency prototype for materials science & chemistry publication plates built on `mintfig` (`matplotlib`, `numpy`, `pillow` only — no `pymatgen`, `ase`, `rdkit`, or `scipy`).

## Key Capabilities

1. **One-Argument Journal Transformations (`mm.render(..., journal=...)`):**
   Every panel is **style-agnostic** (late-bound to `ctx.theme` at draw time), so the exact same panel objects transform across publishers and presentation styles with one argument:
   - `nature` (*Nature / Nature Materials / Nature Energy / Nature Catalysis* — 89 / 120 / 183 mm, `prism`, `a, b`)
   - `science` (*Science / Science Advances* — 55 / 120 / 184 mm, `paper`, uppercase `A, B`)
   - `jacs` (*JACS / Chem. Mater. / ACS Nano / ACS Energy Lett.* — 82.5 / 177.8 mm, `monograph` ivory, `(a), (b)`)
   - `adv_mater` (*Advanced Materials / Angew. Chem.* — 86 / 180 mm, `folio`, `a, b`)
   - `rsc` (*EES / Chem. Sci. / JMCA* — 83 / 171 mm, `nordic`, `a, b`)
   - `prb` (*Phys. Rev. B / PRL* — 86 / 178 mm, `editorial`, `(a), (b)`)
   - Plus dark talk slides (`style="obsidian"`).
2. **Structures & Microscopy (Pure NumPy/Matplotlib):**
   - `mm.crystal()` — pseudo-3D depth-sorted crystal lattice + translucent coordination polyhedra + axis triad.
   - `mm.molecule()` — 2D skeletal chemical structure with single/double/aromatic/wedge/coordination bonds and active-site halos.
   - `mm.micrograph()` — HRTEM/SEM/AFM image panel with calibrated scale bar, optional $d$-spacing caliper, live 2D FFT inset (`np.fft.fft2`), zoom ROI inset, and banned-colormap guard.
3. **Domain Analytical Panels:** `band_dos`, `xrd` (with full Rietveld $Y_{\text{obs}} / Y_{\text{calc}} / \text{Bragg} / \text{residual} / R_{wp}$), `spectrum`, `xps` (Shirley background + constrained spin-orbit doublets), `convex_hull`, `ternary`, `reaction_profile`, `volcano`, `cv` (IUPAC), `nyquist` (1:1 aspect), `parity` (colorbar + residual inset), and `periodic_table`.
4. **10-Rule Journal-Reviewer Audit (`mm.check_matter()`):** Extends `mint.check()` with `matter_banned_colormap`, `matter_micrograph_missing_scalebar`, `matter_axis_not_reversed`, `matter_parity_not_square`, `matter_nyquist_not_equal`, `matter_xrd_missing_radiation`, `matter_rietveld_missing_diff`, `matter_band_missing_fermi`, `matter_cv_missing_reference`, and `matter_xps_missing_calibration`.

## Run the gallery

```bash
.venv/bin/python prototypes/mintmatter/showcase.py
```

Outputs are written to `prototypes/mintmatter/output/`.
