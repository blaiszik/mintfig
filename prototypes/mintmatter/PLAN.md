# mintmatter: plan to reach journal-default and agent-first

Written 2026-11-29 against the untracked prototype in `prototypes/mintmatter/` and mintfig 0.4.0.

> **Status, 2026-11-29 (end of the implementation session).** Phases 0 to 4 and the plates are
> implemented in `packages/mintmatter/` (this directory is kept untouched as the before-baseline).
> Not done: real open datasets for the plates (all gallery data is synthetic or authored from
> published parameters), the agent eval against a plain-Matplotlib arm (Phase 3, item 6), the Tier 2
> forms (PDF, TGA/DSC, stress–strain, pole figures, COHP, NMR, charge-density slices), bond-length
> callouts on structure panels, and a first PyPI release. Start from
> `packages/mintmatter/README.md`, `packages/mintmatter/gallery/README.md` and
> `packages/mintmatter/evals/matter_bench/REPORT.md`.

## 1. Where the prototype stands

**Worth keeping**

- Late-bound theme panels: one panel object renders in any mintfig style, light or dark.
- The software 3D renderer (`_render3d.py`, 877 lines: depth sort, ambient occlusion, shadows, translucent polyhedra). Its output is the strongest thing in the gallery.
- Domain conventions are already encoded: reversed FTIR/XPS/NMR axes, 1:1 Nyquist, IUPAC CV, square parity, Rietveld obs/calc/Bragg/difference.
- The idea of a domain audit on top of `mint.check`.

**What blocks "journal-default" and "agent-first"** (each item was reproduced, not inferred)

| # | Gap | Evidence |
| :- | :--- | :--- |
| 1 | Journal mode is cosmetic | `render()` maps every journal width to mintfig's `chat` or `slide` preset (`journals.py:239`). All 17 plates are 240 mm wide while the kicker prints "(183 MM)". `exp.bundle()` writes a 240 × 95.5 mm PDF whose report says `journal: screen`. |
| 2 | Panels do not survive a real journal width | Plate 01 rendered at a true Nature 183 mm (`mint.explain(target="nature", width="double")`): 48 text artists above the 7 pt maximum, legend entries collide, `ship: false`. Font sizes and linewidths are literals in every panel (8.5, 7.8, 1.25 …) instead of coming from the layout context. |
| 3 | Panels are opaque closures | Every panel is `kind="custom"` with a spec of title/label/unit only. `mint.load(exp.to_spec())` and `mint.pub.to_publication(exp)` both raise `Unknown panel kind 'custom'`. Saved PNGs carry no data, so `mint_edit` cannot touch them and no MCP tool can create one. |
| 4 | Numbers are not checked | Takeaway "MLIP reaches 99 meV MAE" over a parity panel whose computed MAE is 15.8 meV/Å returns `ship: true` with only a `claim_number_unverified` advisory. Facts are free strings. Band gap and R_wp are passed in by the caller and printed, never computed. |
| 5 | The audit certifies itself | Rules match regexes on axis labels, and mintmatter panels set flags such as `_mintchem_has_fermi = True` unconditionally (`electronic.py:52`), so auditing a mintmatter figure cannot fail those rules. No rule reads the data. |
| 6 | No real data path | Inputs are arrays only. `from_ase` and `from_pymatgen` are ten-line duck-typed shims. `crystal()` needs bonds and polyhedra as hand-written index lists. The 12 `build_*` functions in the public API are hard-coded demo molecules. All 17 plates use synthetic data. |
| 7 | Errors break the agent contract | Bad input surfaces as raw NumPy or Matplotlib tracebacks at draw time (constant residuals in `parity` → "Too many bins for data range"; mismatched lengths in `xrd` → Matplotlib `ValueError`). mintfig's contract is `ExplainError` with a `fix_hint`. |
| 8 | Craft defects in the current plates | Raw `E_g`, `R_wp`, `E_a`, `E − E_F` in titles and callouts (01, 03, 14). Panel subtitles describe the renderer ("cut-glass polyhedra, glossy spheres & AO crevices") instead of the science. Plate 17b carries panel a's stereochemistry subtitle and the label "DFT Mulliken ESP", which conflates two different quantities. 17c piles points on a y = 140 ceiling. 14b is a heat map with no colour bar. 14c prints the unit twice. 03c's legend swatches do not match the drawn colours. Plate 09 is PNGs stitched with PIL. |
| 9 | Thin tests | 14 tests: 12 check the geometry of the demo builders, 1 renders two panel kinds. The 15 analytical panels, the audit rules and the journal profiles have no tests. |

## 2. Decisions taken

- **Packaging.** `mintmatter` becomes its own distribution in this repo (`pip install mintmatter`, also `mintfig[matter]`), importing as `mintmatter`. mintfig gains a small public extension API so mintmatter's panel kinds are first-class. This keeps mintfig's core and its skill trigger general, and lets mintmatter carry optional heavy extras.
- **Dependencies.** Core stays NumPy + Matplotlib + Pillow. Built-in readers cover the plain-text formats. `mintmatter[io]` adds pymatgen, ASE, RDKit and rosettasciio adapters, used only when installed.
- **Two output modes from one spec.** `explain` (headline, kicker, source line: chat, PRs, slides) and `manuscript` (panel tags only, caption written to `caption.txt`). Journals do not accept a headline inside the figure.
- **Admission bar for any panel kind.** JSON-serialisable spec, facts computed from the data, at least one data-reading audit rule, one real-data fixture, legible at the smallest column width of every supported journal.
- **Synthetic data is labelled in the caption**, and no README or gallery hero plate uses it.

## 3. Phases

Phases are ordered by dependency. Phase 0 gates everything.

### Phase 0. Make the existing claims true

1. **Extension API in mintfig**: `register_kind(name, builder, positional=…)` plus an entry-point group, consumed by `panel_from_spec`, `mint.load`, `mint.edit` and the MCP server's kind enum.
2. **Data-carrying panels**: every builder stores a JSON-able spec (`matter.xrd`, `matter.band_dos`, …). Large payloads (micrographs, >10⁵-point parity sets) are stored by path + SHA-256 with a reduced preview. `mint.load(exp.to_spec())` reproduces the figure; PNGs embed the spec.
3. **Typography from the layout context**: replace every literal font size and linewidth with `ctx.sizes` roles, so panels reflow at 55, 82.5, 89, 120 and 183 mm.
4. **Real journal targeting**: `mm.render(journal=…)` passes `target=` and `width=` through, drops the "(183 MM)" kicker text, and supports `mode="manuscript"`. Move the ACS, Wiley, RSC and APS `JournalSpec`s into `mintfig.specs` and verify each against the publisher's author guidelines with `source_url` and `last_verified` (they are unverified today).
5. **Error contract**: validate at construction, raise `ExplainError` with a `fix_hint`. A fuzz test asserts no builder leaks another exception type.
6. **Chemical text**: one formatter for formulae, sub/superscripts, charges and units, applied to titles, subtitles, callouts and facts; a `matter_raw_markup` rule flags a raw `_` or `^` in rendered text.
7. **Repair the 17 plates** (item 8 above) and rebuild them at exact widths.

*Exit:* all 17 plates at exact width ±0.1 mm, zero `font_sizes` or `text_overlaps` issues, spec round-trip passing for every kind, at single- and double-column.

### Phase 1. Computed facts and a data-reading audit

1. **Structured facts**: `{quantity, value, unit, item, method, provenance: computed | supplied}`, fed to mintfig's claim check so a wrong number in the takeaway is a `claim_number_mismatch` naming the true value.
2. **Compute instead of accept**: band gap (value, direct/indirect, k-point) from the bands; R_wp, R_p and χ² from observed/calculated/σ; E_a with interval from the Arrhenius fit; R_s and R_ct from an equivalent-circuit fit; E_½ and ΔE_p from the CV; d-spacing from the FFT; energy above hull and decomposition products; peak position and FWHM. A supplied value that disagrees with the computed one raises `matter_fact_mismatch`.
3. **Audit v2**: a rule registry in two tiers. For mintmatter panels, rules read the spec and data. For third-party Matplotlib figures, the current label heuristics stay. Remove the self-certifying flags. Grow from 10 to about 30 rules, each with a `fix_hint` and a citation to the journal or IUPAC guideline. First additions:
   - XPS spin-orbit area ratio and splitting; diverging colour map centred on zero for ESP and Δρ.
   - Bragg ticks consistent with the stated cell and wavelength; scale-bar length consistent with pixel size; micrograph aspect and clipped-contrast fraction.
   - Parity panel states n, units and the split; CV states scan rate and convention; EIS states frequency range; band plot states functional and spin treatment.
   - **Cross-panel consistency**: the lattice parameter in the structure panel, the Bragg ticks and the HRTEM d-spacing must agree. No general plotting tool can make this check.
4. **`mm.fix(fig)`**: apply the mechanical fixes (invert axis, equal aspect, replace a banned colour map, add the reference electrode to the label) and report what changed.
5. **`matter-bench`**: seeded-defect figures run through `check_matter`, reporting recall and false-positive rate, built on the existing `evals/check_bench` harness.

*Exit:* a seeded wrong-number takeaway is flagged for every computed quantity; published recall and false-positive numbers.

### Phase 2. Real data in

1. **`mm.read(path)`** returning typed datasets:
   - Built in: CIF (with symmetry operations), POSCAR/CONTCAR, XYZ/extXYZ; `.xy`/`.xye`/CSV patterns; JCAMP-DX; BioLogic `.mpt` and Gamry `.DTA` text exports; TIFF with pixel-size tags.
   - With `mintmatter[io]`: pymatgen `Structure`, `BandStructure`, `CompleteDos`, `PhaseDiagram`; ASE `Atoms` and trajectories; RDKit molecules and SMILES; dm3/dm4/emd micrographs.
2. **Structure intelligence**: bonding from covalent radii, coordination-polyhedron detection, boundary-atom completion, automatic view selection, formula and space-group box from the file. `mm.crystal("LiCoO2.cif")` must produce a publishable panel with no further arguments.
3. **2D molecules from SMILES** when RDKit is present. Move every `build_*` helper to `mintmatter.examples`.
4. **`mm.auto(path_or_object)`** picks the panel kind, mirroring `mint.auto_panel`.
5. **CLI**: `mintmatter plot LiCoO2.cif pattern.xye --journal nature --bundle out/`, `mintmatter check fig.py`, `mintmatter inspect file`.

*Exit:* each of the eight new plates builds from files on disk with no hand-typed numbers.

### Phase 3. Agent-first surface

1. **JSON Schema per kind** (`mintmatter schema xrd`), with errors that name the valid keys.
2. **MCP tools** registered into mintfig's server when mintmatter is installed, kept to four:
   - `matter_inspect`: what a file contains (formula, space group, cell, 2θ range, detected peaks), so an agent has numbers to cite before plotting.
   - `matter_figure`: spec or file paths → PNG + structured facts + ship gate + caption draft + spec.
   - `matter_check`: audit a script, notebook or image-bearing figure.
   - `matter_edit`: retarget journal, rotate a structure, highlight a phase, peak or element, drop a panel, without resending data.
3. **Chat-sized by default**: one-column `explain` mode for replies; dot-matrix terminal fallback for 1D kinds through mintfig's terminal renderer; a text description for 3D kinds.
4. **Named entities**: phases, reflections, elements and samples are addressable by name in `highlight=` and in edits, and takeaway emphasis is inferred from them.
5. **Skill** (`skills/mintmatter/SKILL.md`, under 12 kB) with a picker keyed by the question being answered: "is it phase pure?" → Rietveld; "is it stable?" → hull; "is the model accurate?" → parity plus error by element. Add trigger cases to `evals/trigger_eval`, and an `llms.txt`.
6. **Agent eval**: extend figure-bench with materials tasks (files + a question → shippable figure). Report pass rate and tool-loop count against a plain-Matplotlib arm.

### Phase 4. Forms that materials papers need and the prototype lacks

- **Tier 1**: galvanostatic charge/discharge with dQ/dV and cycling retention; LSV and Tafel; XANES and EXAFS (k- and R-space); stacked and in-situ diffraction; EDS composite map with line profile; phonon dispersion; RDF and MSD; learning curve; density parity for 10⁵–10⁶ points; binary T–x phase diagram and Pourbaix diagram.
- **Tier 2**: PDF G(r), TGA/DSC, stress–strain, pole figure and EBSD IPF map, COHP, NMR, charge-density slices.
- **3D renderer**: partial occupancy, bond-length and angle callouts, magnetic-moment arrows, slab-plus-adsorbate views, raster caching keyed on the spec hash, and a measured render-time budget at 600 dpi.

Each form passes the admission bar in section 2 or stays out.

### Phase 5. Proof and release

Gallery scripts with one data file per plate (DOI and licence recorded); tests per kind × journal × width (marked `slow`), spec round-trip, audit rules against seeded defects, reader fixtures; README, docs and video rebuilt from the new plates; first PyPI release through the existing release process.

## 4. New plates

Each plate exists to prove one capability that is false today.

| Plate | Journal and size | Panels | Proves |
| :--- | :--- | :--- | :--- |
| **A. One spec, three surfaces** | Nature 89 mm manuscript · 120 mm chat · obsidian slide | The same LiCoO₂ structure + operando XRD spec rendered three ways, with its facts JSON alongside | Exact-mm retargeting and the two modes. Replaces stitched plate 09. |
| **B. File to figure** | Nature 183 mm | Structure auto-built from a CIF · Rietveld from a raw pattern with computed R_wp · Bragg ticks derived from the CIF cell · refined-parameter table | No hand-typed numbers, and the cross-panel lattice check. |
| **C. The reviewer plate** | Science 184 mm | A typical submitted Matplotlib figure with `check_matter` findings pinned to the offending marks, beside the `mm.fix` output | The audit as a product. Mirrors mintfig's README before/after. |
| **D. An MLIP benchmark an agent can defend** | Nature 183 mm | Energy, force and stress density parity at 10⁵+ points · error by element on the periodic table · learning curve · phonon dispersion, DFT against MLIP | Claim-checked MAE in the headline, rasterised density inside a vector plate. |
| **E. A battery cell's life** | Nature Energy 183 mm | Voltage curves by cycle · dQ/dV · retention with coulombic efficiency · rate capability · EIS before and after with fitted circuit | Tier 1 electrochemistry on an open cycling dataset; retention and R_ct computed. |
| **F. Microscopy with integrity** | Science 120 mm | STEM image with scale bar read from file metadata · FFT with indexed spots matched to the CIF · EDS composite and line profile · particle-size distribution with n | Calibration from metadata, d-spacing claim checked against the FFT, contrast limits stated in the caption. |
| **G. Operando catalysis** | JACS 177.8 mm | XANES edge shift · EXAFS R-space fit · active-site structure with bond-length callouts · free-energy profile with computed limiting step | XAS forms; the EXAFS fit distance must agree with the structure panel. |
| **H. Campaign round report** | Adv. Mater. 180 mm and chat | Best-so-far trace · ternary map of sampled compositions · Pareto front · hull with new stable phases · thumbnails of the top three structures | The figure an autonomous lab agent sends after each round, updated by `matter_edit`. |

Build order: A and C after Phase 1; B after Phase 2; D next (largest audience overlap with mintfig's ML users); then E, F, G, H as their forms land.

Candidate open data: Materials Project and COD for structures, a GSAS-II tutorial set or deposited pattern for B, an open cycling dataset for E, MPtrj or Matbench Discovery for D. Licences are confirmed per plate before any of it is committed.

## 5. Risks

- **3D render time** at 600–1000 dpi and for cells with hundreds of atoms is unmeasured. Measure in Phase 0; cache rasters.
- **Spec size** when arrays are embedded in PNG metadata. Reference-plus-hash for anything large.
- **Heuristic rules on third-party figures** can produce false positives. `matter-bench` reports the rate, and uncertain rules ship as warnings.
- **Scope creep in forms.** The admission bar is the control.
- **Publisher specs drift.** `last_verified` dates and a test that fails when a spec is older than a set age.

## 6. Done means

- Every kind round-trips through JSON; every gallery plate rebuilds from its `figure.json`.
- Every plate passes preflight at single- and double-column for its journal, at exact width.
- Wrong numbers in a takeaway are caught for all computed quantities.
- `mintmatter plot some.cif` yields a shippable panel with no arguments.
- Published `matter-bench` and agent-eval numbers, with their caveats.
