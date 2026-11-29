# Publication figures

`mint.Plate` and `mintfig run` build figures at a journal's exact column width in millimetres, with sans-serif TrueType (Type 42) fonts embedded in the PDF or SVG, Illustrator-friendly `gid=` layer names, a CMYK gamut preflight, a drafted caption, and colour-blind and greyscale proof sheets. Install the PDF checks with `pip install "mintfig[pub]"`.

Convert an existing `mint.explain` figure with `mint.pub.to_publication(fig, journal="nature")`, or build a multi-panel plate with `mint.Plate(...)`. For a script, expose `build(journal="nature") -> mint.Plate` and run:

```bash
mintfig run plot.py --journal nature --bundle out/ --json
```

Exit `0` means `out/preview.png` is ready, `1` means fix each `severity == "error"` issue with its `fix_hint`, and `2` means the script contract or the script itself failed. The agent-facing version of this workflow, with the script contract and the Tufte helpers, is [`references/publication.md`](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/references/publication.md).

![The same three-panel climate figure built for Nature (183 mm) and Science (184 mm) by changing one journal argument](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/nature_vs_science.png)

| Target | Width presets (mm) | Body / tick / panel label | Panel labels | Combination / line-art DPI |
| :--- | :--- | :---: | :---: | :---: |
| Nature (`nature`) | `single`: 89 · `mid`: 120 · `double`: 183 | 6.5 / 6.0 / 8.0 pt | `a, b, c` | 500 / 1000 |
| Science (`science`) | `single`: 55 · `double`: 120 · `full`: 184 | 7.0 / 6.0 / 8.5 pt | `A, B, C` | 600 / 1200 |
| Cell (`cell`) | `single`: 85 · `mid`: 114 · `double`: 174 | 7.0 / 6.0 / 8.5 pt | `A, B, C` | 500 / 1000 |
| PNAS (`pnas`) | `single`: 87 · `mid`: 114 · `double`: 178 | 7.0 / 6.5 / 9.0 pt | `A, B, C` | 600 / 1200 |
| NeurIPS (`neurips`) | `single`: 67 · `mid`: 111.8 · `double`: 139.7 | 7.5 / 6.5 / 8.5 pt | `a, b, c` | 500 / 1000 |

`science_advances` and `screen` are also accepted. [Nature, Science, Cell and NeurIPS plates in the gallery](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md#publication-figures-mintfigure-mintplate-mintfig-run).
