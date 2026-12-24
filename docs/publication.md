# Publication figures

**Start with [`mint.compose`](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/references/compose.md)** (`mintfig compose`, or the `mint_compose` MCP tool). [See seven of its plates](https://blaiszik.github.io/mintfig/plates/). It draws a whole plate from data and one sentence, with the layout solved, the statistics computed and the legend drafted. The rest of this page covers `mint.Plate`, for figures you draw yourself in Matplotlib.

`mint.Plate` and `mintfig run` build figures at a journal's exact column width in millimetres, with sans-serif TrueType (Type 42) fonts embedded in the PDF or SVG, Illustrator-friendly `gid=` layer names, a CMYK gamut preflight, a drafted caption, and colour-blind and greyscale proof sheets. Install the PDF checks with `pip install "mintfig[pub]"`.

Convert an existing `mint.explain` figure with `mint.pub.to_publication(fig, journal="nature")`, or build a multi-panel plate with `mint.Plate(...)`. For a script, expose `build(journal="nature") -> mint.Plate` and run:

```bash
mintfig run plot.py --journal nature --bundle out/ --json
```

Exit `0` means `out/preview.png` is ready, `1` means fix each `severity == "error"` issue with its `fix_hint`, and `2` means the script contract or the script itself failed. The agent-facing version of this workflow, with the script contract and the Tufte helpers, is [`references/publication.md`](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/references/publication.md).

![The same three-panel figure built for Nature (183 mm) and Science (184 mm) by changing one journal argument](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/nature_vs_science.png)

| Target | Width presets (mm) | Body / tick / panel label | Panel labels | Combination / line-art DPI |
| :--- | :--- | :---: | :---: | :---: |
| Nature (`nature`) | `single`: 89 · `mid`: 120 · `double`: 183 | 6.5 / 6.0 / 8.0 pt | `a, b, c` | 500 / 1000 |
| Science (`science`) | `single`: 57 · `double`: 121 · `full`: 184 | 7.0 / 6.0 / 10.0 pt | `A, B, C` | 600 / 1200 |
| Science Advances (`science_advances`) | `single`: 90 · `mid`: 144 · `double`: 184 | 8.0 / 7.0 / 9.0 pt | `A, B, C` | 600 / 1200 |
| Cell (`cell`) | `single`: 85 · `mid`: 114 · `double`: 174 | 7.0 / 6.0 / 8.5 pt | `A, B, C` | 500 / 1000 |
| PNAS (`pnas`) | `single`: 87 · `mid`: 114 · `double`: 178 | 7.0 / 6.5 / 9.0 pt | `A, B, C` | 600 / 1200 |
| NeurIPS (`neurips`) | `single`: 67 · `mid`: 111.8 · `double`: 139.7 | 7.5 / 6.5 / 8.5 pt | `a, b, c` | 500 / 1000 |
| ACS journals (`acs`) | `single`: 84.6 · `double`: 177.8 | 7.0 / 6.0 / 8.0 pt (min 4.5) | `(a), (b), (c)` | 600 / 1200 |
| Advanced Materials, Wiley-VCH (`wiley`) | `single`: 85 · `double`: 178 | 10 / 10 / 12 pt (min 10) | `a, b, c` | 600 / 1200 |
| RSC journals (`rsc`)\* | `single`: 83 · `double`: 171 | 7.0 / 6.0 / 8.0 pt | `(a), (b), (c)` | 600 / 1200 |
| Physical Review, APS (`aps`) | `single`: 85.7 · `mid`: 128.6 · `double`: 179.3 | 9.0 / 8.0 / 9.0 pt (min 8) | `(a), (b), (c)` | 600 / 1200 |

\* RSC states no font sizes, so the `rsc` type scale is a house default; its widths and 600 dpi floor are RSC's. Science's HTML instructions give 5.7 / 12.1 / 18.4 cm columns, while its 2025 figure guide draws a 9 / 18.3 cm grid, available as the `guide-1col` (90) and `guide-2col` (183) presets. Each spec's `source_url` names the page its numbers come from, and `mintfig specs` shows the date it was last checked.

`screen` is also accepted. [Nature, Science, Cell and NeurIPS plates in the gallery](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md#publication-figures-mintfigure-mintplate-mintfig-run).
