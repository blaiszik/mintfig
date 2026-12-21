# Themes and palettes

A theme (`style=`) sets the surface: background, type, rules and ink. A palette (`palette=`) sets the series colours. Any theme combines with any palette.

There are 19 themes: the curated `prism` (alias `npg`), `folio`, `nordic`, `obsidian` and `monograph` (alias `ivory`), plus `mintfig` (the default), `mint`, `pine` (alias `mint_dark`), `botanical`, `editorial`, `paper`, `bold`, `dark`, `mono`, `sketch`, `ink_paper` (alias `ink`), `starlight` (alias `celestial`), `swiss` (the poster default) and `fieldnotes` (aliases `notebook`, `tufte`).

`fieldnotes` sets warm paper, an old-style serif and handwritten notes. It uses the best hand font installed; put a font file in `src/mintfig/assets/fonts/` to have mintfig register it.

There are 11 palettes, each checked for separation under simulated colour-blindness and in greyscale: `mint`, `spearmint`, `matcha`, `glacier`, `mineral` (no yellow), `default`, `okabe_ito`, `tol`, `earth`, `ocean` and `berry`.

Set a repository default with the `MINTFIG_STYLE` environment variable or a `[tool.mintfig]` table in `pyproject.toml`.

![mintfig colour palettes, surface themes, and colormaps](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/explain_themes/palettes_overview.png)

| `style="folio"` (editorial serif) | `style="nordic"` (light mint) | `style="obsidian"` (dark) |
| :---: | :---: | :---: |
| ![folio theme](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/palette_matching/npg_editorial_serif.png) | ![nordic theme](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/palette_matching/nordic_emerald_slate.png) | ![obsidian dark theme](https://raw.githubusercontent.com/blaiszik/mintfig/main/gallery/output/palette_matching/pine_obsidian_dark.png) |

[15 of the themes and all 11 palettes side by side](https://github.com/blaiszik/mintfig/blob/main/gallery/README.md#themes--color-palettes)
