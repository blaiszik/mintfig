# Journal plates with `mint.compose`

One call draws a finished multi-panel figure: exact column width, solved layout, one colour per condition, statistics computed from the raw data, a drafted legend, and checks. The same thing is `mintfig compose` on the command line and the `mint_compose` MCP tool.

## The loop

1. **Write the finding** as the first argument. It opens the legend, and its numbers are checked against the data.
2. **Give raw observations, not summaries.** Replicates become means with 95% confidence intervals, points stay visible, and exact P values come from the test named in the legend.
3. **Mark the proof** with `"hero": true` so it gets the most room. Four to seven panels read best (12 at most).
4. **Draw, then look at the image.** Fix issues with `blocks_ship`, then read `plate.review()`: hierarchy, unused page, colour distance, undefined n.
5. **Deliver** with `plate.bundle("fig1/")` and paste `plate.caption`. Edit later from the PNG alone with `mint.recompose`.

## Panel forms

Pick by the question. `mintfig compose --kinds <kind>` (or MCP `help="<kind>"`) lists every argument.

| Kind | Question it answers |
| :--- | :--- |
| `groups` | How does a measured value differ between conditions? (raw points, distribution, exact P) |
| `lines` | How does a value change along time, dose, distance or steps? (replicates become means with intervals) |
| `bars` | How large is a total, rate or count per category? (bars from zero, replicates drawn on top) |
| `scatter` | How do two measurements relate? (fit with 95% band, r and P; parity; marginal densities) |
| `dose` | What is the potency? (four-parameter Hill fits with EC50 and its confidence interval) |
| `survival` | Does time to an event differ between groups? (Kaplan–Meier, log-rank P, numbers at risk) |
| `forest` | How large is each effect, and does its interval exclude no effect? |
| `ridges` | How does a whole distribution, or a spectrum, shift along an ordered series? |
| `stack` | How does the make-up of a whole change between samples or along x? |
| `embedding` | Which groups exist in high-dimensional data? (UMAP, t-SNE or PCA maps with labels on the clusters) |
| `volcano` | Which features change, by how much, and how surely? (thresholds, counts, top names) |
| `heatmap` | What structure does a table of values have? (clustered rows, diverging scale, named callouts) |
| `dotplot` | Which marker is on in which group? (dot size = fraction or significance, colour = level) |
| `field` | What does a 2-D map or micrograph look like? (scale bar, contours, zoomed inset, labelled regions) |
| `surface` | What shape does a landscape have? (rendered 3-D energy, fitness or loss surface, with a path and named states) |
| `schematic` | How was the study done? (a workflow of pictograms with arrows, or a closed loop) |

All forms take `title`, `data`, `hero`, `aspect`, `legend` (replaces the drafted sentence) and `note`. `data` is a file (.csv .tsv .json .npy .png .tif), a list of rows, or `{column: [values]}`; the other arguments may then name its columns. Any `mint.*` panel and any mintmatter `matter.*` kind can sit in the same plate.

A bare file path is a panel too. The form follows from the columns: `log2fc` + `padj` is a volcano, `umap1` + `umap2` an embedding, `time` + `event` a survival curve, `hr` + `low` + `high` a forest plot, a dose column a Hill fit, a grid a map. Lab files (CIF, XRD, impedance, spectra) go to mintmatter when it is installed.

## Plate settings

| Setting | Meaning |
| :--- | :--- |
| `journal` | `nature` (default), `science`, `cell`, `pnas`, ...: widths, type sizes, panel letters |
| `width`, `height` | mm, or the journal's width name (`single`, `double`); height is solved |
| `layout` | rows of panel letters, `"aab/aac/ddd"`; leave it out to have it solved |
| `look` | `atlas` (blue, red), `ember` (red, warm), `lagoon` (teal, coral), `orchid` (violet, rose), `mineral` (green, ochre); each is tested for colour-blind readers |
| `control` | the reference condition, grey on every panel |
| `focus` | the conditions that keep their colour; the rest go quiet |
| `colors`, `source`, `note` | fixed colours; the data source; a closing sentence |

## Command line

```bash
mintfig compose --blueprint clinical --into fig2/          # finished plate + data files to overwrite
mintfig compose fig2/plate.json --out fig2.pdf --page proof.png --review
mintfig compose growth.csv counts.csv scan.cif -t "The finding" --out fig1.png
mintfig compose fig1.png --look ember --set b.log=true --out fig1b.png
```

Exit `0` is ready, `1` means a check blocks it, `2` is an error with a fix hint. `--json` prints the summary. `--page` sets the plate at true size on a page with its legend.

## Judgement the tool cannot make

- Say what one observation is (`n_of="mice"`). Cells from three animals are n = 3, not n = 300: average within the animal first.
- `compare` tests only the pairs you name, with Holm correction for several. Choose them before looking.
- `paired` needs the same order in both groups. `mannwhitney` is for ranks or heavy tails.
- Blueprint data are synthetic, and the legend says so. Replace every file and the `note` before use.
