# mintfig demo videos (Remotion)

Two 40-second social clips, each in 1920×1080 and 1080×1080, 30 fps, silent, and a 19-second
terminal showcase (1920×1080 MP4 and the 1280×720 README GIF).

**`MintCheck` / `MintCheckSquare`** (`src/Video.tsx`) sell `mint.check`: the figure an agent
ships today, `mintfig check` catching its wrong number and unreadable text, the fixed figure,
`mint.explain`, and the figure-bench numbers. `make_assets.py` draws the figures and runs
`mint.check` on them (the terminal text is that output, lightly trimmed to fit). The bench
numbers are the final-submission rows of `evals/figure_bench/runs/compare_r6_b1_u1.md`
(u1 plain Matplotlib vs r6 mintfig).

**`AgentReply` / `AgentReplySquare`** (`src/AgentVideo.tsx`) sell the reply itself: an
agent's wall-of-numbers paragraph becomes prose with mintchip chips (and a chip's popover),
then a mintchip table, then a mintfig figure in the chat with a hover tooltip and
click-to-cite, then the same report as plain text in a terminal. `make_agent_assets.py`
writes `src/agent_assets.json`: mintchip's HTML chips, popover, table and stylesheet, and
mintfig's interactive HTML fragment, used as-is. The fragment's script is dropped, and the
video reproduces its hover with the page's own rules: the tooltip is the mark's aria-label,
centred above it, and the click note is `copied: <file> · <panel> · <name @ x = value>`. The
terminal lines are `mintchip render`, `mintchip table` and `mint.load(...).to_text()`. It
needs mintchip importable (`../../../mintchip/src` by default).

**`MatrixShowcase` / `MatrixShowcaseGif`** (`src/MatrixVideo.tsx`, 19 s) show charts in a plain
terminal with the 2×4 dot-matrix mode: a training-curve chart, one spec as a PNG and as
terminal text, a 24-bit colour heatmap, a scatter that switches to `--no-color` glyphs, and
`uvx mintfig demo`. `make_matrix_video.py assets` runs each command shown (in
`gallery/output/terminal/`, on the gallery's JSON specs) and saves its stdout as a terminal
PNG in `public/matrix/`, with sizes and commands in `src/matrix_assets.json`.
`make_matrix_video.py gif --render` renders the 1280×720, 12 fps composition to PNG frames and
encodes `gallery/output/terminal/matrix_showcase.gif` with `make_readme_gifs.py`'s encoder.

```bash
npm install
npm run assets                 # MintCheck: public/{before,after,mintfig}.png, src/assets.json
npm run assets:agent           # AgentReply: public/loss.png, src/agent_assets.json
npm run assets:matrix          # MatrixShowcase: public/matrix/*.png, src/matrix_assets.json
npm run gif:matrix             # gallery/output/terminal/matrix_showcase.gif
npm run render:matrix          # out/mintfig-matrix-16x9.mp4
npm run studio                 # preview
npm run render                 # out/mintfig-check-16x9.mp4
npm run render:square          # out/mintfig-check-1x1.mp4
npm run render:agent           # out/agent-reply-16x9.mp4
npm run render:agent:square    # out/agent-reply-1x1.mp4
```

`remotion.config.ts` points the renderer at the system Google Chrome: on the Mac this was
built on, Remotion's bundled chrome-headless-shell never fires `requestAnimationFrame`
and every render hangs at "Waiting for root component to load".
