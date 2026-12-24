"""A README-sized GIF from the 60 fps frames: motion at 10 fps, still moments held.

    python gallery/iconic/motion/make_gif.py <frame-dir> <out.gif> [width=400]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from mintfig.iconic import RAMPS

#: start second, end second, seconds of film per GIF frame, how long that frame shows (ms)
CUTS = [
    (0.0, 2.6, 1.3, 800), (2.6, 8.0, 0.1, 100), (8.0, 9.8, 0.9, 900), (9.8, 14.4, 0.1, 100),
    (14.4, 15.2, 0.4, 400), (15.2, 21.6, 0.4, 400), (21.6, 24.8, 0.1, 100), (24.8, 27.6, 1.4, 1400), (27.6, 31.6, 0.2, 100),
]


def star_palette() -> Image.Image:
    """One palette for the whole film: each star color, and the text, fading into the night ground."""
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
    ramp, ground = np.array([rgb(h) for h in RAMPS["stellar"]]), rgb("#080C18")
    at = np.linspace(0, len(ramp) - 1, 11)
    hues = [*(np.array([np.interp(x, range(len(ramp)), ramp[:, k]) for k in range(3)]) for x in at),
            rgb("#EEF4FF"), rgb("#93A6C8")]
    levels = (0.05, 0.10, 0.17, 0.25, 0.35, 0.47, 0.62, 0.80, 1.0)
    colors = [ground, *(ground + (hue - ground) * level for hue in hues for level in levels)]
    image = Image.new("P", (1, 1))
    image.putpalette(np.rint(colors).astype(np.uint8).tobytes())
    return image


def main(folder: str, out: str, width: int = 400) -> None:
    picks: list[tuple[int, int]] = []
    for start, end, every, show in CUTS:
        picks += [(round((start + i * every) * 60), show) for i in range(round((end - start) / every))]
    size = (width, width * 5 // 4)
    frames = [Image.open(Path(folder) / f"{n:05d}.jpg").convert("RGB").resize(size, Image.Resampling.LANCZOS)
              for n, _ in picks]
    palette = star_palette()
    flat = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    flat[0].save(out, save_all=True, append_images=flat[1:], duration=[show for _, show in picks], loop=0, optimize=False)
    seconds = sum(show for _, show in picks) / 1000
    print(f"OK  {Path(out).name}  {len(flat)} frames  {seconds:.1f} s  {Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
