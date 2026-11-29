"""Assets and README GIF for the ``MatrixShowcase`` terminal video (``src/MatrixVideo.tsx``).

``assets`` writes the gallery's JSON specs, runs the exact command shown on each shot, and
saves its stdout as a terminal PNG in ``public/matrix/`` (plus the one ``mintfig explain``
PNG), with ``src/matrix_assets.json`` holding each shot's size and command. ``gif`` renders
the ``MatrixShowcaseGif`` composition to lossless PNG frames with Remotion and encodes
``gallery/output/terminal/matrix_showcase.gif`` with the README GIF encoder.

Usage (from this directory):
    python make_matrix_video.py assets
    python make_matrix_video.py gif --render                 # render frames, then encode
    python make_matrix_video.py gif --frames-dir DIR         # encode frames already rendered
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "gallery"))

import braille_terminal_gallery as gallery
from make_readme_gifs import png_sequence_to_gif

PUBLIC = HERE / "public" / "matrix"
ASSETS_JSON = HERE / "src" / "matrix_assets.json"
GIF_PATH = REPO_ROOT / "gallery" / "output" / "terminal" / "matrix_showcase.gif"
GIF_FPS = 12
# The shots run in the folder that holds the gallery specs, shown as the window title.
SHOT_CWD = gallery.OUT_DIR
WINDOW_TITLE = f"mintfig/{gallery.OUT_REL}"
PROMPT = "\x1b[38;2;56;221;169m$\x1b[0m "
# render_ansi_to_png chrome (1x px): margins 2 × 14, title bar 40, padding 18 above, 22 below.
TEXT_TOP_PX = 14 + 40 + 18
CHROME_PX = 2 * 14 + 40 + 18 + 22

TREND, SCATTER, HEAT = "01_trend_ci_band", "03_relate_pareto_fit", "06_matrix_confusion_truecolor"

# name -> (command exactly as shown, typed in SHOT_CWD; terminal font px, 1:1 in the 1280x720 GIF)
TERMINAL_SHOTS: dict[str, tuple[list[str], int]] = {
    "trend": (["mintfig", "show", f"{TREND}.json", "--matrix", "--width", "84"], 20),
    "scatter_narrow": (["mintfig", "show", f"{SCATTER}.json", "--matrix", "--width", "52"], 19),
    "heatmap": (["mintfig", "show", f"{HEAT}.json", "--matrix", "--width", "84"], 20),
    "scatter": (["mintfig", "show", f"{SCATTER}.json", "--matrix", "--width", "86"], 20),
    "scatter_mono": (
        ["mintfig", "show", f"{SCATTER}.json", "--matrix", "--width", "86", "--no-color"],
        20,
    ),
}
PNG_SHOT = ("scatter_png", ["mintfig", "explain", f"{SCATTER}.json", "--out", "pareto.png"])


def build_assets() -> dict[str, dict[str, object]]:
    from PIL import Image

    PUBLIC.mkdir(parents=True, exist_ok=True)
    for ex in gallery.EXAMPLES:
        if ex.slug in (TREND, SCATTER, HEAT):
            gallery.write_spec(ex)

    meta: dict[str, dict[str, object]] = {}
    for name, (argv, font_px) in TERMINAL_SHOTS.items():
        command = shlex.join(argv)
        output = gallery.run_cli(argv, cwd=SHOT_CWD)
        out = PUBLIC / f"{name}.png"
        gallery.render_ansi_to_png(
            f"{PROMPT}{command}\n{output}",
            out,
            title=WINDOW_TITLE,
            badge="",
            font_size=font_px,
            title_size=round(font_px * 0.8),
            prompt=False,
        )
        w, h = Image.open(out).size
        rows = 1 + len(output.splitlines())
        meta[name] = {
            "src": f"matrix/{out.name}",
            "w": w,
            "h": h,
            "rows": rows,
            "textTop": TEXT_TOP_PX,
            "rowH": round((h - CHROME_PX) / rows, 2),
            "command": command,
        }
        print(f"{out.relative_to(HERE)} {w}x{h}  <-  {command}")

    name, argv = PNG_SHOT
    out = PUBLIC / f"{name}.png"
    # Same command and spec; only the output path differs from the one shown.
    gallery.run_cli([*argv[:-1], str(out)], cwd=SHOT_CWD)
    w, h = Image.open(out).size
    meta[name] = {"src": f"matrix/{out.name}", "w": w, "h": h, "command": shlex.join(argv)}
    print(f"{out.relative_to(HERE)} {w}x{h}  <-  {shlex.join(argv)}")

    ASSETS_JSON.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {ASSETS_JSON.relative_to(HERE)}")
    return meta


def render_frames(frames_dir: Path) -> None:
    """Render the MatrixShowcaseGif composition to a lossless PNG sequence."""
    subprocess.run(
        [
            str(HERE / "node_modules" / ".bin" / "remotion"),
            "render",
            "src/index.ts",
            "MatrixShowcaseGif",
            str(frames_dir),
            "--sequence",
            "--image-format=png",
            "--concurrency=2",
        ],
        cwd=HERE,
        check=True,
    )


def build_gif(frames_dir: Path) -> None:
    raw, kept, kb = png_sequence_to_gif(
        frames_dir, GIF_PATH, fps=GIF_FPS, width=1280, height=720, hold_end_ms=0
    )
    print(f"{GIF_PATH.relative_to(REPO_ROOT)}: {raw} frames -> {kept} kept, {kb:.1f} KB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("assets", help="Run the shown commands and write public/matrix/ + src/matrix_assets.json.")
    gif = sub.add_parser("gif", help="Encode gallery/output/terminal/matrix_showcase.gif.")
    gif.add_argument("--render", action="store_true", help="Render the frames with Remotion first.")
    gif.add_argument("--frames-dir", type=Path, default=None, help="PNG frame directory.")
    args = parser.parse_args()

    if args.cmd == "assets":
        build_assets()
        return 0
    if args.render:
        with tempfile.TemporaryDirectory(prefix="mintfig_matrix_frames_") as tmp:
            frames = args.frames_dir or Path(tmp)
            render_frames(frames)
            build_gif(frames)
        return 0
    if args.frames_dir is None:
        parser.error("gif needs --render or --frames-dir")
    build_gif(args.frames_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
