"""Build the bento gallery: six keynote-style boards of rounded tiles, on real data.

Run from the repository root; name stems to build only some of them::

    python gallery/bento_showcase.py
    python gallery/bento_showcase.py 01 03
"""

from __future__ import annotations

import base64
import html
import importlib
import io
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODULES = ("fig01_night_board", "fig02_spec_sheet", "fig03_power_dashboard", "fig04_one_call", "fig05_mintfig", "fig06_osi")


BOARDS = (
    ("04_one_call", "A year of earthquakes", "One mint.bento call.",
     "Dark board of tiles about 7,671 earthquakes in 2026: by month, by depth, by strength and by energy"),
    ("01_night_board", "39,987 nearby stars", "Placed by hand on the same canvas.",
     "Dark board of tiles about Gaia stars around a glowing chart of color against brightness"),
    ("02_spec_sheet", "GPT-2 small as a spec sheet", "One gradient runs across every tile.",
     "Light board of GPT-2 small specifications around a glowing chip"),
    ("03_power_dashboard", "The power behind AI data centers", "Block heights are to scale.",
     "Dashboard of AI data center power with isometric blocks, a gauge, bars, lines, rings and a site grid"),
    ("05_mintfig", "mintfig itself", "Counts are read from the package.",
     "Dark board about mintfig: 14 kinds of figure, a star chart printed as terminal text, benchmark bars, 19 looks and journal widths"),
    ("06_osi", "Open Scientific Intelligence", "The lab’s own colors, from its public site.",
     "Navy board about Open Scientific Intelligence: a five-petal star, hackathon growth, six lit neurons, research results and principles"),
)
STYLE = """
body { margin: 0; background: #F4F5F7; color: #14161A; font: 17px/1.5 system-ui, -apple-system, sans-serif; }
main { max-width: 1280px; margin: 0 auto; padding: 48px 20px 64px; }
h1 { font-size: 40px; line-height: 1.1; margin: 0 0 8px; }
h2 { font-size: 22px; margin: 48px 0 0; }
p { margin: 2px 0 14px; color: #5A5D64; }
img { display: block; width: 100%; height: auto; border-radius: 14px; }
@media (prefers-color-scheme: dark) { body { background: #0E0F12; color: #F2F3F5; } p { color: #A4A8B0; } }
"""


def page() -> Path:
    """All the boards in one self-contained page, which the docs site picks up."""
    folder = Path(__file__).resolve().parent / "output" / "bento"
    parts = []
    for stem, title, note, alt in BOARDS:
        buffer = io.BytesIO()
        Image.open(folder / f"{stem}.png").convert("RGB").save(buffer, "WEBP", quality=90)
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        parts.append(f'<h2>{html.escape(title)}</h2>\n<p>{html.escape(note)}</p>\n'
                     f'<img alt="{html.escape(alt, quote=True)}" src="data:image/webp;base64,{data}">')
    out = folder / "bento_boards.html"
    out.write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>mintfig bento boards</title><style>{STYLE}</style></head>\n<body><main>\n<h1>Bento boards</h1>\n"
        "<p>Keynote-style boards, drawn with mintfig.</p>\n" + "\n".join(parts) + "\n</main></body></html>\n",
        encoding="utf-8",
    )
    print(f"OK  {out.name}")
    return out


def main(argv: list[str]) -> None:
    for name in MODULES:
        if not argv or any(name.startswith(f"fig{a}") for a in argv):
            importlib.import_module(f"bento.{name}").build()
    page()


if __name__ == "__main__":
    main(sys.argv[1:])
