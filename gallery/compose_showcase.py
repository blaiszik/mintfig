"""Journal plates from ``mint.compose``: the six blueprints, and one plate in every look.

Run from the repository root with ``python gallery/compose_showcase.py [name ...]``. All data
are synthetic and every legend says so. Each PNG carries its spec: ``mint.recompose(png, ...)``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mintfig as mint
from mintfig._compose.blueprints import BLUEPRINTS, blueprint
from mintfig._compose.looks import LOOKS

OUT = Path(__file__).resolve().parent / "output" / "compose"


def main(names: list[str]) -> None:
    for name in names:
        plate = mint.compose(blueprint(name))
        if not plate.ship:
            raise SystemExit(f"{name}: {plate.issues}")
        plate.save(OUT / f"{name}.png", dpi=300)
        (OUT / f"{name}.md").write_text(plate.caption_markdown + "\n", encoding="utf-8")
        print(plate)
    if names != list(BLUEPRINTS):
        return
    materials = mint.compose(blueprint("materials"))
    materials.save_page(OUT / "page_proof.png", dpi=170)
    for look in LOOKS:
        mint.recompose(blueprint("microbiology"), look=look).save(OUT / f"look_{look}.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1:] or list(BLUEPRINTS))
