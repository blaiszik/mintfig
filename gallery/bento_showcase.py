"""Build the bento gallery: four keynote-style boards of rounded tiles, on real data.

Run from the repository root; name stems to build only some of them::

    python gallery/bento_showcase.py
    python gallery/bento_showcase.py 01 03
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODULES = ("fig01_night_board", "fig02_spec_sheet", "fig03_power_dashboard", "fig04_one_call")


def main(argv: list[str]) -> None:
    for name in MODULES:
        if not argv or any(name.startswith(f"fig{a}") for a in argv):
            importlib.import_module(f"bento.{name}").build()


if __name__ == "__main__":
    main(sys.argv[1:])
