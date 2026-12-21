"""Build the iconic gallery: ten posters on real data, from five reusable forms.

Run from the repository root; name stems to build only some of them::

    python gallery/iconic_showcase.py
    python gallery/iconic_showcase.py 01 05
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODULES = (
    "fig01_benchmark_fuses", "fig02_compute_starfield", "fig03_frontier_tide",
    "fig04_lead_relay", "fig05_star_atlas", "fig06_new_leader", "fig07_restless_edges",
    "fig08_power_on", "fig09_inside_gpt2", "fig10_charge_bands",
)


def main(argv: list[str]) -> None:
    for name in MODULES:
        if not argv or any(name.startswith(f"fig{a}") for a in argv):
            importlib.import_module(f"iconic.{name}").build()


if __name__ == "__main__":
    main(sys.argv[1:])
