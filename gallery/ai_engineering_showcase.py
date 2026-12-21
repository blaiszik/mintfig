"""AI engineering showcase: seven ship-gated figures on real, vendored benchmark data.

Each figure lives in its own short module under ``gallery/ai_engineering/`` and
demonstrates one reusable pattern. Every plotted number is read from the
snapshots in ``gallery/ai_engineering/data/`` (URLs, hashes, licences and
credits in ``MANIFEST.json``; refresh with ``data/fetch.py``). The design bar the
figures are held to is ``gallery/ai_engineering/CONTRACT.md``.

==  ============================  ===========================  ===============================
 #  Output stem                   Pattern                      Data
==  ============================  ===========================  ===============================
 1  01_frontierswe_ladder         interval ladder              FrontierSWE V2 runs
 2  02_arc_agi2_frontier_dark     cost-quality frontier        ARC-AGI-2 score vs cost per task
 3  03_capability_trend           frontier trend with fit      Epoch Capabilities Index
 4  04_effort_cost                effort ladder                CursorBench by reasoning level
 5  05_audit_before_after         audit before/after           FrontierSWE top four
 6  06_eval_pr_card_light/_dark   decision card                FrontierSWE score and cost
 7  07_paired_flip_ledger         paired flip ledger           SWE-bench paired outcomes
==  ============================  ===========================  ===============================

Run from the ``mintfig`` repository root::

    PYTHONPATH=src .venv/bin/python gallery/ai_engineering_showcase.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIGURES = (
    "fig01_frontierswe_ladder",
    "fig02_arc_frontier",
    "fig03_capability_trend",
    "fig04_effort_cost",
    "fig05_audit_before_after",
    "fig06_pr_card",
    "fig07_paired_flips",
)


def main() -> None:
    from ai_engineering._common import OUT_DIR

    for name in FIGURES:
        module = importlib.import_module(f"ai_engineering.{name}")
        module.build(OUT_DIR)
        print(f"    {module.STEM}: {module.PATTERN}")
    print(f"\nAll {len(FIGURES)} AI engineering showcase figures verified and written to {OUT_DIR}")


if __name__ == "__main__":
    main()
