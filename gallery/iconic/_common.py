"""Shared loaders for the iconic gallery: vendored CSV snapshots in, saved posters out."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parents[1] / "output" / "iconic"


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    return json.loads((DATA_DIR / "MANIFEST.json").read_text(encoding="utf-8"))


def rows(name: str) -> list[dict[str, str]]:
    """Rows of one snapshot, e.g. ``rows("eci_scores.csv")``."""
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def credit(name: str) -> str:
    """The figure's source line: dataset credit and retrieval date, from the manifest."""
    info = manifest()
    entry = info["files"][name]
    return f"{entry['credit']}; retrieved {entry.get('retrieved_at', info['retrieved_at'])}"


def ship(card: Any, stem: str, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Save ``<stem>.png``; refuse a poster that fails the ship gate or has any open issue."""
    summary = card.summary()
    assert summary["ship"] and not summary["issues"], f"{stem}: {summary['issues']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = card.save(out_dir / f"{stem}.png")
    plt.close(card.fig)
    print(f"OK  {stem}.png  {saved['pixels']}")
    return saved
