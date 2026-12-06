"""Shared, frozen helpers for the AI engineering showcase figures.

Figure modules import from here and from ``mintfig`` only. Everything they plot
is read from the vendored snapshots in ``data/`` (see ``data/MANIFEST.json`` and
``data/fetch.py``); no figure module contains a hand-typed benchmark number.

Each figure module exposes::

    STEM: str        # output filename stem, e.g. "01_frontierswe_ladder"
    PATTERN: str     # the reusable pattern name, e.g. "interval ladder"
    def build(out_dir: Path = OUT_DIR) -> dict[str, Any]: ...
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mintfig as mint

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
OUT_DIR = PACKAGE_DIR.parent / "output" / "ai_engineering"

SWEBENCH_FILE = "swebench_verified_mini_v2.json"


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    """Return the snapshot manifest (URLs, hashes, licenses, credits, retrieval date)."""
    return json.loads((DATA_DIR / "MANIFEST.json").read_text(encoding="utf-8"))


def credit(*snapshots: str) -> str:
    """Build a figure ``source=`` line from the manifest credits of the snapshots used.

    ``credit("swebench_verified_mini_v2.json")`` ->
    ``"SWE-bench Verified leaderboard, swebench.com (mini-SWE-agent v2.0.0 runs); retrieved 2026-12-05"``
    """
    info = manifest()
    seen: list[str] = []
    for name in snapshots:
        text = info["files"][name]["credit"]
        if text not in seen:
            seen.append(text)
    return f"{'; '.join(seen)}; retrieved {info['retrieved_at']}"


@lru_cache(maxsize=1)
def swebench() -> dict[str, Any]:
    """SWE-bench Verified, mini-SWE-agent v2.0.0 runs (like-for-like harness), best first."""
    return json.loads((DATA_DIR / SWEBENCH_FILE).read_text(encoding="utf-8"))


def swebench_run(name_prefix: str) -> dict[str, Any]:
    """Return the single run whose name starts with ``name_prefix`` (raises if not exactly one)."""
    hits = [run for run in swebench()["runs"] if run["name"].startswith(name_prefix)]
    if len(hits) != 1:
        raise KeyError(f"{name_prefix!r} matched {[run['name'] for run in hits]}")
    return hits[0]


def epoch_rows(name: str) -> list[dict[str, str]]:
    """Rows of one Epoch AI Benchmarking Hub table, e.g. ``epoch_rows("frontierswe_external.csv")``."""
    with (DATA_DIR / "epoch" / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_and_verify(exp: mint.Explanation, stem: str, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Enforce the ship gate, then write ``<stem>.png`` and a round-tripping ``<stem>.spec.json``."""
    summary = exp.summary()
    issues = list(summary.get("issues") or ())
    blocking = [issue for issue in issues if issue.get("blocks_ship")]
    assert summary["ship"] is True, f"{stem}: ship=False; blocking={blocking}; all={issues}"
    for rule in ("claim_number_mismatch", "text_overlaps"):
        hits = [issue for issue in issues if issue.get("rule") == rule]
        assert not hits, f"{stem}: {rule}={hits}"

    out_dir.mkdir(parents=True, exist_ok=True)
    exp.save(out_dir / f"{stem}.png")
    spec = exp.to_spec()
    (out_dir / f"{stem}.spec.json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    reloaded = mint.load(spec)
    assert reloaded.to_spec() == spec, f"{stem}: spec does not round-trip through mint.load"
    plt.close(reloaded.fig)

    print(f"OK  {stem}.png  ship=True  size={summary.get('size_px')}  issues={[i['rule'] for i in issues]}")
    return summary
