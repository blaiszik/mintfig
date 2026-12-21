"""Refresh the vendored real-data snapshots behind the AI engineering showcase.

Network access happens only here. Figure modules and tests read the snapshot
files in this directory and never fetch anything, so the gallery stays
reproducible offline. Every snapshot is recorded in ``MANIFEST.json`` with its
upstream URL, retrieval date, upstream and snapshot SHA-256, license, required
credit, and the transform applied.

Run from the ``mintfig`` repository root (stdlib only)::

    python gallery/ai_engineering/data/fetch.py
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent

SWEBENCH_URL = "https://raw.githubusercontent.com/SWE-bench/swe-bench.github.io/master/data/leaderboards.json"
EPOCH_URL = "https://epoch.ai/data/benchmark_data.zip"

#: Harness tag that makes SWE-bench rows like-for-like (same agent scaffold release).
SWEBENCH_HARNESS_TAG = "Mini: 2.0.0"

#: Epoch AI Benchmarking Hub tables kept verbatim (CC BY 4.0).
EPOCH_FILES = (
    "README.md",
    "arc_agi_2_external.csv",
    "epoch_capabilities_index/eci_scores.csv",
    "frontierswe_external.csv",
    "cursorbench_external.csv",
)


#: Tables Epoch republishes from another group credit that group first.
EPOCH_CREDITS = {
    "arc_agi_2_external.csv": "ARC Prize Foundation, ARC-AGI-2 leaderboard, via Epoch AI Benchmarking Hub, epoch.ai/benchmarks",
    "frontierswe_external.csv": "FrontierSWE V2 leaderboard, frontierswe.com, via Epoch AI Benchmarking Hub, epoch.ai/benchmarks",
    "cursorbench_external.csv": "CursorBench, cursor.com/cursorbench, via Epoch AI Benchmarking Hub, epoch.ai/benchmarks",
    "epoch_capabilities_index/eci_scores.csv": "Epoch AI, Epoch Capabilities Index, epoch.ai/benchmarks",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "mintfig-gallery-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response:  # fixed https URLs
        return response.read()


def _swebench_snapshot(raw: bytes) -> dict[str, Any]:
    """Keep only the like-for-like mini-SWE-agent v2.0.0 Verified runs, with per-issue outcomes."""
    boards = {board["name"]: board["results"] for board in json.loads(raw)["leaderboards"]}
    runs = []
    for row in boards["Verified"]:
        if SWEBENCH_HARNESS_TAG not in (row.get("tags") or []):
            continue
        details = row.get("per_instance_details") or {}
        resolved_n = sum(1 for item in details.values() if item.get("resolved"))
        # Two upstream rows carry unusable per-issue detail: one has none, one marks
        # every issue unresolved despite a 69.6% headline. Publish the headline for
        # both and omit their per-issue arrays rather than ship contradictory data.
        consistent = bool(details) and abs(100.0 * resolved_n / len(details) - float(row["resolved"])) < 0.05
        runs.append(
            {
                "name": row["name"],
                "model_org": row.get("model_org"),
                "open_weights": bool(row.get("os_model")),
                "reasoning_effort": row.get("reasoning_effort"),
                "model_release_date": row.get("model_release_date"),
                "run_date": row.get("date"),
                "resolved_pct": float(row["resolved"]),
                "n_issues": 500,
                "resolved_n": round(float(row["resolved"]) * 5),
                "cost_per_issue_usd": row.get("instance_cost"),
                "api_calls_per_issue": row.get("instance_calls"),
                "total_cost_usd": row.get("cost"),
                "per_issue_consistent": consistent,
                # {issue_id: [resolved 0/1, api_calls, cost_usd]}
                "per_issue": (
                    {
                        issue: [
                            int(bool(item.get("resolved"))),
                            item.get("api_calls"),
                            None if item.get("cost") is None else round(float(item["cost"]), 5),
                        ]
                        for issue, item in sorted(details.items())
                    }
                    if consistent
                    else None
                ),
            }
        )
    runs.sort(key=lambda run: (-run["resolved_pct"], run["name"]))
    return {
        "benchmark": "SWE-bench Verified",
        "harness": "mini-SWE-agent v2.0.0 (bash-only, single attempt)",
        "n_issues": 500,
        "per_issue_fields": ["resolved", "api_calls", "cost_usd"],
        "runs": runs,
    }


def main() -> None:
    today = _dt.date.today().isoformat()
    manifest: dict[str, Any] = {"retrieved_at": today, "files": {}}

    swe_raw = _get(SWEBENCH_URL)
    swe_bytes = (json.dumps(_swebench_snapshot(swe_raw), indent=1, sort_keys=True) + "\n").encode()
    (DATA_DIR / "swebench_verified_mini_v2.json").write_bytes(swe_bytes)
    manifest["files"]["swebench_verified_mini_v2.json"] = {
        "source_url": SWEBENCH_URL,
        "upstream_sha256": _sha256(swe_raw),
        "snapshot_sha256": _sha256(swe_bytes),
        "license": "CC BY-NC 4.0 (SWE-bench/swe-bench.github.io LICENSE)",
        "credit": "SWE-bench Verified leaderboard, swebench.com (mini-SWE-agent v2.0.0 runs)",
        "transform": (
            f"Verified-board rows tagged '{SWEBENCH_HARNESS_TAG}' only; per-issue details compacted to "
            "[resolved, api_calls, cost_usd]; per-issue arrays dropped where they contradict the headline rate."
        ),
    }

    epoch_raw = _get(EPOCH_URL)
    epoch_dir = DATA_DIR / "epoch"
    with zipfile.ZipFile(io.BytesIO(epoch_raw)) as archive:
        for member in EPOCH_FILES:
            payload = archive.read(member)
            target = epoch_dir / Path(member).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            manifest["files"][f"epoch/{Path(member).name}"] = {
                "source_url": EPOCH_URL,
                "archive_member": member,
                "upstream_sha256": _sha256(epoch_raw),
                "snapshot_sha256": _sha256(payload),
                "license": "CC BY 4.0",
                "credit": EPOCH_CREDITS.get(member, "Epoch AI, 'Capabilities & benchmarking', epoch.ai/benchmarks"),
                "transform": "verbatim copy of one archive member",
            }

    (DATA_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, entry in manifest["files"].items():
        print(f"OK  {name}  {entry['snapshot_sha256'][:12]}  {entry['license']}")


if __name__ == "__main__":
    main()
