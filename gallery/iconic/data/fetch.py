"""Refresh the vendored real-data snapshots behind the iconic gallery (stdlib only).

Network access happens only here; figure modules read the CSV files beside this script.
``MANIFEST.json`` records each snapshot's URL, retrieval date, SHA-256, licence, credit
and the transform applied. Downloads run in parallel. From the repository root::

    python gallery/iconic/data/fetch.py
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
EPOCH_BENCH = "https://epoch.ai/data/benchmark_data.zip"
EPOCH_MODELS = "https://epoch.ai/data/all_ai_models.csv"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
#: Nearby stars (within 100 pc) with clean astrometry and photometry, in Gaia's random order.
GAIA_ADQL = (
    "SELECT TOP 40000 bp_rp, phot_g_mean_mag + 5*log10(parallax) - 10 AS mg FROM gaiadr3.gaia_source "
    "WHERE parallax > 10 AND parallax_over_error > 20 AND phot_bp_mean_flux_over_error > 20 "
    "AND phot_rp_mean_flux_over_error > 20 AND ruwe < 1.4 "
    "AND phot_bp_rp_excess_factor < 1.3+0.06*power(bp_rp,2) "
    "AND phot_bp_rp_excess_factor > 1.0+0.015*power(bp_rp,2) ORDER BY random_index"
)
CC_BY = "CC BY 4.0"


def _get(url: str, data: bytes | None = None) -> bytes:
    request = urllib.request.Request(url, data=data, headers={"User-Agent": "mintfig-gallery-fetch"})
    with urllib.request.urlopen(request, timeout=180) as response:  # fixed https URLs
        return response.read()


def _rows(raw: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def _csv(header: list[str], rows: list[list[object]]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue().encode()


def _benchmark_records(archive: zipfile.ZipFile) -> bytes:
    """Running best score per benchmark, rescaled so 0 = chance and 1 = the score ceiling."""
    out: list[list[object]] = []
    for meta in _rows(archive.read("benchmark_metadata.csv")):
        if not meta["source_file"] or not meta["release_date"]:
            continue
        rows = _rows(archive.read(meta["source_file"]))
        date_col = next((c for c in rows[0] if c.lower() == "release date"), None) or next(
            c for c in rows[0] if "release date" in c.lower()
        )
        base, top = float(meta["random_baseline"]), float(meta["score_ceiling"])
        points = []
        for row in rows:
            if row[meta["score_column"]] and row[date_col]:
                score = (float(row[meta["score_column"]]) * float(meta["scale"]) - base) / (top - base)
                points.append((row[date_col][:10], score, row.get("Name") or row.get("Model version") or ""))
        points.sort(key=lambda p: (p[0], -p[1]))
        best = float("-inf")
        for date, score, model in points:
            if score > best:
                best = score
                out.append([meta["benchmark"], meta["release_date"], meta["in_eci"], meta["superseded_by"],
                            len(points), points[-1][0], date, round(score, 4), model])
    return _csv(["benchmark", "published", "in_eci", "superseded_by", "n_scores", "last_tested",
                 "date", "progress", "model"], out)


def _pick(raw: bytes, columns: dict[str, str], need: tuple[str, ...]) -> bytes:
    rows = [r for r in _rows(raw) if all(r[c] for c in need)]
    return _csv(list(columns.values()), [[" ".join(r[c].split()) for c in columns] for r in rows])


def _gaia(raw: bytes) -> bytes:
    return _csv(["bp_rp", "abs_g_mag"], [[f"{float(r['bp_rp']):.3f}", f"{float(r['mg']):.2f}"] for r in _rows(raw)])


def main() -> None:
    query = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": GAIA_ADQL})
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(_get, url) for url in (EPOCH_BENCH, EPOCH_MODELS)]
        jobs.append(pool.submit(_get, GAIA_TAP, query.encode()))
        bench, models, stars = (job.result() for job in jobs)

    with zipfile.ZipFile(io.BytesIO(bench)) as archive:
        eci = archive.read("epoch_capabilities_index/eci_scores.csv")
        arc = archive.read("arc_agi_2_external.csv")
        benchmarks = _benchmark_records(archive)
    epoch = "Epoch AI Benchmarking Hub, epoch.ai/benchmarks"
    snapshots = {
        "benchmark_records.csv": (benchmarks, EPOCH_BENCH, bench, CC_BY, epoch,
            "running best score per benchmark, rescaled with Epoch's chance baseline and score ceiling"),
        "eci_scores.csv": (
            _pick(eci, {"Display name": "model", "Organization": "organization", "date": "date", "eci": "eci",
                        "eci_ci_low": "ci_low", "eci_ci_high": "ci_high"}, ("eci", "date")),
            EPOCH_BENCH, bench, CC_BY, "Epoch Capabilities Index, Epoch AI, epoch.ai/benchmarks", "columns selected"),
        "arc_agi_2.csv": (
            _pick(arc, {"Name": "model", "Organization": "organization", "Release date": "date",
                        "Score": "score", "Cost per task": "cost_usd"}, ("Score", "Cost per task", "Release date")),
            EPOCH_BENCH, bench, CC_BY, "ARC Prize Foundation via Epoch AI, epoch.ai/benchmarks",
            "rows with a published cost; columns selected"),
        "training_compute.csv": (
            _pick(models, {"Model": "model", "Organization": "organization", "Publication date": "date",
                           "Domain": "domain", "Training compute (FLOP)": "flop", "Confidence": "confidence"},
                  ("Training compute (FLOP)", "Publication date")),
            EPOCH_MODELS, models, CC_BY, "Epoch AI, Data on AI Models, epoch.ai/data",
            "rows with a compute estimate and a date; columns selected"),
        "gaia_100pc.csv": (_gaia(stars), GAIA_TAP, stars, "CC BY-SA 3.0 IGO",
            "ESA/Gaia/DPAC, Gaia Data Release 3", f"rounded; ADQL: {GAIA_ADQL}"),
    }
    path = DATA_DIR / "MANIFEST.json"
    known = json.loads(path.read_text(encoding="utf-8"))["files"] if path.exists() else {}
    others = {name: entry for name, entry in known.items() if name not in snapshots}  # fetch_more.py's
    manifest: dict[str, object] = {"retrieved_at": dt.date.today().isoformat(), "files": others}
    for name, (payload, url, raw, licence, credit, transform) in snapshots.items():
        (DATA_DIR / name).write_bytes(payload)
        manifest["files"][name] = {  # type: ignore[index]
            "source_url": url, "upstream_sha256": hashlib.sha256(raw).hexdigest(),
            "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
            "license": licence, "credit": credit, "transform": transform,
        }
        n_rows = payload.count(b"\n") - 1
        print(f"OK  {name}  {len(payload):>8,} bytes  {n_rows:>6} rows")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
