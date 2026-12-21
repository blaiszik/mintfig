"""Refresh the second set of snapshots: earthquakes, AI data centres, OMol25 (stdlib only).

Adds to the same ``MANIFEST.json`` as ``fetch.py``, with a retrieval date per file. Name
snapshots to refresh only those; ``--raw DIR`` keeps the raw downloads there and reuses
them, so a rate-limited source is not asked twice. From the repository root::

    python gallery/iconic/data/fetch_more.py
    python gallery/iconic/data/fetch_more.py earthquakes_2026.csv --raw /tmp/raw
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

from fetch import CC_BY, DATA_DIR, _csv, _get, _rows

USGS = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime={year}-01-01&endtime={end}"
        "&minmagnitude=4.5&orderby=time-asc")
EPOCH_SITES = "https://epoch.ai/data/data_centers/data_centers.zip"
OMOL_ROWS = ("https://datasets-server.huggingface.co/rows?dataset=colabfit%2FOMol25_train_4M&config=default"
             "&split=train&offset={offset}&length=100")
#: 56 evenly spaced pages of 100 rows; the dataset itself is stored in random order.
OMOL_OFFSETS = tuple(5000 + 16500 * k for k in range(56))


def quakes(raw: bytes) -> bytes:
    keep = [r for r in _rows(raw) if r["type"] == "earthquake" and r["depth"] and r["mag"]]
    return _csv(["time", "lon", "lat", "depth_km", "magnitude"],
                [[r["time"][:16], f"{float(r['longitude']):.2f}", f"{float(r['latitude']):.2f}",
                  f"{float(r['depth']):.0f}", f"{float(r['mag']):.1f}"] for r in keep])


def data_centers(raw: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        sites = {r["Name"]: r for r in _rows(archive.read("data_centers.csv"))}
        steps = _rows(archive.read("data_center_timelines.csv"))
    out = [[r["Data center"], sites[r["Data center"]]["Owner"].split("#")[0].strip(),
            sites[r["Data center"]]["Country"], r["Date"], f"{float(r['Power (MW)']):.1f}"]
           for r in steps if r["Power (MW)"] and r["Data center"] in sites]
    return _csv(["site", "owner", "country", "date", "power_mw"], sorted(out, key=lambda r: (r[0], r[3])))


def omol(raw: bytes) -> bytes:
    out = []
    for page in json.loads(raw):
        for item in page["rows"]:
            row = item["row"]
            meta = json.loads(row["property_metadata"])
            if meta.get("homo_energy") and meta.get("homo_lumo_gap"):
                out.append([row["configuration_id"], meta["data_id"], row["nsites"], meta["charge"], row["multiplicity"],
                            f"{max(meta['homo_energy']):.3f}", f"{min(meta['homo_lumo_gap']):.3f}"])
    return _csv(["id", "domain", "atoms", "charge", "multiplicity", "homo_ev", "gap_ev"], out)


def _pages(raw_dir: Path | None) -> bytes:
    pages = []
    for offset in OMOL_OFFSETS:
        kept = raw_dir / f"r{offset}.json" if raw_dir else None
        if kept and kept.exists():
            page = json.loads(kept.read_bytes())
        else:
            page = json.loads(_get(OMOL_ROWS.format(offset=offset)))
            time.sleep(1.5)  # the public endpoint limits the request rate
            if kept:
                kept.write_text(json.dumps(page))
        pages.append({"rows": page["rows"]})
    return json.dumps(pages).encode()


def main() -> None:
    today = dt.date.today()
    usgs = USGS.format(year=2026, end=min(today, dt.date(2027, 1, 1)).isoformat())
    jobs = {
        "earthquakes_2026.csv": (usgs, "quake.csv", quakes, "US Government work, public domain",
            "USGS ANSS Comprehensive Earthquake Catalog (ComCat), earthquake.usgs.gov", "earthquakes only; columns rounded"),
        "ai_data_centers.csv": (EPOCH_SITES, "dc.zip", data_centers, CC_BY,
            "Epoch AI, AI Data Centers, epoch.ai/data", "power timeline of each site joined to its owner and country"),
        "omol25_sample.csv": (OMOL_ROWS.format(offset="{5000 + 16500 k}"), "", omol, CC_BY,
            "OMol25, Levine et al. 2025 (arXiv:2505.08762), via ColabFit",
            "56 pages of 100 rows; highest occupied and smallest gap over both spins"),
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="snapshots to refresh (default: all)")
    parser.add_argument("--raw", type=Path, help="directory that keeps and reuses the raw downloads")
    args = parser.parse_args()

    path = DATA_DIR / "MANIFEST.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name in args.names or jobs:
        url, stem, transform, licence, credit, note = jobs[name]
        kept = args.raw / stem if args.raw and stem else None
        if name == "omol25_sample.csv":
            raw = _pages(args.raw)
        elif kept and kept.exists():
            raw = kept.read_bytes()
        else:
            raw = _get(url)
            if kept:
                kept.write_bytes(raw)
        payload = transform(raw)
        (DATA_DIR / name).write_bytes(payload)
        manifest["files"][name] = {
            "source_url": url, "upstream_sha256": hashlib.sha256(raw).hexdigest(),
            "snapshot_sha256": hashlib.sha256(payload).hexdigest(), "license": licence, "credit": credit,
            "transform": note, "retrieved_at": today.isoformat(),
        }
        n_rows = payload.count(b"\n") - 1
        print(f"OK  {name}  {len(payload):>8,} bytes  {n_rows:>6} rows")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
