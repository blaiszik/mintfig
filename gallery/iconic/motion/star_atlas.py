"""The star atlas in motion: an animated ``fig05_star_atlas``, in one HTML page.

A night sky sorts itself by color, then by brightness, into the static poster's diagram.

``star_atlas.html`` is the readable template. This script packs the same Gaia rows as the
static poster into it, so the page opens offline from a single file.

    python -m gallery.iconic.motion.star_atlas

Needs ``pip install mintmatter``: its H-R diagram panel checks the stars and the model curve
before they are animated.
"""

from __future__ import annotations

import base64
import csv
import json
import tempfile
from pathlib import Path

import mintmatter as mm
import numpy as np

import mintfig as mint

from .._common import OUT_DIR, credit, rows

TEMPLATE = Path(__file__).with_name("star_atlas.html")
MODEL = Path(__file__).with_name("parsec_4gyr.csv")


def check(stars: np.ndarray, model: np.ndarray) -> None:
    """Refuse to animate unless mintmatter's H-R panel passes its audit and counts the same stars."""
    panel = mm.hr_diagram(*stars.T.tolist(), isochrones={"4.0 Gyr": tuple(model.T.tolist())})
    with tempfile.TemporaryDirectory() as folder:
        result = mm.figure(panel, takeaway=f"{len(stars):,} nearby stars follow the 4.0 Gyr model",
                           out=str(Path(folder) / "check.png"))
    counted = {f["quantity"]: f["value"] for facts in result["facts"].values() for f in facts}["n_stars"]
    assert result["ship"] and not result["issues"] and counted == len(stars), result["issues"]


def build(out_dir: Path = OUT_DIR / "motion") -> Path:
    stars = np.array([(float(r["bp_rp"]), float(r["abs_g_mag"])) for r in rows("gaia_100pc.csv")])
    color, mag = stars.T
    stars = stars[(color >= -0.6) & (color <= 4.6) & (mag >= -1) & (mag <= 16.5)]
    with MODEL.open(encoding="utf-8") as handle:
        track = csv.DictReader(line for line in handle if not line.startswith("#"))
        model = np.array([(float(r["bp_rp"]), float(r["abs_g_mag"])) for r in track])
    check(stars, model)
    packed = np.rint((stars + (0.6, 1.0)) * (1000, 100)).astype("<u2")
    assert np.abs(packed / (1000, 100) - (0.6, 1.0) - stars).max() < 1e-6, "packing must be lossless"

    low, high = np.percentile(stars[:, 0], [0.5, 99.5])  # the static poster's color limits
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in {
        "__STARS__": base64.b64encode(packed.tobytes()).decode(),
        "__RAMP__": json.dumps(list(reversed(mint.iconic.RAMPS["stellar"]))),
        "__MODEL__": json.dumps(model.tolist()),
        "__LOW__": f"{low:.4f}", "__HIGH__": f"{high:.4f}",
        "__COUNT__": f"{len(stars):,}",
        "__RED__": f"{100 * (stars[:, 0] > 2).mean():.0f}",
        "__CREDIT__": credit("gaia_100pc.csv"),
    }.items():
        assert key in page, key
        page = page.replace(key, value)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "05_star_atlas_motion.html"
    out.write_text(page, encoding="utf-8")
    print(f"OK  {out.name}  {len(stars):,} stars  {out.stat().st_size:,} bytes")
    return out


if __name__ == "__main__":
    build()
