"""Frontier trend with fit: how fast the best model at each release date improves.

Use it when a capability score is measured on dated, separate items (one model per
release) and the question is how fast the frontier moves. Models that set a record
at release are the subject, every other model is grey context with the same
intervals, and a straight-line fit over the record-setters in the period where one
line holds turns the cloud into one number: points gained per year.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import mintfig as mint

from ._common import OUT_DIR, credit, epoch_rows, save_and_verify

STEM = "03_capability_trend"
PATTERN = "frontier trend with fit"
FILE = "eci_scores.csv"
FIT_FROM = "2024-01-01"  # 2023 is one jump (GPT-4) then a flat year; one line holds from here
RECORD, OTHER = "Record at release", "Other models"
LANDMARKS = ("GPT-4 (Mar 2023)", "Claude 3.5 Sonnet", "o3", "Gemini 3 Pro", "Claude Fable 5.2")


def _num(text: str) -> float:
    return float(text) if text else np.nan


def _years(rows: list[dict[str, str]]) -> list[float]:
    return [dt.date.fromisoformat(r["date"]).toordinal() / 365.2425 for r in rows]


def frontier() -> dict[str, Any]:
    """Every model by release date; a record-setter beats every earlier release."""
    rows = sorted(epoch_rows(FILE), key=lambda r: (r["date"], -float(r["eci"])))
    best, is_record = -np.inf, []
    for r in rows:  # same-day releases: the higher one is tried first
        is_record.append(float(r["eci"]) > best)
        best = max(best, float(r["eci"]))
    series = {RECORD: [], OTHER: []}
    band = {RECORD: [[], []], OTHER: [[], []]}
    for r, rec in zip(rows, is_record, strict=True):  # one x per model; the other series is NaN there
        for key, values in series.items():
            mine = (key == RECORD) == rec
            values.append(float(r["eci"]) if mine else np.nan)
            band[key][0].append(_num(r["eci_ci_low"]) if mine else np.nan)
            band[key][1].append(_num(r["eci_ci_high"]) if mine else np.nan)
    records = [r for r, rec in zip(rows, is_record, strict=True) if rec]
    recent = [r for r in records if r["date"] >= FIT_FROM]
    per_year = float(np.polyfit(_years(recent), [float(r["eci"]) for r in recent], 1)[0])
    # Is one line honest over the whole span? Its worst miss says (GPT-4's jump in 2023).
    whole = np.polyfit(_years(records), [float(r["eci"]) for r in records], 1)
    miss = [abs(float(r["eci"]) - np.polyval(whole, t)) for r, t in zip(records, _years(records), strict=True)]
    worst = int(np.argmax(miss))
    return {"rows": rows, "series": series, "band": band, "records": records, "recent": recent,
            "per_year": per_year, "worst": (records[worst]["Display name"], miss[worst]),
            "no_interval": [r["Display name"] for r in rows if not r["eci_ci_low"]]}


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    f = frontier()
    labels = {r["date"]: r["Display name"] for r in f["records"] if r["Display name"] in LANDMARKS}
    since = dt.date.fromisoformat(FIT_FROM).year
    worst, miss = f["worst"]
    exp = mint.explain(
        f"The top Epoch Capabilities Index score has risen {f['per_year']:.0f} points a year since {since}",
        mint.trend(
            [r["date"] for r in f["rows"]], f["series"], band=f["band"],
            band_label="credible interval", highlight=RECORD, connect=False,
            fit="linear", fit_from=FIT_FROM, label="Epoch Capabilities Index", point_labels=labels,
            end_values=False,
        ),
        subtitle=f"{len(f['rows'])} models by release date; the dashed line fits the "
        f"{len(f['recent'])} that set a record since {since}",
        note=f"{RECORD}: higher score than every earlier release. One line through all "
        f"{len(f['records'])} record-setters misses {worst} by {miss:.0f} points, so the fit starts in {since}. "
        f"No interval is published for {' or '.join(f['no_interval'])}.",
        source=credit(f"epoch/{FILE}"),
        strict_claims=True,
    )
    summary = save_and_verify(exp, STEM, out_dir)
    plt.close(exp.fig)
    return summary


if __name__ == "__main__":
    build()
