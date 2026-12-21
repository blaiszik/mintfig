"""Generate visual benchmark & failure-anatomy assets for ``docs/figure-bench.md``.

Writes deterministic PNGs into ``docs/assets/figure_bench/``:
- ``arms_overview.png``: 2-panel ``mint.explain`` figure of the measured 98-task × 4-arm
  ``figure-bench v0.1`` sweep: first-submit layout-clean rate in every arm (like-for-like),
  then the final rate of the two arms that get check feedback and may retry.
- ``splits_and_tracks.png``: 2-panel ``mint.explain`` figure of composite scores by split
  (dev / public-test / heldout) and by track across all 4 arms.
Every number is read from ``evals/figure_bench/leaderboard/submissions/v01_all100_*.json``
(plus the sweep's committed ``*_compare.md`` for final neutral counts); each figure must ship.
- ``failure_line_struck_before.png``: rendered directly from the real
  ``pt30_repair_line_struck/data/broken_plot.py`` benchmark task.
- ``failure_line_struck_after.png``: clean ``mint.explain`` render on the exact
  same ``pt30_repair_line_struck/data/throughput.csv`` data.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import mintfig as mint
from mintfig.figcheck import check_script

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "assets" / "figure_bench"
SUB_DIR = REPO_ROOT / "evals" / "figure_bench" / "leaderboard" / "submissions"
PT30_DIR = (
    REPO_ROOT / "evals" / "figure_bench" / "public_test" / "pt30_repair_line_struck" / "data"
)


def _pct_from_frac(frac: str) -> float:
    num, den = (int(x) for x in frac.split("/"))
    return round(100.0 * num / den, 1) if den else 0.0


MINT_ACCENT = "#128060"
ARM_COLORS = {
    "mintfig": MINT_ACCENT,
    "mpl + hook": "#1D619E",
    "coached": "#7B2466",
}
ARM_NAMES = {
    "mintfig": "mintfig",
    "mpl + hook": "Matplotlib + hook",
    "coached": "coached Matplotlib",
    "default": "default Matplotlib",
}
FIRST = "First submit"
AFTER = "After check feedback and retries (mintfig and hook arms only)"
CLEAN_ROW = "No layout or text defect (all five below)"


def _load_v01_100() -> tuple[list[tuple[str, str, str]], dict[str, dict], dict[str, dict]]:
    arm_specs = [
        ("mintfig", "v01_all100_mintfig_sonnet55.json", "mintfig"),
        ("mpl + hook", "v01_all100_matplotlib_hook_sonnet55.json", "matplotlib-hook"),
        ("coached", "v01_all100_matplotlib_coached_sonnet55.json", "matplotlib-coached"),
        ("default", "v01_all100_matplotlib_plain_sonnet55.json", "matplotlib-plain"),
    ]
    subs = {label: json.loads((SUB_DIR / sfile).read_text(encoding="utf-8")) for label, sfile, _ in arm_specs}
    final = _final_neutral_rows(subs, {label: arm for label, _, arm in arm_specs})
    return arm_specs, subs, final


def _final_neutral_rows(subs: dict[str, dict], arm_of: dict[str, str]) -> dict[str, dict[str, str]]:
    """Read the neutral first/final rows for each arm from the sweep's committed compare table.

    The submission JSONs carry the first-submit clean rate but not the final neutral counts;
    ``run_sweep.py`` writes those to ``<run-prefix>_compare.md`` from the same runs (the
    per-run ``results.json`` files are git-ignored). The run prefix is read from each
    submission's ``reproduce_command``, and the first-submit row is cross-checked against
    ``provenance.first_submission_clean_rate``.
    """
    prefixes = {
        re.search(r"--run-prefix\s+(\S+)", sub["provenance"]["reproduce_command"]).group(1)
        for sub in subs.values()
    }
    if len(prefixes) != 1:
        raise RuntimeError(f"submissions come from different sweeps: {sorted(prefixes)}")
    table = REPO_ROOT / f"{prefixes.pop()}_compare.md"
    rows: dict[str, dict[str, dict[str, str]]] = {}
    section = header = None
    for line in table.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section, header = line[3:].strip(), None
        elif line.startswith("|") and section in ("First submission", "Final submission"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if header is None:
                header = [m.group(1) if (m := re.search(r"\(([^)]+)\)\s*$", c)) else c for c in cells]
            elif not set(cells[0]) <= {":", "-", " "}:
                rows.setdefault(section, {})[cells[0]] = dict(zip(header[1:], cells[1:]))
    out: dict[str, dict[str, str]] = {}
    for label, arm in arm_of.items():
        first = rows["First submission"][CLEAN_ROW][arm]
        if round(_pct_from_frac(first), 1) != float(subs[label]["provenance"]["first_submission_clean_rate"]):
            raise RuntimeError(f"{table.name} first-submit {first} disagrees with the {label} submission JSON")
        out[label] = {measure: cols[arm] for measure, cols in rows["Final submission"].items()}
    return out


def _measured_version(subs: dict[str, dict]) -> str:
    """The mintfig version at the commit(s) the submissions were measured on (via git)."""
    versions = set()
    for sub in subs.values():
        commit = sub["provenance"]["commit"]
        pyproject = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{commit}:pyproject.toml"],
            check=True, capture_output=True, text=True,
        ).stdout
        versions.add(re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE).group(1))
    if len(versions) != 1:
        raise RuntimeError(f"arms were measured on different mintfig versions: {sorted(versions)}")
    return versions.pop()


def render_arms_overview(out_path: Path) -> None:
    """Lead with the like-for-like first-submit layout-clean rate; final rates are secondary."""
    arm_specs, subs, final = _load_v01_100()
    labels = [lbl for lbl, _, _ in arm_specs]
    models = {subs[lbl]["model"] for lbl in labels}
    counts = {subs[lbl]["task_count"] for lbl in labels}
    if len(models) != 1 or len(counts) != 1:
        raise RuntimeError(f"arms differ in model or task count: {models}, {counts}")
    model, n_tasks = models.pop(), counts.pop()

    first = {lbl: float(subs[lbl]["provenance"]["first_submission_clean_rate"]) for lbl in labels}
    last = {lbl: _pct_from_frac(final[lbl][CLEAN_ROW]) for lbl in labels}
    # Only arms that see check feedback (hook_enabled) retry, so only they get a final bar.
    retry = {lbl for lbl in labels if subs[lbl]["hook_enabled"]}
    if retry != {"mintfig", "mpl + hook"}:
        raise RuntimeError(f"the AFTER label names the mintfig and hook arms, but the retry arms are {retry}")
    bars = {ARM_NAMES[lbl]: {FIRST: first[lbl], AFTER: last[lbl] if lbl in retry else None} for lbl in labels}
    no_feedback = " and ".join(f"{last[lbl]:.0f}% {lbl}" for lbl in labels if lbl not in retry)

    mf, hk, co, pl = (first[lbl] for lbl in labels)
    fig = mint.explain(
        f"On first submit, {mf:.0f}% of mintfig figures were layout-defect-free vs {hk:.0f}% "
        f"with the mint.check hook, {co:.0f}% coached and {pl:.0f}% default Matplotlib",
        mint.compare(bars, label="Layout-defect-free", unit="%", sort=False, legend=True),
        subtitle=(
            "Share of figures passing all five text-layout checks: legible at reading width, "
            "no overlap, not struck by lines, well-formed, not clipped"
        ),
        note=(
            "Coached and default arms get no check feedback and stop at their first successful "
            f"submit (final: {no_feedback}), so final rates are not comparable across arms."
        ),
        source=(
            f"figure-bench v0.1 · {model} · {n_tasks} tasks per arm · measured with mintfig "
            f"{_measured_version(subs)} · synthetic tasks; grader written by this project"
        ),
        colors={FIRST: MINT_ACCENT, AFTER: "#9AA5B1"},
        density="compact",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = fig.save(out_path)
    print(f"arms_overview.png: ship={summary['ship']} ok={summary['ok']} issues={summary['issues']}")
    if not summary["ship"] or summary["issues"]:
        raise RuntimeError(f"arms_overview.png must ship with no issues: {summary['issues']}")


def render_splits_and_tracks(out_path: Path) -> None:
    """Plot composite scores across all 3 splits (dev/public-test/heldout) and all 6 tracks."""
    arm_specs, subs, _final = _load_v01_100()

    def _avg_for(arm_lbl: str, key: str, val: str) -> float:
        rows = [r["composite"] for r in subs[arm_lbl]["per_task"] if r.get(key) == val]
        return round(sum(rows) / len(rows), 1) if rows else 0.0

    split_labels = [
        ("dev (25)", "dev"),
        ("public-test (48)", "public-test"),
        ("heldout (25)", "heldout"),
    ]
    splits_data = {
        display: {lbl: _avg_for(lbl, "split", key) for lbl, _, _ in arm_specs}
        for display, key in split_labels
    }

    track_labels = [
        ("SWE & coding (22)", "swe_coding", "SWE and coding"),
        ("Science & unc. (26)", "science_uncertainty", "science and uncertainty"),
        ("Multi-turn edit (11)", "multiturn_edit", "multi-turn editing"),
        ("Epistemic traps (18)", "epistemic_traps", "epistemic traps"),
        ("Multi-surface (11)", "multi_surface", "multi-surface"),
        ("BYO repair (10)", "byo_repair", "BYO repair"),
    ]
    tracks_data = {
        display: {lbl: _avg_for(lbl, "track", key) for lbl, _, _ in arm_specs}
        for display, key, _ in track_labels
    }
    prose = {display: name for display, _, name in track_labels}

    held = splits_data["heldout (25)"]
    runner_up = max((lbl for lbl in held if lbl != "mintfig"), key=held.get)
    others_lead = [
        (display, max(scores, key=scores.get))
        for display, scores in tracks_data.items()
        if max(scores, key=scores.get) != "mintfig"
    ]
    leaders = {leader for _, leader in others_lead}
    # The wording below describes this shape of result; fail rather than mislabel new data.
    if len(leaders) != 1 or held["mintfig"] < held[runner_up]:
        raise RuntimeError(f"splits headline no longer matches the data: heldout={held}, others lead {others_lead}")
    track_names = " and ".join(prose[display] for display, _ in others_lead)
    cols = [ARM_NAMES[lbl] for lbl, _, _ in arm_specs]

    fig = mint.explain(
        f"On held-out tasks mintfig scores {held['mintfig']:.1f} vs {held[runner_up]:.1f} for "
        f"{ARM_NAMES[runner_up]}, which leads on {track_names} tasks",
        mint.matrix(
            [list(scores.values()) for scores in splits_data.values()],
            rows=list(splits_data),
            cols=cols,
            title="Composite by split",
            label="Composite",
            unit="/100",
            highlight=[("heldout (25)", ARM_NAMES["mintfig"]), ("heldout (25)", ARM_NAMES[runner_up])],
            fmt=".1f",
        ),
        mint.matrix(
            [list(scores.values()) for scores in tracks_data.values()],
            rows=list(tracks_data),
            cols=cols,
            title="Composite by track",
            label="Composite",
            unit="/100",
            highlight=[(display, ARM_NAMES[leader]) for display, leader in others_lead],
            fmt=".1f",
        ),
        subtitle=(
            "Composite = rubric score per task (visual quality, claim accuracy, uncertainty, delivery); "
            "held-out tasks were never used to tune mintfig or SKILL.md"
        ),
        source=(
            f"figure-bench v0.1 · {subs['mintfig']['model']} · {subs['mintfig']['task_count']} tasks per arm · "
            f"measured with mintfig {_measured_version(subs)} · synthetic tasks; grader written by this project"
        ),
        layout=[["a"], ["b"]],
        density="compact",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = fig.save(out_path)
    print(f"splits_and_tracks.png: ship={summary['ship']} ok={summary['ok']} issues={summary['issues']}")
    if not summary["ship"] or summary["issues"]:
        raise RuntimeError(f"splits_and_tracks.png must ship with no issues: {summary['issues']}")


def render_pt30_before_after(before_path: Path, after_path: Path) -> None:
    """Render pt30_repair_line_struck broken Matplotlib script vs clean mint.explain."""
    before_path.parent.mkdir(parents=True, exist_ok=True)
    broken_script = PT30_DIR / "broken_plot.py"
    subprocess.run([sys.executable, str(broken_script), str(before_path)], check=True)
    reports = check_script(broken_script)
    assert reports and reports[0]["ship"] is False, reports
    rules = [i["rule"] for i in reports[0]["issues"]]
    print(f"failure_line_struck_before.png: ship={reports[0]['ship']} rules={rules}")

    # Load exact same throughput.csv for clean mint.explain comparison
    by_rel: dict[str, list[tuple[int, float]]] = {}
    with open(PT30_DIR / "throughput.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_rel.setdefault(row["release"], []).append(
                (int(row["concurrency"]), float(row["req_per_sec"]))
            )
    xs = [c for c, _ in sorted(by_rel["v2.0"])]
    series = {rel: [v for _, v in sorted(pts)] for rel, pts in by_rel.items()}
    peak_v2 = max(series["v2.0"])
    v1_at_peak = series["v1.0"][series["v2.0"].index(peak_v2)]
    gain_pct = round(100.0 * (peak_v2 - v1_at_peak) / v1_at_peak)

    fig = mint.explain(
        f"v2.0 peaks at {peak_v2:,.0f} req/s, +{gain_pct}% over v1.0 at concurrency 64",
        mint.trend(
            xs,
            series,
            x_label="Concurrency (workers)",
            label="Throughput",
            unit="req/s",
            baseline="v1.0",
            highlight=["v2.0"],
            title="Throughput scaling across worker concurrency",
        ),
        source="evals/figure_bench/public_test/pt30_repair_line_struck/data/throughput.csv",
    )
    summary = fig.save(after_path)
    if not summary["ship"]:
        raise RuntimeError(f"failure_line_struck_after.png failed ship: {summary['issues']}")
    print(f"failure_line_struck_after.png: ship={summary['ship']} issues={summary['issues']}")


def main() -> int:
    render_arms_overview(OUT_DIR / "arms_overview.png")
    render_splits_and_tracks(OUT_DIR / "splits_and_tracks.png")
    render_pt30_before_after(
        OUT_DIR / "failure_line_struck_before.png",
        OUT_DIR / "failure_line_struck_after.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
