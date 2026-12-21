"""Build the tracked claim-check corpus from the local figure-bench runs.

The benchmark's agent work lives under ``evals/figure_bench/runs/`` (git-ignored). This
script reads it once and writes ``corpus.jsonl``: per figure, the takeaway, the minimal
data the claim checker needs, and the rubric's label. ``measure.py`` then re-runs the
checker from the corpus alone.

- mintfig arm: the panels come from the spec ``Explanation.save`` embeds in
  ``figure.png`` (``mintfig:spec``); the takeaway is the spec's.
- Matplotlib arms: ``figure.py`` runs in a scratch copy of the task folder (never in
  ``runs/``), one task at a time in this process with a timeout; the saved figure is
  read with ``mint.check``'s figure reader and its candidates (levels, pairs, shares,
  other, series) and axis units are stored. The takeaway is the agent's headline as
  the benchmark recorded it.

Usage::

    MPLCONFIGDIR=<scratch>/mpl .venv/bin/python evals/claim_check/build_corpus.py --scratch <scratch>
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import math
import os
import random
import shutil
import signal
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "figure_bench"
RUNS = BENCH / "runs"
SUBS = BENCH / "leaderboard" / "submissions"

#: (run directory, submission file, arm)
RUN_SETS: list[tuple[str, str, str]] = [
    ("v01_100_sonnet55_mintfig", "v01_all100_mintfig_sonnet55.json", "mintfig"),
    ("v01_100_sonnet55_matplotlib_plain", "v01_all100_matplotlib_plain_sonnet55.json", "matplotlib_plain"),
    ("v01_100_sonnet55_matplotlib_coached", "v01_all100_matplotlib_coached_sonnet55.json", "matplotlib_coached"),
    ("v01_100_sonnet55_matplotlib_hook", "v01_all100_matplotlib_hook_sonnet55.json", "matplotlib_hook"),
    ("v01_sonnet55_mintfig", "v01_all60_mintfig_sonnet55.json", "mintfig"),
    ("v01_sonnet55_matplotlib_plain", "v01_all60_matplotlib_plain_sonnet55.json", "matplotlib_plain"),
    ("v01_sonnet55_matplotlib_hook", "v01_all60_matplotlib_hook_sonnet55.json", "matplotlib_hook"),
]
HELDOUT_SEED = 20261128
RETIRED = ("pt06_ocean_ph_trend", "pt34_climate_ensemble_fan")


def heldout_tasks(task_ids: list[str]) -> set[str]:
    """A seeded third of the original 100 task ids, held out of rule changes (all runs, all arms).

    The two ids retired since still take part, so the recorded split does not move.
    """
    ids = sorted({*task_ids, *RETIRED})
    random.Random(HELDOUT_SEED).shuffle(ids)
    return set(ids[: len(ids) // 3])


def _round(v: float) -> float:
    return float(f"{v:.6g}") if math.isfinite(v) else v


def _clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return _round(obj)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def mintfig_record(task_dir: Path) -> dict[str, Any]:
    from mintfig._explain.layout import read_png_text

    png = task_dir / "figure.png"
    if not png.exists():
        return {"status": "no figure.png"}
    text = read_png_text(png)
    if "mintfig:spec" not in text:
        return {"status": "no embedded spec"}
    spec = json.loads(text["mintfig:spec"])
    return {"status": "ok", "takeaway_spec": spec.get("takeaway", ""), "panels": _clean(spec.get("panels") or [])}


class _Timeout(Exception):
    pass


def _alarm(_sig: int, _frm: Any) -> None:
    raise _Timeout


def mpl_record(task_dir: Path, scratch: Path, timeout: int = 40) -> dict[str, Any]:
    """Run ``figure.py`` in a scratch copy; read the figure it saves as ``figure.png``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from mintfig import figcheck

    script = task_dir / "figure.py"
    if not script.exists():
        return {"status": "no figure.py"}
    work = scratch / task_dir.parent.name / task_dir.name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for item in task_dir.iterdir():
        if item.name in {".bench"}:
            continue
        dst = work / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    saved: list[Any] = []
    real_savefig = Figure.savefig

    def savefig(self: Any, fname: Any, *a: Any, **k: Any) -> Any:
        saved.append(self)
        return real_savefig(self, fname, *a, **k)

    plt.close("all")
    cwd = os.getcwd()
    old_argv = sys.argv
    Figure.savefig = savefig  # type: ignore[method-assign]
    old_show = plt.show
    plt.show = lambda *a, **k: None  # type: ignore[assignment]
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    status = "ok"
    try:
        os.chdir(work)
        sys.argv = [str(work / "figure.py")]
        code = compile((work / "figure.py").read_text(encoding="utf-8"), str(work / "figure.py"), "exec")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(code, {"__name__": "__main__", "__file__": str(work / "figure.py")})  # noqa: S102 - replaying agent scripts
    except SystemExit:
        pass
    except _Timeout:
        status = "timeout"
    except Exception as exc:  # noqa: BLE001 - agent scripts fail in many ways
        status = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    finally:
        signal.alarm(0)
        os.chdir(cwd)
        sys.argv = old_argv
        Figure.savefig = real_savefig  # type: ignore[method-assign]
        plt.show = old_show  # type: ignore[assignment]
    fig = saved[-1] if saved else (plt.gcf() if plt.get_fignums() else None)
    if fig is None:
        return {"status": status if status != "ok" else "no figure"}
    from matplotlib.collections import QuadMesh

    cands = figcheck._Candidates()
    with figcheck._AggCanvas(fig):
        fig.canvas.draw()
        for i, ax in enumerate(fig.axes):
            if (
                ax.get_visible()
                and not figcheck._is_colorbar_axes(ax)
                and (ax.axison or ax.images or any(isinstance(c, QuadMesh) for c in ax.collections))
            ):
                try:
                    figcheck._read_axes(ax, i, cands)
                except Exception:  # noqa: BLE001, S112 - an unreadable axes is skipped, as mint.check does
                    continue
    units = figcheck._units(fig)
    from matplotlib.text import Text

    drawn = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    plt.close("all")
    return {
        "status": status if status == "ok" else f"partial ({status})",
        "figure": _clean(
            {
                "units": units,
                "text": " ".join(dict.fromkeys(drawn))[:4000],
                "levels": cands.levels,
                "pairs": cands.pairs,
                "shares": cands.shares,
                "other": cands.other,
                "series": [[n, xs[:400], ys[:400]] for n, xs, ys in cands.series],
            }
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True, type=Path, help="where Matplotlib scripts run")
    ap.add_argument("--out", type=Path, default=HERE / "corpus.jsonl.gz")
    ap.add_argument("--only", default="", help="comma-separated run directories")
    args = ap.parse_args()
    all100 = json.loads((SUBS / RUN_SETS[0][1]).read_text())["per_task"]
    held = heldout_tasks([t["task_id"] for t in all100])
    keep = {s for s in args.only.split(",") if s}
    previous: dict[str, dict[str, Any]] = {}
    opener = gzip.open if args.out.suffix == ".gz" else open
    if args.out.exists():
        with opener(args.out, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    previous[rec["id"]] = rec
    adjudication_path = HERE / "adjudication.json"
    adjudication = json.loads(adjudication_path.read_text()) if adjudication_path.exists() else {}
    records: list[dict[str, Any]] = []
    for run, sub, arm in RUN_SETS:
        if keep and run not in keep:
            records.extend(r for r in previous.values() if r["run"] == run)
            continue
        per_task = json.loads((SUBS / sub).read_text())["per_task"]
        for t in per_task:
            task = t["task_id"]
            task_dir = RUNS / run / task
            rec: dict[str, Any] = {
                "id": f"{run}/{task}",
                "run": run,
                "arm": arm,
                "task": task,
                "split": "heldout" if task in held else "train",
                "takeaway": (t.get("takeaway") or "").strip(),
                "rubric_claim_accuracy": t.get("claim_accuracy"),
            }
            if not task_dir.is_dir():
                rec["status"] = "no run folder"
            elif arm == "mintfig":
                rec.update(mintfig_record(task_dir))
                if rec.get("takeaway_spec"):
                    rec["takeaway"] = rec.pop("takeaway_spec").strip()
            else:
                rec.update(mpl_record(task_dir, args.scratch))
            if rec["id"] in adjudication:
                rec["adjudicated"] = adjudication[rec["id"]]["label"]
            records.append(rec)
            print(f"{rec['id']}: {rec['status']}", file=sys.stderr)
    for rec in records:
        if rec["id"] in adjudication:
            rec["adjudicated"] = adjudication[rec["id"]]["label"]
    with opener(args.out, "wt", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"wrote {len(records)} records to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
