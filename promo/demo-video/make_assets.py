"""Render the real figures, `mintfig check` output and benchmark numbers the videos show.

The README's mintcheck.gif (src/ReadmeGifs.tsx, composition ReadmeCheck) shows only what
this script writes: the before/after PNGs and the `mintfig check plot.py` transcripts are
produced by running the CLI on the two scripts below, and the figure-bench rates are read
from the committed 98-task submissions.

Run from this folder with mintfig's venv: ../../.venv/bin/python make_assets.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mintfig as mint

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PUBLIC = HERE / "public"
SUBMISSIONS = REPO_ROOT / "evals" / "figure_bench" / "leaderboard" / "submissions"

VARIANTS = ["full model", "no retrieval", "no fine-tuning"]
ACC = [0.82, 0.74, 0.69]
ERR = [0.02, 0.03, 0.03]
CLAIM_WRONG = "Full model beats no retrieval by 12 points of accuracy"
CLAIM_RIGHT = "Full model beats no retrieval by 8 points of accuracy"
EXPLAIN_TAKEAWAY = "Full model beats no retrieval by 8 points and no fine-tuning by 13"

# What an agent writes today: wide canvas, truncated axis, a wrong number in the title.
BEFORE_SCRIPT = f"""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar({VARIANTS!r}, {ACC!r}, yerr={ERR!r}, color=["C0", "C1", "C2"])
ax.set_ylim(0.6, 0.85)
ax.set_title({CLAIM_WRONG!r})
ax.set_ylabel("Test accuracy")
fig.savefig("figure.png", dpi=150)
"""

# The same plot after applying the fix hints: still plain Matplotlib.
AFTER_SCRIPT = f"""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 3.1))
ax.bar({VARIANTS!r}, {ACC!r}, yerr={ERR!r}, color=["0.35", "#D1495B", "0.65"])
ax.set_title({CLAIM_RIGHT!r}, loc="left", fontsize=17)
ax.set_ylabel("Test accuracy\\n(95% CI, 5 seeds)", fontsize=12)
ax.tick_params(labelsize=13)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("figure.png", dpi=200)
"""

# figure-bench arms, in the order the video lists them.
ARMS = [
    ("mintfig", "mintfig", "v01_all100_mintfig_sonnet55.json", "mintfig"),
    (
        "hook",
        "Matplotlib + mint.check",
        "v01_all100_matplotlib_hook_sonnet55.json",
        "matplotlib-hook",
    ),
    (
        "coached",
        "coached Matplotlib",
        "v01_all100_matplotlib_coached_sonnet55.json",
        "matplotlib-coached",
    ),
    (
        "default",
        "default Matplotlib",
        "v01_all100_matplotlib_plain_sonnet55.json",
        "matplotlib-plain",
    ),
]
CLEAN_ROW = "No layout or text defect (all five below)"
FEEDBACK_ARMS = {"mintfig", "hook"}  # the only arms that see check feedback and may retry


def run_check(script: str, png_out: Path) -> tuple[str, int]:
    """Run `mintfig check plot.py` on ``script`` and keep the figure it saved."""
    with tempfile.TemporaryDirectory(prefix="mintfig_check_") as tmp:
        (Path(tmp) / "plot.py").write_text(script, encoding="utf-8")
        cli = "import sys; from mintfig.cli import main; sys.exit(main())"
        out = subprocess.run(
            [sys.executable, "-c", cli, "check", "plot.py", "--python", sys.executable],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,  # exit 1 means "needs fixes", which the before script must get
        )
        shutil.copy(Path(tmp) / "figure.png", png_out)
    return out.stdout.rstrip("\n"), out.returncode


def trim(line: str, limit: int = 92) -> str:
    """Shorten a report line at a clause boundary, marking the cut with an ellipsis."""
    if len(line) <= limit:
        return line
    ends = [line.rfind(sep, 0, limit - 2) + 1 for sep in (", ", "; ", ". ")]
    ends.append(line.rfind(" (", 0, limit - 2))
    end = max(ends)
    return line[: end if end > 0 else limit - 2] + " …"


def screen_lines(report: str, keep: tuple[str, ...]) -> list[str]:
    """The report lines the video shows: the first lines, then the issues named in ``keep``.

    Each kept issue line is followed by its own ``fix:`` line when one is printed.
    """
    lines = report.splitlines()
    shown = lines[:4]
    for i, line in enumerate(lines):
        rule = re.match(r"\s+(?:error|warning) (\w+):", line)
        if rule and rule.group(1) in keep:
            shown.append(trim(line))
            if i + 1 < len(lines) and lines[i + 1].lstrip().startswith("fix:"):
                shown.append(trim(lines[i + 1]))
    return shown


def defect_marks(script: str) -> dict[str, list[float]]:
    """Where the three defects sit in the saved PNG, as fractions of its width and height.

    Re-runs ``script`` in-process (same code, same canvas) and measures the artists: the
    wrong number inside the title, the bottom of the truncated value axis, and the
    smallest tick label.
    """
    with tempfile.TemporaryDirectory(prefix="mintfig_marks_") as tmp:
        cwd = Path.cwd()
        try:
            os.chdir(tmp)
            exec(compile(script, "plot.py", "exec"), {"__name__": "__plot__"})  # noqa: S102
        finally:
            os.chdir(cwd)
    fig = plt.gcf()
    ax = fig.axes[0]
    renderer = fig.canvas.get_renderer()
    w, h = fig.bbox.width, fig.bbox.height

    def frac(x: float, y: float) -> list[float]:
        return [round(x / w, 4), round(1 - y / h, 4)]

    title = ax.title
    text = title.get_text()
    start = text.index("12")
    box = title.get_window_extent(renderer)
    probe = ax.text(0, 0, text[:start], fontproperties=title.get_fontproperties())
    pre = probe.get_window_extent(renderer).width
    probe.set_text("12")
    num = probe.get_window_extent(renderer).width
    probe.remove()
    tick = ax.get_xticklabels()[-1].get_window_extent(renderer)
    axis_bottom = ax.transAxes.transform((0, 0))
    marks = {
        "claim": frac(box.x0 + pre + num / 2, (box.y0 + box.y1) / 2),
        "axis": frac(axis_bottom[0], axis_bottom[1]),
        "text": frac((tick.x0 + tick.x1) / 2, (tick.y0 + tick.y1) / 2),
    }
    plt.close(fig)
    return marks


def compare_rows() -> dict[str, dict[str, str]]:
    """``{section: {arm: "n/d"}}`` for the clean-figure row of the sweep's compare table."""
    sub = json.loads((SUBMISSIONS / ARMS[0][2]).read_text(encoding="utf-8"))
    prefix = re.search(r"--run-prefix\s+(\S+)", sub["provenance"]["reproduce_command"]).group(1)
    rows: dict[str, dict[str, str]] = {}
    section = header = None
    for line in (REPO_ROOT / f"{prefix}_compare.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section, header = line[3:].strip(), None
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if header is None:
                header = [
                    m.group(1) if (m := re.search(r"\(([^)]+)\)\s*$", c)) else c for c in cells
                ]
            elif cells[0] == CLEAN_ROW:
                rows[section] = dict(zip(header[1:], cells[1:], strict=True))
    return rows


def bench() -> dict:
    rows = compare_rows()
    arms = []
    for key, label, fname, sweep in ARMS:
        sub = json.loads((SUBMISSIONS / fname).read_text(encoding="utf-8"))
        first = sub["provenance"]["first_submission_clean_rate"]
        num, den = map(int, rows["First submission"][sweep].split("/"))
        assert den == sub["task_count"] == 98 and round(100.0 * num / den, 1) == first, (
            key,
            num,
            den,
            first,
        )
        num, den = map(int, rows["Final submission"][sweep].split("/"))
        arms.append(
            {
                "key": key,
                "label": label,
                "first": first,
                "final": float(round(100.0 * num / den)) if key in FEEDBACK_ARMS else None,
            }
        )
    return {
        "bench_version": sub["provenance"]["bench_version"],
        "tasks": sub["task_count"],
        "model": sub["model"],
        "arms": arms,
    }


def main() -> None:
    before_report, before_exit = run_check(BEFORE_SCRIPT, PUBLIC / "before.png")
    after_report, after_exit = run_check(AFTER_SCRIPT, PUBLIC / "after.png")
    assert before_exit == 1 and after_exit == 0, (before_exit, after_exit)

    # Or let mintfig draw it.
    exp = mint.explain(
        EXPLAIN_TAKEAWAY,
        mint.compare(
            dict(zip(VARIANTS, ACC, strict=True)),
            error={v: (a - e, a + e) for v, a, e in zip(VARIANTS, ACC, ERR, strict=True)},
            error_label="95% CI, 5 seeds",
            label="Test accuracy",
            highlight=["no retrieval", "no fine-tuning"],
        ),
        source="synthetic example data (5 seeds per variant)",
    )
    summary = exp.save(PUBLIC / "mintfig.png")
    plt.close(exp.fig)
    assert summary["ship"], summary["issues"]

    out = {
        "before": {
            "script": BEFORE_SCRIPT,
            "report": before_report,
            "screen": screen_lines(
                before_report, ("bar_baseline_nonzero", "claim_number_mismatch", "text_too_small")
            ),
            "exit": before_exit,
            "marks": defect_marks(BEFORE_SCRIPT),
        },
        "after": {
            "script": AFTER_SCRIPT,
            "report": after_report,
            "screen": screen_lines(after_report, ()),
            "exit": after_exit,
        },
        "mintfig": {
            "takeaway": EXPLAIN_TAKEAWAY,
            "ship": summary["ship"],
            "issues": summary["issues"],
        },
        "bench": bench(),
    }
    with open(HERE / "src" / "assets.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print("\n".join(out["before"]["screen"]))
    print()
    print("\n".join(out["after"]["screen"]))
    print(out["mintfig"])
    print(json.dumps(out["bench"]))


if __name__ == "__main__":
    main()
