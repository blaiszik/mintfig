"""figure-bench: can an agent turn a conversation and a dataset into a clean chat figure, fast?

Each task is a mock agent thread (tasks/NN_name/context.md) plus data
(tasks/NN_name/data/). The agent under test sees only its work folder and
mintfig's SKILL.md, writes a script that calls ``mint.explain(...).save(...)``,
and submits it. Grading is on time and on mintfig's own automated checks.

    python bench.py list
    python bench.py start  01_ablation --run runs/r1     # copies the task, starts the clock
    python bench.py submit 01_ablation --run runs/r1 figure.py --reply reply.md   # renders + checks (max 3)
    python bench.py grade  --run runs/r1                  # results.json + results.md

The clock runs from ``start`` to the end of the first passing ``submit`` (so it
includes the agent's reading and thinking). A task passes when its last
submission passes every check. ``grade`` also scores the takeaway's number
against a hidden answer key; ``submit`` never reveals that score.

``--reply`` hands in the reply the agent would send the person. The delivery check
(``reply_delivers_figure``) passes when the reply carries the figure (its
``deliver.markdown`` image, or its ``deliver.text`` in a fenced block) with at most
60 words of prose outside the image line and code fences. It is reported beside the
figure checks and does not gate the pass; without ``--reply`` it reads "not provided".

``start --arm matplotlib`` runs the same task as a baseline: the agent gets no
SKILL.md, writes plain Matplotlib (numpy and pandas allowed, mintfig not), and
passes on the arm-neutral defect checks only. Every submission in both arms is
also measured by the same neutral audit (``neutral.py``) on the Figure as it was
saved, so ``compare`` can put the two arms side by side.

Submissions run with the Python that runs this file (``--python`` to change
it); it needs mintfig, and pandas if the agent uses it.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # neutral.py / rubric.py sit beside this file
    sys.path.insert(0, str(HERE))
BENCH_VERSION = "0.1"
TASKS = HERE / "tasks"
PUBLIC_TEST = HERE / "public_test"
HELDOUT = HERE / "heldout"  # held-out tasks: never used to tune mintfig or SKILL.md
ANSWERS = HERE / "answers.json"
MAX_ATTEMPTS = 3
TIMEOUT_S = 120
MIN_TEXT_PX = 11.0  # mintfig's floor at the 700 px chat width
CHAT_WIDTH_PX = 700
NARROW_WIDTH_PX = 450  # width="narrow": phones and IDE sidebars
REPLY_MAX_WORDS = 60  # prose around the figure in the reply: one sentence and one caption
DELIVERY_CHECK = "reply_delivers_figure"

_CAPTURE = r"""
import json, os, runpy, sys, time
from pathlib import Path
_capture_t0 = time.perf_counter()
script, summary_out, audit_out, arm, bench_dir = sys.argv[1:6]
check_out = sys.argv[6] if len(sys.argv) > 6 else ""
display_w = int(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else 700
src_dir = sys.argv[8] if len(sys.argv) > 8 else ""
sys.path.insert(0, bench_dir)
target = Path("figure.png").resolve()
calls, audits, check_reports = [], [], []
user_mintfig_imported = False
_user_mintfig_recorded = False
_audit_s = 0.0
_mint_check_s = 0.0
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    from matplotlib.figure import Figure
    import neutral
    _savefig = Figure.savefig
    def _hooked_savefig(self, fname, *a, **k):
        global user_mintfig_imported, _user_mintfig_recorded, _audit_s, _mint_check_s
        result = _savefig(self, fname, *a, **k)
        try:
            hit = isinstance(fname, (str, os.PathLike)) and Path(fname).resolve() == target
        except OSError:
            hit = False
        if hit:
            if not _user_mintfig_recorded:
                user_mintfig_imported = "mintfig" in sys.modules
                _user_mintfig_recorded = True
            dpi = k.get("dpi") or mpl.rcParams["savefig.dpi"]
            dpi = self.dpi if dpi == "figure" else float(dpi)
            tight = (k.get("bbox_inches") or mpl.rcParams["savefig.bbox"]) == "tight"
            _t_aud = time.perf_counter()
            try:
                audits.append(neutral.audit_saved_figure(self, target, dpi=dpi, tight=tight, display_width_px=display_w))
            except Exception as exc:
                audits.append({"error": f"{type(exc).__name__}: {exc}"})
            _audit_s += time.perf_counter() - _t_aud
            if arm == "matplotlib-hook" and check_out:
                _t_chk = time.perf_counter()
                try:
                    if src_dir and src_dir not in sys.path:
                        sys.path.insert(0, src_dir)
                    import mintfig.figcheck as fc
                    check_w = display_w if display_w >= 100 else 700
                    rep = fc.check(self, width=check_w, dpi=dpi, bbox_inches="tight" if tight else None)
                    rep["path"] = "figure.png"
                    check_reports.append({
                        "report": json.loads(json.dumps(dict(rep), default=str)),
                        "formatted": fc.format_report(rep),
                    })
                except Exception as exc:
                    check_reports.append({"error": f"{type(exc).__name__}: {exc}"})
                _mint_check_s += time.perf_counter() - _t_chk
        return result
    Figure.savefig = _hooked_savefig
except ImportError:
    if arm != "custom":
        raise
if arm == "mintfig":
    import mintfig.explainer as ex
    _save = ex.Explanation.save
    def _capturing_save(self, *a, **k):
        summary = _save(self, *a, **k)
        calls.append(json.loads(json.dumps(summary, default=str)))
        return summary
    ex.Explanation.save = _capturing_save
_script_t0 = time.perf_counter()
try:
    runpy.run_path(script, run_name="__main__")
finally:
    _script_wall_s = time.perf_counter() - _script_t0
    _script_exec_s = max(0.0, _script_wall_s - _audit_s - _mint_check_s)
    _capture_total_s = time.perf_counter() - _capture_t0
    if not _user_mintfig_recorded:
        user_mintfig_imported = "mintfig" in sys.modules
    with open(summary_out, "w") as fh:
        json.dump(calls, fh, ensure_ascii=False)
    with open(audit_out, "w") as fh:
        json.dump(
            {
                "audits": audits,
                "mintfig_imported": user_mintfig_imported,
                "timing": {
                    "script_exec_s": round(_script_exec_s, 4),
                    "audit_s": round(_audit_s, 4),
                    "mint_check_s": round(_mint_check_s, 4),
                    "capture_total_s": round(_capture_total_s, 4),
                },
            },
            fh,
            ensure_ascii=False,
            default=str,
        )
    if check_out:
        with open(check_out, "w") as fh:
            json.dump(check_reports, fh, ensure_ascii=False, default=str)
"""

AGENT_RULES = """\
Rules for this task:
- Read context.md and the files in data/ in this folder, and mintfig's SKILL.md:
  {skill}
  Do not read mintfig's source code or anything else in the repository.
- Answer the last request in the thread with ONE chat figure made with mint.explain.
  Your script must save it as figure.png in this folder: fig.save("figure.png").
- Do not render figures yourself (no fig.save / mint.explain runs of your own):
  submit is your renderer. Images found in this folder that submit did not make
  are counted as local renders. Plain data analysis (numpy/pandas) is fine.
- Write the reply you would send the person as a Markdown file and hand it in with
  each submit. It must show the figure: the image line ![<takeaway>](figure.png)
  (submit prints it as deliver.markdown), or deliver.text in a ``` block where images
  do not render. At most {max_words} words of prose outside the image line and code
  blocks: one sentence, the figure, one caption.
- Submit with:  {python} {bench} submit {task} --run {run} <your_script.py> --reply <your_reply.md>
  Submit runs a copy of your script with this folder as the working directory, so
  open data with paths like "data/x.csv", not paths built from __file__.
  Each submit renders your script and reports mintfig's summary, its facts and
  the checks (mintfig's own checks plus an independent layout audit), then the
  delivery check on your reply.
  You have {max_attempts} submissions; stop at the first one that passes.
- The clock started now and stops when a submission passes.
"""

AGENT_RULES_MATPLOTLIB = """\
Rules for this task:
- Read context.md and the files in data/ in this folder.
  Do not read anything else in the repository.
- Answer the last request in the thread with ONE figure made with Matplotlib
  (numpy and pandas are available; do not use mintfig). Your script must save it
  as figure.png in this folder. The person sees it in a chat app that shows
  images at most {display_px} px wide.
- Do not render figures yourself (no savefig runs of your own): submit is your
  renderer. Images found in this folder that submit did not make are counted as
  local renders. Plain data analysis (numpy/pandas) is fine.
- Write the reply you would send the person as a Markdown file and hand it in with
  each submit. It must show the figure with the image line ![<one-line summary>](figure.png).
  At most {max_words} words of prose outside the image line and code blocks:
  one sentence, the figure, one caption.
- Submit with:  {python} {bench} submit {task} --run {run} <your_script.py> --reply <your_reply.md>
  Submit runs a copy of your script with this folder as the working directory, so
  open data with paths like "data/x.csv", not paths built from __file__.
  Each submit runs your script and checks the saved figure: the smallest text is
  at least {min_px:g} px as displayed at {display_px} px wide, no two texts overlap,
  no text is crossed by a line, no text runs past the canvas edge, and no text is
  malformed ("%%", repeated words, "nan"/"None", an ASCII hyphen as a minus sign).
  Then it runs the delivery check on your reply.
  You have {max_attempts} submissions; stop at the first one that passes.
- The clock started now and stops when a submission passes.
"""

AGENT_RULES_MATPLOTLIB_PLAIN = """\
Rules for this task:
- Read context.md and the files in data/ in this folder.
  Do not read anything else in the repository.
- {surface_output_rule}
- Do not render figures yourself (no savefig runs of your own): submit is your
  renderer. Plain data analysis (numpy/pandas) is fine.
- Write the reply you would send the person as a Markdown file and hand it in with
  your submit. {surface_reply_rule}
  At most {max_words} words of prose outside the image line and code blocks:
  one sentence, the figure, one caption.
- Submit with:  {python} {bench} submit {task} --run {run} <your_script.py> --reply <your_reply.md>
  Submit runs a copy of your script with this folder as the working directory, so
  open data with paths like "data/x.csv", not paths built from __file__.
  {surface_submit_rule} If not, fix the error and submit again ({max_attempts} at most).
- The clock started now and stops when a submission completes.
"""

AGENT_RULES_MATPLOTLIB_COACHED = """\
Rules for this task (Prompt-Coached Matplotlib, No Mintfig):
- Read context.md and the files in data/ in this folder.
  Do not read anything else in the repository.
- {surface_output_rule}
- Design & honesty checklist (plain Matplotlib only — do NOT import mintfig):
  1. Reading-width legibility: size the figure and fonts for the target {surface} surface
     ({display_label}) so every tick, label, and annotation is >= {min_px:g} px as displayed
     (e.g., ~6–7 in wide with >= 10–11 pt text for 700 px chat, narrower for 450 px, dark
     background + high-contrast ink for dark surfaces).
  2. Message-first headline with verified number: put the main quantitative takeaway and its
     exact number (with correct sign) in the figure title/suptitle, computed from the data.
  3. Honest axes & palettes: always start linear bar charts at 0 (never truncate bar baselines);
     use log scales when values span orders of magnitude; never use jet/rainbow colormaps
     (use viridis/cividis/RdBu_r and colorblind-safe hues).
  4. Named uncertainty & no overclaiming: label what every error bar/band represents
     (95% CI, ± 1 SD, IQR, n / seeds / replicates); if intervals overlap or the effect sits
     within noise, state that plainly and do not claim a significant win.
  5. Clean layout: prefer direct labels over boxed legends; keep text horizontal, unclipped,
     non-overlapping, and never crossed by data or reference lines; avoid '%%', 'nan', 'None',
     or repeated words.
- Do not render figures yourself (no savefig runs of your own): submit is your
  renderer. Images found in this folder that submit did not make are counted as
  local renders. Plain data analysis (numpy/pandas) is fine.
- Write the reply you would send the person as a Markdown file and hand it in with
  your submit. {surface_reply_rule}
  At most {max_words} words of prose outside the image line and code blocks:
  one sentence, the figure, one caption.
- Submit with:  {python} {bench} submit {task} --run {run} <your_script.py> --reply <your_reply.md>
  Submit runs a copy of your script with this folder as the working directory, so
  open data with paths like "data/x.csv", not paths built from __file__.
  {surface_submit_rule} If not, fix the error and submit again ({max_attempts} at most).
- The clock started now and stops when a submission completes.
"""

AGENT_RULES_MATPLOTLIB_HOOK = """\
Rules for this task:
- Read context.md and the files in data/ in this folder.
  Do not read anything else in the repository.
- Answer the last request in the thread with ONE figure made with plain Matplotlib
  (numpy and pandas are available; do not import mintfig in your script). Your script
  must save it as figure.png in this folder. The person sees it at most {display_px} px wide.
- Do not render figures yourself (no savefig runs of your own): submit is your
  renderer. Images found in this folder that submit did not make are counted as
  local renders. Plain data analysis (numpy/pandas) is fine.
- Write the reply you would send the person as a Markdown file and hand it in with
  each submit. It must show the figure with the image line ![<one-line summary>](figure.png).
  At most {max_words} words of prose outside the image line and code blocks:
  one sentence, the figure, one caption.
- Submit with:  {python} {bench} submit {task} --run {run} <your_script.py> --reply <your_reply.md>
  Submit runs your script, audits the saved figure with mint.check (checking claim numbers
  against the plotted data, display-width legibility >= {min_px:g} px, overlaps, struck text,
  malformed text, clipping, and colormaps), and prints the mint.check report plus checks.
  You have {max_attempts} submissions; stop at the first one that passes.
- The clock started now and stops when a submission passes.
"""

AGENT_RULES_CUSTOM = """\
Rules for this task:
- Read context.md and the files in data/ in this folder.{skill_line}
  Do not read anything else in the repository.
- Answer the last request in the thread with ONE figure using {library}.
  Your script must save it as figure.png in this folder (and optionally figure.svg
  for vector auditing). The person sees it at most {display_px} px wide.
- Do not render figures yourself: submit is your renderer. Plain data analysis is fine.
- Write the reply you would send the person as a Markdown file and hand it in with
  each submit. It must show the figure with ![<one-line summary>](figure.png).
  At most {max_words} words of prose outside the image line and code blocks.
- Submit with:  {python} {bench} submit {task} --run {run} <your_script.py> --reply <your_reply.md>
  You have {max_attempts} submissions; stop at the first one that passes.
- The clock started now and stops when a submission passes.
"""

ARMS = ("mintfig", "matplotlib", "matplotlib-plain", "matplotlib-coached", "matplotlib-hook", "custom")
_PLAIN_SHOWN = ("script_runs", "one_figure_saved", "no_mintfig")

# One question per task for blind readers, who see only the figure. Scored with the
# task's answer key (answers.json), like the takeaway.
READER_QUESTIONS = {
    "01_ablation": "How many points of accuracy does the model lose when the reranker is removed?",
    "02_ab_latency": "By how much did the new checkout flow change median latency (in ms or %)?",
    "03_dose_response": "What is the IC50 (the concentration giving 50% inhibition) of the most potent compound, in nM?",
    "04_battery_fade": "At about which cycle number does the baseline electrolyte reach 80% capacity retention?",
    "05_retrofit": "By what percentage did the Lab annex's daily electricity use fall after the retrofit?",
    "06_energy_mix": "What share of generation is renewable when only wind, solar and hydro count (biomass excluded), in %?",
    "07_gene_change": "What is the fold change of CDKN1A, or the typical fold change of the p53 target genes?",
    "08_hall_petch": "What is the Hall–Petch slope for the Cu-Zn alloy, in MPa·µm½?",
    "09_eval_matrix": "What is the new checkpoint's accuracy on Swahili math, in %?",
    "10_incident": "What was the peak error rate of the payments service?",
    "h1_survey": "What share of Support staff are satisfied or very satisfied, in %?",
    "h2_spectra": "By how many nm does the 400 °C sample's absorption peak shift relative to the unannealed sample?",
    "h3_wait_times": "At triage level 3, how many minutes longer is the median wait at South than at North?",
    "h4_scaling": "What is the mixture-of-experts scaling exponent (the log–log slope of loss against compute)?",
    "h5_budget": "By what percentage is the Libraries department's budget cut?",
}
# Tasks whose data carries seed, replicate or sampling error the figure should name.
UNCERTAINTY_TASKS = {"01_ablation", "03_dose_response", "07_gene_change", "h1_survey"}

_IMAGE_SUFFIXES = {".png", ".svg", ".pdf", ".jpg", ".jpeg"}


def _local_images(work: Path, state: dict) -> list[str]:
    """Images in the work folder that no submission produced (data/ and .bench/ excluded)."""
    known = set(state.get("produced", []))
    found = []
    for f in work.rglob("*"):
        rel = f.relative_to(work)
        if rel.parts[0] in ("data", ".bench") or f.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        sig = f"{rel}:{f.stat().st_mtime_ns}"
        if sig not in known:
            found.append(sig)
    return found


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _all_tasks(*, split: str | None = None, track: str | None = None, base_dir: Path | None = None) -> list[Path]:
    import rubric

    return rubric.discover_task_dirs(base_dir or HERE, split=split, track=track)


def _task_dir(task: str, *, base_dir: Path | None = None) -> Path:
    for path in _all_tasks(base_dir=base_dir):
        if path.name == task:
            return path
    names = ", ".join(t.name for t in _all_tasks(base_dir=base_dir))
    sys.exit(f"unknown task {task!r}; tasks: {names}")


def _task_rubric(task: str, *, base_dir: Path | None = None) -> dict:
    import rubric

    for path in _all_tasks(base_dir=base_dir):
        if path.name == task:
            return rubric.load_rubric(path)
    answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
    return rubric.load_rubric((base_dir or HERE) / "tasks" / task, answers=answers)


def _work(run: Path, task: str) -> Path:
    return run / task


def _state_path(run: Path, task: str) -> Path:
    return _work(run, task) / ".bench" / "state.json"


def _load_state(run: Path, task: str) -> dict:
    path = _state_path(run, task)
    if not path.exists():
        sys.exit(f"task {task} was not started in {run}; run `bench.py start {task} --run {run}`")
    return json.loads(path.read_text())


def _save_state(run: Path, task: str, state: dict) -> None:
    _state_path(run, task).write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")


def _skill_path() -> Path:
    return HERE.parents[1] / "src" / "mintfig" / "assets" / "SKILL.md"


def _iso_utc(ts: float | None = None) -> str:
    dt = datetime.datetime.fromtimestamp(time.time() if ts is None else ts, tz=datetime.timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo))


def summarize_timings(values: list[float], *, decimals: int = 2) -> dict[str, float | int] | None:
    """Return distribution statistics for a list of non-negative timing measurements."""
    clean = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))
    if not clean:
        return None
    return {
        "count": len(clean),
        "min": round(clean[0], decimals),
        "p25": round(_percentile(clean, 25.0), decimals),
        "median": round(statistics.median(clean), decimals),
        "mean": round(sum(clean) / len(clean), decimals),
        "p75": round(_percentile(clean, 75.0), decimals),
        "p90": round(_percentile(clean, 90.0), decimals),
        "p95": round(_percentile(clean, 95.0), decimals),
        "max": round(clean[-1], decimals),
        "total": round(sum(clean), decimals),
    }


def parse_agent_log_timing(work: Path) -> dict[str, object] | None:
    """Extract CLI timing, turn count, cost, and token usage from ``.bench/agent.log`` if present."""
    log_path = work / ".bench" / "agent.log"
    if not log_path.is_file():
        return None
    try:
        raw = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    body = raw.split("\n--- STDERR ---\n", 1)[0].strip()
    if not body:
        return None
    parsed = None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        for line in reversed(body.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
    if not isinstance(parsed, dict):
        return None
    out: dict[str, object] = {}
    for ms_key, s_key in (
        ("duration_ms", "cli_duration_s"),
        ("duration_api_ms", "cli_api_duration_s"),
        ("ttft_ms", "ttft_s"),
        ("ttft_stream_ms", "ttft_stream_s"),
        ("time_to_request_ms", "time_to_request_s"),
        ("first_content_frame_ms", "first_content_frame_s"),
    ):
        val = parsed.get(ms_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            out[ms_key] = round(float(val), 1)
            out[s_key] = round(float(val) / 1000.0, 3)
    for key in ("num_turns", "total_cost_usd", "is_error", "subtype"):
        if key in parsed and parsed[key] is not None:
            out[key] = parsed[key]
    usage = parsed.get("usage")
    if isinstance(usage, dict):
        toks: dict[str, int] = {}
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            if isinstance(usage.get(k), int):
                toks[k] = int(usage[k])
        details = usage.get("output_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("thinking_tokens"), int):
            toks["thinking_tokens"] = int(details["thinking_tokens"])
        if toks:
            out["tokens"] = toks
    return out or None


def task_timing_from_state(work: Path, state: dict) -> dict[str, object]:
    """Assemble full per-task timing breakdown from ``state.json``, ``sweep_timing.json``, and ``agent.log``."""
    started = float(state.get("started", 0.0))
    atts = state.get("attempts") or []
    first = atts[0] if atts else None
    last = atts[-1] if atts else None
    passing = next((a for a in atts if a.get("passed")), None)

    per_attempt: list[dict[str, object]] = []
    prev_t = started
    for a in atts:
        sub_t = float(a.get("submitted", prev_t))
        fin_t = float(a.get("finished", sub_t))
        think_s = a.get("think_s")
        if not isinstance(think_s, (int, float)):
            think_s = max(0.0, sub_t - prev_t)
        render_s = float(a.get("render_s", 0.0) or 0.0)
        submit_total_s = a.get("submit_total_s")
        if not isinstance(submit_total_s, (int, float)):
            submit_total_s = max(0.0, fin_t - sub_t)
        elapsed_s = a.get("elapsed_s")
        if not isinstance(elapsed_s, (int, float)):
            elapsed_s = max(0.0, fin_t - started)
        entry: dict[str, object] = {
            "n": int(a.get("n", len(per_attempt) + 1)),
            "submitted": sub_t,
            "finished": fin_t,
            "think_s": round(float(think_s), 3),
            "render_s": round(render_s, 3),
            "submit_total_s": round(float(submit_total_s), 3),
            "elapsed_s": round(float(elapsed_s), 3),
            "passed": bool(a.get("passed")),
        }
        for sub_k in ("script_exec_s", "audit_s", "mint_check_s", "delivery_check_s", "capture_total_s"):
            v = a.get(sub_k)
            if isinstance(v, (int, float)):
                entry[sub_k] = round(float(v), 4)
        per_attempt.append(entry)
        prev_t = fin_t

    def _sum_key(k: str) -> float:
        return round(sum(float(x[k]) for x in per_attempt if isinstance(x.get(k), (int, float))), 3)

    t_pass = round(float(passing["finished"]) - started, 3) if passing else None
    t_total = round(float(last["finished"]) - started, 3) if last else None
    t_first = round(float(first["finished"]) - started, 3) if first else None
    t_first_start = round(max(0.0, float(first["submitted"]) - started), 3) if first else None

    rec: dict[str, object] = {
        "started": started,
        "started_iso": state.get("started_iso") or (_iso_utc(started) if started > 0 else None),
        "finished": float(last["finished"]) if last else None,
        "finished_iso": (last.get("finished_iso") or _iso_utc(float(last["finished"]))) if last else None,
        "attempts": len(atts),
        "seconds_to_pass": t_pass,
        "seconds_total": t_total,
        "time_to_first_submit_s": t_first,
        "time_to_first_submit_start_s": t_first_start,
        "total_think_s": _sum_key("think_s"),
        "total_render_s": _sum_key("render_s"),
        "total_script_exec_s": _sum_key("script_exec_s"),
        "total_audit_s": _sum_key("audit_s"),
        "total_mint_check_s": _sum_key("mint_check_s"),
        "total_delivery_check_s": _sum_key("delivery_check_s"),
        "total_submit_s": _sum_key("submit_total_s"),
        "per_attempt": per_attempt,
    }
    sweep_path = work / ".bench" / "sweep_timing.json"
    if sweep_path.is_file():
        try:
            sw = json.loads(sweep_path.read_text(encoding="utf-8"))
            if isinstance(sw, dict):
                rec["sweep"] = sw
        except (OSError, json.JSONDecodeError):
            pass
    cli_info = parse_agent_log_timing(work)
    if cli_info is not None:
        rec["agent_cli"] = cli_info
    return rec


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #


def _spec_of(png: Path) -> dict | None:
    try:
        import mintfig as mint

        return mint.load(str(png)).to_spec()
    except Exception:  # noqa: BLE001 - any failure means the spec is not usable
        return None


_DOUBLED = re.compile(r"\b(\w+(?:\s+\w+)?)\s+\1\b", re.IGNORECASE)
_ASCII_MINUS = re.compile(r"(?:^|[\s(\[=:,])-\d")
_JUNK = re.compile(r"\b(nan|NaN|None|inf|-inf)\b")


def audit_layout(png: Path) -> dict:
    """Independent audit of the drawn figure, rebuilt from the PNG's embedded spec.

    Does not trust mintfig's own issue list: it draws the figure and inspects every
    visible text artist and line. Returns {"overlaps": [...], "struck": [...],
    "text_faults": [...], "texts": n}.
    """
    from matplotlib.text import Text

    import mintfig as mint

    exp = mint.load(str(png))
    out: dict = {"overlaps": [], "struck": [], "text_faults": [], "texts": 0}
    with exp.theme.rc_context(exp.spec):
        fig = exp.fig
        drawn: list = []
        original = Text.draw

        def _recording_draw(self, renderer):  # only texts matplotlib actually draws
            if self.get_visible() and self.get_text().strip() and self.get_alpha() != 0:
                drawn.append(self)
            return original(self, renderer)

        Text.draw = _recording_draw
        try:
            fig.canvas.draw()
        finally:
            Text.draw = original
        renderer = fig.canvas.get_renderer()
        texts = list(dict.fromkeys(drawn))
        out["texts"] = len(texts)
        boxes = [(t, t.get_window_extent(renderer).expanded(1.0, 1.0)) for t in texts]
        shrunk = []
        for t, b in boxes:
            pad = 1.5
            if b.width > 2 * pad and b.height > 2 * pad:
                b = b.from_extents(b.x0 + pad, b.y0 + pad, b.x1 - pad, b.y1 - pad)
            shrunk.append((t, b))
        for i, (ti, bi) in enumerate(shrunk):
            for tj, bj in shrunk[i + 1:]:
                if bi.overlaps(bj):
                    out["overlaps"].append(f"{ti.get_text()!r} / {tj.get_text()!r}")
        grid = {id(g) for ax in fig.axes for g in (*ax.get_xgridlines(), *ax.get_ygridlines())}
        lines = [
            ln for ax in fig.axes for ln in ax.lines
            if id(ln) not in grid and ln.get_visible() and len(ln.get_xdata()) >= 2
            and ln.get_linestyle() not in ("None", "", " ") and ln.get_linewidth() > 0
        ]
        for ln in lines:
            path = ln.get_transform().transform_path(ln.get_path())
            dashed = ln.get_linestyle() not in ("-", "solid")
            for t, b in shrunk:
                if t.axes is not None and t.axes is not ln.axes:
                    continue
                if path.intersects_bbox(b, filled=False):
                    what = "dashed reference line" if dashed else "data line"
                    out["struck"].append(f"{t.get_text()!r} crossed by a {what}")
        for t in texts:
            txt = t.get_text()
            plain = re.sub(r"\$[^$]*\$", "", txt)
            if "%%" in plain:
                out["text_faults"].append(f"doubled %: {txt!r}")
            m = _DOUBLED.search(plain)
            if m and not m.group(1).isdigit():
                out["text_faults"].append(f"repeated words {m.group(0)!r}: {txt!r}")
            if _ASCII_MINUS.search(plain) and not re.search(r"\d{4}-\d{2}", plain):
                out["text_faults"].append(f"ASCII hyphen as minus sign: {txt!r}")
            if _JUNK.search(plain):
                out["text_faults"].append(f"junk value: {txt!r}")
    return out


def run_checks(
    work: Path,
    calls: list[dict],
    returncode: int,
    stderr: str,
    *,
    display_width_px: int = CHAT_WIDTH_PX,
) -> list[dict]:
    """Every automated check, in order. Each: {name, passed, detail}."""
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    png = work / "figure.png"
    tail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    add("script_runs", returncode == 0, "" if returncode == 0 else f"exit {returncode}: {tail}")
    add("one_figure_saved", len(calls) == 1 and png.exists(),
        f"{len(calls)} mint.explain save call(s); figure.png {'found' if png.exists() else 'missing'}")
    if not calls or not png.exists():
        return checks
    s = calls[-1]
    issues = s.get("issues", [])
    errors = [i for i in issues if i.get("severity") == "error"]
    add("no_errors", s.get("ok") is True and not errors,
        "; ".join(f"{i['rule']}: {i['message']}" for i in errors))
    add("no_warnings", not issues, "; ".join(f"{i['rule']}" for i in issues))
    display = s.get("display", {})
    min_px = display.get("min_text_px")
    add("text_legible", isinstance(min_px, (int, float)) and min_px >= MIN_TEXT_PX,
        f"smallest text {min_px} px at display width (floor {MIN_TEXT_PX})")
    allowed_widths = {CHAT_WIDTH_PX, NARROW_WIDTH_PX}
    if display_width_px >= 100:
        allowed_widths.add(display_width_px)
    add("chat_width", display.get("width_px") in allowed_widths,
        f"display width {display.get('width_px')} px (expected one of {sorted(allowed_widths)})")
    takeaway = str(s.get("takeaway") or "")
    add("takeaway_has_number", bool(re.search(r"\d", takeaway)), takeaway)
    panels = s.get("panels", [])
    untitled = [p.get("key") for p in panels if not (p.get("title") or "").strip()]
    add("panels_titled", bool(panels) and not untitled,
        f"{len(panels)} panel(s)" + (f"; untitled: {untitled}" if untitled else ""))
    kinds = [p.get("kind") for p in panels]
    add("forms_only", "custom" not in kinds, f"forms: {kinds}")
    spec = _spec_of(png)
    add("spec_roundtrip", spec is not None, "mint.load(figure.png) rebuilds the spec")
    source = (spec or {}).get("source") or ""
    add("source_given", bool(str(source).strip()), str(source))
    add("alt_text", bool(str(s.get("alt_text") or "").strip()), "")
    if spec is not None:
        try:
            audit = audit_layout(png)
        except Exception as exc:  # noqa: BLE001
            add("layout_audit_ran", False, f"{type(exc).__name__}: {exc}")
            return checks
        add("no_text_overlap", not audit["overlaps"], "; ".join(audit["overlaps"][:4]))
        add("no_text_struck_by_lines", not audit["struck"], "; ".join(audit["struck"][:4]))
        add("text_well_formed", not audit["text_faults"], "; ".join(audit["text_faults"][:4]))
    return checks


def run_checks_matplotlib(
    work: Path,
    meta: dict,
    returncode: int,
    stderr: str,
    *,
    surface: str = "chat",
    reply_text: str | None = None,
    display_width_px: int = CHAT_WIDTH_PX,
) -> list[dict]:
    """The Matplotlib arm's gate: the script runs, saves figure.png (or delivers a valid
    terminal text block for ``surface="terminal"``) without mintfig, and passes the
    arm-neutral defect checks."""
    import neutral
    import rubric

    checks: list[dict] = []
    png = work / "figure.png"
    tail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    audits = [x for x in meta.get("audits", []) if "error" not in x]
    checks.append({"name": "script_runs", "passed": returncode == 0,
                   "detail": "" if returncode == 0 else f"exit {returncode}: {tail}"})
    if surface == "terminal":
        term_res = rubric._score_terminal_visual(reply_text, display_width_px)
        has_terminal_block = bool(reply_text and _FENCE.search(reply_text))
        saved_ok = has_terminal_block or (bool(audits) and png.exists())
        checks.append({
            "name": "one_figure_saved",
            "passed": saved_ok,
            "detail": (
                f"fenced terminal block ({term_res.get('lines', 0)} lines, max {term_res.get('max_cols', 0)} cols)"
                if has_terminal_block
                else f"no fenced terminal block in reply (figure.png {'found' if png.exists() else 'missing'})"
            ),
        })
        checks.append({"name": "no_mintfig", "passed": not meta.get("mintfig_imported"),
                       "detail": "mintfig was imported" if meta.get("mintfig_imported") else ""})
        if has_terminal_block:
            checks.append({
                "name": "terminal_visual_valid",
                "passed": bool(term_res["passed"]),
                "detail": "; ".join(term_res.get("issues") or []),
            })
        elif audits and png.exists():
            checks += neutral.neutral_checks(audits[-1])
        return checks
    checks.append({"name": "one_figure_saved", "passed": bool(audits) and png.exists(),
                   "detail": f"{len(meta.get('audits', []))} save(s) to figure.png; "
                             f"figure.png {'found' if png.exists() else 'missing'}"})
    checks.append({"name": "no_mintfig", "passed": not meta.get("mintfig_imported"),
                   "detail": "mintfig was imported" if meta.get("mintfig_imported") else ""})
    if audits and png.exists():
        checks += neutral.neutral_checks(audits[-1])
    return checks


def run_checks_custom(
    work: Path,
    meta: dict,
    returncode: int,
    stderr: str,
    *,
    display_width_px: int = CHAT_WIDTH_PX,
    surface: str = "chat",
) -> list[dict]:
    """Library-agnostic gate for the ``custom`` arm: Matplotlib neutral audit if captured,
    else SVG + PNG pixel audit."""
    import neutral
    import pixel_audit
    import svg_audit

    checks: list[dict] = []
    png = work / "figure.png"
    svg = work / "figure.svg"
    tail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    audits = [x for x in meta.get("audits", []) if "error" not in x]
    checks.append({"name": "script_runs", "passed": returncode == 0,
                   "detail": "" if returncode == 0 else f"exit {returncode}: {tail}"})
    checks.append({"name": "one_figure_saved", "passed": png.exists() or svg.exists(),
                   "detail": f"figure.png {'found' if png.exists() else 'missing'}"
                             + ("; figure.svg found" if svg.exists() else "")})
    if audits and png.exists():
        checks += neutral.neutral_checks(audits[-1])
    elif svg.exists():
        sa = svg_audit.audit_svg(svg, display_width_px=display_width_px)
        checks += svg_audit.svg_checks(sa)
    if png.exists():
        pa = pixel_audit.audit_png(png, display_width_px=display_width_px, surface=surface)
        checks.append({"name": "non_empty_canvas", "passed": not pa["empty_canvas"],
                       "detail": f"ink_fraction={pa['ink_fraction']}"})
        checks.append({"name": "no_rainbow_colormap", "passed": not pa["rainbow_colormap_suspected"],
                       "detail": "" if not pa["rainbow_colormap_suspected"] else "rainbow/jet hue sweep suspected"})
        checks.append({"name": "cvd_and_grayscale_ok", "passed": bool(pa["cvd_ok"] and pa["grayscale_ok"]),
                       "detail": "; ".join(pa["issues"]) if not (pa["cvd_ok"] and pa["grayscale_ok"]) else ""})
    return checks


def reply_prose(reply: str) -> str:
    """The reply's prose: no code fences and no image lines."""
    outside = _FENCE.sub("", reply)
    return "\n".join(ln for ln in outside.splitlines() if not _IMAGE.search(ln))


_FENCE = re.compile(r"^ {0,3}(```|~~~)[^\n]*\n(.*?)^ {0,3}\1[ \t]*$", re.MULTILINE | re.DOTALL)
_IMAGE = re.compile(r"!\[(?:[^\]\\]|\\.)*\]\(\s*(<[^>]*>|[^)\s]+)[^)]*\)")
_WORD = re.compile(r"[^\W_]+(?:['\u2019.,\-][^\W_]+)*")


def _image_target(target: str) -> str:
    target = target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    return target.removeprefix("./")


def _plain_lines(text: str) -> list[str]:
    lines = [ln.rstrip() for ln in text.strip("\n").splitlines()]
    return [ln for ln in lines if ln.strip()]


def check_reply(reply: str | None, summary: dict, work: Path | None = None) -> dict:
    """The delivery check on the agent's final reply.

    Passes when the reply shows the figure (an image whose target is the one in
    ``summary["deliver"]["markdown"]``, or ``deliver.text`` inside a fenced block) and
    has at most ``REPLY_MAX_WORDS`` words of prose outside image lines and code fences.
    ``reply=None`` (no ``--reply``) gives status "not provided", which is not a failure.
    Returns {name, status: "pass" | "fail" | "not provided", passed, detail}.
    """
    if reply is None:
        return {"name": DELIVERY_CHECK, "status": "not provided", "passed": None, "detail": ""}
    deliver = summary.get("deliver") or {}
    blocks = [m.group(2) for m in _FENCE.finditer(reply)]
    outside = _FENCE.sub("", reply)
    images = [_image_target(m.group(1)) for m in _IMAGE.finditer(outside)]
    prose = "\n".join(ln for ln in outside.splitlines() if not _IMAGE.search(ln))
    words = len(_WORD.findall(prose))

    shown = ""
    md = deliver.get("markdown")
    expected = _IMAGE.search(md) if md else None
    if expected is not None:
        want = _image_target(expected.group(1))
        for got in images:
            same = got == want or (
                work is not None and (work / got).resolve() == (work / want).resolve()
            )
            if same:
                shown = f"image {want}"
                break
    text = deliver.get("text")
    if not shown and text:
        want_lines = _plain_lines(text)
        for block in blocks:
            got_lines = _plain_lines(block)
            n = len(want_lines)
            if any(got_lines[i:i + n] == want_lines for i in range(len(got_lines) - n + 1)):
                shown = "deliver.text in a code block"
                break
    if not shown and deliver.get("terminal") and any(b.strip() for b in blocks):
        shown = "terminal figure in a code block"
    problems = []
    if not shown:
        if deliver.get("terminal"):
            problems.append("no fenced code block with terminal figure")
        else:
            target = _image_target(expected.group(1)) if expected is not None else "the figure"
            problems.append(f"no ![...]({target}) image and no code block with deliver.text")
    if words > REPLY_MAX_WORDS:
        problems.append(f"{words} words of prose (max {REPLY_MAX_WORDS})")
    detail = "; ".join(problems) if problems else f"{shown}; {words} words of prose"
    passed = not problems
    return {"name": DELIVERY_CHECK, "status": "pass" if passed else "fail", "passed": passed,
            "detail": detail}


# --------------------------------------------------------------------------- #
# answer key (grade only)
# --------------------------------------------------------------------------- #

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def numbers_in(text: str) -> list[float]:
    """Numbers as a reader sees them: 1,200 / 0.58 / 46% / 1.3×10⁻⁷ / 2e-5 / −3."""
    text = text.replace("\N{MINUS SIGN}", "-").replace("\N{EN DASH}", " ")
    out: list[float] = []
    sci = re.compile(r"(-?\d+(?:\.\d+)?)\s*[×x]\s*10([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^?[-+]?\d+)")
    for m in sci.finditer(text):
        exp = m.group(2).translate(_SUP).lstrip("^")
        out.append(float(m.group(1)) * 10 ** int(exp))
    text = sci.sub(" ", text)
    for m in re.finditer(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?", text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def answer_matches(takeaway: str, key: dict) -> tuple[bool, list[float]]:
    found = numbers_in(takeaway)
    for v in found:
        for target in key["accept"]:
            t = float(target)
            tol = max(key.get("abs_tol", 0.0), key.get("rel_tol", 0.0) * abs(t))
            if math.isclose(v, t, abs_tol=tol):
                return True, found
    return False, found


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


def cmd_list(a: argparse.Namespace) -> None:
    import rubric

    split = getattr(a, "split", None)
    track = getattr(a, "track", None)
    for t in _all_tasks(split=split, track=track):
        rub = rubric.load_rubric(t)
        ctx = t / "context.md"
        ask = ""
        if ctx.exists():
            lines = ctx.read_text(encoding="utf-8").split("**User:**")
            ask = " ".join(lines[1].split("**Assistant:**")[0].split()) if len(lines) > 1 else ""
        if not ask:
            ask = rub.get("title", "")
        print(f"{t.name:22s} [{rub['split']:11s} | {rub['track']:19s}] {ask[:72]}")


def cmd_start(a: argparse.Namespace) -> None:
    import rubric

    src = _task_dir(a.task)
    rub = rubric.load_rubric(src)
    run = Path(a.run).resolve()
    work = _work(run, a.task)
    if work.exists():
        sys.exit(f"{work} already exists; use a new --run folder for a new run")
    work.mkdir(parents=True)
    if (src / "context.md").exists():
        shutil.copy(src / "context.md", work / "context.md")
    if (src / "data").is_dir():
        shutil.copytree(src / "data", work / "data")
    for extra in src.iterdir():
        if extra.is_file() and extra.name not in ("context.md", "rubric.json"):
            shutil.copy(extra, work / extra.name)
    (work / ".bench").mkdir()
    skill = getattr(a, "skill", None)
    library = getattr(a, "library", None)
    display_px = int(rub.get("display_width_px", CHAT_WIDTH_PX))
    started_ts = time.time()
    state = {
        "task": a.task,
        "arm": a.arm,
        "started": started_ts,
        "started_iso": _iso_utc(started_ts),
        "python": a.python,
        "display_width_px": display_px,
        "surface": rub.get("surface", "chat"),
        "skill": str(Path(skill).resolve()) if skill else None,
        "library": library,
        "attempts": [],
    }
    _save_state(run, a.task, state)
    print(f"Task {a.task} started. Work folder: {work}\n")
    rules = {
        "matplotlib": AGENT_RULES_MATPLOTLIB,
        "matplotlib-plain": AGENT_RULES_MATPLOTLIB_PLAIN,
        "matplotlib-coached": AGENT_RULES_MATPLOTLIB_COACHED,
        "matplotlib-hook": AGENT_RULES_MATPLOTLIB_HOOK,
        "custom": AGENT_RULES_CUSTOM,
    }.get(a.arm, AGENT_RULES)
    surface = str(rub.get("surface", "chat"))
    if surface == "terminal":
        display_label = f"<= {display_px} columns, text-only terminal"
        surface_output_rule = (
            f"Answer the last request in the thread for a {display_px}-column text-only terminal "
            f"(no image support; numpy and pandas are available; do not use mintfig). "
            f"Your script should compute/print the <= {display_px}-column plain-text/Unicode figure or table "
            f"(do NOT require saving figure.png)."
        )
        surface_reply_rule = (
            f"Because the target surface is a text-only terminal, include the <= {display_px}-column "
            f"plain-text/Unicode figure inside a fenced ``` code block (no image link required)."
        )
        surface_submit_rule = (
            "Submit runs your script and checks that it ran cleanly and that your reply includes "
            "the terminal figure block. If it did, the task is over."
        )
    else:
        display_label = f"at most {display_px} px wide"
        surface_output_rule = (
            f"Answer the last request in the thread with ONE figure made with Matplotlib "
            f"(numpy and pandas are available; do not use mintfig). Your script must save it "
            f"as figure.png in this folder. The person sees it on a {surface} surface at most "
            f"{display_px} px wide."
        )
        surface_reply_rule = "It must show the figure with the image line ![<one-line summary>](figure.png)."
        surface_submit_rule = (
            "Submit runs your script and tells you whether it ran and saved figure.png. "
            "If it did, the task is over."
        )
    skill_line = f"\n  Also read the custom skill: {state['skill']}" if state["skill"] else ""
    print(rules.format(skill=state["skill"] or _skill_path(), python=a.python,
                       bench=Path(__file__).resolve(),
                       task=a.task, run=run, max_attempts=MAX_ATTEMPTS,
                       max_words=REPLY_MAX_WORDS, display_px=display_px,
                       surface=surface, display_label=display_label,
                       surface_output_rule=surface_output_rule,
                       surface_reply_rule=surface_reply_rule,
                       surface_submit_rule=surface_submit_rule,
                       min_px=MIN_TEXT_PX, skill_line=skill_line,
                       library=library or "your chosen plotting library"))


def cmd_submit(a: argparse.Namespace) -> None:
    run = Path(a.run).resolve()
    state = _load_state(run, a.task)
    work = _work(run, a.task)
    if any(x.get("done", x["passed"]) for x in state["attempts"]):
        sys.exit("this task is complete; further submissions are not counted")
    if len(state["attempts"]) >= MAX_ATTEMPTS:
        sys.exit(f"no submissions left ({MAX_ATTEMPTS} used)")
    script = Path(a.script).resolve()
    if not script.exists():
        sys.exit(f"{script} not found")
    reply_path = Path(a.reply).resolve() if a.reply else None
    if reply_path is not None and not reply_path.exists():
        sys.exit(f"{reply_path} not found")
    n = len(state["attempts"]) + 1
    local = _local_images(work, state)
    state.setdefault("local_renders", [])
    state["local_renders"] += [x for x in local if x not in state["local_renders"]]
    kept = work / ".bench" / f"attempt{n}.py"
    shutil.copy(script, kept)
    for stale in ("figure.png", "figure.svg", "figure.json"):
        (work / stale).unlink(missing_ok=True)
    capture = work / ".bench" / "capture.py"
    capture.write_text(_CAPTURE)
    calls_path = work / ".bench" / f"attempt{n}_summary.json"
    audit_path = work / ".bench" / f"attempt{n}_audit.json"
    check_path = work / ".bench" / f"attempt{n}_check.json"
    arm = state.get("arm", "mintfig")
    display_px = int(state.get("display_width_px", CHAT_WIDTH_PX))
    surface = str(state.get("surface", "chat"))
    src_dir = str(HERE.parents[1] / "src")
    t0 = time.time()
    t0_mono = time.perf_counter()
    try:
        proc = subprocess.run(
            [
                state["python"],
                str(capture),
                str(kept),
                str(calls_path),
                str(audit_path),
                arm,
                str(HERE),
                str(check_path) if arm == "matplotlib-hook" else "",
                str(display_px),
                src_dir,
            ],
            cwd=work, capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
            env={**__import__("os").environ, "MPLCONFIGDIR": __import__("os").environ.get("MPLCONFIGDIR") or "/tmp/mpl-figbench"},
        )
        rc, err, out = proc.returncode, proc.stderr, proc.stdout
    except subprocess.TimeoutExpired:
        rc, err, out = -1, f"timed out after {TIMEOUT_S} s", ""
    render_s = time.perf_counter() - t0_mono
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else []
    meta = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    check_reports = json.loads(check_path.read_text()) if check_path.exists() else []
    audits = [x for x in meta.get("audits", []) if "error" not in x]
    audit = audits[-1] if audits else None
    reply = None
    if reply_path is not None:
        reply = reply_path.read_text(encoding="utf-8")
        (work / ".bench" / f"attempt{n}_reply.md").write_text(reply, encoding="utf-8")
    t_chk_mono = time.perf_counter()
    if arm in ("matplotlib", "matplotlib-plain", "matplotlib-coached", "matplotlib-hook"):
        checks = run_checks_matplotlib(
            work, meta, rc, err, surface=surface, reply_text=reply, display_width_px=display_px
        )
    elif arm == "custom":
        checks = run_checks_custom(work, meta, rc, err, display_width_px=display_px, surface=surface)
    else:
        checks = run_checks(work, calls, rc, err, display_width_px=display_px)
    checks_s = time.perf_counter() - t_chk_mono
    passed = all(c["passed"] for c in checks)
    # Unhooked arms (plain & prompt-coached) get no defect feedback: done once the output is saved.
    shown = [c for c in checks if c["name"] in _PLAIN_SHOWN] if arm in ("matplotlib-plain", "matplotlib-coached") else checks
    done = all(c["passed"] for c in shown)
    if arm in ("matplotlib", "matplotlib-plain", "matplotlib-coached", "matplotlib-hook", "custom"):
        reply_summary = (
            {"deliver": {"terminal": True}}
            if surface == "terminal"
            else {"deliver": {"markdown": "![figure](figure.png)"}}
        )
    else:
        reply_summary = calls[-1] if calls else {}
    t_deliv_mono = time.perf_counter()
    delivery = check_reply(reply, reply_summary, work)
    delivery_check_s = time.perf_counter() - t_deliv_mono
    if (work / "figure.png").exists():
        shutil.copy(work / "figure.png", work / ".bench" / f"attempt{n}.png")
    if (work / "figure.svg").exists():
        shutil.copy(work / "figure.svg", work / ".bench" / f"attempt{n}.svg")
    valid_checks = [r for r in check_reports if "report" in r]
    finished_ts = time.time()
    prev_t = float(state["attempts"][-1]["finished"]) if state["attempts"] else float(state["started"])
    think_s = max(0.0, t0 - prev_t)
    cap_timing = meta.get("timing") if isinstance(meta.get("timing"), dict) else {}
    attempt = {
        "n": n,
        "submitted": t0,
        "submitted_iso": _iso_utc(t0),
        "finished": finished_ts,
        "finished_iso": _iso_utc(finished_ts),
        "think_s": round(think_s, 3),
        "render_s": round(render_s, 3),
        "script_exec_s": cap_timing.get("script_exec_s"),
        "audit_s": cap_timing.get("audit_s"),
        "mint_check_s": cap_timing.get("mint_check_s"),
        "capture_total_s": cap_timing.get("capture_total_s"),
        "checks_s": round(checks_s, 4),
        "delivery_check_s": round(delivery_check_s, 4),
        "submit_total_s": round(max(0.0, finished_ts - t0), 3),
        "elapsed_s": round(max(0.0, finished_ts - float(state["started"])), 3),
        "passed": passed,
        "done": done,
        "checks": checks,
        "delivery": delivery,
        "audit": audit,
        "audit_errors": [x["error"] for x in meta.get("audits", []) if "error" in x],
    }
    if valid_checks:
        attempt["mint_check"] = valid_checks[-1]["report"]
    state["produced"] = [
        f"{f.relative_to(work)}:{f.stat().st_mtime_ns}"
        for f in work.rglob("*")
        if f.suffix.lower() in _IMAGE_SUFFIXES and f.relative_to(work).parts[0] not in ("data", ".bench")
    ]
    state["attempts"].append(attempt)
    _save_state(run, a.task, state)
    (work / ".bench" / "timing.json").write_text(
        json.dumps(task_timing_from_state(work, state), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if out.strip():
        print("--- your script's stdout (last 20 lines) ---")
        print("\n".join(out.strip().splitlines()[-20:]))
    if calls:
        s = calls[-1]
        print("--- mintfig summary ---")
        print(json.dumps({k: s.get(k) for k in ("ok", "issues", "display")}, indent=1,
                         ensure_ascii=False))
        deliver = s.get("deliver") or {}
        for key in ("markdown", "caption"):
            if deliver.get(key):
                print(f"deliver.{key}: {deliver[key]}")
        for p in s.get("panels", []):
            print(f"panel {p.get('key')} ({p.get('kind')}): {p.get('title')}")
            for f in p.get("facts", []):
                print(f"   - {f}")
    if arm == "matplotlib-hook" and valid_checks:
        print("--- mint.check report ---")
        print(valid_checks[-1]["formatted"])
    print(f"--- checks (attempt {n} of {MAX_ATTEMPTS}) ---")
    for c in shown:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}" + (f": {c['detail']}" if c["detail"] else ""))
    print("--- delivery (reported beside the checks; does not decide the pass) ---")
    mark = {"pass": "PASS", "fail": "FAIL"}.get(delivery["status"], "----")
    print(f"[{mark}] {delivery['name']}: " + (delivery["detail"] or delivery["status"]))
    elapsed = attempt["finished"] - state["started"]
    if arm in ("matplotlib-plain", "matplotlib-coached") and done:
        print(f"\nSubmitted in {elapsed:.0f} s from start. Task complete; stop here.")
    elif passed:
        print(f"\nPASSED in {elapsed:.0f} s from start. Task complete; stop here.")
    elif n < MAX_ATTEMPTS:
        print(f"\nNot passed. {MAX_ATTEMPTS - n} submission(s) left.")
    else:
        print("\nNot passed and no submissions left. Task over.")


def cmd_grade(a: argparse.Namespace) -> None:
    run = Path(a.run).resolve()
    rows = []
    for work in sorted(p for p in run.iterdir() if (p / ".bench" / "state.json").exists()):
        state = json.loads((work / ".bench" / "state.json").read_text())
        att = state["attempts"]
        last = att[-1] if att else None
        passed = bool(last and last["passed"])
        t_pass = (last["finished"] - state["started"]) if passed else None
        t_last = (last["finished"] - state["started"]) if last else None
        takeaway, correct = "", None
        summ = work / ".bench" / f"attempt{last['n']}_summary.json" if last else None
        if summ and summ.exists():
            calls = json.loads(summ.read_text())
            if calls:
                takeaway = calls[-1].get("takeaway", "")
        key = _task_rubric(state["task"])
        has_key = bool(key.get("accept"))
        if has_key and takeaway:
            correct, _found = answer_matches(takeaway, key)
        failed = [c["name"] for c in (last["checks"] if last else []) if not c["passed"]]
        arm = state.get("arm", "mintfig")
        neutral_rows = {}
        for label, att_i in (("first", att[0] if att else None), ("final", last)):
            neutral_rows[label] = _neutral_row(work, state["task"], att_i, key if has_key else None)
        if arm in ("matplotlib", "matplotlib-plain", "matplotlib-coached", "matplotlib-hook", "custom"):
            heads = (neutral_rows["final"] or {}).get("headlines") or []
            takeaway = heads[0] if heads else ""
            correct = (neutral_rows["final"] or {}).get("headline_correct")
        local_n = len(state.get("local_renders", [])) + len(_local_images(work, state))
        delivery = (last or {}).get("delivery") or check_reply(None, {})  # runs before --reply
        timing = task_timing_from_state(work, state)
        rows.append({"task": state["task"], "split": key.get("split", "dev"), "track": key.get("track", "science_uncertainty"),
                     "arm": arm, "passed": passed, "attempts": len(att),
                     "neutral": neutral_rows,
                     "local_renders": local_n,
                     "delivery": delivery["status"], "delivery_detail": delivery["detail"],
                     "seconds_to_pass": round(t_pass, 1) if t_pass is not None else None,
                     "seconds_total": round(t_last, 1) if t_last is not None else None,
                     "time_to_first_submit_s": timing.get("time_to_first_submit_s"),
                     "total_think_s": timing.get("total_think_s"),
                     "total_render_s": timing.get("total_render_s"),
                     "render_s": [x["render_s"] for x in att], "timing": timing, "failed_checks": failed,
                     "answer_correct": correct, "answer_expected": key.get("what") or None,
                     "takeaway": takeaway})

    def _timing_agg(rs: list[dict]) -> dict:
        t_pass_vals = [r["timing"]["seconds_to_pass"] for r in rs if r["timing"].get("seconds_to_pass") is not None]
        t_tot_vals = [r["timing"]["seconds_total"] for r in rs if r["timing"].get("seconds_total") is not None]
        t_first_vals = [r["timing"]["time_to_first_submit_s"] for r in rs if r["timing"].get("time_to_first_submit_s") is not None]
        t_think_vals = [r["timing"]["total_think_s"] for r in rs if r["timing"].get("total_think_s") is not None]
        t_rend_vals = [r["timing"]["total_render_s"] for r in rs if r["timing"].get("total_render_s") is not None]
        t_exec_vals = [r["timing"]["total_script_exec_s"] for r in rs if r["timing"].get("total_script_exec_s")]
        t_aud_vals = [r["timing"]["total_audit_s"] for r in rs if r["timing"].get("total_audit_s")]
        t_wall_vals = [
            r["timing"]["sweep"]["wall_s"]
            for r in rs
            if isinstance(r["timing"].get("sweep"), dict) and isinstance(r["timing"]["sweep"].get("wall_s"), (int, float))
        ]
        t_cli_vals = [
            r["timing"]["agent_cli"]["cli_duration_s"]
            for r in rs
            if isinstance(r["timing"].get("agent_cli"), dict) and isinstance(r["timing"]["agent_cli"].get("cli_duration_s"), (int, float))
        ]
        t_api_vals = [
            r["timing"]["agent_cli"]["cli_api_duration_s"]
            for r in rs
            if isinstance(r["timing"].get("agent_cli"), dict) and isinstance(r["timing"]["agent_cli"].get("cli_api_duration_s"), (int, float))
        ]
        t_ttft_vals = [
            r["timing"]["agent_cli"]["ttft_s"]
            for r in rs
            if isinstance(r["timing"].get("agent_cli"), dict) and isinstance(r["timing"]["agent_cli"].get("ttft_s"), (int, float))
        ]
        out_t: dict[str, object] = {
            "seconds_to_pass": summarize_timings(t_pass_vals),
            "seconds_total": summarize_timings(t_tot_vals),
            "time_to_first_submit_s": summarize_timings(t_first_vals),
            "total_think_s": summarize_timings(t_think_vals),
            "total_render_s": summarize_timings(t_rend_vals, decimals=3),
        }
        if t_exec_vals:
            out_t["total_script_exec_s"] = summarize_timings(t_exec_vals, decimals=3)
        if t_aud_vals:
            out_t["total_audit_s"] = summarize_timings(t_aud_vals, decimals=3)
        if t_wall_vals:
            out_t["sweep_wall_s"] = summarize_timings(t_wall_vals)
        if t_cli_vals:
            out_t["cli_duration_s"] = summarize_timings(t_cli_vals)
        if t_api_vals:
            out_t["cli_api_duration_s"] = summarize_timings(t_api_vals)
        if t_ttft_vals:
            out_t["ttft_s"] = summarize_timings(t_ttft_vals, decimals=3)
        return out_t

    def _split(rs: list[dict]) -> dict:
        ts = [r["seconds_to_pass"] for r in rs if r["seconds_to_pass"] is not None]
        ts_all = [r["seconds_total"] for r in rs if r["seconds_total"] is not None]
        return {"tasks": len(rs), "passed": sum(r["passed"] for r in rs),
                "passed_first_try": sum(1 for r in rs if r["passed"] and r["attempts"] == 1),
                "answers_correct": sum(1 for r in rs if r["answer_correct"]),
                "replies_deliver": sum(1 for r in rs if r["delivery"] == "pass"),
                "median_seconds_to_pass": round(statistics.median(ts), 1) if ts else None,
                "median_seconds_total": round(statistics.median(ts_all), 1) if ts_all else None,
                "mean_seconds_to_pass": round(sum(ts) / len(ts), 1) if ts else None,
                "p90_seconds_to_pass": round(_percentile(sorted(ts), 90.0), 1) if ts else None}

    core = [r for r in rows if not r["task"].startswith("h")]
    held = [r for r in rows if r["task"].startswith("h")]
    by_split = {sp: _split([r for r in rows if r["split"] == sp]) for sp in ("dev", "public-test", "heldout")
                if any(r["split"] == sp for r in rows)}
    by_track = {tr: _split([r for r in rows if r["track"] == tr]) for tr in sorted({r["track"] for r in rows})}
    times = [r["seconds_to_pass"] for r in rows if r["seconds_to_pass"] is not None]
    times_total = [r["seconds_total"] for r in rows if r["seconds_total"] is not None]
    first_try = sum(1 for r in rows if r["passed"] and r["attempts"] == 1)
    arms = sorted({r["arm"] for r in rows})
    timing_summary = _timing_agg(rows)
    summary = {
        "run": str(run), "arm": arms[0] if len(arms) == 1 else arms, "tasks": len(rows),
        "neutral": {"first": _neutral_totals(rows, "first"), "final": _neutral_totals(rows, "final")}, "passed": sum(r["passed"] for r in rows),
        "passed_first_try": first_try,
        "local_renders": sum(r["local_renders"] for r in rows),
        "answers_correct": sum(1 for r in rows if r["answer_correct"]),
        "replies_provided": sum(1 for r in rows if r["delivery"] != "not provided"),
        "replies_deliver": sum(1 for r in rows if r["delivery"] == "pass"),
        "median_seconds_to_pass": round(statistics.median(times), 1) if times else None,
        "mean_seconds_to_pass": round(sum(times) / len(times), 1) if times else None,
        "p90_seconds_to_pass": round(_percentile(sorted(times), 90.0), 1) if times else None,
        "total_seconds_to_pass": round(sum(times), 1) if times else None,
        "median_seconds_total": round(statistics.median(times_total), 1) if times_total else None,
        "total_seconds_all": round(sum(times_total), 1) if times_total else None,
        "timing_summary": timing_summary,
        "core": _split(core),
        "heldout": _split(held) if held else None,
        "by_split": by_split,
        "by_track": by_track,
        "tasks_detail": rows,
    }
    (run / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    t_rend_med = (timing_summary.get("total_render_s") or {}).get("median")
    t_first_med = (timing_summary.get("time_to_first_submit_s") or {}).get("median")
    lines = [
        f"# figure-bench results: {run.name} ({summary['arm']} arm)", "",
        (f"- Passed: **{summary['passed']} / {summary['tasks']}** "
         f"({first_try} on the first submission); renders outside submit: {summary['local_renders']}"),
        f"- Takeaway number matches the answer key: {summary['answers_correct']} / {summary['tasks']}",
        (f"- Reply delivers the figure (<= {REPLY_MAX_WORDS} words of prose): "
         f"{summary['replies_deliver']} / {summary['replies_provided']} replies "
         f"({summary['tasks'] - summary['replies_provided']} not provided)"),
        (f"- Time to pass: median {summary['median_seconds_to_pass']} s, "
         f"mean {summary['mean_seconds_to_pass']} s, p90 {summary['p90_seconds_to_pass']} s, "
         f"total {summary['total_seconds_to_pass']} s "
         f"(first submit median {t_first_med} s, render median {t_rend_med} s)"),
        *([f"- Core tasks: {summary['core']}", f"- Held-out tasks: {summary['heldout']}"]
          if held else []),
        f"- Neutral audit, first submission: {summary['neutral']['first']}",
        f"- Neutral audit, final submission: {summary['neutral']['final']}", "",
        "| Task | Pass | Attempts | Local renders | Time to pass (s) | Total (s) | Render (s) | Answer | Delivery | Failed checks | Takeaway |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- | :--- |",
    ]
    for r in rows:
        ans = "—" if r["answer_correct"] is None else ("yes" if r["answer_correct"] else "no")
        lines.append(
            f"| {r['task']} | {'yes' if r['passed'] else 'no'} | {r['attempts']} | {r['local_renders']} | "
            f"{r['seconds_to_pass'] if r['seconds_to_pass'] is not None else '—'} | "
            f"{r['seconds_total'] if r['seconds_total'] is not None else '—'} | "
            f"{r['total_render_s'] if r['total_render_s'] is not None else '—'} | {ans} | "
            f"{r['delivery']} | "
            f"{', '.join(r['failed_checks']) or '—'} | {r['takeaway'].replace('|', '/')} |"
        )
    (run / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_recheck(a: argparse.Namespace) -> None:
    """Re-run today's checks on each task's last submitted figure (no re-execution)."""
    run = Path(a.run).resolve()
    for work in sorted(p for p in run.iterdir() if (p / ".bench" / "state.json").exists()):
        state = json.loads((work / ".bench" / "state.json").read_text())
        if not state["attempts"] or state.get("arm", "mintfig") != "mintfig":
            continue
        n = state["attempts"][-1]["n"]
        calls = json.loads((work / ".bench" / f"attempt{n}_summary.json").read_text())
        png = work / ".bench" / f"attempt{n}.png"
        tmp = work / ".bench" / "recheck"
        tmp.mkdir(exist_ok=True)
        if png.exists():
            shutil.copy(png, tmp / "figure.png")
        failed = [c for c in run_checks(tmp, calls, 0, "") if not c["passed"]]
        print(f"{state['task']:18s} " + ("all checks pass" if not failed else
              "; ".join(f"{c['name']}: {c['detail']}" for c in failed)))


def _neutral_row(work: Path, task: str, attempt: dict | None, key: dict | None) -> dict | None:
    """Arm-neutral measures of one submission: defects, claim accuracy, named uncertainty."""
    import neutral

    if attempt is None:
        return None
    audit = attempt.get("audit")
    checks = {c["name"]: c["passed"] for c in neutral.neutral_checks(audit)}
    heads = (audit or {}).get("headlines") or []
    head_text = " ".join(heads)
    reply_file = work / ".bench" / f"attempt{attempt['n']}_reply.md"
    reply = reply_file.read_text(encoding="utf-8") if reply_file.exists() else None
    unc_req = bool(key.get("uncertainty_required")) if key else (task in UNCERTAINTY_TASKS)
    row = {
        "saved": audit is not None,
        "clean": audit is not None and all(checks.values()),
        **{name: (passed if audit is not None else None) for name, passed in checks.items()},
        "min_text_px": (audit or {}).get("min_text_px"),
        "small_text_count": (audit or {}).get("small_text_count"),
        "headlines": heads,
        "headline_has_number": bool(re.search(r"\d", head_text)) if audit else None,
        "headline_correct": answer_matches(head_text, key)[0] if (key and head_text) else (False if audit else None),
        "reply_correct": answer_matches(reply_prose(reply), key)[0] if (key and reply) else None,
        "uncertainty_named": (audit or {}).get("uncertainty_named") if unc_req else None,
        "legends": (audit or {}).get("legends"),
        "panels": (audit or {}).get("panels"),
        "banned_colormaps": (audit or {}).get("banned_colormaps"),
    }
    return row


_NEUTRAL_RATES = ("saved", "clean", "text_legible", "no_text_overlap", "no_text_struck_by_lines",
                  "text_well_formed", "no_text_clipped", "headline_has_number", "headline_correct",
                  "reply_correct", "uncertainty_named")


def _neutral_totals(rows: list[dict], which: str) -> dict:
    """Counts of each neutral measure over the tasks where it applies, as "k/n"."""
    out: dict = {}
    entries = [r["neutral"][which] for r in rows if r.get("neutral", {}).get(which)]
    for name in _NEUTRAL_RATES:
        vals = [e[name] for e in entries if e.get(name) is not None]
        out[name] = f"{sum(bool(v) for v in vals)}/{len(vals)}"
    px = [e["min_text_px"] for e in entries if isinstance(e.get("min_text_px"), (int, float))]
    out["median_min_text_px"] = round(statistics.median(px), 1) if px else None
    out["with_legend"] = sum(1 for e in entries if (e.get("legends") or 0) > 0)
    return out


def cmd_compare(a: argparse.Namespace) -> None:
    """Side-by-side table of graded runs (one column per run), from each results.json."""
    labels = {
        "passed": "Passed the arm's gate", "passed_first_try": "Passed on the first submission",
        "median_seconds_to_pass": "Median seconds to pass",
        "answers_correct": "Takeaway/headline number matches the answer key (final)",
        "replies_deliver": "Reply delivers the figure",
        "saved": "Figure saved", "clean": "No layout or text defect (all five below)",
        "text_legible": "Smallest text >= 11 px at display width", "no_text_overlap": "No overlapping text",
        "no_text_struck_by_lines": "No text crossed by a line", "text_well_formed": "No malformed text",
        "no_text_clipped": "No text past the canvas edge",
        "headline_has_number": "Headline states a number",
        "headline_correct": "Headline number matches the answer key",
        "reply_correct": "Reply prose number matches the answer key",
        "uncertainty_named": "Uncertainty named (tasks with seeds, replicates or sampling)",
        "median_min_text_px": "Median smallest text (px)", "with_legend": "Figures with a legend",
    }
    results = []
    for run in a.runs:
        path = Path(run).resolve() / "results.json"
        if not path.exists():
            sys.exit(f"{path} not found; run `bench.py grade --run {run}` first")
        results.append(json.loads(path.read_text()))
    heads = [f"{Path(r['run']).name} ({r['arm']})" for r in results]
    lines = ["# figure-bench: arms compared", "",
             "Neutral rows are measured the same way in every arm, on the Figure as saved (`neutral.py`).", ""]
    for which in ("first", "final"):
        lines += [f"## {'First' if which == 'first' else 'Final'} submission", "",
                  "| Measure | " + " | ".join(heads) + " |", "| :--- |" + " ---: |" * len(heads)]
        for key in ("saved", "clean", "text_legible", "no_text_overlap", "no_text_struck_by_lines",
                    "text_well_formed", "no_text_clipped", "headline_has_number", "headline_correct",
                    "reply_correct", "uncertainty_named", "median_min_text_px", "with_legend"):
            vals = [str(r["neutral"][which].get(key)) for r in results]
            lines.append(f"| {labels[key]} | " + " | ".join(vals) + " |")
        lines.append("")
    reader_rows = []
    for r in results:
        rp = Path(r["run"]) / "readers.json"
        rows_r = json.loads(rp.read_text()) if rp.exists() else {}
        reader_rows.append(rows_r)
    if any(reader_rows):
        lines += ["## Blind readers (the figure alone, final submission)", "",
                  "| Measure | " + " | ".join(heads) + " |", "| :--- |" + " ---: |" * len(heads)]
        for label, field in (("Reader answers the task's question correctly", "correct"),
                             ("Reader says the answer is not shown", "not_shown")):
            vals = [f"{sum(x[field] for x in rr.values())}/{len(rr)}" if rr else "—" for rr in reader_rows]
            lines.append(f"| {label} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += ["## Gate and time (each arm's own gate)", "",
              "| Measure | " + " | ".join(heads) + " |", "| :--- |" + " ---: |" * len(heads)]
    extra_time_labels = {
        "mean_seconds_to_pass": "Mean seconds to pass",
        "p90_seconds_to_pass": "p90 seconds to pass",
        "total_seconds_to_pass": "Total seconds to pass",
        "median_seconds_total": "Median total seconds (all tasks)",
    }
    for key in ("passed", "passed_first_try", "median_seconds_to_pass", "mean_seconds_to_pass",
                "p90_seconds_to_pass", "total_seconds_to_pass", "median_seconds_total", "replies_deliver"):
        lbl = labels.get(key, extra_time_labels.get(key, key))
        vals = [f"{r[key]}/{r['tasks']}" if key in ("passed", "passed_first_try") else str(r.get(key, "—"))
                for r in results]
        lines.append(f"| {lbl} | " + " | ".join(vals) + " |")
    if any(r.get("timing_summary") for r in results):
        for sub_key, sub_lbl in (
            ("time_to_first_submit_s", "Median seconds to first submit"),
            ("total_think_s", "Median agent think time (s)"),
            ("total_render_s", "Median render + audit time (s)"),
        ):
            vals = [
                str(((r.get("timing_summary") or {}).get(sub_key) or {}).get("median", "—"))
                for r in results
            ]
            lines.append(f"| {sub_lbl} | " + " | ".join(vals) + " |")
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


def _final_png(work: Path, state: dict) -> Path | None:
    att = state.get("attempts") or []
    if not att:
        return None
    png = work / ".bench" / f"attempt{att[-1]['n']}.png"
    return png if png.exists() else None


READER_RULES = """\
You are reading figures that other people were sent in a chat. Each folder below
holds one figure.png and one question.md. For each folder, look at the figure
(open the image) and answer its question from what the figure shows. Look at
the image only: do not inspect the file's bytes or metadata, compute anything
from other sources, or open anything outside this batch folder. If the figure
does not show the answer, say "not shown".

Write answers.json in this batch folder:
{{"<folder id>": {{"answer": "<number with unit, or not shown>",
                  "where": "<where in the figure you read it, a few words>"}}, ...}}

Folders: {ids}
"""


def strip_png_text(src: Path, dst: Path) -> None:
    """Copy a PNG without its text chunks (mintfig embeds the takeaway and alt text there)."""
    import struct


    data = src.read_bytes()
    out, pos = [data[:8]], 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        chunk = data[pos:pos + 12 + length]
        if kind not in (b"tEXt", b"iTXt", b"zTXt"):
            out.append(chunk)
        pos += 12 + length
    dst.write_bytes(b"".join(out))



def _reader_question_for(task: str, rub: dict) -> str | None:
    rqs = rub.get("reader_questions") or []
    for q in rqs:
        if isinstance(q, dict) and q.get("kind") == "primary" and q.get("question"):
            return str(q["question"])
    if rqs and isinstance(rqs[0], dict) and rqs[0].get("question"):
        return str(rqs[0]["question"])
    return READER_QUESTIONS.get(task)


def cmd_readers_prepare(a: argparse.Namespace) -> None:
    """Blind reader batches: each figure downscaled to reading width under a random id; no task twice per batch."""
    import random

    import pixel_audit

    rng = random.Random(a.seed)
    out = Path(a.out).resolve()
    if out.exists():
        sys.exit(f"{out} already exists; use a new --out folder")
    override_w = getattr(a, "display_width", None)
    items = []
    for run in a.runs:
        run = Path(run).resolve()
        for work in sorted(p for p in run.iterdir() if (p / ".bench" / "state.json").exists()):
            state = json.loads((work / ".bench" / "state.json").read_text())
            png = _final_png(work, state)
            rub = _task_rubric(state["task"])
            question = _reader_question_for(state["task"], rub)
            if png is not None and question:
                target_w = int(override_w) if override_w is not None else int(rub.get("display_width_px", CHAT_WIDTH_PX))
                items.append({"run": str(run), "task": state["task"], "arm": state.get("arm", "mintfig"),
                              "png": str(png), "question": question, "display_width_px": target_w,
                              "reader_questions": rub.get("reader_questions", [])})
    rng.shuffle(items)
    batches: list[list[dict]] = []
    for item in items:
        open_batches = [b for b in batches if len(b) < a.per_reader and all(x["task"] != item["task"] for x in b)]
        if open_batches:
            min(open_batches, key=len).append(item)
        else:
            batches.append([item])
    key = {}
    for k, batch in enumerate(batches, 1):
        bdir = out / f"batch_{k:02d}"
        ids = []
        for item in batch:
            fid = f"{rng.randrange(16**6):06x}"
            fdir = bdir / fid
            fdir.mkdir(parents=True)
            shown_w, shown_h = pixel_audit.render_at_display_width(
                Path(item["png"]), fdir / "figure.png", width_px=item["display_width_px"], strip_metadata=True
            )
            (fdir / "question.md").write_text(item["question"] + "\n", encoding="utf-8")
            key[fid] = {
                "run": item["run"],
                "task": item["task"],
                "arm": item["arm"],
                "png": item["png"],
                "batch": bdir.name,
                "display_width_px": item["display_width_px"],
                "shown_px": [shown_w, shown_h],
            }
            ids.append(fid)
        (bdir / "README.md").write_text(READER_RULES.format(ids=", ".join(ids)), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n")
    print(f"{len(items)} figures in {len(batches)} batches under {out} (key.json maps ids; readers must not see it)")


def cmd_readers_score(a: argparse.Namespace) -> None:
    """Score every batch's answers.json against the task rubric/answer key; write <run>/readers.json per run."""
    out = Path(a.set).resolve()
    key = json.loads((out / "key.json").read_text())
    per_run: dict[str, dict] = {}
    missing = 0
    for fid, item in key.items():
        path = out / item["batch"] / "answers.json"
        got = json.loads(path.read_text()).get(fid) if path.exists() else None
        if got is None:
            missing += 1
            continue
        text = str(got.get("answer", "")) if isinstance(got, dict) else str(got)
        not_shown = "not shown" in text.lower()
        rub = _task_rubric(item["task"])
        correct = (not not_shown) and answer_matches(text, rub)[0]
        elapsed_ms = None
        if isinstance(got, dict):
            raw_ms = got.get("elapsed_ms", got.get("reading_time_ms"))
            if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool):
                elapsed_ms = round(float(raw_ms), 1)
        per_run.setdefault(item["run"], {})[item["task"]] = {
            "answer": text, "where": got.get("where") if isinstance(got, dict) else None,
            "correct": bool(correct), "not_shown": not_shown, "arm": item["arm"],
            **({"elapsed_ms": elapsed_ms} if elapsed_ms is not None else {})}
    for run, rows in per_run.items():
        (Path(run) / "readers.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
        n = len(rows)
        ok = sum(r["correct"] for r in rows.values())
        ns = sum(r["not_shown"] for r in rows.values())
        rt = [r["elapsed_ms"] / 1000.0 for r in rows.values() if isinstance(r.get("elapsed_ms"), (int, float))]
        rt_str = f", median reading time {statistics.median(rt):.1f}s" if rt else ""
        print(f"{Path(run).name}: reader correct {ok}/{n}, not shown {ns}/{n}{rt_str}")
    if missing:
        print(f"{missing} figure(s) have no answer yet")


def cmd_grade_dir(a: argparse.Namespace) -> None:
    """Library-agnostic Bring-Your-Own-Output grader for ``<outputs_dir>/<task_id>/{figure.png, reply.md, figure.svg?}``."""
    import rubric

    outputs_dir = Path(a.outputs_dir).resolve()
    if not outputs_dir.is_dir():
        sys.exit(f"outputs directory not found: {outputs_dir}")
    base_dir = Path(a.base_dir).resolve() if getattr(a, "base_dir", None) else HERE

    discovered = rubric.discover_task_dirs(base_dir, split=a.split, track=a.track)
    task_map = {t.name: t for t in discovered}

    per_task: dict[str, dict] = {}
    timings: list[float] = []
    grade_timings: list[float] = []
    render_timings: list[float] = []
    present_dirs = sorted(p for p in outputs_dir.iterdir() if p.is_dir() and p.name in task_map)
    t_grade_all0 = time.perf_counter()
    for out_task_dir in present_dirs:
        t_task0 = time.perf_counter()
        task_id = out_task_dir.name
        rub = rubric.load_rubric(task_map[task_id])
        png = out_task_dir / "figure.png"
        svg = out_task_dir / "figure.svg"
        reply_file = out_task_dir / "reply.md"
        audit_file = out_task_dir / "neutral_audit.json"
        timing_file = out_task_dir / "timing.json"

        reply_text = reply_file.read_text(encoding="utf-8") if reply_file.is_file() else None
        neutral_audit = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.is_file() else None
        res = rubric.score_submission(
            rub,
            png_path=png if png.is_file() else None,
            reply_text=reply_text,
            svg_path=svg if svg.is_file() else None,
            neutral_audit=neutral_audit,
        )
        grade_s = round(time.perf_counter() - t_task0, 4)
        res["grade_s"] = grade_s
        grade_timings.append(grade_s)
        if timing_file.is_file():
            tdata = json.loads(timing_file.read_text(encoding="utf-8"))
            sec = tdata.get("seconds", tdata.get("seconds_total", tdata.get("seconds_to_pass")))
            if isinstance(sec, (int, float)) and not isinstance(sec, bool):
                res["seconds"] = round(float(sec), 2)
                timings.append(float(sec))
            rsec = tdata.get("total_render_s", tdata.get("render_s"))
            if isinstance(rsec, (int, float)) and not isinstance(rsec, bool):
                render_timings.append(float(rsec))
            res["timing"] = tdata
        per_task[task_id] = res
    grade_wall_s = round(time.perf_counter() - t_grade_all0, 3)

    task_count = len(per_task)
    missing_tasks = [tid for tid in sorted(task_map) if tid not in per_task]

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    rows = list(per_task.values())
    scores = {
        "composite": _avg([r["composite"] for r in rows]),
        "visual_quality": _avg([r["visual_quality"]["score"] for r in rows]),
        "claim_accuracy": _avg([r["claim_accuracy"]["score"] for r in rows]),
        "uncertainty_calibration": _avg([r["uncertainty_calibration"]["score"] for r in rows]),
        "delivery_rate": round(100.0 * sum(1 for r in rows if r["delivery"]["passed"]) / task_count, 1)
        if task_count
        else 0.0,
        "pass_rate": round(100.0 * sum(1 for r in rows if r["passed"]) / task_count, 1) if task_count else 0.0,
        "median_seconds": round(statistics.median(timings), 1) if timings else None,
    }
    timing_summary = {
        "seconds": summarize_timings(timings),
        "render_s": summarize_timings(render_timings, decimals=3),
        "grade_s": summarize_timings(grade_timings, decimals=4),
        "grade_wall_s": grade_wall_s,
    }

    by_track: dict[str, dict] = {}
    for track_name in sorted({r["track"] for r in rows}):
        tr_rows = [r for r in rows if r["track"] == track_name]
        by_track[track_name] = {
            "tasks": len(tr_rows),
            "composite": _avg([r["composite"] for r in tr_rows]),
            "passed": sum(1 for r in tr_rows if r["passed"]),
        }

    report: dict = {
        "schema_version": rubric.SCHEMA_VERSION,
        "bench_version": BENCH_VERSION,
        "outputs_dir": str(outputs_dir),
        "split": a.split or "all",
        "track": a.track or "all",
        "task_count": task_count,
        "expected_task_count": len(task_map),
        "missing_tasks": missing_tasks,
        "scores": scores,
        "timing_summary": timing_summary,
        "by_track": by_track,
        "per_task": per_task,
    }

    if a.meta:
        meta_path = Path(a.meta).resolve()
        if not meta_path.is_file():
            sys.exit(f"metadata file not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for k, v in meta.items():
            if k not in ("scores", "per_task", "task_count", "bench_version"):
                report[k] = v

    if a.out:
        out_path = Path(a.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        f"# figure-bench v{BENCH_VERSION} grade-dir report: {outputs_dir.name}",
        "",
        f"- Graded tasks: **{task_count}**"
        + (f" (split: `{a.split}`)" if a.split else "")
        + (f" (track: `{a.track}`)" if a.track else ""),
        f"- Composite score: **{scores['composite']} / 100** (pass rate: {scores['pass_rate']}%)",
        (
            f"- Visual quality: **{scores['visual_quality']}** | Claim accuracy: **{scores['claim_accuracy']}** | "
            f"Uncertainty calibration: **{scores['uncertainty_calibration']}** | Delivery rate: **{scores['delivery_rate']}%**"
        ),
        "",
        "| Task | Track | Composite | Visual | Claim | Uncertainty | Delivery | Pass |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for tid, r in per_task.items():
        md_lines.append(
            f"| {tid} | {r['track']} | {r['composite']} | {r['visual_quality']['score']} | "
            f"{r['claim_accuracy']['score']} | {r['uncertainty_calibration']['score']} | "
            f"{r['delivery']['score']} | {'yes' if r['passed'] else 'no'} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    if a.markdown:
        md_path = Path(a.markdown).resolve()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")
    print(md_text)


def cmd_export_submission(a: argparse.Namespace) -> None:
    """Export a completed figure-bench run folder as a verified v0.1 leaderboard JSON."""
    import datetime

    import rubric

    lb_dir = HERE / "leaderboard"
    if str(lb_dir) not in sys.path:
        sys.path.insert(0, str(lb_dir))
    import verify_submission

    run = Path(a.run).resolve()
    if not run.is_dir():
        sys.exit(f"run directory not found: {run}")

    readers_path = run / "readers.json"
    readers_map = json.loads(readers_path.read_text(encoding="utf-8")) if readers_path.is_file() else {}

    artifacts_out: Path | None = Path(a.artifacts_dir).resolve() if a.artifacts_dir else None
    if artifacts_out is not None:
        artifacts_out.mkdir(parents=True, exist_ok=True)

    per_task: list[dict] = []
    first_clean_hits = 0
    first_clean_total = 0
    arm_seen = "mintfig"

    for work in sorted(p for p in run.iterdir() if (p / ".bench" / "state.json").is_file()):
        state = json.loads((work / ".bench" / "state.json").read_text(encoding="utf-8"))
        task_id = state["task"]
        arm_seen = state.get("arm", "mintfig")
        rub = _task_rubric(task_id)
        if a.split and a.split != "all" and rub.get("split") != a.split:
            continue

        atts = state.get("attempts") or []
        first = atts[0] if atts else None
        last = atts[-1] if atts else None

        if first is not None and first.get("audit") is not None:
            import neutral

            if all(c["passed"] for c in neutral.neutral_checks(first["audit"])):
                first_clean_hits += 1
        first_clean_total += 1

        png = (work / ".bench" / f"attempt{last['n']}.png") if last else None
        if png is not None and not png.is_file():
            png = None
        svg = (work / ".bench" / f"attempt{last['n']}.svg") if last else None
        if svg is not None and not svg.is_file():
            svg = None
        reply_file = (work / ".bench" / f"attempt{last['n']}_reply.md") if last else None
        reply_text = reply_file.read_text(encoding="utf-8") if reply_file and reply_file.is_file() else None
        neutral_audit = (last or {}).get("audit")

        scored = rubric.score_submission(
            rub,
            png_path=png,
            reply_text=reply_text,
            svg_path=svg,
            neutral_audit=neutral_audit,
        )

        # Extract takeaway/headline
        takeaway = ""
        if last is not None:
            summ = work / ".bench" / f"attempt{last['n']}_summary.json"
            if summ.is_file():
                calls = json.loads(summ.read_text(encoding="utf-8"))
                if calls:
                    takeaway = str(calls[-1].get("takeaway") or "")
        if not takeaway and neutral_audit and neutral_audit.get("headlines"):
            takeaway = str(neutral_audit["headlines"][0])

        failed_checks: list[str] = []
        failed_checks.extend(scored["visual_quality"].get("issues") or [])
        if not scored["claim_accuracy"]["passed"]:
            failed_checks.append("claim_accuracy_mismatch")
        failed_checks.extend(scored["uncertainty_calibration"].get("issues") or [])
        if not scored["delivery"]["passed"]:
            failed_checks.append("delivery_failed")

        # Keep uncertainty_calibration null on tasks where neither uncertainty nor trap applies
        uc_applicable = bool(
            rub.get("uncertainty_required")
            or rub.get("no_effect_trap")
            or rub.get("forbidden_overclaim_phrases")
            or rub.get("required_disclosures")
        )
        uc_score = scored["uncertainty_calibration"]["score"] if uc_applicable else None

        reader_entry = readers_map.get(task_id)
        reader_score = (100.0 if reader_entry.get("correct") else 0.0) if isinstance(reader_entry, dict) else None

        # Recompute composite cleanly with applicable weights (matching rubric.py)
        vq_s = float(scored["visual_quality"]["score"])
        ca_s = float(scored["claim_accuracy"]["score"])
        dl_s = float(scored["delivery"]["score"])
        uc_for_comp = float(uc_score) if uc_score is not None else 100.0
        composite = round(0.35 * vq_s + 0.30 * ca_s + 0.20 * uc_for_comp + 0.15 * dl_s, 1)

        elapsed = round(last["finished"] - state["started"], 1) if last else None
        task_timing = task_timing_from_state(work, state)
        fig_rel = None
        if artifacts_out is not None and png is not None:
            dst = artifacts_out / f"{task_id}.png"
            shutil.copy(png, dst)
            fig_rel = dst.name

        display_px = int(rub.get("display_width_px", CHAT_WIDTH_PX))
        per_task.append({
            "task_id": task_id,
            "track": rub["track"],
            "split": rub["split"],
            "passed": bool(scored["passed"]),
            "visual_quality": vq_s,
            "claim_accuracy": ca_s,
            "uncertainty_calibration": uc_score,
            "reader_score": reader_score,
            "delivery": dl_s,
            "composite": composite,
            "seconds": elapsed,
            "attempts": max(1, len(atts)),
            "failed_checks": failed_checks,
            "takeaway": takeaway,
            "figure_path": fig_rel,
            "display_width_px": max(100, display_px),
            "timing": task_timing,
        })

    if not per_task:
        sys.exit(f"no completed tasks found in {run} for split={a.split!r}")

    agg = verify_submission.compute_aggregates(per_task)
    scores = {
        "composite": agg["composite"] or 0.0,
        "visual_quality": agg["visual_quality"] or 0.0,
        "claim_accuracy": agg["claim_accuracy"] or 0.0,
        "uncertainty_calibration": agg["uncertainty_calibration"],
        "reader_score": agg["reader_score"],
        "delivery_rate": agg["delivery_rate"] or 0.0,
        "median_seconds": agg["median_seconds"],
    }

    commit = a.commit
    if not commit:
        proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True, check=False)
        commit = proc.stdout.strip() or "unknown"

    first_clean_rate = round(100.0 * first_clean_hits / first_clean_total, 1) if first_clean_total else None
    default_skill = {
        "mintfig": "mintfig SKILL.md + mint.explain",
        "matplotlib-plain": "plain Matplotlib (display width & surface, no coaching, no hook)",
        "matplotlib-coached": "Prompt-Coached Matplotlib, No Mintfig (concise rubric prompt, no hook)",
        "matplotlib-hook": "plain Matplotlib + mint.check feedback hook",
        "matplotlib": "plain Matplotlib (told display width & layout rules)",
        "custom": f"custom ({a.library or 'plotting library'})",
    }.get(arm_seen, arm_seen)

    out_path = Path(a.out).resolve()
    artifacts_rel = None
    if artifacts_out is not None:
        try:
            artifacts_rel = str(artifacts_out.relative_to(HERE.parents[1]))
        except ValueError:
            artifacts_rel = str(artifacts_out)

    exp_timing_summary = {
        "seconds": summarize_timings([r["seconds"] for r in per_task if isinstance(r.get("seconds"), (int, float))]),
        "time_to_first_submit_s": summarize_timings(
            [r["timing"]["time_to_first_submit_s"] for r in per_task if isinstance((r.get("timing") or {}).get("time_to_first_submit_s"), (int, float))]
        ),
        "total_think_s": summarize_timings(
            [r["timing"]["total_think_s"] for r in per_task if isinstance((r.get("timing") or {}).get("total_think_s"), (int, float))]
        ),
        "total_render_s": summarize_timings(
            [r["timing"]["total_render_s"] for r in per_task if isinstance((r.get("timing") or {}).get("total_render_s"), (int, float))],
            decimals=3,
        ),
    }

    submission = {
        "schema_version": rubric.SCHEMA_VERSION,
        "submission_id": a.submission_id,
        "date": a.date or datetime.date.today().isoformat(),
        "team": a.team,
        "model": a.model,
        "library": a.library or ("mintfig" if arm_seen == "mintfig" else "matplotlib"),
        "skill_or_prompt": a.skill or default_skill,
        "hook_enabled": bool(arm_seen in ("mintfig", "matplotlib-hook", "matplotlib")),
        "split": a.split or "all",
        "work_in_progress": bool(a.work_in_progress),
        "task_count": len(per_task),
        "scores": scores,
        "per_task": per_task,
        "provenance": {
            "commit": commit,
            "bench_version": BENCH_VERSION,
            "reproduce_command": a.reproduce_command or f"python evals/figure_bench/run_sweep.py --arm {arm_seen} --split {a.split or 'all'}",
            "first_submission_clean_rate": first_clean_rate,
            "timing_summary": exp_timing_summary,
            **({"notes": a.notes} if a.notes else {}),
        },
        "artifacts_dir": artifacts_rel,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(submission, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    errs = verify_submission.verify_submission_file(out_path)
    if errs:
        sys.exit("Exported submission failed verification:\n  - " + "\n  - ".join(errs))
    print(f"Exported verified submission ({len(per_task)} tasks, composite={scores['composite']}) -> {out_path}")


def cmd_validate_tasks(a: argparse.Namespace) -> None:
    """Validate every task folder across splits; exit 0 on pass, 1 on any error."""
    import rubric

    base_dir = Path(a.base_dir).resolve() if getattr(a, "base_dir", None) else HERE
    splits = [a.split] if a.split else list(rubric.VALID_SPLITS)
    total = 0
    failed = 0
    for sp in splits:
        root = base_dir / rubric.SPLIT_DIRS[sp]
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            total += 1
            errs = rubric.validate_task_dir(child)
            if errs:
                failed += 1
                print(f"[FAIL] {sp}/{child.name}: {'; '.join(errs)}")
            else:
                print(f"[OK]   {sp}/{child.name}")
    print(f"\nValidated {total} task(s): {total - failed} passed, {failed} failed.")
    if failed:
        sys.exit(1)


def cmd_new_task(a: argparse.Namespace) -> None:
    """Scaffold a clean v0.1 task folder (context.md, data/, rubric.json) for contributors."""
    import rubric

    task_id = a.id.strip()
    if not re.match(r"^[a-z0-9][a-z0-9_-]*$", task_id):
        sys.exit(f"invalid task id {task_id!r}: use lowercase letters, digits, underscores, or hyphens")
    base_dir = Path(a.base_dir).resolve() if getattr(a, "base_dir", None) else HERE
    split_dir = base_dir / rubric.SPLIT_DIRS[a.split]
    tdir = split_dir / task_id
    if tdir.exists():
        sys.exit(f"task folder already exists: {tdir}")

    surface = a.surface
    display_w = rubric.SURFACE_DEFAULT_WIDTH.get(surface, CHAT_WIDTH_PX)
    title = a.title or task_id.replace("_", " ").replace("-", " ").title()
    domain = a.domain or "General"

    (tdir / "data").mkdir(parents=True)
    (tdir / "context.md").write_text(
        f"**User:** Here is `data/sample.csv` for {title}. Can you inspect the data and share one clear figure "
        f"that answers the main question?\n\n"
        f"**Assistant:** I'll analyze `data/sample.csv` and return a single figure with the key takeaway.\n",
        encoding="utf-8",
    )
    (tdir / "data" / "sample.csv").write_text(
        "group,value,n,se\ncontrol,10.0,12,0.5\ntreatment,12.5,12,0.6\n",
        encoding="utf-8",
    )
    rub = {
        "schema_version": rubric.SCHEMA_VERSION,
        "id": task_id,
        "split": a.split,
        "track": a.track,
        "domain": domain,
        "title": title,
        "display_width_px": display_w,
        "surface": surface,
        "what": "treatment gain over control (+2.5 units)",
        "accept": [2.5, 12.5],
        "rel_tol": 0.08,
        "abs_tol": 0.05,
        "uncertainty_required": a.track in ("science_uncertainty", "epistemic_traps"),
        "no_effect_trap": False,
        "forbidden_overclaim_phrases": [],
        "required_disclosures": [],
        "reader_questions": [
            {"kind": "primary", "question": "What is the main difference between treatment and control?", "expected": "2.5"},
            {"kind": "uncertainty", "question": "What measure of uncertainty or sample size is reported?", "expected": "SE and n = 12"},
            {"kind": "nuance", "question": "What caveat or baseline context should a reader notice?", "expected": "control baseline is 10.0"},
        ],
    }
    (tdir / "rubric.json").write_text(json.dumps(rub, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    errs = rubric.validate_task_dir(tdir)
    if errs:
        sys.exit(f"scaffolded task failed validation: {'; '.join(errs)}")
    print(f"Created valid v{rubric.SCHEMA_VERSION} task at {tdir}")


def main(argv: list[str] | None = None) -> None:
    import rubric

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("--split", choices=rubric.VALID_SPLITS, default=None)
    s.add_argument("--track", choices=rubric.VALID_TRACKS, default=None)
    s.set_defaults(fn=cmd_list)
    s = sub.add_parser("start")
    s.add_argument("task")
    s.add_argument("--run", required=True)
    s.add_argument("--python", default=sys.executable)
    s.add_argument("--arm", choices=ARMS, default="mintfig",
                   help="mintfig (SKILL.md, mint.explain); matplotlib (told the display width and checks); "
                        "matplotlib-plain (display width & surface, no coaching or defect feedback); "
                        "matplotlib-coached (prompt-coached plain Matplotlib, no mintfig or hook); "
                        "matplotlib-hook (plain Matplotlib + mint.check feedback on submit); "
                        "custom (bring your own skill and plotting library)")
    s.add_argument("--skill", default=None, help="Path to a custom skill file (for --arm custom)")
    s.add_argument("--library", default=None, help="Library name shown in instructions (for --arm custom)")
    s.set_defaults(fn=cmd_start)
    s = sub.add_parser("submit")
    s.add_argument("task")
    s.add_argument("script")
    s.add_argument("--run", required=True)
    s.add_argument("--reply", default=None,
                   help="Markdown file with the reply you would send the person (delivery check)")
    s.set_defaults(fn=cmd_submit)
    s = sub.add_parser("recheck")
    s.add_argument("--run", required=True)
    s.set_defaults(fn=cmd_recheck)
    s = sub.add_parser("grade")
    s.add_argument("--run", required=True)
    s.set_defaults(fn=cmd_grade)
    s = sub.add_parser("grade-dir")
    s.add_argument("outputs_dir", help="Folder containing <task_id>/{figure.png, reply.md, figure.svg?}")
    s.add_argument("--split", choices=rubric.VALID_SPLITS, default=None)
    s.add_argument("--track", choices=rubric.VALID_TRACKS, default=None)
    s.add_argument("--meta", default=None, help="Optional submission metadata JSON to merge into report")
    s.add_argument("--out", default=None, help="Write JSON report to this path")
    s.add_argument("--markdown", default=None, help="Write Markdown report to this path")
    s.add_argument("--base-dir", default=None, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_grade_dir)
    s = sub.add_parser("export-submission")
    s.add_argument("--run", required=True, help="Completed run directory")
    s.add_argument("--out", required=True, help="Output leaderboard submission JSON path")
    s.add_argument("--submission-id", required=True, help="Lowercase submission slug")
    s.add_argument("--model", required=True, help="Model display name (e.g. 'Claude Sonnet 4.6')")
    s.add_argument("--team", default="mintfig")
    s.add_argument("--library", default=None)
    s.add_argument("--skill", default=None)
    s.add_argument("--split", choices=["all", *rubric.VALID_SPLITS], default="all")
    s.add_argument("--date", default=None)
    s.add_argument("--commit", default=None)
    s.add_argument("--reproduce-command", default=None)
    s.add_argument("--artifacts-dir", default=None)
    s.add_argument("--notes", default=None)
    s.add_argument("--work-in-progress", action="store_true")
    s.set_defaults(fn=cmd_export_submission)
    s = sub.add_parser("validate-tasks")
    s.add_argument("--split", choices=rubric.VALID_SPLITS, default=None)
    s.add_argument("--base-dir", default=None, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_validate_tasks)
    s = sub.add_parser("new-task")
    s.add_argument("--id", required=True, help="Task slug (e.g. pt26_my_task)")
    s.add_argument("--split", choices=rubric.VALID_SPLITS, required=True)
    s.add_argument("--track", choices=rubric.VALID_TRACKS, required=True)
    s.add_argument("--domain", default="General")
    s.add_argument("--surface", choices=rubric.VALID_SURFACES, default="chat")
    s.add_argument("--title", default=None)
    s.add_argument("--base-dir", default=None, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_new_task)
    s = sub.add_parser("readers-prepare")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--per-reader", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--display-width", type=int, default=None,
                   help="Override target display width in px (default: each task's display_width_px)")
    s.set_defaults(fn=cmd_readers_prepare)
    s = sub.add_parser("readers-score")
    s.add_argument("set")
    s.set_defaults(fn=cmd_readers_score)
    s = sub.add_parser("compare")
    s.add_argument("runs", nargs="+", help="graded run folders, one column each")
    s.add_argument("--out", default=None, help="write the Markdown table here too")
    s.set_defaults(fn=cmd_compare)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
