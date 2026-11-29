"""The figure-bench numbers quoted in the docs and README must match the measured data.

Facts are recomputed from ``evals/figure_bench/leaderboard/submissions/v01_all100_*.json``.
The final neutral counts are not in those JSONs; they come from the sweep's committed
``<run-prefix>_compare.md`` (written by ``run_sweep.py`` from the same runs), whose
first-submit row is cross-checked against the JSONs.

Prose is parsed by attribution, so wording can change but values cannot:

* a number is tied to an arm when the arm follows it with only connector words between
  (``87% for mintfig``, ``91% (the hook)``, ``96.1 (mintfig)``), or when two arms and two
  numbers are listed respectively (``coached and default ... 54% and 35%``), or else to the
  nearest arm before it in the sentence with no other number between;
* its kind comes from a cue in its clause, else the nearest cue before it in the sentence:
  "first submit" (first-submit rate) or "retries" / "final" / "after check feedback"
  (final rate) for percentages; "held-out" (held-out composite, preferred) or
  "composite" (overall composite) for decimals, held-out winning when both apply; a number in seconds (``12.9 s``) is the
  arm's median task time. Numbers without an arm or a cue are not claims and are ignored.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = REPO_ROOT / "evals" / "figure_bench" / "leaderboard" / "submissions"
DOCS = REPO_ROOT / "docs" / "figure-bench.md"
README = REPO_ROOT / "README.md"

ARMS = {  # arm -> submission file
    "mintfig": "v01_all100_mintfig_sonnet55.json",
    "hook": "v01_all100_matplotlib_hook_sonnet55.json",
    "coached": "v01_all100_matplotlib_coached_sonnet55.json",
    "default": "v01_all100_matplotlib_plain_sonnet55.json",
}
SWEEP_ARM = {"mintfig": "mintfig", "hook": "matplotlib-hook", "coached": "matplotlib-coached", "default": "matplotlib-plain"}
CLEAN = "No layout or text defect (all five below)"

# Arm mentions, matched in this order; each match is masked so later patterns cannot reuse it.
ARM_PATTERNS = [
    (None, r"\b(?:no|zero)\s+`?mintfig`?"),  # "no `mintfig`" describes another arm
    ("hook", r"(?:plain\s+)?matplotlib\s*\+\s*(?:the\s+)?`?mint\.check`?\s+hook|matplotlib-hook|\bhook\b"),
    ("coached", r"matplotlib-coached|(?:prompt-)?coached(?:\s+matplotlib)?"),
    ("default", r"matplotlib-plain|default(?:\s+(?:agent-written\s+)?matplotlib)?|\bplain\b"),
    ("mintfig", r"\bmintfig\b"),
]
CUES = {
    "first": r"first[\s-]+submi",
    "final": r"retr(?:y|ies)|\bfinal\b|after check feedback",
    "heldout": r"held[\s-]?out",
    "composite": r"composite",
}
CONNECTOR = re.compile(r"^(?:[\s`*%(]|for|with|in|on|by|of|the|vs\.?)*$", re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w./+])(\d+(?:\.\d+)?)(\s*%|\s*s\b)?(?![\w/])")


# ---------------------------------------------------------------------------
# Facts from the data
# ---------------------------------------------------------------------------


def _frac(text: str) -> tuple[int, int]:
    num, den = text.split("/")
    return int(num), int(den)


def _pct(num: int, den: int) -> float:
    return 100.0 * num / den


def _percentile(vals: list[float], p: float) -> float:
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def _compare_rows(subs: dict[str, dict]) -> dict[str, dict[str, dict[str, str]]]:
    prefixes = {re.search(r"--run-prefix\s+(\S+)", s["provenance"]["reproduce_command"]).group(1) for s in subs.values()}
    assert len(prefixes) == 1, prefixes
    rows: dict[str, dict[str, dict[str, str]]] = {}
    section = header = None
    for line in (REPO_ROOT / f"{prefixes.pop()}_compare.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section, header = line[3:].strip(), None
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if header is None:
                header = [m.group(1) if (m := re.search(r"\(([^)]+)\)\s*$", c)) else c for c in cells]
            elif not set(cells[0]) <= {":", "-", " "}:
                rows.setdefault(section, {})[cells[0]] = dict(zip(header[1:], cells[1:], strict=True))
    return rows


@pytest.fixture(scope="module")
def facts() -> dict:
    subs = {arm: json.loads((SUB_DIR / f).read_text(encoding="utf-8")) for arm, f in ARMS.items()}
    rows = _compare_rows(subs)
    out: dict = {"subs": subs, "first": {}, "final": {}, "final_rows": {}, "split": {}, "track": {}, "timing": {}}
    out["gate"] = rows["Gate and time (each arm's own gate)"]
    for arm, sub in subs.items():
        col = SWEEP_ARM[arm]
        first = _frac(rows["First submission"][CLEAN][col])
        assert _pct(*first) == pytest.approx(sub["provenance"]["first_submission_clean_rate"])
        out["first"][arm] = _pct(*first)
        out["final"][arm] = _pct(*_frac(rows["Final submission"][CLEAN][col]))
        out["final_rows"][arm] = {measure: cols[col] for measure, cols in rows["Final submission"].items()}

        pt = sub["per_task"]
        assert len(pt) == sub["task_count"] == 100
        assert statistics.mean(r["composite"] for r in pt) == pytest.approx(sub["scores"]["composite"], abs=0.05)
        assert round(statistics.median(r["seconds"] for r in pt), 1) == pytest.approx(sub["scores"]["median_seconds"])
        for key in ("split", "track"):
            groups: dict[str, list[dict]] = {}
            for r in pt:
                groups.setdefault(r[key], []).append(r)
            out[key][arm] = {
                g: (statistics.mean(r["composite"] for r in rs), statistics.mean(r["visual_quality"] for r in rs), len(rs))
                for g, rs in groups.items()
            }
        series = {
            "total": [r["seconds"] for r in pt],
            "first_submit": [r["timing"]["time_to_first_submit_s"] for r in pt],
            "think": [r["timing"]["total_think_s"] for r in pt],
            "render": [r["timing"]["total_render_s"] for r in pt],
            "cli_api": [r["timing"]["agent_cli"]["cli_api_duration_s"] for r in pt],
        }
        out["timing"][arm] = {
            k: (statistics.median(v), statistics.mean(v), _percentile(v, 90)) for k, v in series.items()
        }
    return out


def _same(quoted: str, value: float, *, preround: bool = False) -> bool:
    """``quoted`` is ``value`` at the precision it was written (float or half-up rounding).

    ``preround`` also accepts rounding after the 2-decimal pre-round that
    ``bench.summarize_timings`` applies to timing statistics.
    """
    places = len(quoted.split(".")[1]) if "." in quoted else 0
    step = Decimal(1).scaleb(-places)
    exact = [Decimal(repr(value))]
    if preround:
        exact.append(exact[0].quantize(Decimal("0.01"), ROUND_HALF_UP))
    forms = {f"{float(x):.{places}f}" for x in exact} | {str(x.quantize(step, ROUND_HALF_UP)) for x in exact}
    return quoted in forms


# ---------------------------------------------------------------------------
# Prose parsing
# ---------------------------------------------------------------------------


def _plain(markdown: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1.", markdown)  # keep alt text, drop image URL
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.replace("**", "").replace("\\*", "*")


def _sentences(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            continue  # tables are checked cell by cell
        out.extend(s for s in re.split(r"(?<=[.!?])\s+(?=[*`(]?[A-Z])", line) if s.strip())
    return out


def _claims(sentence: str) -> list[tuple[str, str, str]]:
    """(arm, kind, quoted number) for every attributable number in one sentence."""
    masked = sentence
    mentions: list[tuple[int, int, str]] = []
    for arm, pat in ARM_PATTERNS:
        for m in re.finditer(pat, masked, re.IGNORECASE):
            if arm:
                mentions.append((m.start(), m.end(), arm))
            masked = masked[: m.start()] + "#" * (m.end() - m.start()) + masked[m.end() :]
    mentions.sort()
    numbers = [m for m in NUMBER.finditer(masked)]
    cues = sorted(
        (m.start(), kind) for kind, pat in CUES.items() for m in re.finditer(pat, sentence, re.IGNORECASE)
    )

    def kind_of(num: re.Match) -> str | None:
        unit = (num.group(2) or "").strip()
        if unit == "s":
            return "seconds"
        if not unit and "." not in num.group(1):
            return None
        allowed = {"first", "final"} if unit == "%" else {"heldout", "composite"}
        bounds = [0] + [m.end() for m in re.finditer(r"[;,()—]", sentence)] + [len(sentence) + 1]
        lo = max(b for b in bounds if b <= num.start())
        hi = min(b for b in bounds if b > num.start())
        in_clause = [(abs(p - num.start()), k) for p, k in cues if lo <= p < hi and k in allowed]
        if any(k == "heldout" for _, k in in_clause):
            return "heldout"
        if in_clause:
            return min(in_clause)[1]
        before = [(num.start() - p, k) for p, k in cues if p < num.start() and k in allowed]
        if any(k == "heldout" for _, k in before):
            return "heldout"
        return min(before)[1] if before else None

    owner: dict[int, str] = {}
    used: set[int] = set()  # mention starts already tied to a number
    for num in numbers:  # "87% for mintfig", "91% (the hook)"
        nxt = next((m for m in mentions if m[0] >= num.end()), None)
        if nxt and CONNECTOR.match(masked[num.end() : nxt[0]]):
            owner[num.start()] = nxt[2]
            used.add(nxt[0])
    for pa in re.finditer(r"(#+)\s+and\s+(#+)", masked):  # "coached and default ... 54% and 35%"
        arms = [next(m for m in mentions if m[0] == pa.start(g)) for g in (1, 2)]
        pn = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%?\s+and\s+(\d+(?:\.\d+)?)\s*%?").search(masked, pa.end())
        if pn and not any(pa.end() <= m[0] < pn.start() for m in mentions):
            for g, mention in zip((1, 2), arms, strict=True):
                if pn.start(g) not in owner:
                    owner[pn.start(g)] = mention[2]
                    used.add(mention[0])
    for num in numbers:  # nearest free arm before, with no other number between
        if num.start() in owner:
            continue
        prev = [m for m in mentions if m[1] <= num.start()]
        if prev and prev[-1][0] not in used and not any(prev[-1][1] <= n.start() < num.start() for n in numbers):
            owner[num.start()] = prev[-1][2]
    out = []
    for num in numbers:
        kind = kind_of(num)
        if kind and num.start() in owner:
            out.append((owner[num.start()], kind, num.group(1)))
    return out


def _check_prose(text: str, facts: dict, where: str) -> set[tuple[str, str]]:
    expected = {
        "first": facts["first"],
        "final": facts["final"],
        "heldout": {arm: facts["split"][arm]["heldout"][0] for arm in ARMS},
        "composite": {arm: facts["subs"][arm]["scores"]["composite"] for arm in ARMS},
        "seconds": {arm: facts["subs"][arm]["scores"]["median_seconds"] for arm in ARMS},
    }
    seen = set()
    for sentence in _sentences(_plain(text)):
        for arm, kind, quoted in _claims(sentence):
            assert _same(quoted, expected[kind][arm]), (
                f"{where}: {quoted} is quoted as the {kind} value for {arm}, "
                f"but the data say {expected[kind][arm]:.1f}\n  in: {sentence.strip()}"
            )
            seen.add((arm, kind))
    return seen


REQUIRED = {(arm, "first") for arm in ARMS} | {("mintfig", "final"), ("hook", "final")} | {
    ("mintfig", "heldout"),
    ("coached", "heldout"),
}


# ---------------------------------------------------------------------------
# docs/figure-bench.md
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def results_section() -> str:
    text = DOCS.read_text(encoding="utf-8")
    start = text.index("## 1. Results at a Glance")
    return text[start : text.index("### Supporting automated evaluations", start)] + text[
        text.index("### What these 100-task results show", start) : text.index("## 2. ", start)
    ]


def _table(section: str, first_header_cell: str) -> tuple[list[str], list[list[str]]]:
    lines = section.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith(f"| {first_header_cell}"))
    rows = []
    for line in lines[i + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return [c.strip() for c in lines[i].strip("|").split("|")], rows


def _arm_of_cell(cell: str) -> str:
    cell = re.sub(r"\([^)]*\)", "", cell)  # "(no prompt/hook)" describes, it does not name
    for arm, pat in ARM_PATTERNS:
        if arm and re.search(pat, cell, re.IGNORECASE):
            return arm
    raise AssertionError(f"no arm in {cell!r}")


def _clean(cell: str) -> str:
    return re.sub(r"[*`\\]", "", cell)


def test_docs_main_table_matches_data(results_section: str, facts: dict) -> None:
    header, rows = _table(results_section, "Arm (100 tasks")
    cols = {
        "saved": "Figure saved",
        "text": "Smallest text >= 11 px at display width",
        "headline": "Headline number matches the answer key",
        "uncertainty": "Uncertainty named (tasks with seeds, replicates or sampling)",
    }
    assert {_arm_of_cell(r[0]) for r in rows} == set(ARMS)
    for row in rows:
        arm = _arm_of_cell(row[0])
        sub = facts["subs"][arm]
        for name, cell in zip(header[1:], (_clean(c) for c in row[1:]), strict=True):
            low = name.lower()
            if "first" in low:
                frac = re.search(r"(\d+)/(\d+)", cell).groups()
                assert _pct(int(frac[0]), int(frac[1])) == facts["first"][arm], (arm, name, cell)
                quoted = re.search(r"\(([\d.]+)%\)", cell)
                assert quoted and _same(quoted.group(1), facts["first"][arm]), (arm, name, cell)
                continue
            if "final" in low:
                expected = facts["final_rows"][arm][CLEAN]
            elif "median" in low:
                assert _same(re.search(r"[\d.]+", cell).group(0), sub["scores"]["median_seconds"]), (arm, cell)
                continue
            elif "composite" in low:
                assert _same(re.search(r"[\d.]+", cell).group(0), sub["scores"]["composite"]), (arm, cell)
                continue
            else:
                key = next(k for k, word in (("saved", "saved"), ("text", "11 px"), ("headline", "headline"),
                                             ("uncertainty", "uncertainty")) if word in low)
                expected = facts["final_rows"][arm][cols[key]]
            frac = re.search(r"\d+/\d+", cell).group(0)
            assert frac == expected, (arm, name, cell, expected)
            quoted = re.search(r"\(([\d.]+)%\)", cell)
            if quoted:
                assert _same(quoted.group(1), _pct(*_frac(expected))), (arm, name, cell)


def test_docs_split_and_track_tables_match_data(results_section: str, facts: dict) -> None:
    for first_cell, key in (("Split (Tasks)", "split"), ("Track (Tasks)", "track")):
        header, rows = _table(results_section, first_cell)
        arms = [_arm_of_cell(h) for h in header[1:]]
        assert sorted(arms) == sorted(ARMS)
        assert len(rows) == (3 if key == "split" else 6)
        for row in rows:
            group, n = re.match(r"([\w-]+)\s*\((\d+)", _clean(row[0])).groups()
            for arm, cell in zip(arms, row[1:], strict=True):
                comp, vq, count = facts[key][arm][group]
                assert count == int(n), (group, n, count)
                nums = re.findall(r"\d+\.\d", _clean(cell))
                assert _same(nums[0], comp), (key, group, arm, cell, comp)
                if len(nums) > 1:
                    assert _same(nums[1], vq), (key, group, arm, cell, vq)


def test_docs_timing_table_matches_data(results_section: str, facts: dict) -> None:
    header, rows = _table(results_section, "Arm | Task Total")
    keys = {"task total": "total", "first submit": "first_submit", "think": "think", "render": "render", "cli api": "cli_api"}
    assert len(rows) == 4
    for row in rows:
        arm = _arm_of_cell(row[0])
        for name, cell in zip(header[1:], row[1:], strict=True):
            key = next((v for k, v in keys.items() if k in name.lower()), None)
            if key is None:
                continue  # arm wall time is not in the submission JSONs
            quoted = re.findall(r"\d+\.\d+", _clean(cell))
            assert len(quoted) == 3, cell
            for q, value in zip(quoted, facts["timing"][arm][key], strict=True):
                assert _same(q, value, preround=True), (arm, name, cell, facts["timing"][arm][key])


def test_docs_prose_numbers_match_data(results_section: str, facts: dict) -> None:
    seen = _check_prose(results_section, facts, "docs/figure-bench.md")
    assert seen >= REQUIRED, f"docs/figure-bench.md no longer states {sorted(REQUIRED - seen)}"


def test_docs_fractions_are_measured_counts(results_section: str, facts: dict) -> None:
    """Every n/d count in the results section is a measured count (or its complement)."""
    known = set()
    cells = [c for arm in ARMS for c in facts["final_rows"][arm].values()]
    cells += [c for cols in facts["gate"].values() for c in cols.values()]
    for cell in cells:
        if re.fullmatch(r"\d+/\d+", cell):
            num, den = _frac(cell)
            known |= {f"{num}/{den}", f"{den - num}/{den}", f"{100 - num}/100"}
    for arm in ARMS:  # clean figures out of saved figures ("54/98 saved PNGs defect-free")
        rows = facts["final_rows"][arm]
        known.add(f"{_frac(rows[CLEAN])[0]}/{_frac(rows['Figure saved'])[0]}")
    for arm in ARMS:
        known.add(f"{round(facts['first'][arm])}/100")
        known.add(f"{100 - round(facts['first'][arm])}/100")
    quoted = set(re.findall(r"(?<![\w./])\d+/\d+(?![\w/])", _clean(results_section)))
    assert quoted - known == set(), f"counts with no source in the data: {sorted(quoted - known)}"


def test_prose_parser_catches_an_edited_number(results_section: str, facts: dict) -> None:
    edited = results_section.replace("`87%` of first submits", "`88%` of first submits", 1)
    assert edited != results_section
    with pytest.raises(AssertionError, match="first value for mintfig"):
        _check_prose(edited, facts, "edited")


# ---------------------------------------------------------------------------
# README.md benchmark section
# ---------------------------------------------------------------------------


def test_readme_benchmark_numbers_match_data(facts: dict) -> None:
    text = README.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## ", text)
    bench = [s for s in sections if "figure-bench" in s and re.search(CUES["first"], s, re.IGNORECASE)]
    assert len(bench) == 1, "README needs one ## section that quotes figure-bench first-submit rates"
    seen = _check_prose(bench[0], facts, "README.md")
    assert seen >= REQUIRED, f"README benchmark section no longer states {sorted(REQUIRED - seen)}"
