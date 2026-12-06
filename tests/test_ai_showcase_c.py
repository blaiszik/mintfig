"""Lane C of the AI engineering showcase: the audit before/after card and the paired flip ledger."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig.audit import bar_inflation, before_after
from mintfig.diff import diff_runs, flip_ledger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gallery"))

from ai_engineering import fig05_audit_before_after as fig05
from ai_engineering import fig07_paired_flips as fig07

FRONTIERSWE = ROOT / "gallery" / "ai_engineering" / "data" / "epoch" / "frontierswe_external.csv"
SNAPSHOT = ROOT / "gallery" / "ai_engineering" / "data" / "swebench_verified_mini_v2.json"


def _bad_bars() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.bar(["Alpha", "Beta", "Gamma"], [82.0, 80.5, 80.0])
    ax.set_ylim(79.0, 83.0)
    ax.set_title("Alpha beats Gamma by 3x")
    return fig, ax


# --------------------------------------------------------------------------- #
# Gallery modules build, ship and write their outputs
# --------------------------------------------------------------------------- #


def test_fig05_builds_ships_and_writes_outputs(tmp_path: Path) -> None:
    out = fig05.build(tmp_path)
    assert out["ship"] is True
    for name in ("05_audit_before_after.png", "05_audit_before_after.spec.json",
                 "05a_bad_launch_chart.png", "05b_mint_fixed.png", "05b_mint_fixed.spec.json"):  # fmt: skip
        assert (tmp_path / name).stat().st_size > 0, name
    # the quoted inflation is the bar-length ratio on the chart's own axis, recomputed from the CSV
    with FRONTIERSWE.open(encoding="utf-8-sig", newline="") as handle:
        top = sorted(csv.DictReader(handle), key=lambda r: -float(r["Score"]))[:4]
    first, fourth = 100 * float(top[0]["Score"]), 100 * float(top[-1]["Score"])
    blown = out["inflation"]
    assert set(blown["values"]) == {r["Name"] for r in top}
    assert blown["drawn_ratio"] == pytest.approx((first - blown["axis_min"]) / (fourth - blown["axis_min"]))
    assert out["gap"] == round(first - fourth, 1)
    assert out["takeaway"] == f"A cut axis draws a {out['gap']}-point gap as bars {blown['drawn_ratio']:.1f}× taller"
    rules = {i["rule"] for i in out["check"]["issues"] if i.get("blocks_ship")}
    assert {"bar_baseline_nonzero", "claim_number_mismatch"} <= rules
    assert fig05.PATTERN and fig05.STEM == "05_audit_before_after"


def test_fig07_builds_ships_and_writes_outputs(tmp_path: Path) -> None:
    out = fig07.build(tmp_path)
    assert out["ship"] is True
    assert (tmp_path / "07_paired_flip_ledger.png").stat().st_size > 0
    spec = json.loads((tmp_path / "07_paired_flip_ledger.spec.json").read_text(encoding="utf-8"))
    assert spec["panels"][0]["kind"] == "diff.flip_ledger"
    assert out["takeaway"].startswith("Claude 4.6 Opus gains 24 issues and loses 30 against Claude 4.5 Opus")
    assert "(" not in out["takeaway"] and ";" not in out["takeaway"]
    assert not [a for a in out.get("advisories") or () if a["rule"].startswith("claim_number")]


def test_flip_counts_and_mcnemar_recomputed_from_snapshot() -> None:
    runs = {r["name"]: r for r in json.loads(SNAPSHOT.read_text(encoding="utf-8"))["runs"]}
    old, new = runs["Claude 4.5 Opus (high)"]["per_issue"], runs["Claude 4.6 Opus"]["per_issue"]
    assert set(old) == set(new) and len(old) == 500
    only_old = sum(1 for k in old if old[k][0] == 1 and new[k][0] == 0)
    only_new = sum(1 for k in old if old[k][0] == 0 and new[k][0] == 1)
    both = sum(1 for k in old if old[k][0] == 1 and new[k][0] == 1)
    neither = sum(1 for k in old if old[k][0] == 0 and new[k][0] == 0)
    assert (only_old, only_new, both, neither) == (30, 24, 354, 92)
    m = only_old + only_new
    p_exact = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(min(only_old, only_new) + 1)) / 2**m)

    res = diff_runs(
        {"model": "Claude 4.5 Opus", "items": {k: v[0] for k, v in old.items()}},
        {"model": "Claude 4.6 Opus", "items": {k: v[0] for k, v in new.items()}},
        noun="issues",
    )
    try:
        paired = res.paired
        assert (paired["regressed"], paired["improved"], paired["both_pass"], paired["both_fail"]) == (30, 24, 354, 92)
        assert paired["mcnemar_p"] == pytest.approx(p_exact, rel=1e-12)
        assert paired["delta"] == pytest.approx(-1.2)
        assert paired["delta_ci_lo"] < -1.2 < 0.0 < paired["delta_ci_hi"]
        assert (res.base_label, res.head_label) == ("Claude 4.5 Opus", "Claude 4.6 Opus")
    finally:
        plt.close(res.explanation.fig)


# --------------------------------------------------------------------------- #
# diff_runs labelling and the flip ledger form
# --------------------------------------------------------------------------- #


def test_diff_runs_names_runs_and_titles_for_readers() -> None:
    base = {"items": {f"q{i}": int(i < 60) for i in range(100)}}
    head = {"items": {f"q{i}": int(i < 55 or 60 <= i < 62) for i in range(100)}}
    res = diff_runs(base, head)
    try:
        assert (res.base_label, res.head_label) == ("Base", "Head")
        exp = res.explanation
        assert [p.kind for p in exp.panels.values()] == ["diff.flip_ledger"]
        texts = [t.get_text() for t in exp.fig.findobj(matplotlib.text.Text)]
        assert not [t for t in texts if t in {"base", "head", "overall"} or "pass_rate_pct" in t]
        assert res.takeaway == "Head gains 2 items and loses 5 against Base, a net change within noise"
        assert exp.ship is True
    finally:
        plt.close(res.explanation.fig)
    named = diff_runs(base, head, base_label="v1.4", head_label="v1.5", noun="questions")
    try:
        assert named.takeaway.startswith("v1.5 gains 2 questions and loses 5 against v1.4")
    finally:
        plt.close(named.explanation.fig)


def test_flip_ledger_round_trips_and_checks_its_numbers() -> None:
    panel = flip_ledger("Sonnet", "Opus", gained=12, lost=3, both=70, neither=15, noun="issues")
    good = mint.explain("Opus gains 12 issues and loses 3 against Sonnet", panel, strict_claims=True)
    bad = mint.explain("Opus gains 15 issues and loses 3 against Sonnet", panel, strict_claims=True, strict=False)
    try:
        assert good.ship is True
        assert not [a for a in good.advisories if a["rule"] == "claim_number_unverified"]
        assert "claim_number_mismatch" in {i["rule"] for i in bad.issues}
        spec = good.to_spec()
        again = mint.load(spec)
        assert again.to_spec() == spec
        plt.close(again.fig)
    finally:
        plt.close(good.fig)
        plt.close(bad.fig)
    with pytest.raises(mint.ExplainError):
        flip_ledger("A", "A", gained=1, lost=1, both=1, neither=1)


# --------------------------------------------------------------------------- #
# before_after: any Matplotlib figure + its check + a replacement Explanation
# --------------------------------------------------------------------------- #


def test_bar_inflation_vertical_and_horizontal() -> None:
    fig, _ = _bad_bars()
    out = bar_inflation(fig)
    assert out["drawn_ratio"] == pytest.approx(3.0 / 1.0)
    assert out["true_ratio"] == pytest.approx(82.0 / 80.0)
    assert (out["longest"], out["shortest"]) == ("Alpha", "Gamma")
    plt.close(fig)
    fig2, ax2 = plt.subplots()
    ax2.barh(["x", "y"], [10.0, 20.0])
    assert bar_inflation(ax2)["inflation"] == pytest.approx(1.0, abs=0.06)
    plt.close(fig2)
    with pytest.raises(mint.ExplainError):
        bar_inflation(plt.figure())


@pytest.mark.parametrize("style", ["mintfig", "obsidian"])
def test_before_after_card_from_any_figure(style: str, tmp_path: Path) -> None:
    fig, ax = _bad_bars()
    blown = bar_inflation(ax)
    report = mint.check(fig, strict_claims=True)
    assert report.ship is False
    fixed = mint.explain(
        "Alpha leads Gamma by 2 points",
        mint.compare({"Alpha": 82.0, "Beta": 80.5, "Gamma": 80.0}, label="Score", unit="%"),
        style=style,
    )
    card = before_after(
        fig, report, fixed,
        takeaway=f"A cut axis draws a 2-point lead as bars {blown['drawn_ratio']:.0f}× taller",
        quantities=[{"name": "taller", "value": blown["drawn_ratio"], "how": "ratio"}],
        source="synthetic test data", strict_claims=True,
    )  # fmt: skip
    try:
        assert card.theme.name == style
        assert [p.kind for p in card.panels.values()] == ["audit.exhibit", "compare", "audit.findings"]
        assert card.panels["b"].title == "After: Alpha leads Gamma by 2 points"
        assert card.ship is True, card.issues
        assert not [i for i in card.issues if i["rule"] in {"text_overlaps", "claim_number_mismatch"}]
        assert card.panels["c"].title.startswith("mint.check: ship = False")
        spec_path = tmp_path / "card.spec.json"
        spec = card.to_spec()
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        again = mint.load(spec)
        assert again.to_spec() == spec
        plt.close(again.fig)
    finally:
        plt.close(fig)
        plt.close(fixed.fig)
        plt.close(card.fig)
    # a fresh process loads the card spec without importing mintfig.audit first
    code = "import json, sys, mintfig as m; m.load(json.load(open(sys.argv[1])))"
    done = subprocess.run([sys.executable, "-c", code, str(spec_path)], check=False, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_before_after_rejects_a_non_check() -> None:
    fig, _ = _bad_bars()
    fixed = mint.explain("Alpha leads", mint.compare({"Alpha": 82.0, "Gamma": 80.0}, label="Score", unit="%"))
    try:
        with pytest.raises(mint.ExplainError):
            before_after(fig, {"ship": False}, fixed)
    finally:
        plt.close(fig)
        plt.close(fixed.fig)
