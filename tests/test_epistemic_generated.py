"""Generated takeaways for the claim check under the bound-contradiction policy.

For every form, seeded random data and sentence templates give true statements (a value,
a difference, a ratio, a percent change, a share, "N% of the top"); each number is then
pushed well beyond its tolerance. Bound templates name the items the number is about:
every perturbed number must block ``ship`` (zero false passes), and a hedged one blocks
outside the hedged tolerance and passes inside it. Unbound templates name no item: a
perturbed number must come out unverified, never pass as verified and never block. True
statements never block. The default run is a few hundred statements; the ``slow`` sweep
repeats it over many seeds.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import pytest

import mintfig as mint
from mintfig.epistemic import HEDGED_TOLERANCE, audit_epistemic

#: A true statement: (template with one ``{}`` for the number, the true value, how to print
#: it). A template ending in "?" is unbound: it names no item the number is about.
Case = tuple[str, float, str]


def _unbound(template: str) -> str:
    return template + "?"

NAMES = ["alpha", "bravo", "cobalt", "delta", "ember", "falcon", "garnet"]


def _fmt(v: float, style: str) -> str:
    if style == "x":
        return f"{v:.1f}x"
    if style == "%":
        return f"{v:.1f}%"
    if style == "int":
        return f"{v:,.0f}"
    return f"{v:.1f}"


def _distinct(rng: random.Random, n: int, lo: float, hi: float, gap: float) -> list[float]:
    """``n`` values in [lo, hi], each at least ``gap`` (relative) from the others."""
    out: list[float] = []
    while len(out) < n:
        v = round(rng.uniform(lo, hi), 1)
        if all(abs(v - o) > gap * max(v, o) for o in out):
            out.append(v)
    return out


def _compare(rng: random.Random) -> tuple[Any, list[Case]]:
    a, b, c, d = NAMES[:4]
    va, vb, vc, vd = sorted(_distinct(rng, 4, 20, 400, 0.15), reverse=True)
    panel = mint.compare({a: va, b: vb, c: vc, d: vd}, label="Latency", unit="ms")
    cases = [
        (f"{a} takes {{}} ms", va, "f"),
        (f"{a} is {{}} ms slower than {b}", va - vb, "f"),
        (f"{a} takes {{}} as long as {c}", va / vc, "x"),
        (f"{a} is {{}} slower than {d}", 100 * (va - vd) / vd, "%"),
        (f"{d} sits at {{}} of the top latency", 100 * vd / va, "%"),
    ]
    return panel, cases


def _share(rng: random.Random) -> tuple[Any, list[Case]]:
    names = NAMES[:4]
    vals = _distinct(rng, 4, 10, 300, 0.2)
    total = sum(vals)
    panel = mint.share(dict(zip(names, vals)), label="Spend ($k)")
    hi, lo = max(zip(vals, names)), min(zip(vals, names))
    cases = [
        (f"{hi[1]} takes {{}} of spend", 100 * hi[0] / total, "%"),
        (f"{hi[1]} costs {{}} as much as {lo[1]}", hi[0] / lo[0], "x"),
        (f"{lo[1]} costs {{}}k", lo[0], "f"),
        (_unbound("The largest part takes {} of spend"), 100 * hi[0] / total, "%"),
    ]
    return panel, cases


def _change(rng: random.Random) -> tuple[Any, list[Case]]:
    names = NAMES[:3]
    before = _distinct(rng, 3, 50, 200, 0.2)
    after = [round(b * f, 1) for b, f in zip(before, (1.6, 0.55, 1.25))]
    panel = mint.change(dict(zip(names, before)), dict(zip(names, after)), label="Orders")
    up, down = names[0], names[1]
    cases = [
        (f"{up} orders rise {{}} after the launch", 100 * (after[0] - before[0]) / before[0], "%"),
        (f"{down} orders fall {{}} after the launch", 100 * (before[1] - after[1]) / before[1], "%"),
        (f"{up} gains {{}} orders", after[0] - before[0], "f"),
        (f"{down} ends at {{}} orders", after[1], "f"),
        (_unbound("One region's orders rise {} after the launch"), 100 * (after[0] - before[0]) / before[0], "%"),
    ]
    return panel, cases


def _trend(rng: random.Random) -> tuple[Any, list[Case]]:
    x = list(range(1, 9))
    start = rng.uniform(20, 60)
    growth = rng.uniform(1.12, 1.3)
    ys = [round(start * growth**i, 1) for i in range(8)]
    panel = mint.trend(x, {"revenue": ys}, label="Revenue", x_label="Quarter")
    cases = [
        ("Revenue rises {} from quarter 1 to quarter 8", 100 * (ys[-1] - ys[0]) / ys[0], "%"),
        ("Revenue ends at {}", ys[-1], "f"),
        ("Revenue grows {} over the period", ys[-1] / ys[0], "x"),
    ]
    return panel, cases


def _distribution(rng: random.Random) -> tuple[Any, list[Case]]:
    g1 = sorted(round(rng.gauss(300, 20), 1) for _ in range(9))
    g2 = sorted(round(rng.gauss(200, 15), 1) for _ in range(9))
    panel = mint.distribution({"control": g1, "treated": g2}, label="Latency", unit="ms")
    m1, m2 = g1[4], g2[4]
    cases = [
        ("The treated median is {} ms", m2, "f"),
        (_unbound("Treatment cuts median latency by {} ms"), m1 - m2, "f"),
        (_unbound("Treatment cuts median latency {}"), 100 * (m1 - m2) / m1, "%"),
    ]
    return panel, cases


def _forest(rng: random.Random) -> tuple[Any, list[Case]]:
    hi = round(rng.uniform(1.5, 3.5), 2)
    lo = round(rng.uniform(0.3, 0.75), 2)
    panel = mint.forest(
        {"smoking": hi, "exercise": lo},
        error={"smoking": (hi * 0.8, hi * 1.2), "exercise": (lo * 0.8, lo * 1.2)},
        label="Odds ratio",
        reference=1,
    )
    cases = [
        ("Smoking carries an odds ratio of {}", hi, "2f"),
        ("Smoking raises the odds by {}", 100 * (hi - 1), "%"),
        ("Exercise cuts the odds by {}", 100 * (1 - lo), "%"),
    ]
    return panel, cases


def _table(rng: random.Random) -> tuple[Any, list[Case]]:
    accs = sorted(_distinct(rng, 3, 50, 95, 0.08), reverse=True)
    rows = [{"model": n, "score": a} for n, a in zip(NAMES[:3], accs)]
    panel = mint.table(rows)
    cases = [
        (f"{NAMES[0]} scores {{}}", accs[0], "f"),
        (f"{NAMES[0]} beats {NAMES[2]} by {{}} points", accs[0] - accs[2], "f"),
    ]
    return panel, cases


def _relate(rng: random.Random) -> tuple[Any, list[Case]]:
    xs = [1, 2, 4, 8, 16]
    ys = sorted(_distinct(rng, 5, 10, 500, 0.25))
    panel = mint.relate(xs, ys, x_label="GPUs", y_label="Throughput", names=NAMES[:5])
    cases = [
        (f"{NAMES[4]} reaches {{}} throughput", ys[4], "f"),
        (_unbound("Throughput scales {} from 1 to 16 GPUs"), ys[4] / ys[0], "x"),
    ]
    return panel, cases


def _matrix(rng: random.Random) -> tuple[Any, list[Case]]:
    vals = _distinct(rng, 4, 10, 90, 0.2)
    panel = mint.matrix([[vals[0], vals[1]], [vals[2], vals[3]]], rows=["north", "south"], cols=["math", "code"], label="Score")
    cases = [
        ("North scores {} on math", vals[0], "f"),
        ("South scores {} on code", vals[3], "f"),
    ]
    return panel, cases


def _timeline(rng: random.Random) -> tuple[Any, list[Case]]:
    d1, d2, d3 = _distinct(rng, 3, 5, 60, 0.25)
    spans = [("plan", 0.0, d1), ("build", d1, d1 + d2), ("ship", d1 + d2, d1 + d2 + d3)]
    panel = mint.timeline(spans, unit="s")
    wall = d1 + d2 + d3
    cases = [
        ("The build stage takes {} s", d2, "f"),
        ("The ship stage takes {} of the wall-clock span", 100 * d3 / wall, "%"),
    ]
    return panel, cases


def _waterfall(rng: random.Random) -> tuple[Any, list[Case]]:
    up1, up2 = _distinct(rng, 2, 10, 60, 0.3)
    down = round(rng.uniform(2, 9), 1)
    start = round(rng.uniform(100, 200), 1)
    panel = mint.waterfall({"gpu": up1, "storage": up2, "savings": -down}, start=start, label="Cost ($k)")
    net = up1 + up2 - down
    cases = [
        ("GPU adds {}k to the bill", up1, "f"),
        (_unbound("The bill ends at {}k"), start + net, "f"),
    ]
    return panel, cases


def _flow(rng: random.Random) -> tuple[Any, list[Case]]:
    top = rng.randint(8000, 20000)
    s2 = int(top * rng.uniform(0.5, 0.8))
    s3 = int(s2 * rng.uniform(0.3, 0.6))
    panel = mint.flow([("visit", top), ("signup", s2), ("pay", s3)], label="Users")
    cases = [
        ("{} users pay", s3, "int"),
        ("Only {} of visitors pay", 100 * s3 / top, "%"),
    ]
    return panel, cases


FORMS: dict[str, Callable[[random.Random], tuple[Any, list[Case]]]] = {
    "compare": _compare,
    "share": _share,
    "change": _change,
    "trend": _trend,
    "distribution": _distribution,
    "forest": _forest,
    "table": _table,
    "relate": _relate,
    "matrix": _matrix,
    "timeline": _timeline,
    "waterfall": _waterfall,
    "flow": _flow,
}


def _num(v: float, style: str) -> str:
    return f"{v:.2f}" if style == "2f" else _fmt(v, style)


def _verdict(takeaway: str, panel: Any, strict: bool = True) -> str:
    """"block" (strict mode), "mismatch" (reported, not blocking: the default), "unverified" or "pass"."""
    issues = audit_epistemic(takeaway, {"a": panel}, strict_claims=strict)
    if any(i["blocks_ship"] for i in issues):
        return "block"
    if any(i["rule"] == "claim_number_mismatch" for i in issues):
        return "mismatch"
    return "unverified" if any(i["rule"] == "claim_number_unverified" for i in issues) else "pass"


def _blocks(takeaway: str, panel: Any) -> bool:
    return _verdict(takeaway, panel) == "block"


def _variants(form: str, seed: int) -> list[tuple[str, bool, str, str]]:
    """(statement, bound?, what it is, expected verdict) for one form and seed."""
    rng = random.Random(f"{form}-{seed}")
    _panel, cases = FORMS[form](rng)
    out: list[tuple[str, bool, str, str]] = []
    for template, true, style in cases:
        bound = not template.endswith("?")
        template = template.rstrip("?")
        wrong = "block" if bound else "unverified"
        out.append((template.format(_num(true, style)), bound, "true", "not block"))
        for factor in (1.7, 0.45):  # well beyond printed precision, rounding and truncation
            out.append((template.format(_num(true * factor, style)), bound, "perturbed", wrong))
        # A hedge buys HEDGED_TOLERANCE, no more; unbound, a hedged number stays unverified.
        out.append((template.format("about " + _num(true * (1 + HEDGED_TOLERANCE * 0.6), style)), bound,
                    "hedged inside", "not block"))
        out.append((template.format("about " + _num(true * (1 + HEDGED_TOLERANCE * 2.4), style)), bound,
                    "hedged outside", wrong))
    return out


def _run(form: str, seed: int, strict: bool = True) -> list[str]:
    panel, _ = FORMS[form](random.Random(f"{form}-{seed}"))
    failures: list[str] = []
    for statement, bound, what, expected in _variants(form, seed):
        got = _verdict(statement, panel, strict)
        if expected == "block" and not strict:
            expected = "mismatch"  # by default a bound contradiction is reported, not blocking
        ok = got not in {"block", "mismatch"} if expected == "not block" else got == expected
        if not ok:
            failures.append(f"{'bound' if bound else 'unbound'} {what}: {statement!r} -> {got} (expected {expected})")
    return failures


SEEDS = range(3)


@pytest.mark.parametrize("strict", [False, True], ids=["default", "strict"])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("form", sorted(FORMS))
def test_true_statements_pass_and_perturbed_ones_are_caught(form: str, seed: int, strict: bool) -> None:
    # bound perturbations: reported as claim_number_mismatch by default, blocking when strict
    failures = _run(form, seed, strict)
    assert not failures, "\n".join(failures)


@pytest.mark.slow
@pytest.mark.parametrize("form", sorted(FORMS))
def test_generated_sweep(form: str) -> None:
    failures = [f for seed in range(3, 60) for strict in (False, True) for f in _run(form, seed, strict)]
    assert not failures, "\n".join(failures[:40])


@pytest.mark.parametrize(
    ("takeaway", "blocks"),
    [
        ("Latency drops 40% after the fix", False),
        ("Latency rises 40% after the fix", True),  # wrong direction
        ("Latency is down 40% after the fix", False),
        ("Latency is up 40% after the fix", True),
        ("Latency changes by 40% after the fix", False),  # no direction stated: unsigned
        ("The fix makes latency 40% better", False),  # "better" needs the measure's direction
    ],
)
def test_direction_is_read_from_the_verb(takeaway: str, blocks: bool) -> None:
    panel = mint.change({"latency": 500.0}, {"latency": 300.0}, label="Latency", unit="ms")
    assert _blocks(takeaway, panel) is blocks, audit_epistemic(takeaway, {"a": panel})


def test_wrong_direction_message_names_the_true_change() -> None:
    panel = mint.change({"latency": 500.0}, {"latency": 800.0}, label="Latency", unit="ms")
    issues = audit_epistemic("The new cache cuts latency by 60%", {"a": panel})
    hit = next(i for i in issues if i["rule"] == "claim_number_mismatch")
    assert hit["blocks_ship"] is False  # default: reported, not blocking
    assert "a decrease" in hit["message"] and "500 → 800" in hit["message"]
    assert "hedge" not in hit["fix_hint"].lower() and "remove" in hit["fix_hint"]


def test_true_set_is_a_few_hundred_statements() -> None:
    variants = [v for f in FORMS for s in SEEDS for v in _variants(f, s)]
    assert len(FORMS) == 12 and len(variants) >= 300
    assert sum(not bound for _, bound, _, _ in variants) >= 30  # unbound templates are exercised
