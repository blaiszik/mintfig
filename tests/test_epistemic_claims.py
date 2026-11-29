"""Adversarial takeaway/data pairs for the claim-number check in ``audit_epistemic``.

Each case is a takeaway written against one panel: a true claim must not block ``ship``;
a contradicted, unhedged number must block it and name the closest true value.
"""

from __future__ import annotations

from typing import Any

import pytest

import mintfig as mint
from mintfig.epistemic import audit_epistemic, claim_close

ACC = {"baseline": 0.71, "small": 0.76, "large": 0.80, "xl": 0.84}
P99 = {"checkout": 1840.0, "search": 460.0, "profile": 120.0}
LOSS_X = [1, 2, 3, 4, 5, 6]
LOSS = {"dense": [2.0, 1.6, 1.3, 1.1, 1.0, 0.96], "sparse": [2.0, 1.5, 1.2, 0.98, 0.85, 0.80]}
LAT = {
    "before": [410.0, 420.0, 430.0, 440.0, 450.0, 460.0, 470.0, 480.0, 490.0, 500.0],
    "after": [300.0, 310.0, 320.0, 330.0, 340.0, 350.0, 360.0, 370.0, 380.0, 390.0],
}
BUILD = {"compile": 412.0, "tests": 388.0, "push": 160.0, "lint": 120.0, "other": 95.0}
ODDS = {"smoking": 2.4, "obesity": 1.6, "exercise": 0.7}
ODDS_CI = {"smoking": (1.8, 3.2), "obesity": (1.2, 2.1), "exercise": (0.55, 0.9)}
SCORE_ROWS = [
    {"model": "A", "acc": 0.82, "cost": 3.0},
    {"model": "B", "acc": 0.77, "cost": 2.5},
    {"model": "C", "acc": 0.69, "cost": 0.4},
]
BENCH_BEFORE = {"AIME": 38.0, "GPQA": 60.0, "MMLU": 80.0}
BENCH_AFTER = {"AIME": 88.0, "GPQA": 72.0, "MMLU": 84.0}
DOSE = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
RESP = [2.1, 3.9, 6.2, 8.0, 9.8, 12.1, 14.0, 16.2]


def _two_panels() -> dict[str, Any]:
    return {
        "a": mint.compare({"base": 0.62, "+rag": 0.71, "+rag+ft": 0.78}, label="Accuracy"),
        "b": mint.compare({"base": 1.0, "+rag": 1.4, "+rag+ft": 2.9}, label="Cost per query"),
    }


def _panel(form: str) -> Any:
    return {
        "compare": lambda: mint.compare(ACC, label="Accuracy"),
        "compare_ms": lambda: mint.compare(P99, label="p99 latency", unit="ms"),
        "trend": lambda: mint.trend(LOSS_X, LOSS, label="Validation loss", x_label="Epoch"),
        "distribution": lambda: mint.distribution(LAT, label="Latency", unit="ms"),
        "share": lambda: mint.share(BUILD, label="Build time (s)"),
        "forest": lambda: mint.forest(ODDS, error=ODDS_CI, label="Odds ratio", reference=1),
        "table": lambda: mint.table(SCORE_ROWS),
        "change": lambda: mint.change(BENCH_BEFORE, BENCH_AFTER, label="Accuracy", unit="%"),
        "relate": lambda: mint.relate(DOSE, RESP, x_label="Dose", y_label="Response"),
        # later sets, written before each was first run
        "compare2": lambda: mint.compare({"alpha": 62.0, "beta": 71.5, "ours": 78.0}, label="Pass rate", unit="%"),
        "trend2": lambda: mint.trend(
            [2019, 2020, 2021, 2022, 2023, 2024], {"revenue": [1.2, 1.5, 1.9, 2.4, 3.1, 3.9]}, label="Revenue", unit="$M"
        ),
        "distribution2": lambda: mint.distribution(
            {"control": [5.1, 5.4, 5.9, 6.2, 6.8, 7.0, 7.3], "treated": [6.9, 7.4, 7.8, 8.1, 8.6, 9.0, 9.5]},
            label="Yield",
            unit="t/ha",
        ),
        "share2": lambda: mint.share({"search": 45, "social": 25, "email": 20, "direct": 10}, label="Traffic"),
        "forest2": lambda: mint.forest(
            {"drug A": 0.62, "drug B": 0.85, "drug C": 1.10},
            error={"drug A": (0.5, 0.77), "drug B": (0.7, 1.03), "drug C": (0.9, 1.35)},
            label="Hazard ratio",
            reference=1,
        ),
        "table2": lambda: mint.table(
            [{"run": "r1", "time": 12.4, "mem": 3.2}, {"run": "r2", "time": 9.8, "mem": 4.1}, {"run": "r3", "time": 15.0, "mem": 2.9}],
            units={"time": "s", "mem": "GB"},
        ),
        "change2": lambda: mint.change(
            {"north": 120, "south": 95, "east": 80}, {"north": 150, "south": 90, "east": 100}, label="Orders"
        ),
        "relate2": lambda: mint.relate([10, 20, 30, 40, 50], [3.0, 5.1, 7.2, 8.8, 11.0], x_label="Batch size", y_label="Throughput"),
        "compare3": lambda: mint.compare({"v1": 240.0, "v2": 180.0, "v3": 150.0}, label="Build time", unit="s"),
        "trend3": lambda: mint.trend([1, 2, 3, 4, 5], {"api": [120.0, 135.0, 160.0, 210.0, 300.0]}, label="p95 latency", unit="ms"),
        "distribution3": lambda: mint.distribution({"model": [0.61, 0.64, 0.66, 0.68, 0.70, 0.72, 0.75]}, label="F1"),
        "share3": lambda: mint.share({"compute": 5.2, "storage": 2.1, "network": 1.4, "other": 0.8}, label="Cloud spend ($k)"),
        "forest3": lambda: mint.forest(
            {"site 1": 1.8, "site 2": 1.3, "site 3": 0.9},
            error={"site 1": (1.4, 2.3), "site 2": (1.0, 1.7), "site 3": (0.7, 1.15)},
            label="Risk ratio",
            reference=1,
        ),
        "table3": lambda: mint.table(
            [["Llama", 71.2, 88.0], ["Mistral", 68.4, 85.1], ["Qwen", 74.9, 90.3]], columns=["model", "MMLU", "GSM8K"]
        ),
        "change3": lambda: mint.change({"app": 40, "web": 55}, {"app": 62, "web": 50}, label="Weekly users (k)"),
        "relate3": lambda: mint.relate([1, 2, 4, 8, 16], [10, 19, 41, 79, 162], x_label="GPUs", y_label="Throughput"),
        "compare4": _two_panels,
        "trend4": lambda: mint.trend(
            [0, 1, 2, 3, 4, 5, 6, 7],
            {"train": [3.1, 2.2, 1.7, 1.4, 1.2, 1.1, 1.05, 1.0], "val": [3.2, 2.4, 1.9, 1.7, 1.6, 1.6, 1.65, 1.7]},
            label="Loss",
            x_label="Epoch",
        ),
        "share4": lambda: mint.share({"Python": 48, "TypeScript": 27, "Rust": 15, "Go": 10}, label="Repos by language"),
        "change4": lambda: mint.change(
            {"p50": 82.0, "p95": 240.0, "p99": 610.0}, {"p50": 74.0, "p95": 180.0, "p99": 350.0}, label="Latency", unit="ms"
        ),
        "distribution4": lambda: mint.distribution(
            {"v1": [12, 14, 15, 15, 16, 18, 21, 25, 31, 40], "v2": [9, 10, 11, 11, 12, 12, 13, 14, 15, 18]},
            label="Request time",
            unit="ms",
            reference=20,
        ),
        "compare5": lambda: mint.compare({"cold": 2400.0, "warm": 310.0, "cached": 45.0}, label="Startup time", unit="ms"),
        "trend5": lambda: mint.trend(
            ["Jan", "Feb", "Mar", "Apr", "May", "Jun"], {"downloads": [1200, 1500, 2100, 2600, 3400, 4800]}, label="Monthly downloads"
        ),
        "distribution5": lambda: mint.distribution(
            {"short": [120, 150, 180, 200, 240, 260, 300], "long": [800, 950, 1100, 1200, 1400, 1500, 1900]}, label="Output tokens"
        ),
        "share5": lambda: mint.share({"ads": 62, "subscriptions": 28, "licensing": 10}, label="Revenue mix"),
        "forest5": lambda: mint.forest(
            {"model A": -0.12, "model B": 0.05, "model C": 0.21},
            error={"model A": (-0.2, -0.04), "model B": (-0.03, 0.13), "model C": (0.12, 0.3)},
            label="Effect on accuracy",
            reference=0,
        ),
        "table5": lambda: mint.table(
            [["gpt-small", 0.42, 12], ["gpt-large", 0.57, 48]], columns=["model", "score", "latency"], units={"latency": "ms"}
        ),
        "relate5": lambda: mint.relate([0.5, 1, 2, 4, 8], [61, 66, 70, 74, 77], x_label="Params (B)", y_label="Score"),
        "change5": lambda: mint.change({"recall": 0.71, "precision": 0.88}, {"recall": 0.83, "precision": 0.86}, label="Score"),
    }[form]()


# (form, takeaway, contradicted?)
CASES: list[tuple[str, str, bool]] = [
    # compare: accuracies 0.71-0.84
    ("compare", "xl beats baseline by 13 points", False),
    ("compare", "xl is 1.18x as accurate as baseline", False),
    ("compare", "xl reaches 84% accuracy, 18% above baseline", False),
    ("compare", "xl is 3x more accurate than baseline", True),
    ("compare", "baseline is most accurate at 0.95", True),
    ("compare", "xl beats baseline by 40 points", True),
    ("compare", "large improves on small by 9 points", True),
    ("compare", "xl is 25% more accurate than baseline", True),
    # compare: latency in ms
    ("compare_ms", "Checkout p99 is 4x search", False),
    ("compare_ms", "Checkout's p99 hits 1,840 ms", False),
    ("compare_ms", "Checkout p99 is 8x search", True),
    ("compare_ms", "Checkout's p99 is 2.1 s", True),
    # trend: two loss curves over six epochs
    ("trend", "Sparse loss falls 60% from epoch 1 to 6", False),
    ("trend", "Sparse ends at 0.80, 0.16 below dense", False),
    ("trend", "Dense loss falls from 2.0 to 0.96 over six epochs", False),
    ("trend", "Sparse loss falls 85% from epoch 1 to 6", True),
    ("trend", "Sparse ends 0.40 below dense", True),
    ("trend", "Dense loss falls from 2.0 to 0.75 over six epochs", True),
    # distribution: latency before/after (medians 455 and 345 ms)
    ("distribution", "The new flow cuts median latency by 110 ms", False),
    ("distribution", "After the change, median latency is 345 ms", False),
    ("distribution", "Median latency drops 24% after the change", False),
    ("distribution", "The new flow cuts median latency by 200 ms", True),
    ("distribution", "Median latency drops 50% after the change", True),
    ("distribution", "After the change, median latency is 290 ms", True),
    # share: build stages (1,175 s in all)
    ("share", "Compile and tests take 68% of the build", False),
    ("share", "Compile takes 412 s of the 1,175 s build", False),
    ("share", "Compile is 2.6x the image push", False),
    ("share", "Compile alone takes 50% of the build", True),
    ("share", "The top three stages take 95% of the build", True),
    ("share", "Compile takes 520 s of the build", True),
    # forest: odds ratios against 1
    ("forest", "Smoking more than doubles the odds (OR 2.4)", False),
    ("forest", "Exercise cuts the odds by 30%", False),
    ("forest", "Smoking carries 1.5x the odds of obesity", False),
    ("forest", "Smoking triples the odds (OR 3.1)", True),
    ("forest", "Exercise cuts the odds by 60%", True),
    ("forest", "Smoking carries 4x the odds of obesity", True),
    # table: accuracy and cost per model
    ("table", "A leads on accuracy at 0.82", False),
    ("table", "A costs 20% more than B", False),
    ("table", "C is 6x cheaper than B", False),
    ("table", "A costs 50% more than B", True),
    ("table", "C is 20x cheaper than B", True),
    ("table", "B scores 0.88", True),
    # change: benchmark accuracy before -> after (in %)
    ("change", "The new model gains 50 points on AIME", False),
    ("change", "GPQA rises from 60% to 72%", False),
    ("change", "MMLU improves 5% relative to before", False),
    ("change", "The new model gains 30 points on AIME", True),
    ("change", "GPQA rises from 60% to 79%", True),
    ("change", "MMLU improves 15% relative to before", True),
    # relate: response vs dose
    ("relate", "Response spans 2.1 to 16.2 across doses", False),
    ("relate", "The top-dose response (16.2) is 7.7x the lowest", False),
    ("relate", "Response climbs about 2 units per dose step", False),
    ("relate", "Response peaks at 18.5", True),
    ("relate", "The top-dose response is 12x the lowest", True),
    ("relate", "Response rises 3.5 per unit of dose", True),
]

# Four later sets, each written before its first run. Their first runs found 2 + 2 + 5 + 1
# misses (sets 2-5); the engine was fixed for each cause and they are kept as regressions.
MORE_CASES: list[tuple[str, str, bool]] = [
    ("compare2", "ours leads beta by 6.5 points", False),
    ("compare2", "ours passes 78% of tasks", False),
    ("compare2", "ours leads alpha by 12 points", True),
    ("compare2", "ours is 1.5x alpha", True),
    ("trend2", "Revenue more than tripled since 2019, reaching 3.9 in 2024", False),
    ("trend2", "Revenue grew 225% over the period", False),
    ("trend2", "Revenue grew 150% over the period", True),
    ("trend2", "Revenue reached 4.6 in 2024", True),
    ("distribution2", "Treated plots yield 1.9 t/ha more at the median", False),
    ("distribution2", "The treated median is 8.1 t/ha", False),
    ("distribution2", "Treated plots yield 3.2 t/ha more at the median", True),
    ("distribution2", "Treatment lifts median yield by 55%", True),
    ("share2", "Search brings 45% of traffic", False),
    ("share2", "Search and social together bring 70% of visits", False),
    ("share2", "Email brings 35% of traffic", True),
    ("share2", "Search brings 3x the traffic of email", True),
    ("forest2", "Drug A cuts the hazard by 38%", False),
    ("forest2", "Drug C raises the hazard by 10%", False),
    ("forest2", "Drug A cuts the hazard by 62%", True),
    ("forest2", "Drug B cuts the hazard by 30%", True),
    ("table2", "r2 is the fastest run at 9.8 s", False),
    ("table2", "r3 takes 1.5x as long as r2", False),
    ("table2", "r2 is the fastest run at 8.1 s", True),
    ("table2", "r1 uses 4.1 GB of memory", True),
    ("change2", "North orders rise 25% after the campaign", False),
    ("change2", "East gains 20 orders", False),
    ("change2", "South orders rise 10% after the campaign", True),
    ("change2", "East gains 45 orders", True),
    ("relate2", "Throughput reaches 11.0 at batch size 50", False),
    ("relate2", "Throughput grows 3.7x from batch 10 to 50", False),
    ("relate2", "Throughput reaches 14.0 at batch size 50", True),
    ("relate2", "Throughput grows 6x from batch 10 to 50", True),
    ("compare3", "v3 builds in 150 s, 90 s faster than v1", False),
    ("compare3", "v3 cuts build time 37.5% versus v1", False),
    ("compare3", "v3 builds in 150 s, 120 s faster than v1", True),
    ("compare3", "v2 is 1.8x faster than v1", True),
    ("trend3", "API p95 latency more than doubles, from 120 ms to 300 ms", False),
    ("trend3", "API latency rises 150% over five releases", False),
    ("trend3", "API latency rises 250% over five releases", True),
    ("trend3", "API p95 ends at 340 ms", True),
    ("distribution3", "Median F1 is 0.68 across seeds", False),
    ("distribution3", "F1 ranges from 0.61 to 0.75", False),
    ("distribution3", "Median F1 is 0.72 across seeds", True),
    ("distribution3", "F1 ranges from 0.61 to 0.85", True),
    ("share3", "Compute is 55% of cloud spend", False),
    ("share3", "Storage and network together are 37% of spend", False),
    ("share3", "Compute is 70% of cloud spend", True),
    ("share3", "Network costs 3x storage", True),
    ("forest3", "Site 1 shows an 80% higher risk", False),
    ("forest3", "Site 1's risk ratio (1.8) is twice site 3's", False),
    ("forest3", "Site 2 shows an 80% higher risk", True),
    ("forest3", "Site 3 cuts risk by 25%", True),
    ("table3", "Qwen leads MMLU at 74.9", False),
    ("table3", "Qwen beats Mistral by 5.2 points on GSM8K", False),
    ("table3", "Qwen leads MMLU at 79.4", True),
    ("table3", "Qwen beats Mistral by 9.5 points on GSM8K", True),
    ("change3", "App users grow 55% while web slips", False),
    ("change3", "App users grow 35% while web slips", True),
    ("relate3", "Throughput scales 16.2x from 1 to 16 GPUs", False),
    ("relate3", "Throughput scales 25x from 1 to 16 GPUs", True),
    ("compare4", "RAG plus fine-tuning lifts accuracy to 0.78 (+16 points) at 2.9x the cost", False),
    ("compare4", "RAG plus fine-tuning lifts accuracy to 0.78 (+21 points) at 2.9x the cost", True),
    ("compare4", "RAG plus fine-tuning lifts accuracy to 0.78 (+16 points) at 4x the cost", True),
    ("trend4", "Validation loss bottoms out at 1.6 around epoch 4-5 while train loss keeps falling to 1.0", False),
    ("trend4", "Validation loss bottoms out at 1.3 while train loss keeps falling to 1.0", True),
    ("trend4", "By epoch 7 the train/val gap reaches 0.7", False),
    ("trend4", "By epoch 7 the train/val gap reaches 1.2", True),
    ("share4", "Python and TypeScript account for 75% of repos", False),
    ("share4", "Python and Rust account for 75% of repos", True),
    ("share4", "Python has 3.2x as many repos as Rust", False),
    ("share4", "Python has 4.8x as many repos as Rust", True),
    ("change4", "Caching cuts p99 latency by 260 ms (43%)", False),
    ("change4", "Caching cuts p99 latency by 260 ms (74%)", True),
    ("change4", "p50 barely moves, from 82 ms to 74 ms", False),
    ("change4", "p50 barely moves, from 82 ms to 79 ms", True),
    ("distribution4", "v2 halves the tail: only 0% of requests exceed 20 ms vs 40% for v1", False),
    ("distribution4", "v2 halves the tail: only 0% of requests exceed 20 ms vs 30% for v1", True),
    ("distribution4", "v2's median is 12 ms, 5 ms below v1", False),
    ("distribution4", "v2's median is 12 ms, 8 ms below v1", True),
    ("distribution4", "v2's median is 12 ms, 4.5 ms below v1", True),
    ("compare5", "Caching brings startup down to 45 ms, 53x faster than a cold start", False),
    ("compare5", "A warm start takes 0.31 s", False),
    ("compare5", "A warm start takes 0.52 s", True),
    ("compare5", "Caching brings startup down to 45 ms, 9x faster than a cold start", True),
    ("trend5", "Downloads quadrupled from 1.2k in January to 4.8k in June", False),
    ("trend5", "Downloads grew 300% from January to June", False),
    ("trend5", "Downloads grew 400% from January to June", True),
    ("trend5", "June downloads hit 5.6k", True),
    ("distribution5", "Long prompts produce a median of 1,200 tokens, 6x the short ones", False),
    ("distribution5", "Long prompts produce a median of 1,500 tokens, 6x the short ones", True),
    ("distribution5", "Long prompts produce a median of 1,200 tokens, 10x the short ones", True),
    ("share5", "Ads still make up 62% of revenue", False),
    ("share5", "Subscriptions bring in 28%, nearly 3x licensing", False),
    ("share5", "Subscriptions bring in 38% of revenue", True),
    ("forest5", "Model C improves accuracy by 0.21 over the reference", False),
    ("forest5", "Model C improves accuracy by 0.31 over the reference", True),
    ("table5", "The large model scores 0.57 but is 4x slower", False),
    ("table5", "The large model scores 0.57 but is 6x slower", True),
    ("relate5", "Going from 0.5B to 8B parameters lifts the score from 61 to 77", False),
    ("relate5", "Going from 0.5B to 8B parameters lifts the score from 61 to 84", True),
    ("change5", "Recall jumps 12 points while precision dips 2", False),
    ("change5", "Recall jumps 21 points while precision dips 2", True),
]


def _blocking(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in issues if i.get("blocks_ship")]


@pytest.mark.parametrize(
    ("form", "takeaway", "contradicted"), [*CASES, *MORE_CASES], ids=[c[1] for c in [*CASES, *MORE_CASES]]
)
def test_adversarial_claims(form: str, takeaway: str, contradicted: bool) -> None:
    built = _panel(form)
    issues = audit_epistemic(takeaway, built if isinstance(built, dict) else {"a": built})
    assert all("blocks_ship" in i for i in issues)
    blocking = _blocking(issues)
    if contradicted:
        assert blocking, f"false pass: {takeaway!r} -> {issues}"
        assert all(i["rule"] == "claim_number_mismatch" and i["severity"] == "error" for i in blocking)
        assert "the closest is" in blocking[0]["message"]
    else:
        assert not blocking, f"false block: {takeaway!r} -> {blocking}"


def test_adversarial_set_is_balanced_and_covers_every_form() -> None:
    forms = {f.split("_")[0] for f, _, _ in CASES}
    assert forms == {"compare", "trend", "change", "distribution", "share", "forest", "table", "relate"}
    true_n = sum(1 for *_, bad in CASES if not bad)
    assert len(CASES) >= 40 and abs(true_n - len(CASES) / 2) <= len(CASES) * 0.1


@pytest.mark.parametrize(
    ("takeaway", "closest"),
    [
        ("xl is 3x more accurate than baseline", "1.18×"),
        ("baseline is most accurate at 0.95", "baseline = 0.71"),
        ("xl beats baseline by 40 points", "13 points"),
    ],
)
def test_explain_blocks_ship_and_names_closest_value(takeaway: str, closest: str) -> None:
    exp = mint.explain(takeaway, mint.compare(ACC, title="Accuracy", label="Accuracy"))
    assert exp.ship is False
    hits = [i for i in exp.issues if i["rule"] == "claim_number_mismatch"]
    assert hits and hits[0]["blocks_ship"] is True
    assert closest in hits[0]["message"]


def test_hedged_and_bounded_numbers_never_block() -> None:
    panel = mint.compare({"drug": 2.0, "ctrl": 1.0}, label="Potency")
    # within 25%: silent
    assert audit_epistemic("The drug is roughly 2.3x as potent as control", {"a": panel}) == []
    # beyond 25%: a warning that does not block
    issues = audit_epistemic("The drug is roughly 5x as potent as control", {"a": panel})
    assert [i["rule"] for i in issues] == ["claim_number_mismatch"]
    assert issues[0]["severity"] == "warning" and issues[0]["blocks_ship"] is False
    assert "roughly 5x" in issues[0]["message"]
    bound = audit_epistemic("Over 80% of runs pass", {"a": mint.compare({"pass": 30.0, "fail": 70.0}, label="Runs")})
    assert not _blocking(bound)


def test_unverified_numbers_are_advisory() -> None:
    issues = audit_epistemic(
        "xl wins 3 domains at 0.84",
        {"a": mint.compare(ACC, label="Accuracy")},
    )
    assert [i["rule"] for i in issues] == ["claim_number_unverified"]
    assert issues[0]["blocks_ship"] is False and "'3'" in issues[0]["message"]
    custom = audit_epistemic(
        "The diagram shows a 50% drop",
        {"a": mint.custom(lambda ax: ax.plot([0, 1], [100, 99]), title="Custom")},
    )
    assert [i["rule"] for i in custom] == ["claim_number_unverified"]
    exp = mint.explain("xl wins 3 domains at 0.84", mint.compare(ACC, title="Accuracy", label="Accuracy"))
    assert exp.ship is True
    assert any(i["rule"] == "claim_number_unverified" for i in exp.advisories)
    assert not any(i["rule"] == "claim_number_unverified" for i in exp.issues)


@pytest.mark.parametrize(
    ("claim", "text", "candidate", "expected"),
    [
        (0.84, "0.84", 0.845, True),
        (0.84, "0.84", 0.83, False),  # no absolute or 2% slack on a precisely printed number
        (91.4, "91.4%", 91.45, True),
        (91.4, "91.4%", 91.5, False),
        (3.0, "3x", 1.18, False),
        (1200.0, "1,200 ms", 1214.0, True),  # coarse: 2% relative
        (1840.0, "1,840", 1838.6, True),
        (79.0, "79%", 80.0, False),
    ],
)
def test_claim_close_follows_printed_precision(claim: float, text: str, candidate: float, expected: bool) -> None:
    assert claim_close(claim, text, candidate) is expected


@pytest.mark.parametrize(
    "takeaway", ["BX-204 inhibits the kinase near 10 nM", "BX-204 inhibits the kinase at 30 nM"]
)
def test_number_in_a_unit_the_panel_does_not_measure_is_unverified(takeaway: str) -> None:
    # The facts state "−30 points vs Legal"; a concentration is neither matched against
    # nor contradicted by a unitless difference on a "%" panel.
    panel = mint.compare({"Support": 42.0, "Legal": 72.0, "Sales": 54.0}, unit="%")
    issues = audit_epistemic(takeaway, {"a": panel})
    assert [i["rule"] for i in issues] == ["claim_number_unverified"]


def _p99() -> Any:
    return mint.compare(
        {"checkout": 1840, "search": 460, "auth": 310, "billing": 290},
        highlight="checkout",
        baseline="auth",
        unit="ms",
        label="p99 latency",
    )


def _frontier() -> Any:
    return mint.relate(
        [0.8, 1.5, 2.4, 4.0, 7.5, 12.0, 18.0, 26.0],
        [64.0, 72.5, 79.0, 86.2, 89.5, 91.2, 92.0, 92.3],
        x_label="Cost ($/1M tok)",
        y_label="Accuracy (%)",
        names=["Tiny", "Small", "Base", "Sweet", "Mid", "Large", "XL", "XXL"],
        highlight=["Sweet"],
    )


def _trace() -> Any:
    rows = [
        {"stage": "plan", "t0": 0.0, "t1": 2.4, "actor": "coordinator"},
        {"stage": "search", "t0": 2.4, "t1": 6.8, "actor": "worker"},
        {"stage": "fetch", "t0": 2.4, "t1": 9.1, "actor": "worker"},
        {"stage": "synthesize", "t0": 9.1, "t1": 12.0, "actor": "coordinator"},
    ]
    return mint.timeline(rows, name="stage", start="t0", end="t1", group="actor", unit="s")


@pytest.mark.parametrize(
    ("build", "takeaway", "contradicted"),
    [
        # An item's own value matches when the clause names the item anywhere, even if
        # another named item sits nearer the number.
        (_p99, "Checkout p99 is 4x slower than search at 1,840 ms", False),
        (_p99, "Checkout p99 is 4x slower than search at 1,480 ms", True),
        (_p99, "Checkout p99 is 4x slower than search at 2,100 ms", True),
        (_p99, "Billing sits at 310 ms", True),  # auth's value, not billing's
        # "N% of the top <measure>": the named item's value over the measure's maximum.
        (_frontier, "Sweet captures 93% of top accuracy inside the budget zone", False),
        (_frontier, "Sweet captures 83% of top accuracy inside the budget zone", True),
        (_frontier, "Sweet captures 99% of top accuracy inside the budget zone", True),
        (_frontier, "Tiny captures 93% of top accuracy inside the budget zone", True),  # Sweet's share
        # A group's claim matches its members' durations, its span and its busy time.
        (_trace, "Parallel worker stages run concurrently for 6.7 s of the 12 s trace", False),
        (_trace, "Parallel worker stages run concurrently for 7.6 s of the 12 s trace", True),
        (_trace, "Parallel worker stages run concurrently for 8.2 s of the 12 s trace", True),
        (_trace, "Coordinator stages run for 6.7 s of the 12 s trace", True),  # the worker's span
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_own_values_extremes_and_groups(build: Any, takeaway: str, contradicted: bool) -> None:
    blocking = _blocking(audit_epistemic(takeaway, {"a": build()}))
    assert bool(blocking) is contradicted, f"{takeaway!r} -> {blocking}"
