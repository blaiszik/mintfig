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
CASES: list[tuple[str, str, bool, str]] = [
    # compare: accuracies 0.71-0.84
    ("compare", "xl beats baseline by 13 points", False, "pass"),
    ("compare", "xl is 1.18x as accurate as baseline", False, "pass"),
    ("compare", "xl reaches 84% accuracy, 18% above baseline", False, "unverified"),
    ("compare", "xl is 3x more accurate than baseline", True, "block"),
    ("compare", "baseline is most accurate at 0.95", True, "block"),
    ("compare", "xl beats baseline by 40 points", True, "block"),
    ("compare", "large improves on small by 9 points", True, "block"),
    ("compare", "xl is 25% more accurate than baseline", True, "block"),
    # compare: latency in ms
    ("compare_ms", "Checkout p99 is 4x search", False, "pass"),
    ("compare_ms", "Checkout's p99 hits 1,840 ms", False, "pass"),
    ("compare_ms", "Checkout p99 is 8x search", True, "block"),
    ("compare_ms", "Checkout's p99 is 2.1 s", True, "block"),
    # trend: two loss curves over six epochs
    ("trend", "Sparse loss falls 60% from epoch 1 to 6", False, "pass"),
    ("trend", "Sparse ends at 0.80, 0.16 below dense", False, "unverified"),
    ("trend", "Dense loss falls from 2.0 to 0.96 over six epochs", False, "pass"),
    ("trend", "Sparse loss falls 85% from epoch 1 to 6", True, "block"),
    ("trend", "Sparse ends 0.40 below dense", True, "block"),
    ("trend", "Dense loss falls from 2.0 to 0.75 over six epochs", True, "block"),
    # distribution: latency before/after (medians 455 and 345 ms)
    ("distribution", "The new flow cuts median latency by 110 ms", False, "unverified"),
    ("distribution", "After the change, median latency is 345 ms", False, "unverified"),
    ("distribution", "Median latency drops 24% after the change", False, "unverified"),
    ("distribution", "The new flow cuts median latency by 200 ms", True, "unverified"),
    ("distribution", "Median latency drops 50% after the change", True, "unverified"),
    ("distribution", "After the change, median latency is 290 ms", True, "unverified"),
    # share: build stages (1,175 s in all)
    ("share", "Compile and tests take 68% of the build", False, "pass"),
    ("share", "Compile takes 412 s of the 1,175 s build", False, "pass"),
    ("share", "Compile is 2.6x the image push", False, "pass"),
    ("share", "Compile alone takes 50% of the build", True, "block"),
    ("share", "The top three stages take 95% of the build", True, "unverified"),
    ("share", "Compile takes 520 s of the build", True, "block"),
    # forest: odds ratios against 1
    ("forest", "Smoking more than doubles the odds (OR 2.4)", False, "pass"),
    ("forest", "Exercise cuts the odds by 30%", False, "pass"),
    ("forest", "Smoking carries 1.5x the odds of obesity", False, "pass"),
    ("forest", "Smoking triples the odds (OR 3.1)", True, "block"),
    ("forest", "Exercise cuts the odds by 60%", True, "block"),
    ("forest", "Smoking carries 4x the odds of obesity", True, "block"),
    # table: accuracy and cost per model
    ("table", "A leads on accuracy at 0.82", False, "pass"),
    ("table", "A costs 20% more than B", False, "pass"),
    ("table", "C is 6x cheaper than B", False, "pass"),
    ("table", "A costs 50% more than B", True, "unverified"),
    ("table", "C is 20x cheaper than B", True, "unverified"),
    ("table", "B scores 0.88", True, "unverified"),
    # change: benchmark accuracy before -> after (in %)
    ("change", "The new model gains 50 points on AIME", False, "pass"),
    ("change", "GPQA rises from 60% to 72%", False, "pass"),
    ("change", "MMLU improves 5% relative to before", False, "pass"),
    ("change", "The new model gains 30 points on AIME", True, "block"),
    ("change", "GPQA rises from 60% to 79%", True, "block"),
    ("change", "MMLU improves 15% relative to before", True, "block"),
    # relate: response vs dose
    ("relate", "Response spans 2.1 to 16.2 across doses", False, "pass"),
    ("relate", "The top-dose response (16.2) is 7.7x the lowest", False, "unverified"),
    ("relate", "Response climbs about 2 units per dose step", False, "pass"),
    ("relate", "Response peaks at 18.5", True, "block"),
    ("relate", "The top-dose response is 12x the lowest", True, "unverified"),
    ("relate", "Response rises 3.5 per unit of dose", True, "unverified"),
]

# Four later sets, each written before its first run. Their first runs found 2 + 2 + 5 + 1
# misses (sets 2-5); the engine was fixed for each cause and they are kept as regressions.
MORE_CASES: list[tuple[str, str, bool, str]] = [
    ("compare2", "ours leads beta by 6.5 points", False, "pass"),
    ("compare2", "ours passes 78% of tasks", False, "pass"),
    ("compare2", "ours leads alpha by 12 points", True, "block"),
    ("compare2", "ours is 1.5x alpha", True, "block"),
    ("trend2", "Revenue more than tripled since 2019, reaching 3.9 in 2024", False, "pass"),
    ("trend2", "Revenue grew 225% over the period", False, "pass"),
    ("trend2", "Revenue grew 150% over the period", True, "block"),
    ("trend2", "Revenue reached 4.6 in 2024", True, "unverified"),
    ("distribution2", "Treated plots yield 1.9 t/ha more at the median", False, "unverified"),
    ("distribution2", "The treated median is 8.1 t/ha", False, "pass"),
    ("distribution2", "Treated plots yield 3.2 t/ha more at the median", True, "unverified"),
    ("distribution2", "Treatment lifts median yield by 55%", True, "unverified"),
    ("share2", "Search brings 45% of traffic", False, "pass"),
    ("share2", "Search and social together bring 70% of visits", False, "pass"),
    ("share2", "Email brings 35% of traffic", True, "block"),
    ("share2", "Search brings 3x the traffic of email", True, "block"),
    ("forest2", "Drug A cuts the hazard by 38%", False, "pass"),
    ("forest2", "Drug C raises the hazard by 10%", False, "pass"),
    ("forest2", "Drug A cuts the hazard by 62%", True, "block"),
    ("forest2", "Drug B cuts the hazard by 30%", True, "block"),
    ("table2", "r2 is the fastest run at 9.8 s", False, "pass"),
    ("table2", "r3 takes 1.5x as long as r2", False, "pass"),
    ("table2", "r2 is the fastest run at 8.1 s", True, "block"),
    ("table2", "r1 uses 4.1 GB of memory", True, "block"),
    ("change2", "North orders rise 25% after the campaign", False, "pass"),
    ("change2", "East gains 20 orders", False, "pass"),
    ("change2", "South orders rise 10% after the campaign", True, "block"),
    ("change2", "East gains 45 orders", True, "block"),
    ("relate2", "Throughput reaches 11.0 at batch size 50", False, "pass"),
    ("relate2", "Throughput grows 3.7x from batch 10 to 50", False, "unverified"),
    ("relate2", "Throughput reaches 14.0 at batch size 50", True, "unverified"),
    ("relate2", "Throughput grows 6x from batch 10 to 50", True, "unverified"),
    ("compare3", "v3 builds in 150 s, 90 s faster than v1", False, "unverified"),
    ("compare3", "v3 cuts build time 37.5% versus v1", False, "pass"),
    ("compare3", "v3 builds in 150 s, 120 s faster than v1", True, "unverified"),
    ("compare3", "v2 is 1.8x faster than v1", True, "block"),
    ("trend3", "API p95 latency more than doubles, from 120 ms to 300 ms", False, "pass"),
    ("trend3", "API latency rises 150% over five releases", False, "pass"),
    ("trend3", "API latency rises 250% over five releases", True, "block"),
    ("trend3", "API p95 ends at 340 ms", True, "block"),
    ("distribution3", "Median F1 is 0.68 across seeds", False, "pass"),
    ("distribution3", "F1 ranges from 0.61 to 0.75", False, "pass"),
    ("distribution3", "Median F1 is 0.72 across seeds", True, "block"),
    ("distribution3", "F1 ranges from 0.61 to 0.85", True, "unverified"),
    ("share3", "Compute is 55% of cloud spend", False, "pass"),
    ("share3", "Storage and network together are 37% of spend", False, "pass"),
    ("share3", "Compute is 70% of cloud spend", True, "block"),
    ("share3", "Network costs 3x storage", True, "block"),
    ("forest3", "Site 1 shows an 80% higher risk", False, "pass"),
    ("forest3", "Site 1's risk ratio (1.8) is twice site 3's", False, "unverified"),
    ("forest3", "Site 2 shows an 80% higher risk", True, "block"),
    ("forest3", "Site 3 cuts risk by 25%", True, "block"),
    ("table3", "Qwen leads MMLU at 74.9", False, "pass"),
    ("table3", "Qwen beats Mistral by 5.2 points on GSM8K", False, "pass"),
    ("table3", "Qwen leads MMLU at 79.4", True, "block"),
    ("table3", "Qwen beats Mistral by 9.5 points on GSM8K", True, "unverified"),
    ("change3", "App users grow 55% while web slips", False, "pass"),
    ("change3", "App users grow 35% while web slips", True, "block"),
    ("relate3", "Throughput scales 16.2x from 1 to 16 GPUs", False, "unverified"),
    ("relate3", "Throughput scales 25x from 1 to 16 GPUs", True, "unverified"),
    ("compare4", "RAG plus fine-tuning lifts accuracy to 0.78 (+16 points) at 2.9x the cost", False, "unverified"),
    ("compare4", "RAG plus fine-tuning lifts accuracy to 0.78 (+21 points) at 2.9x the cost", True, "unverified"),
    ("compare4", "RAG plus fine-tuning lifts accuracy to 0.78 (+16 points) at 4x the cost", True, "unverified"),
    ("trend4", "Validation loss bottoms out at 1.6 around epoch 4-5 while train loss keeps falling to 1.0", False, "pass"),
    ("trend4", "Validation loss bottoms out at 1.3 while train loss keeps falling to 1.0", True, "unverified"),
    ("trend4", "By epoch 7 the train/val gap reaches 0.7", False, "pass"),
    ("trend4", "By epoch 7 the train/val gap reaches 1.2", True, "unverified"),
    ("share4", "Python and TypeScript account for 75% of repos", False, "pass"),
    ("share4", "Python and Rust account for 75% of repos", True, "block"),
    ("share4", "Python has 3.2x as many repos as Rust", False, "pass"),
    ("share4", "Python has 4.8x as many repos as Rust", True, "block"),
    ("change4", "Caching cuts p99 latency by 260 ms (43%)", False, "pass"),
    ("change4", "Caching cuts p99 latency by 260 ms (74%)", True, "block"),
    ("change4", "p50 barely moves, from 82 ms to 74 ms", False, "unverified"),
    ("change4", "p50 barely moves, from 82 ms to 79 ms", True, "unverified"),
    ("distribution4", "v2 halves the tail: only 0% of requests exceed 20 ms vs 40% for v1", False, "unverified"),
    ("distribution4", "v2 halves the tail: only 0% of requests exceed 20 ms vs 30% for v1", True, "unverified"),
    ("distribution4", "v2's median is 12 ms, 5 ms below v1", False, "unverified"),
    ("distribution4", "v2's median is 12 ms, 8 ms below v1", True, "unverified"),
    ("distribution4", "v2's median is 12 ms, 4.5 ms below v1", True, "unverified"),
    ("compare5", "Caching brings startup down to 45 ms, 53x faster than a cold start", False, "unverified"),
    ("compare5", "A warm start takes 0.31 s", False, "pass"),
    ("compare5", "A warm start takes 0.52 s", True, "block"),
    ("compare5", "Caching brings startup down to 45 ms, 9x faster than a cold start", True, "unverified"),
    ("trend5", "Downloads quadrupled from 1.2k in January to 4.8k in June", False, "pass"),
    ("trend5", "Downloads grew 300% from January to June", False, "pass"),
    ("trend5", "Downloads grew 400% from January to June", True, "block"),
    ("trend5", "June downloads hit 5.6k", True, "unverified"),
    ("distribution5", "Long prompts produce a median of 1,200 tokens, 6x the short ones", False, "unverified"),
    ("distribution5", "Long prompts produce a median of 1,500 tokens, 6x the short ones", True, "block"),
    ("distribution5", "Long prompts produce a median of 1,200 tokens, 10x the short ones", True, "unverified"),
    ("share5", "Ads still make up 62% of revenue", False, "pass"),
    ("share5", "Subscriptions bring in 28%, nearly 3x licensing", False, "unverified"),
    ("share5", "Subscriptions bring in 38% of revenue", True, "block"),
    ("forest5", "Model C improves accuracy by 0.21 over the reference", False, "pass"),
    ("forest5", "Model C improves accuracy by 0.31 over the reference", True, "block"),
    ("table5", "The large model scores 0.57 but is 4x slower", False, "unverified"),
    ("table5", "The large model scores 0.57 but is 6x slower", True, "unverified"),
    ("relate5", "Going from 0.5B to 8B parameters lifts the score from 61 to 77", False, "pass"),
    ("relate5", "Going from 0.5B to 8B parameters lifts the score from 61 to 84", True, "unverified"),
    ("change5", "Recall jumps 12 points while precision dips 2", False, "pass"),
    ("change5", "Recall jumps 21 points while precision dips 2", True, "block"),
]


@pytest.fixture(autouse=True)
def _strict_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    # These cases pin the strict-mode verdicts (a bound contradiction blocks ship); the
    # default, where it is a non-blocking warning, is asserted alongside where it matters.
    monkeypatch.setenv("MINTFIG_STRICT_CLAIMS", "1")


def _blocking(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in issues if i.get("blocks_ship")]


def _verdict(issues: list[dict[str, Any]]) -> str:
    if _blocking(issues):
        return "block"
    return "unverified" if any(i["rule"] == "claim_number_unverified" for i in issues) else "pass"


@pytest.mark.parametrize(
    ("form", "takeaway", "contradicted", "expected"),
    [*CASES, *MORE_CASES],
    ids=[c[1] for c in [*CASES, *MORE_CASES]],
)
def test_adversarial_claims(form: str, takeaway: str, contradicted: bool, expected: str) -> None:
    built = _panel(form)
    issues = audit_epistemic(takeaway, built if isinstance(built, dict) else {"a": built})
    assert all("blocks_ship" in i for i in issues)
    assert _verdict(issues) == expected, f"{takeaway!r} -> {issues}"
    if expected == "block":
        assert contradicted, "only a number the data contradicts may block"
        blocking = _blocking(issues)
        assert all(i["rule"] == "claim_number_mismatch" and i["severity"] == "error" for i in blocking)
        assert "the closest is" in blocking[0]["message"]
    # Default mode: the same finding, reported as a warning that does not block.
    default = audit_epistemic(takeaway, built if isinstance(built, dict) else {"a": built}, strict_claims=False)
    assert not _blocking(default)
    warned = [i for i in default if i["rule"] == "claim_number_mismatch"]
    if expected == "block":
        assert warned and all(i["severity"] == "warning" for i in warned)
        assert "the closest is" in warned[0]["message"]
    else:
        assert not warned


def test_adversarial_set_is_balanced_and_covers_every_form() -> None:
    forms = {f.split("_")[0] for f, *_ in CASES}
    assert forms == {"compare", "trend", "change", "distribution", "share", "forest", "table", "relate"}
    true_n = sum(1 for _, _, bad, _ in CASES if not bad)
    assert len(CASES) >= 40 and abs(true_n - len(CASES) / 2) <= len(CASES) * 0.1
    # a true statement never blocks; most contradicted ones are bound and do
    every = [*CASES, *MORE_CASES]
    assert not [t for _, t, bad, v in every if not bad and v == "block"]
    # under the bound-contradiction policy 49 of the 80 contradicted cases are bound and block
    assert sum(v == "block" for *_, v in every) >= 0.6 * sum(bad for _, _, bad, _ in every)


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


def test_hedged_and_bounded_numbers_block_only_beyond_their_tolerance() -> None:
    panel = mint.compare({"drug": 2.0, "control": 1.0}, label="Potency")
    # within 25%: silent
    assert audit_epistemic("The drug is roughly 2.3x as potent as control", {"a": panel}) == []
    # beyond 25%: the hedge does not buy a pass
    issues = audit_epistemic("The drug is roughly 5x as potent as control", {"a": panel})
    assert [(i["rule"], i["severity"], i["blocks_ship"]) for i in issues] == [("claim_number_mismatch", "error", True)]
    assert "roughly 5x" in issues[0]["message"] and "2×" in issues[0]["fix_hint"]
    assert "hedge" not in issues[0]["fix_hint"].lower()
    runs = {"a": mint.compare({"pass": 30.0, "fail": 70.0}, label="Runs")}
    # bounds are one-sided
    assert not _blocking(audit_epistemic("Over 60% of runs fail", runs))
    assert _blocking(audit_epistemic("Over 80% of runs fail", runs))
    assert not _blocking(audit_epistemic("Under 35% of runs pass", runs))
    assert _blocking(audit_epistemic("Under 25% of runs pass", runs))
    lat = {"a": mint.compare({"v1": 4.2, "v2": 3.1}, label="Latency", unit="ms")}
    assert not _blocking(audit_epistemic("v2 answers in under 5 ms", lat))
    assert _blocking(audit_epistemic("v2 answers in under 3 ms", lat))
    assert not _blocking(audit_epistemic("v2 is up to 1.4x faster than v1", lat))
    assert _blocking(audit_epistemic("v2 is up to 1.2x faster than v1", lat))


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
        # two items in the clause: the level is not bound to either, so a wrong one is unverified
        (_p99, "Checkout p99 is 4x slower than search at 1,480 ms", None),
        (_p99, "Checkout p99 is 4x slower than search at 2,100 ms", None),
        (_p99, "Billing sits at 310 ms", True),  # auth's value, not billing's
        # "N% of the top <measure>": the named item's value over the measure's maximum.
        (_frontier, "Sweet captures 93% of top accuracy inside the budget zone", False),
        (_frontier, "Sweet captures 83% of top accuracy inside the budget zone", True),
        (_frontier, "Sweet captures 99% of top accuracy inside the budget zone", True),
        (_frontier, "Tiny captures 93% of top accuracy inside the budget zone", True),  # Sweet's share
        # A group's claim matches its members' durations, its span and its busy time.
        (_trace, "Parallel worker stages run concurrently for 6.7 s of the 12 s trace", False),
        # a group holds several durations (members, span, busy time): a wrong one is unverified
        (_trace, "Parallel worker stages run concurrently for 7.6 s of the 12 s trace", None),
        (_trace, "Parallel worker stages run concurrently for 8.2 s of the 12 s trace", None),
        (_trace, "Coordinator stages run for 6.7 s of the 12 s trace", None),  # the worker's span
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_own_values_extremes_and_groups(build: Any, takeaway: str, contradicted: bool | None) -> None:
    issues = audit_epistemic(takeaway, {"a": build()})
    if contradicted is None:
        assert _verdict(issues) == "unverified", issues
        return
    blocking = _blocking(issues)
    assert bool(blocking) is contradicted, f"{takeaway!r} -> {blocking}"


# --------------------------------------------------------------------------- #
# Causes found replaying real agent headlines (evals/claim_check), each with a
# near miss. "unverified" = advisory only, never blocks: under the bound-contradiction
# policy a near miss blocks only when the clause names the item it is about.
# --------------------------------------------------------------------------- #


def _alloys() -> Any:
    xs = [0.10, 0.20, 0.30, 0.40, 0.50, 0.15, 0.25, 0.35, 0.45, 0.55]
    ys = [105.0, 140.0, 160.0, 205.0, 230.0, 90.0, 130.0, 120.0, 175.0, 160.0]
    return mint.relate(xs, ys, groups=["Cu-Zn"] * 5 + ["Al-Mg"] * 5, x_label="d^-1/2", y_label="Yield (MPa)")


def _log2fc() -> Any:
    return mint.compare({"CDKN1A": 2.81, "MDM2": 1.62, "MYC": -1.36}, label="log2 fold change, drug vs vehicle")


def _rss() -> Any:
    return mint.distribution(
        {"main": [694.1, 677.6, 685.7, 673.3, 672.5, 691.7], "arena": [411.2, 393.7, 405.5, 408.9, 416.2, 409.6]},
        label="Peak RSS",
        unit="MB",
    )


def _nps() -> Any:
    return mint.distribution({"active": [80.0, 84.0, 86.0, 90.0], "churned": [30.0, 34.0, 40.0, 42.0]}, label="NPS score")


def _spectra() -> Any:
    x = [500, 510, 520, 530, 540, 550, 560]
    return mint.trend(
        x,
        {"reference": [0.2, 0.6, 0.95, 0.6, 0.3, 0.1, 0.05], "annealed": [0.1, 0.2, 0.4, 0.6, 0.83, 0.5, 0.2]},
        label="Absorbance",
        x_label="Wavelength (nm)",
    )


def _calibration() -> Any:
    return {
        "a": mint.compare({"uncalibrated": 0.118, "temp scaled": 0.017}, label="ECE", title="Expected calibration error"),
    }


def _failures() -> Any:
    return mint.share({"timeouts": 31.0, "auth expired": 22.0, "rate limit": 27.0, "other": 20.0}, label="Failures")


def _kinetics() -> Any:
    return mint.trend([1, 2, 5, 10, 25, 50], {"E142A": [1.8, 3.1, 7.4, 14.6, 24.2, 32.0]}, label="Velocity",
                      x_label="Substrate (µM)", title="Km: 5.8 vs 21.2 µM")


def _ablation_ms() -> Any:
    return mint.compare({"full": 412.0, "no reranker": 291.0}, label="p50 latency", unit="ms")


@pytest.mark.parametrize(
    ("build", "takeaway", "expected"),
    [
        # R² is the square of the per-group r the panel computes
        (_alloys, "Cu-Zn fits best (R² 0.99)", "pass"),
        (_alloys, "Cu-Zn fits best (R² 0.70)", "block"),
        # a quantity the figure never names is unverified, one it plots is checked
        (lambda: _calibration()["a"], "Temperature scaling cuts ECE to 0.017 at the same AUROC of 0.91", "unverified"),
        (lambda: _calibration()["a"], "Temperature scaling cuts ECE to 0.025", "unverified"),
        # context numbers: a window, a normalising base, a design count, a rejected number
        (_ablation_ms, "Dropping the reranker saves 121 ms over the 24 h window", "pass"),
        (_ablation_ms, "Dropping the reranker saves 121 ms per 50,000 requests", "pass"),
        (_ablation_ms, "Across 8 parallel workers, dropping the reranker saves 121 ms", "pass"),
        (_ablation_ms, "Dropping the reranker saves 150 ms per 50,000 requests", "unverified"),
        (_failures, "Timeouts are 31% of failures, not 42%", "pass"),
        (_failures, "Timeouts are 42% of failures", "block"),
        # "683 to 409 MB": the first number takes the second's unit
        (_rss, "The arena allocator cuts mean peak memory 40%, 682 to 408 MB", "pass"),
        (_rss, "The arena allocator cuts mean peak memory 40%, 720 to 408 MB", "unverified"),
        # "peak" names the measure (Peak RSS), not the statistic
        (_rss, "Main uses 682 MB of peak memory on average", "pass"),
        (_rss, "Main uses 650 MB of peak memory on average", "block"),
        # on a log2 panel a fold is 2**value
        (_log2fc, "CDKN1A rises 7x", "pass"),
        (_log2fc, "CDKN1A rises 9x", "block"),
        # a pooled statistic over all groups
        (_nps, "Active accounts average 85.0 but all 8 accounts average 60.8", "pass"),
        (_nps, "Active accounts average 85.0 but all 8 accounts average 70.0", "unverified"),
        # a peak shift is a difference of x positions
        (_spectra, "Annealing shifts the absorption peak by 20 nm", "pass"),
        (_spectra, "Annealing shifts the absorption peak by 40 nm", "unverified"),
        # a value truncated rather than rounded is still the value
        (_log2fc, "CDKN1A rises 7.0x while MDM2 rises 3.0x", "pass"),
        (_log2fc, "MDM2 rises 2.9x", "block"),
        # a number the panel prints in its own title but does not plot is unverified
        (_kinetics, "E142A raises Km to 21.2 µM", "unverified"),
        (_kinetics, "E142A reaches 32.0 at 50 µM substrate", "pass"),
        (_kinetics, "E142A reaches 40.0 at 50 µM substrate", "block"),
        # an interval's bounds are not findings; the estimate is
        (_ablation_ms, "Dropping the reranker saves 121 ms (95% CI 94 to 152)", "pass"),
        (_ablation_ms, "Dropping the reranker saves 160 ms (95% CI 94 to 152)", "unverified"),
        # a number that follows from two confirmed ones is confirmed
        (_ablation_ms, "Dropping the reranker cuts latency from 412 to 291 ms, 121 ms or 29% of 412", "pass"),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_causes_found_on_real_headlines(build: Any, takeaway: str, expected: str) -> None:
    built = build()
    issues = audit_epistemic(takeaway, built if isinstance(built, dict) else {"a": built})
    blocking = _blocking(issues)
    if expected == "block":
        assert blocking, f"false pass: {takeaway!r} -> {issues}"
        assert "hedge" not in blocking[0]["fix_hint"].lower()
    else:
        assert not blocking, f"false block: {takeaway!r} -> {blocking}"
    unverified = [i for i in issues if i["rule"] == "claim_number_unverified"]
    if expected == "unverified":
        assert unverified, issues


def test_non_blocking_claim_notes_never_share_the_blocking_rule() -> None:
    # issues == [] means clean: a bound hedged or bounded number either passes silently or blocks
    panel = mint.compare({"drug": 2.0, "control": 1.0}, label="Potency")
    for takeaway in ("The drug is roughly 2.3x as potent as control", "The drug is at least 1.5x as potent as control"):
        assert audit_epistemic(takeaway, {"a": panel}) == []
    for takeaway in ("The drug is roughly 5x as potent as control", "The drug is at least 3x as potent as control"):
        issues = audit_epistemic(takeaway, {"a": panel})
        assert issues and all(i["rule"] == "claim_number_mismatch" and i["blocks_ship"] for i in issues)


def test_matplotlib_figure_in_explain_is_checked_like_mint_check() -> None:
    import matplotlib.pyplot as plt

    def bars() -> Any:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(["full model", "no retrieval", "no fine-tuning"], [0.82, 0.74, 0.69])
        ax.set_ylabel("Accuracy")
        return fig

    ok = mint.explain("Full model beats no retrieval by 8 points of accuracy", bars())
    assert ok.ship is True
    assert not [i for i in (*ok.issues, *ok.advisories) if i["rule"].startswith("claim_number")]
    # "retrieval" is not an item ("no retrieval" is): unbound, so unverified, reported in both paths
    loose = mint.explain("Removing retrieval costs 12 points of accuracy", bars())
    assert loose.ship is True
    assert any(i["rule"] == "claim_number_unverified" for i in loose.advisories)
    bad = mint.explain("Full model beats no retrieval by 12 points of accuracy", bars())
    assert bad.ship is False
    hit = next(i for i in bad.issues if i["rule"] == "claim_number_mismatch")
    report = mint.check(bars(), claim="Full model beats no retrieval by 12 points of accuracy")
    same = next(i for i in report["issues"] if i["rule"] == "claim_number_mismatch")
    assert hit["message"] == same["message"] and "8 points" in hit["message"]
    plt.close("all")


@pytest.mark.parametrize(
    "takeaway",
    ["xl is 3x more accurate than baseline", "baseline is most accurate at 0.95", "xl beats baseline by 40 points"],
)
def test_default_mode_warns_and_strict_mode_blocks(takeaway: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINTFIG_STRICT_CLAIMS")
    panel = lambda: mint.compare(ACC, title="Accuracy", label="Accuracy")
    default = mint.explain(takeaway, panel())
    hit = next(i for i in default.issues if i["rule"] == "claim_number_mismatch")
    assert default.ship is True and default.ok is True
    assert hit["severity"] == "warning" and "the closest is" in hit["message"]
    assert mint.explain(takeaway, panel(), strict_claims=True).ship is False
    monkeypatch.setenv("MINTFIG_STRICT_CLAIMS", "1")
    assert mint.explain(takeaway, panel()).ship is False
    assert mint.explain(takeaway, panel(), strict_claims=False).ship is True
