"""Extension kinds state checkable quantities (``Panel.quantities``); the claim check binds a
takeaway number to the quantity its clause names and checks it."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pytest

import mintfig as mint
from mintfig._explain import layout as _layout
from mintfig._explain.core import Panel
from mintfig.epistemic import audit_epistemic
from mintfig.explainer import register_kind


def toy_gauge(quantities=(), *, kind="toy.gauge", facts=()):
    def _draw(ctx, ax):
        ax.plot([0, 1], [0, 1], color=ctx.theme.default_color)

    return Panel(
        kind=kind,
        title="Gauge",
        label="Reading",
        unit=None,
        spec={"quantities": list(quantities)},
        facts=list(facts),
        describe="Toy panel stating quantities",
        _height_mm=lambda _w, _m, _s, _t: 40.0,
        _draw=_draw,
        quantities=[dict(q) for q in quantities],
    )


GAP = {"name": "Band gap", "value": 1.73, "unit": "eV", "aliases": ["gap", "Eg"]}
MAE = {"name": "MAE", "value": 15.8, "unit": "meV/Å", "aliases": ["mean absolute error"]}


def rules(takeaway: str, *quantities: dict, **kw) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for issue in audit_epistemic(takeaway, {"a": toy_gauge(quantities, **kw)}):
        out.setdefault(issue["rule"], []).append(issue)
    return out


@pytest.fixture
def toy():
    register_kind("toy.gauge", toy_gauge)
    yield
    for name in [k for k in _layout._EXTENSION_KINDS if k.startswith("toy.")]:
        _layout._BUILDERS.pop(name, None)
        _layout._POSITIONAL.pop(name, None)
        _layout._EXTENSION_KINDS.discard(name)
    _layout._LOADED_NAMESPACES.discard("toy")


def test_a_wrong_named_number_is_a_mismatch_naming_the_true_value() -> None:
    got = rules("The MLIP reaches 99 meV/Å MAE on forces", MAE)
    assert "claim_number_mismatch" in got and "claim_number_unverified" not in got
    assert "15.8 meV/Å" in got["claim_number_mismatch"][0]["message"]
    assert got["claim_number_mismatch"][0]["blocks_ship"] is False  # a warning unless strict


def test_a_right_number_is_confirmed_not_unverified() -> None:
    assert rules("The MLIP reaches 15.8 meV/Å MAE on forces", MAE) == {}
    assert rules("The band gap is 1.73 eV", GAP) == {}


@pytest.mark.parametrize(
    ("takeaway", "quantity", "ok"),
    [
        ("A 1730 meV gap", GAP, True),
        ("A 2100 meV gap", GAP, False),
        ("Force MAE is 0.0158 eV/Å", MAE, True),
        ("Force MAE is 0.03 eV/Å", MAE, False),
        ("ΔEp is 0.06 V", {"name": "Peak separation", "value": 60.0, "unit": "mV", "aliases": ["ΔEp"]}, True),
        ("R² of 99.9%", {"name": "R²", "value": 0.999, "unit": ""}, True),
        ("Rwp of 0.119", {"name": "Rwp", "value": 11.9, "unit": "%"}, True),
        ("d-spacing of 6.3 Å", {"name": "d-spacing", "value": 0.629, "unit": "nm"}, True),
    ],
)
def test_units_scale(takeaway: str, quantity: dict, ok: bool) -> None:
    got = rules(takeaway, quantity)
    assert ("claim_number_mismatch" in got) is not ok, got
    assert "claim_number_unverified" not in got


def test_a_supplied_value_cannot_confirm_what_the_computed_one_contradicts() -> None:
    supplied = {**GAP, "value": 2.1, "provenance": "supplied"}
    got = rules("The band gap is 2.1 eV", GAP, supplied)
    msg = got["claim_number_mismatch"][0]["message"]
    assert "1.73 eV" in msg and "supplied 2.1 disagrees" in msg


def test_a_supplied_value_alone_is_unverified() -> None:
    got = rules("The band gap is 2.1 eV", {**GAP, "value": 2.1, "provenance": "supplied"})
    assert "claim_number_unverified" in got and "claim_number_mismatch" not in got


def test_hedges_and_bounds_follow_the_general_rules() -> None:
    assert "claim_number_mismatch" in rules("MAE is about 25 meV/Å", MAE)
    assert rules("MAE is about 17 meV/Å", MAE) == {}
    assert rules("MAE stays under 20 meV/Å", MAE) == {}
    assert "claim_number_mismatch" in rules("MAE stays under 10 meV/Å", MAE)


def test_items_pick_the_quantity_and_ambiguity_is_unverified() -> None:
    a = {"name": "Rct", "value": 42.0, "unit": "Ω", "item": "bare"}
    b = {"name": "Rct", "value": 14.5, "unit": "Ω", "item": "doped"}
    assert rules("The doped cell has an Rct of 14.5 Ω", a, b) == {}
    assert "claim_number_mismatch" in rules("The doped cell has an Rct of 30 Ω", a, b)
    assert "claim_number_unverified" in rules("Doping brings Rct to 30 Ω", a, b)


def test_a_change_quantity_checks_direction() -> None:
    change = {"name": "Rct", "value": -65.4, "unit": "%", "how": "relative"}
    assert rules("Doping cuts Rct by 65%", change) == {}
    assert "claim_number_mismatch" in rules("Doping raises Rct by 65%", change)


def test_builtin_kinds_ignore_quantities() -> None:
    panel = toy_gauge([MAE], kind="custom")
    issues = audit_epistemic("The MLIP reaches 99 meV/Å MAE on forces", {"a": panel})
    assert "claim_number_mismatch" not in {i["rule"] for i in issues}


def test_strict_claims_block_ship(toy) -> None:
    exp = mint.explain("The MLIP reaches 99 meV/Å MAE on forces", toy_gauge([MAE]), strict_claims=True)
    issue = next(i for i in exp.issues if i["rule"] == "claim_number_mismatch")
    assert issue["severity"] == "error" and not exp.ship
    relaxed = mint.explain("The MLIP reaches 99 meV/Å MAE on forces", toy_gauge([MAE]))
    assert "claim_number_mismatch" in {i["rule"] for i in relaxed.issues}


BOND = {"name": "Mean bond length", "value": 1.92, "unit": "Å", "item": "Co–O"}
CELL = {"name": "a", "value": 2.82, "unit": "Å"}


def test_an_item_named_and_its_unit_bind_one_quantity() -> None:
    assert "claim_number_mismatch" in rules("Co sits in octahedra with a mean Co-O distance of 2.4 Å", BOND, CELL)
    assert rules("The Co–O bonds average 1.92 Å", BOND, CELL) == {}


def test_a_unit_only_one_quantity_has_binds_with_no_name() -> None:
    assert "claim_number_mismatch" in rules("Forces come out at 40 meV/Å", MAE, GAP)
    assert rules("Forces come out at 15.8 meV/Å", MAE, GAP) == {}


def test_a_unit_shared_by_two_quantities_binds_nothing() -> None:
    got = rules("The structure measures 2.4 Å", BOND, CELL)
    assert "claim_number_mismatch" not in got and "claim_number_unverified" in got


def test_a_bare_number_does_not_bind_by_unit() -> None:
    assert "claim_number_mismatch" not in rules("Forces come out at 40 on average", MAE)


DIFF = {"name": "Diffusion coefficient", "value": 2.207e-5, "unit": "cm² s⁻¹", "aliases": ["D", "diffuses"]}


@pytest.mark.parametrize(
    ("takeaway", "ok"),
    [
        ("Li⁺ diffuses at 2.2 × 10⁻⁵ cm² s⁻¹", True),
        ("Li⁺ diffuses at 2.21e-05 cm² s⁻¹", True),
        ("Li⁺ diffuses at 2.2x10^-5 cm² s⁻¹", True),
        ("Li⁺ diffuses at 3.5 × 10⁻⁵ cm² s⁻¹", False),
        ("Li⁺ diffuses at 2.2e-06 cm² s⁻¹", False),
    ],
)
def test_scientific_notation_for_stated_quantities(takeaway: str, ok: bool) -> None:
    got = rules(takeaway, DIFF)
    assert ("claim_number_mismatch" in got) is not ok, got
    assert "claim_number_unverified" not in got


def test_scientific_notation_leaves_builtin_parsing_alone() -> None:
    from mintfig.epistemic import _extract_claims, _panel_pool

    panel = mint.compare({"A": 2.0, "B": 3.0}, label="D (cm² s⁻¹)")
    text = "A diffuses at 2.2 × 10⁻⁵ cm² s⁻¹, B at 3e-05"
    assert all(c.scale == 1.0 for c in _extract_claims(text, [_panel_pool(panel)]))
    ext = _extract_claims(text, [_panel_pool(toy_gauge([DIFF]))])
    assert [c.raw for c in ext if c.scale != 1.0] == ["2.2 × 10⁻⁵", "3e-05"]


def test_one_quantity_in_two_units_checks_in_either() -> None:
    eta_v = {"name": "Overpotential η", "value": 0.26, "unit": "V", "aliases": ["overpotential", "η"]}
    eta_mv = {"name": "Overpotential η", "value": 267.9, "unit": "mV", "aliases": ["overpotential", "η"]}
    assert rules("An overpotential of 260 mV", eta_v) == {}
    assert rules("An overpotential of 0.268 V", eta_mv) == {}
    assert "claim_number_mismatch" in rules("An overpotential of 0.40 V", eta_mv)


TAFEL = {"name": "Tafel slope", "value": 95.0, "unit": "mV dec⁻¹", "aliases": ["Tafel"]}
HULL = {"name": "Energy above hull", "value": 0.38, "unit": "eV/atom", "item": "LiSi", "aliases": ["above the hull"]}
BET = {"name": "BET area", "value": 3520.0, "unit": "m² g⁻¹", "aliases": ["surface area"]}
FORM = {"name": "Formation energy", "value": -1.2, "unit": "eV/f.u.", "aliases": ["formation energy"]}
VOLT = {"name": "Average voltage", "value": 3.7, "unit": "V", "aliases": ["average voltage"]}


@pytest.mark.parametrize(
    ("takeaway", "quantity", "ok"),
    [
        ("The Tafel slope is 95 mV per decade", TAFEL, True),
        ("The Tafel slope is 140 mV per decade", TAFEL, False),
        ("The Tafel slope is 95 mV/decade", TAFEL, True),
        ("LiSi sits 0.38 eV per atom above the hull", HULL, True),
        ("LiSi sits 380 meV per atom above the hull", HULL, True),
        ("LiSi sits 0.52 eV per atom above the hull", HULL, False),
        ("A surface area of 3520 m² per gram", BET, True),
        ("A surface area of 4100 m² per gram", BET, False),
        ("The surface area reaches 3520 m² of surface per gram", BET, True),
        ("Li⁺ diffuses at 2.2 × 10⁻⁵ cm² per second", DIFF, True),
        ("Li⁺ diffuses at 3.5 × 10⁻⁵ cm² per second", DIFF, False),
        ("The formation energy is -1.2 eV per formula unit", FORM, True),
        ("The formation energy is -2.0 eV per formula unit", FORM, False),
    ],
)
def test_units_written_with_per_bind(takeaway: str, quantity: dict, ok: bool) -> None:
    """"X per Y" reads as the compound unit X Y⁻¹ (decade -> dec, gram -> g, second -> s ...)."""
    got = rules(takeaway, quantity)
    assert ("claim_number_mismatch" in got) is not ok, got
    assert "claim_number_unverified" not in got


def test_a_per_unit_does_not_bind_a_quantity_without_it() -> None:
    """"2 mV per cycle" is a fade rate, not a voltage: it must not be read as 2 mV."""
    assert "claim_number_mismatch" not in rules("The average voltage drops 2 mV per cycle", VOLT)
    assert "claim_number_mismatch" in rules("The average voltage is 3.1 V", VOLT)


EHALF = {"name": "Half-wave potential", "value": 0.85, "unit": "V", "aliases": ["E1/2", "half-wave"]}
OXI = {"name": "Oxidation state", "value": 2.6, "unit": "", "item": "Fe", "aliases": ["oxidation state"]}
COND = {"name": "Conductivity", "value": 3.1, "unit": "mS cm⁻¹", "aliases": ["conductivity"]}
TEMP = {"name": "Temperature", "value": 60.0, "unit": "°C"}


@pytest.mark.parametrize(
    ("takeaway", "quantities", "mismatch"),
    [
        # the condition never blocks a right sentence; the reading beside it is still checked
        ("Under ORR at 0.90 V the Fe oxidation state is 2.6", (EHALF, OXI), False),
        ("Under ORR at 0.90 V the Fe oxidation state is 3.4", (EHALF, OXI), True),
        ("At 0.90 V the half-wave potential is 0.85 V", (EHALF,), False),
        ("At 0.90 V the half-wave potential is 0.95 V", (EHALF,), True),
        ("At 25 °C the conductivity is 3.1 mS cm⁻¹", (COND, TEMP), False),
        ("At 25 °C the conductivity is 5.0 mS cm⁻¹", (COND, TEMP), True),
        # a number that names the quantity is still a reading of it
        ("The half-wave potential is 0.95 V", (EHALF,), True),
        ("The catalyst reaches its half-wave at 0.95 V", (EHALF,), True),
    ],
)
def test_a_stated_condition_is_not_read_as_a_value(takeaway: str, quantities: tuple, mismatch: bool) -> None:
    got = rules(takeaway, *quantities)
    assert ("claim_number_mismatch" in got) is mismatch, got


NPTS = {"name": "Points compared", "value": 30000.0, "unit": "", "aliases": ["n", "pairs", "data points"]}


@pytest.mark.parametrize(
    ("takeaway", "mismatch"),
    [
        ("The MLIP MAE on 30,000 components is low", False),
        ("MAE on 40,000 components", True),  # the count is checked against n
        ("Force MAE is 15.8 meV/Å over 30,000 structures", False),
        ("Force MAE is 31 meV/Å over 30,000 structures", True),
    ],
)
def test_a_count_binds_to_the_count_not_the_quantity_beside_it(takeaway: str, mismatch: bool) -> None:
    got = rules(takeaway, MAE, NPTS)
    assert ("claim_number_mismatch" in got) is mismatch, got
    for issue in got.get("claim_number_mismatch", []):
        assert "MAE = 15.8" not in issue["message"] or "31" in issue["message"]


NFORCE = {"name": "Points compared", "value": 30000.0, "unit": "", "item": "forces", "aliases": ["n", "pairs"]}
NENERGY = {"name": "Points compared", "value": 2500.0, "unit": "", "item": "energies", "aliases": ["n", "pairs"]}


@pytest.mark.parametrize(
    ("takeaway", "mismatch"),
    [
        ("The MLIP predicts 30,000 held-out force components to 15.8 meV/Å MAE", False),
        ("The MLIP predicts 2,500 held-out structures to 15.8 meV/Å MAE", False),
        ("The MLIP predicts 30,000 energies of held-out structures", False),
        ("The MLIP predicts 2,500 energies of held-out structures", False),
    ],
)
def test_a_count_binds_to_the_panel_whose_count_it_is(takeaway: str, mismatch: bool) -> None:
    got = rules(takeaway, MAE, NFORCE, NENERGY)
    assert ("claim_number_mismatch" in got) is mismatch, got


def test_a_count_named_for_one_panel_is_checked_against_it() -> None:
    got = rules("The forces: 40,000 held-out components", MAE, NFORCE, NENERGY)
    assert "claim_number_mismatch" in got
