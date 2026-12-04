"""Tests for duck-typed Plotly go.Figure and MatterVizWidget auditing in mintfig."""

from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig._plotly_check import (
    is_matterviz_widget,
    is_plotly_figure,
)
from mintfig.byo import (
    auto_check,
    figure_to_panel,
    load_ipython_extension,
    unload_ipython_extension,
)
from mintfig.figcheck import FigureCheck, check_notebook, check_script


class FakePlotlyFigure:
    """Lightweight mock mirroring plotly.graph_objects.Figure without requiring plotly."""

    def __init__(self, data: list[dict[str, Any]] | None = None, layout: dict[str, Any] | None = None) -> None:
        self.data: list[dict[str, Any]] = copy.deepcopy(data or [])
        self.layout: dict[str, Any] = copy.deepcopy(layout or {})

    def to_dict(self) -> dict[str, Any]:
        return {"data": copy.deepcopy(self.data), "layout": copy.deepcopy(self.layout)}

    def update_layout(self, **kwargs: Any) -> FakePlotlyFigure:
        self.layout.update(kwargs)
        return self

    def update_xaxes(self, **kwargs: Any) -> FakePlotlyFigure:
        keys = [k for k in self.layout if k.startswith("xaxis")] or ["xaxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_yaxes(self, **kwargs: Any) -> FakePlotlyFigure:
        keys = [k for k in self.layout if k.startswith("yaxis")] or ["yaxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_coloraxes(self, **kwargs: Any) -> FakePlotlyFigure:
        keys = [k for k in self.layout if k.startswith("coloraxis")] or ["coloraxis"]
        for k in keys:
            self.layout.setdefault(k, {}).update(kwargs)
        return self

    def update_traces(self, **kwargs: Any) -> FakePlotlyFigure:
        for tr in self.data:
            tr.update(kwargs)
        return self

    def show(self) -> None:
        pass


class FakeStructureWidget:
    """Duck-typed pymatviz StructureWidget without importing pymatviz."""

    def __init__(self, formula: str = "LiCoO2", n_sites: int = 4) -> None:
        self.structure = {"formula": formula, "sites": n_sites}
        self._formula = formula
        self._n_sites = n_sites

    def describe(self) -> dict[str, Any]:
        return {"formula": self._formula, "n_sites": self._n_sites, "density": 5.05}


def test_zero_hard_dependencies() -> None:
    """Importing _plotly_check must never require plotly, kaleido, or pymatviz."""
    import mintfig._plotly_check as mod

    assert callable(mod.check_plotly_figure)
    # Neither plotly nor pymatviz should be imported by mintfig._plotly_check itself
    assert "kaleido" not in sys.modules


def test_is_plotly_figure_detection() -> None:
    fig = FakePlotlyFigure(data=[{"type": "bar", "x": ["A", "B"], "y": [1, 2]}], layout={})
    assert is_plotly_figure(fig) is True

    # Non-plotly objects must return False
    assert is_plotly_figure(None) is False
    assert is_plotly_figure({"data": [], "layout": {}}) is False
    assert is_plotly_figure("not a figure") is False
    assert is_plotly_figure([1, 2, 3]) is False

    # Object resembling a DataFrame (has to_dict, no data/layout) must not trigger
    class DummyDF:
        def to_dict(self) -> dict[str, Any]:
            raise AssertionError("Should not call to_dict on non-figure containers")

    assert is_plotly_figure(DummyDF()) is False

    # Matplotlib figure is not Plotly
    mfig, ax = plt.subplots()
    ax.plot([1, 2], [3, 4])
    try:
        assert is_plotly_figure(mfig) is False
    finally:
        plt.close(mfig)


def test_is_matterviz_widget_detection() -> None:
    w = FakeStructureWidget()
    assert is_matterviz_widget(w) is True
    assert is_matterviz_widget(FakePlotlyFigure()) is False
    assert is_matterviz_widget({"structure": {}}) is False


def test_clean_bar_chart_and_claim_verification() -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "bar", "x": ["MACE", "CHGNet", "M3GNet"], "y": [0.88, 0.81, 0.74], "name": "F1"}],
        layout={
            "title": {"text": "MACE leads at 0.88 F1, 0.14 above M3GNet"},
            "xaxis": {"title": {"text": "Model"}},
            "yaxis": {"title": {"text": "F1 score"}},
            "width": 700,
            "height": 420,
            "font": {"size": 12},
        },
    )
    report = mint.check(fig)
    assert isinstance(report, FigureCheck)
    assert report.ship is True
    assert report["display"]["backend"] == "plotly"
    assert report["display"]["min_text_px"] == 12.0
    assert report["panels"][0]["kind"] == "bars"
    assert any("MACE" in f for f in report["panels"][0]["facts"])
    assert report["claim"] is not None
    assert all(n["found"] for n in report["claim"]["numbers"])


def test_bar_truncated_baseline_blocks_ship() -> None:
    fig = FakePlotlyFigure(
        data=[{"type": "bar", "x": ["A", "B", "C"], "y": [91, 93, 95]}],
        layout={
            "title": "Scores range from 91 to 95",
            "yaxis": {"title": "Score (%)", "range": [85, 100]},
            "width": 700,
            "font": {"size": 12},
        },
    )
    report = mint.check(fig)
    assert report.ship is False
    by_rule = {i["rule"]: i for i in report["issues"]}
    assert "bar_baseline_nonzero" in by_rule
    assert by_rule["bar_baseline_nonzero"]["severity"] == "error"
    assert by_rule["bar_baseline_nonzero"]["blocks_ship"] is True


def test_rainbow_colormap_detected_in_trace_marker_coloraxis_and_list() -> None:
    # 1. Trace colorscale
    f1 = FakePlotlyFigure(
        data=[{"type": "heatmap", "z": [[1, 2], [3, 4]], "colorscale": "Jet"}],
        layout={"title": "Cells span 1 to 4", "xaxis": {"title": "X"}, "yaxis": {"title": "Y"}},
    )
    r1 = mint.check(f1)
    assert r1.ship is False
    assert "rainbow_colormap" in {i["rule"] for i in r1["issues"]}

    # 2. Marker colorscale (Portland)
    f2 = FakePlotlyFigure(
        data=[
            {
                "type": "scatter",
                "mode": "markers",
                "x": [1, 2, 3],
                "y": [2, 4, 6],
                "marker": {"color": [1, 2, 3], "colorscale": "Portland"},
            }
        ],
        layout={"title": "Linear relation", "xaxis": {"title": "x"}, "yaxis": {"title": "y"}},
    )
    r2 = mint.check(f2)
    assert r2.ship is False
    assert "rainbow_colormap" in {i["rule"] for i in r2["issues"]}

    # 3. Layout coloraxis (Turbo)
    f3 = FakePlotlyFigure(
        data=[{"type": "heatmap", "z": [[0, 1], [2, 3]], "coloraxis": "coloraxis"}],
        layout={
            "title": "Map up to 3",
            "coloraxis": {"colorscale": "Turbo"},
            "xaxis": {"title": "x"},
            "yaxis": {"title": "y"},
        },
    )
    r3 = mint.check(f3)
    assert r3.ship is False
    assert "rainbow_colormap" in {i["rule"] for i in r3["issues"]}

    # 4. Expanded Jet RGB list
    f4 = FakePlotlyFigure(
        data=[
            {
                "type": "heatmap",
                "z": [[0, 1], [2, 3]],
                "colorscale": [[0.0, "rgb(0,0,131)"], [0.5, "rgb(0,255,0)"], [1.0, "rgb(128,0,0)"]],
            }
        ],
        layout={"title": "Map up to 3", "xaxis": {"title": "x"}, "yaxis": {"title": "y"}},
    )
    r4 = mint.check(f4)
    assert r4.ship is False
    assert "rainbow_colormap" in {i["rule"] for i in r4["issues"]}


def test_text_too_small_at_chat_width() -> None:
    # Wide figure (1400 px) with 12 px font scales to 6.0 px at 700 px chat width
    wide_fig = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1, 2], "y": [1, 2, 3]}],
        layout={
            "title": "Reaches 3 at x = 2",
            "xaxis": {"title": "Step"},
            "yaxis": {"title": "Value"},
            "width": 1400,
            "height": 600,
            "font": {"size": 12},
        },
    )
    rep = mint.check(wide_fig, width="chat")
    assert rep.ship is False
    assert rep["display"]["min_text_px"] == 6.0
    assert "text_too_small" in {i["rule"] for i in rep["issues"]}

    # Same figure at slide width (1280 px) with larger font passes
    wide_fig.update_layout(font={"size": 14})
    rep_slide = mint.check(wide_fig, width="slide")
    assert "text_too_small" not in {i["rule"] for i in rep_slide["issues"]}


def test_text_malformed_and_valid_html() -> None:
    bad_fig = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1], "y": [1, 2]}],
        layout={
            "title": "Loss dropped to {val:.2f} (NaN)",
            "xaxis": {"title": "Epoch"},
            "yaxis": {"title": "Loss"},
        },
    )
    rep = mint.check(bad_fig)
    assert rep.ship is False
    assert "text_malformed" in {i["rule"] for i in rep["issues"]}

    # Valid Plotly HTML subscripts/superscripts must NOT trigger text_malformed
    good_fig = FakePlotlyFigure(
        data=[{"type": "scatter", "mode": "lines", "x": [0, 1, 2], "y": [1.0, 2.0, 3.0]}],
        layout={
            "title": "E<sub>g</sub> rises to 3.0 eV (R<sup>2</sup> = 1.0)",
            "xaxis": {"title": "Step"},
            "yaxis": {"title": "E<sub>g</sub> (eV)"},
        },
    )
    rep_good = mint.check(good_fig)
    assert "text_malformed" not in {i["rule"] for i in rep_good["issues"]}
    assert rep_good.ship is True


def test_parity_scatter_and_strict_claim_mismatch() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [1.1, 1.9, 3.1, 3.9, 5.0]  # MAE = 0.08
    fig = FakePlotlyFigure(
        data=[{"type": "scattergl", "mode": "markers", "x": xs, "y": ys, "name": "MACE"}],
        layout={
            "title": "MACE achieves MAE of 0.08 eV/atom",
            "xaxis": {"title": "DFT energy (eV/atom)"},
            "yaxis": {"title": "Predicted energy (eV/atom)"},
        },
    )
    rep = mint.check(fig)
    assert rep.ship is True
    sc = rep["panels"][0]["values"]["scatter"]["MACE"]
    assert sc["mae"] == pytest.approx(0.08, abs=1e-4)
    assert "r2" in sc
    assert rep["claim"]["numbers"][0]["found"] is True

    # Contradicted claim on named bar values under strict_claims=True blocks ship
    bar_fig = FakePlotlyFigure(
        data=[{"type": "bar", "x": ["MACE", "CHGNet"], "y": [0.88, 0.81]}],
        layout={
            "title": "MACE leads at 0.88",
            "xaxis": {"title": "Model"},
            "yaxis": {"title": "F1 score"},
        },
    )
    bad_rep = mint.check(bar_fig, claim="MACE leads at 0.95", strict_claims=True)
    assert bad_rep.ship is False
    assert "claim_number_mismatch" in {i["rule"] for i in bad_rep["issues"]}


def test_box_violin_and_multi_subplot() -> None:
    fig = FakePlotlyFigure(
        data=[
            {"type": "box", "x": ["A", "A", "A", "B", "B", "B"], "y": [1, 2, 3, 10, 11, 12], "xaxis": "x", "yaxis": "y"},
            {"type": "violin", "y": [4, 5, 6, 7], "name": "V1", "xaxis": "x2", "yaxis": "y2"},
        ],
        layout={
            "title": "Group B median is 11 vs 2 for A",
            "xaxis": {"title": "Group"},
            "yaxis": {"title": "Score"},
            "xaxis2": {"title": "Set"},
            "yaxis2": {"title": "Density"},
        },
    )
    rep = mint.check(fig)
    assert len(rep["panels"]) == 2
    assert rep["panels"][0]["kind"] == "boxplot"
    assert rep["panels"][0]["values"]["boxplot"]["B"]["median"] == pytest.approx(11.0)
    assert rep["panels"][1]["kind"] == "violin"
    assert rep["panels"][1]["values"]["violin"]["V1"]["median"] == pytest.approx(5.5)


def test_byo_figure_to_panel_and_auto_check() -> None:
    pfig = FakePlotlyFigure(
        data=[{"type": "bar", "x": ["A", "B"], "y": [10, 20]}],
        layout={
            "title": "B reaches 20 vs 10 for A",
            "xaxis": {"title": "Model"},
            "yaxis": {"title": "Score"},
        },
    )
    panel = figure_to_panel(pfig, title="Plotly panel")
    assert panel.spec["source"] == "plotly"
    assert panel.spec["check_ship"] is True
    assert panel.facts

    # Works cleanly inside mint.explain without kaleido
    exp = mint.explain("B reaches 20 vs 10 for A", panel)
    assert exp.summary()["ship"] is True

    # MatterVizWidget wrapping
    widget = FakeStructureWidget("LiCoO2", 4)
    wpanel = figure_to_panel(widget)
    assert wpanel.spec["source"] == "matterviz"
    assert any("LiCoO2" in f for f in wpanel.facts)

    # auto_check helper supports Plotly & MatterVizWidget directly
    with auto_check(width="chat") as ac:
        r_p = ac.check_figure(pfig, emit=False)
        r_w = ac.check_figure(widget, emit=False)
    assert r_p.ship is True
    assert r_w.ship is True
    assert len(ac.reports) == 2

    # IPython post_run_cell hook audits Plotly result automatically
    class FakeEvents:
        def __init__(self) -> None:
            self.cbs: list[Any] = []

        def register(self, _ev: str, cb: Any) -> None:
            self.cbs.append(cb)

        def unregister(self, _ev: str, cb: Any) -> None:
            self.cbs.remove(cb)

    class FakeIPython:
        def __init__(self) -> None:
            self.events = FakeEvents()

        def register_magic_function(self, *args: Any) -> None:
            pass

    ip = FakeIPython()
    load_ipython_extension(ip)
    try:
        res_obj = types.SimpleNamespace(result=pfig)
        ip.events.cbs[0](res_obj)
    finally:
        unload_ipython_extension(ip)


def test_check_script_and_notebook_capture_plotly_and_matterviz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """check_script and check_notebook capture Plotly BaseFigure.show and MatterVizWidget."""
    # Inject a lightweight fake plotly.basedatatypes module in sys.modules
    fake_plotly = types.ModuleType("plotly")
    fake_base = types.ModuleType("plotly.basedatatypes")

    class MockBaseFigure(FakePlotlyFigure):
        pass

    fake_base.BaseFigure = MockBaseFigure  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "plotly", fake_plotly)
    monkeypatch.setitem(sys.modules, "plotly.basedatatypes", fake_base)

    # 1. Script calling fig.show() and instantiating a MatterVizWidget
    script = tmp_path / "pymatviz_demo.py"
    script.write_text(
        "from plotly.basedatatypes import BaseFigure\n"
        "fig = BaseFigure(\n"
        "    data=[{'type': 'heatmap', 'z': [[1, 2], [3, 4]], 'colorscale': 'Jet'}],\n"
        "    layout={'title': 'Cells 1 to 4', 'xaxis': {'title': 'x'}, 'yaxis': {'title': 'y'}},\n"
        ")\n"
        "fig.show()\n"
        "class StructureWidget:\n"
        "    def describe(self):\n"
        "        return {'formula': 'Si', 'n_sites': 2}\n"
        "w = StructureWidget()\n",
        encoding="utf-8",
    )
    reports = check_script(script)
    assert len(reports) == 2
    backends = {r["display"]["backend"] for r in reports}
    assert backends == {"plotly", "matterviz"}
    plotly_rep = next(r for r in reports if r["display"]["backend"] == "plotly")
    assert plotly_rep.ship is False
    assert "rainbow_colormap" in {i["rule"] for i in plotly_rep["issues"]}

    # 2. Notebook creating a clean Plotly figure without calling show()
    nb = tmp_path / "demo.ipynb"
    nb.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [
                            "from plotly.basedatatypes import BaseFigure\n",
                            "fig = BaseFigure(\n",
                            "    data=[{'type': 'bar', 'x': ['A', 'B'], 'y': [4, 8]}],\n",
                            "    layout={'title': 'B is 8 vs 4 for A', 'xaxis': {'title': 'X'}, 'yaxis': {'title': 'Y'}},\n",
                            ")\n",
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    nb_reports = check_notebook(nb)
    assert len(nb_reports) == 1
    assert nb_reports[0]["display"]["backend"] == "plotly"
    assert nb_reports[0].ship is True


def test_check_script_custom_checker_hook_in_process_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_script supports custom checker= callable and MINTFIG_CHECK_FN env hook."""
    script = tmp_path / "simple.py"
    script.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2, 3], [2, 4, 6])\n"
        "ax.set_xlabel('x')\nax.set_ylabel('y')\n",
        encoding="utf-8",
    )

    def _custom_checker(fig: Any, claim: str | None = None, *, width: str | int = "chat") -> dict[str, Any]:
        base = dict(mint.check(fig, claim, width=width))
        issues = list(base.get("issues", []))
        issues.append(
            {
                "rule": "custom_domain_rule",
                "severity": "error",
                "blocks_ship": True,
                "message": "Custom domain issue fired.",
                "fix_hint": "Fix the custom domain issue.",
            }
        )
        return {**base, "issues": issues, "ship": False}

    reports = check_script(script, checker=_custom_checker)
    assert len(reports) == 1
    assert reports[0].ship is False
    assert "custom_domain_rule" in {i["rule"] for i in reports[0]["issues"]}

    # Unimportable MINTFIG_CHECK_FN env var falls back gracefully to mint.check with an advisory
    monkeypatch.setenv("MINTFIG_CHECK_FN", "nonexistent_pkg.mod:fn")
    fallback = check_script(script)
    assert len(fallback) == 1
    assert "custom_domain_rule" not in {i["rule"] for i in fallback[0]["issues"]}
    assert "checker_fallback" in {a["rule"] for a in fallback[0]["advisories"]}
    assert all(not a["blocks_ship"] for a in fallback[0]["advisories"])

    # Same graceful fallback inside an isolated _check_runner.py subprocess
    sub_fallback = check_script(script, isolated=True)
    assert len(sub_fallback) == 1
    assert "checker_fallback" in {a["rule"] for a in sub_fallback[0]["advisories"]}
    assert all(not a["blocks_ship"] for a in sub_fallback[0]["advisories"])


def test_cold_import_isolation_and_mpl_lazy_guard() -> None:
    """Cold `import mintfig` and `mint.check(mpl_fig)` never import plotly/mintmatter/_plotly_check."""
    import subprocess

    code = (
        "import sys, mintfig\n"
        "forbidden = ('plotly', 'pymatviz', 'kaleido', 'mintmatter', 'mintfig._plotly_check')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported on import mintfig: {loaded}'\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot([1, 2, 3], [2, 4, 6])\n"
        "ax.set_xlabel('x')\n"
        "ax.set_ylabel('y')\n"
        "mintfig.check(fig)\n"
        "loaded_after = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded_after, f'Imported on Matplotlib mint.check(): {loaded_after}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


