"""Tests for editorial effort-trajectory enhancements in mint.relate."""

from __future__ import annotations

import json

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pytest
from matplotlib.patches import Patch, Rectangle

import mintfig as mint
from mintfig import ExplainError


def _tbench_panel(**overrides):
    """Build an Anthropic-style effort-trajectory relate() panel."""
    kwargs = {
        "x": [11.0, 15.0, 22.0, 31.0, 44.0, 12.0, 18.0, 28.0, 46.0],
        "y": [68.2, 74.1, 79.4, 78.8, 82.6, 61.5, 66.8, 70.2, 72.0],
        "x_label": "Cost per task (USD, log)",
        "y_label": "Accuracy (%)",
        "names": ["low", "med", "high", "xhigh", "max", "low", "med", "high", "max"],
        "groups": [
            "Opus 4.7",
            "Opus 4.7",
            "Opus 4.7",
            "Opus 4.7",
            "Opus 4.7",
            "Opus 4.6",
            "Opus 4.6",
            "Opus 4.6",
            "Opus 4.6",
        ],
        "connect_groups": True,
        "outlined_markers": True,
        "marker_colors": {"Opus 4.7": "#E9D985", "Opus 4.6": "#A8C3BC"},
        "label_all": True,
        "log_x": True,
        "title": "Terminal-Bench-Science 0.1",
        "right_label": "Accuracy vs Cost",
        "frame": True,
    }
    kwargs.update(overrides)
    return mint.relate(**kwargs)


def test_compact_log_ticks_plain_numbers():
    """Compact log spans (< 2.5 decades) use crisp plain ticks like 10, 15, 20, 30, 40, 50."""
    exp = mint.explain(
        "Opus 4.7 reaches 82.6% accuracy at $44/task across every effort tier",
        _tbench_panel(),
        style="paper",
        width="slide",
    )
    try:
        ax = exp.fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert labels == ["10", "15", "20", "30", "40", "50"]
        for lbl in labels:
            assert "10" not in lbl or lbl == "10"
            assert "e" not in lbl.lower()
            assert "\u00b9" not in lbl and "\u00b2" not in lbl
        summary = exp.summary()
        assert summary["ship"] is True
        assert summary["issues"] == []
    finally:
        plt.close(exp.fig)


def test_compact_log_ticks_fractional_and_log_y():
    """Compact fractional log_x and log_y spans format cleanly without scientific notation."""
    p = mint.relate(
        x=[0.11, 0.16, 0.24, 0.35, 0.48],
        y=[11.0, 16.0, 24.0, 34.0, 48.0],
        x_label="Latency (s, log)",
        y_label="Throughput (req/s, log)",
        log_x=True,
        log_y=True,
        outlined_markers=True,
    )
    exp = mint.explain(
        "Throughput scales from 11 to 48 req/s over 0.11 to 0.48 s latency",
        p,
        style="paper",
    )
    try:
        ax = exp.fig.axes[0]
        xlabels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        ylabels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
        assert len(xlabels) >= 4
        assert all("e" not in lbl.lower() for lbl in xlabels)
        assert ylabels == ["10", "15", "20", "30", "40", "50"]
        assert exp.summary()["ship"] is True
    finally:
        plt.close(exp.fig)


def test_wide_multidecade_log_axis_keeps_decade_ticks():
    """Multi-decade spans (>= 2.5 decades) delegate back to decade log ticks."""
    p = mint.relate(
        x=[1.0, 10.0, 100.0, 1000.0],
        y=[10.0, 28.0, 52.0, 74.0],
        x_label="Parameters (M, log)",
        y_label="Score (%)",
        log_x=True,
    )
    exp = mint.explain(
        "Score climbs from 10% to 74% across three orders of magnitude",
        p,
        style="mintfig",
    )
    try:
        ax = exp.fig.axes[0]
        ticks = [float(t) for t in ax.get_xticks() if 1.0 <= float(t) <= 1000.0]
        # Decade powers of 10 present, not crowded with 15/30/40/70
        assert len(ticks) <= 6
        assert exp.summary()["ship"] is True
    finally:
        plt.close(exp.fig)


def test_outlined_markers_line_color_and_swatch_legend():
    """outlined_markers draws dark-outlined markers, dark connector lines, and a top-right square-swatch legend."""
    exp = mint.explain(
        "Opus 4.7 reaches 82.6% accuracy, ahead of Opus 4.6 at every tier",
        _tbench_panel(line_color="#111827"),
        style="paper",
        width="slide",
    )
    try:
        ax = exp.fig.axes[0]
        # Trajectory lines use explicit line_color
        traj_lines = [ln for ln in ax.lines if ln.get_label() == "_trajectory"]
        assert len(traj_lines) == 2
        for ln in traj_lines:
            assert mcolors.to_hex(ln.get_color()).lower() == "#111827"

        # Scatter collections use pastel fills + dark ink outlines
        assert len(ax.collections) >= 2
        seen_face_hex: set[str] = set()
        for col in ax.collections:
            fcs = col.get_facecolors()
            ecs = col.get_edgecolors()
            assert len(ecs) > 0
            assert float(col.get_linewidths()[0]) >= 0.8
            for fc in fcs:
                seen_face_hex.add(mcolors.to_hex(fc).lower())
        assert "#e9d985" in seen_face_hex
        assert "#a8c3bc" in seen_face_hex

        # Square-swatch legend with Patch handles
        leg = ax.get_legend()
        assert leg is not None
        assert [t.get_text() for t in leg.get_texts()] == ["Opus 4.7", "Opus 4.6"]
        assert all(isinstance(h, Patch) for h in leg.legend_handles)
        patch_faces = [mcolors.to_hex(h.get_facecolor()).lower() for h in leg.legend_handles]
        assert patch_faces == ["#e9d985", "#a8c3bc"]
    finally:
        plt.close(exp.fig)


def test_explicit_swatch_legend_without_outlined_markers():
    """legend='swatch' draws square swatches even when outlined_markers=False."""
    p = mint.relate(
        x=[10.0, 20.0, 35.0, 12.0, 25.0, 40.0],
        y=[60.0, 72.0, 80.0, 55.0, 65.0, 71.0],
        x_label="Cost (USD)",
        y_label="Accuracy (%)",
        groups=["Model A", "Model A", "Model A", "Model B", "Model B", "Model B"],
        connect_groups=True,
        legend="swatch",
    )
    exp = mint.explain(
        "Model A stays 5 to 9 points ahead of Model B across budgets",
        p,
        style="mintfig",
    )
    try:
        leg = exp.fig.axes[0].get_legend()
        assert leg is not None
        assert all(isinstance(h, Patch) for h in leg.legend_handles)
        assert [t.get_text() for t in leg.get_texts()] == ["Model A", "Model B"]
        assert exp.summary()["ship"] is True
    finally:
        plt.close(exp.fig)


def test_curvature_aware_effort_labels_dip_placed_below():
    """A local dip (xhigh below high) places its effort label cleanly below its marker with zero overlaps."""
    exp = mint.explain(
        "Opus 4.7 peaks at 82.6% accuracy at max effort after a small dip at xhigh",
        _tbench_panel(),
        style="paper",
        width="slide",
    )
    try:
        ax = exp.fig.axes[0]
        exp.fig.canvas.draw()
        renderer = exp.fig.canvas.get_renderer()
        ann_by_text = {
            a.get_text(): a for a in ax.texts if a.get_text() in {"xhigh", "high", "max"}
        }
        assert "xhigh" in ann_by_text
        xhigh_ann = ann_by_text["xhigh"]
        # xhigh is a local dip at (31.0, 78.8) -> placed below marker
        assert xhigh_ann.get_va() == "top"
        pt_disp = ax.transData.transform((31.0, 78.8))
        bb = xhigh_ann.get_window_extent(renderer)
        assert bb.y1 < pt_disp[1]

        # No overlaps and ship=True
        summary = exp.summary()
        assert summary["ship"] is True
        assert not [i for i in summary["issues"] if i["rule"] == "text_overlaps"]
    finally:
        plt.close(exp.fig)


def test_right_label_and_frame_border_and_multi_panel():
    """right_label renders muted top-right text and frame=True draws a hairline card border."""
    exp = mint.explain(
        "Opus 4.7 reaches 82.6% accuracy across both single and multi-panel layouts",
        _tbench_panel(),
        style="paper",
        width="slide",
    )
    try:
        ax = exp.fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert "Accuracy vs Cost" in texts

        frame_rects = [
            patch
            for patch in exp.fig.patches
            if isinstance(patch, Rectangle)
            and patch.get_fill() is False
            and abs(float(patch.get_linewidth()) - 0.8) < 1e-6
        ]
        assert len(frame_rects) == 1
        assert exp.summary()["ship"] is True
    finally:
        plt.close(exp.fig)

    # Also verify dark theme + 2 side-by-side framed panels ship cleanly
    p1 = _tbench_panel(title="Panel A")
    p2 = _tbench_panel(title="Panel B", right_label="Pass@1 vs Cost")
    exp2 = mint.explain(
        "Opus 4.7 reaches 82.6% accuracy in both framed side-by-side panels",
        p1,
        p2,
        style="obsidian",
        width="slide",
    )
    try:
        frame_rects = [
            patch
            for patch in exp2.fig.patches
            if isinstance(patch, Rectangle)
            and patch.get_fill() is False
            and abs(float(patch.get_linewidth()) - 0.8) < 1e-6
        ]
        assert len(frame_rects) == 2
        assert exp2.summary()["ship"] is True
    finally:
        plt.close(exp2.fig)


def test_editorial_relate_json_spec_roundtrip():
    """All new editorial parameters serialize to JSON and round-trip identically via mint.load()."""
    exp = mint.explain(
        "Opus 4.7 reaches 82.6% accuracy at $44/task across every effort tier",
        _tbench_panel(line_color="#1F2937", legend="swatch"),
        style="paper",
        width="slide",
    )
    try:
        raw_spec = exp.to_spec()
        payload = json.loads(json.dumps(raw_spec))
        panel_spec = payload["panels"][0]
        assert panel_spec["right_label"] == "Accuracy vs Cost"
        assert panel_spec["outlined_markers"] is True
        assert panel_spec["line_color"] == "#1F2937"
        assert panel_spec["marker_colors"] == {"Opus 4.7": "#E9D985", "Opus 4.6": "#A8C3BC"}
        assert panel_spec["frame"] is True
        assert panel_spec["legend"] == "swatch"

        reloaded = mint.load(payload)
        try:
            s = reloaded.summary()
            assert s["ship"] is True
            assert s["issues"] == []
            ax = reloaded.fig.axes[0]
            assert [t.get_text() for t in ax.get_xticklabels() if t.get_text()] == [
                "10",
                "15",
                "20",
                "30",
                "40",
                "50",
            ]
            leg = ax.get_legend()
            assert leg is not None
            assert all(isinstance(h, Patch) for h in leg.legend_handles)
            frame_rects = [
                p
                for p in reloaded.fig.patches
                if isinstance(p, Rectangle)
                and p.get_fill() is False
                and abs(float(p.get_linewidth()) - 0.8) < 1e-6
            ]
            assert len(frame_rects) == 1
        finally:
            plt.close(reloaded.fig)
    finally:
        plt.close(exp.fig)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"legend": "boxes"},
        {"outlined_markers": "yes"},
        {"frame": 1},
        {"line_color": ""},
        {"marker_colors": ["#E9D985"]},
        {"marker_colors": {"Opus 4.7": ""}},
        {"right_label": 42},
    ],
)
def test_editorial_relate_validation(bad_kwargs):
    """Invalid editorial parameters raise ExplainError with an actionable fix_hint."""
    with pytest.raises(ExplainError) as exc_info:
        mint.relate(
            x=[10.0, 20.0, 30.0],
            y=[60.0, 70.0, 80.0],
            x_label="Cost",
            y_label="Score",
            **bad_kwargs,
        )
    assert exc_info.value.fix_hint
