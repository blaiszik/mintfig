"""Terminal (2×4 dot-matrix) launch fixes: monochrome series marks, colours that read on
any terminal ground, tick labels, fact wrapping, table/compare emphasis, and CLI pipes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig.cli import main as cli_main
from mintfig.terminal import _SERIES_GLYPHS, _tick_texts, _wrap, render_terminal
from mintfig.themes import contrast_ratio

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_SGR_RE = re.compile(r"\x1b\[([0-9;]*)m")


def _trend(style: str | None = None) -> mint.Explanation:
    x = [0, 100, 200, 300, 400, 500, 600]
    series = {
        "Retrieval": [61, 70, 77, 85, 88, 90, 91.4],
        "LoRA-only": [60, 66, 72, 78, 81, 83, 83.8],
        "Baseline": [59, 62, 66, 69, 71, 72, 72.5],
    }
    kw = {"style": style} if style else {}
    return mint.explain(
        "Retrieval reaches 91.4% accuracy at step 600, +7.6 pts over LoRA-only",
        mint.trend(x, series, title="Validation accuracy", label="Accuracy", unit="%"),
        **kw,
    )


def _distribution() -> mint.Explanation:
    import random

    r = random.Random(7)
    groups = {
        "v1": [r.gauss(120, 18) for _ in range(40)],
        "v2": [r.gauss(96, 14) for _ in range(40)],
        "v3": [r.gauss(88, 22) for _ in range(40)],
    }
    return mint.explain(
        "v3 has the lowest median latency but the widest spread",
        mint.distribution(groups, title="Request latency by build", label="Latency", unit="ms"),
    )


def _fg_colors(text: str) -> set[tuple[int, int, int]]:
    """24-bit foreground colours, skipping text drawn on its own 24-bit cell background."""
    out: set[tuple[int, int, int]] = set()
    for m in _SGR_RE.finditer(text):
        codes = [int(c) for c in m.group(1).split(";") if c]
        if 48 in codes:
            continue
        for i, c in enumerate(codes):
            if c == 38 and codes[i + 1 : i + 2] == [2]:
                out.add(tuple(codes[i + 2 : i + 5]))  # type: ignore[arg-type]
    return out


def test_monochrome_trend_gives_each_series_its_own_mark() -> None:
    exp = _trend()
    try:
        plain = exp.to_text(mode="matrix", color=False)
    finally:
        plt.close(exp.fig)
    assert "\x1b" not in plain
    marks = {}
    for name in ("Retrieval", "LoRA-only", "Baseline"):
        line = next(ln for ln in plain.splitlines() if f" {name} " in ln and ln.startswith("  "))
        marks[name] = line[line.index(name) - 2]
    assert len(set(marks.values())) == 3
    assert set(marks.values()) <= set(_SERIES_GLYPHS)


def test_light_theme_colours_read_on_dark_and_white_terminals() -> None:
    exps = [_trend(), _distribution()]
    exps.append(
        mint.explain(
            "xl is the most accurate at 0.84, +0.13 over baseline",
            mint.compare({"baseline": 0.71, "small": 0.74, "xl": 0.84}, label="Accuracy"),
        )
    )
    try:
        texts = [render_terminal(e, width=72, color=True, high_res=True) for e in exps]
    finally:
        for e in exps:
            plt.close(e.fig)
    colours = set().union(*(_fg_colors(t) for t in texts))
    assert colours
    for rgb in colours:
        hex_c = "#{:02X}{:02X}{:02X}".format(*rgb)
        assert contrast_ratio(hex_c, "#111418") >= 4.5, hex_c
        assert contrast_ratio(hex_c, "#FFFFFF") >= 3.0, hex_c


def test_dark_style_keeps_its_own_colours() -> None:
    exp = _trend("obsidian")
    try:
        out = render_terminal(exp, width=72, color=True, high_res=True)
    finally:
        plt.close(exp.fig)
    r, g, b = (int(exp.theme.series_colors[0][i : i + 2], 16) for i in (1, 3, 5))
    assert f"38;2;{r};{g};{b}m" in out


def test_distribution_median_uses_the_terminal_foreground() -> None:
    exp = _distribution()
    try:
        out = render_terminal(exp, width=72, color=True, high_res=True)
    finally:
        plt.close(exp.fig)
    assert "\x1b[39m" in out
    to_hex = "#{:02X}{:02X}{:02X}".format
    assert all(contrast_ratio(to_hex(*rgb), "#111418") >= 4.5 for rgb in _fg_colors(out))


def test_integral_ticks_print_as_integers() -> None:
    exp = _trend()
    try:
        plain = exp.to_text(mode="matrix", color=False)
    finally:
        plt.close(exp.fig)
    assert "95┤" in plain and "55┤" in plain
    assert "95.0" not in plain and "55.0" not in plain
    assert _tick_texts([95.0, 75.0, 55.0], lambda v: f"{v:.1f}") == ["95", "75", "55"]
    assert _tick_texts([0.0, 0.5, 1.0], lambda v: f"{v:.2f}") == ["0.0", "0.5", "1.0"]
    assert _tick_texts([0.0, 2.5, 5.0], lambda v: f"{v:.1f}", fmt=".2f") == ["0.0", "2.5", "5.0"]


def test_wrapped_facts_leave_no_single_token_last_line() -> None:
    text = "Retrieval: 61.0% → 91.4% from 0 to 600 (+30.4 points); peak 91.4% at 600"
    lines = _wrap(text, 68)
    assert len(lines) == 2 and " " in lines[-1]
    exp = _trend()
    try:
        plain = exp.to_text(mode="matrix", color=False)
    finally:
        plt.close(exp.fig)
    tail = plain.splitlines()[-1].strip()
    assert len(tail.split()) > 1


def test_table_bold_best_and_accent_bars_in_colour() -> None:
    rows = [
        {"model": "baseline", "acc": 0.71, "latency": 120, "cost": 1.0},
        {"model": "small", "acc": 0.74, "latency": 96, "cost": 1.4},
        {"model": "xl", "acc": 0.84, "latency": 340, "cost": 7.5},
    ]
    exp = mint.explain(
        "xl is most accurate at 0.84 but costs 7.5x baseline",
        mint.table(rows, title="Model comparison", bars="acc",
                   bold_best={"acc": "max", "latency": "min", "cost": "min"}),
    )
    try:
        out = render_terminal(exp, width=72, color=True, high_res=True)
        plain = render_terminal(exp, width=72, color=False, high_res=True)
    finally:
        plt.close(exp.fig)
    for best in ("0.84", "96", "1.0"):
        assert re.search(rf"\x1b\[1m\s*{re.escape(best)}", out), best
    bar_line = next(ln for ln in out.splitlines() if "0.84" in ln and "│" in ln)
    assert "38;2;" in bar_line.split("0.84", 1)[1]
    assert "\x1b" not in plain


def test_compare_focal_and_baseline_bars_stand_out() -> None:
    exp = mint.explain(
        "xl is the most accurate at 0.84, +0.13 over baseline",
        mint.compare({"baseline": 0.71, "small": 0.74, "xl": 0.84}, label="Accuracy",
                     highlight="xl", baseline="baseline"),
    )
    try:
        out = render_terminal(exp, width=72, color=True, high_res=True)
        plain = render_terminal(exp, width=72, color=False, high_res=True)
    finally:
        plt.close(exp.fig)
    lines = {name: next(ln for ln in out.splitlines() if f" {name}  " in _ANSI_RE.sub("", ln))
             for name in ("xl", "small", "baseline")}
    assert "38;2;" in lines["xl"] and "\x1b[2m" in lines["small"]
    assert "\x1b[39m" in lines["baseline"]
    assert any(ln.lstrip().startswith("▸") and " xl " in ln for ln in plain.splitlines())
    assert any("▒" in ln and "baseline" in ln for ln in plain.splitlines())


def _bench(tmp_path: Path) -> Path:
    path = tmp_path / "bench.csv"
    path.write_text("model,acc\nbaseline,0.71\nsmall,0.74\nlarge,0.82\nxl,0.84\n", encoding="utf-8")
    return path


def test_piped_plot_matrix_has_no_escapes_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bench = _bench(tmp_path)
    for var in ("NO_COLOR", "FORCE_COLOR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    cli_main(["plot", str(bench), "--matrix"])
    piped = capsys.readouterr().out
    assert piped.strip() and "\x1b" not in piped

    monkeypatch.setenv("FORCE_COLOR", "1")
    cli_main(["plot", str(bench), "--matrix"])
    assert "\x1b[" in capsys.readouterr().out

    for off in ({"NO_COLOR": "1"}, {"TERM": "dumb"}):
        for k, v in off.items():
            monkeypatch.setenv(k, v)
        cli_main(["plot", str(bench), "--matrix"])
        assert "\x1b" not in capsys.readouterr().out
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
    cli_main(["plot", str(bench), "--matrix", "--no-color"])
    assert "\x1b" not in capsys.readouterr().out


def test_check_unsupported_or_missing_file_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bench = _bench(tmp_path)
    assert cli_main(["check", str(bench), "--json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and ".csv" in payload["error"] and payload["fix_hint"]

    assert cli_main(["check", str(bench)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "Traceback" not in captured.err
    assert captured.err.startswith("Error:") and "Fix hint:" in captured.err

    for missing in ("missing.pdf", "missing.py"):
        assert cli_main(["check", str(tmp_path / missing), "--json"]) == 2
        err = json.loads(capsys.readouterr().out)
        assert err["ok"] is False and "not found" in err["error"]
