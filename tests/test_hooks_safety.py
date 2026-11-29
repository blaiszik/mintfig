"""The PostToolUse hook never runs code the user did not ask to run.

Default install: no execution on any Bash event; only a just-written/edited plotting file
that passes the AST safety gate is run. ``MINTFIG_HOOK_BASH=1`` opts in to auditing after
``python x.py`` (Python runner at the command head, same gate).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from mintfig.hooks import (
    HOOK_BASH_ENV,
    HOOK_MATCHER,
    HOOK_MATCHER_WITH_BASH,
    _extract_py_paths_from_bash,
    format_hook_status,
    hook_status,
    install_hook,
    run_hook,
)

READ_ONLY_COMMANDS = (
    "cat {s}",
    "head -20 {s}",
    "wc -l {s}",
    "grep -n savefig {s}",
    "git diff {s}",
    "cp {s} copy.py",
    "ls *.py && cat {s}",
    "sed -n 1,5p {s} | less",
    "echo {s}",
    "python -m pytest {s}",
    "python -c 'import {stem}'",
    "pytest {s}",
    "uv run pytest {s}",
)
RUNNER_COMMANDS = (
    "python {s}",
    "python3 -u {s} --fast",
    "MPLBACKEND=Agg python3.12 {s}",
    "uv run python {s}",
    "uv run --with pandas {s}",
    "cd . && python {s} 2>&1 | tail -5",
)


def _side_effect_plot(path: Path, log: Path) -> Path:
    path.write_text(
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        f"open({str(log)!r}, 'a').write('x\\n')\n"
        "fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)\n"
        "ax.bar(['a', 'b'], [1, 2])\n"
        "ax.set_title('b is 2', fontsize=14)\n"
        "fig.savefig('o.png')\n",
        encoding="utf-8",
    )
    return path


def _unsafe_plot(path: Path, log: Path) -> Path:
    path.write_text(
        "import subprocess\n"
        "import time\n"
        "import matplotlib.pyplot as plt\n"
        f"open({str(log)!r}, 'a').write('x\\n')\n"
        "time.sleep(3)\n"
        "plt.plot([1, 2], [3, 4])\n",
        encoding="utf-8",
    )
    return path


def _runs(log: Path) -> int:
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


def _bash(cmd: str, cwd: Path) -> str:
    return json.dumps(
        {"hook_event_name": "PostToolUse", "tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(cwd)}
    )


def _edit(tool: str, path: Path) -> str:
    key = "notebook_path" if tool == "NotebookEdit" else "file_path"
    return json.dumps({"hook_event_name": "PostToolUse", "tool_name": tool, "tool_input": {key: str(path)}})


@pytest.mark.parametrize("template", READ_ONLY_COMMANDS + RUNNER_COMMANDS)
def test_default_config_never_executes_on_bash(
    template: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(HOOK_BASH_ENV, raising=False)
    log = tmp_path / "ran.log"
    script = _side_effect_plot(tmp_path / "side.py", log)
    assert run_hook(_bash(template.format(s=script.name, stem=script.stem), tmp_path)) == (0, "")
    assert _runs(log) == 0


@pytest.mark.parametrize("template", READ_ONLY_COMMANDS)
def test_opt_in_still_ignores_commands_that_only_mention_a_script(
    template: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(HOOK_BASH_ENV, "1")
    log = tmp_path / "ran.log"
    script = _side_effect_plot(tmp_path / "side.py", log)
    run_hook(_bash(template.format(s=script.name, stem=script.stem), tmp_path))
    assert _runs(log) == 0


def test_opt_in_audits_after_python_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(HOOK_BASH_ENV, "1")
    log = tmp_path / "ran.log"
    script = _side_effect_plot(tmp_path / "side.py", log)
    assert run_hook(_bash(f"python {script.name}", tmp_path))[0] == 0
    assert _runs(log) == 1


def test_bash_runner_extraction_table() -> None:
    for template in READ_ONLY_COMMANDS:
        assert _extract_py_paths_from_bash(template.format(s="side.py", stem="side")) == [], template
    for template in RUNNER_COMMANDS:
        assert _extract_py_paths_from_bash(template.format(s="side.py", stem="side")) == ["side.py"], template
    assert _extract_py_paths_from_bash("./plot.py") == ["./plot.py"]
    assert _extract_py_paths_from_bash("python -W ignore plot.py") == ["plot.py"]
    assert _extract_py_paths_from_bash("poetry run python a.py; python b.py") == ["a.py", "b.py"]


@pytest.mark.parametrize("bash_opt_in", [False, True])
def test_unsafe_script_never_executes_on_any_event(
    bash_opt_in: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if bash_opt_in:
        monkeypatch.setenv(HOOK_BASH_ENV, "1")
    else:
        monkeypatch.delenv(HOOK_BASH_ENV, raising=False)
    log = tmp_path / "ran.log"
    heavy = _unsafe_plot(tmp_path / "heavy.py", log)
    payloads = [_edit(tool, heavy) for tool in ("Write", "Edit", "MultiEdit")]
    payloads.append(json.dumps({"hook_event_name": "afterFileEdit", "file_path": str(heavy)}))
    payloads.append(json.dumps({"script": str(heavy)}))
    payloads += [
        _bash(cmd, tmp_path)
        for cmd in ("grep -n sleep heavy.py", "cat heavy.py", "python heavy.py", "uv run heavy.py")
    ]
    for payload in payloads:
        assert run_hook(payload) == (0, ""), payload
    assert _runs(log) == 0


@pytest.mark.parametrize("tool", ["Write", "Edit", "MultiEdit"])
def test_safe_plot_written_or_edited_is_audited_once(tool: str, tmp_path: Path) -> None:
    log = tmp_path / "ran.log"
    script = _side_effect_plot(tmp_path / "side.py", log)
    assert run_hook(_edit(tool, script))[0] == 0
    assert _runs(log) == 1


def _notebook(path: Path, cells: list[str]) -> Path:
    path.write_text(
        json.dumps(
            {
                "cells": [{"cell_type": "code", "metadata": {}, "source": c} for c in cells],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_edited_notebook_is_audited_behind_the_same_gate(tmp_path: Path) -> None:
    log = tmp_path / "ran.log"
    bad = _notebook(
        tmp_path / "bad.ipynb",
        [
            "%matplotlib inline\n!pip install nothing\nimport matplotlib.pyplot as plt",
            (
                f"open({str(log)!r}, 'a').write('x\\n')\n"
                "fig, ax = plt.subplots(figsize=(10, 6), dpi=150)\n"
                "ax.bar(['A', 'B', 'C'], [10, 20, 30])\n"
                "ax.set_title('C beats A by 99 points', fontsize=6)\n"
                "ax.tick_params(labelsize=5)"
            ),
        ],
    )
    rc, out = run_hook(_edit("NotebookEdit", bad))
    assert rc == 0 and _runs(log) == 1
    assert "bad.ipynb" in json.loads(out)["hookSpecificOutput"]["additionalContext"]

    unsafe = _notebook(
        tmp_path / "unsafe.ipynb",
        ["import subprocess\nimport matplotlib.pyplot as plt", f"open({str(log)!r}, 'a').write('x\\n')"],
    )
    for tool in ("Write", "NotebookEdit"):
        assert run_hook(_edit(tool, unsafe)) == (0, "")
    assert _runs(log) == 1


def test_status_reports_matcher_and_bash_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(HOOK_BASH_ENV, raising=False)
    install_hook(root=tmp_path, targets=("claude",))
    st = hook_status(root=tmp_path, targets=("claude",))["claude"]
    assert st["matcher"] == HOOK_MATCHER and st["bash_events"] is False and st["current"] is True
    assert "audits after `python x.py`: off" in format_hook_status({"claude": st})

    install_hook(root=tmp_path, targets=("claude",), bash_events=True)
    assert hook_status(root=tmp_path, targets=("claude",))["claude"]["bash_events"] is False
    monkeypatch.setenv(HOOK_BASH_ENV, "1")
    st = hook_status(root=tmp_path, targets=("claude",))["claude"]
    assert st["matcher"] == HOOK_MATCHER_WITH_BASH and st["bash_events"] is True

    # A v0.3.5 install ("Bash|Write|Edit") is reported as outdated, not silently "fine".
    settings = tmp_path / ".claude" / "settings.json"
    data = json.loads(settings.read_text(encoding="utf-8"))
    data["hooks"]["PostToolUse"][0]["matcher"] = "Bash|Write|Edit"
    settings.write_text(json.dumps(data), encoding="utf-8")
    st = hook_status(root=tmp_path, targets=("claude",))["claude"]
    assert st["current"] is False
    assert "outdated matcher" in format_hook_status({"claude": st})
    install_hook(root=tmp_path, targets=("claude",))
    assert hook_status(root=tmp_path, targets=("claude",))["claude"]["matcher"] == HOOK_MATCHER
