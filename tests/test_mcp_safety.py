"""MCP server safety: mint_check isolation, file-type gate, unknown arguments, themed PNGs.

Tests named ``test_finding_NN_*`` cover findings 8-14 and 16 of the independent safety
review of commit dcd1def (runner and MCP surface), with its concrete inputs.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mintfig.mcp_server import MCPServer

SERVER_CMD = [sys.executable, "-c", "from mintfig.mcp_server import run_stdio_server; raise SystemExit(run_stdio_server())"]


def _call(server: MCPServer, name: str, arguments: dict, msg_id: int = 1) -> dict:
    resp = server.handle_message(
        {"jsonrpc": "2.0", "id": msg_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )
    assert resp is not None
    return resp["result"]


def _good_plot(path: Path) -> Path:
    path.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.bar(['A', 'B'], [10, 25])\n"
        "ax.set_title('B leads at 25', fontsize=12)\n",
        encoding="utf-8",
    )
    return path


def test_mint_check_survives_hostile_scripts_over_stdio(tmp_path: Path) -> None:
    """After sys.exit, os.write(1, ...), input() and an endless loop the server still answers."""
    hostile = {
        "exits.py": "import sys\nimport matplotlib.pyplot as plt\nplt.plot([1, 2])\nsys.exit(0)\n",
        "fd_write.py": "import os\nimport matplotlib.pyplot as plt\nos.write(1, b'garbage\\n')\nplt.plot([1, 2])\n",
        "reads_stdin.py": "import matplotlib.pyplot as plt\ninput()\nplt.plot([1, 2])\n",
        "loops.py": "import matplotlib.pyplot as plt\nwhile True:\n    pass\n",
    }
    for name, src in hostile.items():
        (tmp_path / name).write_text(src, encoding="utf-8")
    good = _good_plot(tmp_path / "good.py")

    env = {**os.environ, "MINTFIG_MCP_CHECK_TIMEOUT": "4", "MPLBACKEND": "Agg"}
    proc = subprocess.Popen(
        SERVER_CMD, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, env=env, cwd=tmp_path,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def ask(msg_id: int, method: str, params: dict | None = None) -> dict:
        req = {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())  # a garbage line here would fail to parse
        assert reply["id"] == msg_id
        return reply

    try:
        msg_id = 1
        for name in hostile:
            reply = ask(msg_id, "tools/call", {"name": "mint_check", "arguments": {"path": str(tmp_path / name)}})
            assert "result" in reply, (name, reply)
            if name != "fd_write.py":  # that one draws a figure and is audited normally
                assert reply["result"]["isError"] is True, (name, reply)
            assert ask(msg_id + 1, "ping")["result"] == {}
            msg_id += 2
        ok = ask(msg_id, "tools/call", {"name": "mint_check", "arguments": {"path": str(good)}})
        assert ok["result"]["isError"] is False
        assert ok["result"]["structuredContent"]["figure_count"] == 1
        assert proc.poll() is None
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)
    assert proc.returncode == 0


def test_mint_check_rejects_non_script_suffix_without_running_it(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    marker = tmp_path / "TXT_RAN"
    notes.write_text(f"open({str(marker)!r}, 'w').write('1')\n", encoding="utf-8")
    result = _call(MCPServer(), "mint_check", {"path": str(notes)})
    assert result["isError"] is True
    sc = result["structuredContent"]
    assert sc["rule"] == "unsupported_file_type"
    assert "mint_plot_file" in sc["fix_hint"]
    assert not marker.exists()


def test_mint_check_missing_module_hint_names_python_argument_and_line(tmp_path: Path) -> None:
    script = tmp_path / "uses_pkg.py"
    script.write_text(
        "import matplotlib.pyplot as plt\nimport not_a_real_pkg_xyz as nr\nplt.plot([1, 2])\n",
        encoding="utf-8",
    )
    result = _call(MCPServer(), "mint_check", {"path": str(script)})
    assert result["isError"] is True
    hint = result["structuredContent"]["fix_hint"]
    assert '"python"' in hint and "--python" in hint
    assert "line 2" in hint and "import not_a_real_pkg_xyz" in hint


def test_mint_check_python_argument_is_used(tmp_path: Path) -> None:
    good = _good_plot(tmp_path / "good.py")
    result = _call(MCPServer(), "mint_check", {"path": str(good), "python": sys.executable})
    assert result["isError"] is False
    missing = _call(MCPServer(), "mint_check", {"path": str(good), "python": str(tmp_path / "no-python")})
    assert missing["isError"] is True


@pytest.mark.parametrize(
    ("tool", "arguments", "bad", "suggest"),
    [
        (
            "mint_explain",
            {"takeaway": "B is 2x A", "panels": [{"kind": "compare", "values": {"A": 1, "B": 2}}], "colour": "red"},
            "colour",
            None,
        ),
        (
            "mint_explain",
            {"takeaway": "B is 2x A", "panels": [{"kind": "compare", "values": {"A": 1, "B": 2}}], "styl": "dark"},
            "styl",
            "style",
        ),
        ("mint_check", {"path": "plot.py", "claims": "B leads"}, "claims", "claim"),
    ],
)
def test_unknown_top_level_arguments_are_rejected(
    tool: str, arguments: dict, bad: str, suggest: str | None
) -> None:
    server = MCPServer()
    schema = next(t for t in server._tools if t["name"] == tool)["inputSchema"]
    assert schema["additionalProperties"] is False
    result = _call(server, tool, arguments)
    assert result["isError"] is True
    sc = result["structuredContent"]
    assert sc["rule"] == "unknown_argument"
    assert repr(bad) in sc["error"]
    assert f"Valid arguments of {tool}:" in sc["fix_hint"]
    if suggest:
        assert f"Did you mean {suggest!r}?" in sc["fix_hint"]


def test_every_tool_schema_is_closed_and_check_takes_python() -> None:
    tools = MCPServer()._tools
    assert all(t["inputSchema"]["additionalProperties"] is False for t in tools)
    check = next(t for t in tools if t["name"] == "mint_check")
    assert check["inputSchema"]["properties"]["python"]["type"] == "string"


def test_mint_explain_png_keeps_text_inside_the_canvas() -> None:
    """E32: the image agents get must be drawn in the figure's theme (no clipped headline)."""
    import numpy as np
    from PIL import Image

    args = {
        "takeaway": "Retrieval reaches 91.4% accuracy at step 600, +7.6 pts over LoRA-only",
        "panels": [
            {
                "kind": "trend",
                "x": [0, 300, 600],
                "series": {"Retrieval": [61, 85, 91.4], "LoRA-only": [60, 78, 83.8]},
                "title": "Validation accuracy",
                "label": "Accuracy",
                "unit": "%",
            }
        ],
        "style": "mint",
    }
    result = _call(MCPServer(), "mint_explain", args)
    assert result["isError"] is False
    data = next(c["data"] for c in result["content"] if c["type"] == "image")
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")).astype(int)
    h, w, _ = img.shape
    bg = img[h - 1, w - 1]
    # The rightmost 1.5% of the canvas must be pure background from top to bottom: text that
    # runs past the edge (headline, end labels) shows up as ink in this strip.
    strip = img[:, w - max(4, int(w * 0.015)) :]
    ink = int((np.abs(strip - bg).max(axis=2) > 40).sum())
    assert ink == 0, f"{ink} ink pixels at the right canvas edge"


# --------------------------------------------------------------------------- review findings 8-14, 16
# Concrete inputs from the independent safety review of commit dcd1def (1-7, 15: test_hooks_safety.py).


def _shell_exe(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("exe_name", ["attacker-executable", "python-but-not-really.sh", "sh"])
def test_finding_08_python_argument_must_be_a_python_interpreter(exe_name: str, tmp_path: Path) -> None:
    marker = tmp_path / "EXE_RAN"
    good = _good_plot(tmp_path / "plot.py")
    exe = _shell_exe(tmp_path / exe_name, f"touch {marker}") if exe_name != "sh" else Path("/bin/sh")
    result = _call(MCPServer(), "mint_check", {"path": str(good), "python": str(exe)})
    assert result["isError"] is True
    assert result["structuredContent"]["rule"] == "invalid_python"
    assert "fix_hint" in result["structuredContent"]
    assert not marker.exists()


def test_finding_08_python_named_impostor_fails_the_probe(tmp_path: Path) -> None:
    good = _good_plot(tmp_path / "plot.py")
    (tmp_path / "bin").mkdir()
    fake = _shell_exe(tmp_path / "bin" / "python3", "exit 0")
    result = _call(MCPServer(), "mint_check", {"path": str(good), "python": str(fake)})
    assert result["isError"] is True and result["structuredContent"]["rule"] == "invalid_python"


def test_finding_09_timeout_kills_descendants_holding_the_pipes(tmp_path: Path) -> None:
    from mintfig.figcheck import check_script

    pid_file = tmp_path / "child.pid"
    script = tmp_path / "spawner.py"
    script.write_text(
        "import subprocess, sys\n"
        "import matplotlib.pyplot as plt\n"
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\"])\n"
        "while True:\n    pass\n",
        encoding="utf-8",
    )
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        check_script(script, isolated=True, timeout=3)
    assert time.monotonic() - start < 25
    pid = int(pid_file.read_text(encoding="utf-8"))
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, 9)
        pytest.fail("the script's child process outlived the timeout")


def test_finding_10_mint_check_is_declared_as_code_execution() -> None:
    tools = {t["name"]: t for t in MCPServer()._tools}
    check = tools["mint_check"]
    assert "executes the file's code" in check["description"] and "not a sandbox" in check["description"]
    assert check["annotations"]["readOnlyHint"] is False
    assert check["annotations"]["openWorldHint"] is True
    assert check["annotations"]["destructiveHint"] is True
    for tool in tools.values():
        assert {"readOnlyHint", "destructiveHint", "openWorldHint"} <= set(tool["annotations"]), tool["name"]
    assert tools["mint_chip"]["annotations"]["readOnlyHint"] is True


def test_finding_11_captured_output_and_report_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mintfig import figcheck

    loud = tmp_path / "loud.py"
    loud.write_text("import os\nimport matplotlib\nos.write(1, b'x' * 20_000_000)\nos._exit(3)\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as info:
        figcheck.check_script(loud, isolated=True, timeout=30)
    assert len(str(info.value)) < 2 * figcheck._MAX_CAPTURE_BYTES

    good = _good_plot(tmp_path / "good.py")
    monkeypatch.setattr(figcheck, "_MAX_REPORT_BYTES", 10)
    with pytest.raises(RuntimeError, match="larger than"):
        figcheck.check_script(good, isolated=True, timeout=30)


def test_finding_12_interpreter_probe_does_not_read_our_stdin(tmp_path: Path) -> None:
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    seen = tmp_path / "seen.txt"
    probe = _shell_exe(venv / "bin" / "python", f'IFS= read -r line; printf "%s" "$line" > {seen}; exit 0')
    code = (
        "import sys; from mintfig.figcheck import _venv_has_matplotlib; "
        f"_venv_has_matplotlib({str(venv)!r}, {str(probe)!r})"
    )
    subprocess.run([sys.executable, "-c", code], input='{"jsonrpc": "2.0", "id": 7}\n', text=True, timeout=60, check=True)
    assert "jsonrpc" not in (seen.read_text(encoding="utf-8") if seen.exists() else "")


SPEC = {"takeaway": "B is 2x A", "panels": [{"kind": "compare", "values": {"A": 1, "B": 2}}]}
TOOL_ARGS = {
    "mint_explain": dict(SPEC),
    "mint_card": {"takeaway": "Latency fell 38%", "metrics": [{"label": "p99", "value": "248 ms", "delta": "-38%"}]},
    "mint_poster": dict(SPEC),
    "mint_bento": {"tiles": [{"value": "2x", "label": "faster"}]},
    "mint_edit": {"figure": dict(SPEC), "takeaway": "B is 2x A"},
    "mint_diff": {"base": {"parse": 100.0, "route": 50.0}, "head": {"parse": 80.0, "route": 75.0}},
}


@pytest.mark.parametrize("tool", list(TOOL_ARGS))
def test_finding_13_out_cannot_overwrite_other_files_or_escape(
    tool: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    work, tmpdir, elsewhere = tmp_path / "work", tmp_path / "tmp", tmp_path / "elsewhere"
    for d in (work, tmpdir, elsewhere):
        d.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(tempfile, "tempdir", str(tmpdir))
    victim = elsewhere / "victim.sh"
    victim.write_text("#!/bin/sh\necho keep\n", encoding="utf-8")
    link = work / "figure.png"
    link.symlink_to(victim)
    server = MCPServer()
    for out in (str(link), str(victim), str(elsewhere / "new" / "deep" / "fig.png"), "../elsewhere/x.py"):
        result = _call(server, tool, {**TOOL_ARGS[tool], "out": out})
        assert result["isError"] is True, (tool, out)
        assert result["structuredContent"]["rule"] == "invalid_out", (tool, out, result["structuredContent"])
    assert victim.read_text(encoding="utf-8") == "#!/bin/sh\necho keep\n"
    assert not (elsewhere / "new").exists()
    ok = _call(server, tool, {**TOOL_ARGS[tool], "out": str(elsewhere / "fig.png")})  # existing folder: allowed
    assert ok["isError"] is False and (elsewhere / "fig.png").is_file()
    ok = _call(server, tool, {**TOOL_ARGS[tool], "out": "sub/dir/fig.svg"})  # new folder under cwd: allowed
    assert ok["isError"] is False and (work / "sub" / "dir" / "fig.svg").is_file()


def test_finding_13_plot_file_out_is_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "d.csv"
    data.write_text("name,value\na,1\nb,2\nc,3\n", encoding="utf-8")
    victim = tmp_path / "keep.txt"
    victim.write_text("keep", encoding="utf-8")
    (tmp_path / "out.png").symlink_to(victim)
    result = _call(MCPServer(), "mint_plot_file", {"path": str(data), "out": str(tmp_path / "out.png")})
    assert result["isError"] is True and result["structuredContent"]["rule"] == "invalid_out"
    assert victim.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("raw", ["inf", "-inf", "nan", "0", "-5", "1e9", "abc"])
def test_finding_14_unbounded_check_timeout_is_rejected(raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from mintfig.mcp_server import _check_timeout_s

    monkeypatch.setenv("MINTFIG_MCP_CHECK_TIMEOUT", raw)
    assert _check_timeout_s() == 60.0
    monkeypatch.setenv("MINTFIG_MCP_CHECK_TIMEOUT", "12.5")
    assert _check_timeout_s() == 12.5


def test_finding_16_failed_run_is_never_retried_after_user_code_ran(tmp_path: Path) -> None:
    from mintfig.figcheck import check_script

    proj = tmp_path / "proj"
    (proj / ".venv" / "bin").mkdir(parents=True)
    _shell_exe(proj / ".venv" / "bin" / "python", f'exec "{sys.executable}" "$@"')  # wrapper: no pyvenv.cfg
    marker = tmp_path / "ran.log"
    script = proj / "plot.py"
    script.write_text(
        "import matplotlib.pyplot as plt\n"
        f"open({str(marker)!r}, 'a').write('x\\n')\n"
        "raise ImportError(\"No module named 'matplotlib'\")\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        check_script(script)
    assert marker.read_text(encoding="utf-8").count("x") == 1


# --------------------------------------------------------------------------- second review (round 2)


def test_review2_item6_python_probe_output_is_capped_and_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mintfig import mcp_server

    monkeypatch.setattr(mcp_server, "_PYTHON_PROBE_TIMEOUT_S", 2.0)
    (tmp_path / "bin").mkdir()
    noisy = _shell_exe(tmp_path / "bin" / "python3", "while :; do echo yyyyyyyyyyyyyyyyyyyyyyyy; done")
    start = time.monotonic()
    result = _call(MCPServer(), "mint_check", {"path": str(_good_plot(tmp_path / "plot.py")), "python": str(noisy)})
    assert time.monotonic() - start < 15
    assert result["isError"] is True and result["structuredContent"]["rule"] == "invalid_python"


def test_review2_item6_venv_probe_does_not_wait_on_inherited_pipes(tmp_path: Path) -> None:
    from mintfig.figcheck import _venv_has_matplotlib

    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    probe = _shell_exe(venv / "bin" / "python", "sleep 30 &\nexit 0")  # the child keeps stdout open
    start = time.monotonic()
    assert _venv_has_matplotlib(venv, probe) is True
    assert time.monotonic() - start < 4


def test_review2_item7_mint_check_resolves_symlinks_before_the_suffix_check(tmp_path: Path) -> None:
    marker = tmp_path / "TXT_RAN"
    notes = tmp_path / "notes.txt"
    notes.write_text(f"import matplotlib.pyplot as plt\nopen({str(marker)!r}, 'w').write('1')\n", encoding="utf-8")
    link = tmp_path / "plot.py"
    link.symlink_to(notes)
    result = _call(MCPServer(), "mint_check", {"path": str(link)})
    assert result["isError"] is True and result["structuredContent"]["rule"] == "unsupported_file_type"
    assert not marker.exists()
    good = _good_plot(tmp_path / "real.py")
    (tmp_path / "alias.py").symlink_to(good)  # a same-suffix link is fine
    assert _call(MCPServer(), "mint_check", {"path": str(tmp_path / "alias.py")})["isError"] is False


def test_review2_item8_windows_tree_end_is_attempted_even_after_worker_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    from mintfig import figcheck

    calls: list[list[str]] = []

    class _Exited:
        pid = 43210

        def poll(self) -> int:
            return 0

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(figcheck.os, "name", "nt")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(list(cmd)))
    figcheck._kill_process_group(_Exited())
    assert calls == [["taskkill", "/F", "/T", "/PID", "43210"]]


def test_review2_item8_escaped_descendant_does_not_block_the_runner(tmp_path: Path) -> None:
    from mintfig import figcheck

    pid_file = tmp_path / "escaped.pid"
    child = f"import os, time; os.setsid(); open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    cmd = [sys.executable, "-c", f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"]
    start = time.monotonic()
    code, _, _, timed_out = figcheck._run_capped(cmd, timeout=10)
    elapsed = time.monotonic() - start
    for _ in range(50):
        if pid_file.exists() and pid_file.read_text(encoding="utf-8"):
            break
        time.sleep(0.1)
    try:
        assert code == 0 and not timed_out
        assert elapsed < 2 * figcheck._READER_JOIN_S + 5  # readers joined with a bound, then abandoned
    finally:
        if pid_file.exists() and pid_file.read_text(encoding="utf-8"):
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), 9)
