"""MCP server safety: mint_check isolation, file-type gate, unknown arguments, themed PNGs."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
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
