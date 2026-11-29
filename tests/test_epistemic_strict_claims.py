"""``strict_claims``: a bound, contradicted takeaway number warns by default and blocks
``ship`` only when asked, through every entry point (keyword, environment, CLI, MCP)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig.cli import main as cli_main
from mintfig.figcheck import check_script
from mintfig.mcp_server import MCPServer

CLAIM = "Full model beats no retrieval by 12 points of accuracy"
SCRIPT = f"""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(["full model", "no retrieval"], [0.82, 0.74])
ax.set_ylabel("Accuracy", fontsize=11)
ax.tick_params(labelsize=11)
ax.set_title({CLAIM!r}, fontsize=14)
fig.tight_layout()
fig.savefig("out.png", dpi=100)
"""


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINTFIG_STRICT_CLAIMS", raising=False)


def _bars() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(["full model", "no retrieval"], [0.82, 0.74])
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.tick_params(labelsize=11)
    return fig


def _mismatch(issues: list[dict]) -> dict:
    return next(i for i in issues if i["rule"] == "claim_number_mismatch")


def test_check_keyword_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    default = mint.check(_bars(), CLAIM, dpi=100)
    hit = _mismatch(default["issues"])
    assert default["ship"] is True and hit["blocks_ship"] is False and hit["severity"] == "warning"
    assert "8 points" in hit["message"]
    assert mint.check(_bars(), CLAIM, dpi=100, strict_claims=True)["ship"] is False
    monkeypatch.setenv("MINTFIG_STRICT_CLAIMS", "1")
    assert mint.check(_bars(), CLAIM, dpi=100)["ship"] is False
    assert mint.check(_bars(), CLAIM, dpi=100, strict_claims=False)["ship"] is True
    plt.close("all")


def test_explain_with_a_matplotlib_figure_follows_the_same_rule() -> None:
    default = mint.explain(CLAIM, _bars())
    assert default.ship is True and _mismatch(default.issues)["severity"] == "warning"
    assert mint.explain(CLAIM, _bars(), strict_claims=True).ship is False
    plt.close("all")


def test_check_script_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "plot.py"
    script.write_text(SCRIPT, encoding="utf-8")
    assert check_script(script)[0]["ship"] is True
    assert check_script(script, strict_claims=True)[0]["ship"] is False
    cli_main(["check", str(script)])
    assert "SHIP" in capsys.readouterr().out
    cli_main(["check", str(script), "--strict-claims"])
    assert "FIX FIRST" in capsys.readouterr().out
    import os

    assert "MINTFIG_STRICT_CLAIMS" not in os.environ  # restored after an in-process run


def test_mcp_check_takes_strict_claims(tmp_path: Path) -> None:
    script = tmp_path / "plot.py"
    script.write_text(SCRIPT, encoding="utf-8")
    server = MCPServer()

    def call(**extra: object) -> dict:
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "mint_check", "arguments": {"path": str(script), **extra}}}
        resp = server.handle_message(req)
        assert resp is not None and "result" in resp, resp
        return resp["result"]["structuredContent"]

    assert call()["ship"] is True
    assert call(strict_claims=True)["ship"] is False
    tools = {t["name"]: t for t in server._tools}
    for name in ("mint_explain", "mint_check", "mint_plot_file", "mint_card", "mint_edit"):
        assert tools[name]["inputSchema"]["properties"]["strict_claims"]["type"] == "boolean"
