"""The MCP extension point: ``register_tool`` and the ``mintfig.mcp`` entry-point group."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mintfig import mcp_server
from mintfig.mcp_server import MCPServer, register_tool

BUILTINS = [
    "mint_explain",
    "mint_check",
    "mint_plot_file",
    "mint_card",
    "mint_poster",
    "mint_compose",
    "mint_edit",
    "mint_diff",
    "mint_chip",
    "mint_config",
    "mint_memory",
]


def _definition(name: str = "demo_echo", **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        "description": "Echo a word back (test tool).",
        "inputSchema": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
        **extra,
    }


def _echo(args: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": args["word"]}], "structuredContent": {"word": args["word"]}}


def _ep(name: str, hook: Any) -> SimpleNamespace:
    return SimpleNamespace(name=name, value=f"plugin_{name}:register", load=lambda: hook)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh registry, no installed plugins, and plugin loading not yet done."""
    monkeypatch.setattr(mcp_server, "_EXTENSION_TOOLS", {})
    monkeypatch.setattr(mcp_server, "_LOADED_TOOL_PLUGINS", set())
    monkeypatch.setattr(mcp_server, "TOOL_PLUGIN_ERRORS", {})
    monkeypatch.setattr(mcp_server, "_tool_entry_points", list)
    monkeypatch.delenv("MINTFIG_MCP_PLUGINS", raising=False)


def _call(server: MCPServer, name: str, arguments: dict) -> dict:
    return server.handle_message(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )


def test_registered_tool_is_listed_after_the_builtins_and_called() -> None:
    register_tool(_definition(), _echo)
    server = MCPServer()
    names = [t["name"] for t in server._tools]
    assert names[: len(BUILTINS)] == BUILTINS and names[len(BUILTINS) :] == ["demo_echo"]
    tool = server._tools[-1]
    assert tool["inputSchema"]["additionalProperties"] is False
    assert tool["annotations"]["readOnlyHint"] is False and tool["annotations"]["openWorldHint"] is True
    reply = _call(server, "demo_echo", {"word": "hello"})
    assert reply["result"]["structuredContent"] == {"word": "hello"} and reply["result"]["isError"] is False
    bad = _call(server, "demo_echo", {"word": "x", "extra": 1})["result"]
    assert bad["isError"] and bad["structuredContent"]["rule"] == "unknown_argument"


def test_plugins_off_serves_builtins_only(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tool(_definition(), _echo)
    assert [t["name"] for t in MCPServer(plugins=False)._tools] == BUILTINS
    monkeypatch.setenv("MINTFIG_MCP_PLUGINS", "0")
    assert [t["name"] for t in MCPServer()._tools] == BUILTINS


@pytest.mark.parametrize(
    ("definition", "error"),
    [
        (_definition("mint_check"), ValueError),
        (_definition("bad name!"), ValueError),
        ({**_definition(), "inputSchema": {"type": "array"}}, ValueError),
        ({**_definition(), "description": ""}, ValueError),
        ("not a dict", TypeError),
    ],
)
def test_malformed_definitions_are_rejected(definition: Any, error: type) -> None:
    with pytest.raises(error):
        register_tool(definition, _echo)


def test_taken_name_needs_replace() -> None:
    register_tool(_definition(), _echo)
    with pytest.raises(ValueError, match="already registered"):
        register_tool(_definition(), _echo)
    register_tool(_definition(description="Echo, v2."), _echo, replace=True)
    assert mcp_server._EXTENSION_TOOLS["demo_echo"][0]["description"] == "Echo, v2."


def test_entry_points_load_once_and_a_broken_plugin_is_skipped(monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[str] = []

    def good() -> None:
        calls.append("good")
        register_tool(_definition("good_tool"), _echo)

    def half_broken() -> None:
        register_tool(_definition("half_tool"), _echo)
        raise RuntimeError("plugin bug")

    def exits() -> None:
        raise SystemExit(3)

    eps = [_ep("broken", half_broken), _ep("good", good), _ep("exits", exits),
           SimpleNamespace(name="noimport", value="nope:register", load=lambda: (_ for _ in ()).throw(ImportError("gone")))]
    monkeypatch.setattr(mcp_server, "_tool_entry_points", lambda: eps)
    server = MCPServer()
    names = [t["name"] for t in server._tools]
    assert names == [*BUILTINS, "good_tool"]  # the half-registered tool was rolled back
    assert set(mcp_server.TOOL_PLUGIN_ERRORS) == {"broken", "exits", "noimport"}
    assert "plugin bug" in capsys.readouterr().err
    MCPServer()
    assert calls == ["good"]  # loaded once per process


def test_handler_errors_and_bad_results_become_error_results() -> None:
    class Hinted(ValueError):
        fix_hint = "Pass a shorter word."
        rule = "word_too_long"

    def raises(_args: Any) -> dict:
        raise Hinted("too long")

    register_tool(_definition("raiser"), raises)
    register_tool(_definition("liar"), lambda _args: "not a result")
    server = MCPServer()
    err = _call(server, "raiser", {"word": "x"})["result"]
    assert err["isError"] and err["structuredContent"]["fix_hint"] == "Pass a shorter word."
    assert err["structuredContent"]["rule"] == "word_too_long"
    assert _call(server, "liar", {"word": "x"})["result"]["isError"] is True


def test_a_figure_result_updates_the_app_viewer() -> None:
    def figure_tool(_args: Any) -> dict:
        return {
            "content": [{"type": "text", "text": "fig"}],
            "structuredContent": {"tool": "fig_tool", "takeaway": "T", "ship": True, "html": "<div>f</div>",
                                  "text": "fig", "facts": {"a": [{"sentence": "Rwp: 4.1%"}]}, "issues": []},
        }

    register_tool(_definition("fig_tool"), figure_tool)
    server = MCPServer()
    assert server.last_figure is None
    _call(server, "fig_tool", {"word": "x"})
    assert server.last_figure["facts"] == ["Rwp: 4.1%"] and server.last_figure["html"] == "<div>f</div>"
    # The App embeds the figure as script-safe JSON (< and > escaped).
    assert mcp_server._safe_json_for_script("<div>f</div>")[1:-1] in server.render_app_html()
