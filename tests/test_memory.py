"""Tests for mintfig.memory: auto-recording, recall/search, tamper resistance, CLI, and MCP."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import mintfig as mint
from mintfig.memory import (
    MemoryError,
    clear,
    get,
    last,
    prune,
    recent,
    record,
)


def test_explain_save_automatically_records_memory_and_recalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mem_file = tmp_path / "memory.jsonl"
    monkeypatch.setenv("MINT_MEMORY_PATH", str(mem_file))
    monkeypatch.delenv("MINT_MEMORY", raising=False)
    monkeypatch.chdir(tmp_path)

    out_png = tmp_path / "latency_starlight.png"
    exp = mint.explain(
        "Checkout latency reaches 1,840 ms, 4x higher than search",
        mint.compare({"checkout": 1840, "search": 460, "auth": 310}),
        style="starlight",
    )
    try:
        exp.save(out_png)
    finally:
        plt.close(exp.fig)

    assert mem_file.exists()
    if hasattr(os, "getuid"):
        assert stat.S_IMODE(mem_file.stat().st_mode) == 0o600

    entry = last()
    assert entry is not None
    assert entry.kind == "explain"
    assert entry.style == "starlight"
    assert entry.output_path == str(out_png.resolve())
    assert entry.cwd == str(tmp_path.resolve())
    assert entry.format == "png"
    assert entry.file_exists is True
    assert entry.spec_path == str(out_png.resolve())
    assert "compare" in entry.panel_kinds
    assert "Checkout latency" in entry.takeaway

    # Lookup by exact ID, prefix, 'last', and '-1'
    assert get(entry.id) == entry
    assert get(entry.id[:12]) == entry
    assert get("last") == entry
    assert get("-1") == entry


def test_memory_filtering_search_existing_only_and_prune(tmp_path: Path) -> None:
    mem_file = tmp_path / "memory.jsonl"
    p1 = tmp_path / "fig1.png"
    p2 = tmp_path / "fig2.webp"
    p3 = tmp_path / "fig3.png"
    p1.write_bytes(b"png")
    p2.write_bytes(b"webp")
    # p3 intentionally does not exist on disk

    e1 = record(p1, kind="matter", takeaway="Caffeine 3D ink render", style="ink_paper", config={"render_style": "ink"}, path=mem_file)
    e2 = record(p2, kind="animation", takeaway="SrTiO3 starlight turntable", style="starlight", config={"render_style": "starlight", "fps": 25}, path=mem_file)
    e3 = record(p3, kind="explain", takeaway="Revenue forecast", style="folio", path=mem_file)
    assert e1 and e2 and e3

    # Newest first
    all_items = recent(10, path=mem_file)
    assert [e.id for e in all_items] == [e3.id, e2.id, e1.id]

    # Filter by style, kind, query, existing_only
    assert [e.id for e in recent(10, style="starlight", path=mem_file)] == [e2.id]
    assert [e.id for e in recent(10, kind="matter", path=mem_file)] == [e1.id]
    assert [e.id for e in recent(10, query="caffeine", path=mem_file)] == [e1.id]
    assert [e.id for e in recent(10, existing_only=True, path=mem_file)] == [e2.id, e1.id]
    assert get("-2", path=mem_file) == e2

    # Prune and clear
    assert prune(2, path=mem_file) == 1
    assert len(recent(10, path=mem_file)) == 2
    assert clear(path=mem_file) == 2
    assert recent(10, path=mem_file) == []


def test_memory_opt_out_and_security_tamper_resistance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mem_file = tmp_path / "memory.jsonl"
    monkeypatch.setenv("MINT_MEMORY", "0")
    assert record(tmp_path / "a.png", takeaway="ignored", path=mem_file) is None
    monkeypatch.delenv("MINT_MEMORY", raising=False)

    # Symlink refusal on both read and write
    real_f = tmp_path / "real.jsonl"
    real_f.write_text("", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real_f)
    assert recent(5, path=link) == []
    with pytest.raises(MemoryError, match="symlink"):
        record(tmp_path / "a.png", takeaway="blocked", path=link)

    # World-writable refusal on read
    if hasattr(os, "getuid"):
        record(tmp_path / "b.png", takeaway="trusted", path=mem_file)
        assert len(recent(5, path=mem_file)) == 1
        mem_file.chmod(0o666)
        assert recent(5, path=mem_file) == []
        mem_file.chmod(0o600)
        assert len(recent(5, path=mem_file)) == 1


def test_memory_cli_and_mcp_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mintfig.cli import main
    from mintfig.mcp_server import MCPServer

    mem_file = tmp_path / "memory.jsonl"
    monkeypatch.setenv("MINT_MEMORY_PATH", str(mem_file))
    monkeypatch.delenv("MINT_MEMORY", raising=False)

    fig_p = tmp_path / "starlight_molecule.png"
    fig_p.write_bytes(b"fake-png")
    entry = record(
        fig_p,
        kind="matter",
        takeaway="Caffeine glows in starlight style",
        style="starlight",
        panel_kinds=("matter.molecule3d",),
        config={"render_style": "starlight"},
        path=mem_file,
    )
    assert entry is not None

    # CLI recall
    assert main(["memory", "last", "--path", str(mem_file), "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["id"] == entry.id
    assert cli_out["output_path"] == str(fig_p.resolve())
    assert cli_out["config"]["render_style"] == "starlight"

    # MCP tool mint_memory
    server = MCPServer(plugins=False)
    res_last = server._tool_mint_memory({"action": "last"})
    assert res_last["isError"] is False
    assert res_last["structuredContent"]["entry"]["id"] == entry.id

    res_search = server._tool_mint_memory({"action": "search", "query": "starlight"})
    assert res_search["structuredContent"]["count"] == 1

    res_get = server._tool_mint_memory({"action": "get", "entry_id": "last"})
    assert res_get["structuredContent"]["entry"]["style"] == "starlight"

    res_clear = server._tool_mint_memory({"action": "clear"})
    assert res_clear["structuredContent"]["removed"] == 1
