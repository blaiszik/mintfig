"""Agent PostToolUse hooks that suggest ``mintfig check`` after a plotting file is edited.

Policy: **suggest, don't run.** By default the hook executes nothing and imports nothing
from the user's project. After a successful Write / Edit / MultiEdit / NotebookEdit
(Claude Code), ``apply_patch`` (Codex) or file edit (Cursor) of a ``.py`` / ``.ipynb``
file that imports Matplotlib or Seaborn (decided from the AST), it returns one short,
non-blocking note asking the agent to run ``mintfig check <path>``; the agent then runs
it through its own permission prompt.

Opt-in automatic execution needs both ``mintfig hook --install --auto-run`` (the installed
command becomes ``mintfig hook run --auto-run``) and ``MINTFIG_HOOK_AUTORUN=1`` in the
agent's environment. Auto-run executes the file's code with the user's permissions.
:func:`autorun_gate` is only a filter that skips obvious non-plot scripts (imports
outside a short list, file writers, dynamic code); a file it lets through runs in a
``python -I`` subprocess with a timeout, on the exact bytes that were filtered.
``--bash`` plus ``MINTFIG_HOOK_BASH=1`` additionally audits after ``python plot.py``
(auto-run only).
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

HOOK_TARGETS: tuple[str, ...] = ("claude", "cursor", "codex")
HOOK_AUTORUN_FLAG: str = "--auto-run"
HOOK_AUTORUN_ENV: str = "MINTFIG_HOOK_AUTORUN"
HOOK_BASH_ENV: str = "MINTFIG_HOOK_BASH"


def _hook_shell_command(args: str = "") -> str:
    return (
        f"sh -c 'if command -v mintfig >/dev/null 2>&1; then exec mintfig hook run{args}; "
        f"elif command -v uvx >/dev/null 2>&1; then exec uvx mintfig hook run{args}; fi'"
    )


#: Default (suggest-only) hook command. The same string as v0.3.4/v0.3.5 installs, which
#: therefore become suggest-only when the package is upgraded.
HOOK_COMMAND: str = _hook_shell_command()
#: Hook command written by ``--auto-run``; it still runs nothing unless MINTFIG_HOOK_AUTORUN=1.
HOOK_COMMAND_AUTORUN: str = _hook_shell_command(f" {HOOK_AUTORUN_FLAG}")
# Commands earlier mintfig versions wrote. An entry is mintfig's only if its command is
# exactly one of these (never a substring match), so unrelated user hooks are left alone.
_LEGACY_COMMANDS = frozenset({"mintfig hook run", "uvx mintfig hook run"})
_OWN_COMMANDS = frozenset({HOOK_COMMAND, HOOK_COMMAND_AUTORUN}) | _LEGACY_COMMANDS

HOOK_MATCHER: str = "Write|Edit|MultiEdit|NotebookEdit"
HOOK_MATCHER_WITH_BASH: str = f"Bash|{HOOK_MATCHER}"
# Codex reports file edits as tool_name "apply_patch"; its matcher also accepts Edit/Write.
CODEX_MATCHER: str = "apply_patch|Edit|Write"
CODEX_MATCHER_WITH_BASH: str = f"Bash|{CODEX_MATCHER}"

_CLAUDE_EDIT_TOOLS = frozenset({"Write", "Edit", "MultiEdit", "NotebookEdit"})
_EDIT_PATH_KEYS = ("file_path", "notebook_path")
_CURSOR_PATH_KEYS = ("file_path", "path", "target_file")
_AUDIT_SUFFIXES = (".py", ".ipynb")
_PLOT_MODULES = frozenset({"matplotlib", "seaborn"})

_MAX_STDIN_CHARS = 4_000_000  # a Write payload carries the whole file; anything bigger is ignored
_MAX_SCRIPT_BYTES = 2_000_000
_MAX_NOTEBOOK_BYTES = 20_000_000  # notebooks embed their outputs (images)
_MAX_PATCH_FILES = 16
_MAX_SEEN_FILE_BYTES = 256 * 1024
_AUTORUN_TIMEOUT_S = 20.0
_AUTORUN_MAX_CHARS = 30_000
_AUTORUN_MAX_LINES = 400

# --------------------------------------------------------------------------- auto-run filter

#: Top-level modules an auto-run file may import. Anything else (os, sys, pathlib,
#: subprocess, scipy, a local helper module, ...) keeps the file from running automatically.
AUTORUN_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "matplotlib", "mpl_toolkits", "seaborn", "numpy", "pandas", "mintfig",
        "__future__", "math", "cmath", "statistics", "random", "datetime", "collections",
        "itertools", "functools", "dataclasses", "typing", "enum", "json", "csv", "re",
        "string", "textwrap", "decimal", "fractions", "numbers", "copy",
    }
)
#: Names that may not appear as a name, attribute, keyword or imported name: code
#: evaluation and introspection builtins, interactive builtins, ways the listed libraries
#: run commands, load native code or pickles, switch backends, write files, or run other
#: scripts. Any name that starts with ``save``/``write``/``dump`` (except ``savefig`` and
#: ``imsave``, checked separately) or contains ``pickle`` is refused as well.
AUTORUN_DENIED_NAMES: frozenset[str] = frozenset(
    {
        "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
        "input", "breakpoint", "exit", "quit", "help", "get_type_hints", "ForwardRef", "query",
        "animation", "FuncAnimation", "ArtistAnimation", "testing", "switch_backend", "backend",
        "backend_fallback", "rc_params_from_file", "rc_params", "rc_file", "RcParams", "rcsetup",
        "ctypeslib", "load_library", "ctypes", "memmap", "open_memmap", "tofile", "lib", "io",
        "datasets", "read_array", "read_hdf", "to_csv", "to_excel", "to_json", "to_parquet",
        "to_hdf", "to_feather", "to_html", "to_latex", "to_markdown", "to_sql", "to_stata",
        "to_xml", "to_orc", "to_clipboard", "buf", "path_or_buf", "opener", "check_script",
        "check_notebook", "run_hook", "install_hook", "install_skill", "install_mcp_config",
    }
)
_WRITER_NAME_RE = re.compile(r"^(?:save|write|dump)", re.IGNORECASE)
_OPEN_READ_MODE_CHARS = frozenset("rbt")
_FIGURE_SUFFIXES = (".png", ".svg", ".pdf", ".jpg", ".jpeg", ".eps", ".ps", ".tif", ".tiff", ".webp")
_SAVE_CALLS = frozenset({"savefig", "imsave"})
# Names that may only appear as the function of a direct call (no ``f = plt.savefig``).
_DIRECT_CALL_ONLY = frozenset({"savefig", "imsave", "open", "load", "use", "rc", "rc_context"})
_NONINTERACTIVE_BACKENDS = frozenset({"agg", "pdf", "svg", "ps"})
_RC_METHODS = frozenset({"update", "get", "keys", "items", "values", "copy", "find_all"})
_DUNDER_RE = re.compile(r"__\w+__")
_URL_RE = re.compile(
    r"(?i)(?:\b(?:https?|ftps?|sftp|s3a?|gs|gcs|file|hdfs|az|abfss?|wasbs?)\s*:|://|^\s*//\S|^\s*\\\\\S)"
)
_NOTE_NAME_MAX = 120
_NOTE_PATH_MAX = 240

# --------------------------------------------------------------------------- installer helpers


def _post_tool_entry(matcher: str, command: str) -> dict[str, Any]:
    return {"matcher": matcher, "hooks": [{"type": "command", "command": command}]}


def _claude_hook_entry(matcher: str = HOOK_MATCHER, command: str = HOOK_COMMAND) -> dict[str, Any]:
    return _post_tool_entry(matcher, command)


def _is_own_command(cmd: Any) -> bool:
    return isinstance(cmd, str) and cmd.strip() in _OWN_COMMANDS


def _own_handlers(entry: Any) -> list[str]:
    """The mintfig commands inside one PostToolUse group (or legacy flat entry)."""
    if not isinstance(entry, dict):
        return []
    found = [entry["command"]] if _is_own_command(entry.get("command")) else []
    inner = entry.get("hooks")
    if isinstance(inner, list):
        found += [h["command"] for h in inner if isinstance(h, dict) and _is_own_command(h.get("command"))]
    return [c.strip() for c in found]


def _is_mintfig_claude_entry(entry: Any) -> bool:
    return bool(_own_handlers(entry))


def _without_own_handlers(entry: Any) -> Any:
    """``entry`` with mintfig's handlers removed, or None when nothing of the user's is left."""
    if not _own_handlers(entry):
        return entry
    if _is_own_command(entry.get("command")):
        return None
    inner = [h for h in entry.get("hooks", []) if not (isinstance(h, dict) and _is_own_command(h.get("command")))]
    if not inner:
        return None
    return {**entry, "hooks": inner}


def _cursor_hook_entry(command: str = HOOK_COMMAND) -> dict[str, Any]:
    return {"command": command}


def _is_mintfig_cursor_entry(entry: Any) -> bool:
    return isinstance(entry, dict) and _is_own_command(entry.get("command"))


def _normalize_hook_targets(
    targets: Sequence[str] | None,
    *,
    global_install: bool,
    home_path: Path,
    default_all_for_status: bool = False,
) -> list[str]:
    if targets is None:
        if default_all_for_status:
            return list(HOOK_TARGETS)
        if global_install:
            from .skill import detect_installed_agents

            detected = [t for t in detect_installed_agents(home_path) if t in HOOK_TARGETS]
            return detected if detected else ["claude"]
        return ["claude"]

    expanded: list[str] = []
    for raw in targets:
        key = raw.strip().lower()
        if key == "all":
            expanded.extend(HOOK_TARGETS)
        else:
            expanded.append(key)

    normalized: list[str] = []
    seen: set[str] = set()
    for key in expanded:
        if key not in HOOK_TARGETS:
            valid = ", ".join((*HOOK_TARGETS, "all"))
            raise ValueError(f"Unknown hook target {key!r}. Valid targets: {valid}")
        if key not in seen:
            normalized.append(key)
            seen.add(key)
    return normalized


def _hook_base_dir(root_path: Path, home_path: Path, *, global_install: bool) -> Path:
    return home_path if global_install else root_path


def _claude_settings_path(base: Path) -> Path:
    return base / ".claude" / "settings.json"


def _cursor_hooks_path(base: Path) -> Path:
    return base / ".cursor" / "hooks.json"


def _codex_hooks_path(base: Path) -> Path:
    return base / ".codex" / "hooks.json"


def _sidecar_hook_paths(base: Path, target: str) -> tuple[Path, Path]:
    """Files mintfig <= 0.3.5 wrote for Codex/Cursor; no agent reads them (removed on install)."""
    hook_dir = base / f".{target}" / "hooks"
    return hook_dir / "mintfig.json", hook_dir / "mintfig-post-tool.sh"


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object in {path}, got {type(parsed).__name__}")  # noqa: TRY004
    return parsed


def _write_json_object(path: Path, data: dict[str, Any]) -> None:
    """Write ``data`` atomically (temp file in the same folder, then ``os.replace``).

    A symlinked settings file (dotfiles) is updated at its target, keeping the link.
    """
    if path.is_symlink():
        path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    mode = None
    with contextlib.suppress(OSError):
        mode = path.stat().st_mode & 0o7777
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _event_list(data: dict[str, Any], event: str, path: Path) -> list[Any]:
    hooks = data.get("hooks")
    if hooks is None:
        hooks = {}
        data["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise ValueError(f"Expected 'hooks' to be an object in {path}")
    entries = hooks.get(event)
    if entries is None:
        entries = []
        hooks[event] = entries
    elif not isinstance(entries, list):
        raise ValueError(f"Expected 'hooks.{event}' to be a list in {path}")
    return entries


def _merge_entry(entries: list[Any], canonical: dict[str, Any], *, cursor: bool) -> list[Any]:
    """Replace every mintfig entry with one ``canonical`` entry (at the first one's place)."""
    merged: list[Any] = []
    inserted = False
    for entry in entries:
        own = _is_mintfig_cursor_entry(entry) if cursor else _is_mintfig_claude_entry(entry)
        if not own:
            merged.append(entry)
            continue
        if not inserted:
            merged.append(canonical)
            inserted = True
        if not cursor:
            rest = _without_own_handlers(entry)
            if rest is not None:
                merged.append(rest)
    if not inserted:
        merged.append(canonical)
    return merged


def _install_post_tool_hook(settings_path: Path, matcher: str, command: str) -> Path:
    data = _load_json_object(settings_path)
    entries = _event_list(data, "PostToolUse", settings_path)
    data["hooks"]["PostToolUse"] = _merge_entry(entries, _post_tool_entry(matcher, command), cursor=False)
    _write_json_object(settings_path, data)
    return settings_path


def _uninstall_post_tool_hook(settings_path: Path) -> bool:
    if not settings_path.exists():
        return False
    data = _load_json_object(settings_path)
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return False
    post_tool = hooks.get("PostToolUse")
    if not isinstance(post_tool, list) or not any(_is_mintfig_claude_entry(e) for e in post_tool):
        return False
    kept = [rest for rest in (_without_own_handlers(e) for e in post_tool) if rest is not None]
    if kept:
        hooks["PostToolUse"] = kept
    else:
        hooks.pop("PostToolUse", None)
    if not hooks:
        data.pop("hooks", None)
    _write_json_object(settings_path, data)
    return True


def _post_tool_own_entries(settings_path: Path) -> list[tuple[str, str]]:
    """``(matcher, command)`` for every mintfig handler in a PostToolUse settings file."""
    if not settings_path.exists():
        return []
    try:
        data = _load_json_object(settings_path)
    except (ValueError, OSError):
        return []
    hooks = data.get("hooks")
    post_tool = hooks.get("PostToolUse") if isinstance(hooks, dict) else None
    if not isinstance(post_tool, list):
        return []
    found: list[tuple[str, str]] = []
    for entry in post_tool:
        for cmd in _own_handlers(entry):
            matcher = entry.get("matcher")
            found.append((matcher if isinstance(matcher, str) else "", cmd))
    return found


def _install_claude_hook(base: Path, matcher: str = HOOK_MATCHER, command: str = HOOK_COMMAND) -> Path:
    return _install_post_tool_hook(_claude_settings_path(base), matcher, command)


def _uninstall_claude_hook(base: Path) -> bool:
    return _uninstall_post_tool_hook(_claude_settings_path(base))


def _install_codex_hook(base: Path, matcher: str = CODEX_MATCHER, command: str = HOOK_COMMAND) -> Path:
    path = _install_post_tool_hook(_codex_hooks_path(base), matcher, command)
    _uninstall_sidecar_hook(base, "codex")
    return path


def _uninstall_codex_hook(base: Path) -> bool:
    removed = _uninstall_post_tool_hook(_codex_hooks_path(base))
    return _uninstall_sidecar_hook(base, "codex") or removed


def _matcher_has_bash(matcher: str | None) -> bool:
    if matcher is None:
        return False
    if matcher in ("", "*"):
        return True  # an empty / wildcard matcher fires on every tool
    return any(part.strip().strip("^$").lower() == "bash" for part in matcher.split("|"))


def _install_cursor_hook(base: Path, command: str = HOOK_COMMAND) -> Path:
    """Install mintfig into Cursor's native ``.cursor/hooks.json`` idempotently."""
    hooks_path = _cursor_hooks_path(base)
    data = _load_json_object(hooks_path)
    data.setdefault("version", 1)
    entries = _event_list(data, "afterFileEdit", hooks_path)
    data["hooks"]["afterFileEdit"] = _merge_entry(entries, _cursor_hook_entry(command), cursor=True)
    _write_json_object(hooks_path, data)
    _uninstall_sidecar_hook(base, "cursor")
    return hooks_path


def _uninstall_cursor_hook(base: Path) -> bool:
    hooks_path = _cursor_hooks_path(base)
    removed = False
    if hooks_path.exists():
        data = _load_json_object(hooks_path)
        hooks = data.get("hooks")
        if isinstance(hooks, dict):
            after_edit = hooks.get("afterFileEdit")
            if isinstance(after_edit, list):
                kept = [entry for entry in after_edit if not _is_mintfig_cursor_entry(entry)]
                if len(kept) != len(after_edit):
                    removed = True
                    if kept:
                        hooks["afterFileEdit"] = kept
                    else:
                        hooks.pop("afterFileEdit", None)
                    if not hooks:
                        data.pop("hooks", None)
                    _write_json_object(hooks_path, data)
    if _uninstall_sidecar_hook(base, "cursor"):
        removed = True
    return removed


def _cursor_own_commands(base: Path) -> list[str]:
    hooks_path = _cursor_hooks_path(base)
    if not hooks_path.exists():
        return []
    try:
        data = _load_json_object(hooks_path)
    except (ValueError, OSError):
        return []
    hooks = data.get("hooks")
    after_edit = hooks.get("afterFileEdit") if isinstance(hooks, dict) else None
    if not isinstance(after_edit, list):
        return []
    return [e["command"].strip() for e in after_edit if _is_mintfig_cursor_entry(e)]


def _uninstall_sidecar_hook(base: Path, target: str) -> bool:
    manifest_path, script_path = _sidecar_hook_paths(base, target)
    removed = False
    for path in (manifest_path, script_path):
        if path.is_file():
            path.unlink()
            removed = True
    return removed


def _sidecar_present(base: Path, target: str) -> bool:
    return any(p.is_file() for p in _sidecar_hook_paths(base, target))


def install_hook(
    root: str | Path = ".",
    *,
    targets: Sequence[str] | None = ("claude",),
    global_install: bool = False,
    home: str | Path | None = None,
    bash_events: bool = False,
    auto_run: bool = False,
) -> list[Path]:
    """Install mintfig PostToolUse hook(s) idempotently without clobbering user config.

    The default hook is suggest-only: after an agent edits a Matplotlib/Seaborn file it
    asks the agent to run ``mintfig check <file>`` and never runs anything itself.
    ``auto_run=True`` writes the ``--auto-run`` command; while ``MINTFIG_HOOK_AUTORUN=1``
    is set in the agent's environment, files that :func:`autorun_gate` (a filter that
    skips obvious non-plot scripts) does not skip are then executed and checked
    automatically, with the user's permissions. ``bash_events=True`` (requires ``auto_run``) adds
    Bash to the matcher so ``python plot.py`` is audited when ``MINTFIG_HOOK_BASH=1`` is
    also set. Settings files are written atomically; only entries whose command is exactly
    mintfig's are replaced.
    """
    if bash_events and not auto_run:
        raise ValueError(
            "--bash needs --auto-run: Bash-triggered audits run the script, and the "
            "default hook never runs anything."
        )
    home_path = Path(home).expanduser() if home is not None else Path.home()
    normalized = _normalize_hook_targets(targets, global_install=global_install, home_path=home_path)
    base = _hook_base_dir(Path(root), home_path, global_install=global_install)
    command = HOOK_COMMAND_AUTORUN if auto_run else HOOK_COMMAND

    written: list[Path] = []
    for target in normalized:
        if target == "claude":
            matcher = HOOK_MATCHER_WITH_BASH if bash_events else HOOK_MATCHER
            written.append(_install_claude_hook(base, matcher, command))
        elif target == "cursor":
            written.append(_install_cursor_hook(base, command))
        else:
            matcher = CODEX_MATCHER_WITH_BASH if bash_events else CODEX_MATCHER
            written.append(_install_codex_hook(base, matcher, command))
    return written


def uninstall_hook(
    root: str | Path = ".",
    *,
    targets: Sequence[str] | None = ("claude",),
    global_install: bool = False,
    home: str | Path | None = None,
) -> list[Path]:
    """Remove mintfig PostToolUse hook(s), preserving all pre-existing user settings."""
    home_path = Path(home).expanduser() if home is not None else Path.home()
    normalized = _normalize_hook_targets(targets, global_install=global_install, home_path=home_path)
    base = _hook_base_dir(Path(root), home_path, global_install=global_install)

    updated: list[Path] = []
    for target in normalized:
        if target == "claude":
            if _uninstall_claude_hook(base):
                updated.append(_claude_settings_path(base))
        elif target == "cursor":
            if _uninstall_cursor_hook(base):
                updated.append(_cursor_hooks_path(base))
        elif _uninstall_codex_hook(base):
            updated.append(_codex_hooks_path(base))
    return updated


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def _describe_entries(target: str, entries: list[tuple[str, str]], legacy_sidecar: bool) -> dict[str, Any]:
    """Mode, Bash, currency and problems for a target's mintfig entries."""
    problems: list[str] = []
    if legacy_sidecar:
        problems.append(
            f"legacy .{target}/hooks/mintfig.json sidecar from mintfig <= 0.3.5 (no agent reads it); "
            "re-run `mintfig hook --install` or `--uninstall` to remove it"
        )
    if not entries:
        return {"installed": False, "mode": None, "matcher": None, "entries": 0,
                "bash_events": False, "current": not legacy_sidecar, "problems": problems}
    commands = {cmd for _, cmd in entries}
    matchers = [m for m, _ in entries]
    auto = HOOK_COMMAND_AUTORUN in commands
    mode = "auto-run" if auto else "suggest-only"
    if len(entries) > 1:
        problems.append(f"{len(entries)} mintfig entries (duplicates); re-run `mintfig hook --install`")
    if commands & _LEGACY_COMMANDS:
        problems.append("legacy hook command; re-run `mintfig hook --install`")
    if target == "cursor":
        has_bash = False
        matcher_ok = True
    else:
        canon = HOOK_MATCHER if target == "claude" else CODEX_MATCHER
        canon_bash = HOOK_MATCHER_WITH_BASH if target == "claude" else CODEX_MATCHER_WITH_BASH
        has_bash = any(_matcher_has_bash(m) for m in matchers)
        allowed = {canon, canon_bash} if auto else {canon}
        matcher_ok = all(m in allowed for m in matchers)
        if not matcher_ok:
            why = " (Bash audits need --auto-run)" if has_bash and not auto else ""
            problems.append(f"outdated matcher{why}; re-run `mintfig hook --install` to update")
    return {
        "installed": True,
        "mode": mode,
        "matcher": matchers[0] if target != "cursor" else "afterFileEdit",
        "entries": len(entries),
        "bash_events": auto and has_bash,
        "current": not problems,
        "problems": problems,
    }


def hook_status(
    root: str | Path = ".",
    *,
    targets: Sequence[str] | None = None,
    global_install: bool = False,
    home: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Report, per target, whether the hook is installed and in which mode.

    ``mode`` is ``"suggest-only"`` or ``"auto-run"``; ``bash_events`` is true when an
    auto-run entry also matches Bash. ``autorun_env`` / ``bash_env`` say whether the
    opt-in variables are set *in this process*; what counts at run time is the agent's
    own environment. ``problems`` lists duplicates, legacy commands, outdated matchers
    and leftover sidecar files; ``current`` is true when there are none.
    """
    home_path = Path(home).expanduser() if home is not None else Path.home()
    normalized = _normalize_hook_targets(
        targets,
        global_install=global_install,
        home_path=home_path,
        default_all_for_status=True,
    )
    base = _hook_base_dir(Path(root), home_path, global_install=global_install)
    scope = "global" if global_install else "project"

    status: dict[str, dict[str, Any]] = {}
    for target in normalized:
        if target == "claude":
            cfg_path = _claude_settings_path(base)
            info = _describe_entries(target, _post_tool_own_entries(cfg_path), False)
        elif target == "cursor":
            cfg_path = _cursor_hooks_path(base)
            entries = [("afterFileEdit", c) for c in _cursor_own_commands(base)]
            info = _describe_entries(target, entries, _sidecar_present(base, "cursor"))
        else:
            cfg_path = _codex_hooks_path(base)
            info = _describe_entries(target, _post_tool_own_entries(cfg_path), _sidecar_present(base, "codex"))
        status[target] = {
            "target": target,
            "scope": scope,
            "path": str(cfg_path),
            "command": HOOK_COMMAND_AUTORUN if info["mode"] == "auto-run" else HOOK_COMMAND,
            "autorun_env": _env_flag(HOOK_AUTORUN_ENV),
            "bash_env": _env_flag(HOOK_BASH_ENV),
            **info,
        }
    return status


def format_hook_status(status: Mapping[str, Mapping[str, Any]]) -> str:
    """Format :func:`hook_status` output for human-readable terminal display."""
    lines: list[str] = []
    for target, info in status.items():
        state = "installed" if info["installed"] else "not installed"
        line = f"{target} ({info['scope']}): {state} — {info['path']}"
        if info["installed"]:
            if info.get("mode") == "auto-run":
                env = "set" if info.get("autorun_env") else "not set"
                desc = (
                    f"auto-run: executes and checks plotting files the filter does not skip, only while {HOOK_AUTORUN_ENV}=1 "
                    f"in the agent's environment ({env} in this shell), otherwise suggest-only"
                )
                if info.get("bash_events"):
                    bash_env = "set" if info.get("bash_env") else "not set"
                    desc += f"; Bash audits after `python x.py`: on with {HOOK_BASH_ENV}=1 ({bash_env} here)"
                else:
                    desc += "; Bash audits: off"
            else:
                desc = "suggest-only: asks the agent to run `mintfig check <file>`, runs nothing"
            fires = info.get("matcher") or "every tool"
            line += f" ({desc}; fires on: {fires})"
        lines.append(line)
        lines.extend(f"    ! {problem}" for problem in info.get("problems") or ())
    return "\n".join(lines)


# --------------------------------------------------------------------------- hook runtime


_FAILED_STATUSES = frozenset(
    {"error", "errored", "failed", "failure", "fail", "cancelled", "canceled", "denied", "rejected",
     "interrupted", "aborted", "timeout", "timed_out", "blocked"}
)


def _says_failed(obj: Mapping[str, Any]) -> bool:
    if obj.get("success") is False or obj.get("ok") is False:
        return True
    if any(obj.get(k) is True for k in ("is_error", "isError", "is_interrupt", "interrupted")):
        return True
    for key in ("status", "state", "outcome", "result", "type"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip().lower() in _FAILED_STATUSES:
            return True
    return any(obj.get(k) not in (None, "", False, [], {}) for k in ("error", "errors", "tool_error"))


def _tool_failed(payload: Mapping[str, Any]) -> bool:
    """True when the payload says the tool call failed (PostToolUseFailure shape or result).

    Failed: ``success``/``ok`` false, ``is_error``/``isError``/``is_interrupt`` true, a
    ``status`` (or ``state``/``outcome``/``result``/``type``) in an error set, or an
    ``error`` field, either at the top level or in ``tool_response``; or a response string
    that starts with "error". When in doubt the hook stays silent.
    """
    if _says_failed(payload):
        return True
    resp = payload.get("tool_response")
    if isinstance(resp, Mapping):
        return _says_failed(resp)
    if isinstance(resp, str):
        return resp.lstrip().lower().startswith(("error", "<tool_use_error>", "failed"))
    return False


_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Add File|Update File|Move to): (.+?)\s*$", re.MULTILINE)


def _paths_from_patch(command: Any) -> list[str]:
    """Files a Codex ``apply_patch`` adds, updates or moves to."""
    if isinstance(command, list):
        command = "\n".join(c for c in command if isinstance(c, str))
    if not isinstance(command, str):
        return []
    return _PATCH_FILE_RE.findall(command)[:_MAX_PATCH_FILES]


def _first_str(mapping: Mapping[str, Any], keys: Iterable[str]) -> list[str]:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return [val.strip()]
    return []


def _classify(payload: Mapping[str, Any]) -> tuple[str, str, list[str]] | None:
    """``(host, kind, raw paths or commands)`` for an event the hook acts on, else None.

    ``host`` is ``"claude"`` (Claude Code and Codex: ``hookSpecificOutput``) or
    ``"cursor"`` (``additional_context``); ``kind`` is ``"edit"`` or ``"bash"``.
    """
    event = payload.get("hook_event_name")
    tool = payload.get("tool_name")
    raw_input = payload.get("tool_input")
    tool_input: Mapping[str, Any] = raw_input if isinstance(raw_input, Mapping) else {}
    if event == "PostToolUse":  # Claude Code, Codex
        if _tool_failed(payload):
            return None
        if tool in _CLAUDE_EDIT_TOOLS:
            return "claude", "edit", _first_str(tool_input, _EDIT_PATH_KEYS)
        if tool == "apply_patch":
            return "claude", "edit", _paths_from_patch(tool_input.get("command"))
        if tool == "Bash":
            return "claude", "bash", _first_str(tool_input, ("command",))
        return None
    if event == "afterFileEdit":  # Cursor
        return "cursor", "edit", _first_str(payload, ("file_path",))
    if event == "postToolUse" and tool == "Write":  # Cursor, when configured on postToolUse
        if _tool_failed(payload):
            return None
        return "cursor", "edit", _first_str(tool_input, _CURSOR_PATH_KEYS)
    return None


def _resolve_target(raw: str, base_dir: Path) -> tuple[Path, Path] | None:
    """``(path as given, real file)`` for an existing ``.py``/``.ipynb`` file, else None.

    Symlinks are resolved and the resolved file must carry the same audited suffix.
    """
    given = Path(raw).expanduser()
    if not given.is_absolute():
        given = base_dir / given
    suffix = given.suffix.lower()
    if suffix not in _AUDIT_SUFFIXES:
        return None
    try:
        real = given.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if real.suffix.lower() != suffix or not real.is_file():
        return None
    return given, real


def _read_capped(path: Path, limit: int) -> bytes | None:
    try:
        with open(path, "rb") as fh:
            data = fh.read(limit + 1)
    except OSError:
        return None
    return None if len(data) > limit else data


def _code_chunks(real: Path, data: bytes) -> list[str] | None:
    """The Python a file contains (one chunk per notebook code cell), or None if unreadable."""
    if real.suffix.lower() != ".ipynb":
        return [data.decode("utf-8", "replace")]
    from .figcheck import _notebook_code_cells  # same parsing/magic stripping check_notebook uses

    try:
        return [code for _, code in _notebook_code_cells(data)]
    except (ValueError, RecursionError):
        return None


def _parse_chunks(chunks: Sequence[str]) -> list[ast.AST]:
    trees: list[ast.AST] = []
    for chunk in chunks:
        try:
            trees.append(ast.parse(chunk))
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
    return trees


def _imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            roots.add(node.module.split(".", 1)[0])
    return roots


def _imports_plotting(trees: Sequence[ast.AST]) -> bool:
    return any(_imported_roots(t) & _PLOT_MODULES for t in trees)


def _is_self_auditing(trees: Sequence[ast.AST]) -> bool:
    """A mint.explain script (it audits itself): imports mintfig and calls ``explain``."""
    if not any("mintfig" in _imported_roots(t) for t in trees):
        return False
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                if (isinstance(func, ast.Attribute) and func.attr == "explain") or (
                    isinstance(func, ast.Name) and func.id == "explain"
                ):
                    return True
    return False


def _str_const(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _denied_name(name: str) -> bool:
    if name in AUTORUN_DENIED_NAMES or "pickle" in name.lower():
        return True
    return name not in _SAVE_CALLS and bool(_WRITER_NAME_RE.match(name))


def _check_import(node: ast.Import | ast.ImportFrom) -> str | None:
    if isinstance(node, ast.ImportFrom):
        if node.level:
            return "relative import"
        module = node.module or ""
        names = [a.name for a in node.names]
        modules = [module]
        if any(a.name == "rcParams" and a.asname not in (None, "rcParams") for a in node.names):
            return "aliases rcParams"
    else:
        names = []
        modules = [a.name for a in node.names]
    for mod in modules:
        root = mod.split(".", 1)[0]
        if root not in AUTORUN_ALLOWED_IMPORTS:
            return f"imports {mod or '?'} (not on the auto-run import list)"
        if root == "mintfig" and mod != "mintfig":
            return f"imports {mod} (only top-level mintfig is allowed)"
        if any(_denied_name(part) or part.startswith("_") for part in mod.split(".")[1:]):
            return f"imports {mod}"
    for name in names:
        if name == "*":
            return "star import"
        if _denied_name(name) or (name.startswith("_") and modules != ["__future__"]):
            return f"imports {name}"
    return None


def _bad_string(value: str) -> str | None:
    if value == "__main__":
        return None
    if _DUNDER_RE.search(value):
        return "dunder string"
    if _URL_RE.search(value):
        return "URL or remote path string"
    if value.startswith(("module:", "animation.")) or value.strip().lower() in ("backend", "backend_fallback"):
        return "backend string"
    return None


def _is_rcparams(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "rcParams") or (
        isinstance(node, ast.Attribute) and node.attr == "rcParams"
    )


def _check_rc_dict(node: ast.AST | None) -> str | None:
    """A literal ``{"font.size": 10}`` whose keys are plain strings (``_bad_string`` applies)."""
    if not isinstance(node, ast.Dict) or any(k is None or _str_const(k) is None for k in node.keys):
        return "rc settings must be a literal dict with string keys"
    return None


def _check_rc_call(node: ast.Call, name: str, owner: ast.AST | None) -> str | None:
    """``matplotlib.use``, ``style.use``, ``rc``, ``rc_context`` and ``rcParams.<method>``."""
    if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
        return f"{name}() with * or ** arguments"
    if name == "use" and owner is not None and (
        (isinstance(owner, ast.Attribute) and owner.attr == "style") or (isinstance(owner, ast.Name) and owner.id == "style")
    ):
        arg = node.args[0] if node.args else None
        items = arg.elts if isinstance(arg, (ast.List, ast.Tuple)) else [arg]
        if node.keywords or len(node.args) != 1 or any(_str_const(i) is None for i in items):
            return "style.use() needs literal style names"
        return None
    if name == "use":
        backend = _str_const(node.args[0]) if len(node.args) == 1 else None
        if backend is None or backend.lower() not in _NONINTERACTIVE_BACKENDS:
            return "use() only with a literal non-interactive backend (agg, pdf, svg, ps)"
        if any(k.arg != "force" or not isinstance(k.value, ast.Constant) for k in node.keywords):
            return "use() with unexpected arguments"
        return None
    if name == "rc":
        group = _str_const(node.args[0]) if node.args else None
        if group is None or len(node.args) != 1 or group.startswith(("animation", "backend")):
            return "rc() needs one literal group name"
        return None
    if name == "rc_context":
        values = list(node.args) + [k.value for k in node.keywords if k.arg == "rc"]
        if len(values) > 1 or any(k.arg != "rc" for k in node.keywords):
            return "rc_context() only with a literal rc dict"
        return _check_rc_dict(values[0]) if values else None
    if name == "update":  # rcParams.update
        if node.keywords or len(node.args) != 1:
            return "rcParams.update() only with one literal dict"
        return _check_rc_dict(node.args[0])
    return None


def _check_open(node: ast.Call) -> str | None:
    mode_node: ast.AST | None = node.args[1] if len(node.args) > 1 else None
    for kw in node.keywords:
        if kw.arg is None:
            return "open(**kwargs)"
        if kw.arg == "mode":
            mode_node = kw.value
    if len(node.args) > 2 or any(isinstance(a, ast.Starred) for a in node.args):
        return "open() with extra positional arguments"
    if mode_node is None:
        return None
    mode = _str_const(mode_node)
    if mode is None or not set(mode) <= _OPEN_READ_MODE_CHARS or "r" not in mode:
        return "open() without a literal read mode"
    return None


def _check_save(node: ast.Call, script_dir: Path | None) -> str | None:
    target = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "fname"), None)
    name = _str_const(target)
    if name is None:
        return "savefig() needs a literal file name"
    if os.path.isabs(name) or ".." in Path(name).parts or name.startswith("~"):
        return "savefig() outside the script's folder"
    if not name.lower().endswith(_FIGURE_SUFFIXES):
        return "savefig() to a non-figure suffix"
    if script_dir is not None:
        current = script_dir
        for part in Path(name).parts:
            current = current / part
            if current.is_symlink():
                return "savefig() through a symlink"
    return None


def _call_name(func: ast.AST) -> tuple[str | None, ast.AST | None]:
    if isinstance(func, ast.Attribute):
        return func.attr, func.value
    if isinstance(func, ast.Name):
        return func.id, None
    return None, None


def _check_call(node: ast.Call, script_dir: Path | None) -> str | None:
    name, owner = _call_name(node.func)
    if name == "open" and owner is None:
        return _check_open(node)
    if name in _SAVE_CALLS:
        return _check_save(node, script_dir)
    if name == "load":  # np.load(path), json.load(f): one positional argument, nothing else
        if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
            return "load() with more than one argument"
        return None
    if name in ("use", "rc", "rc_context") or (name == "update" and owner is not None and _is_rcparams(owner)):
        return _check_rc_call(node, name, owner)
    return None


def autorun_gate(chunks: Sequence[str], script_dir: Path | None = None) -> str | None:
    """Why the code in ``chunks`` is skipped by auto-run (``None`` when it is not).

    A filter that skips obvious non-plot scripts; it is not a sandbox, and a file it lets
    through still executes with the user's permissions (it can read files, write figure
    files, and use any API of the listed libraries this filter does not name). It skips a
    file that: imports a module outside :data:`AUTORUN_ALLOWED_IMPORTS` (or a relative or
    local module); uses a name in :data:`AUTORUN_DENIED_NAMES`, a ``save*``/``write*``/
    ``dump*`` name, a ``*pickle*`` name, a private (``_x``) attribute or a dunder name other
    than ``__name__``; contains a dunder, URL/remote-path or backend string; refers to
    ``open``/``load``/``savefig``/``imsave``/``use``/``rc``/``rc_context`` other than as a
    direct call; calls ``open`` without a literal read mode, ``load`` with more than one
    argument, or ``savefig``/``imsave`` with anything but a literal relative figure file
    name (or through a symlink in ``script_dir``); sets a backend other than a literal
    agg/pdf/svg/ps; or touches ``rcParams`` other than by literal key or ``update`` with
    a literal dict.
    """
    total = sum(len(c) for c in chunks)
    lines = sum(c.count("\n") + 1 for c in chunks)
    if total > _AUTORUN_MAX_CHARS or lines > _AUTORUN_MAX_LINES:
        return "too large to auto-run"
    for chunk in chunks:
        try:
            tree = ast.parse(chunk)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return "does not parse"
        parents: dict[int, ast.AST] = {}
        call_funcs: set[int] = set()
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node
            if isinstance(node, ast.Call):
                call_funcs.add(id(node.func))
        for node in ast.walk(tree):
            reason = _check_node(node, parents, call_funcs, script_dir)
            if reason:
                return reason
    return None


def _check_node(node: ast.AST, parents: Mapping[int, ast.AST], call_funcs: set[int], script_dir: Path | None) -> str | None:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return _check_import(node)
    if isinstance(node, (ast.Name, ast.Attribute)):
        ident = node.id if isinstance(node, ast.Name) else node.attr
        if _denied_name(ident):
            return f"uses {ident}"
        if isinstance(node, ast.Attribute) and ident.startswith("_"):
            return f"uses .{ident}"
        if _DUNDER_RE.fullmatch(ident) and not (ident == "__name__" and isinstance(node.ctx, ast.Load)):
            return f"uses {ident}"
        if ident in _DIRECT_CALL_ONLY and id(node) not in call_funcs:
            return f"refers to {ident} other than as a direct call"
        if ident == "rcParams":
            parent = parents.get(id(node))
            if isinstance(parent, ast.Subscript) and parent.value is node:
                if _str_const(parent.slice) is None:
                    return "rcParams with a non-literal key"
            elif isinstance(parent, ast.Attribute) and parent.value is node:
                if parent.attr not in _RC_METHODS or id(parent) not in call_funcs:
                    return f"rcParams.{parent.attr} other than as a direct call"
            else:
                return "rcParams used other than by key or method call"
        return None
    if isinstance(node, ast.keyword):
        return f"passes {node.arg}=" if node.arg is not None and _denied_name(node.arg) else None
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        value = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
        return _bad_string(value)
    if isinstance(node, ast.Call):
        return _check_call(node, script_dir)
    return None


def _python_script_run_by(command: str) -> str | None:
    """The ``.py`` file a Bash command runs with a Python interpreter, or None.

    Only one simple command counts: ``[VAR=val ...] [env [VAR=val ...]] [uv run | poetry
    run] python[3[.x]] [flags] script.py [args]``. Anything with ``;``, ``&``, ``|``,
    redirects, here-docs, subshells, ``$``/backticks or a newline is ignored, as are
    ``-m``/``-c`` runs, ``./plot.py`` and ``uv run plot.py``.
    """
    if any(ch in command for ch in ";&|<>()`$\n\r"):
        return None
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None

    def _skip_assignments(i: int) -> int:
        while i < len(tokens):
            key, eq, _ = tokens[i].partition("=")
            if not (eq and key.isidentifier()):
                break
            i += 1
        return i

    idx = _skip_assignments(0)
    if idx < len(tokens) and tokens[idx] == "env":
        idx = _skip_assignments(idx + 1)
    if idx + 1 < len(tokens) and tokens[idx] in ("uv", "poetry") and tokens[idx + 1] == "run":
        idx += 2
    if idx >= len(tokens) or not _PY_RUNNER_RE.match(Path(tokens[idx]).name.lower()):
        return None
    idx += 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _PY_OPTS_WITH_ARG:
            idx += 2
        elif tok in _PY_FLAG_OPTS:
            idx += 1
        elif tok.startswith("-"):
            return None  # -m, -c, -, or an option we do not know
        else:
            return tok if tok.lower().endswith(".py") else None
    return None


_PY_RUNNER_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy\d*)(?:\.exe)?$")
_PY_OPTS_WITH_ARG = frozenset({"-W", "-X"})
_PY_FLAG_OPTS = frozenset({"-u", "-B", "-O", "-OO", "-E", "-s", "-S", "-I", "-q", "-b", "-bb", "-d", "-v"})


def _extract_py_paths_from_bash(command: str) -> list[str]:
    """``[script]`` when ``command`` runs one Python script (see :func:`_python_script_run_by`)."""
    script = _python_script_run_by(command)
    return [script] if script is not None else []


def _check_exe() -> str:
    return "mintfig" if shutil.which("mintfig") or not shutil.which("uvx") else "uvx mintfig"


def _unsafe_text(text: str) -> bool:
    """True for text that could break out of the note: control/format characters, line or
    paragraph separators, or backticks."""
    import unicodedata

    return any(ch == "`" or unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in text)


def _one_line(text: Any, limit: int = 300) -> str:
    """Payload- or file-derived text made inert for the note: one line, no backticks, capped."""
    import unicodedata

    raw = str(text)
    cleaned = "".join(
        " " if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") else ("'" if ch == "`" else ch) for ch in raw
    )
    cleaned = " ".join(cleaned.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _note_path(given: Path, base_dir: Path) -> str | None:
    """How the note may name the file: relative path, else basename, else None (unnamed).

    A name with control characters, newlines or backticks, or longer than
    ``_NOTE_NAME_MAX``, is never echoed.
    """
    name = given.name
    if not name or _unsafe_text(name) or len(name) > _NOTE_NAME_MAX:
        return None
    display = str(given)
    with contextlib.suppress(ValueError):
        display = str(given.relative_to(base_dir))
    if _unsafe_text(display) or len(display) > _NOTE_PATH_MAX:
        return name
    return display


def suggestion_note(display: str | None, reason: str | None = None, *, failed: str | None = None) -> str:
    """The note the suggest-only hook returns to the agent.

    ``display`` is a vetted path (see :func:`_note_path`), shell-quoted in the command;
    ``None`` gives a note that names no file. ``reason`` says why an auto-run install
    did not run the file; ``failed`` replaces the last sentence when the automatic check
    was attempted and did not finish. Both are flattened to one inert line.
    """
    if display is None:
        note = (
            "mintfig: an edited plotting file imports Matplotlib/Seaborn. Before sharing its figure, "
            f"run `{_check_exe()} check <file>` on it (add `--python <interpreter>` to use a project "
            "environment) and fix what it reports."
        )
    else:
        note = (
            f"mintfig: {display} imports Matplotlib/Seaborn. Before sharing its figure, run "
            f"`{_check_exe()} check {shlex.quote(display)}` (add `--python <interpreter>` to use a "
            "project environment) and fix what it reports."
        )
    if failed:
        return note + f" The automatic check did not finish: {_one_line(failed, 120)}."
    note += " The hook did not run the file."
    if reason:
        note += f" (Not auto-run: {_one_line(reason, 120)}.)"
    return note


def _session_file(session: str) -> Path | None:
    """This session's record file, in a per-user state directory under the system temp dir.

    None (no record kept, so notes may repeat) unless the directory is a real directory
    owned by this user with no group/other permissions.
    """
    uid = os.getuid() if hasattr(os, "getuid") else None
    state_dir = Path(tempfile.gettempdir()) / f"mintfig-hook-{uid if uid is not None else 'user'}"
    state_dir.mkdir(mode=0o700, exist_ok=True)
    st = os.lstat(state_dir)
    import stat as _stat

    if not _stat.S_ISDIR(st.st_mode):
        return None
    if uid is not None and (st.st_uid != uid or st.st_mode & 0o077):
        return None
    return state_dir / (hashlib.sha256(session.encode("utf-8", "replace")).hexdigest()[:32] + ".seen")


def _seen(session: str | None, key: str) -> bool:
    """True if ``key`` was recorded for this agent session (by :func:`_record`)."""
    if not session:
        return False
    try:
        path = _session_file(session)
        if path is None:
            return False
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r", encoding="ascii", errors="replace") as fh:
            return key in fh.read(_MAX_SEEN_FILE_BYTES).split()
    except (OSError, ValueError):
        return False


def _record(session: str | None, key: str) -> None:
    """Record ``key`` for this session, after the action it stands for has happened."""
    if not session:
        return
    with contextlib.suppress(OSError, ValueError):
        path = _session_file(session)
        if path is None:
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "a", encoding="ascii") as fh:
            if fh.tell() < _MAX_SEEN_FILE_BYTES:
                fh.write(key + "\n")


def _blocking_issues(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    from .figcheck import BLOCKING

    issues = report.get("issues") or []
    blocking = [
        i
        for i in issues
        if isinstance(i, dict) and (i.get("severity") == "error" or i.get("rule") in BLOCKING)
    ]
    if blocking:
        return blocking
    return [i for i in issues if isinstance(i, dict)]


def _format_hook_feedback(display: str | None, failing_reports: Sequence[Mapping[str, Any]]) -> str:
    """Blocking issues from an automatic check; every report-derived string is flattened."""
    what = display if display is not None else "the edited plotting file"
    lines: list[str] = [f"mintfig figure check found blocking issues in {what} (fix before sharing):"]
    for idx, report in enumerate(failing_reports, start=1):
        fig_label = _one_line(report.get("path") or f"figure {idx}", 120)
        issues = _blocking_issues(report)
        if not issues:
            lines.append(f"- {fig_label}: ship=False")
            continue
        for issue in issues:
            rule = _one_line(issue.get("rule", "issue"), 60)
            msg = _one_line(issue.get("message", ""))
            hint = _one_line(issue.get("fix_hint", ""))
            bullet = f"- [{fig_label}] {rule}: {msg}"
            if hint:
                bullet += f" | fix_hint: {hint}"
            lines.append(bullet)
    return "\n".join(lines)


def _autorun(real: Path, data: bytes) -> list[Any]:
    """Check ``real`` in an isolated-path subprocess that executes exactly ``data``."""
    from .figcheck import _run_via_subprocess

    return _run_via_subprocess(
        sys.executable,
        real,
        mode="notebook" if real.suffix.lower() == ".ipynb" else "script",
        claim=None,
        width="chat",
        timeout=_AUTORUN_TIMEOUT_S,
        expected_sha256=hashlib.sha256(data).hexdigest(),
        isolated_paths=True,
    )


def _envelope(host: str, text: str) -> str:
    if host == "cursor":
        return json.dumps({"additional_context": text}, ensure_ascii=False)
    return json.dumps(
        {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": text[:9500]}},
        ensure_ascii=False,
    )


def _handle(payload: Mapping[str, Any], *, auto_run: bool) -> tuple[str, list[str]] | None:
    classified = _classify(payload)
    if classified is None:
        return None
    host, kind, raws = classified
    autorun_on = auto_run and _env_flag(HOOK_AUTORUN_ENV)
    if kind == "bash":
        if not (autorun_on and _env_flag(HOOK_BASH_ENV)):
            return None
        raws = _extract_py_paths_from_bash(raws[0]) if raws else []
    cwd_raw = payload.get("cwd")
    base_dir = Path(cwd_raw) if isinstance(cwd_raw, str) and cwd_raw.strip() else Path.cwd()
    session = next(
        (s for s in (payload.get("session_id"), payload.get("conversation_id")) if isinstance(s, str) and s),
        None,
    )

    blocks: list[str] = []
    done: set[Path] = set()
    for raw in raws:
        resolved = _resolve_target(raw, base_dir)
        if resolved is None or resolved[1] in done:
            continue
        given, real = resolved
        done.add(real)
        limit = _MAX_NOTEBOOK_BYTES if real.suffix.lower() == ".ipynb" else _MAX_SCRIPT_BYTES
        data = _read_capped(real, limit)
        if data is None:
            continue
        chunks = _code_chunks(real, data)
        if chunks is None:
            continue
        trees = _parse_chunks(chunks)
        if not _imports_plotting(trees) or _is_self_auditing(trees):
            continue
        # The record is keyed on the mode and written only after the action it stands for,
        # so switching auto-run on, or a check that did not finish, is not suppressed.
        mode = "autorun" if autorun_on else "suggest"
        digest = hashlib.sha256(str(real).encode("utf-8", "replace") + b"\0" + data).hexdigest()
        key = f"{mode}:{digest}"
        if _seen(session, key):
            continue
        display = _note_path(given, base_dir)
        reason = autorun_gate(chunks, real.parent) if autorun_on else None
        if not autorun_on or reason is not None:
            if kind == "edit":
                blocks.append(suggestion_note(display, reason))
                _record(session, key)
            continue
        try:
            reports = _autorun(real, data)
        except Exception as exc:  # noqa: BLE001 - a failed check falls back to the suggestion
            why = f"timed out after {_AUTORUN_TIMEOUT_S:g}s" if isinstance(exc, TimeoutError) else type(exc).__name__
            blocks.append(suggestion_note(display, failed=why))
            continue
        _record(session, key)
        failing = [r for r in reports if not r.get("ship", True)]
        if failing:
            blocks.append(_format_hook_feedback(display, failing))
    return (host, blocks) if blocks else None


def run_hook(stdin_text: str | None = None, *, auto_run: bool = False) -> tuple[int, str]:
    """Run the PostToolUse hook on one payload (``stdin_text`` or ``sys.stdin``).

    Default (suggest-only): returns a short note asking the agent to run ``mintfig
    check`` for a just-edited Matplotlib/Seaborn file, and executes nothing.
    ``auto_run=True`` (the ``--auto-run`` install) executes and checks files that
    :func:`autorun_gate` does not skip, but only while ``MINTFIG_HOOK_AUTORUN=1``; Bash events
    are considered only when ``MINTFIG_HOOK_BASH=1`` is set as well.

    Never raises and always exits 0, so an agent session is never disrupted.

    Returns
    -------
    tuple[int, str]
        ``(0, output_text)``; ``output_text`` is the host's JSON envelope, or empty.
    """
    try:
        if _env_flag("MINTFIG_DISABLE_HOOK"):
            return 0, ""
        if stdin_text is None:
            if sys.stdin is None or sys.stdin.isatty():
                return 0, ""
            stdin_text = sys.stdin.read(_MAX_STDIN_CHARS + 1)
        if not stdin_text or len(stdin_text) > _MAX_STDIN_CHARS or not stdin_text.strip():
            return 0, ""
        payload = json.loads(stdin_text)
        if not isinstance(payload, Mapping):
            return 0, ""
        result = _handle(payload, auto_run=auto_run)
    except Exception:  # noqa: BLE001 - hooks must never crash an agent session
        return 0, ""
    if result is None:
        return 0, ""
    host, blocks = result
    return 0, _envelope(host, "\n\n".join(blocks))


def _env_has_hook_disabled() -> bool:
    return _env_flag("MINTFIG_DISABLE_HOOK")
