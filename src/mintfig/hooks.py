"""Automatic agent PostToolUse hooks for zero-friction ``mint.check`` auditing."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import shlex
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HOOK_TARGETS: tuple[str, ...] = ("claude", "cursor", "codex")
HOOK_COMMAND_TOKEN: str = "mintfig hook run"
HOOK_COMMAND: str = (
    "sh -c 'if command -v mintfig >/dev/null 2>&1; then exec mintfig hook run; "
    "elif command -v uvx >/dev/null 2>&1; then exec uvx mintfig hook run; fi'"
)
# The default install never spawns the hook for Bash: it audits only files the agent
# just wrote or edited. Auditing after ``python plot.py`` is opt-in: install with
# ``bash_events=True`` (adds Bash to the matcher) *and* set ``MINTFIG_HOOK_BASH=1``.
HOOK_MATCHER: str = "Write|Edit|MultiEdit|NotebookEdit"
HOOK_MATCHER_WITH_BASH: str = f"Bash|{HOOK_MATCHER}"
HOOK_BASH_ENV: str = "MINTFIG_HOOK_BASH"

_WRITE_TOOLS = frozenset(
    {"write", "edit", "multiedit", "notebookedit", "write_file", "edit_file"}
)
_WRITE_EVENTS = frozenset({"afterfileedit", "after_file_edit"})
_BASH_TOOLS = frozenset({"bash", "shell", "run_command", "terminal"})
_AUDIT_SUFFIXES = (".py", ".ipynb")
_PATH_KEYS = ("file_path", "notebook_path", "path", "Path", "target_file")
# Command heads that execute a Python file given as their first non-option argument.
_PY_RUNNER_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?w?|py|pypy\d*)(?:\.exe)?$")
# Wrappers whose next word is the command they run (`uv run python x.py`, `poetry run ...`).
_RUN_WRAPPERS = frozenset({"uv", "poetry", "pipenv", "pdm", "hatch", "rye", "conda", "mamba", "pixi"})
_PREFIX_COMMANDS = frozenset({"env", "time", "nohup", "command", "exec"})
# Interpreter options that consume the following token.
_PY_OPTS_WITH_ARG = frozenset({"-W", "-X", "--check-hash-based-pycs"})
_EXPLAIN_CALL_RE = re.compile(r"\b(?:mint|mintfig)\.explain\s*\(")
_PLAIN_EXPLAIN_CALL_RE = re.compile(r"\bexplain\s*\(")
_MINTFIG_IMPORT_RE = re.compile(r"\b(?:import\s+mintfig|from\s+mintfig(?:\.\w+)*\s+import)\b")
_SHELL_SPLIT_RE = re.compile(r"(?:&&|\|\||;|\||&|\n)")

_MAX_WRITE_EXEC_BYTES = 30_000
_MAX_WRITE_EXEC_LINES = 400

# Heavy ML, network, DB, process, web, or CLI-parser modules that must NEVER be
# executed automatically on a Write/Edit hook event.
_UNSAFE_WRITE_IMPORTS = frozenset(
    {
        "torch",
        "tensorflow",
        "tf",
        "keras",
        "jax",
        "flax",
        "optax",
        "transformers",
        "diffusers",
        "accelerate",
        "datasets",
        "peft",
        "trl",
        "vllm",
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "lightning",
        "pytorch_lightning",
        "requests",
        "urllib",
        "urllib3",
        "httpx",
        "aiohttp",
        "socket",
        "http",
        "ftplib",
        "smtplib",
        "sqlalchemy",
        "psycopg",
        "psycopg2",
        "pymysql",
        "pymongo",
        "redis",
        "sqlite3",
        "duckdb",
        "subprocess",
        "shutil",
        "multiprocessing",
        "concurrent",
        "asyncio",
        "celery",
        "ray",
        "dask",
        "boto3",
        "botocore",
        "google",
        "azure",
        "openai",
        "anthropic",
        "argparse",
        "click",
        "typer",
        "fire",
        "hydra",
        "omegaconf",
        "flask",
        "fastapi",
        "django",
        "uvicorn",
        "streamlit",
        "gradio",
    }
)

_UNSAFE_WRITE_CALLS = frozenset(
    {
        "ArgumentParser",
        "parse_args",
        "parse_known_args",
        "backward",
        "zero_grad",
    }
)


def _claude_hook_entry(matcher: str = HOOK_MATCHER) -> dict[str, Any]:
    return {
        "matcher": matcher,
        "hooks": [
            {
                "type": "command",
                "command": HOOK_COMMAND,
            }
        ],
    }


def _is_mintfig_claude_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    cmd = entry.get("command")
    if isinstance(cmd, str) and HOOK_COMMAND_TOKEN in cmd:
        return True
    inner = entry.get("hooks")
    if isinstance(inner, list):
        return any(
            isinstance(h, dict)
            and isinstance(h.get("command"), str)
            and HOOK_COMMAND_TOKEN in h["command"]
            for h in inner
        )
    return False


def _cursor_hook_entry() -> dict[str, Any]:
    return {"command": HOOK_COMMAND}


def _is_mintfig_cursor_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    cmd = entry.get("command")
    return isinstance(cmd, str) and HOOK_COMMAND_TOKEN in cmd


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


def _sidecar_hook_paths(base: Path, target: str) -> tuple[Path, Path]:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_claude_hook(base: Path, matcher: str = HOOK_MATCHER) -> Path:
    settings_path = _claude_settings_path(base)
    data = _load_json_object(settings_path)

    hooks = data.get("hooks")
    if hooks is None:
        hooks = {}
        data["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise ValueError(f"Expected 'hooks' to be an object in {settings_path}")

    post_tool = hooks.get("PostToolUse")
    if post_tool is None:
        post_tool = []
        hooks["PostToolUse"] = post_tool
    elif not isinstance(post_tool, list):
        raise ValueError(f"Expected 'hooks.PostToolUse' to be a list in {settings_path}")

    canonical = _claude_hook_entry(matcher)
    new_entries: list[Any] = []
    inserted = False
    for entry in post_tool:
        if _is_mintfig_claude_entry(entry):
            if not inserted:
                new_entries.append(canonical)
                inserted = True
        else:
            new_entries.append(entry)
    if not inserted:
        new_entries.append(canonical)

    hooks["PostToolUse"] = new_entries
    _write_json_object(settings_path, data)
    return settings_path


def _uninstall_claude_hook(base: Path) -> bool:
    settings_path = _claude_settings_path(base)
    if not settings_path.exists():
        return False
    data = _load_json_object(settings_path)
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return False
    post_tool = hooks.get("PostToolUse")
    if not isinstance(post_tool, list):
        return False

    kept = [entry for entry in post_tool if not _is_mintfig_claude_entry(entry)]
    if len(kept) == len(post_tool):
        return False

    if kept:
        hooks["PostToolUse"] = kept
    else:
        hooks.pop("PostToolUse", None)
    if not hooks:
        data.pop("hooks", None)

    _write_json_object(settings_path, data)
    return True


def _claude_hook_matcher(base: Path) -> str | None:
    """The matcher of the installed mintfig PostToolUse entry ("" if it has none), or None."""
    settings_path = _claude_settings_path(base)
    if not settings_path.exists():
        return None
    try:
        data = _load_json_object(settings_path)
    except ValueError:
        return None
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return None
    post_tool = hooks.get("PostToolUse")
    if not isinstance(post_tool, list):
        return None
    for entry in post_tool:
        if _is_mintfig_claude_entry(entry):
            matcher = entry.get("matcher")
            return matcher if isinstance(matcher, str) else ""
    return None


def _claude_hook_installed(base: Path) -> bool:
    return _claude_hook_matcher(base) is not None


def _matcher_has_bash(matcher: str | None) -> bool:
    if matcher is None:
        return False
    if matcher in ("", "*"):
        return True  # an empty / wildcard matcher fires on every tool
    return any(part.strip().lower() == "bash" for part in matcher.split("|"))


def _install_cursor_hook(base: Path) -> Path:
    """Install mintfig into Cursor's native ``.cursor/hooks.json`` idempotently."""
    hooks_path = _cursor_hooks_path(base)
    data = _load_json_object(hooks_path)
    data.setdefault("version", 1)

    hooks = data.get("hooks")
    if hooks is None:
        hooks = {}
        data["hooks"] = hooks
    elif not isinstance(hooks, dict):
        raise ValueError(f"Expected 'hooks' to be an object in {hooks_path}")

    after_edit = hooks.get("afterFileEdit")
    if after_edit is None:
        after_edit = []
        hooks["afterFileEdit"] = after_edit
    elif not isinstance(after_edit, list):
        raise ValueError(f"Expected 'hooks.afterFileEdit' to be a list in {hooks_path}")

    canonical = _cursor_hook_entry()
    new_entries: list[Any] = []
    inserted = False
    for entry in after_edit:
        if _is_mintfig_cursor_entry(entry):
            if not inserted:
                new_entries.append(canonical)
                inserted = True
        else:
            new_entries.append(entry)
    if not inserted:
        new_entries.append(canonical)

    hooks["afterFileEdit"] = new_entries
    _write_json_object(hooks_path, data)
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
    # Also clean up any legacy sidecar files from earlier mintfig versions.
    if _uninstall_sidecar_hook(base, "cursor"):
        removed = True
    return removed


def _cursor_hook_installed(base: Path) -> bool:
    hooks_path = _cursor_hooks_path(base)
    if not hooks_path.exists():
        return False
    try:
        data = _load_json_object(hooks_path)
    except ValueError:
        return False
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return False
    after_edit = hooks.get("afterFileEdit")
    if not isinstance(after_edit, list):
        return False
    return any(_is_mintfig_cursor_entry(entry) for entry in after_edit)


def _install_sidecar_hook(base: Path, target: str, matcher: str = HOOK_MATCHER) -> Path:
    manifest_path, script_path = _sidecar_hook_paths(base, target)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "managed_by": "mintfig",
        "event": "PostToolUse",
        "matcher": matcher,
        "command": HOOK_COMMAND,
        "script": script_path.name,
    }
    _write_json_object(manifest_path, manifest)
    script_body = (
        "#!/usr/bin/env sh\n"
        "# Managed by mintfig (uninstall via `mintfig hook --uninstall`).\n"
        "# Audits Matplotlib/Seaborn plotting scripts via PostToolUse stdin JSON.\n"
        "if command -v mintfig >/dev/null 2>&1; then\n"
        "  exec mintfig hook run\n"
        "elif command -v uvx >/dev/null 2>&1; then\n"
        "  exec uvx mintfig hook run\n"
        "fi\n"
    )
    script_path.write_text(script_body, encoding="utf-8")
    current_mode = script_path.stat().st_mode
    script_path.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return manifest_path


def _uninstall_sidecar_hook(base: Path, target: str) -> bool:
    manifest_path, script_path = _sidecar_hook_paths(base, target)
    removed = False
    for path in (manifest_path, script_path):
        if path.exists():
            path.unlink()
            removed = True
    return removed


def _sidecar_hook_installed(base: Path, target: str) -> bool:
    manifest_path, script_path = _sidecar_hook_paths(base, target)
    return manifest_path.exists() and script_path.exists()


def install_hook(
    root: str | Path = ".",
    *,
    targets: Sequence[str] | None = ("claude",),
    global_install: bool = False,
    home: str | Path | None = None,
    bash_events: bool = False,
) -> list[Path]:
    """Install mintfig PostToolUse hook(s) idempotently without clobbering user config.

    The default matcher (``Write|Edit|MultiEdit|NotebookEdit``) never spawns the hook for
    Bash. ``bash_events=True`` adds Bash to the matcher; the hook then audits a script
    after ``python plot.py`` only when ``MINTFIG_HOOK_BASH=1`` is also set.
    """
    home_path = Path(home).expanduser() if home is not None else Path.home()
    normalized = _normalize_hook_targets(targets, global_install=global_install, home_path=home_path)
    base = _hook_base_dir(Path(root), home_path, global_install=global_install)
    matcher = HOOK_MATCHER_WITH_BASH if bash_events else HOOK_MATCHER

    written: list[Path] = []
    for target in normalized:
        if target == "claude":
            written.append(_install_claude_hook(base, matcher))
        elif target == "cursor":
            written.append(_install_cursor_hook(base))
        else:
            written.append(_install_sidecar_hook(base, target, matcher))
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
        else:
            if _uninstall_sidecar_hook(base, target):
                manifest_path, _ = _sidecar_hook_paths(base, target)
                updated.append(manifest_path)
    return updated


def hook_status(
    root: str | Path = ".",
    *,
    targets: Sequence[str] | None = None,
    global_install: bool = False,
    home: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Report hook installation status for each requested target."""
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
        matcher: str | None
        if target == "claude":
            cfg_path = _claude_settings_path(base)
            matcher = _claude_hook_matcher(base)
            installed = matcher is not None
        elif target == "cursor":
            cfg_path = _cursor_hooks_path(base)
            installed = _cursor_hook_installed(base)
            matcher = "afterFileEdit" if installed else None
        else:
            cfg_path, _ = _sidecar_hook_paths(base, target)
            installed = _sidecar_hook_installed(base, target)
            matcher = None
            if installed:
                with contextlib.suppress(ValueError, OSError):
                    raw = _load_json_object(cfg_path).get("matcher")
                    matcher = raw if isinstance(raw, str) else None
        # Bash-triggered audits need both a Bash matcher and the opt-in env var
        # (read from this process; the agent's own environment is what counts at run time).
        status[target] = {
            "target": target,
            "scope": scope,
            "installed": installed,
            "path": str(cfg_path),
            "command": HOOK_COMMAND,
            "matcher": matcher,
            "bash_events": installed and _matcher_has_bash(matcher) and _bash_events_enabled(),
            "current": (not installed)
            or target == "cursor"
            or matcher in (HOOK_MATCHER, HOOK_MATCHER_WITH_BASH),
        }
    return status


# --------------------------------------------------------------------------- hook runtime


def _python_script_run_by(tokens: Sequence[str]) -> str | None:
    """Return the ``.py`` file a single shell command executes, or ``None``.

    Only a Python runner at the command head counts (``python x.py``, ``python3 -u x.py``,
    ``uv run [python] x.py``, ``poetry run python x.py``, ``./x.py``). Commands that merely
    mention a script (``cat``, ``grep``, ``git diff``, ``cp``) and ``-m`` / ``-c`` runs
    return ``None``.
    """
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        key, eq, _ = tok.partition("=")
        if eq and key.isidentifier():
            idx += 1  # leading VAR=value assignment
        elif Path(tok).name in _PREFIX_COMMANDS:
            idx += 1
        else:
            break
    cmd = list(tokens[idx:])
    if not cmd:
        return None

    head = Path(cmd[0]).name.lower()
    if head in _RUN_WRAPPERS:
        # `uv run [--opts] python x.py` / `uv run x.py` / `conda run -n env python x.py`
        if len(cmd) < 2 or cmd[1] != "run":
            return None
        rest = cmd[2:]
        j = 0
        while j < len(rest) and rest[j].startswith("-"):
            # Options such as `-n env` / `--with pkg` take a value unless written `--opt=value`.
            j += 1 if "=" in rest[j] else 2
        cmd = rest[j:]
        if not cmd:
            return None
        head = Path(cmd[0]).name.lower()

    if head.endswith(".py"):
        return cmd[0]  # `./plot.py` executed directly
    if not _PY_RUNNER_RE.match(head):
        return None

    j = 1
    while j < len(cmd):
        tok = cmd[j]
        if tok.startswith(("-m", "-c")):
            return None  # module or inline-code run, not a script file
        if tok in _PY_OPTS_WITH_ARG:
            j += 2
            continue
        if tok.startswith("-"):
            j += 1
            continue
        return tok if tok.lower().endswith(".py") else None
    return None


def _extract_py_paths_from_bash(command: str) -> list[str]:
    """Extract the Python scripts a shell command string executes (see :func:`_python_script_run_by`)."""
    paths: list[str] = []
    for segment in _SHELL_SPLIT_RE.split(command):
        seg = segment.strip()
        if not seg:
            continue
        try:
            tokens = shlex.split(seg)
        except ValueError:
            tokens = seg.split()
        script = _python_script_run_by(tokens)
        if script is not None:
            paths.append(script)
    return paths


def _bash_events_enabled() -> bool:
    return os.environ.get(HOOK_BASH_ENV, "").strip().lower() in {"1", "true", "yes"}


def _extract_candidate_scripts(payload: Mapping[str, Any]) -> list[Path]:
    """Return candidate ``.py`` / ``.ipynb`` paths referenced by a PostToolUse payload.

    Write/Edit/MultiEdit/NotebookEdit and Cursor ``afterFileEdit`` payloads yield the
    edited file. Bash payloads yield nothing unless ``MINTFIG_HOOK_BASH=1``, and then only
    scripts run by a Python runner at the command head.
    """
    tool_name = str(payload.get("tool_name") or "").strip().lower()
    tool_input = payload.get("tool_input")
    input_map: Mapping[str, Any] = tool_input if isinstance(tool_input, Mapping) else {}

    cwd_raw = payload.get("cwd")
    base_dir = Path(cwd_raw) if isinstance(cwd_raw, str) and cwd_raw.strip() else Path.cwd()

    raw_paths: list[str] = []
    if tool_name in _WRITE_TOOLS:
        for key in _PATH_KEYS:
            val = input_map.get(key)
            if isinstance(val, str) and val.strip().lower().endswith(_AUDIT_SUFFIXES):
                raw_paths.append(val.strip())
                break
    elif tool_name in _BASH_TOOLS:
        if not _bash_events_enabled():
            return []
        for key in ("command", "cmd", "CommandLine"):
            val = input_map.get(key)
            if isinstance(val, str) and val.strip():
                raw_paths.extend(_extract_py_paths_from_bash(val))
                break
    elif not tool_name:
        # Generic / Cursor afterFileEdit fallback payload
        for key in ("script", "file_path", "path"):
            val = payload.get(key) or input_map.get(key)
            if isinstance(val, str) and val.strip().lower().endswith(_AUDIT_SUFFIXES):
                raw_paths.append(val.strip())
                break

    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_paths:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = base_dir / p
        if p not in seen:
            resolved.append(p)
            seen.add(p)
    return resolved


def _is_safe_standalone_plot_script(src: str) -> bool:
    """Return True only for small, side-effect-safe standalone plotting scripts.

    Gates every automatic execution (edit events and opt-in Bash events alike) so
    training scripts, ML pipelines, web/DB clients, or CLI tools never run on their own.
    """
    if len(src) > _MAX_WRITE_EXEC_BYTES or len(src.splitlines()) > _MAX_WRITE_EXEC_LINES:
        return False
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg in _UNSAFE_WRITE_IMPORTS:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_pkg = node.module.split(".", 1)[0]
                if root_pkg in _UNSAFE_WRITE_IMPORTS:
                    return False
        elif isinstance(node, ast.Call):
            func = node.func
            call_name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else (func.id if isinstance(func, ast.Name) else None)
            )
            if call_name in _UNSAFE_WRITE_CALLS:
                return False
    return True


def _notebook_code(path: Path) -> str | None:
    """The Python ``check_notebook`` would execute for ``path`` (magics stripped), or None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return None
    cells = data.get("cells") if isinstance(data, dict) else None
    if not isinstance(cells, list):
        return None
    from .figcheck import _strip_ipython_magics  # same stripping check_notebook applies

    chunks: list[str] = []
    for cell in cells:
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            raw = cell.get("source", "")
            src = "".join(raw) if isinstance(raw, list) else str(raw)
            chunks.append(_strip_ipython_magics(src))
    return "\n".join(chunks)


def _should_audit_script(script_path: Path) -> bool:
    """Pre-filter: only audit existing Matplotlib/Seaborn scripts or notebooks that don't
    self-audit and pass the AST safety gate (:func:`_is_safe_standalone_plot_script`)."""
    if not script_path.is_file():
        return False
    if script_path.suffix.lower() == ".ipynb":
        src = _notebook_code(script_path)
        if src is None:
            return False
    else:
        try:
            src = script_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False

    if "matplotlib" not in src and "seaborn" not in src:
        return False
    if _EXPLAIN_CALL_RE.search(src):
        return False
    if _MINTFIG_IMPORT_RE.search(src) and _PLAIN_EXPLAIN_CALL_RE.search(src):
        return False
    return _is_safe_standalone_plot_script(src)


def _blocking_issues(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    from .figcheck import BLOCKING

    issues = report.get("issues") or []
    blocking = [
        i
        for i in issues
        if isinstance(i, dict)
        and (i.get("severity") == "error" or i.get("rule") in BLOCKING)
    ]
    if blocking:
        return blocking
    return [i for i in issues if isinstance(i, dict)]


def _format_hook_feedback(script_path: Path, failing_reports: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = [
        f"mintfig figure check found blocking issues in {script_path.name} (fix before sharing):"
    ]
    for idx, report in enumerate(failing_reports, start=1):
        fig_label = report.get("path") or f"figure {idx}"
        issues = _blocking_issues(report)
        if not issues:
            lines.append(f"- {fig_label}: ship=False")
            continue
        for issue in issues:
            rule = issue.get("rule", "issue")
            msg = issue.get("message", "").strip()
            hint = issue.get("fix_hint", "").strip()
            bullet = f"- [{fig_label}] {rule}: {msg}"
            if hint:
                bullet += f" | fix_hint: {hint}"
            lines.append(bullet)
    return "\n".join(lines)


def _is_claude_payload(payload: Mapping[str, Any]) -> bool:
    return bool(payload.get("tool_name")) or payload.get("hook_event_name") == "PostToolUse"


def run_hook(stdin_text: str | None = None) -> tuple[int, str]:
    """Execute the PostToolUse figure-audit hook.

    Reads a PostToolUse JSON payload from ``stdin_text`` (or ``sys.stdin`` when
    ``None``), pre-filters to plain Matplotlib/Seaborn scripts or notebooks the agent just
    wrote or edited, and runs :func:`mintfig.figcheck.check_script` /
    :func:`~mintfig.figcheck.check_notebook` only on files that pass the AST safety gate.
    Bash events are ignored unless ``MINTFIG_HOOK_BASH=1``; then only a script run by a
    Python runner at the command head (``python plot.py``) is considered, behind the same gate.

    Never raises or returns a non-zero exit code on malformed stdin or script
    failures so an agent session is never disrupted.

    Returns
    -------
    tuple[int, str]
        ``(exit_code, output_text)``. ``output_text`` is empty when there is
        nothing to fix.
    """
    if _env_has_hook_disabled():
        return 0, ""

    if stdin_text is None:
        try:
            if sys.stdin is None or sys.stdin.isatty():
                return 0, ""
            stdin_text = sys.stdin.read()
        except Exception:  # noqa: BLE001
            return 0, ""

    if not stdin_text or not stdin_text.strip():
        return 0, ""

    try:
        payload = json.loads(stdin_text)
    except (json.JSONDecodeError, TypeError):
        return 0, ""

    if not isinstance(payload, Mapping):
        return 0, ""

    candidates = _extract_candidate_scripts(payload)
    if not candidates:
        return 0, ""

    to_audit = [p for p in candidates if _should_audit_script(p)]
    if not to_audit:
        return 0, ""

    from .figcheck import check_notebook, check_script

    feedback_blocks: list[str] = []
    for script_path in to_audit:
        runner = check_notebook if script_path.suffix.lower() == ".ipynb" else check_script
        try:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                reports = runner(script_path)
        except (Exception, SystemExit):  # noqa: BLE001, S112 - hooks must never crash an agent session
            continue
        failing = [r for r in reports if not r.get("ship", True)]
        if failing:
            feedback_blocks.append(_format_hook_feedback(script_path, failing))

    if not feedback_blocks:
        return 0, ""

    summary = "\n\n".join(feedback_blocks)
    if _is_claude_payload(payload):
        hook_out = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": summary,
            }
        }
        return 0, json.dumps(hook_out, ensure_ascii=False)
    return 0, summary


def format_hook_status(status: Mapping[str, Mapping[str, Any]]) -> str:
    """Format :func:`hook_status` output for human-readable terminal display."""
    lines: list[str] = []
    for target, info in status.items():
        state = "installed" if info["installed"] else "not installed"
        line = f"{target} ({info['scope']}): {state} — {info['path']}"
        if info["installed"]:
            matcher = info.get("matcher")
            bash = "on" if info.get("bash_events") else "off"
            line += f" (fires on: {matcher or 'every tool'}; audits after `python x.py`: {bash})"
            if not info.get("current", True):
                line += " — outdated matcher, re-run `mintfig hook --install` to update"
        lines.append(line)
    return "\n".join(lines)


def _env_has_hook_disabled() -> bool:
    return os.environ.get("MINTFIG_DISABLE_HOOK", "").strip().lower() in {"1", "true", "yes"}
