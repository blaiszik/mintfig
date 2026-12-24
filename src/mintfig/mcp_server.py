"""Zero-dependency JSON-RPC 2.0 stdio MCP server & interactive MCP App for mintfig.

Exposes seven message-first visualization tools over standard Model Context Protocol
(JSON-RPC 2.0 over newline-delimited stdin/stdout) plus a self-contained interactive
MCP App resource (``ui://mintfig/figure`` with MIME ``text/html;profile=mcp-app``)
compatible with Antigravity, Claude Desktop, Claude Code, Cursor, and Gemini CLI.

Tools
-----
- ``mint_explain``: Render a multi-panel ``mint.explain`` JSON spec (dot-matrix + PNG + interactive UI).
- ``mint_check``: Audit an existing Matplotlib ``.py`` script or ``.ipynb`` notebook (with PNG previews).
- ``mint_plot_file``: Plot CSV/TSV/JSON/JSONL/hyperfine/pytest/JUnit files automatically.
- ``mint_card``: Render a PR/release KPI summary card (terminal card + PNG + interactive UI).
- ``mint_edit``: Surgically edit a saved mintfig PNG or JSON spec without rewriting a script.
- ``mint_diff``: Compare two benchmark or evaluation runs with noise-gated regression checks.
- ``mint_chip``: Render an inline ``mintchip`` chip or shared-scale table when installed.

Installed packages add tools through the ``mintfig.mcp`` entry-point group (``register_tool``).

CLI Entry Point
---------------
- ``mintfig mcp``: Start the stdio JSON-RPC 2.0 MCP server.
- ``mintfig mcp --install [--target ...] [--no-chip] [--dry-run]``: Register mintfig in agent hosts.
- ``mintfig mcp --status [--json]``: Report which MCP hosts have mintfig configured.
- ``mintfig mcp --print-config [--no-chip]``: Print the standard ``mcpServers`` JSON config snippet.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import html as _html
import inspect
import io
import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from . import __version__

__all__ = [
    "APP_MIME_TYPE",
    "APP_RESOURCE_URI",
    "DEFAULT_PROTOCOL_VERSION",
    "MCP_ENTRY_POINT_GROUP",
    "MCP_SERVER_ENTRY",
    "MCP_SERVER_ENTRY_NO_CHIP",
    "MCP_TARGETS",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "MCPServer",
    "cli_mcp",
    "default_mcp_config_paths",
    "explanation_result",
    "install_mcp_config",
    "mcp_status",
    "print_mcp_config",
    "register_tool",
    "run_stdio_server",
]

#: MCP App resource URI for interactive figure rendering (SEP-1865).
APP_RESOURCE_URI: str = "ui://mintfig/figure"
#: MCP App HTML resource MIME type.
APP_MIME_TYPE: str = "text/html;profile=mcp-app"
#: Primary MCP protocol version advertised by this server.
DEFAULT_PROTOCOL_VERSION: str = "2025-03-26"
#: Recognized MCP protocol versions (client version echoed when supported).
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")
#: Standard zero-install ``uvx`` MCP server registration entry (includes companion ``mintchip``).
MCP_SERVER_ENTRY: dict[str, Any] = {
    "command": "uvx",
    "args": ["--from", "mintfig[chip]", "mintfig", "mcp"],
}
#: Minimal ``uvx`` MCP server registration entry without companion ``mintchip`` (``--no-chip``).
MCP_SERVER_ENTRY_NO_CHIP: dict[str, Any] = {
    "command": "uvx",
    "args": ["mintfig", "mcp"],
}
#: Canonical MCP host target identifiers for ``mintfig mcp --install``.
MCP_TARGETS: tuple[str, ...] = (
    "claude-code",
    "claude-desktop",
    "cursor",
    "gemini",
    "antigravity",
)
_TARGET_ALIASES: dict[str, str] = {
    "claude": "claude-code",
    "claude-code": "claude-code",
    "claude_code": "claude-code",
    "claude-desktop": "claude-desktop",
    "claude_desktop": "claude-desktop",
    "desktop": "claude-desktop",
    "cursor": "cursor",
    "gemini": "gemini",
    "gemini-cli": "gemini",
    "gemini_cli": "gemini",
    "antigravity": "antigravity",
    "agy": "antigravity",
}

_PROTOCOL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_STYLE_TAG_RE = re.compile(r"<style\b[^>]*>.*?</style>", re.DOTALL | re.IGNORECASE)
_BODY_RE = re.compile(r"<body\b[^>]*>(.*)</body>", re.DOTALL | re.IGNORECASE)
_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.DOTALL | re.IGNORECASE)

_UI_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_RESOURCE_URI},
    "ui/resourceUri": APP_RESOURCE_URI,
}

_SERVER_INSTRUCTIONS = (
    "mintfig renders message-first scientific and engineering figures with verified facts, "
    "72-column 2x4 dot-matrix terminal summaries, high-DPI PNGs, and an interactive "
    "ui://mintfig/figure MCP App viewer. Use mint_explain for multi-panel specs, "
    "mint_plot_file for CSV/TSV/JSON/hyperfine/pytest/JUnit files, mint_card for PR/release "
    "KPI cards, mint_check to run and audit Matplotlib scripts or notebooks (it executes the "
    "file's code, so use it only on files you would run yourself), "
    "mint_edit to refine saved figures, mint_diff to compare benchmark runs, and mint_chip "
    "for inline word-sized graphics when mintchip is installed."
)


# --------------------------------------------------------------------------- #
# Rendering & matplotlib safety helpers
# --------------------------------------------------------------------------- #


def _ensure_agg_backend() -> None:
    """Select Matplotlib's non-interactive Agg backend before pyplot is imported."""
    if not os.environ.get("MPLBACKEND"):
        os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    backend = str(matplotlib.get_backend()).lower()
    if "agg" not in backend:
        with contextlib.suppress(Exception):
            matplotlib.use("Agg", force=True)


def _figure_to_png_b64(fig: Any, *, facecolor: str = "#FFFFFF", dpi: int = 150) -> str:
    """Render a Matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=dpi,
        facecolor=facecolor,
        edgecolor=facecolor,
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _themed_png_b64(obj: Any) -> str:
    """Render an Explanation or SummaryCard to base64 PNG inside its own theme context.

    The figure was laid out under ``obj.theme.rc_context(obj.spec)`` (fonts, sizes); drawing
    it outside that context swaps the font and pushes text past the canvas edge. This is
    the same context ``Explanation._repr_png_`` and ``save()`` render in.
    """
    from ._explain.core import _GlyphCapture

    with obj.theme.rc_context(obj.spec), _GlyphCapture():
        return _figure_to_png_b64(
            obj.fig,
            facecolor=obj.theme.background,
            dpi=int(getattr(obj.spec, "dpi_combo", 150) or 150),
        )


class ToolInputError(ValueError):
    """A rejected tool call: carries a ``fix_hint`` and a ``rule`` for the error payload."""

    def __init__(self, message: str, *, fix_hint: str, rule: str) -> None:
        super().__init__(message)
        self.fix_hint = fix_hint
        self.rule = rule


#: Seconds a ``mint_check`` script may run (in its own subprocess) before it is stopped.
_CHECK_TIMEOUT_ENV = "MINTFIG_MCP_CHECK_TIMEOUT"
_CHECK_TIMEOUT_DEFAULT_S = 60.0
_CHECK_TIMEOUT_MAX_S = 600.0
#: Largest preview PNG ``mint_check`` reads back and base64-encodes (larger ones are skipped).
_MAX_PREVIEW_BYTES = 8 * 1024 * 1024
#: Suffixes an ``out`` argument may name (figures and documents only).
_OUT_SUFFIXES = frozenset({".png", ".svg", ".pdf", ".html", ".json", ".md", ".txt"})
_PYTHON_NAME_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?w?|pypy\d*(?:\.\d+)?)(?:\.exe)?$", re.IGNORECASE)
_PYTHON_PROBE_TOKEN = "mintfig-python-probe-ok"
_PYTHON_PROBE_TIMEOUT_S = 10.0


def _check_timeout_s() -> float:
    """``MINTFIG_MCP_CHECK_TIMEOUT`` if it is a finite number in (0, 600], else 60."""
    import math

    raw = os.environ.get(_CHECK_TIMEOUT_ENV, "").strip()
    try:
        value = float(raw) if raw else _CHECK_TIMEOUT_DEFAULT_S
    except ValueError:
        value = _CHECK_TIMEOUT_DEFAULT_S
    if not math.isfinite(value) or not 0 < value <= _CHECK_TIMEOUT_MAX_S:
        return _CHECK_TIMEOUT_DEFAULT_S
    return value


def _validate_python_arg(raw: Any) -> str:
    """Resolve ``mint_check``'s ``python`` to a real Python interpreter, or raise ToolInputError.

    The executable's name must look like a Python interpreter (``python``, ``python3.12``,
    ``pypy3``) and it must answer a ``-c`` probe (stdin closed, 10 s timeout) as Python does.
    """
    import shutil
    import subprocess

    hint = (
        "Pass the project's interpreter, e.g. /path/to/project/.venv/bin/python (check with "
        "`/path/to/project/.venv/bin/python -c 'import sys; print(sys.executable)'`)."
    )
    if not isinstance(raw, str) or not raw.strip():
        raise ToolInputError("mint_check 'python' must be a path to a Python interpreter.", fix_hint=hint, rule="invalid_python")
    given = Path(raw.strip()).expanduser()
    found = str(given) if given.is_file() else shutil.which(raw.strip())
    if found is None:
        raise ToolInputError(f"Python interpreter not found: {raw}", fix_hint=hint, rule="invalid_python")
    cand = Path(found)
    if not (_PYTHON_NAME_RE.match(cand.name) or _PYTHON_NAME_RE.match(cand.resolve().name)):
        raise ToolInputError(
            f"mint_check 'python' must name a Python interpreter, not {cand.name!r}.",
            fix_hint=hint,
            rule="invalid_python",
        )
    if not os.access(cand, os.X_OK):
        raise ToolInputError(f"{cand} is not executable.", fix_hint=hint, rule="invalid_python")
    from .figcheck import _run_capped

    try:
        # stdin closed, output capped at 4 KB, the probe's process group ended on timeout.
        code, out, _, _ = _run_capped(
            [str(cand), "-c", f"import sys; sys.stdout.write({_PYTHON_PROBE_TOKEN!r})"],
            timeout=_PYTHON_PROBE_TIMEOUT_S,
            capture_limit=4096,
        )
        ok = code == 0 and out[:64].decode("utf-8", "replace").strip() == _PYTHON_PROBE_TOKEN
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        raise ToolInputError(f"{cand} did not answer as a Python interpreter.", fix_hint=hint, rule="invalid_python")
    return str(cand)


def _validate_out(raw: Any, tool: str) -> str | None:
    """Check an ``out`` argument and return the resolved path to write (None when absent).

    Allowed: a figure/document suffix (``_OUT_SUFFIXES``); an existing target only if it is
    a regular file with the same suffix (a symlink is judged by what it points to); a parent
    folder that exists, or that will be created inside the working directory or the system
    temp directory. Absolute paths into existing folders are fine.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    allowed = ", ".join(sorted(_OUT_SUFFIXES))
    if not isinstance(raw, str):
        raise ToolInputError(f"{tool} 'out' must be a file path string.", fix_hint=f"Use a path ending in {allowed}.", rule="invalid_out")
    given = Path(raw.strip()).expanduser()
    if not given.is_absolute():
        given = Path.cwd() / given
    suffix = given.suffix.lower()
    if suffix not in _OUT_SUFFIXES:
        raise ToolInputError(
            f"{tool} 'out' must end in one of {allowed}, not {given.name!r}.",
            fix_hint="Save figures as .png/.svg/.pdf/.html (specs as .json).",
            rule="invalid_out",
        )
    real = given.resolve()
    if (real.exists() or given.is_symlink()) and (not real.is_file() or real.suffix.lower() != suffix):
        raise ToolInputError(
            f"{tool} will not overwrite {real} with a {suffix} file.",
            fix_hint="Choose a new file name, or an existing file of the same type.",
            rule="invalid_out",
        )
    parent = real.parent
    if not parent.is_dir():
        roots = [Path.cwd().resolve(), Path(tempfile.gettempdir()).resolve()]
        if not any(parent == r or r in parent.parents for r in roots):
            raise ToolInputError(
                f"{tool} will not create the folder {parent} outside the working directory.",
                fix_hint="Write into an existing folder, or a new one under the working directory.",
                rule="invalid_out",
            )
    return str(real)


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` block."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _extract_card_fragment(full_html: str) -> str:
    """Extract a self-contained embeddable HTML fragment from ``SummaryCard.to_html()``."""
    styles = _STYLE_TAG_RE.findall(full_html)
    body_match = _BODY_RE.search(full_html)
    body_inner = body_match.group(1).strip() if body_match else full_html
    # Scope card body styles lightly so they blend cleanly inside the MCP App shell.
    cleaned_styles: list[str] = []
    for st in styles:
        s = st.replace("html,body{", ".mf-card-shell{").replace("body{", ".mf-card-shell{")
        cleaned_styles.append(s)
    return "\n".join(cleaned_styles) + f'\n<div class="mf-card-shell">{body_inner}</div>'


def _load_junit_xml_rows(path: Path) -> list[dict[str, Any]]:
    """Parse a JUnit XML report into tabular rows for ``mint_plot_file``."""
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise ValueError(f"{path.name} is not valid JUnit XML: {exc}") from exc

    root = tree.getroot()
    cases = list(root.iter("testcase"))
    if not cases:
        raise ValueError(f"{path.name} contains no <testcase> elements.")

    rows: list[dict[str, Any]] = []
    for case in cases:
        name = str(case.attrib.get("name") or "unnamed").strip()
        classname = str(case.attrib.get("classname") or "").strip()
        raw_time = case.attrib.get("time", "0")
        try:
            time_ms = round(float(raw_time) * 1000.0, 3)
        except ValueError:
            time_ms = 0.0
        if case.find("failure") is not None:
            status = "failed"
        elif case.find("error") is not None:
            status = "error"
        elif case.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        short_name = name if not classname else f"{classname.rsplit('.', 1)[-1]}.{name}"
        rows.append(
            {
                "test": short_name,
                "duration_ms": time_ms,
                "status": status,
            }
        )
    return rows


def _derive_takeaway(panel: Any, path: Path) -> str:
    """Derive a clean, factual takeaway sentence when the caller omits one."""
    facts = list(getattr(panel, "facts", ()) or ())
    if facts:
        top = str(facts[0]).strip().rstrip(".")
        if top:
            return f"{path.stem}: {top}"
    desc = str(getattr(panel, "describe", "") or "").strip()
    if desc:
        return f"{path.stem}: {desc}"
    return f"Summary of {path.name}"


_FOREST_CI_PAIRS: tuple[tuple[str, str], ...] = (
    ("lo", "hi"),
    ("ci_lo", "ci_hi"),
    ("lower", "upper"),
    ("ci_lower", "ci_upper"),
    ("err_lo", "err_hi"),
    ("low", "high"),
    ("min", "max"),
)
_FOREST_ERR_COLS: tuple[str, ...] = (
    "error",
    "err",
    "ci",
    "se",
    "sem",
    "sd",
    "std",
    "stddev",
    "half_width",
)
_FOREST_EST_HINTS: tuple[str, ...] = (
    "estimate",
    "effect",
    "value",
    "mean",
    "beta",
    "hr",
    "or",
    "lift",
    "delta",
    "score",
    "diff",
)
_FOREST_N_COLS: tuple[str, ...] = ("n", "sample_size", "count")


def _build_forest_panel_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    name_col: str | None = None,
    val_col: str | None = None,
    error_col: str | None = None,
    error_lo: str | None = None,
    error_hi: str | None = None,
    error_label: str | None = None,
    kw: Mapping[str, Any] | None = None,
) -> Any:
    """Build a ``mint.forest`` panel from tabular rows with CI/error auto-detection."""
    import mintfig as mint

    if not rows:
        raise ValueError("Data file contains zero rows.")

    cols = list(dict.fromkeys(str(k) for row in rows for k in row))
    col_lower = {c.lower(): c for c in cols}
    num_cols = [
        c
        for c in cols
        if any(isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool) for r in rows)
    ]
    cat_cols = [c for c in cols if c not in num_cols]

    lo_c = error_lo
    hi_c = error_hi
    if (lo_c is None) ^ (hi_c is None):
        raise ValueError("Specify both lower and upper interval columns (e.g. lo and hi).")
    if lo_c is None and hi_c is None and error_col is None:
        for lo_cand, hi_cand in _FOREST_CI_PAIRS:
            if lo_cand in col_lower and hi_cand in col_lower:
                lo_c, hi_c = col_lower[lo_cand], col_lower[hi_cand]
                break

    err_c = error_col
    if lo_c is None and err_c is None:
        for cand in _FOREST_ERR_COLS:
            if cand in col_lower and col_lower[cand] in num_cols:
                err_c = col_lower[cand]
                break

    if lo_c is None and err_c is None:
        raise ValueError(
            "kind='forest' requires uncertainty columns: provide a lower/upper CI pair "
            "(lo/hi, ci_lo/ci_hi, lower/upper) or a symmetric error column (error, err, se, sd, stddev). "
            f"Found columns: {', '.join(cols)}."
        )

    reserved = {c for c in (lo_c, hi_c, err_c) if c is not None}
    n_c = next(
        (col_lower[c] for c in _FOREST_N_COLS if c in col_lower and col_lower[c] in num_cols and col_lower[c] not in reserved),
        None,
    )
    if n_c is not None:
        reserved.add(n_c)

    name_c = name_col or (cat_cols[0] if cat_cols else cols[0])
    if val_col is not None:
        est_c = val_col
    else:
        avail_nums = [c for c in num_cols if c not in reserved and c != name_c]
        est_c = next(
            (c for c in avail_nums if c.lower() in _FOREST_EST_HINTS),
            avail_nums[0] if avail_nums else (num_cols[0] if num_cols else cols[1]),
        )

    data_map: dict[str, float] = {}
    error_map: dict[str, Any] = {}
    n_map: dict[str, int] = {}
    for r in rows:
        raw_name = r.get(name_c)
        raw_est = r.get(est_c)
        if raw_name is None or raw_est is None:
            continue
        key = str(raw_name)
        data_map[key] = float(raw_est)
        if lo_c is not None and hi_c is not None:
            if r.get(lo_c) is None or r.get(hi_c) is None:
                raise ValueError(f"Row {key!r} is missing interval bounds in columns {lo_c!r}/{hi_c!r}.")
            error_map[key] = (float(r[lo_c]), float(r[hi_c]))
        elif err_c is not None:
            if r.get(err_c) is None:
                raise ValueError(f"Row {key!r} is missing error value in column {err_c!r}.")
            error_map[key] = float(r[err_c])
        if n_c is not None and r.get(n_c) is not None:
            n_map[key] = round(float(r[n_c]))

    if not data_map:
        raise ValueError(f"No valid forest rows found using name={name_c!r}, value={est_c!r}.")

    panel_kw = dict(kw or {})
    if error_label is not None:
        panel_kw["error_label"] = error_label
    elif "error_label" not in panel_kw:
        if lo_c is not None:
            panel_kw["error_label"] = "95% CI" if "ci" in lo_c.lower() else "interval"
        elif err_c is not None and ("sd" in err_c.lower() or "std" in err_c.lower()):
            panel_kw["error_label"] = "±1 s.d."
        else:
            panel_kw["error_label"] = "±error"
    if n_map and "n" not in panel_kw:
        panel_kw["n"] = n_map
    return mint.forest(data_map, error=error_map, **panel_kw)


def _build_panel_from_rows(rows: list[dict[str, Any]], kind: str, title: str | None = None) -> Any:
    """Build an explicit mintfig panel from loaded rows for ``mint_plot_file``."""
    import mintfig as mint

    if not rows:
        raise ValueError("Data file contains zero rows.")

    cols = list(dict.fromkeys(str(k) for row in rows for k in row))
    num_cols = [
        c
        for c in cols
        if any(isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool) for r in rows)
    ]
    cat_cols = [c for c in cols if c not in num_cols]
    kw: dict[str, Any] = {}
    if title:
        kw["title"] = title

    if kind == "compare":
        if cat_cols:
            kw["name"] = cat_cols[0]
        if num_cols:
            kw["value"] = num_cols[0]
        return mint.compare(rows, **kw)
    if kind == "share":
        if cat_cols:
            kw["name"] = cat_cols[0]
        if num_cols:
            kw["value"] = num_cols[0]
        return mint.share(rows, **kw)
    if kind == "table":
        return mint.table(rows, **kw)
    if kind in {"distribution", "histogram"}:
        if cat_cols:
            kw["group"] = cat_cols[0]
        if num_cols:
            kw["value"] = num_cols[0]
        return mint.histogram(rows, **kw) if kind == "histogram" else mint.distribution(rows, **kw)
    if kind == "trend":
        x_col = cols[0]
        y_col = num_cols[1] if len(num_cols) >= 2 and x_col == num_cols[0] else (num_cols[0] if num_cols else cols[-1])
        series_col = cat_cols[0] if cat_cols and cat_cols[0] != x_col else None
        return mint.trend(x_col, series_col, y=y_col, data=rows, **kw)
    if kind == "change":
        if len(num_cols) < 2:
            raise ValueError("kind='change' requires at least two numeric columns (before, after).")
        if cat_cols:
            kw["name"] = cat_cols[0]
        return mint.change(num_cols[0], num_cols[1], data=rows, **kw)
    if kind == "relate":
        if len(num_cols) < 2:
            raise ValueError("kind='relate' requires at least two numeric columns (x, y).")
        if cat_cols:
            kw["names"] = cat_cols[0]
        return mint.relate(num_cols[0], num_cols[1], data=rows, **kw)
    if kind == "matrix":
        return mint.matrix(rows, **kw)
    if kind == "waterfall":
        if cat_cols:
            kw["name"] = cat_cols[0]
        if num_cols:
            kw["value"] = num_cols[0]
        return mint.waterfall(rows, **kw)
    if kind == "timeline":
        spans = []
        for r in rows:
            vals = list(r.values())
            if len(vals) >= 3:
                spans.append((str(vals[0]), float(vals[1]), float(vals[2])))
        return mint.timeline(spans, **kw)
    if kind == "flow":
        stages = []
        name_c = cat_cols[0] if cat_cols else cols[0]
        val_c = num_cols[0] if num_cols else cols[1]
        for r in rows:
            stages.append((str(r.get(name_c, "")), float(r.get(val_c, 0.0))))
        return mint.flow(stages, **kw)
    if kind == "forest":
        return _build_forest_panel_from_rows(rows, kw=kw)
    raise ValueError(
        f"Unsupported panel kind {kind!r}. Use 'auto', compare, trend, change, "
        "distribution, histogram, relate, matrix, table, waterfall, timeline, flow, forest, or share."
    )


# --------------------------------------------------------------------------- #
# Interactive MCP App HTML Viewer (ui://mintfig/figure)
# --------------------------------------------------------------------------- #


def _build_mcp_app_html(initial_payload: Mapping[str, Any] | None = None) -> str:
    """Build the zero-CDN, CSP-compliant interactive MCP App HTML document.

    Implements the SEP-1865 MCP Apps JSON-RPC 2.0 ``postMessage`` handshake
    (``ui/initialize`` -> ``ui/notifications/initialized``), live host theme &
    CSS variable syncing (``ui/notifications/host-context-changed``), live tool
    result updates (``ui/notifications/tool-result`` & ``ui/notifications/tool-input``),
    auto-resize (``ui/notifications/size-changed``), theme switching
    (Auto / Light / Dark / Mint / Pine), Copy SVG, hover-to-cite, and brush-to-prompt.
    """
    init_json = _safe_json_for_script(dict(initial_payload) if initial_payload else None)
    initial_title = _html.escape(
        str(initial_payload.get("takeaway") or "mintfig Interactive Figure")
        if initial_payload
        else "mintfig Interactive Figure",
        quote=True,
    )
    app_version = _html.escape(__version__, quote=True)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{initial_title}</title>
<style>
:root {{
  --app-bg: var(--color-background-primary, #FFFFFF);
  --app-surface: var(--color-background-secondary, #F7F9FB);
  --app-ink: var(--color-text-primary, #1A1D21);
  --app-muted: var(--color-text-secondary, #5B6570);
  --app-border: var(--color-border-primary, #DDE3EA);
  --app-accent: #0F8B6D;
  --app-good: #0F8B6D;
  --app-bad: #C93B2B;
  --app-font: var(--font-sans, system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif);
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-mf-scheme="light"]):not([data-mf-scheme="mint"]) {{
    --app-bg: var(--color-background-primary, #14181F);
    --app-surface: var(--color-background-secondary, #1C222B);
    --app-ink: var(--color-text-primary, #E6E9EE);
    --app-muted: var(--color-text-secondary, #98A3B3);
    --app-border: var(--color-border-primary, #2B3340);
    --app-accent: #34D399;
    --app-good: #34D399;
    --app-bad: #F47E62;
  }}
}}
:root[data-mf-scheme="light"] {{
  --app-bg: #FFFFFF; --app-surface: #F7F9FB; --app-ink: #1A1D21;
  --app-muted: #5B6570; --app-border: #DDE3EA; --app-accent: #0F8B6D;
}}
:root[data-mf-scheme="dark"] {{
  --app-bg: #14181F; --app-surface: #1C222B; --app-ink: #E6E9EE;
  --app-muted: #98A3B3; --app-border: #2B3340; --app-accent: #34D399;
}}
:root[data-mf-scheme="mint"] {{
  --app-bg: #F6FBF9; --app-surface: #EAF5F0; --app-ink: #13251F;
  --app-muted: #46635A; --app-border: #CBE0D7; --app-accent: #0F8B6D;
}}
:root[data-mf-scheme="pine"] {{
  --app-bg: #0D1916; --app-surface: #132420; --app-ink: #E4F2EC;
  --app-muted: #8FAEA3; --app-border: #233E37; --app-accent: #34D399;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  background: var(--app-bg); color: var(--app-ink);
  font: 13px/1.45 var(--app-font);
}}
.mf-app {{
  max-width: 960px; margin: 0 auto; padding: 10px 12px 14px;
}}
.mf-app-bar {{
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 8px;
  padding-bottom: 8px; margin-bottom: 8px;
  border-bottom: 1px solid var(--app-border);
}}
.mf-app-brand {{
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 12px; font-weight: 600; color: var(--app-muted);
}}
.mf-app-dot {{
  width: 8px; height: 8px; border-radius: 50%; background: var(--app-accent);
  display: inline-block;
}}
.mf-app-badge {{
  font-size: 11px; font-weight: 600; padding: 1px 7px; border-radius: 999px;
  border: 1px solid var(--app-border); color: var(--app-muted);
}}
.mf-app-badge.ship {{ color: var(--app-good); border-color: var(--app-good); }}
.mf-app-badge.fix {{ color: var(--app-bad); border-color: var(--app-bad); }}
.mf-app-controls {{
  display: inline-flex; align-items: center; flex-wrap: wrap; gap: 6px;
}}
.mf-app-themes {{
  display: inline-flex; align-items: center; gap: 2px;
  padding: 2px 3px; border: 1px solid var(--app-border); border-radius: 999px;
  background: var(--app-surface);
}}
.mf-app-controls button {{
  all: unset; cursor: pointer; font-size: 11px; line-height: 1.4;
  padding: 2px 8px; border-radius: 999px; color: var(--app-muted);
  transition: background .12s, color .12s;
}}
.mf-app-controls button:hover, .mf-app-controls button:focus-visible {{
  color: var(--app-ink);
}}
.mf-app-themes button[aria-pressed="true"] {{
  background: var(--app-ink); color: var(--app-bg); font-weight: 600;
}}
.mf-app-btn {{
  border: 1px solid var(--app-border) !important;
  background: var(--app-surface) !important;
}}
.mf-app-stage {{
  min-height: 80px;
}}
.mf-app-stage .mf-ctrl {{
  display: none;
}}
.mf-app-empty {{
  padding: 28px 16px; text-align: center; color: var(--app-muted);
  border: 1px dashed var(--app-border); border-radius: 8px;
  background: var(--app-surface);
}}
.mf-app-status {{
  margin-top: 6px; min-height: 18px; font-size: 11.5px; color: var(--app-muted);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}}
.mf-app-facts {{
  margin-top: 8px; padding-top: 6px; border-top: 1px solid var(--app-border);
  font-size: 12px; color: var(--app-muted);
}}
.mf-app-facts summary {{
  cursor: pointer; font-weight: 600; color: var(--app-ink);
}}
.mf-app-facts ul {{
  margin: 4px 0 0; padding-left: 18px;
}}
.mf-app-img {{
  display: block; max-width: 100%; height: auto; border-radius: 6px;
}}
</style>
</head>
<body>
<div class="mf-app" id="mf-app-root" data-app-version="{app_version}">
  <div class="mf-app-bar">
    <div class="mf-app-brand">
      <span class="mf-app-dot" aria-hidden="true"></span>
      <span>mintfig</span>
      <span class="mf-app-badge" id="mf-app-badge" hidden></span>
    </div>
    <div class="mf-app-controls" role="group" aria-label="Viewer controls">
      <span class="mf-app-themes" role="group" aria-label="Theme">
        <button type="button" data-app-theme="auto" aria-pressed="true">Auto</button>
        <button type="button" data-app-theme="light" aria-pressed="false">Light</button>
        <button type="button" data-app-theme="dark" aria-pressed="false">Dark</button>
        <button type="button" data-app-theme="mint" aria-pressed="false">Mint</button>
        <button type="button" data-app-theme="pine" aria-pressed="false">Pine</button>
      </span>
      <button type="button" class="mf-app-btn" id="mf-app-copy-svg">Copy SVG</button>
    </div>
  </div>
  <div class="mf-app-stage" id="mf-app-stage">
    <div class="mf-app-empty">Waiting for a mintfig tool result (<code>mint_explain</code>, <code>mint_plot_file</code>, or <code>mint_card</code>)…</div>
  </div>
  <details class="mf-app-facts" id="mf-app-facts" hidden>
    <summary>Verified facts</summary>
    <ul id="mf-app-facts-list"></ul>
  </details>
  <div class="mf-app-status">
    <span id="mf-app-hint">Hover marks to inspect · Click to cite · Drag trend/relate panels to brush-to-prompt</span>
    <span id="mf-app-toast" role="status" aria-live="polite"></span>
  </div>
</div>
<script>
(function() {{
  var INITIAL = {init_json};
  var stage = document.getElementById("mf-app-stage");
  var badge = document.getElementById("mf-app-badge");
  var factsWrap = document.getElementById("mf-app-facts");
  var factsList = document.getElementById("mf-app-facts-list");
  var toast = document.getElementById("mf-app-toast");
  var copyBtn = document.getElementById("mf-app-copy-svg");
  var themeBtns = document.querySelectorAll("[data-app-theme]");
  var currentTheme = "auto";
  var hostCaps = {{}};
  var nextRpcId = 1;
  var pendingInitId = null;

  function showToast(msg) {{
    if (!toast) return;
    toast.textContent = msg;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(function() {{ toast.textContent = ""; }}, 3200);
  }}

  function postToHost(msg) {{
    if (window.parent && window.parent !== window) {{
      window.parent.postMessage(msg, "*");
    }}
  }}

  function sendNotification(method, params) {{
    postToHost({{ jsonrpc: "2.0", method: method, params: params || {{}} }});
  }}

  function sendRequest(method, params) {{
    var id = nextRpcId++;
    postToHost({{ jsonrpc: "2.0", id: id, method: method, params: params || {{}} }});
    return id;
  }}

  function applyHostContext(ctx) {{
    if (!ctx || typeof ctx !== "object") return;
    if (ctx.styles && ctx.styles.variables && typeof ctx.styles.variables === "object") {{
      var rootStyle = document.documentElement.style;
      var vars = ctx.styles.variables;
      for (var key in vars) {{
        if (Object.prototype.hasOwnProperty.call(vars, key) && typeof vars[key] === "string") {{
          rootStyle.setProperty(key, vars[key]);
        }}
      }}
    }}
    if (currentTheme === "auto" && (ctx.theme === "dark" || ctx.theme === "light")) {{
      applySchemeAttr(ctx.theme, false);
    }}
  }}

  function applySchemeAttr(name, updateButtons) {{
    var H = document.documentElement;
    var roots = stage.querySelectorAll(".mf-root");
    if (name === "auto") {{
      H.removeAttribute("data-mf-scheme");
      for (var i = 0; i < roots.length; i++) roots[i].removeAttribute("data-mf-scheme");
    }} else {{
      H.setAttribute("data-mf-scheme", name);
      for (var j = 0; j < roots.length; j++) roots[j].setAttribute("data-mf-scheme", name);
    }}
    if (updateButtons) {{
      currentTheme = name;
      for (var k = 0; k < themeBtns.length; k++) {{
        var match = themeBtns[k].getAttribute("data-app-theme") === name;
        themeBtns[k].setAttribute("aria-pressed", match ? "true" : "false");
      }}
      showToast("Theme: " + name);
    }}
  }}

  function visibleSvg() {{
    var svgs = stage.querySelectorAll("svg");
    for (var i = 0; i < svgs.length; i++) {{
      if (svgs[i].getClientRects().length) return svgs[i];
    }}
    return svgs[0] || null;
  }}

  function copyText(text, label) {{
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(text).then(
        function() {{ showToast(label); }},
        function() {{ showToast(label); }}
      );
    }} else {{
      showToast(label);
    }}
  }}

  function mountHtmlFragment(markup) {{
    stage.innerHTML = markup;
    // Execute embedded <script> tags so hover-to-cite & brush-to-prompt bind live.
    var scripts = stage.querySelectorAll("script");
    for (var i = 0; i < scripts.length; i++) {{
      var old = scripts[i];
      var fresh = document.createElement("script");
      fresh.textContent = old.textContent || "";
      old.parentNode.replaceChild(fresh, old);
    }}
    if (currentTheme !== "auto") {{
      applySchemeAttr(currentTheme, false);
    }}
  }}

  function renderPayload(payload) {{
    if (!payload || typeof payload !== "object") return;
    if (payload.takeaway) {{
      document.title = String(payload.takeaway);
    }}
    if (typeof payload.ship === "boolean") {{
      badge.hidden = false;
      badge.textContent = payload.ship ? "SHIP" : "FIX";
      badge.className = "mf-app-badge " + (payload.ship ? "ship" : "fix");
    }} else {{
      badge.hidden = true;
    }}
    if (typeof payload.html === "string" && payload.html.trim()) {{
      mountHtmlFragment(payload.html);
    }} else if (typeof payload.image_data === "string" && payload.image_data) {{
      stage.innerHTML = '<img class="mf-app-img" alt="mintfig figure" src="data:image/png;base64,' + payload.image_data + '">';
    }} else if (typeof payload.text === "string" && payload.text) {{
      var pre = document.createElement("pre");
      pre.textContent = payload.text;
      stage.innerHTML = "";
      stage.appendChild(pre);
    }}
    if (Array.isArray(payload.facts) && payload.facts.length) {{
      factsList.innerHTML = "";
      for (var i = 0; i < payload.facts.length; i++) {{
        var li = document.createElement("li");
        li.textContent = String(payload.facts[i]);
        factsList.appendChild(li);
      }}
      factsWrap.hidden = false;
    }} else {{
      factsWrap.hidden = true;
    }}
    reportSize();
  }}

  function reportSize() {{
    var h = Math.ceil(document.documentElement.scrollHeight || document.body.scrollHeight || 320);
    sendNotification("ui/notifications/size-changed", {{ height: Math.max(150, Math.min(800, h)) }});
  }}

  for (var t = 0; t < themeBtns.length; t++) {{
    themeBtns[t].addEventListener("click", function(ev) {{
      var name = ev.currentTarget.getAttribute("data-app-theme");
      if (name) applySchemeAttr(name, true);
    }});
  }}

  if (copyBtn) {{
    copyBtn.addEventListener("click", function() {{
      var svg = visibleSvg();
      if (!svg) {{
        showToast("No SVG available yet");
        return;
      }}
      var xml = new XMLSerializer().serializeToString(svg);
      copyText(xml, "Copied SVG");
    }});
  }}

  // Mirror inner figure citation/brush notes to the shell toast & host model context if available.
  stage.addEventListener("pointerup", function() {{
    setTimeout(function() {{
      var noteEl = stage.querySelector(".mf-note");
      if (noteEl && noteEl.textContent) {{
        var txt = noteEl.textContent.trim();
        showToast(txt);
        if (hostCaps.updateModelContext && txt.indexOf("copied prompt:") === 0) {{
          sendRequest("ui/update-model-context", {{
            content: [{{ type: "text", text: txt.replace(/^copied prompt:\\s*/, "") }}]
          }});
        }}
      }}
    }}, 30);
  }});

  // MCP Apps SEP-1865 JSON-RPC 2.0 PostMessage listener
  window.addEventListener("message", function(event) {{
    var msg = event.data;
    if (!msg || typeof msg !== "object" || msg.jsonrpc !== "2.0") return;

    // Response to our ui/initialize request
    if (msg.id !== undefined && msg.id === pendingInitId && msg.result) {{
      hostCaps = msg.result.hostCapabilities || {{}};
      applyHostContext(msg.result.hostContext);
      sendNotification("ui/notifications/initialized", {{}});
      reportSize();
      return;
    }}

    // Incoming host requests
    if (msg.method === "ping" && msg.id !== undefined) {{
      postToHost({{ jsonrpc: "2.0", id: msg.id, result: {{}} }});
      return;
    }}

    // Incoming host notifications
    if (msg.method === "ui/notifications/host-context-changed") {{
      applyHostContext(msg.params);
      return;
    }}
    if (msg.method === "ui/notifications/tool-input") {{
      var args = (msg.params && msg.params.arguments) || {{}};
      var label = args.takeaway || args.path || "figure";
      showToast("Rendering " + String(label) + "…");
      return;
    }}
    if (msg.method === "ui/notifications/tool-result") {{
      var res = msg.params || {{}};
      var sc = res.structuredContent || null;
      if (sc && typeof sc === "object") {{
        renderPayload(sc);
      }} else if (Array.isArray(res.content)) {{
        var fallback = {{}};
        for (var i = 0; i < res.content.length; i++) {{
          var item = res.content[i];
          if (item && item.type === "image" && item.data) fallback.image_data = item.data;
          if (item && item.type === "text" && item.text && !fallback.text) fallback.text = item.text;
        }}
        renderPayload(fallback);
      }}
    }}
  }});

  if (INITIAL) {{
    renderPayload(INITIAL);
  }}

  if (typeof ResizeObserver !== "undefined") {{
    new ResizeObserver(function() {{ reportSize(); }}).observe(document.body);
  }}

  // Initiate MCP Apps handshake with parent host frame
  pendingInitId = sendRequest("ui/initialize", {{
    protocolVersion: "2026-01-26",
    appInfo: {{ name: "mintfig", version: "{app_version}" }},
    appCapabilities: {{}}
  }});
}})();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# Tool Schemas
# --------------------------------------------------------------------------- #


#: Copies of the ``mintfig.bento`` options (a test keeps them equal): importing it loads Matplotlib,
#: which listing the tools does not need. ``draw`` is left out because it takes a Python function.
_BENTO_KINDS = ("stat", "text", "title", "chip", "bars", "columns", "line", "ring", "gauge", "waffle", "blocks")
_BENTO_STYLES = ("keynote", "sheet", "dashboard")
_BENTO_ASPECTS = ("landscape", "tall", "square", "portrait")


def _style_and_palette_enums() -> tuple[list[str], list[str]]:
    """Derive canonical style and palette enums dynamically from ``mintfig.themes``."""
    from .themes import EXPLAIN_PALETTES, THEMES

    return list(THEMES.keys()), list(EXPLAIN_PALETTES.keys())


_PANEL_KINDS: list[str] = [
    "compare",
    "trend",
    "change",
    "distribution",
    "histogram",
    "relate",
    "matrix",
    "table",
    "waterfall",
    "timeline",
    "flow",
    "forest",
    "share",
]


def _explain_panel_kinds() -> list[str]:
    """Built-in kinds plus every kind an installed ``mintfig.panels`` package registers."""
    from ._explain.layout import _load_panel_namespace, registered_kinds

    with contextlib.suppress(Exception):  # a broken plugin never hides the built-in kinds
        _load_panel_namespace()
    return [*_PANEL_KINDS, *(k for k in registered_kinds() if k not in _PANEL_KINDS)]


@contextlib.contextmanager
def _strict_claims_env(strict_claims: Any) -> Any:
    """``strict_claims`` for one tool call, via ``MINTFIG_STRICT_CLAIMS`` (it reaches the
    isolated subprocess mint_check runs scripts in); ``None`` leaves it as it is."""
    if strict_claims is None:
        yield
        return
    saved = os.environ.get("MINTFIG_STRICT_CLAIMS")
    os.environ["MINTFIG_STRICT_CLAIMS"] = "1" if strict_claims else "0"
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("MINTFIG_STRICT_CLAIMS", None)
        else:
            os.environ["MINTFIG_STRICT_CLAIMS"] = saved


def _tool_definitions() -> list[dict[str, Any]]:
    """Return the 7 MCP tool definitions with live-synced JSON Schemas."""
    style_names, palette_names = _style_and_palette_enums()
    style_desc = f"Visual theme (flagships first: {', '.join(style_names)})."
    palette_desc = f"Color palette override ({', '.join(palette_names)})."
    style_prop: dict[str, Any] = {
        "type": "string",
        "enum": style_names,
        "description": style_desc,
    }
    palette_prop: dict[str, Any] = {
        "type": "string",
        "enum": palette_names,
        "description": palette_desc,
    }

    tools: list[dict[str, Any]] = [
        {
            "name": "mint_explain",
            "title": "Explain Data with mintfig",
            "description": (
                "Render a message-first multi-panel mintfig figure from a JSON spec. "
                "Returns a 72-column 2x4 dot-matrix summary, verified facts + ship gate, "
                "a PNG image, and updates the interactive ui://mintfig/figure MCP App."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strict_claims": {
                        "type": "boolean",
                        "description": (
                            "Make a takeaway/claim number the data contradicts block ship "
                            "(default false: reported as a warning). Same as MINTFIG_STRICT_CLAIMS=1."
                        ),
                    },
                    "takeaway": {
                        "type": "string",
                        "description": "One-sentence conclusion stating the main finding and number.",
                    },
                    "panels": {
                        "type": "array",
                        "minItems": 1,
                        "description": (
                            "List of panel specs (each requires 'kind'). Per-kind fields: "
                            "compare={values, error?, error_label?, baseline?, reference?, show_delta?, sort?}; "
                            "trend={x, series, band?, band_label?, events?, x_label?, reference?}; "
                            "change={before, after, labels?}; "
                            "distribution={groups, mode?('dots'|'swarm'|'quantile'|'ecdf')}; "
                            "histogram={groups, bins?}; "
                            "relate={x, y, names?, groups?, x_label?, y_label?, fit?, frontier?}; "
                            "matrix={values, rows, cols, diverging?, normalize?, triangle?}; "
                            "table={rows, columns?, bars?, interval?, spark?}; "
                            "waterfall={steps, start?, total_label?}; "
                            "timeline={spans}; flow={stages}; "
                            "forest={data, error, error_label?, reference?, pooled?, n?}; "
                            "share={parts, kind?('bars'|'pie'|'donut')}."
                        ),
                        "items": {
                            "type": "object",
                            "required": ["kind"],
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "enum": _explain_panel_kinds(),
                                    "description": "Panel chart form (extension kinds are namespaced, e.g. 'matter.xrd').",
                                },
                                "title": {"type": "string", "description": "Optional panel title."},
                                "label": {"type": "string", "description": "Optional measured quantity label."},
                                "unit": {"type": "string", "description": "Optional short unit symbol (e.g. 'ms', '%')."},
                                "highlight": {
                                    "oneOf": [
                                        {"type": "string"},
                                        {"type": "array", "items": {"type": "string"}},
                                    ],
                                    "description": "Optional item or series name(s) to highlight.",
                                },
                                "baseline": {"type": "string", "description": "Optional baseline/control name."},
                            },
                            "additionalProperties": True,
                        },
                    },
                    "kicker": {"type": "string", "description": "Optional short uppercase kicker."},
                    "subtitle": {"type": "string", "description": "Optional subtitle with context/units."},
                    "source": {"type": "string", "description": "Optional data source footnote."},
                    "note": {"type": "string", "description": "Optional explanatory note."},
                    "style": dict(style_prop),
                    "palette": dict(palette_prop),
                    "accent": {"type": "string", "description": "Optional hex accent color override."},
                    "width": {
                        "oneOf": [{"type": "string"}, {"type": "number"}],
                        "description": "Width preset ('narrow', 'chat', 'slide') or width in mm.",
                    },
                    "layout": {
                        "description": "Optional 2D panel layout grid, e.g. [['a', 'b']] or [['a'], ['b']].",
                    },
                    "density": {
                        "type": "string",
                        "enum": ["regular", "compact"],
                        "description": "Layout density ('regular' default or 'compact').",
                    },
                    "color_names": {
                        "type": "boolean",
                        "description": "Color entity names in titles to match their series color.",
                    },
                    "strict": {
                        "type": "boolean",
                        "description": "When false, auto-adjust soft limits instead of rejecting.",
                        "default": True,
                    },
                    "out": {
                        "type": "string",
                        "description": _OUT_DESCRIPTION,
                    },
                },
                "required": ["takeaway", "panels"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_check",
            "title": "Audit Matplotlib Script or Notebook",
            "description": (
                "Run an existing Matplotlib .py script or .ipynb notebook and audit every figure it "
                "draws against its own data and visual legibility gates (text size, overlap, "
                "clipping, claim-number mismatch). This executes the file's code: it runs in a "
                "subprocess with a timeout and closed stdin, but with this server's user "
                "permissions, so it is not a sandbox. Only call it on files you would run yourself. "
                "Returns ship status, issues, fix_hint, extracted data facts, and rendered PNG preview(s)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strict_claims": {
                        "type": "boolean",
                        "description": (
                            "Make a takeaway/claim number the data contradicts block ship "
                            "(default false: reported as a warning). Same as MINTFIG_STRICT_CLAIMS=1."
                        ),
                    },
                    "path": {
                        "type": "string",
                        "description": "Path to a .py Matplotlib script or .ipynb Jupyter notebook.",
                    },
                    "claim": {
                        "type": "string",
                        "description": "Optional explicit claim/takeaway text to verify numbers against.",
                    },
                    "width": {
                        "oneOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target display width ('narrow', 'chat', 'slide', or CSS px).",
                        "default": "chat",
                    },
                    "python": {
                        "type": "string",
                        "description": (
                            "Optional path to the project's Python interpreter (e.g. "
                            "/path/to/project/.venv/bin/python). Use it when the script imports "
                            "packages (pandas, seaborn, ...) that are not installed where mintfig runs. "
                            "Must be a Python interpreter (python, python3.12, pypy3)."
                        ),
                    },
                },
                "required": ["path"],
            },
        },
        {
            "name": "mint_plot_file",
            "title": "Plot Data File Automatically",
            "description": (
                "Load a CSV, TSV, JSON, JSONL, hyperfine, pytest-benchmark, go/cargo bench, "
                "or JUnit XML file, auto-infer the best mintfig panel, and return a 72-column "
                "dot-matrix summary, verified facts, PNG image, and interactive MCP App UI."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strict_claims": {
                        "type": "boolean",
                        "description": (
                            "Make a takeaway/claim number the data contradicts block ship "
                            "(default false: reported as a warning). Same as MINTFIG_STRICT_CLAIMS=1."
                        ),
                    },
                    "path": {
                        "type": "string",
                        "description": "Path to CSV, TSV, JSON, JSONL, hyperfine, pytest, or JUnit XML file.",
                    },
                    "takeaway": {
                        "type": "string",
                        "description": "Optional one-sentence takeaway (auto-derived from top fact if omitted).",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["auto", *_PANEL_KINDS],
                        "description": "Panel kind ('auto' or an explicit form; forest auto-detects lo/hi, ci_lo/ci_hi, or error columns).",
                        "default": "auto",
                    },
                    "style": dict(style_prop),
                    "palette": dict(palette_prop),
                    "out": {
                        "type": "string",
                        "description": _OUT_DESCRIPTION,
                    },
                },
                "required": ["path"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_card",
            "title": "Render KPI Summary Card",
            "description": (
                "Render a compact PR or release KPI summary card (metrics tiles with deltas and "
                "sparklines + optional evidence panel). Returns a 72-col terminal KPI card, PNG "
                "image, verified facts, and interactive MCP App UI."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strict_claims": {
                        "type": "boolean",
                        "description": (
                            "Make a takeaway/claim number the data contradicts block ship "
                            "(default false: reported as a warning). Same as MINTFIG_STRICT_CLAIMS=1."
                        ),
                    },
                    "takeaway": {
                        "type": "string",
                        "description": "Headline takeaway summarizing the PR/release impact.",
                    },
                    "metrics": {
                        "type": "array",
                        "minItems": 1,
                        "description": "List of KPI metric objects: {label, value, delta?, good?, spark?, note?}.",
                        "items": {"type": "object"},
                    },
                    "panel": {
                        "type": "object",
                        "description": "Optional mintfig panel spec below the KPI strip.",
                    },
                    "subtitle": {"type": "string", "description": "Optional context subtitle."},
                    "source": {"type": "string", "description": "Optional source footnote."},
                    "style": dict(style_prop),
                    "palette": dict(palette_prop),
                    "accent": {"type": "string", "description": "Optional hex accent color."},
                    "width": {
                        "oneOf": [{"type": "string"}, {"type": "number"}],
                        "description": "Optional width preset ('narrow', 'chat', 'slide') or mm float.",
                    },
                    "out": {
                        "type": "string",
                        "description": _OUT_DESCRIPTION,
                    },
                },
                "required": ["takeaway", "metrics"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_poster",
            "title": "Render Swiss Editorial Poster Card",
            "description": (
                "Render a minimalist Swiss editorial poster card (square 1:1, portrait 4:5, or "
                "landscape 16:9) framing 1–4 mintfig panels with an uppercase monospace kicker, "
                "bold headline, subtitle, optional 01/02/03 numbered takeaway columns, and a "
                "dual-corner footer. Returns a terminal summary, PNG image, facts, and interactive MCP App UI."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "takeaway": {
                        "type": "string",
                        "description": "Bold headline sentence at the top of the poster.",
                    },
                    "panels": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 4,
                        "description": "1–4 mintfig panel spec objects rendered in the centered hero zone.",
                        "items": {"type": "object"},
                    },
                    "kicker": {
                        "type": "string",
                        "description": "Optional uppercase monospace eyebrow label (e.g. 'TIP / SOLVED ALPHA').",
                    },
                    "subtitle": {
                        "type": "string",
                        "description": "Optional editorial context deck under the headline.",
                    },
                    "points": {
                        "oneOf": [
                            {"type": "string", "enum": ["auto"]},
                            {"type": "array", "maxItems": 4},
                        ],
                        "description": (
                            "Optional bottom 01/02/03 numbered takeaway columns: 'auto' (derived from "
                            "computed panel facts) or a list of {title, body, index?} objects."
                        ),
                    },
                    "author": {"type": "string", "description": "Left footer author / handle / source."},
                    "tagline": {"type": "string", "description": "Right footer tagline / series note."},
                    "aspect": {
                        "type": "string",
                        "enum": ["square", "portrait", "landscape", "1:1", "4:5", "16:9"],
                        "description": "Canvas aspect ratio (default 'square' 1:1).",
                    },
                    "layout": {"description": "Optional 2D panel layout grid (e.g. [['a', 'b']])."},
                    "style": dict(style_prop),
                    "palette": dict(palette_prop),
                    "accent": {"type": "string", "description": "Optional hex accent color (e.g. '#2666EF')."},
                    "colors": {"type": "object", "description": "Optional entity-to-color-slot pins."},
                    "color_names": {
                        "type": "boolean",
                        "description": "Highlight named entities in the headline (default false).",
                    },
                    "out": {
                        "type": "string",
                        "description": _OUT_DESCRIPTION,
                    },
                },
                "required": ["takeaway", "panels"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_bento",
            "title": "Render Keynote-Style Board",
            "description": (
                "Render a keynote-style board of rounded tiles, one fact or one small chart in each, for a "
                "launch, a talk or a results page with about six to twelve good numbers (use mint_explain when "
                "one message matters). Tiles pack themselves on a 12-column grid and text is sized to its tile. "
                "Returns a PNG image, computed facts, a ship verdict, and interactive MCP App UI."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tiles": {
                        "type": "array",
                        "minItems": 1,
                        "description": (
                            "Tiles in reading order. Fields by kind: stat {value, label, above, accent}; "
                            "title, text, chip {text, label}; bars {values: {name: v} or {name: [v, comparison]} "
                            "with names: [two labels]}; columns {values: {name: v}}; line {x: [labels], series: "
                            "{name: [v]}, one or two}; ring {values: {name: share 0-1}}; gauge {value, max, "
                            "reference with reference_label, unit}; waffle {value, total}; blocks {values, unit, "
                            "per}. Chart tiles also take title and note; most take fmt, a Python format such as "
                            "',.1f'. Fill the grid: 12 columns per row."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": list(_BENTO_KINDS), "description": "Default stat."},
                                "size": {
                                    "type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 2, "maxItems": 2,
                                    "description": "[columns, rows] of the grid this tile takes, e.g. [4, 3].",
                                },
                                "at": {
                                    "type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2,
                                    "description": "Optional [column, row] that pins the tile in place.",
                                },
                            },
                        },
                    },
                    "style": {
                        "type": "string",
                        "enum": list(_BENTO_STYLES),
                        "description": "keynote (black, glowing title; default), sheet (light gray, one gradient) or dashboard (white cards).",
                    },
                    "cols": {"type": "integer", "minimum": 1, "maximum": 24, "description": "Grid columns (default 12)."},
                    "aspect": {
                        "type": "string",
                        "enum": list(_BENTO_ASPECTS),
                        "description": "landscape 16:9 (default), tall (about 4:3), square, or portrait 4:5.",
                    },
                    "accent": {
                        "type": "array", "items": {"type": "string"}, "minItems": 2,
                        "description": "Optional gradient of two or more hex colors that replaces the style's own.",
                    },
                    "source": {"type": "string", "description": "Where the numbers come from, printed under the tiles."},
                    "out": {"type": "string", "description": _OUT_DESCRIPTION},
                },
                "required": ["tiles"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_edit",
            "title": "Edit Existing mintfig Figure",
            "description": (
                "Surgically edit a saved mintfig PNG (via its embedded spec), JSON spec file, "
                "or inline spec dict (change takeaway, style, palette, highlight, baseline, "
                "drop/keep items, etc.) and return the updated dot-matrix summary, PNG, and MCP App."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strict_claims": {
                        "type": "boolean",
                        "description": (
                            "Make a takeaway/claim number the data contradicts block ship "
                            "(default false: reported as a warning). Same as MINTFIG_STRICT_CLAIMS=1."
                        ),
                    },
                    "figure": {
                        "oneOf": [{"type": "string"}, {"type": "object"}],
                        "description": "Path to a saved mintfig PNG or JSON spec file, or an inline spec dict.",
                    },
                    "takeaway": {"type": "string", "description": "Updated takeaway headline."},
                    "subtitle": {"type": ["string", "null"], "description": "Updated subtitle (null to clear)."},
                    "source": {"type": ["string", "null"], "description": "Updated source line (null to clear)."},
                    "note": {"type": ["string", "null"], "description": "Updated note (null to clear)."},
                    "style": dict(style_prop),
                    "palette": dict(palette_prop),
                    "accent": {"type": ["string", "null"], "description": "Hex accent color override (null to clear)."},
                    "width": {
                        "oneOf": [{"type": "string"}, {"type": "number"}],
                        "description": "Width preset ('narrow', 'chat', 'slide') or mm float.",
                    },
                    "layout": {"description": "Updated 2D panel layout grid."},
                    "density": {
                        "type": "string",
                        "enum": ["regular", "compact"],
                        "description": "Layout density ('regular' or 'compact').",
                    },
                    "color_names": {"type": "boolean", "description": "Color entity names in titles."},
                    "panel": {
                        "oneOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target panel key ('a', 'b', ...) or 0-based index (default: 'a').",
                        "default": "a",
                    },
                    "title": {"type": ["string", "null"], "description": "Updated panel title."},
                    "label": {"type": ["string", "null"], "description": "Updated panel quantity label."},
                    "unit": {"type": ["string", "null"], "description": "Updated panel unit symbol."},
                    "highlight": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "null"},
                        ],
                        "description": "Updated highlight item/series name(s) (null to clear).",
                    },
                    "baseline": {"type": ["string", "null"], "description": "Updated baseline name (null to clear)."},
                    "sort": {
                        "oneOf": [{"type": "boolean"}, {"type": "string"}, {"type": "null"}],
                        "description": "Updated sort order (true, false, 'asc', 'desc', or column).",
                    },
                    "reference": {"description": "Updated reference value or [value, label]."},
                    "show_delta": {
                        "oneOf": [{"type": "boolean"}, {"type": "string"}],
                        "description": "Toggle inline baseline delta ('auto', true, or false).",
                    },
                    "drop": {
                        "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                        "description": "Item or series name(s) to remove from the target panel.",
                    },
                    "keep": {
                        "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                        "description": "Keep only these item or series name(s) in the target panel.",
                    },
                    "drop_panel": {
                        "oneOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Optional panel key or index to remove from a multi-panel figure.",
                    },
                    "strict": {
                        "type": "boolean",
                        "description": "When false, auto-adjust soft limits instead of rejecting.",
                        "default": True,
                    },
                    "out": {
                        "type": "string",
                        "description": _OUT_DESCRIPTION,
                    },
                    "write_spec": {
                        "type": "boolean",
                        "description": "When saving --out, also write companion <out>.json spec.",
                        "default": False,
                    },
                },
                "required": ["figure"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_diff",
            "title": "Diff Two Benchmark or Eval Runs",
            "description": (
                "Compare base vs head benchmark/evaluation runs (hyperfine, pytest-benchmark, "
                "go/cargo bench, k6, esbuild, CSV/TSV/JSON/JSONL, or inline mappings/rows) with "
                "interval-overlap noise gating. Returns a dot-matrix figure, PNG, regression summary, "
                "Markdown table, and interactive MCP App UI."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "base": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "object"}},
                            {"type": "object"},
                        ],
                        "description": "Base run file path, list of row dicts, or {name: value} mapping.",
                    },
                    "head": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "object"}},
                            {"type": "object"},
                        ],
                        "description": "Head run file path, list of row dicts, or {name: value} mapping.",
                    },
                    "metric": {"type": "string", "description": "Optional explicit metric column name."},
                    "name": {"type": "string", "description": "Optional explicit item name column."},
                    "higher_is_better": {
                        "type": "boolean",
                        "description": "Override metric direction (true = higher is better, false = lower is better).",
                    },
                    "takeaway": {"type": "string", "description": "Optional override takeaway headline."},
                    "source": {"type": "string", "description": "Optional source footnote."},
                    "style": dict(style_prop),
                    "width": {
                        "oneOf": [{"type": "string"}, {"type": "number"}],
                        "description": "Width preset ('narrow', 'chat', 'slide') or width in mm.",
                        "default": "chat",
                    },
                    "fail_on_regression": {
                        "type": "number",
                        "description": "Optional regression threshold percentage to flag regression_exceeded.",
                    },
                    "out": {
                        "type": "string",
                        "description": _OUT_DESCRIPTION,
                    },
                },
                "required": ["base", "head"],
            },
            "_meta": dict(_UI_META),
        },
        {
            "name": "mint_chip",
            "title": "Render Inline mintchip Graphic or Table",
            "description": (
                "Render an inline word-sized mintchip graphic (spark, bar, ci, dist, delta, "
                "gauge, strip, share, ratio, timeline, rank, waterfall, funnel, num, bullet, "
                "heat, hist, status) or a shared-scale table (kind='table') when mintchip is installed."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "description": "mintchip kind name (e.g. 'spark', 'bar', 'ci', 'delta', 'table').",
                    },
                    "args": {
                        "type": "array",
                        "description": "Optional positional arguments passed to mintchip.<kind>(*args, **kwargs).",
                        "default": [],
                    },
                    "kwargs": {
                        "type": "object",
                        "description": "Optional keyword arguments passed to mintchip.<kind>(*args, **kwargs).",
                        "default": {},
                    },
                    "matrix": {
                        "type": "boolean",
                        "description": "Render high-resolution 2x4 Unicode dot-matrix glyphs for text/markdown output.",
                        "default": False,
                    },
                    "theme": {
                        "type": "string",
                        "enum": ["auto", "light", "dark", "mono", "mint", "mint_dark"],
                        "description": "Theme for terminal, SVG, and HTML rendering ('auto', 'light', 'dark', 'mono', 'mint', 'mint_dark').",
                        "default": "auto",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "markdown", "svg", "html", "all"],
                        "description": "Output format (text, markdown, svg, html, or all).",
                        "default": "text",
                    },
                },
                "required": ["kind"],
            },
        },
        {
            "name": "mint_config",
            "title": "Read or Update mint User/Project Preferences",
            "description": (
                "Inspect, validate, or safely update persistent mint preferences (TOML config at "
                "~/.config/mint/config.toml or project mint.toml) for favorite figure styles, "
                "palettes, journal defaults, molecule/crystal render styles, and animations. "
                "Strictly allowlist-validated against tampering and prompt injection."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "unset", "validate", "schema", "set_favorite", "apply_favorite", "delete_favorite"],
                        "description": "Config operation to perform (default: 'get').",
                        "default": "get",
                    },
                    "key": {
                        "type": "string",
                        "description": "Dotted preference key for get/set/unset (e.g. 'defaults.style', 'matter.render_style', 'matter.molecule_style').",
                    },
                    "value": {
                        "description": "New preference value for action='set'.",
                    },
                    "favorite": {
                        "type": "string",
                        "description": "Favorite preset slug for set_favorite / apply_favorite / delete_favorite.",
                    },
                    "settings": {
                        "type": "object",
                        "description": "Settings mapping for action='set_favorite' (e.g. {'style': 'ink_paper', 'render_style': 'ink', 'molecule_style': 'ink'}).",
                    },
                    "activate": {
                        "type": "boolean",
                        "description": "For set_favorite: also set defaults.favorite to this preset.",
                        "default": False,
                    },
                    "scope": {
                        "type": "string",
                        "enum": ["user", "project"],
                        "description": "Target config scope for writes ('user' = ~/.config/mint/config.toml, 'project' = ./mint.toml).",
                        "default": "user",
                    },
                },
            },
        },
        {
            "name": "mint_memory",
            "title": "Recall Recently Rendered mint Figures and Configs",
            "description": (
                "Recall the most recently rendered mintfig/mintmatter figures, cards, and animations, "
                "including their styling configurations (theme, palette, journal, render_style, draw_style, "
                "panel kinds, ship status) and the exact file path and working directory where each was rendered."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["recent", "last", "get", "search", "clear"],
                        "description": "Memory operation (default: 'recent').",
                        "default": "recent",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Maximum number of recent entries to return (default: 10).",
                        "default": 10,
                    },
                    "entry_id": {
                        "type": "string",
                        "description": "Figure ID, prefix, 'last', or negative offset ('-1', '-2') for action='get'.",
                    },
                    "kind": {
                        "type": "string",
                        "description": "Optional filter by kind ('explain', 'matter', 'card', 'animation').",
                    },
                    "style": {
                        "type": "string",
                        "description": "Optional filter by theme or render_style (e.g. 'starlight', 'ink_paper', 'ink').",
                    },
                    "query": {
                        "type": "string",
                        "description": "Substring search across takeaway, output path, panel kinds, and config.",
                    },
                    "existing_only": {
                        "type": "boolean",
                        "description": "If true, return only entries whose rendered output file still exists on disk.",
                        "default": False,
                    },
                },
            },
        },
    ]
    # Unknown top-level arguments are rejected (see MCPServer._check_arguments), not ignored.
    for tool in tools:
        tool["inputSchema"]["additionalProperties"] = False
        tool["annotations"] = {"title": tool["title"], **_TOOL_ANNOTATIONS[tool["name"]]}
    return tools


_OUT_DESCRIPTION = (
    "Optional output file path (.png, .svg, .pdf, .html) to save on disk. Must be a figure or "
    "document file; an existing file is overwritten only if it has the same suffix."
)
# MCP tool annotations. Tools with `out` may overwrite an existing file of the same type
# (destructive); mint_check executes the target's code, which can do anything the server
# user can, including reaching the network (open world).
_WRITES_OUT = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False}
_TOOL_ANNOTATIONS: dict[str, dict[str, bool]] = {
    "mint_explain": _WRITES_OUT,
    "mint_check": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
    "mint_plot_file": _WRITES_OUT,
    "mint_card": _WRITES_OUT,
    "mint_poster": _WRITES_OUT,
    "mint_bento": _WRITES_OUT,
    "mint_edit": _WRITES_OUT,
    "mint_diff": _WRITES_OUT,
    "mint_chip": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    "mint_config": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    "mint_memory": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
}


def _unknown_argument_error(tool: str, unknown: Sequence[str], valid: Sequence[str]) -> ToolInputError:
    """Name the unknown argument(s), a did-you-mean, and the valid list (Python API style)."""
    import difflib

    hints: list[str] = []
    for name in unknown:
        close = difflib.get_close_matches(name, list(valid), n=1, cutoff=0.6)
        hints.append(f"Did you mean {close[0]!r}?" if close else f"{tool} has no {name!r} argument.")
    names = ", ".join(repr(n) for n in unknown)
    plural = "arguments" if len(unknown) > 1 else "argument"
    return ToolInputError(
        f"{tool} got unexpected {plural} {names}.",
        fix_hint=f"{' '.join(hints)} Valid arguments of {tool}: {', '.join(valid)}.",
        rule="unknown_argument",
    )


# --------------------------------------------------------------------------- #
# Extension tools (entry-point group ``mintfig.mcp``)
# --------------------------------------------------------------------------- #

#: Entry-point group through which an installed package adds MCP tools. Each entry point
#: names a zero-argument callable (``mypkg.mcp:register``) that calls :func:`register_tool`.
MCP_ENTRY_POINT_GROUP: str = "mintfig.mcp"
#: Set to ``0`` (or ``false``/``no``/``off``) to serve the built-in tools only.
_PLUGINS_ENV = "MINTFIG_MCP_PLUGINS"
_BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(_TOOL_ANNOTATIONS)
_TOOL_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
# An extension tool that does not declare its behaviour is assumed to write files and
# reach outside the server (the cautious reading for a host deciding whether to ask).
_EXTENSION_ANNOTATION_DEFAULTS: dict[str, bool] = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": False,
    "openWorldHint": True,
}
ToolHandler = Callable[[Mapping[str, Any]], Mapping[str, Any]]
_EXTENSION_TOOLS: dict[str, tuple[dict[str, Any], ToolHandler]] = {}
_LOADED_TOOL_PLUGINS: set[str] = set()
#: Entry points that failed to load or register, by name: ``"TypeError: ..."``.
TOOL_PLUGIN_ERRORS: dict[str, str] = {}


def register_tool(definition: Mapping[str, Any], handler: ToolHandler, *, replace: bool = False) -> None:
    """Add an MCP tool to every :class:`MCPServer` built afterwards.

    ``definition`` is an MCP tool definition: ``name`` (letters, digits, ``_``, ``-``; not a
    built-in tool's name), ``description`` and ``inputSchema`` (a JSON Schema object), with
    optional ``title``, ``annotations`` and ``_meta``. Undeclared annotations default to the
    cautious reading (not read-only, destructive, open world), and unknown top-level
    arguments are rejected before ``handler`` runs, as for the built-in tools.

    ``handler(arguments)`` returns an MCP tool result (``{"content": [...],
    "structuredContent": {...}}``); :func:`explanation_result` builds one from a
    ``mintfig.Explanation``. A result whose ``structuredContent`` holds ``html`` and ``text``
    (as that helper's does) also becomes the figure shown by ``ui://mintfig/figure``. An
    exception raised by ``handler`` becomes an ``isError`` result carrying its message and
    any ``fix_hint`` and ``rule`` attributes. Raises ``ValueError`` for a malformed
    definition or a taken name (unless ``replace=True``), ``TypeError`` for a non-dict
    definition or a handler that is not callable.
    """
    if not isinstance(definition, Mapping):
        raise TypeError(f"register_tool() needs a tool definition dict, got {type(definition).__name__}.")
    name = definition.get("name")
    if not isinstance(name, str) or not _TOOL_NAME_RE.match(name):
        raise ValueError(f"Tool name {name!r} must start with a letter and use only letters, digits, '_' or '-' (max 64).")
    if name in _BUILTIN_TOOL_NAMES:
        raise ValueError(f"{name!r} is a built-in mintfig tool; pick another name.")
    if name in _EXTENSION_TOOLS and not replace:
        raise ValueError(f"MCP tool {name!r} is already registered; pass replace=True to swap it.")
    description = definition.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"Tool {name!r} needs a non-empty 'description'.")
    schema = definition.get("inputSchema")
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        raise ValueError(f"Tool {name!r} needs an 'inputSchema' JSON Schema with type 'object'.")
    if not callable(handler):
        raise TypeError(f"Tool {name!r} needs a callable handler(arguments) -> result.")
    tool = json.loads(json.dumps(dict(definition)))  # a private, JSON-clean copy
    tool.setdefault("title", name)
    tool["inputSchema"].setdefault("properties", {})
    tool["inputSchema"].setdefault("additionalProperties", False)
    annotations = {**_EXTENSION_ANNOTATION_DEFAULTS, **dict(tool.get("annotations") or {})}
    annotations.setdefault("title", tool["title"])
    tool["annotations"] = annotations
    _EXTENSION_TOOLS[name] = (tool, handler)


def _plugins_enabled(plugins: bool | None) -> bool:
    if plugins is not None:
        return bool(plugins)
    return os.environ.get(_PLUGINS_ENV, "").strip().lower() not in {"0", "false", "no", "off"}


def _tool_entry_points() -> list[Any]:
    from importlib.metadata import entry_points

    return list(entry_points(group=MCP_ENTRY_POINT_GROUP))


def _load_tool_plugins() -> None:
    """Run each ``mintfig.mcp`` entry point's register hook once per process.

    A plugin that fails to import or register is skipped whole (tools it registered before
    failing are removed), reported on stderr and in :data:`TOOL_PLUGIN_ERRORS`; the server
    and the other plugins carry on.
    """
    try:
        eps = _tool_entry_points()
    except Exception as exc:  # noqa: BLE001 - broken package metadata never stops the server
        TOOL_PLUGIN_ERRORS["<entry points>"] = f"{type(exc).__name__}: {exc}"
        return
    for ep in eps:
        if ep.name in _LOADED_TOOL_PLUGINS:
            continue
        _LOADED_TOOL_PLUGINS.add(ep.name)
        before = dict(_EXTENSION_TOOLS)
        try:
            hook = ep.load()
            if not callable(hook):
                raise TypeError(f"{ep.value} is not callable")
            with contextlib.redirect_stdout(sys.stderr):  # stdout is the JSON-RPC channel
                hook()
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - one broken plugin never ends the server
            _EXTENSION_TOOLS.clear()
            _EXTENSION_TOOLS.update(before)
            TOOL_PLUGIN_ERRORS[ep.name] = f"{type(exc).__name__}: {exc}"
            print(f"mintfig mcp: skipped the {MCP_ENTRY_POINT_GROUP} plugin {ep.name!r} ({ep.value}): {exc}", file=sys.stderr)


def explanation_result(
    exp: Any,
    *,
    tool_name: str,
    extra_structured: Mapping[str, Any] | None = None,
    summary: Mapping[str, Any] | None = None,
    png_b64: str | None = None,
) -> dict[str, Any]:
    """The MCP result for an Explanation: text summary, PNG image, structured content.

    The text is the 72-column rendering plus a JSON block (``summary`` when given, else the
    takeaway, ship, facts, issues and ``extra_structured``). ``extra_structured`` is merged
    into (and may override) ``structuredContent``; ``png_b64`` replaces the default PNG.
    """
    from .interactive import render_html_fragment

    braille_text = exp.to_terminal(width=72, color=False)
    facts = [fact for panel in exp.panels.values() for fact in panel.facts]
    if png_b64 is None:
        png_b64 = _themed_png_b64(exp)
    html_fragment = render_html_fragment(exp, interactive=True, responsive=False)

    if summary is not None:
        meta_block: dict[str, Any] = dict(summary)
    else:
        meta_block = {
            "takeaway": exp.takeaway,
            "ship": bool(exp.ship),
            "facts": facts,
            "issues": list(exp.issues),
        }
        if extra_structured:
            for k, v in extra_structured.items():
                if k not in meta_block:
                    meta_block[k] = v

    text_content = (
        f"{braille_text}\n\n"
        f"```json\n{json.dumps(meta_block, indent=2, ensure_ascii=False, default=str)}\n```"
    )
    structured: dict[str, Any] = {
        "tool": tool_name,
        "takeaway": exp.takeaway,
        "ship": bool(exp.ship),
        "facts": facts,
        "issues": list(exp.issues),
        "html": html_fragment,
        "text": braille_text,
    }
    if extra_structured:
        structured.update(extra_structured)
    return {
        "isError": False,
        "content": [
            {"type": "text", "text": text_content},
            {"type": "image", "data": png_b64, "mimeType": "image/png"},
        ],
        "structuredContent": structured,
        "_meta": dict(_UI_META),
    }


def _viewer_figure(result: Mapping[str, Any], tool_name: str) -> dict[str, Any] | None:
    """The ``ui://mintfig/figure`` payload of a tool result, if it carries a figure."""
    sc = result.get("structuredContent")
    if not isinstance(sc, Mapping) or not isinstance(sc.get("html"), str):
        return None
    facts = sc.get("facts") or []
    if isinstance(facts, Mapping):  # facts per panel: flatten to sentences for the viewer
        facts = [
            str(f.get("sentence", "")) if isinstance(f, Mapping) else str(f)
            for group in facts.values()
            for f in (group or [])
        ]
    return {
        "tool": sc.get("tool", tool_name),
        "takeaway": sc.get("takeaway"),
        "ship": bool(sc.get("ship")),
        "facts": list(facts),
        "issues": list(sc.get("issues") or []),
        "html": sc["html"],
        "text": str(sc.get("text", "")),
    }


# --------------------------------------------------------------------------- #
# JSON-RPC 2.0 MCP Server
# --------------------------------------------------------------------------- #


class MCPServer:
    """Stateful, zero-dependency JSON-RPC 2.0 MCP server for mintfig.

    Serves the built-in tools plus any added through :func:`register_tool`, including those
    of installed ``mintfig.mcp`` entry points (loaded once per process). ``plugins=False``
    (or ``MINTFIG_MCP_PLUGINS=0``) serves the built-in tools only.
    """

    def __init__(self, *, plugins: bool | None = None) -> None:
        self._initialized: bool = False
        self._last_figure: dict[str, Any] | None = None
        self._tools: list[dict[str, Any]] = _tool_definitions()
        self._extension_handlers: dict[str, ToolHandler] = {}
        if _plugins_enabled(plugins):
            _load_tool_plugins()
            for ext_name, (definition, handler) in _EXTENSION_TOOLS.items():
                self._tools.append(json.loads(json.dumps(definition)))
                self._extension_handlers[ext_name] = handler
        self._tool_names: frozenset[str] = frozenset(t["name"] for t in self._tools)

    @property
    def last_figure(self) -> dict[str, Any] | None:
        """Return the latest rendered figure payload cached for ``ui://mintfig/figure``."""
        return self._last_figure

    def render_app_html(self) -> str:
        """Return the current ``ui://mintfig/figure`` MCP App HTML document."""
        return _build_mcp_app_html(self._last_figure)

    # -- JSON-RPC 2.0 dispatch ------------------------------------------------

    def handle_message(self, raw: Mapping[str, Any]) -> dict[str, Any] | None:
        """Dispatch a single decoded JSON-RPC 2.0 request/notification.

        Returns a JSON-RPC 2.0 response dict, or ``None`` for notifications.
        """
        if not isinstance(raw, Mapping) or raw.get("jsonrpc") != "2.0":
            return self._error(raw.get("id") if isinstance(raw, Mapping) else None, -32600, "Invalid Request: expected jsonrpc '2.0'.")

        method = raw.get("method")
        msg_id = raw.get("id")
        is_notification = "id" not in raw
        params = raw.get("params")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            if is_notification:
                return None
            return self._error(msg_id, -32602, "Invalid params: expected JSON object.")

        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return self._error(msg_id, -32600, "Invalid Request: missing method string.")

        # Notifications produce no JSON-RPC response.
        if method == "notifications/initialized":
            self._initialized = True
            return None
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            result = self._handle_initialize(params)
            return self._result(msg_id, result)
        if method == "ping":
            return self._result(msg_id, {})
        if method == "tools/list":
            return self._result(msg_id, {"tools": self._tools})
        if method == "tools/call":
            return self._handle_tools_call(msg_id, params)
        if method == "resources/list":
            return self._result(msg_id, self._handle_resources_list())
        if method == "resources/read":
            return self._handle_resources_read(msg_id, params)

        if is_notification:
            return None
        return self._error(msg_id, -32601, f"Method not found: {method}")

    def handle_line(self, line: str) -> str | None:
        """Parse one JSON-RPC line and return a serialized JSON response line or ``None``."""
        stripped = line.strip()
        if not stripped:
            return None
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return json.dumps(self._error(None, -32700, f"Parse error: {exc}"), ensure_ascii=False)
        if not isinstance(payload, Mapping):
            return json.dumps(
                self._error(None, -32600, "Invalid Request: top-level JSON must be an object."),
                ensure_ascii=False,
            )
        response = self.handle_message(payload)
        if response is None:
            return None
        return json.dumps(response, ensure_ascii=False, default=str)

    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        """Run the newline-delimited JSON-RPC 2.0 stdio loop until EOF."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for line in in_stream:
            reply = self.handle_line(line)
            if reply is not None:
                out_stream.write(reply + "\n")
                out_stream.flush()
        return 0

    @staticmethod
    def _result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": msg_id, "error": err}

    # -- Protocol handlers ----------------------------------------------------

    def _handle_initialize(self, params: Mapping[str, Any]) -> dict[str, Any]:
        req_ver = params.get("protocolVersion")
        if isinstance(req_ver, str) and (
            req_ver in SUPPORTED_PROTOCOL_VERSIONS or _PROTOCOL_DATE_RE.match(req_ver)
        ):
            protocol_version = req_ver
        else:
            protocol_version = DEFAULT_PROTOCOL_VERSION
        return {
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "extensions": {
                    "io.modelcontextprotocol/ui": {
                        "mimeTypes": [APP_MIME_TYPE],
                    }
                },
            },
            "serverInfo": {
                "name": "mintfig",
                "version": __version__,
            },
            "instructions": _SERVER_INSTRUCTIONS,
        }

    def _handle_resources_list(self) -> dict[str, Any]:
        return {
            "resources": [
                {
                    "uri": APP_RESOURCE_URI,
                    "name": "mintfig Interactive Figure",
                    "title": "mintfig Interactive Figure Viewer",
                    "description": (
                        "Self-contained interactive MCP App viewer for mintfig figures "
                        "(Auto/Light/Dark/Mint/Pine theme switcher, Copy SVG, hover-to-cite, "
                        "and brush-to-prompt)."
                    ),
                    "mimeType": APP_MIME_TYPE,
                    "_meta": {"ui": {"prefersBorder": False}},
                }
            ]
        }

    def _handle_resources_read(self, msg_id: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if uri != APP_RESOURCE_URI:
            return self._error(
                msg_id,
                -32002,
                f"Resource not found: {uri!r}. Available: {APP_RESOURCE_URI!r}.",
            )
        return self._result(
            msg_id,
            {
                "contents": [
                    {
                        "uri": APP_RESOURCE_URI,
                        "mimeType": APP_MIME_TYPE,
                        "text": self.render_app_html(),
                        "_meta": {"ui": {"prefersBorder": False}},
                    }
                ]
            },
        )

    def _handle_tools_call(self, msg_id: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(name, str) or name not in self._tool_names:
            return self._error(
                msg_id,
                -32602,
                f"Unknown tool {name!r}. Available tools: {', '.join(sorted(self._tool_names))}.",
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return self._error(msg_id, -32602, "Tool 'arguments' must be a JSON object.")

        dispatch = {
            "mint_explain": self._tool_mint_explain,
            "mint_check": self._tool_mint_check,
            "mint_plot_file": self._tool_mint_plot_file,
            "mint_card": self._tool_mint_card,
            "mint_poster": self._tool_mint_poster,
            "mint_bento": self._tool_mint_bento,
            "mint_edit": self._tool_mint_edit,
            "mint_diff": self._tool_mint_diff,
            "mint_chip": self._tool_mint_chip,
            "mint_config": self._tool_mint_config,
            "mint_memory": self._tool_mint_memory,
        }
        handler = dispatch.get(name) or self._extension_handlers[name]
        # Isolate stdout so no Matplotlib print corrupts JSON-RPC framing (user scripts run
        # in their own subprocess; see _tool_mint_check).
        capture_buf = io.StringIO()
        try:
            self._check_arguments(name, arguments)
            with contextlib.redirect_stdout(capture_buf), _strict_claims_env(arguments.get("strict_claims")):
                tool_result = handler(arguments)
            if name in self._extension_handlers:
                tool_result = self._extension_result(name, tool_result)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - one bad call (even SystemExit) never ends the session
            hint = getattr(exc, "fix_hint", None)
            err_payload: dict[str, Any] = {
                "ok": False,
                "tool": name,
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
            rule = getattr(exc, "rule", None)
            if isinstance(rule, str) and rule:
                err_payload["rule"] = rule
            if hint:
                err_payload["fix_hint"] = str(hint)
            return self._result(
                msg_id,
                {
                    "isError": True,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(err_payload, indent=2, ensure_ascii=False),
                        }
                    ],
                    "structuredContent": err_payload,
                },
            )
        return self._result(msg_id, tool_result)

    def _check_arguments(self, name: str, arguments: Mapping[str, Any]) -> None:
        """Reject top-level argument keys the tool's input schema does not declare."""
        schema = next(t["inputSchema"] for t in self._tools if t["name"] == name)
        valid = list(schema.get("properties", {}))
        unknown = [str(k) for k in arguments if k not in schema.get("properties", {})]
        if unknown:
            raise _unknown_argument_error(name, unknown, valid)

    def _extension_result(self, name: str, result: Any) -> dict[str, Any]:
        """Check an extension tool's result and show its figure (if any) in the App."""
        if not isinstance(result, Mapping) or not isinstance(result.get("content"), list):
            raise TypeError(f"MCP tool {name!r} returned {type(result).__name__}, not a result with a 'content' list.")
        out = dict(result)
        out.setdefault("isError", False)
        figure = _viewer_figure(out, name)
        if figure is not None and not out["isError"]:
            self._last_figure = figure
        return out

    # -- Tool implementations -------------------------------------------------

    def _render_explanation_result(
        self,
        exp: Any,
        *,
        tool_name: str,
        extra_structured: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a unified Text + Image + structuredContent + MCP App result for an Explanation."""
        result = explanation_result(exp, tool_name=tool_name, extra_structured=extra_structured)
        self._last_figure = _viewer_figure(result, tool_name)
        return result

    def _tool_mint_explain(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        import matplotlib.pyplot as plt

        from ._explain.layout import explain_from_spec

        takeaway = args.get("takeaway")
        panels = args.get("panels")
        if not isinstance(takeaway, str) or not takeaway.strip():
            raise ValueError("mint_explain requires a non-empty 'takeaway' string.")
        if isinstance(panels, Mapping):
            panels = [panels]
        if not isinstance(panels, Sequence) or isinstance(panels, (str, bytes)) or not panels:
            raise ValueError("mint_explain requires a non-empty 'panels' list of panel specs.")

        spec: dict[str, Any] = {"takeaway": takeaway, "panels": list(panels)}
        for key in (
            "kicker",
            "subtitle",
            "source",
            "note",
            "style",
            "palette",
            "accent",
            "width",
            "layout",
            "density",
            "color_names",
        ):
            if args.get(key) is not None:
                spec[key] = args[key]

        strict = bool(args["strict"]) if args.get("strict") is not None else True
        out_path = _validate_out(args.get("out"), "mint_explain")
        exp = explain_from_spec(spec, out=out_path, strict=strict)
        try:
            extra = {"out": str(Path(out_path).resolve())} if out_path else None
            return self._render_explanation_result(exp, tool_name="mint_explain", extra_structured=extra)
        finally:
            plt.close(exp.fig)

    def _tool_mint_check(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        from .figcheck import check_notebook, check_script

        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("mint_check requires a 'path' to a .py script or .ipynb notebook.")
        target = Path(raw_path).expanduser()
        suffix = target.suffix.lower()
        if suffix not in {".py", ".ipynb"}:
            raise ToolInputError(
                f"mint_check runs only .py scripts and .ipynb notebooks, not {target.name!r}.",
                fix_hint=(
                    "Pass the plotting script or notebook that draws the figure. To plot a data "
                    "file (CSV, TSV, JSON, benchmark output) use mint_plot_file; to preflight a "
                    "PDF figure run `mintfig check figure.pdf` in a shell."
                ),
                rule="unsupported_file_type",
            )
        if not target.exists():
            raise FileNotFoundError(f"Target file does not exist: {target}")
        # A symlink is judged (and run) by what it points to: plot.py -> notes.txt is refused.
        real = target.resolve()
        if real.suffix.lower() != suffix or not real.is_file():
            raise ToolInputError(
                f"mint_check runs only .py scripts and .ipynb notebooks; {target.name!r} resolves to {real.name!r}.",
                fix_hint="Pass the real plotting script or notebook, not a link to another kind of file.",
                rule="unsupported_file_type",
            )
        target = real

        claim = args.get("claim")
        width = args.get("width", "chat")
        python = args.get("python")
        if python is not None:
            python = _validate_python_arg(python)
        runner = check_notebook if suffix == ".ipynb" else check_script
        preview_images: list[str] = []
        with tempfile.TemporaryDirectory(prefix="mintfig-mcp-check-") as cap_dir:
            # Always a subprocess with stdin closed and a timeout: a script's sys.exit(),
            # os.write(1, ...), input() or endless loop must not reach this server.
            reports = runner(
                target,
                claim=claim,
                width=width,
                python=python,
                capture_dir=cap_dir,
                isolated=True,
                timeout=_check_timeout_s(),
            )
            cap_path = Path(cap_dir)
            for idx in range(min(len(reports), 4)):
                png_file = cap_path / f"figure_{idx}.png"
                if png_file.is_file() and png_file.stat().st_size <= _MAX_PREVIEW_BYTES:
                    preview_images.append(base64.b64encode(png_file.read_bytes()).decode("ascii"))

        all_issues: list[dict[str, Any]] = []
        all_facts: list[str] = []
        fix_hints: list[str] = []
        for idx, report in enumerate(reports):
            for issue in report.get("issues", []):
                entry = dict(issue)
                if len(reports) > 1:
                    entry.setdefault("figure_index", idx)
                all_issues.append(entry)
                hint = entry.get("fix_hint")
                if isinstance(hint, str) and hint.strip() and hint not in fix_hints:
                    fix_hints.append(hint.strip())
            for panel in report.get("panels", []):
                for fact in panel.get("facts", []):
                    all_facts.append(str(fact))

        if not reports:
            ship = False
            no_fig_hint = "Ensure the script or notebook creates at least one Matplotlib figure."
            all_issues.append(
                {
                    "rule": "no_figures_found",
                    "severity": "error",
                    "message": f"No Matplotlib figures were produced when running {target.name}.",
                    "fix_hint": no_fig_hint,
                }
            )
            fix_hints.append(no_fig_hint)
        else:
            ship = all(bool(r.ship) for r in reports)

        fix_hint = "; ".join(fix_hints) if fix_hints else None
        payload: dict[str, Any] = {
            "tool": "mint_check",
            "path": str(target),
            "figure_count": len(reports),
            "image_count": len(preview_images),
            "ship": ship,
            "issues": all_issues,
            "fix_hint": fix_hint,
            "facts": all_facts,
            "reports": [dict(r) for r in reports],
        }
        status_label = "SHIP" if ship else "FIX"
        summary_lines = [
            f"mint_check [{status_label}] {target.name} ({len(reports)} figure(s), {len(all_issues)} issue(s))"
        ]
        if fix_hint:
            summary_lines.append(f"Fix hint: {fix_hint}")
        if all_facts:
            summary_lines.append("Facts: " + " | ".join(all_facts[:6]))
        text_body = (
            "\n".join(summary_lines)
            + "\n\n```json\n"
            + json.dumps(
                {
                    "ship": ship,
                    "figure_count": len(reports),
                    "issues": all_issues,
                    "fix_hint": fix_hint,
                    "facts": all_facts,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
            + "\n```"
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": text_body}]
        for img_b64 in preview_images:
            content.append({"type": "image", "data": img_b64, "mimeType": "image/png"})
        return {
            "isError": False,
            "content": content,
            "structuredContent": payload,
        }

    def _tool_mint_plot_file(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        import matplotlib.pyplot as plt

        import mintfig as mint

        from .inspect_data import auto_panel, load_table_file

        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("mint_plot_file requires a 'path' to a data file.")
        target = Path(raw_path).expanduser()
        if not target.exists():
            raise FileNotFoundError(f"Data file does not exist: {target}")

        kind = str(args.get("kind") or "auto").strip().lower()
        if target.suffix.lower() == ".xml":
            rows = _load_junit_xml_rows(target)
            if kind == "auto":
                panel = mint.compare(
                    rows[:12],
                    name="test",
                    value="duration_ms",
                    title=f"{target.stem} test durations",
                    label="duration",
                    unit="ms",
                )
            else:
                panel = _build_panel_from_rows(rows, kind, title=target.stem)
        elif kind == "auto":
            panel = auto_panel(target)
        else:
            rows = load_table_file(target)
            panel = _build_panel_from_rows(rows, kind)

        takeaway = args.get("takeaway")
        if not isinstance(takeaway, str) or not takeaway.strip():
            takeaway = _derive_takeaway(panel, target)

        explain_kw: dict[str, Any] = {}
        if args.get("style"):
            explain_kw["style"] = args["style"]
        if args.get("palette"):
            explain_kw["palette"] = args["palette"]
        out_path = _validate_out(args.get("out"), "mint_plot_file")
        if out_path:
            explain_kw["out"] = out_path

        exp = mint.explain(takeaway, panel, **explain_kw)
        try:
            extra: dict[str, Any] = {
                "path": str(target),
                "kind": getattr(panel, "kind", kind),
            }
            if out_path:
                extra["out"] = str(Path(out_path).resolve())
            return self._render_explanation_result(exp, tool_name="mint_plot_file", extra_structured=extra)
        finally:
            plt.close(exp.fig)

    def _tool_mint_card(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        import matplotlib.pyplot as plt

        from .card import card_from_json

        takeaway = args.get("takeaway")
        metrics = args.get("metrics")
        if not isinstance(takeaway, str) or not takeaway.strip():
            raise ValueError("mint_card requires a non-empty 'takeaway' string.")
        if not isinstance(metrics, Sequence) or isinstance(metrics, (str, bytes)) or not metrics:
            raise ValueError("mint_card requires a non-empty 'metrics' list.")

        spec: dict[str, Any] = {"takeaway": takeaway, "metrics": list(metrics)}
        for key in ("panel", "subtitle", "source", "style", "palette", "accent", "width"):
            if args.get(key) is not None:
                spec[key] = args[key]

        out_path = _validate_out(args.get("out"), "mint_card")
        summary_card = card_from_json(spec)
        try:
            if out_path:
                summary_card.save(out_path)

            card_summary = summary_card.summary()
            term_text = summary_card.to_terminal(width=72, color=False)
            png_b64 = _themed_png_b64(summary_card)
            html_fragment = _extract_card_fragment(summary_card.to_html())

            facts: list[str] = []
            for m in metrics:
                if isinstance(m, Mapping):
                    lbl = str(m.get("label") or "").strip()
                    val = str(m.get("value") or "").strip()
                    delta = m.get("delta")
                    item = f"{lbl}: {val}" + (f" ({delta})" if delta is not None and str(delta).strip() else "")
                    if lbl or val:
                        facts.append(item)
            for pf in card_summary.get("panel_facts") or []:
                facts.append(str(pf))

            issues = list(card_summary.get("issues") or [])
            ship = bool(summary_card.ship)
            meta_block: dict[str, Any] = {
                "takeaway": summary_card.takeaway,
                "ship": ship,
                "metrics_count": len(metrics),
                "facts": facts,
                "issues": issues,
            }
            if out_path:
                meta_block["out"] = str(Path(out_path).resolve())

            text_content = (
                f"{term_text}\n\n"
                f"```json\n{json.dumps(meta_block, indent=2, ensure_ascii=False, default=str)}\n```"
            )
            structured: dict[str, Any] = {
                "tool": "mint_card",
                "takeaway": summary_card.takeaway,
                "ship": ship,
                "metrics_count": len(metrics),
                "facts": facts,
                "issues": issues,
                "html": html_fragment,
                "text": term_text,
            }
            if out_path:
                structured["out"] = str(Path(out_path).resolve())

            self._last_figure = {
                "tool": "mint_card",
                "takeaway": summary_card.takeaway,
                "ship": ship,
                "facts": facts,
                "issues": issues,
                "html": html_fragment,
                "text": term_text,
            }

            return {
                "isError": False,
                "content": [
                    {"type": "text", "text": text_content},
                    {"type": "image", "data": png_b64, "mimeType": "image/png"},
                ],
                "structuredContent": structured,
                "_meta": dict(_UI_META),
            }
        finally:
            plt.close(summary_card.fig)

    def _tool_mint_poster(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        import matplotlib.pyplot as plt

        from .poster import poster_from_json

        takeaway = args.get("takeaway")
        panels = args.get("panels")
        if not isinstance(takeaway, str) or not takeaway.strip():
            raise ValueError("mint_poster requires a non-empty 'takeaway' string.")
        if not isinstance(panels, Sequence) or isinstance(panels, (str, bytes)) or not panels:
            raise ValueError("mint_poster requires a non-empty 'panels' list.")

        spec: dict[str, Any] = {"takeaway": takeaway, "panels": list(panels)}
        for key in (
            "kicker",
            "subtitle",
            "points",
            "author",
            "tagline",
            "aspect",
            "layout",
            "style",
            "palette",
            "accent",
            "colors",
            "color_names",
        ):
            if args.get(key) is not None:
                spec[key] = args[key]

        out_path = _validate_out(args.get("out"), "mint_poster")
        poster_card = poster_from_json(spec)
        try:
            if out_path:
                poster_card.save(out_path)

            summ = poster_card.summary()
            term_text = poster_card.to_text(width=72)
            png_b64 = _themed_png_b64(poster_card)
            html_fragment = poster_card.to_html(compact=True)

            facts = list(summ.get("facts") or [])
            issues = list(summ.get("issues") or [])
            ship = bool(poster_card.ship)
            meta_block: dict[str, Any] = {
                "takeaway": poster_card.takeaway,
                "aspect": poster_card.aspect,
                "style": poster_card.theme.name,
                "ship": ship,
                "facts": facts,
                "issues": issues,
            }
            if out_path:
                meta_block["out"] = str(Path(out_path).resolve())

            text_content = (
                f"{term_text}\n\n"
                f"```json\n{json.dumps(meta_block, indent=2, ensure_ascii=False, default=str)}\n```"
            )
            structured: dict[str, Any] = {
                "tool": "mint_poster",
                "takeaway": poster_card.takeaway,
                "aspect": poster_card.aspect,
                "style": poster_card.theme.name,
                "ship": ship,
                "facts": facts,
                "issues": issues,
                "html": html_fragment,
                "text": term_text,
            }
            if out_path:
                structured["out"] = str(Path(out_path).resolve())

            self._last_figure = {
                "tool": "mint_poster",
                "takeaway": poster_card.takeaway,
                "ship": ship,
                "facts": facts,
                "issues": issues,
                "html": html_fragment,
                "text": term_text,
            }

            return {
                "isError": False,
                "content": [
                    {"type": "text", "text": text_content},
                    {"type": "image", "data": png_b64, "mimeType": "image/png"},
                ],
                "structuredContent": structured,
                "_meta": dict(_UI_META),
            }
        finally:
            plt.close(poster_card.fig)

    def _tool_mint_bento(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from .bento import bento_from_json

        out_path = _validate_out(args.get("out"), "mint_bento")
        board = bento_from_json({k: v for k, v in args.items() if k != "out" and v is not None})
        if out_path:
            board.save(out_path)
        png, text = board.to_png(scale=2 / 3), board.to_text()  # 1280 px wide, the size it was audited at
        meta: dict[str, Any] = {
            "takeaway": board.headline,
            "style": board.summary()["style"],
            "ship": board.ship,
            "facts": board.facts,
            "issues": board.issues,
            "advisories": board.advisories,
        }
        if out_path:
            meta["out"] = out_path
        result = {
            "isError": False,
            "content": [
                {"type": "text", "text": f"{text}\n\n```json\n{json.dumps(meta, indent=2, ensure_ascii=False)}\n```"},
                {"type": "image", "data": base64.b64encode(png).decode("ascii"), "mimeType": "image/png"},
            ],
            "structuredContent": {"tool": "mint_bento", **meta, "html": board.to_html(png=png), "text": text},
            "_meta": dict(_UI_META),
        }
        self._last_figure = _viewer_figure(result, "mint_bento")
        return result

    def _tool_mint_edit(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        import matplotlib.pyplot as plt

        from .edit import edit as _edit

        figure = args.get("figure")
        if figure is None or (isinstance(figure, str) and not figure.strip()):
            raise ValueError("mint_edit requires 'figure' (path to a mintfig PNG/JSON or inline spec dict).")
        if isinstance(figure, str):
            target: Any = Path(figure).expanduser()
            if not target.exists():
                raise FileNotFoundError(f"Figure file does not exist: {target}")
        elif isinstance(figure, Mapping):
            target = dict(figure)
        else:
            raise TypeError("mint_edit 'figure' must be a file path string or spec JSON object.")

        edit_kw: dict[str, Any] = {}
        for key in (
            "takeaway",
            "subtitle",
            "source",
            "note",
            "style",
            "palette",
            "accent",
            "width",
            "layout",
            "density",
            "color_names",
            "panel",
            "title",
            "label",
            "unit",
            "highlight",
            "baseline",
            "sort",
            "reference",
            "show_delta",
            "drop",
            "keep",
            "drop_panel",
            "strict",
            "write_spec",
        ):
            if key in args:
                edit_kw[key] = args[key]

        out_path = _validate_out(args.get("out"), "mint_edit")
        if out_path:
            edit_kw["out"] = out_path
            if edit_kw.get("write_spec"):
                _validate_out(str(Path(out_path).with_suffix(".json")), "mint_edit")

        exp = _edit(target, **edit_kw)
        try:
            extra: dict[str, Any] = {}
            if isinstance(figure, str):
                extra["source_figure"] = str(Path(figure).expanduser())
            if out_path:
                extra["out"] = str(Path(out_path).resolve())
            return self._render_explanation_result(
                exp, tool_name="mint_edit", extra_structured=extra or None
            )
        finally:
            plt.close(exp.fig)

    def _tool_mint_diff(self, args: Mapping[str, Any]) -> dict[str, Any]:
        _ensure_agg_backend()
        import matplotlib.pyplot as plt

        from .diff import diff_runs

        base = args.get("base")
        head = args.get("head")
        if base is None or head is None:
            raise ValueError("mint_diff requires both 'base' and 'head' inputs.")
        if isinstance(base, str):
            base_p = Path(base).expanduser()
            if not base_p.exists():
                raise FileNotFoundError(f"Base file does not exist: {base_p}")
            base_in: Any = base_p
        else:
            base_in = base
        if isinstance(head, str):
            head_p = Path(head).expanduser()
            if not head_p.exists():
                raise FileNotFoundError(f"Head file does not exist: {head_p}")
            head_in: Any = head_p
        else:
            head_in = head

        diff_kw: dict[str, Any] = {}
        for key in ("metric", "name", "higher_is_better", "takeaway", "source", "style", "width"):
            if args.get(key) is not None:
                diff_kw[key] = args[key]

        out_path = _validate_out(args.get("out"), "mint_diff")
        diff_res = diff_runs(base_in, head_in, **diff_kw)
        exp = diff_res.explanation
        try:
            if out_path:
                exp.save(out_path)
            extra: dict[str, Any] = {
                "metric": diff_res.metric,
                "unit": diff_res.unit,
                "higher_is_better": diff_res.higher_is_better,
                "base_label": diff_res.base_label,
                "head_label": diff_res.head_label,
                "max_regression_pct": diff_res.max_regression_pct,
                "regressions": diff_res.regressions,
                "improvements": diff_res.improvements,
                "within_noise": diff_res.within_noise,
                "markdown": diff_res.markdown,
                "diff_text": diff_res.text,
            }
            if out_path:
                extra["out"] = str(Path(out_path).resolve())
            if args.get("fail_on_regression") is not None:
                threshold = float(args["fail_on_regression"])
                extra["regression_threshold_pct"] = threshold
                extra["regression_exceeded"] = bool(
                    diff_res.regressions and diff_res.max_regression_pct > threshold
                )
            return self._render_explanation_result(
                exp, tool_name="mint_diff", extra_structured=extra
            )
        finally:
            plt.close(exp.fig)

    def _tool_mint_chip(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from ._chip_bridge import chip_css, import_mintchip

        kind = str(args.get("kind") or "").strip()
        if not kind:
            raise ValueError("mint_chip requires a 'kind' (e.g. 'spark', 'bar', 'ci', 'table').")

        mc = import_mintchip()
        if mc is None:
            msg = (
                "Optional companion package 'mintchip' is not installed in this environment. "
                "Install it with `pip install mintchip` (or `pip install 'mintfig[chip]'`) "
                "to render inline word-sized chips and shared-scale tables."
            )
            return {
                "isError": False,
                "content": [{"type": "text", "text": msg}],
                "structuredContent": {
                    "tool": "mint_chip",
                    "installed": False,
                    "kind": kind,
                    "message": msg,
                    "install_command": "pip install mintchip",
                },
            }

        pos_args = args.get("args") or []
        kw_args = args.get("kwargs") or {}
        if not isinstance(pos_args, list):
            raise TypeError("mint_chip 'args' must be a JSON array.")
        if not isinstance(kw_args, Mapping):
            raise TypeError("mint_chip 'kwargs' must be a JSON object.")

        matrix = bool(args.get("matrix", False))
        theme = str(args.get("theme") or "auto")
        fmt = str(args.get("format") or "text").strip().lower()
        if fmt not in {"text", "markdown", "svg", "html", "all"}:
            raise ValueError(f"Unsupported format {fmt!r}. Use text, markdown, svg, html, or all.")

        valid_kinds = set(getattr(mc, "REGISTRY", {}).keys()) | {"table"}
        constructor = getattr(mc, kind, None) if kind in valid_kinds or hasattr(mc, kind) else None
        if constructor is None or not callable(constructor):
            available = sorted(valid_kinds)
            raise ValueError(
                f"Unknown mintchip kind {kind!r}. Available kinds: {', '.join(available)}."
            )

        obj = constructor(*pos_args, **dict(kw_args))
        is_table_obj = kind == "table"

        rendered: dict[str, Any] = {
            "tool": "mint_chip",
            "installed": True,
            "kind": kind,
            "format": fmt,
        }

        text_sig = inspect.signature(obj.text).parameters
        text_kw: dict[str, Any] = {"matrix": matrix}
        if "theme" in text_sig:
            text_kw["theme"] = theme

        if is_table_obj:
            text_out = obj.text(**text_kw)
            md_out = obj.markdown(matrix=matrix)
            html_out = f"<style>{chip_css()}</style>\n{obj.html(theme=theme)}"
            svg_out = ""
            facts = list(getattr(obj, "facts", ()) or ())
        else:
            text_out = obj.text(**text_kw)
            md_out = obj.markdown(matrix=matrix)
            svg_out = obj.svg(theme=theme)
            html_out = f"<style>{chip_css()}</style>\n{obj.html(theme=theme)}"
            facts = list(getattr(obj, "facts", ()) or ())

        rendered.update(
            {
                "text": text_out,
                "markdown": md_out,
                "svg": svg_out,
                "html": html_out,
                "facts": facts,
            }
        )

        if fmt == "text":
            primary = text_out
        elif fmt == "markdown":
            primary = md_out
        elif fmt == "svg":
            primary = svg_out or text_out
        elif fmt == "html":
            primary = html_out
        else:
            primary = json.dumps(rendered, indent=2, ensure_ascii=False)

        return {
            "isError": False,
            "content": [{"type": "text", "text": primary}],
            "structuredContent": rendered,
        }

    def _tool_mint_config(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from .config import (
            apply_favorite,
            delete_favorite,
            load_config,
            schema_summary,
            set_favorite,
            set_preference,
            unset_preference,
        )

        action = str(args.get("action") or "get").strip().lower()
        scope = str(args.get("scope") or "user").strip().lower()

        if action == "schema":
            payload: dict[str, Any] = {"tool": "mint_config", "action": "schema", "schema": schema_summary()}
        elif action in ("get", "validate"):
            rep = load_config()
            key = args.get("key")
            payload = {"tool": "mint_config", "action": action, **rep.diagnostics()}
            if isinstance(key, str) and key.strip():
                payload["key"] = key.strip()
                payload["value"] = rep.get(key.strip())
        elif action == "set":
            key = args.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ValueError("mint_config action='set' requires 'key' and 'value'.")
            if "value" not in args:
                raise ValueError("mint_config action='set' requires 'value'.")
            written = set_preference(key.strip(), args["value"], scope=scope)
            rep = load_config()
            payload = {
                "tool": "mint_config",
                "action": "set",
                "path": str(written),
                "key": key.strip(),
                "value": rep.get(key.strip()),
                "config": rep.to_dict(),
            }
        elif action == "unset":
            key = args.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ValueError("mint_config action='unset' requires 'key'.")
            written = unset_preference(key.strip(), scope=scope)
            rep = load_config()
            payload = {"tool": "mint_config", "action": "unset", "path": str(written), "key": key.strip(), "config": rep.to_dict()}
        elif action == "set_favorite":
            fav = args.get("favorite")
            settings = args.get("settings")
            if not isinstance(fav, str) or not fav.strip() or not isinstance(settings, Mapping):
                raise ValueError("mint_config action='set_favorite' requires 'favorite' and 'settings'.")
            written = set_favorite(fav.strip(), settings, activate=bool(args.get("activate", False)), scope=scope)
            rep = load_config()
            payload = {"tool": "mint_config", "action": "set_favorite", "path": str(written), "favorite": fav.strip(), "config": rep.to_dict()}
        elif action == "apply_favorite":
            fav = args.get("favorite")
            if not isinstance(fav, str) or not fav.strip():
                raise ValueError("mint_config action='apply_favorite' requires 'favorite'.")
            written = apply_favorite(fav.strip(), scope=scope)
            rep = load_config()
            payload = {"tool": "mint_config", "action": "apply_favorite", "path": str(written), "favorite": fav.strip(), "config": rep.to_dict()}
        elif action == "delete_favorite":
            fav = args.get("favorite")
            if not isinstance(fav, str) or not fav.strip():
                raise ValueError("mint_config action='delete_favorite' requires 'favorite'.")
            written = delete_favorite(fav.strip(), scope=scope)
            rep = load_config()
            payload = {"tool": "mint_config", "action": "delete_favorite", "path": str(written), "favorite": fav.strip(), "config": rep.to_dict()}
        else:
            raise ValueError(f"Unsupported mint_config action {action!r}.")

        return {
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
            "structuredContent": payload,
        }

    def _tool_mint_memory(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from .memory import clear, get, last, memory_path, recent

        action = str(args.get("action") or "recent").strip().lower()
        kind = args.get("kind") if isinstance(args.get("kind"), str) else None
        style = args.get("style") if isinstance(args.get("style"), str) else None
        query = args.get("query") if isinstance(args.get("query"), str) else None
        existing_only = bool(args.get("existing_only", False))
        limit = int(args.get("limit", 10))

        if action in ("recent", "search"):
            items = recent(limit=limit, kind=kind, style=style, query=query, existing_only=existing_only)
            payload: dict[str, Any] = {
                "tool": "mint_memory",
                "action": action,
                "memory_path": str(memory_path()),
                "count": len(items),
                "entries": [e.to_dict() for e in items],
            }
        elif action == "last":
            entry = last(kind=kind, style=style, existing_only=existing_only)
            payload = {
                "tool": "mint_memory",
                "action": "last",
                "memory_path": str(memory_path()),
                "entry": entry.to_dict() if entry is not None else None,
            }
        elif action == "get":
            eid = str(args.get("entry_id") or "").strip()
            if not eid:
                raise ValueError("mint_memory action='get' requires 'entry_id' (or 'last' / '-1').")
            entry = get(eid)
            payload = {
                "tool": "mint_memory",
                "action": "get",
                "entry_id": eid,
                "entry": entry.to_dict() if entry is not None else None,
            }
        elif action == "clear":
            removed = clear()
            payload = {
                "tool": "mint_memory",
                "action": "clear",
                "memory_path": str(memory_path()),
                "removed": removed,
            }
        else:
            raise ValueError(f"Unsupported mint_memory action {action!r}.")

        return {
            "isError": False,
            "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
            "structuredContent": payload,
        }


# --------------------------------------------------------------------------- #
# One-command MCP Host Config Installer & Status
# --------------------------------------------------------------------------- #


def _claude_desktop_config_path(home: Path, platform: str | None = None) -> Path:
    plat = platform or sys.platform
    if plat == "darwin":
        return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    if plat.startswith("win"):
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (home / "AppData" / "Roaming")
        return base / "Claude" / "claude_desktop_config.json"
    return home / ".config" / "Claude" / "claude_desktop_config.json"


def default_mcp_config_paths(
    home: str | Path | None = None,
    *,
    platform: str | None = None,
) -> dict[str, Path]:
    """Return the standard MCP JSON config file paths for every supported agent host."""
    home_path = Path(home).expanduser() if home is not None else Path.home()
    return {
        "claude-code": home_path / ".claude.json",
        "claude-desktop": _claude_desktop_config_path(home_path, platform=platform),
        "cursor": home_path / ".cursor" / "mcp.json",
        "gemini": home_path / ".gemini" / "settings.json",
        "antigravity": home_path / ".gemini" / "antigravity" / "mcp_config.json",
    }


def _normalize_mcp_targets(
    targets: Sequence[str] | None,
    available: Mapping[str, Path],
) -> list[str]:
    if targets is None:
        return list(available.keys())
    expanded: list[str] = []
    for raw in targets:
        for part in str(raw).split(","):
            key = part.strip().lower()
            if not key:
                continue
            if key == "all":
                expanded.extend(available.keys())
                continue
            canonical = _TARGET_ALIASES.get(key, key)
            if canonical not in available:
                valid = ", ".join((*available.keys(), "all"))
                raise ValueError(f"Unknown MCP target {raw!r}. Valid targets: {valid}")
            if canonical not in expanded:
                expanded.append(canonical)
    return expanded or list(available.keys())


def _resolve_config_paths(config_paths: Mapping[str, str | Path] | None) -> dict[str, Path]:
    if config_paths is None:
        return default_mcp_config_paths()
    return {str(k): Path(v).expanduser() for k, v in config_paths.items()}


def install_mcp_config(
    targets: Sequence[str] | None = None,
    *,
    dry_run: bool = False,
    no_chip: bool = False,
    config_paths: Mapping[str, str | Path] | None = None,
    entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Safely merge ``mintfig`` into MCP host configuration JSON files without clobbering.

    Parameters
    ----------
    targets:
        Subset of ``("claude-code", "claude-desktop", "cursor", "gemini", "antigravity")``
        (or aliases like ``"claude"``, ``"gemini-cli"``, ``"agy"``, ``"all"``). Defaults to
        every configured target.
    dry_run:
        When ``True``, compute planned changes without creating or writing any files.
    no_chip:
        When ``True``, register minimal ``uvx mintfig mcp`` instead of ``uvx --from mintfig[chip] mintfig mcp``.
    config_paths:
        Optional mapping of target name -> config file path (ideal for tests or custom homes).
    entry:
        Optional override for the server entry (default ``MCP_SERVER_ENTRY``).
    """
    paths = _resolve_config_paths(config_paths)
    chosen = _normalize_mcp_targets(targets, paths)
    base_entry = MCP_SERVER_ENTRY_NO_CHIP if no_chip else MCP_SERVER_ENTRY
    server_entry = dict(entry) if entry is not None else {
        "command": base_entry["command"],
        "args": list(base_entry["args"]),
    }

    results: list[dict[str, Any]] = []
    for target in chosen:
        cfg_path = paths[target]
        existed = cfg_path.exists()
        if existed:
            raw_text = cfg_path.read_text(encoding="utf-8").strip()
            if raw_text:
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{cfg_path} contains invalid JSON: {exc}") from exc
                if not isinstance(data, dict):
                    raise ValueError(f"{cfg_path} must contain a top-level JSON object.")
            else:
                data = {}
        else:
            data = {}

        servers = data.get("mcpServers")
        if servers is None:
            servers = {}
        elif not isinstance(servers, dict):
            raise ValueError(f"{cfg_path} has a non-object 'mcpServers' key.")

        existing_entry = servers.get("mintfig")
        if existing_entry == server_entry:
            status = "unchanged"
        elif existing_entry is None:
            status = "would_install" if dry_run else "installed"
        else:
            status = "would_update" if dry_run else "updated"

        if not dry_run and status != "unchanged":
            merged_servers = dict(servers)
            merged_servers["mintfig"] = server_entry
            updated = dict(data)
            updated["mcpServers"] = merged_servers
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps(updated, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        results.append(
            {
                "target": target,
                "path": str(cfg_path),
                "existed": existed,
                "status": status,
            }
        )

    return {
        "ok": True,
        "dry_run": dry_run,
        "entry": {"mintfig": server_entry},
        "results": results,
    }


def mcp_status(
    config_paths: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Inspect MCP host configs and report where ``mintfig`` is configured."""
    paths = _resolve_config_paths(config_paths)
    hosts: dict[str, dict[str, Any]] = {}
    configured_count = 0

    for target, cfg_path in paths.items():
        exists = False
        configured = False
        entry: dict[str, Any] | None = None
        error: str | None = None

        try:
            exists = cfg_path.is_file()
            if exists:
                raw_text = cfg_path.read_text(encoding="utf-8").strip()
                data = json.loads(raw_text) if raw_text else {}
                servers = data.get("mcpServers") if isinstance(data, dict) else None
                if isinstance(servers, dict) and isinstance(servers.get("mintfig"), dict):
                    configured = True
                    entry = dict(servers["mintfig"])
                    configured_count += 1
        except (OSError, json.JSONDecodeError) as exc:
            error = str(exc)

        info: dict[str, Any] = {
            "path": str(cfg_path),
            "exists": exists,
            "configured": configured,
            "entry": entry,
        }
        if error:
            info["error"] = error
        hosts[target] = info

    return {
        "configured_count": configured_count,
        "total_targets": len(hosts),
        "hosts": hosts,
    }


def print_mcp_config(*, no_chip: bool = False) -> dict[str, Any]:
    """Return the canonical ``mcpServers`` JSON config snippet for mintfig."""
    base_entry = MCP_SERVER_ENTRY_NO_CHIP if no_chip else MCP_SERVER_ENTRY
    return {
        "mcpServers": {
            "mintfig": {
                "command": base_entry["command"],
                "args": list(base_entry["args"]),
            }
        }
    }


def run_stdio_server(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Instantiate :class:`MCPServer` and serve JSON-RPC 2.0 over stdio."""
    server = MCPServer()
    return server.serve(stdin=stdin, stdout=stdout)


# --------------------------------------------------------------------------- #
# CLI entry point (``mintfig mcp``)
# --------------------------------------------------------------------------- #


def cli_mcp(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``mintfig mcp`` (stdio server, installer, status, print-config)."""
    parser = argparse.ArgumentParser(
        prog="mintfig mcp",
        description=(
            "Run the zero-dependency mintfig MCP server over stdio, or manage host MCP configs."
        ),
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Register mintfig MCP in Claude Code, Claude Desktop, Cursor, Gemini CLI, and Antigravity.",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=None,
        help=(
            "Target host(s) for --install (repeatable or comma-separated): "
            "claude-code, claude-desktop, cursor, gemini, antigravity, or all."
        ),
    )
    parser.add_argument(
        "--no-chip",
        action="store_true",
        help="Register minimal `uvx mintfig mcp` instead of `uvx --from mintfig[chip] mintfig mcp`.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview --install changes without modifying any files.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Report which MCP hosts currently have mintfig configured.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the standard mcpServers JSON snippet to stdout and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON for --install or --status.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.print_config:
        print(json.dumps(print_mcp_config(no_chip=args.no_chip), indent=2, ensure_ascii=False))
        return 0

    if args.status:
        report = mcp_status()
        if args.as_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(
                f"mintfig MCP status: {report['configured_count']}/{report['total_targets']} hosts configured"
            )
            for host, info in report["hosts"].items():
                mark = "configured" if info["configured"] else ("present (not configured)" if info["exists"] else "not found")
                print(f"  {host:<16} {mark:<25} {info['path']}")
        return 0

    if args.install:
        try:
            res = install_mcp_config(targets=args.target, dry_run=args.dry_run, no_chip=args.no_chip)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if args.as_json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            prefix = "[dry-run] " if args.dry_run else ""
            print(f"{prefix}mintfig MCP configuration:")
            for item in res["results"]:
                print(f"  {item['target']:<16} {item['status']:<15} {item['path']}")
        return 0

    return run_stdio_server()


if __name__ == "__main__":
    raise SystemExit(cli_mcp())
