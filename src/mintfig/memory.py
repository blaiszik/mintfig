"""Persistent, tamper-resistant figure memory for ``mintfig`` and ``mintmatter``.

Records recently rendered figures, cards, and animations together with their styling
configuration (theme, palette, journal, panel kinds, molecule/crystal render styles,
dimensions, ship status) and the exact path & working directory where each file was
rendered. Agents and users can recall recent figures via Python (``mint.memory``),
CLI (``mintfig memory``), or MCP (``mint_memory``).

Security & hygiene:
- Pure JSONL at ``~/.config/mint/memory.jsonl`` (override via ``MINT_MEMORY_PATH``;
  disable automatic recording via ``MINT_MEMORY=0``).
- Hardened against tampering: ``O_NOFOLLOW`` rejects symlinks, regular-file check,
  512 KiB size cap, world-writable rejection, owner UID verification, and atomic
  ``0o600`` rewrites.
- Bounded ring buffer (at most 100 entries) storing compact configuration snapshots
  only — never raw datasets or arbitrary code.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "MAX_MEMORY_BYTES",
    "MAX_MEMORY_ENTRIES",
    "MemoryEntry",
    "MemoryError",
    "clear",
    "get",
    "last",
    "memory_enabled",
    "memory_path",
    "prune",
    "recent",
    "record",
    "record_explanation",
]

MAX_MEMORY_ENTRIES = 100
MAX_MEMORY_BYTES = 524_288  # 512 KiB hard read cap
_MAX_STR_LEN = 240
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")


class MemoryError(ValueError):
    """Raised when explicit memory operations encounter invalid or tampered storage."""


@dataclass(frozen=True)
class MemoryEntry:
    """One recorded figure/card/animation render event."""

    id: str
    timestamp: str
    kind: str
    takeaway: str
    output_path: str
    cwd: str
    format: str
    style: str | None = None
    palette: str | None = None
    journal: str | None = None
    width: str | float | None = None
    panel_kinds: tuple[str, ...] = ()
    config: dict[str, Any] = field(default_factory=dict)
    ship: bool | None = None
    spec_path: str | None = None

    @property
    def file_exists(self) -> bool:
        try:
            return bool(self.output_path) and Path(self.output_path).is_file()
        except OSError:
            return False

    def to_dict(self, *, include_exists: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "timestamp": self.timestamp,
            "kind": self.kind,
            "takeaway": self.takeaway,
            "output_path": self.output_path,
            "cwd": self.cwd,
            "format": self.format,
            "style": self.style,
            "palette": self.palette,
            "journal": self.journal,
            "width": self.width,
            "panel_kinds": list(self.panel_kinds),
            "config": dict(self.config),
            "ship": self.ship,
            "spec_path": self.spec_path,
        }
        if include_exists:
            out["file_exists"] = self.file_exists
        return out


def _sanitize_text(value: Any, *, max_len: int = _MAX_STR_LEN) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = _CONTROL_RE.sub(" ", value).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:max_len]


def _sanitize_config(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only compact JSON-safe scalar / small-list configuration fields."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if len(out) >= 32:
            break
        ks = _sanitize_text(str(k), max_len=48)
        if not ks:
            continue
        if v is None or isinstance(v, (bool, int, float)):
            out[ks] = v
        elif isinstance(v, str):
            out[ks] = _sanitize_text(v, max_len=120)
        elif isinstance(v, (list, tuple)) and len(v) <= 16:
            small: list[Any] = []
            for item in v:
                if isinstance(item, (bool, int, float)):
                    small.append(item)
                elif isinstance(item, str):
                    small.append(_sanitize_text(item, max_len=64))
                elif isinstance(item, (list, tuple)) and len(item) <= 8:
                    small.append([_sanitize_text(str(x), max_len=32) for x in item])
            out[ks] = small
    return out


def memory_enabled(*, explicit_path: str | Path | None = None) -> bool:
    """Return False when disabled via ``MINT_MEMORY=0`` or during unisolated pytest runs."""
    flag = os.environ.get("MINT_MEMORY", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    # Never pollute the user's real ~/.config/mint/memory.jsonl during pytest unless the test
    # explicitly points MINT_MEMORY_PATH or passes path= directly.
    return not (explicit_path is None and os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("MINT_MEMORY_PATH"))


def memory_path(*, home: Path | None = None, path: str | Path | None = None) -> Path:
    """Resolve the active JSONL memory file path."""
    if path is not None:
        return Path(path).expanduser()
    env_p = os.environ.get("MINT_MEMORY_PATH", "").strip()
    if env_p and home is None:
        return Path(env_p).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg and home is None and Path(xdg).is_absolute():
        return Path(xdg) / "mint" / "memory.jsonl"
    base_home = home if home is not None else Path.home()
    return base_home / ".config" / "mint" / "memory.jsonl"


def _read_entries_raw(target: Path) -> list[MemoryEntry]:
    """Safely read & validate memory entries with O_NOFOLLOW, size cap, and permission checks."""
    if not target.exists() and not target.is_symlink():
        return []
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(target), flags)
    except OSError:
        return []
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return []
        if hasattr(os, "getuid"):
            if st.st_mode & stat.S_IWOTH:
                return []
            if st.st_uid != os.getuid():
                return []
        if st.st_size > MAX_MEMORY_BYTES:
            return []
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_MEMORY_BYTES:
                return []
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    finally:
        os.close(fd)

    if b"\x00" in raw_bytes:
        return []
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return []

    entries: list[MemoryEntry] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        eid = _sanitize_text(obj.get("id"), max_len=64)
        out_p = _sanitize_text(obj.get("output_path"), max_len=1024)
        if not eid or not out_p:
            continue
        raw_pk = obj.get("panel_kinds")
        pk = tuple(_sanitize_text(x, max_len=64) for x in raw_pk[:16] if isinstance(x, str)) if isinstance(raw_pk, list) else ()
        width_val = obj.get("width")
        if not isinstance(width_val, (str, int, float)) or isinstance(width_val, bool):
            width_val = None
        ship_val = obj.get("ship") if isinstance(obj.get("ship"), bool) else None
        entries.append(
            MemoryEntry(
                id=eid,
                timestamp=_sanitize_text(obj.get("timestamp"), max_len=40),
                kind=_sanitize_text(obj.get("kind") or "explain", max_len=32),
                takeaway=_sanitize_text(obj.get("takeaway") or ""),
                output_path=out_p,
                cwd=_sanitize_text(obj.get("cwd") or "", max_len=1024),
                format=_sanitize_text(obj.get("format") or "", max_len=16),
                style=_sanitize_text(obj.get("style"), max_len=48) or None,
                palette=_sanitize_text(obj.get("palette"), max_len=48) or None,
                journal=_sanitize_text(obj.get("journal"), max_len=48) or None,
                width=width_val,
                panel_kinds=pk,
                config=_sanitize_config(obj.get("config")),
                ship=ship_val,
                spec_path=_sanitize_text(obj.get("spec_path"), max_len=1024) or None,
            )
        )
    return entries[-MAX_MEMORY_ENTRIES:]


def _write_entries_atomic(entries: Sequence[MemoryEntry], target: Path) -> None:
    if target.is_symlink():
        raise MemoryError(f"Refused to write symlinked memory file: {target}")
    if target.parent.is_symlink():
        raise MemoryError(f"Refused to write memory file inside symlinked directory: {target.parent}")

    kept = list(entries)[-MAX_MEMORY_ENTRIES:]
    lines = [json.dumps(e.to_dict(include_exists=False), ensure_ascii=False, separators=(",", ":")) for e in kept]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    # Trim oldest entries if serialized payload would exceed MAX_MEMORY_BYTES
    while len(payload) > MAX_MEMORY_BYTES and kept:
        kept.pop(0)
        lines.pop(0)
        payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mint-mem-", suffix=".tmp", dir=os.fspath(target.parent))
    tmp_path = Path(tmp_name)
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        os.write(fd, payload)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        if target.is_symlink():
            raise MemoryError(f"Refused to overwrite symlinked memory file: {target}")
        os.replace(tmp_path, target)
    except Exception:
        if fd >= 0:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise


def _make_entry_id(ts_dt: datetime, output_path: str, takeaway: str) -> str:
    h = hashlib.sha256(f"{ts_dt.isoformat()}|{output_path}|{takeaway}".encode()).hexdigest()[:6]
    return f"fig_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{h}"


def record(
    output_path: str | Path,
    *,
    kind: str = "explain",
    takeaway: str = "",
    style: str | None = None,
    palette: str | None = None,
    journal: str | None = None,
    width: str | float | None = None,
    panel_kinds: Sequence[str] = (),
    config: Mapping[str, Any] | None = None,
    ship: bool | None = None,
    spec_path: str | Path | None = None,
    cwd: str | Path | None = None,
    path: str | Path | None = None,
    home: Path | None = None,
) -> MemoryEntry | None:
    """Record a rendered figure, card, or animation into persistent mint memory."""
    if not memory_enabled(explicit_path=path):
        return None
    target = memory_path(home=home, path=path)
    out_p = Path(output_path).expanduser()
    try:
        out_abs = str(out_p.resolve())
    except OSError:
        out_abs = str(out_p)
    cwd_str = str((Path(cwd) if cwd is not None else Path.cwd()).resolve())
    fmt = out_p.suffix.lower().lstrip(".") or "unknown"
    ts_dt = datetime.now(timezone.utc)
    ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_takeaway = _sanitize_text(takeaway)
    spec_abs: str | None = None
    if spec_path is not None:
        sp = Path(spec_path).expanduser()
        try:
            spec_abs = str(sp.resolve())
        except OSError:
            spec_abs = str(sp)

    entry = MemoryEntry(
        id=_make_entry_id(ts_dt, out_abs, clean_takeaway),
        timestamp=ts_str,
        kind=_sanitize_text(kind, max_len=32) or "explain",
        takeaway=clean_takeaway,
        output_path=out_abs,
        cwd=cwd_str,
        format=fmt,
        style=_sanitize_text(style, max_len=48) or None,
        palette=_sanitize_text(palette, max_len=48) or None,
        journal=_sanitize_text(journal, max_len=48) or None,
        width=width if isinstance(width, (str, int, float)) and not isinstance(width, bool) else None,
        panel_kinds=tuple(_sanitize_text(str(k), max_len=64) for k in list(panel_kinds)[:16]),
        config=_sanitize_config(config),
        ship=ship if isinstance(ship, bool) else None,
        spec_path=spec_abs,
    )

    existing = _read_entries_raw(target)
    existing.append(entry)
    _write_entries_atomic(existing, target)
    return entry


def record_explanation(
    exp: Any,
    out_path: str | Path,
    summary: Mapping[str, Any] | None = None,
    *,
    write_spec: bool = False,
    path: str | Path | None = None,
) -> MemoryEntry | None:
    """Extract compact config metadata from an ``Explanation`` and record it in memory."""
    if not memory_enabled(explicit_path=path):
        return None
    out = Path(out_path)
    theme = getattr(exp, "theme", None)
    style_name = getattr(theme, "name", None) if theme is not None else None
    spec_obj = getattr(exp, "spec", None)
    spec_name = getattr(spec_obj, "name", None)
    journal_name = None if spec_name in (None, "screen") else str(spec_name)

    panels = getattr(exp, "panels", {}) or {}
    panel_kinds: list[str] = []
    render_styles: list[str] = []
    draw_styles: list[str] = []
    for p in panels.values() if isinstance(panels, Mapping) else ():
        pk = getattr(p, "kind", None)
        if isinstance(pk, str):
            panel_kinds.append(pk)
        pdata = getattr(p, "data", None)
        if isinstance(pdata, Mapping):
            rs = pdata.get("render_style")
            if isinstance(rs, str) and rs not in render_styles:
                render_styles.append(rs)
            ds = pdata.get("draw_style")
            if isinstance(ds, str) and ds not in draw_styles:
                draw_styles.append(ds)

    is_matter = any(k.startswith("matter.") for k in panel_kinds)
    cfg: dict[str, Any] = {}
    if getattr(exp, "density", None):
        cfg["density"] = exp.density
    if getattr(exp, "layout", None):
        cfg["layout"] = exp.layout
    if render_styles:
        cfg["render_style"] = render_styles[0] if len(render_styles) == 1 else render_styles
    if draw_styles:
        cfg["draw_style"] = draw_styles[0] if len(draw_styles) == 1 else draw_styles
    if getattr(exp, "saved_px", None):
        cfg["saved_px"] = list(exp.saved_px)

    ship_val = None
    if isinstance(summary, Mapping) and isinstance(summary.get("ship"), bool):
        ship_val = summary["ship"]

    spec_p: Path | None = None
    if write_spec:
        spec_p = out.with_suffix(".json")
    elif out.suffix.lower() == ".png":
        spec_p = out

    palette_name = getattr(exp, "palette_name", None) or getattr(exp, "_palette_name", None)
    width_val = getattr(exp, "width_mm", None)
    if width_val is None and getattr(exp, "fig", None) is not None:
        width_val = round(float(exp.fig.get_figwidth()) * 25.4, 1)

    return record(
        out,
        kind="matter" if is_matter else "explain",
        takeaway=str(getattr(exp, "takeaway", "") or ""),
        style=style_name,
        palette=str(palette_name) if isinstance(palette_name, str) else None,
        journal=journal_name,
        width=width_val,
        panel_kinds=panel_kinds,
        config=cfg,
        ship=ship_val,
        spec_path=spec_p,
        path=path,
    )


def recent(
    limit: int = 10,
    *,
    kind: str | None = None,
    style: str | None = None,
    query: str | None = None,
    cwd: str | Path | None = None,
    existing_only: bool = False,
    path: str | Path | None = None,
    home: Path | None = None,
) -> list[MemoryEntry]:
    """Return the most recent recorded figures (newest first), with optional filters."""
    target = memory_path(home=home, path=path)
    entries = list(reversed(_read_entries_raw(target)))
    q = query.strip().lower() if isinstance(query, str) and query.strip() else None
    cwd_filter = str(Path(cwd).resolve()) if cwd is not None else None
    kind_f = kind.strip().lower() if isinstance(kind, str) and kind.strip() else None
    style_f = style.strip().lower() if isinstance(style, str) and style.strip() else None

    matched: list[MemoryEntry] = []
    for e in entries:
        if kind_f and e.kind.lower() != kind_f:
            continue
        if style_f and (e.style or "").lower() != style_f and str(e.config.get("render_style", "")).lower() != style_f:
            continue
        if cwd_filter and e.cwd != cwd_filter:
            continue
        if existing_only and not e.file_exists:
            continue
        if q:
            hay = " ".join([
                e.id, e.takeaway, e.output_path, e.style or "", e.journal or "",
                " ".join(e.panel_kinds), json.dumps(e.config, ensure_ascii=False),
            ]).lower()
            if q not in hay:
                continue
        matched.append(e)
        if len(matched) >= max(1, int(limit)):
            break
    return matched


def last(
    *,
    kind: str | None = None,
    style: str | None = None,
    cwd: str | Path | None = None,
    existing_only: bool = False,
    path: str | Path | None = None,
    home: Path | None = None,
) -> MemoryEntry | None:
    """Return the single most recently rendered figure matching the optional filters."""
    hits = recent(1, kind=kind, style=style, cwd=cwd, existing_only=existing_only, path=path, home=home)
    return hits[0] if hits else None


def get(
    entry_id: str,
    *,
    path: str | Path | None = None,
    home: Path | None = None,
) -> MemoryEntry | None:
    """Look up a recorded figure by exact ID, ID prefix, ``'last'``, or negative offset (``'-1'``, ``'-2'``)."""
    key = entry_id.strip()
    if not key:
        return None
    target = memory_path(home=home, path=path)
    entries = _read_entries_raw(target)
    if not entries:
        return None
    if key.lower() == "last":
        return entries[-1]
    if key.startswith("-") and key[1:].isdigit():
        idx = int(key)
        return entries[idx] if -len(entries) <= idx < 0 else None
    for e in reversed(entries):
        if e.id == key or e.id.startswith(key):
            return e
    return None


def clear(*, path: str | Path | None = None, home: Path | None = None) -> int:
    """Clear all entries from mint memory, returning the number of removed entries."""
    target = memory_path(home=home, path=path)
    count = len(_read_entries_raw(target))
    if target.exists():
        _write_entries_atomic([], target)
    return count


def prune(keep: int = 50, *, path: str | Path | None = None, home: Path | None = None) -> int:
    """Trim mint memory to at most ``keep`` newest entries, returning how many were removed."""
    target = memory_path(home=home, path=path)
    entries = _read_entries_raw(target)
    keep_n = max(0, int(keep))
    removed = max(0, len(entries) - keep_n)
    if removed > 0:
        _write_entries_atomic(entries[-keep_n:] if keep_n else [], target)
    return removed
