"""Tamper-resistant, agent-configurable TOML preferences for the ``mint`` ecosystem.

Configuration lives in pure TOML (parsed exclusively with stdlib ``tomllib`` — never
YAML, pickle, or Python execution) and applies across ``mintfig``, ``mintmatter``, and
``mintchip`` whenever a caller omits an explicit argument.

Resolution order (highest precedence first):
1. Explicit caller arguments (always win).
2. Environment variables (``MINTFIG_STYLE``, ``MINTFIG_PALETTE``, ``MINT_FAVORITE``).
3. Nearest project config walking up from ``cwd``: ``mint.toml``, ``.mint/config.toml``,
   or ``[tool.mint]`` / ``[tool.mintfig]`` in ``pyproject.toml``.
4. User config: ``$MINT_CONFIG`` (when set) or ``$XDG_CONFIG_HOME/mint/config.toml``
   (default ``~/.config/mint/config.toml``).
5. Built-in safe defaults.

Security model (configs may be tampered with outside the user's or agent's control):
- **No code execution / no rcParams injection:** Only an explicit allowlist of safe
  presentation fields is accepted. Arbitrary Matplotlib ``rcParams`` (e.g. LaTeX
  preambles, backends, executable paths) are never accepted.
- **No free-form text / prompt-injection resistance:** Every string field is constrained
  to a strict enum, a ``#RRGGBB`` hex color, an IUPAC element tag, or an alphanumeric
  preset slug. Warning messages never echo raw untrusted values.
- **Filesystem hardening:** Regular files only (``O_NOFOLLOW`` rejects symlinks, FIFOs,
  and device nodes), 64 KiB hard size cap, nesting/key-count caps, world-writable files
  rejected on POSIX, and user configs must be owned by the current UID.
- **Atomic writes:** Agent mutations validate strictly before writing via an exclusive
  ``0o600`` temporary file + ``os.replace``.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "MAX_CONFIG_BYTES",
    "ConfigError",
    "ConfigReport",
    "ConfigWarning",
    "apply_favorite",
    "delete_favorite",
    "dump_toml",
    "get_preference",
    "load_config",
    "reset_config",
    "resolve_config_path",
    "save_config",
    "schema_summary",
    "set_favorite",
    "set_preference",
    "unset_preference",
    "validate_config_data",
    "validate_config_file",
]

CONFIG_SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 65_536  # 64 KiB hard cap against DoS / TOML bombs
MAX_NESTING_DEPTH = 4
MAX_TOTAL_KEYS = 200
MAX_FAVORITES = 16
MAX_ATOM_COLORS = 64

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_ATOM_TAG_RE = re.compile(r"^[A-Z][a-z]?(?:_[a-z0-9]{1,12})?$")
_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")

# Standard IUPAC element symbols (Z=1..118) for strict atom_colors validation.
_IUPAC_ELEMENTS: frozenset[str] = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
})

_DENSITY_CHOICES = frozenset({"standard", "compact", "presentation"})
_WIDTH_PRESETS = frozenset({
    "chat", "slide", "single", "mid", "double", "full", "two_thirds", "half", "third",
})
_FORMAT_CHOICES = frozenset({"png", "svg", "pdf", "html"})
_JOURNAL_CHOICES = frozenset({
    "nature", "nature_materials", "nature_energy", "nature_catalysis", "npg",
    "science", "cell", "pnas", "neurips",
    "acs", "jacs", "chem_mater", "acs_nano",
    "wiley", "adv_mater", "angew", "am",
    "rsc", "ees", "chem_sci",
    "aps", "prb", "prl",
    "slide_16x9", "slide_4x3", "keynote", "powerpoint", "beamer", "screen",
})
_COLUMNS_CHOICES = frozenset({"single", "mid", "double", "full", "two_thirds", "half", "third"})
_MODE_CHOICES = frozenset({"explain", "manuscript"})
_RENDER_STYLE_CHOICES = frozenset({
    "vesta", "chimerax", "cpk", "ink", "ink_wash", "stipple", "patent", "risograph", "starlight", "clay",
})
_MOLECULE_STYLE_CHOICES = frozenset({
    "acs", "ink", "ink_wash", "stipple", "patent", "risograph", "starlight",
})
_COLOR_MODE_CHOICES = frozenset({"editorial", "mono"})
_AROMATIC_STYLE_CHOICES = frozenset({"kekule", "circle"})
_ANIM_FORMAT_CHOICES = frozenset({"gif", "webp", "apng", "mp4", "webm", "html"})
_ANIM_PALETTE_CHOICES = frozenset({"global", "per_frame"})
_ANIM_DITHER_CHOICES = frozenset({"none", "bayer", "floyd_steinberg"})
_CHIP_THEME_CHOICES = frozenset({"mint", "mint_dark", "mono", "plain"})
_CHIP_FORMAT_CHOICES = frozenset({"text", "ansi", "md", "svg", "html"})

# Fallback theme/palette sets when themes.py has not been imported yet (kept in sync).
_BUILTIN_STYLES: frozenset[str] = frozenset({
    "prism", "folio", "nordic", "obsidian", "monograph", "mintfig", "mint", "pine",
    "botanical", "editorial", "paper", "bold", "dark", "mono", "sketch", "ink_paper", "starlight", "fieldnotes",
    # aliases
    "default", "mint_dark", "npg", "npg_clean", "npg_editorial", "pine_obsidian",
    "ivory", "newspaper", "warm", "print", "hand_drawn", "ink", "drafting", "graphless",
    "celestial", "constellation", "luminous", "field_notes", "notebook", "tufte",
})
_BUILTIN_PALETTES: frozenset[str] = frozenset({
    "default", "okabe_ito", "tol", "earth", "ocean", "berry",
    "mint", "spearmint", "matcha", "glacier", "mineral",
})

# Flat shorthand keys allowed inside [favorites.<name>] and mapped to their section.
_FAVORITE_SHORTHAND: dict[str, tuple[str, str]] = {
    "style": ("defaults", "style"),
    "palette": ("defaults", "palette"),
    "density": ("defaults", "density"),
    "width": ("defaults", "width"),
    "dpi": ("defaults", "dpi"),
    "strict_claims": ("defaults", "strict_claims"),
    "format": ("defaults", "format"),
    "journal": ("journal", "default"),
    "columns": ("journal", "columns"),
    "mode": ("journal", "mode"),
    "render_style": ("matter", "render_style"),
    "molecule_style": ("matter", "molecule_style"),
    "color_mode": ("matter", "color_mode"),
    "aromatic_style": ("matter", "aromatic_style"),
    "show_cell": ("matter", "show_cell"),
    "show_axes": ("matter", "show_axes"),
    "radius_scale": ("matter", "radius_scale"),
    "bond_radius": ("matter", "bond_radius"),
    "ao_strength": ("matter", "ao_strength"),
    "shadow_strength": ("matter", "shadow_strength"),
    "silhouette_strength": ("matter", "silhouette_strength"),
    "perspective": ("matter", "perspective"),
    "atom_colors": ("matter", "atom_colors"),
    "animation_format": ("animation", "format"),
    "fps": ("animation", "fps"),
    "frames": ("animation", "frames"),
    "chip_theme": ("chip", "theme"),
    "chip_matrix": ("chip", "matrix"),
}

_SECTIONS = ("defaults", "journal", "matter", "animation", "chip")


class ConfigError(ValueError):
    """Raised when strict config loading/validation or writing fails."""


@dataclass(frozen=True)
class ConfigWarning:
    """A sanitized, prompt-injection-safe diagnostic from config loading/validation."""

    code: str
    path: str
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "path": self.path,
            "field": self.field,
            "message": self.message,
        }


@dataclass(frozen=True)
class ConfigReport:
    """Resolved mint configuration plus provenance, SHA-256 digests, and security warnings."""

    schema_version: int = CONFIG_SCHEMA_VERSION
    defaults: dict[str, Any] = field(default_factory=dict)
    journal: dict[str, Any] = field(default_factory=dict)
    matter: dict[str, Any] = field(default_factory=dict)
    animation: dict[str, Any] = field(default_factory=dict)
    chip: dict[str, Any] = field(default_factory=dict)
    favorites: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources: tuple[dict[str, str], ...] = ()
    warnings: tuple[ConfigWarning, ...] = ()

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Read a dotted key such as ``'defaults.style'`` or ``'matter.render_style'``."""
        parts = dotted_key.split(".")
        if len(parts) < 2:
            return default
        section_name = parts[0]
        section_map: dict[str, dict[str, Any]] = {
            "defaults": self.defaults,
            "journal": self.journal,
            "matter": self.matter,
            "animation": self.animation,
            "chip": self.chip,
            "favorites": self.favorites,
        }
        cur: Any = section_map.get(section_name)
        if cur is None:
            return default
        for part in parts[1:]:
            if not isinstance(cur, Mapping) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the resolved configuration."""
        out: dict[str, Any] = {"schema_version": self.schema_version}
        for sec in _SECTIONS:
            val = getattr(self, sec)
            if val:
                out[sec] = _deep_copy_plain(val)
        if self.favorites:
            out["favorites"] = _deep_copy_plain(self.favorites)
        return out

    def diagnostics(self) -> dict[str, Any]:
        """Return full config plus provenance hashes and sanitized warnings."""
        return {
            "config": self.to_dict(),
            "sources": [dict(s) for s in self.sources],
            "warnings": [w.to_dict() for w in self.warnings],
            "valid": len(self.warnings) == 0,
        }


def _deep_copy_plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _deep_copy_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_plain(v) for v in obj]
    return obj


def _known_styles() -> frozenset[str]:
    """Return all currently registered theme names and aliases without eagerly loading mpl."""
    import sys

    mod = sys.modules.get("mintfig.themes")
    if mod is not None:
        themes = getattr(mod, "THEMES", {})
        aliases = getattr(mod, "THEME_ALIASES", {})
        return _BUILTIN_STYLES | frozenset(themes) | frozenset(aliases)
    return _BUILTIN_STYLES


def _known_palettes() -> frozenset[str]:
    import sys

    mod = sys.modules.get("mintfig.themes")
    if mod is not None:
        palettes = getattr(mod, "EXPLAIN_PALETTES", {})
        return _BUILTIN_PALETTES | frozenset(palettes)
    return _BUILTIN_PALETTES


def _sanitize_field_name(name: Any) -> str:
    """Return a safe display label for a key without echoing untrusted payloads."""
    if not isinstance(name, str):
        return "<non-string-key>"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "", name)[:40]
    return cleaned or "<invalid-key>"


def _check_string_safe(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    if len(val) > 64 or _FORBIDDEN_CHARS_RE.search(val):
        return None
    return val.strip()


def _check_slug(val: Any) -> str | None:
    s = _check_string_safe(val)
    if s is None:
        return None
    low = s.lower().replace("-", "_").replace(" ", "_")
    return low if _SLUG_RE.match(low) else None


def _check_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _check_int_range(val: Any, lo: int, hi: int) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val if lo <= val <= hi else None


def _check_float_range(val: Any, lo: float, hi: float) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or not (lo <= f <= hi):
        return None
    return f


def _check_enum(val: Any, allowed: frozenset[str]) -> str | None:
    s = _check_slug(val)
    if s is None or s not in allowed:
        return None
    return s


def _check_width(val: Any) -> str | float | None:
    if isinstance(val, str):
        return _check_enum(val, _WIDTH_PRESETS)
    return _check_float_range(val, 40.0, 500.0)


def _check_atom_colors(
    val: Any,
    source_path: str,
    prefix: str,
    warnings: list[ConfigWarning],
) -> dict[str, str]:
    if not isinstance(val, Mapping):
        warnings.append(ConfigWarning(
            "invalid_type", source_path, prefix,
            f"{prefix} must be a mapping of IUPAC element symbols to #RRGGBB hex colors.",
        ))
        return {}
    out: dict[str, str] = {}
    for k, v in val.items():
        if len(out) >= MAX_ATOM_COLORS:
            warnings.append(ConfigWarning(
                "limit_exceeded", source_path, prefix,
                f"{prefix} exceeds maximum of {MAX_ATOM_COLORS} entries; remaining ignored.",
            ))
            break
        ks = _check_string_safe(k)
        vs = _check_string_safe(v)
        if ks is None or not _ATOM_TAG_RE.match(ks) or ks.split("_", 1)[0] not in _IUPAC_ELEMENTS:
            warnings.append(ConfigWarning(
                "invalid_key", source_path, f"{prefix}.{_sanitize_field_name(k)}",
                "Rejected invalid element key in atom_colors.",
            ))
            continue
        if vs is None or not _HEX_RE.match(vs):
            warnings.append(ConfigWarning(
                "invalid_value", source_path, f"{prefix}.{ks}",
                "atom_colors values must be strict 6-digit hex colors (#RRGGBB).",
            ))
            continue
        out[ks] = vs.upper()
    return out


def _validate_section(
    section: str,
    raw: Any,
    source_path: str,
    warnings: list[ConfigWarning],
    *,
    prefix: str | None = None,
) -> dict[str, Any]:
    loc = prefix or section
    if not isinstance(raw, Mapping):
        warnings.append(ConfigWarning(
            "invalid_type", source_path, loc, f"[{loc}] must be a TOML table.",
        ))
        return {}

    styles = _known_styles()
    palettes = _known_palettes()
    validators: dict[str, dict[str, Any]] = {
        "defaults": {
            "style": lambda v: _check_enum(v, styles),
            "palette": lambda v: _check_enum(v, palettes),
            "density": lambda v: _check_enum(v, _DENSITY_CHOICES),
            "width": _check_width,
            "dpi": lambda v: _check_int_range(v, 72, 1200),
            "strict_claims": _check_bool,
            "format": lambda v: _check_enum(v, _FORMAT_CHOICES),
            "favorite": _check_slug,
        },
        "journal": {
            "default": lambda v: _check_enum(v, _JOURNAL_CHOICES),
            "columns": lambda v: _check_enum(v, _COLUMNS_CHOICES),
            "mode": lambda v: _check_enum(v, _MODE_CHOICES),
        },
        "matter": {
            "render_style": lambda v: _check_enum(v, _RENDER_STYLE_CHOICES),
            "molecule_style": lambda v: _check_enum(v, _MOLECULE_STYLE_CHOICES),
            "color_mode": lambda v: _check_enum(v, _COLOR_MODE_CHOICES),
            "aromatic_style": lambda v: _check_enum(v, _AROMATIC_STYLE_CHOICES),
            "show_cell": _check_bool,
            "show_axes": _check_bool,
            "radius_scale": lambda v: _check_float_range(v, 0.2, 2.0),
            "bond_radius": lambda v: _check_float_range(v, 0.02, 0.4),
            "ao_strength": lambda v: _check_float_range(v, 0.0, 1.0),
            "shadow_strength": lambda v: _check_float_range(v, 0.0, 1.0),
            "silhouette_strength": lambda v: _check_float_range(v, 0.0, 1.0),
            "perspective": lambda v: _check_float_range(v, 0.0, 0.9),
        },
        "animation": {
            "format": lambda v: _check_enum(v, _ANIM_FORMAT_CHOICES),
            "fps": lambda v: _check_int_range(v, 5, 60),
            "frames": lambda v: _check_int_range(v, 12, 360),
            "size_px": lambda v: _check_int_range(v, 128, 2048),
            "supersample": lambda v: _check_int_range(v, 1, 3),
            "palette_mode": lambda v: _check_enum(v, _ANIM_PALETTE_CHOICES),
            "dither": lambda v: _check_enum(v, _ANIM_DITHER_CHOICES),
        },
        "chip": {
            "theme": lambda v: _check_enum(v, _CHIP_THEME_CHOICES),
            "matrix": _check_bool,
            "format": lambda v: _check_enum(v, _CHIP_FORMAT_CHOICES),
        },
    }

    sec_spec = validators[section]
    out: dict[str, Any] = {}
    for k, v in raw.items():
        k_safe = _sanitize_field_name(k)
        if section == "matter" and k == "atom_colors":
            ac = _check_atom_colors(v, source_path, f"{loc}.atom_colors", warnings)
            if ac:
                out["atom_colors"] = ac
            continue
        fn = sec_spec.get(k) if isinstance(k, str) else None
        if fn is None:
            warnings.append(ConfigWarning(
                "unknown_key", source_path, f"{loc}.{k_safe}",
                f"Ignored unsupported key '{k_safe}' in [{loc}].",
            ))
            continue
        parsed = fn(v)
        if parsed is None:
            warnings.append(ConfigWarning(
                "invalid_value", source_path, f"{loc}.{k_safe}",
                f"Rejected invalid value for '{loc}.{k_safe}'.",
            ))
            continue
        out[str(k)] = parsed
    return out


def _count_depth_and_keys(obj: Any, depth: int = 0) -> tuple[int, int]:
    """Return ``(max_depth, total_keys)`` of a parsed TOML structure."""
    if not isinstance(obj, Mapping):
        return depth, 0
    max_d = depth
    total = len(obj)
    for v in obj.values():
        if isinstance(v, Mapping):
            sub_d, sub_k = _count_depth_and_keys(v, depth + 1)
            max_d = max(max_d, sub_d)
            total += sub_k
    return max_d, total


def validate_config_data(
    raw: Any,
    *,
    source_path: str = "<memory>",
    strict: bool = False,
) -> tuple[dict[str, Any], list[ConfigWarning]]:
    """Validate and sanitize a parsed config mapping against the strict mint schema."""
    warnings: list[ConfigWarning] = []
    if not isinstance(raw, Mapping):
        warnings.append(ConfigWarning(
            "invalid_root", source_path, "", "Config root must be a TOML table.",
        ))
        if strict:
            raise ConfigError(warnings[-1].message)
        return {"schema_version": CONFIG_SCHEMA_VERSION}, warnings

    depth, total_keys = _count_depth_and_keys(raw)
    if depth > MAX_NESTING_DEPTH or total_keys > MAX_TOTAL_KEYS:
        warnings.append(ConfigWarning(
            "structure_limit", source_path, "",
            f"Config exceeds structural limits (depth<={MAX_NESTING_DEPTH}, keys<={MAX_TOTAL_KEYS}); rejected.",
        ))
        if strict:
            raise ConfigError(warnings[-1].message)
        return {"schema_version": CONFIG_SCHEMA_VERSION}, warnings

    clean: dict[str, Any] = {"schema_version": CONFIG_SCHEMA_VERSION}

    # Check schema_version when present.
    if "schema_version" in raw:
        sv = raw["schema_version"]
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != CONFIG_SCHEMA_VERSION:
            warnings.append(ConfigWarning(
                "unsupported_schema_version", source_path, "schema_version",
                f"Unsupported schema_version (expected {CONFIG_SCHEMA_VERSION}); rejected file.",
            ))
            if strict:
                raise ConfigError(warnings[-1].message)
            return clean, warnings

    # Allow legacy flat keys from [tool.mintfig] (style, palette) as defaults.*
    legacy_defaults: dict[str, Any] = {}
    for k, v in raw.items():
        if k == "schema_version":
            continue
        if k in _SECTIONS:
            sec_clean = _validate_section(k, v, source_path, warnings)
            if sec_clean:
                clean.setdefault(k, {}).update(sec_clean)
        elif k == "favorites":
            if not isinstance(v, Mapping):
                warnings.append(ConfigWarning(
                    "invalid_type", source_path, "favorites", "[favorites] must be a table of named presets.",
                ))
                continue
            favs: dict[str, dict[str, Any]] = {}
            for fname, fbody in v.items():
                if len(favs) >= MAX_FAVORITES:
                    warnings.append(ConfigWarning(
                        "limit_exceeded", source_path, "favorites",
                        f"Exceeded maximum of {MAX_FAVORITES} favorites; remaining ignored.",
                    ))
                    break
                slug = _check_slug(fname)
                if slug is None:
                    warnings.append(ConfigWarning(
                        "invalid_key", source_path, f"favorites.{_sanitize_field_name(fname)}",
                        "Favorite preset names must be lowercase alphanumeric/underscore slugs (<=32 chars).",
                    ))
                    continue
                if not isinstance(fbody, Mapping):
                    warnings.append(ConfigWarning(
                        "invalid_type", source_path, f"favorites.{slug}",
                        f"[favorites.{slug}] must be a table.",
                    ))
                    continue
                grouped: dict[str, dict[str, Any]] = {}
                for fk, fv in fbody.items():
                    if fk in _SECTIONS and isinstance(fv, Mapping):
                        sub = _validate_section(fk, fv, source_path, warnings, prefix=f"favorites.{slug}.{fk}")
                        if sub:
                            grouped.setdefault(fk, {}).update(sub)
                    elif isinstance(fk, str) and fk in _FAVORITE_SHORTHAND:
                        sec_name, field_name = _FAVORITE_SHORTHAND[fk]
                        sub = _validate_section(
                            sec_name, {field_name: fv}, source_path, warnings, prefix=f"favorites.{slug}",
                        )
                        if sub:
                            grouped.setdefault(sec_name, {}).update(sub)
                    elif fk in _SECTIONS:
                        warnings.append(ConfigWarning(
                            "invalid_type", source_path, f"favorites.{slug}.{fk}",
                            f"[favorites.{slug}.{fk}] must be a TOML table.",
                        ))
                    else:
                        warnings.append(ConfigWarning(
                            "unknown_key", source_path, f"favorites.{slug}.{_sanitize_field_name(fk)}",
                            f"Ignored unsupported key '{_sanitize_field_name(fk)}' in [favorites.{slug}].",
                        ))
                if grouped:
                    favs[slug] = grouped
            if favs:
                clean["favorites"] = favs
        elif k in ("style", "palette", "density", "width", "dpi", "strict_claims", "format", "favorite"):
            legacy_defaults[str(k)] = v
        else:
            k_safe = _sanitize_field_name(k)
            warnings.append(ConfigWarning(
                "unknown_section", source_path, k_safe,
                f"Ignored unsupported top-level key '{k_safe}'.",
            ))

    if legacy_defaults:
        parsed_legacy = _validate_section("defaults", legacy_defaults, source_path, warnings, prefix="defaults")
        if parsed_legacy:
            merged = dict(parsed_legacy)
            merged.update(clean.get("defaults", {}))
            clean["defaults"] = merged

    if strict and warnings:
        raise ConfigError("; ".join(w.message for w in warnings))
    return clean, warnings


def _read_regular_file_bounded(
    path: Path,
    *,
    require_owner: bool = False,
) -> tuple[str | None, str | None, ConfigWarning | None]:
    """Safely open & read a config file with O_NOFOLLOW, size cap, and permission checks.

    Returns ``(raw_text, sha256_hex, warning)``. If rejected for security or I/O reasons,
    ``raw_text`` is ``None`` and ``warning`` describes the sanitized reason.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        # ELOOP / ENOTSUP indicates symlink refused by O_NOFOLLOW.
        if path.is_symlink():
            return None, None, ConfigWarning(
                "symlink_rejected", str(path), "",
                "Refused to read symlinked config file for security.",
            )
        return None, None, ConfigWarning(
            "read_error", str(path), "", f"Could not open config file ({exc.__class__.__name__}).",
        )

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, None, ConfigWarning(
                "not_regular_file", str(path), "",
                "Refused to read non-regular config file (FIFO/device/directory).",
            )
        if hasattr(os, "getuid"):
            if st.st_mode & stat.S_IWOTH:
                return None, None, ConfigWarning(
                    "world_writable_rejected", str(path), "",
                    "Refused to load world-writable config file (chmod o-w to trust it).",
                )
            if require_owner and st.st_uid != os.getuid():
                return None, None, ConfigWarning(
                    "untrusted_owner_rejected", str(path), "",
                    "Refused to load user config file not owned by the current user.",
                )
        if st.st_size > MAX_CONFIG_BYTES:
            return None, None, ConfigWarning(
                "file_too_large", str(path), "",
                f"Refused to load config file larger than {MAX_CONFIG_BYTES} bytes.",
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_CONFIG_BYTES:
                return None, None, ConfigWarning(
                    "file_too_large", str(path), "",
                    f"Refused to load config file larger than {MAX_CONFIG_BYTES} bytes.",
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    finally:
        os.close(fd)

    if b"\x00" in raw_bytes:
        return None, None, ConfigWarning(
            "binary_content_rejected", str(path), "",
            "Refused to parse config file containing NUL bytes.",
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None, None, ConfigWarning(
            "invalid_encoding", str(path), "", "Config file is not valid UTF-8.",
        )
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return text, digest, None


def _parse_toml_text(
    text: str,
    source_path: str,
    *,
    pyproject_mode: bool = False,
) -> tuple[dict[str, Any] | None, ConfigWarning | None]:
    if tomllib is None:  # pragma: no cover
        return None, ConfigWarning(
            "toml_unavailable", source_path, "",
            "No TOML parser available (Python 3.11+ tomllib or tomli required).",
        )
    try:
        parsed = tomllib.loads(text)
    except ValueError:
        return None, ConfigWarning(
            "parse_error", source_path, "", "Config file contains invalid TOML syntax.",
        )
    if not isinstance(parsed, dict):
        return None, ConfigWarning("parse_error", source_path, "", "TOML root is not a table.")
    if pyproject_mode:
        tool = parsed.get("tool")
        if not isinstance(tool, dict):
            return None, None
        merged: dict[str, Any] = {}
        # Support both [tool.mintfig] (legacy) and [tool.mint] (canonical, overrides mintfig).
        for key in ("mintfig", "mint"):
            sub = tool.get(key)
            if isinstance(sub, dict):
                merged = _deep_merge(merged, sub)
        return (merged if merged else None), None
    return parsed, None


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = _deep_copy_plain(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = _deep_copy_plain(v)
    return out


def _user_config_path(home: Path | None = None) -> Path:
    env_cfg = os.environ.get("MINT_CONFIG", "").strip()
    if env_cfg and home is None:
        return Path(env_cfg).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg and home is None and Path(xdg).is_absolute():
        return Path(xdg) / "mint" / "config.toml"
    base_home = home if home is not None else Path.home()
    return base_home / ".config" / "mint" / "config.toml"


def _discover_project_configs(cwd: Path | None = None, *, home: Path | None = None) -> list[tuple[Path, bool]]:
    """Find project-level config file walking up from ``cwd``, stopping at home/root.

    Returns a list of ``(path, is_pyproject)`` in lowest-to-highest precedence order.
    """
    start = (cwd if cwd is not None else Path.cwd()).resolve()
    if start.is_file():
        start = start.parent
    stop_dir = (home if home is not None else Path.home()).resolve()

    for directory in (start, *start.parents):
        found: list[tuple[Path, bool]] = []
        pyproj = directory / "pyproject.toml"
        if pyproj.exists() or pyproj.is_symlink():
            found.append((pyproj, True))
        dot_cfg = directory / ".mint" / "config.toml"
        if dot_cfg.exists() or dot_cfg.is_symlink():
            found.append((dot_cfg, False))
        root_cfg = directory / "mint.toml"
        if root_cfg.exists() or root_cfg.is_symlink():
            found.append((root_cfg, False))
        if found:
            return found
        if directory == stop_dir:
            break
    return []


def resolve_config_path(
    *,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
) -> Path:
    """Return the canonical target config path for ``scope='user'`` or ``scope='project'``."""
    if scope == "user":
        return _user_config_path(home=home)
    if scope == "project":
        base = (cwd if cwd is not None else Path.cwd()).resolve()
        if base.is_file():
            base = base.parent
        return base / "mint.toml"
    raise ConfigError(f"Unknown config scope {scope!r}. Use 'user' or 'project'.")


def validate_config_file(
    path: str | Path,
    *,
    strict: bool = False,
    require_owner: bool = False,
) -> ConfigReport:
    """Read and validate a single TOML config file, returning a :class:`ConfigReport`."""
    p = Path(path)
    text, digest, read_warn = _read_regular_file_bounded(p, require_owner=require_owner)
    if read_warn is not None or text is None:
        warn = read_warn or ConfigWarning("read_error", str(p), "", "Could not read config file.")
        if strict:
            raise ConfigError(warn.message)
        return ConfigReport(warnings=(warn,))
    raw, parse_warn = _parse_toml_text(text, str(p), pyproject_mode=(p.name == "pyproject.toml"))
    if parse_warn is not None:
        if strict:
            raise ConfigError(parse_warn.message)
        return ConfigReport(warnings=(parse_warn,))
    if raw is None:
        return ConfigReport(sources=({"path": str(p), "sha256": digest or "", "scope": "explicit"},))
    clean, warnings = validate_config_data(raw, source_path=str(p), strict=strict)
    return ConfigReport(
        schema_version=CONFIG_SCHEMA_VERSION,
        defaults=clean.get("defaults", {}),
        journal=clean.get("journal", {}),
        matter=clean.get("matter", {}),
        animation=clean.get("animation", {}),
        chip=clean.get("chip", {}),
        favorites=clean.get("favorites", {}),
        sources=({"path": str(p), "sha256": digest or "", "scope": "explicit"},),
        warnings=tuple(warnings),
    )


def load_config(
    *,
    cwd: Path | None = None,
    home: Path | None = None,
    include_env: bool = True,
    include_project: bool = True,
    strict: bool = False,
) -> ConfigReport:
    """Load, verify, and merge user, project, and environment mint configuration."""
    merged: dict[str, Any] = {sec: {} for sec in _SECTIONS}
    merged["favorites"] = {}
    sources: list[dict[str, str]] = []
    warnings: list[ConfigWarning] = []

    def _ingest(path: Path, *, scope: str, is_pyproject: bool, require_owner: bool) -> None:
        if not path.exists() and not path.is_symlink():
            return
        text, digest, read_warn = _read_regular_file_bounded(path, require_owner=require_owner)
        if read_warn is not None or text is None:
            if read_warn is not None:
                warnings.append(read_warn)
                if strict:
                    raise ConfigError(read_warn.message)
            return
        raw, parse_warn = _parse_toml_text(text, str(path), pyproject_mode=is_pyproject)
        if parse_warn is not None:
            warnings.append(parse_warn)
            if strict:
                raise ConfigError(parse_warn.message)
            return
        if raw is None:
            return
        clean, val_warns = validate_config_data(raw, source_path=str(path), strict=strict)
        warnings.extend(val_warns)
        sources.append({"path": str(path), "sha256": digest or "", "scope": scope})
        for sec in (*_SECTIONS, "favorites"):
            if sec in clean:
                merged[sec] = _deep_merge(merged[sec], clean[sec])

    # 1. User global config
    user_path = _user_config_path(home=home)
    _ingest(user_path, scope="user", is_pyproject=False, require_owner=True)

    # 2. Project config(s)
    if include_project:
        for proj_path, is_pyproj in _discover_project_configs(cwd=cwd, home=home):
            _ingest(proj_path, scope="project", is_pyproject=is_pyproj, require_owner=False)

    # 3. Apply active favorite preset (if set via config or MINT_FAVORITE) beneath explicit keys
    env_fav = os.environ.get("MINT_FAVORITE", "").strip() if include_env else ""
    active_fav = _check_slug(env_fav) if env_fav else merged["defaults"].get("favorite")
    if active_fav and active_fav in merged["favorites"]:
        fav_body = merged["favorites"][active_fav]
        for sec in _SECTIONS:
            if sec in fav_body:
                # Favorite acts as a layer beneath explicit section overrides unless chosen by env.
                if env_fav:
                    merged[sec] = _deep_merge(merged[sec], fav_body[sec])
                else:
                    merged[sec] = _deep_merge(fav_body[sec], merged[sec])

    # 4. Environment overrides (highest precedence before explicit call args)
    if include_env:
        env_style = os.environ.get("MINTFIG_STYLE", "").strip()
        if env_style:
            valid = _check_enum(env_style, _known_styles())
            if valid is not None:
                merged["defaults"]["style"] = valid
                sources.append({"path": "env:MINTFIG_STYLE", "sha256": "", "scope": "env"})
            else:
                warnings.append(ConfigWarning(
                    "invalid_env", "env:MINTFIG_STYLE", "defaults.style",
                    "Ignored unrecognized MINTFIG_STYLE environment value.",
                ))
        env_pal = os.environ.get("MINTFIG_PALETTE", "").strip()
        if env_pal:
            valid = _check_enum(env_pal, _known_palettes())
            if valid is not None:
                merged["defaults"]["palette"] = valid
                sources.append({"path": "env:MINTFIG_PALETTE", "sha256": "", "scope": "env"})
            else:
                warnings.append(ConfigWarning(
                    "invalid_env", "env:MINTFIG_PALETTE", "defaults.palette",
                    "Ignored unrecognized MINTFIG_PALETTE environment value.",
                ))

    return ConfigReport(
        schema_version=CONFIG_SCHEMA_VERSION,
        defaults=merged["defaults"],
        journal=merged["journal"],
        matter=merged["matter"],
        animation=merged["animation"],
        chip=merged["chip"],
        favorites=merged["favorites"],
        sources=tuple(sources),
        warnings=tuple(warnings),
    )


def get_preference(
    dotted_key: str,
    default: Any = None,
    *,
    cwd: Path | None = None,
    home: Path | None = None,
) -> Any:
    """Read a single resolved preference key (e.g. ``'matter.render_style'``)."""
    return load_config(cwd=cwd, home=home).get(dotted_key, default)


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:g}"
    if isinstance(val, str):
        if _FORBIDDEN_CHARS_RE.search(val):
            raise ConfigError("Refused to serialize string containing forbidden control characters.")
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    raise ConfigError(f"Unsupported TOML value type: {type(val).__name__}")


def dump_toml(data: Mapping[str, Any]) -> str:
    """Validate and serialize a mint configuration mapping into clean, deterministic TOML."""
    clean, _ = validate_config_data(data, source_path="<serialize>", strict=True)
    lines: list[str] = [
        "# mint configuration (mintfig / mintmatter / mintchip)",
        "# Strictly validated TOML schema — safe for human and agent editing.",
        f"schema_version = {CONFIG_SCHEMA_VERSION}",
    ]

    for sec in _SECTIONS:
        body = clean.get(sec)
        if not body:
            continue
        lines.append("")
        lines.append(f"[{sec}]")
        subtables: list[tuple[str, Mapping[str, Any]]] = []
        for k in sorted(body):
            v = body[k]
            if isinstance(v, Mapping):
                subtables.append((k, v))
            else:
                lines.append(f"{k} = {_format_toml_value(v)}")
        for sub_k, sub_map in subtables:
            lines.append("")
            lines.append(f"[{sec}.{sub_k}]")
            for mk in sorted(sub_map):
                lines.append(f"{mk} = {_format_toml_value(sub_map[mk])}")

    favs = clean.get("favorites")
    if favs:
        for fname in sorted(favs):
            fbody = favs[fname]
            for sec in sorted(fbody):
                sec_map = fbody[sec]
                if not sec_map:
                    continue
                lines.append("")
                lines.append(f"[favorites.{fname}.{sec}]")
                subtables = []
                for k in sorted(sec_map):
                    v = sec_map[k]
                    if isinstance(v, Mapping):
                        subtables.append((k, v))
                    else:
                        lines.append(f"{k} = {_format_toml_value(v)}")
                for sub_k, sub_map in subtables:
                    lines.append("")
                    lines.append(f"[favorites.{fname}.{sec}.{sub_k}]")
                    for mk in sorted(sub_map):
                        lines.append(f"{mk} = {_format_toml_value(sub_map[mk])}")

    return "\n".join(lines) + "\n"


def save_config(data: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and atomically write a mint TOML config file with ``0o600`` permissions."""
    target = Path(path)
    if target.is_symlink():
        raise ConfigError(f"Refused to overwrite symlinked config target: {target}")
    if target.parent.is_symlink():
        raise ConfigError(f"Refused to write config inside symlinked directory: {target.parent}")

    toml_text = dump_toml(data)
    raw_bytes = toml_text.encode("utf-8")
    if len(raw_bytes) > MAX_CONFIG_BYTES:
        raise ConfigError(f"Serialized config exceeds {MAX_CONFIG_BYTES} bytes.")

    target.parent.mkdir(parents=True, exist_ok=True)
    # Create temporary file in the same directory with exclusive 0o600 permissions.
    fd, tmp_name = tempfile.mkstemp(prefix=".mint-cfg-", suffix=".tmp", dir=os.fspath(target.parent))
    tmp_path = Path(tmp_name)
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        os.write(fd, raw_bytes)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        if target.is_symlink():
            raise ConfigError(f"Refused to overwrite symlinked config target: {target}")
        os.replace(tmp_path, target)
    except Exception:
        if fd >= 0:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _load_single_editable(path: Path) -> dict[str, Any]:
    if not path.exists() and not path.is_symlink():
        return {"schema_version": CONFIG_SCHEMA_VERSION}
    rep = validate_config_file(path, strict=True)
    return rep.to_dict()


def _coerce_cli_value(dotted_key: str, value: Any) -> Any:
    """Coerce string CLI values for boolean/int/float fields when setting via CLI/agent."""
    if not isinstance(value, str):
        return value
    s = value.strip()
    bool_keys = {
        "defaults.strict_claims", "matter.show_cell", "matter.show_axes", "chip.matrix",
    }
    int_keys = {"defaults.dpi", "animation.fps", "animation.frames", "animation.size_px", "animation.supersample"}
    float_keys = {
        "matter.radius_scale", "matter.bond_radius", "matter.ao_strength",
        "matter.shadow_strength", "matter.silhouette_strength", "matter.perspective",
    }
    if dotted_key in bool_keys:
        low = s.lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        return value
    if dotted_key in int_keys:
        try:
            return int(s)
        except ValueError:
            return value
    if dotted_key in float_keys:
        try:
            return float(s)
        except ValueError:
            return value
    if dotted_key == "defaults.width":
        try:
            return float(s)
        except ValueError:
            return s
    return s


def set_preference(
    dotted_key: str,
    value: Any,
    *,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Validate and persist a single preference key (e.g. ``'matter.render_style'``, ``'ink'``)."""
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if len(parts) not in (2, 3) or parts[0] not in _SECTIONS:
        raise ConfigError(
            f"Invalid config key {dotted_key!r}. Use '<section>.<key>' where section is one of: {', '.join(_SECTIONS)}."
        )
    target = Path(path) if path is not None else resolve_config_path(scope=scope, cwd=cwd, home=home)
    data = _load_single_editable(target)
    coerced = _coerce_cli_value(dotted_key, value)
    sec = data.setdefault(parts[0], {})
    if len(parts) == 2:
        sec[parts[1]] = coerced
    else:
        sub = sec.setdefault(parts[1], {})
        if not isinstance(sub, dict):
            sub = {}
            sec[parts[1]] = sub
        sub[parts[2]] = coerced
    return save_config(data, target)


def unset_preference(
    dotted_key: str,
    *,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Remove a preference key from the target config file."""
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if len(parts) not in (2, 3) or parts[0] not in _SECTIONS:
        raise ConfigError(f"Invalid config key {dotted_key!r}.")
    target = Path(path) if path is not None else resolve_config_path(scope=scope, cwd=cwd, home=home)
    data = _load_single_editable(target)
    sec = data.get(parts[0])
    if isinstance(sec, dict):
        if len(parts) == 2:
            sec.pop(parts[1], None)
        elif isinstance(sec.get(parts[1]), dict):
            sec[parts[1]].pop(parts[2], None)
            if not sec[parts[1]]:
                sec.pop(parts[1], None)
        if not sec:
            data.pop(parts[0], None)
    return save_config(data, target)


def set_favorite(
    name: str,
    settings: Mapping[str, Any],
    *,
    activate: bool = False,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Create or update a named style favorite preset (e.g. ``'paper_ink'``)."""
    slug = _check_slug(name)
    if slug is None:
        raise ConfigError(f"Invalid favorite name {name!r}: use lowercase letters, digits, '_' or '-'.")
    target = Path(path) if path is not None else resolve_config_path(scope=scope, cwd=cwd, home=home)
    data = _load_single_editable(target)
    favs = data.setdefault("favorites", {})
    favs[slug] = dict(settings)
    if activate:
        data.setdefault("defaults", {})["favorite"] = slug
    return save_config(data, target)


def delete_favorite(
    name: str,
    *,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Delete a named favorite preset from the target config file."""
    slug = _check_slug(name)
    if slug is None:
        raise ConfigError(f"Invalid favorite name {name!r}.")
    target = Path(path) if path is not None else resolve_config_path(scope=scope, cwd=cwd, home=home)
    data = _load_single_editable(target)
    favs = data.get("favorites")
    if isinstance(favs, dict):
        favs.pop(slug, None)
        if not favs:
            data.pop("favorites", None)
    if isinstance(data.get("defaults"), dict) and data["defaults"].get("favorite") == slug:
        data["defaults"].pop("favorite", None)
    return save_config(data, target)


def apply_favorite(
    name: str,
    *,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Activate an existing named favorite preset as ``defaults.favorite``."""
    slug = _check_slug(name)
    if slug is None:
        raise ConfigError(f"Invalid favorite name {name!r}.")
    rep = load_config(cwd=cwd, home=home)
    if slug not in rep.favorites:
        known = ", ".join(sorted(rep.favorites)) or "none"
        raise ConfigError(f"Unknown favorite {slug!r}. Defined favorites: {known}.")
    return set_preference("defaults.favorite", slug, scope=scope, cwd=cwd, home=home, path=path)


def reset_config(
    *,
    scope: str = "user",
    cwd: Path | None = None,
    home: Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Reset the target config file back to a minimal empty schema_version=1 file."""
    target = Path(path) if path is not None else resolve_config_path(scope=scope, cwd=cwd, home=home)
    return save_config({"schema_version": CONFIG_SCHEMA_VERSION}, target)


def schema_summary() -> dict[str, Any]:
    """Return a machine-readable summary of all allowed mint config sections and keys."""
    return {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "max_bytes": MAX_CONFIG_BYTES,
        "sections": {
            "defaults": {
                "style": sorted(_known_styles()),
                "palette": sorted(_known_palettes()),
                "density": sorted(_DENSITY_CHOICES),
                "width": "preset (" + ", ".join(sorted(_WIDTH_PRESETS)) + ") or float mm [40..500]",
                "dpi": "int [72..1200]",
                "strict_claims": "bool",
                "format": sorted(_FORMAT_CHOICES),
                "favorite": "slug of a preset in [favorites.<name>]",
            },
            "journal": {
                "default": sorted(_JOURNAL_CHOICES),
                "columns": sorted(_COLUMNS_CHOICES),
                "mode": sorted(_MODE_CHOICES),
            },
            "matter": {
                "render_style": sorted(_RENDER_STYLE_CHOICES),
                "molecule_style": sorted(_MOLECULE_STYLE_CHOICES),
                "color_mode": sorted(_COLOR_MODE_CHOICES),
                "aromatic_style": sorted(_AROMATIC_STYLE_CHOICES),
                "show_cell": "bool",
                "show_axes": "bool",
                "radius_scale": "float [0.2..2.0]",
                "bond_radius": "float [0.02..0.4]",
                "ao_strength": "float [0.0..1.0]",
                "shadow_strength": "float [0.0..1.0]",
                "silhouette_strength": "float [0.0..1.0]",
                "perspective": "float [0.0..0.9]",
                "atom_colors": "mapping of IUPAC element tag -> #RRGGBB (max 64 entries)",
            },
            "animation": {
                "format": sorted(_ANIM_FORMAT_CHOICES),
                "fps": "int [5..60]",
                "frames": "int [12..360]",
                "size_px": "int [128..2048]",
                "supersample": "int [1..3]",
                "palette_mode": sorted(_ANIM_PALETTE_CHOICES),
                "dither": sorted(_ANIM_DITHER_CHOICES),
            },
            "chip": {
                "theme": sorted(_CHIP_THEME_CHOICES),
                "matrix": "bool",
                "format": sorted(_CHIP_FORMAT_CHOICES),
            },
            "favorites": f"up to {MAX_FAVORITES} named style presets (flat shorthand or per-section tables)",
        },
        "security": [
            "Pure TOML via stdlib tomllib (no YAML, pickle, eval, or code execution).",
            "Strict allowlist schema; no arbitrary Matplotlib rcParams or shell/file paths.",
            "Zero free-form text fields to prevent prompt injection through tampered configs.",
            "O_NOFOLLOW symlink rejection, regular-file check, 64 KiB cap, world-writable rejection.",
            "Atomic 0o600 writes via temporary file + os.replace.",
        ],
    }
