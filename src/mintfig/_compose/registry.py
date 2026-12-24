"""Panel forms: how a spec is read, checked and turned into a :class:`~.engine.Form`."""

from __future__ import annotations

import difflib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .._explain.core import ExplainError
from .engine import Form

__all__ = ["FORMS", "Fields", "FormInfo", "form", "load_array", "load_columns", "num"]

#: Arguments every form takes.
COMMON: dict[str, str] = {
    "title": "short panel title, drawn beside the panel letter",
    "data": "file (.csv .tsv .json .jsonl .npy .npz .png .tif), rows, or {column: [values]}; other arguments may then name its columns",
    "hero": "true gives this panel the largest cell",
    "aspect": "preferred width / height of the panel",
    "legend": "replaces the drafted legend sentence for this panel",
    "note": "a sentence added to this panel's legend",
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
TABLE_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".ndjson"}
MAX_FILE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class FormInfo:
    name: str
    question: str
    args: dict[str, str]
    build: Callable[[Fields], Form]
    required: tuple[str, ...]
    aliases: tuple[str, ...] = ()


FORMS: dict[str, FormInfo] = {}


def form(
    name: str, question: str, args: Mapping[str, str], *, required: Sequence[str] = (), aliases: Sequence[str] = ()
) -> Callable[[Callable[[Fields], Form]], Callable[[Fields], Form]]:
    """Register a panel form. ``args`` documents every argument; anything else is an error."""

    def wrap(fn: Callable[[Fields], Form]) -> Callable[[Fields], Form]:
        info = FormInfo(name, question, dict(args), fn, tuple(required), tuple(aliases))
        FORMS[name] = info
        return fn

    return wrap


def fail(message: str, fix: str, rule: str = "compose_bad_input") -> ExplainError:
    return ExplainError(message, fix_hint=fix, rule=rule)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def _path(value: str, base: Path | None) -> Path:
    p = Path(value).expanduser()
    if not p.is_absolute() and base is not None and (base / p).exists():
        p = base / p
    if not p.is_file():
        raise fail(
            f"Data file {value} does not exist.",
            f"Check the path; relative paths start from {base or Path.cwd()}.",
            "data_file_missing",
        )
    if p.stat().st_size > MAX_FILE_BYTES:
        raise fail(f"{value} is larger than 256 MB.", "Aggregate or downsample it first.", "data_file_too_large")
    return p


def as_array(values: Iterable[Any]) -> np.ndarray:
    """Numbers as a float array (blank -> NaN); anything else as an object array."""
    if isinstance(values, np.ndarray) and values.dtype.kind in "fiub":
        return values.astype(float)
    items = list(values)
    out = []
    for v in items:
        if v is None or (isinstance(v, str) and v.strip().lower() in {"", "na", "nan", "null", "none"}):
            out.append(math.nan)
        elif isinstance(v, (bool, np.bool_)):
            out.append(float(v))
        else:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                return np.array([("" if x is None else x) if isinstance(x, str) or x is None else str(x) for x in items], dtype=object)
    return np.array(out, float)


def load_columns(source: Any, base: Path | None = None) -> dict[str, np.ndarray]:
    """Columns of a table given as a file, rows, a DataFrame or ``{column: values}``."""
    if isinstance(source, (str, Path)):
        from ..inspect_data import load_table_file

        source = load_table_file(_path(str(source), base))
    if hasattr(source, "columns") and hasattr(source, "to_dict"):
        return {str(c): as_array(source[c].tolist()) for c in source.columns}
    if isinstance(source, Mapping):
        return {str(k): as_array(v) for k, v in source.items()}
    if isinstance(source, Sequence) and source and isinstance(source[0], Mapping):
        names = list(dict.fromkeys(str(k) for row in source for k in row))
        return {n: as_array([row.get(n) for row in source]) for n in names}
    raise fail(
        f"data= could not be read as a table (got {type(source).__name__}).",
        "Pass a CSV/TSV/JSON path, a list of row objects, or {column: [values]}.",
    )


def load_array(source: Any, base: Path | None = None) -> tuple[np.ndarray, list[str] | None, list[str] | None]:
    """A 2-D (or RGB) array with its row and column names when the file has them."""
    if isinstance(source, (str, Path)):
        p = _path(str(source), base)
        suffix = p.suffix.lower()
        if suffix == ".npy":
            return np.asarray(np.load(p, allow_pickle=False), float), None, None
        if suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                key = max(z.files, key=lambda k: z[k].ndim * 1e9 + z[k].size)
                return np.asarray(z[key], float), None, None
        if suffix in IMAGE_SUFFIXES:
            from PIL import Image

            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB") if im.mode in {"RGB", "RGBA", "P", "CMYK", "YCbCr"} else im)
            arr = arr.astype(float) / (255.0 if arr.ndim == 3 else 1.0)
            return arr, None, None
        if suffix in TABLE_SUFFIXES:
            cols = load_columns(source, base)
            return _table_as_matrix(cols)
        raise fail(f"{p.name}: unsupported file type.", "Use .npy, .npz, .csv, .tsv, .png or .tif.")
    if isinstance(source, Mapping):
        return _table_as_matrix({str(k): as_array(v) for k, v in source.items()})
    if isinstance(source, Sequence) and source and isinstance(source[0], Mapping):
        return _table_as_matrix(load_columns(source))
    try:
        arr = np.array([[math.nan if v is None else v for v in row] for row in source] if not isinstance(source, np.ndarray) else source, float)
    except (TypeError, ValueError) as exc:
        raise fail("The values could not be read as a 2-D array.", "Pass a list of equal-length rows of numbers, or a file.") from exc
    if arr.ndim not in (2, 3):
        raise fail(f"Expected a 2-D array, got {arr.ndim} dimension(s).", "Pass a list of rows, or a 2-D .npy file.")
    return arr, None, None


def _table_as_matrix(cols: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str] | None, list[str] | None]:
    text = [k for k, v in cols.items() if v.dtype == object]
    names = [k for k in cols if k not in text]
    if not names:
        raise fail("The table has no numeric columns.", "Give one text column of row names and numeric columns.")
    return np.stack([cols[k] for k in names], axis=1), [str(v) for v in cols[text[0]]] if text else None, names


# --------------------------------------------------------------------------- #
# Reading a spec
# --------------------------------------------------------------------------- #


class Fields:
    """One panel spec being read: columns by name or by guess, and no silent leftovers."""

    def __init__(self, info: FormInfo, spec: Mapping[str, Any], base: Path | None) -> None:
        self.info, self.base = info, base
        self.spec = {k: v for k, v in spec.items() if k != "kind" and v is not None}
        unknown = [k for k in self.spec if k not in info.args and k not in COMMON]
        if unknown:
            valid = [*info.args, *COMMON]
            near = difflib.get_close_matches(unknown[0], valid, n=1)
            raise fail(
                f"{info.name}: unknown argument {', '.join(map(repr, unknown))}.",
                (f"Did you mean {near[0]!r}? " if near else "") + f"Valid arguments: {', '.join(valid)}.",
                "unknown_argument",
            )
        self._table: dict[str, np.ndarray] | None = None

    @property
    def table(self) -> dict[str, np.ndarray]:
        if self._table is None:
            self._table = load_columns(self.spec["data"], self.base) if "data" in self.spec else {}
        return self._table

    def get(self, name: str, default: Any = None) -> Any:
        return self.spec.get(name, default)

    def text(self, name: str, default: str | None = None) -> str | None:
        v = self.spec.get(name, default)
        return None if v is None else str(v)

    def flag(self, name: str, default: bool = False) -> bool:
        return bool(self.spec.get(name, default))

    def choice(self, name: str, options: Sequence[str], default: str) -> str:
        v = str(self.spec.get(name, default)).lower()
        if v not in options:
            raise fail(f"{self.info.name}: {name}={v!r} is not an option.", f"Use one of: {', '.join(options)}.")
        return v

    def guess(self, names: Sequence[str]) -> str | None:
        """The table column whose name matches one of ``names`` (exactly, then loosely)."""
        flat = {_flat(k): k for k in self.table}
        for n in names:
            if _flat(n) in flat:
                return flat[_flat(n)]
        return None

    def column(self, name: str, guesses: Sequence[str] = (), *, need: bool = True, numeric: bool = True) -> np.ndarray | None:
        """The values of ``name``: a list, a column it names, or a column that fits ``guesses``."""
        v = self.spec.get(name)
        if isinstance(v, str):
            if v not in self.table:
                known = ", ".join(self.table) or "none (no data= given)"
                raise fail(f"{self.info.name}: {name}={v!r} is not a column.", f"Columns: {known}.", "unknown_column")
            out = self.table[v]
        elif v is not None:
            out = as_array(v)
        else:
            col = self.guess((name, *guesses)) if "data" in self.spec else None
            if col is None:
                if not need:
                    return None
                extra = f" or a column named like {', '.join(guesses[:4])}" if guesses else ""
                raise fail(
                    f"{self.info.name} needs {name}{extra}.",
                    f"Pass {name}=[...], or data= with {name}=\"<column>\""
                    + (f" (columns: {', '.join(self.table)})." if self.table else "."),
                    "missing_argument",
                )
            out = self.table[col]
        if numeric and out.dtype == object:
            bad = next((x for x in out if _not_number(x)), out[0] if len(out) else "")
            raise fail(f"{self.info.name}: {name} must be numeric, found {bad!r}.", "Point it at a numeric column.")
        return out if numeric else np.array([_label(x) for x in out], dtype=object)

    def name_of(self, arg: str, guesses: Sequence[str] = ()) -> str | None:
        """The column name behind ``arg``, for an axis label nobody gave."""
        v = self.spec.get(arg)
        if isinstance(v, str):
            return v
        return self.guess((arg, *guesses)) if v is None and "data" in self.spec else None

    def groups(self, name: str = "groups") -> dict[str, np.ndarray]:
        """``{name: observations}`` from a mapping, wide columns, or tidy group/value columns."""
        v = self.spec.get(name)
        if isinstance(v, Mapping):
            out = {str(k): as_array(x) for k, x in v.items()}
        elif v is not None:
            raise fail(f"{self.info.name}: {name} must be {{name: [observations]}}.", 'e.g. {"Control": [4.1, 3.9], "Treated": [5.2, 5.6]}.')
        else:
            g = self.column("group", ("condition", "treatment", "genotype", "arm", "class", "cluster", "category", "sample"), need=False, numeric=False)
            if g is not None and len(set(g)) < len(g):
                val = self.column("value", ("y", "measurement", "score", "response", "signal", "intensity"), need=False)
                if val is None:
                    nums = [k for k, c in self.table.items() if c.dtype != object]
                    if len(nums) != 1:
                        raise fail(f"{self.info.name}: which column holds the values?", f'Pass value="<column>" (numeric columns: {", ".join(nums)}).')
                    val = self.table[nums[0]]
                out = {str(k): val[g == k] for k in dict.fromkeys(g)}
            else:
                out = {k: c for k, c in self.table.items() if c.dtype != object}
        out = {k: x[np.isfinite(x)] if x.dtype != object else x for k, x in out.items()}
        bad = [k for k, x in out.items() if x.dtype == object or x.size == 0]
        if not out or bad:
            raise fail(
                f"{self.info.name} needs at least one group of numbers" + (f"; {bad[0]!r} has none." if bad else "."),
                f"Pass {name}={{name: [observations]}}, or data= with group= and value= columns.",
                "missing_argument",
            )
        return out


def _flat(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _not_number(x: Any) -> bool:
    try:
        float(x)
        return False
    except (TypeError, ValueError):
        return True


def _label(x: Any) -> str:
    return str(int(x)) if isinstance(x, (float, np.floating)) and float(x).is_integer() else str(x)


def num(v: float, digits: int = 3) -> str:
    """A number for a sentence: ``digits`` significant figures, a true minus, no exponent noise."""
    if not math.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    mag = math.floor(math.log10(abs(v)))
    if float(v).is_integer() and mag < 6:
        return f"{int(v):,}".replace("-", "−") if mag >= 4 else str(int(v)).replace("-", "−")
    if mag >= 6 or mag < -4:
        from .stats import _SUPER

        mant = v / 10**mag
        return f"{mant:.{digits - 1}f} × 10{str(mag).translate(_SUPER)}".replace("-", "−")
    places = max(0, digits - 1 - mag)
    s = f"{v:,.{places}f}" if abs(v) >= 1e4 else f"{v:.{places}f}"
    if "." in s and places > 1:
        s = s.rstrip("0").rstrip(".")
    return s.replace("-", "−")
