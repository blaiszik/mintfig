"""Structured booktabs-style table form (``mint.table``) for exact lookups and scorecards.

Designed as an independent module so ``explainer.py`` stays modular. Obeys the
same contract as every other ``mint.explain`` form: declarative spec, computed
``facts``, shared entity colours across panels, theme/palette support, and
strict layout/legibility verification.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Rectangle

from ._tabular import extract_table_data

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .explainer import Panel, _Ctx, _Measure, _Sizes
    from .themes import Theme

MAX_TABLE_ROWS = 25
MAX_TABLE_COLS = 8
#: In-cell graphic width (pt at scale 1): the least that still reads, and the most it grows to.
_GRAPHIC_MIN_PT = 16.0
_GRAPHIC_PREF_PT = 44.0
#: Gap between a cell's number and its graphic (pt at scale 1).
_GRAPHIC_GAP_PT = 4.0
_LEADING_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_FOOTNOTE_STRIP = str.maketrans("", "", "¹²³⁴⁵⁶⁷⁸⁹⁰*†‡§")


def _parse_cell_number(val: Any) -> float | None:
    """Parse a leading numeric value from formatted editorial cells like ``'70.9%'`` or ``'31.4%²'``."""
    if _is_missing(val) or isinstance(val, bool):
        return None
    if isinstance(val, numbers.Real):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        # Use the first non-muted line of a multi-line cell
        lines = [ln.strip() for ln in val.split("\n") if ln.strip()]
        primary = next((ln for ln in lines if not ln.startswith("~")), lines[0] if lines else "")
        cleaned = primary.lstrip("~").strip().translate(_FOOTNOTE_STRIP)
        if cleaned in {"-", "\N{EM DASH}", "\N{EN DASH}", "N/A", "n/a", "nan", "NaN"}:
            return None
        cleaned = cleaned.lstrip("$€£").replace(",", "").strip()
        mt = _LEADING_NUM_RE.match(cleaned)
        if mt is None:
            return None
        try:
            f = float(mt.group(0))
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _split_rich_lines(text: str) -> list[tuple[str, bool]]:
    """Split a cell string on ``\\n`` into ``[(display_text, is_muted), ...]``."""
    raw_lines = text.split("\n")
    out: list[tuple[str, bool]] = []
    for ln in raw_lines:
        if ln.startswith("~"):
            out.append((ln[1:], True))
        else:
            out.append((ln, False))
    return out or [("", False)]


def _blend_hex(fg: str, bg: str, alpha: float) -> str:
    """Blend ``alpha * fg + (1 - alpha) * bg`` into a hex colour string."""
    fr, fg_, fb = to_rgb(fg)
    br, bg_, bb = to_rgb(bg)
    return to_hex((
        alpha * fr + (1.0 - alpha) * br,
        alpha * fg_ + (1.0 - alpha) * bg_,
        alpha * fb + (1.0 - alpha) * bb,
    ))


def _is_dark_bg(bg: str) -> bool:
    r, g, b = to_rgb(bg)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.35


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return True
    return bool(isinstance(val, str) and not val.strip())


def _as_float_or_none(val: Any) -> float | None:
    if _is_missing(val) or isinstance(val, bool):
        return None
    if isinstance(val, numbers.Real):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        text = val.strip()
        try:
            f = float(text)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _wrap_header(text: str, max_pt: float, measure: _Measure, size_pt: float) -> str:
    """Wrap a multi-word header onto at most two balanced lines when needed."""
    if "\n" in text or measure.width_pt(text, size_pt) <= max_pt:
        return text
    words = text.split()
    if len(words) < 2:
        return text
    best = text
    best_width = float("inf")
    for idx in range(1, len(words)):
        top = " ".join(words[:idx])
        bot = " ".join(words[idx:])
        w = max(measure.width_pt(top, size_pt), measure.width_pt(bot, size_pt))
        if w < best_width:
            best_width = w
            best = f"{top}\n{bot}"
    return best


def _format_cell_markdown(headers: list[str], aligns: list[str], rows: list[list[str]]) -> str:
    """Render formatted table strings as a clean GitHub-Flavored Markdown table."""
    widths = [
        max(len(headers[c]), *(len(r[c]) for r in rows), 3) for c in range(len(headers))
    ]
    align_sep = {
        "left": lambda w: ":" + "-" * (w - 1),
        "right": lambda w: "-" * (w - 1) + ":",
        "center": lambda w: ":" + "-" * max(1, w - 2) + ":",
    }

    def _pad(val: str, w: int, al: str) -> str:
        if al == "right":
            return val.rjust(w)
        if al == "center":
            return val.center(w)
        return val.ljust(w)

    lines = [
        "| " + " | ".join(_pad(headers[c], widths[c], aligns[c]) for c in range(len(headers))) + " |",
        "| " + " | ".join(align_sep[aligns[c]](widths[c]) for c in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(_pad(row[c], widths[c], aligns[c]) for c in range(len(headers))) + " |"
        )
    return "\n".join(lines)


def table(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[Any]] | Sequence[Sequence[Any]],
    *,
    columns: Sequence[str] | None = None,
    title: str | None = None,
    label: str | None = None,
    unit: str | None = None,
    units: Mapping[str, str] | None = None,
    highlight: str | Sequence[str] | None = None,
    baseline: str | None = None,
    bold_best: bool | str | Mapping[str, str] = False,
    sort: str | None = None,
    align: Mapping[str, str] | None = None,
    fmt: str | Mapping[str, str] | None = None,
    bars: str | Sequence[str] | None = None,
    interval: Mapping[str, Any] | None = None,
    interval_label: str | None = None,
    spark: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    group_by: str | None = None,
    highlight_col: str | None = None,
    highlight_col_color: str | None = None,
    highlight_col_fill: str | None = None,
    row_best: Literal["max", "min"] | Sequence[str] | Mapping[str, str] | None = None,
    row_best_cols: Sequence[str] | None = None,
    row_best_fill: tuple[str, str] | Sequence[str] | None = None,
    sublabel_col: str | None = None,
    grid: Literal["booktabs", "box"] = "booktabs",
) -> Panel:
    """Exact lookup table or multi-metric scorecard with booktabs rules and aligned figures.

    ``rows`` accepts a list of row dicts (``[{"Model": "A", "GPQA": 84.1, ...}]``),
    a pandas DataFrame, a column-oriented dict ``{"Model": [...], "GPQA": [...]}``,
    or a 2-D list paired with ``columns=[...]``.

    - ``highlight`` emphasizes 1–3 rows by column-0 name (sharing colours with
      adjacent chart panels in the same figure).
    - ``baseline`` marks a reference row in ink and states highlighted/best rows
      against it in ``facts``.
    - ``bold_best`` bolds each numeric column's winner: ``True`` / ``"max"``,
      ``"min"``, or ``{col: "max" | "min"}`` for mixed-direction scorecards
      (e.g. ``{"GPQA": "max", "Cost": "min"}``).
    - ``sort`` sorts by a column name (``"col"`` ascending, ``"-col"`` descending).
    - ``units`` attaches per-column units (``{"GPQA": "%", "Cost": "$/M"}``).
    - ``fmt`` sets a global format string or ``{col: fmt_str}``.

    Editorial model-launch and scorecard styling:

    - ``group_by`` suppresses repeated consecutive category text in that column,
      draws stronger category-boundary rules, and leaves intra-group category
      space visually open.
    - ``highlight_col`` wraps a column (header + all body rows) in a full-height
      accent border box (``highlight_col_color`` defaults to ``theme.accent_colors[0]``).
      When ``highlight_col_fill`` is set without ``row_best``, the entire column
      receives that soft fill tint.
    - ``row_best`` compares formatted numeric cells across each row (``"max"``,
      ``"min"``, a per-row sequence, or a ``{row: "max"|"min"}`` mapping) across
      ``row_best_cols``; shades winners with ``row_best_fill`` (featured vs
      competitor tint) and bolds winning cells.
    - ``sublabel_col`` styles a secondary metric/harness label column in muted
      right-aligned ink; cells may also contain ``\\n``-separated rich lines
      where ``~``-prefixed lines render in smaller muted ink.
    - ``grid`` switches between ``"booktabs"`` (default) and ``"box"`` (outer +
      inner hairline cell gridlines).

    Table-graphics (each drawn in the cell beside its number, on one scale per column):

    - ``bars`` names numeric columns that gain a thin bar from zero (both ways when
      the column has negative values).
    - ``interval`` adds a dot-and-whisker: ``{col: {row: (lo, hi)}}``, or
      ``{col: ("lo_col", "hi_col")}`` naming two columns of ``rows`` (then not shown
      as columns). Say what the interval is with ``interval_label=`` ("95% CI").
    - ``spark`` adds sparklines on one shared y range: ``{title: {row: [values]}}``.
      A new title adds a column with the last value beside each line; an existing
      column name draws the sparkline beside that column's number.
    """
    from ._explain.core import (
        _LINE,
        PT_TO_MM,
        ExplainError,
        Panel,
        _bare_axes,
        _baseline_name,
        _diff_with_unit,
        _formatter,
        _interval_issue,
        _is_strict,
        _jsonable,
        _names,
        _plain,
        _range_with_unit,
        _record_adjustment,
        _text_color,
        _with_unit,
    )
    from ._explain.marks import tag

    def _line_mm(pt: float) -> float:
        return pt * _LINE * PT_TO_MM

    all_cols, full_rows = extract_table_data(rows, columns=columns)
    if not all_cols:
        raise ExplainError("table() has no columns.", fix_hint="Pass at least one column.")
    if not full_rows:
        raise ExplainError("table() has no rows.", fix_hint="Pass at least one row.")

    def _cols_hint(cols: Sequence[str]) -> str:
        return f"Use column names from: {', '.join(map(repr, cols))}."

    # Table-graphics arguments: parse their shape first (interval column pairs are hidden).
    iv_spec: dict[str, Any] = {}
    hidden: list[str] = []
    if interval is not None:
        if not isinstance(interval, Mapping) or not interval:
            raise ExplainError(
                "table(interval) must map a column name to its intervals.",
                fix_hint='e.g. interval={"Acc": {"Alpha": (0.71, 0.77)}} or '
                'interval={"Acc": ("Acc lo", "Acc hi")}.',
            )
        for k, v in interval.items():
            ks = str(k)
            if ks not in all_cols:
                raise ExplainError(
                    f"table(interval) names unknown column {ks!r}.", fix_hint=_cols_hint(all_cols[1:])
                )
            if isinstance(v, Mapping):
                iv_spec[ks] = dict(v)
            elif (
                isinstance(v, Sequence)
                and not isinstance(v, (str, bytes))
                and len(v) == 2
                and all(isinstance(x, str) for x in v)
            ):
                pair = (str(v[0]), str(v[1]))
                for nm in pair:
                    if nm not in all_cols or nm in (all_cols[0], ks) or pair[0] == pair[1]:
                        raise ExplainError(
                            f"table(interval[{ks!r}]) names {nm!r} as a bound column.",
                            fix_hint="Name two other columns of rows (low, high). "
                            + _cols_hint([c for c in all_cols[1:] if c != ks]),
                        )
                iv_spec[ks] = pair
                hidden.extend(nm for nm in pair if nm not in hidden)
            else:
                raise ExplainError(
                    f"table(interval[{ks!r}]) must be {{row: (lo, hi)}} or a pair of column names.",
                    fix_hint=f'e.g. interval={{"{ks}": ("{ks} lo", "{ks} hi")}}.',
                )
        clash = [c for c in iv_spec if c in hidden]
        if clash:
            raise ExplainError(
                f"table(interval) uses column {clash[0]!r} both as a value and as a bound.",
                fix_hint="Give each interval its own two bound columns.",
            )

    spark_spec: dict[str, dict[str, list[float | None]]] = {}
    if spark is not None:
        if not isinstance(spark, Mapping) or not spark:
            raise ExplainError(
                "table(spark) must map a column title to {row: [values]}.",
                fix_hint='e.g. spark={"Trend": {"Alpha": [0.61, 0.70, 0.74]}}.',
            )
        for t, series in spark.items():
            ts = str(t)
            if ts == all_cols[0] or ts in hidden:
                raise ExplainError(
                    f"table(spark) cannot draw in column {ts!r}.",
                    fix_hint="Use a new column title, or a numeric column that is shown.",
                )
            if not isinstance(series, Mapping) or not series:
                raise ExplainError(
                    f"table(spark[{ts!r}]) must map row names to lists of values.",
                    fix_hint=f'e.g. spark={{"{ts}": {{"Alpha": [0.61, 0.70, 0.74]}}}}.',
                )
            parsed: dict[str, list[float | None]] = {}
            for rn, vals in series.items():
                if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence):
                    raise ExplainError(
                        f"table(spark[{ts!r}][{rn!r}]) must be a list of numbers.",
                        fix_hint="Pass the series as a list, e.g. [0.61, 0.70, 0.74].",
                    )
                if any(not _is_missing(x) and _as_float_or_none(x) is None for x in vals):
                    raise ExplainError(
                        f"table(spark[{ts!r}][{rn!r}]) has a value that is not a number.",
                        fix_hint="Use numbers, with None for a gap.",
                    )
                pv = [_as_float_or_none(x) for x in vals]
                if sum(x is not None for x in pv) < 2:
                    raise ExplainError(
                        f"table(spark[{ts!r}][{rn!r}]) needs at least two numbers.",
                        fix_hint="A sparkline shows a change: pass two or more values per row.",
                    )
                parsed[str(rn)] = pv
            spark_spec[ts] = parsed

    if bars is None:
        bar_cols: list[str] = []
    elif isinstance(bars, str):
        bar_cols = [bars]
    elif isinstance(bars, Sequence):
        bar_cols = [str(b) for b in bars]
    else:
        raise ExplainError(
            "table(bars) must be a column name or a list of column names.",
            fix_hint=f'e.g. bars="{all_cols[-1]}".',
        )

    # Column limit: shown columns plus new sparkline columns
    visible = [c for c in all_cols if c not in hidden]
    new_spark = [t for t in spark_spec if t not in visible]
    n_shown = len(visible) + len(new_spark)
    if n_shown > MAX_TABLE_COLS:
        if not _is_strict():
            keep = max(1, MAX_TABLE_COLS - len(new_spark))
            visible = visible[:keep]
            new_spark = new_spark[: MAX_TABLE_COLS - len(visible)]
            spark_spec = {t: s for t, s in spark_spec.items() if t in visible or t in new_spark}
            bar_cols = [b for b in bar_cols if b in visible or b not in all_cols]
            iv_spec = {k: v for k, v in iv_spec.items() if k in visible}
            hidden = [nm for v in iv_spec.values() if isinstance(v, tuple) for nm in v]
            _record_adjustment(f"table(): trimmed {n_shown} columns to first {MAX_TABLE_COLS}")
        else:
            raise ExplainError(
                f"table() shows {n_shown} columns (sparkline columns count); beyond "
                f"{MAX_TABLE_COLS} columns a chat table becomes unreadable.",
                fix_hint=f"Keep at most {MAX_TABLE_COLS} columns via columns=[...], or split into two tables.",
                rule="too_many_items",
            )
    spec_cols = [c for c in all_cols if c in visible or c in hidden]
    col_names = all_cols
    raw_rows = full_rows

    # Validate units / align / fmt / bold_best column keys
    unit_map: dict[str, str] = {}
    if units is not None:
        if not isinstance(units, Mapping):
            raise ExplainError(
                "table(units) must be a mapping of column name -> unit.",
                fix_hint='e.g. units={"GPQA": "%", "Cost": "$/M"}.',
            )
        for k, v in units.items():
            ks = str(k)
            if ks not in col_names and ks not in spark_spec:
                raise ExplainError(
                    f"table(units) names unknown column {ks!r}.",
                    fix_hint=f"Use column names from: {', '.join(map(repr, col_names))}.",
                )
            unit_map[ks] = str(v)

    fmt_map: dict[str, str] = {}
    global_fmt: str | None = None
    if isinstance(fmt, str):
        global_fmt = fmt
    elif isinstance(fmt, Mapping):
        for k, v in fmt.items():
            ks = str(k)
            if ks not in col_names and ks not in spark_spec:
                raise ExplainError(
                    f"table(fmt) names unknown column {ks!r}.",
                    fix_hint=f"Use column names from: {', '.join(map(repr, col_names))}.",
                )
            fmt_map[ks] = str(v)
    elif fmt is not None:
        raise ExplainError(
            "table(fmt) must be a format string or a dict of {column: fmt}.",
            fix_hint='e.g. fmt=".1f" or fmt={"Score": ".1f", "Cost": "${:.2f}"}.',
        )

    # Optional sort before row-limit trimming so top rows are kept
    if sort is not None:
        if not isinstance(sort, str) or not sort.strip():
            raise ExplainError(
                "table(sort) must be a column name (prefix '-' for descending).",
                fix_hint=f'e.g. sort="-{col_names[-1]}" or sort="{col_names[0]}".',
            )
        desc = sort.startswith("-")
        sort_col = sort[1:] if desc else sort
        if sort_col not in col_names:
            raise ExplainError(
                f"table(sort={sort!r}) names unknown column {sort_col!r}.",
                fix_hint=f"Use a column from: {', '.join(map(repr, col_names))} (prefix '-' for descending).",
            )
        cidx = col_names.index(sort_col)
        col_nums = [_as_float_or_none(r[cidx]) for r in raw_rows]
        if any(v is not None for v in col_nums):
            present = [i for i, v in enumerate(col_nums) if v is not None]
            missing_idx = [i for i, v in enumerate(col_nums) if v is None]
            present.sort(key=lambda i: col_nums[i], reverse=desc)  # type: ignore[arg-type,return-value]
            raw_rows = [raw_rows[i] for i in (*present, *missing_idx)]
        else:
            raw_rows = sorted(
                raw_rows,
                key=lambda r: ("" if _is_missing(r[cidx]) else str(r[cidx]).lower()),
                reverse=desc,
            )

    row_keys = [
        "\N{EM DASH}" if _is_missing(r[0]) else str(r[0]) for r in raw_rows
    ]
    untrimmed_keys = set(row_keys)

    # Row limit
    if len(raw_rows) > MAX_TABLE_ROWS:
        if not _is_strict():
            req_hl = (
                [highlight]
                if isinstance(highlight, str)
                else ([str(h) for h in highlight] if highlight is not None else [])
            )
            must_keep = set(req_hl)
            if baseline is not None:
                must_keep.add(str(baseline))
            kept_idx: list[int] = [i for i, rk in enumerate(row_keys) if rk in must_keep]
            for i in range(len(raw_rows)):
                if len(kept_idx) >= MAX_TABLE_ROWS:
                    break
                if i not in kept_idx:
                    kept_idx.append(i)
            kept_idx.sort()
            orig_n = len(raw_rows)
            raw_rows = [raw_rows[i] for i in kept_idx]
            row_keys = [row_keys[i] for i in kept_idx]
            _record_adjustment(f"table(): trimmed {orig_n} rows to {len(raw_rows)}")
        else:
            raise ExplainError(
                f"table() got {len(raw_rows)} rows; beyond {MAX_TABLE_ROWS} rows a chat "
                "table is scanned, not read.",
                fix_hint=f"Keep at most {MAX_TABLE_ROWS} rows (e.g. top rows in sort=), or split into two tables.",
                rule="too_many_items",
            )

    # Rows keep every column for the spec; the drawn table shows the visible ones.
    full_rows = raw_rows
    spec_rows = [[r[all_cols.index(c)] for c in spec_cols] for r in full_rows]
    col_names = list(visible)
    raw_rows = [[r[all_cols.index(c)] for c in visible] for r in full_rows]

    hl = _names(highlight, row_keys, "table(highlight)")
    base = _baseline_name(baseline, row_keys, hl, "table")

    # Detect numeric columns (excluding column 0 unless only 1 column exists)
    n_rows = len(raw_rows)
    n_cols = len(col_names)
    col_numeric: list[bool] = []
    col_floats: list[list[float | None]] = []
    for c in range(n_cols):
        vals = [raw_rows[r][c] for r in range(n_rows)]
        parsed = [_as_float_or_none(v) for v in vals]
        non_missing = [v for v in vals if not _is_missing(v)]
        is_num = (
            bool(non_missing)
            and all(_as_float_or_none(v) is not None for v in non_missing)
            and (c > 0 or n_cols == 1)
        )
        col_numeric.append(is_num)
        col_floats.append(parsed)

    # Editorial styling validation (group_by, sublabel_col, highlight_col, row_best, grid)
    if grid not in ("booktabs", "box"):
        raise ExplainError(
            f"table(grid={grid!r}) must be 'booktabs' or 'box'.",
            fix_hint='Use grid="booktabs" (default) or grid="box".',
        )

    group_col: int | None = None
    if group_by is not None:
        if not isinstance(group_by, str) or group_by not in col_names:
            raise ExplainError(
                f"table(group_by={group_by!r}) names unknown column.",
                fix_hint=_cols_hint(col_names),
            )
        group_col = col_names.index(group_by)

    sub_col: int | None = None
    if sublabel_col is not None:
        if not isinstance(sublabel_col, str) or sublabel_col not in col_names:
            raise ExplainError(
                f"table(sublabel_col={sublabel_col!r}) names unknown column.",
                fix_hint=_cols_hint(col_names),
            )
        sub_col = col_names.index(sublabel_col)
        if group_col is not None and sub_col == group_col:
            raise ExplainError(
                f"table(sublabel_col={sublabel_col!r}) cannot be the same column as group_by.",
                fix_hint="Pick a separate column for sublabel_col.",
            )

    hc_col: int | None = None
    if highlight_col is not None:
        if not isinstance(highlight_col, str) or highlight_col not in col_names:
            raise ExplainError(
                f"table(highlight_col={highlight_col!r}) names unknown column.",
                fix_hint=_cols_hint(col_names),
            )
        hc_col = col_names.index(highlight_col)

    def _validate_color(val: Any, arg: str) -> str:
        if not isinstance(val, str):
            raise ExplainError(
                f"table({arg}={val!r}) must be a colour string.",
                fix_hint='Pass a valid hex or CSS colour string like "#4285F4" or "#6B7F5E".',
            )
        try:
            to_rgb(val)
        except (ValueError, TypeError) as exc:
            raise ExplainError(
                f"table({arg}={val!r}) is not a valid colour.",
                fix_hint='Pass a valid hex or CSS colour string like "#4285F4".',
            ) from exc
        return val

    hc_color_opt = (
        _validate_color(highlight_col_color, "highlight_col_color")
        if highlight_col_color is not None
        else None
    )
    hc_fill_opt = (
        _validate_color(highlight_col_fill, "highlight_col_fill")
        if highlight_col_fill is not None
        else None
    )

    rb_fill_opt: tuple[str, str] | None = None
    if row_best_fill is not None:
        if (
            isinstance(row_best_fill, (str, bytes))
            or not isinstance(row_best_fill, Sequence)
            or len(row_best_fill) != 2
        ):
            raise ExplainError(
                "table(row_best_fill) must be a 2-tuple of (featured_fill, competitor_fill) colours.",
                fix_hint='e.g. row_best_fill=("#9AD0FF", "#E3E8EE").',
            )
        rb_fill_opt = (
            _validate_color(row_best_fill[0], "row_best_fill[0]"),
            _validate_color(row_best_fill[1], "row_best_fill[1]"),
        )

    def _is_score_like_col(c: int) -> bool:
        if (c == 0 and n_cols > 1) or c == group_col or c == sub_col:
            return False
        if col_numeric[c]:
            return True
        non_empty = [
            raw_rows[r][c]
            for r in range(n_rows)
            if not _is_missing(raw_rows[r][c])
            and str(raw_rows[r][c]).strip() not in {"-", "\N{EM DASH}", "\N{EN DASH}", "N/A", "n/a"}
        ]
        if not non_empty:
            return False
        parsed_cnt = sum(_parse_cell_number(v) is not None for v in non_empty)
        return parsed_cnt * 2 >= len(non_empty)

    rb_col_indices: list[int] = []
    if row_best_cols is not None:
        if (
            isinstance(row_best_cols, (str, bytes))
            or not isinstance(row_best_cols, Sequence)
            or not row_best_cols
        ):
            raise ExplainError(
                "table(row_best_cols) must be a non-empty list of column names.",
                fix_hint=_cols_hint(col_names[1:] if n_cols > 1 else col_names),
            )
        for cname in row_best_cols:
            cs = str(cname)
            if cs not in col_names:
                raise ExplainError(
                    f"table(row_best_cols) names unknown column {cs!r}.",
                    fix_hint=_cols_hint(col_names),
                )
            idx = col_names.index(cs)
            if idx not in rb_col_indices:
                rb_col_indices.append(idx)
    elif row_best is not None:
        rb_col_indices = [c for c in range(n_cols) if _is_score_like_col(c)]

    row_best_dirs: list[str | None] = [None] * n_rows
    if row_best is not None:
        if isinstance(row_best, str):
            d = row_best.strip().lower()
            if d not in {"max", "min"}:
                raise ExplainError(
                    f"table(row_best={row_best!r}) must be 'max' or 'min'.",
                    fix_hint='Use row_best="max", row_best="min", a per-row list, or {row: "max"|"min"}.',
                )
            row_best_dirs = [d] * n_rows
        elif isinstance(row_best, Mapping):
            # Match against col 0 row_keys, their first line, and col 1 when col 0 is group_by.
            row_aliases: list[set[str]] = []
            valid_row_names: list[str] = []
            for r in range(n_rows):
                aliases = {row_keys[r], row_keys[r].split("\n", 1)[0].strip()}
                if group_col == 0 and n_cols > 1 and not _is_missing(raw_rows[r][1]):
                    btxt = str(raw_rows[r][1])
                    aliases.add(btxt)
                    aliases.add(btxt.split("\n", 1)[0].strip())
                    valid_row_names.append(btxt.split("\n", 1)[0].strip())
                else:
                    valid_row_names.append(row_keys[r].split("\n", 1)[0].strip())
                row_aliases.append(aliases)
            for k, v in row_best.items():
                ks = str(k)
                vs = "none" if v is None else str(v).strip().lower()
                if vs not in {"max", "min", "none"}:
                    raise ExplainError(
                        f"table(row_best[{ks!r}]) must be 'max', 'min', or None, got {v!r}.",
                        fix_hint='Use "max" (higher is better) or "min" (lower is better).',
                    )
                matched = [r for r, al in enumerate(row_aliases) if ks in al]
                if not matched:
                    if ks in untrimmed_keys:
                        continue
                    raise ExplainError(
                        f"table(row_best) names unknown row {ks!r}.",
                        fix_hint=f"Use row names from: {', '.join(map(repr, valid_row_names[:8]))}.",
                    )
                for r in matched:
                    row_best_dirs[r] = None if vs == "none" else vs
        elif isinstance(row_best, Sequence) and not isinstance(row_best, (str, bytes)):
            if len(row_best) != n_rows:
                raise ExplainError(
                    f"table(row_best) has {len(row_best)} entries, expected {n_rows} (one per row).",
                    fix_hint=f'Pass "max", "min", a dict {{row: "max"|"min"}}, or a {n_rows}-item list.',
                )
            for r, item in enumerate(row_best):
                if item is None or str(item).strip().lower() in {"", "none"}:
                    row_best_dirs[r] = None
                else:
                    d = str(item).strip().lower()
                    if d not in {"max", "min"}:
                        raise ExplainError(
                            f"table(row_best[{r}]) must be 'max', 'min', or None, got {item!r}.",
                            fix_hint='Use "max" or "min" for each row.',
                        )
                    row_best_dirs[r] = d
        else:
            raise ExplainError(
                f"table(row_best={row_best!r}) is not valid.",
                fix_hint='Use "max", "min", a per-row list, or {row: "max"|"min"}.',
            )

    row_winners: dict[int, set[int]] = {}
    row_best_cells: set[tuple[int, int]] = set()
    if row_best is not None and rb_col_indices:
        min_needed = 1 if len(rb_col_indices) == 1 else 2
        for r in range(n_rows):
            direction = row_best_dirs[r]
            if direction is None:
                continue
            finite_pairs = [
                (c, val)
                for c in rb_col_indices
                if (val := _parse_cell_number(raw_rows[r][c])) is not None
            ]
            if len(finite_pairs) < min_needed:
                continue
            target_val = (
                max(v for _, v in finite_pairs)
                if direction == "max"
                else min(v for _, v in finite_pairs)
            )
            winners = {
                c
                for c, v in finite_pairs
                if math.isclose(v, target_val, rel_tol=1e-9, abs_tol=1e-12)
            }
            if winners:
                row_winners[r] = winners
                for c in winners:
                    row_best_cells.add((r, c))

    # Alignment per column (editorial features default model columns to center and sublabel_col to right)
    editorial_align = any(
        x is not None for x in (sub_col, hc_col, row_best)
    ) or grid == "box"
    col_align: list[str] = []
    for c in range(n_cols):
        if c == sub_col:
            col_align.append("right")
        elif editorial_align and (c == hc_col or c in rb_col_indices or _is_score_like_col(c)):
            col_align.append("center")
        elif col_numeric[c]:
            col_align.append("right")
        else:
            col_align.append("left")
    if align is not None:
        if not isinstance(align, Mapping):
            raise ExplainError(
                "table(align) must map column name to 'left', 'right' or 'center'.",
                fix_hint='e.g. align={"Rank": "center"}.',
            )
        for k, v in align.items():
            ks = str(k)
            vs = str(v).lower()
            if ks not in col_names:
                raise ExplainError(
                    f"table(align) names unknown column {ks!r}.",
                    fix_hint=f"Use column names from: {', '.join(map(repr, col_names))}.",
                )
            if vs not in {"left", "right", "center"}:
                raise ExplainError(
                    f"table(align[{ks!r}]) must be 'left', 'right' or 'center', got {v!r}.",
                    fix_hint='Use "left", "right", or "center".',
                )
            col_align[col_names.index(ks)] = vs

    # Best-in-column bolding
    best_dir: dict[int, str] = {}
    if bold_best is True or bold_best == "max":
        for c in range(n_cols):
            if col_numeric[c]:
                best_dir[c] = "max"
    elif bold_best == "min":
        for c in range(n_cols):
            if col_numeric[c]:
                best_dir[c] = "min"
    elif isinstance(bold_best, Mapping):
        for k, v in bold_best.items():
            ks = str(k)
            vs = str(v).lower()
            if ks not in col_names:
                raise ExplainError(
                    f"table(bold_best) names unknown column {ks!r}.",
                    fix_hint=f"Use column names from: {', '.join(map(repr, col_names))}.",
                )
            if vs not in {"max", "min"}:
                raise ExplainError(
                    f"table(bold_best[{ks!r}]) must be 'max' or 'min', got {v!r}.",
                    fix_hint='Use "max" (higher is better) or "min" (lower is better).',
                )
            best_dir[col_names.index(ks)] = vs
    elif bold_best not in (False, None):
        raise ExplainError(
            f"table(bold_best={bold_best!r}) is not valid.",
            fix_hint='Pass True, False, "max", "min", or {column: "max"|"min"}.',
        )

    best_cells: set[tuple[int, int]] = set()
    for c, direction in best_dir.items():
        finite_pairs = [(r, col_floats[c][r]) for r in range(n_rows) if col_floats[c][r] is not None]
        if not finite_pairs:
            continue
        target_val = (
            max(v for _, v in finite_pairs)  # type: ignore[type-var]
            if direction == "max"
            else min(v for _, v in finite_pairs)  # type: ignore[type-var]
        )
        for r, v in finite_pairs:
            if v is not None and target_val is not None and math.isclose(v, target_val, rel_tol=1e-9, abs_tol=1e-12):
                best_cells.add((r, c))

    # Table-graphics: check names against the shown columns and rows.
    numeric_names = [col_names[c] for c in range(1, n_cols) if col_numeric[c]]

    def _numeric_col(name: str, arg: str) -> int:
        c = col_names.index(name) if name in col_names else -1
        if c <= 0 or not col_numeric[c]:
            raise ExplainError(
                f"table({arg}) names {name!r}, which is not a numeric column of the table.",
                fix_hint="Use a numeric column from: "
                + (", ".join(map(repr, numeric_names)) or "(none)")
                + ".",
            )
        return c

    def _known_row(name: str, arg: str) -> int | None:
        if name in row_keys:
            return row_keys.index(name)
        if name in untrimmed_keys:
            return None  # its row was trimmed (lenient mode)
        raise ExplainError(
            f"table({arg}) names unknown row {name!r}.",
            fix_hint=f"Use row names from: {', '.join(map(repr, row_keys))}.",
        )

    gfx_kind: dict[int, str] = {}

    def _claim_col(c: int, kind: str) -> None:
        if c in gfx_kind:
            raise ExplainError(
                f"table() column {col_names[c]!r} gets both {gfx_kind[c]}= and {kind}=.",
                fix_hint="Give each column one graphic: bars=, interval= or spark=.",
            )
        gfx_kind[c] = kind

    for b in bar_cols:
        _claim_col(_numeric_col(b, "bars"), "bars")

    iv_bounds: dict[int, list[tuple[float, float] | None]] = {}
    for cname, how in iv_spec.items():
        c = _numeric_col(cname, "interval")
        _claim_col(c, "interval")
        given: list[tuple[int, Any, Any]] = []
        if isinstance(how, tuple):
            lo_i, hi_i = all_cols.index(how[0]), all_cols.index(how[1])
            given = [(r, full_rows[r][lo_i], full_rows[r][hi_i]) for r in range(n_rows)]
        else:
            for rn, pair in how.items():
                r_idx = _known_row(str(rn), f"interval[{cname!r}]")
                if r_idx is None:
                    continue
                if (
                    isinstance(pair, (str, bytes))
                    or not isinstance(pair, Sequence)
                    or len(pair) != 2
                    or any(_as_float_or_none(x) is None for x in pair)
                ):
                    raise ExplainError(
                        f"table(interval[{cname!r}][{rn!r}]) must be two numbers (low, high).",
                        fix_hint="e.g. (0.71, 0.77).",
                    )
                given.append((r_idx, pair[0], pair[1]))
        bounds: list[tuple[float, float] | None] = [None] * n_rows
        for r, lo_raw, hi_raw in given:
            lo_v, hi_v = _as_float_or_none(lo_raw), _as_float_or_none(hi_raw)
            if lo_v is None or hi_v is None or col_floats[c][r] is None:
                continue
            if lo_v > hi_v:
                raise ExplainError(
                    f"table(interval[{cname!r}]) for row {row_keys[r]!r} has its low bound "
                    f"{lo_v:g} above its high bound {hi_v:g}.",
                    fix_hint="Give each interval as (low, high).",
                )
            bounds[r] = (lo_v, hi_v)
        iv_bounds[c] = bounds

    spark_rows: dict[str, list[list[float | None] | None]] = {}
    for sp_title, series in spark_spec.items():
        per_row: list[list[float | None] | None] = [None] * n_rows
        for rn, vals in series.items():
            r_idx = _known_row(rn, f"spark[{sp_title!r}]")
            if r_idx is not None:
                per_row[r_idx] = vals
        spark_rows[sp_title] = per_row
        if sp_title in col_names:
            _claim_col(_numeric_col(sp_title, "spark"), "spark")

    panel_issues: list[dict[str, Any]] = []
    if iv_bounds and not interval_label:
        panel_issues.append(_interval_issue("table", "interval", "interval_label"))

    # Format headers (include per-column unit cleanly when not already in header;
    # a sublabel_col named with a leading "_" renders an intentionally blank header)
    header_labels: list[str] = []
    for c, cname in enumerate(col_names):
        if c == sub_col and cname.startswith("_"):
            header_labels.append("")
            continue
        u = unit_map.get(cname)
        if u and f"({u})" not in cname and f"[{u}]" not in cname:
            header_labels.append(f"{cname} ({u})")
        else:
            header_labels.append(cname)

    # Format cell strings
    col_formatters: dict[int, Any] = {}
    formatted: list[list[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    missing_count = 0
    for c in range(n_cols):
        cname = col_names[c]
        u = unit_map.get(cname) or (unit if col_numeric[c] and not unit_map else None)
        if col_numeric[c]:
            finite_vals = [v for v in col_floats[c] if v is not None]
            finite_vals += [b for pair in iv_bounds.get(c, []) if pair for b in pair]
            cfmt = fmt_map.get(cname, global_fmt)
            fmt_fn = _formatter(finite_vals, cfmt, unit=u)
            col_formatters[c] = fmt_fn
            for r in range(n_rows):
                fv = col_floats[c][r]
                if fv is None:
                    formatted[r][c] = "\N{EM DASH}"
                    missing_count += 1
                else:
                    formatted[r][c] = fmt_fn(fv)
        else:
            for r in range(n_rows):
                val = raw_rows[r][c]
                if _is_missing(val):
                    # Allow blank continuation cells in group_by and optional empty sublabels
                    if (
                        c == sub_col
                        or (c == group_col and r > 0 and not _is_missing(raw_rows[0][c]))
                    ):
                        formatted[r][c] = ""
                    else:
                        formatted[r][c] = "\N{EM DASH}"
                        missing_count += 1
                else:
                    formatted[r][c] = str(val)

    # Determine group boundaries when group_by is active
    group_starts: list[bool] = [True] * n_rows
    if group_col is not None and n_rows > 0:
        prev_group = formatted[0][group_col]
        for r in range(1, n_rows):
            cur_group = formatted[r][group_col]
            if cur_group == "" or cur_group == prev_group:
                group_starts[r] = False
            else:
                group_starts[r] = True
                prev_group = cur_group

    def _cell_with_unit(val_str: str, u: str | None) -> str:
        if not u:
            return val_str
        if val_str.startswith("$") and u.startswith("$"):
            return val_str + u[1:]
        return _with_unit(val_str, u)

    # In-cell graphics by drawn column; a new sparkline title adds a column at the end.
    graphics: dict[int, dict[str, Any]] = {}
    for c, kind in gfx_kind.items():
        vals_c = col_floats[c]
        finite_c = [v for v in vals_c if v is not None]
        if kind == "bars":
            graphics[c] = {"kind": "bars", "values": vals_c, "lead": True,
                           "lo": min(0.0, *finite_c), "hi": max(0.0, *finite_c)}
        elif kind == "interval":
            ends = finite_c + [b for pair in iv_bounds[c] if pair for b in pair]
            fmt_fn = col_formatters[c]
            graphics[c] = {
                "kind": "interval", "values": vals_c, "lead": True, "bounds": iv_bounds[c],
                "lo": min(ends), "hi": max(ends), "label": interval_label,
                "bounds_text": [
                    _range_with_unit(fmt_fn(p[0]), fmt_fn(p[1]), None) if p else None
                    for p in iv_bounds[c]
                ],
            }
    for sp_title, per_row in spark_rows.items():
        every = [v for s in per_row if s for v in s if v is not None]
        lasts = [next((v for v in reversed(s) if v is not None), None) if s else None for s in per_row]
        if sp_title in col_names:
            c = col_names.index(sp_title)
        else:
            c = len(header_labels)
            u = unit_map.get(sp_title)
            header_labels.append(f"{sp_title} ({u})" if u and f"({u})" not in sp_title else sp_title)
            col_align.append("right")
            last_fmt = _formatter(
                [v for v in lasts if v is not None], fmt_map.get(sp_title, global_fmt), unit=u
            )
            for r in range(n_rows):
                if lasts[r] is None:
                    formatted[r].append("\N{EM DASH}")
                    missing_count += 1
                else:
                    formatted[r].append(last_fmt(lasts[r]))
        graphics[c] = {"kind": "spark", "series": per_row, "values": lasts,
                       "lead": c < n_cols, "lo": min(every), "hi": max(every)}
    n_all = len(header_labels)
    col_title = [*col_names, *(t for t in spark_rows if t not in col_names)]

    # Per-row relative heights (1.0 for single-line rows; expanded for multi-line rich cells)
    _PRIMARY_LINE_U = 0.82
    _MUTED_LINE_U = 0.72
    _MULTILINE_PAD_U = 0.34
    row_units: list[float] = []
    for r in range(n_rows):
        max_u = 1.0
        for c in range(n_all):
            if c == group_col and not group_starts[r]:
                continue
            rlines = _split_rich_lines(formatted[r][c])
            if len(rlines) > 1:
                u_need = _MULTILINE_PAD_U + sum(
                    _MUTED_LINE_U if is_m else _PRIMARY_LINE_U for _, is_m in rlines
                )
                max_u = max(max_u, u_need)
        row_units.append(max_u)
    total_row_units = sum(row_units)

    # Compute facts
    facts: list[str] = [f"{n_rows} rows \N{MULTIPLICATION SIGN} {n_all} columns"]
    base_idx = row_keys.index(base) if base is not None else None
    for c in range(n_cols):
        if not col_numeric[c]:
            continue
        cname = col_names[c]
        u = unit_map.get(cname) or (unit if not unit_map else None)
        fmt_fn = col_formatters[c]
        finite_pairs = [(r, col_floats[c][r]) for r in range(n_rows) if col_floats[c][r] is not None]
        if not finite_pairs:
            continue
        hi_r, hi_v = max(finite_pairs, key=lambda kv: kv[1])  # type: ignore[arg-type,return-value]
        lo_r, lo_v = min(finite_pairs, key=lambda kv: kv[1])  # type: ignore[arg-type,return-value]
        hi_txt = _cell_with_unit(fmt_fn(hi_v), u)
        lo_txt = _cell_with_unit(fmt_fn(lo_v), u)
        if hi_r == lo_r:
            facts.append(f"{cname}: all {hi_txt}")
        else:
            facts.append(f"{cname}: highest {row_keys[hi_r]} ({hi_txt}), lowest {row_keys[lo_r]} ({lo_txt})")
        if base_idx is not None and col_floats[c][base_idx] is not None:
            bv = col_floats[c][base_idx]
            assert bv is not None
            targets = [row_keys.index(nm) for nm in hl] if hl else [hi_r]
            for tr in targets:
                if tr == base_idx or col_floats[c][tr] is None:
                    continue
                tv = col_floats[c][tr]
                assert tv is not None
                diff = tv - bv
                sign = "+" if diff > 0 else ("\N{MINUS SIGN}" if diff < 0 else "")
                if u and u.strip().startswith("%"):  # a difference of percents is in points
                    dtxt = _diff_with_unit(f"{sign}{fmt_fn(abs(diff))}", u)
                else:
                    dtxt = sign + _cell_with_unit(fmt_fn(abs(diff)), u)
                facts.append(f"{cname}: {row_keys[tr]} vs {base} is {dtxt}")
    if row_winners:
        evaluated = len(row_winners)
        win_counts = {c: sum(1 for ws in row_winners.values() if c in ws) for c in rb_col_indices}
        if hc_col is not None and hc_col in win_counts:
            facts.append(f"{col_names[hc_col]} leads {win_counts[hc_col]} of {evaluated} rows")
        leader_summary = ", ".join(
            f"{col_names[c]} ({win_counts[c]})" for c in rb_col_indices if win_counts[c] > 0
        )
        if leader_summary:
            facts.append(f"Row leaders across {evaluated} rows: {leader_summary}")
    for c, bounds in iv_bounds.items():
        rated = [(r, col_floats[c][r]) for r in range(n_rows) if bounds[r] is not None]
        if len(rated) < 2:
            continue
        pick = min if best_dir.get(c) == "min" else max
        best_r = pick(rated, key=lambda kv: kv[1])[0]  # type: ignore[arg-type,return-value]
        b_lo, b_hi = bounds[best_r]  # type: ignore[misc]
        over = [
            row_keys[r] for r, _ in rated
            if r != best_r and bounds[r][0] <= b_hi and bounds[r][1] >= b_lo  # type: ignore[index]
        ]
        cname = col_names[c]
        if over:
            noun, verb = ("interval", "overlaps") if len(over) == 1 else ("intervals", "overlap")
            facts.append(
                f"{cname}: the {noun} of {', '.join(over)} {verb} that of the best row, "
                f"{row_keys[best_r]}"
            )
        else:
            facts.append(f"{cname}: no interval overlaps that of the best row, {row_keys[best_r]}")
    if missing_count:
        facts.append(f"{missing_count} empty cell(s) shown as \N{EM DASH}")

    md_rows: list[list[str]] = []
    for r in range(n_rows):
        row_out: list[str] = []
        for c in range(n_all):
            if c == group_col and not group_starts[r]:
                row_out.append("")
                continue
            txt = formatted[r][c]
            if "\n" in txt or txt.startswith("~"):
                txt = " / ".join(ln for ln, _ in _split_rich_lines(txt) if ln.strip())
            row_out.append(txt)
        md_rows.append(row_out)
    for c, g in graphics.items():
        if g["kind"] == "interval":
            for r, txt in enumerate(g["bounds_text"]):
                if txt:
                    md_rows[r][c] = f"{formatted[r][c]} ({txt})"
    markdown_text = _format_cell_markdown(header_labels, col_align, md_rows)

    # Height computation: proportional to summed row units + header height
    def _height_mm(cell_w_mm: float, measure: _Measure, sizes: _Sizes, theme: Theme) -> float:
        row_h = max(_line_mm(sizes.small) * 1.48, 5.2 * sizes.scale)
        # Estimate whether any header wraps to 2 lines
        head_lines = 1
        est_col_pt = (cell_w_mm / PT_TO_MM) / max(n_all, 1)
        if any(
            "\n" in h or (measure.width_pt(h, sizes.small) > est_col_pt * 1.15 and " " in h)
            for h in header_labels
        ):
            head_lines = 2
        head_h = max(_line_mm(sizes.small) * (1.25 * head_lines + 0.55), 6.2 * sizes.scale)
        return head_h + total_row_units * row_h + 2.2 * sizes.scale

    def _min_height_mm(cell_w_mm: float, measure: _Measure, sizes: _Sizes, theme: Theme) -> float:
        row_h = max(_line_mm(sizes.small) * 1.32, 4.6 * sizes.scale)
        head_h = max(_line_mm(sizes.small) * 1.7, 5.8 * sizes.scale)
        return head_h + total_row_units * row_h + 1.8 * sizes.scale

    def _draw(ctx: _Ctx, ax: Axes) -> Any:
        sz = ctx.sizes
        theme = ctx.theme
        measure = ctx.measure
        cell_w_pt = ctx.cell_width_mm / PT_TO_MM

        pad_pt = 4.2 * sz.scale
        stripe_pad_pt = 4.0 * sz.scale if (hl or base) else 1.5 * sz.scale
        gap_pt = _GRAPHIC_GAP_PT * sz.scale
        g_min = _GRAPHIC_MIN_PT * sz.scale
        g_pref = _GRAPHIC_PREF_PT * sz.scale
        sub_fs = max(sz.foot, sz.small * 0.88)
        muted_fs = max(sz.foot, sz.small * 0.86)
        all_winners = best_cells | row_best_cells

        # Measure natural column widths across rich multi-line cells
        data_widths: list[float] = []
        for c in range(n_all):
            max_w = 14.0
            for r in range(n_rows):
                if c == group_col and not group_starts[r]:
                    continue
                is_win = (r, c) in all_winners
                for line_txt, is_m in _split_rich_lines(formatted[r][c]):
                    if not line_txt:
                        continue
                    fs = muted_fs if is_m else (sub_fs if c == sub_col else sz.small)
                    bold_mult = 1.05 if (not is_m and is_win) else 1.0
                    w = measure.width_pt(_plain(line_txt, theme), fs) * bold_mult
                    max_w = max(max_w, w)
            data_widths.append(max_w)
        body_widths = [
            data_widths[c] + (gap_pt + g_min if c in graphics else 0.0) for c in range(n_all)
        ]
        head_widths_1 = [
            (
                max(
                    measure.width_pt(_plain(line, theme), sub_fs if c == sub_col else sz.small)
                    * (1.0 if c == sub_col else 1.06)
                    for line in header_labels[c].split("\n")
                )
                if header_labels[c]
                else 0.0
            )
            for c in range(n_all)
        ]

        # Decide whether to wrap headers to fit width
        need_1 = [max(body_widths[c], head_widths_1[c]) + 2 * pad_pt for c in range(n_all)]
        need_1[0] += stripe_pad_pt
        drawn_headers = list(header_labels)
        if sum(need_1) > cell_w_pt:
            # Try wrapping multi-word headers
            for c in range(n_all):
                if not header_labels[c]:
                    continue
                target_w = max(body_widths[c], head_widths_1[c] * 0.58)
                h_fs = sub_fs if c == sub_col else sz.small
                wrapped = _wrap_header(header_labels[c], target_w, measure, h_fs)
                drawn_headers[c] = wrapped
            head_widths_2 = [
                (
                    max(
                        measure.width_pt(_plain(line, theme), sub_fs if c == sub_col else sz.small)
                        * (1.0 if c == sub_col else 1.06)
                        for line in drawn_headers[c].split("\n")
                    )
                    if drawn_headers[c]
                    else 0.0
                )
                for c in range(n_all)
            ]
            need = [max(body_widths[c], head_widths_2[c]) + 2 * pad_pt for c in range(n_all)]
            need[0] += stripe_pad_pt
        else:
            need = need_1

        total_need = sum(need)
        if total_need > cell_w_pt * 1.04:
            raise ExplainError(
                f"table() needs about {total_need:.0f} pt width but this panel has {cell_w_pt:.0f} pt.",
                fix_hint="Give the table a full-width row via layout=, drop or shorten columns "
                "with columns=[...], or use a tighter fmt=.",
                rule="table_too_wide",
            )

        # Surplus width first lets each graphic grow to its preferred width, then is
        # shared proportionally across columns (favouring col 0, and col 1 when col 0 is group_by)
        surplus = max(0.0, cell_w_pt - total_need)
        col_w = list(need)
        grow = {c: max(0.0, data_widths[c] + gap_pt + g_pref + 2 * pad_pt - need[c]) for c in graphics}
        want = sum(grow.values())
        if want > 0:
            share = min(1.0, surplus / want)
            for c, extra in grow.items():
                col_w[c] += extra * share
            surplus -= want * share
        weights = [
            1.35 if (c == 0 or (group_col == 0 and c == 1)) else 1.0 for c in range(n_all)
        ]
        w_sum = sum(weights)
        col_w = [col_w[c] + surplus * (weights[c] / w_sum) for c in range(n_all)]
        total_w = sum(col_w)
        col_x = [0.0]
        for w in col_w:
            col_x.append(col_x[-1] + w / total_w)

        has_two_line_head = any("\n" in h for h in drawn_headers)
        head_units = 1.65 if has_two_line_head else 1.18
        row_y = [head_units]
        for ru in row_units:
            row_y.append(row_y[-1] + ru)
        total_y = row_y[-1]

        _bare_axes(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(total_y, 0.0)

        # Resolve editorial accent colour and cell fills
        hc_color = (
            hc_color_opt
            or (theme.accent_colors[0] if getattr(theme, "accent_colors", None) else theme.series_colors[0])
        )
        dark_bg = _is_dark_bg(theme.background)
        featured_fill = (
            rb_fill_opt[0]
            if rb_fill_opt is not None
            else (
                hc_fill_opt
                if hc_fill_opt is not None
                else _blend_hex(hc_color, theme.background, 0.30 if dark_bg else 0.34)
            )
        )
        competitor_fill = (
            rb_fill_opt[1]
            if rb_fill_opt is not None
            else (_blend_hex(theme.ink, theme.background, 0.14) if dark_bg else "#E3E8EE")
        )

        # Column fill (full highlight_col tint when row_best is NOT overriding per-cell shading)
        if hc_col is not None and hc_fill_opt is not None and row_best is None:
            ax.add_patch(
                Rectangle(
                    (col_x[hc_col], 0.02),
                    col_x[hc_col + 1] - col_x[hc_col],
                    total_y - 0.04,
                    facecolor=hc_fill_opt,
                    edgecolor="none",
                    zorder=1.2,
                )
            )

        # Per-cell winner shading when row_best is active
        if row_winners:
            for r, winners in row_winners.items():
                y0 = row_y[r]
                rh = row_units[r]
                if hc_col is not None:
                    if hc_col in winners:
                        ax.add_patch(
                            Rectangle(
                                (col_x[hc_col], y0),
                                col_x[hc_col + 1] - col_x[hc_col],
                                rh,
                                facecolor=featured_fill,
                                edgecolor="none",
                                zorder=1.2,
                            )
                        )
                        for wc in winners:
                            if wc != hc_col:
                                ax.add_patch(
                                    Rectangle(
                                        (col_x[wc], y0),
                                        col_x[wc + 1] - col_x[wc],
                                        rh,
                                        facecolor=competitor_fill,
                                        edgecolor="none",
                                        zorder=1.2,
                                    )
                                )
                    else:
                        # Competitor won: leave highlight_col unshaded, shade winning competitor(s)
                        for wc in winners:
                            ax.add_patch(
                                Rectangle(
                                    (col_x[wc], y0),
                                    col_x[wc + 1] - col_x[wc],
                                    rh,
                                    facecolor=competitor_fill,
                                    edgecolor="none",
                                    zorder=1.2,
                                )
                            )
                else:
                    for wc in winners:
                        ax.add_patch(
                            Rectangle(
                                (col_x[wc], y0),
                                col_x[wc + 1] - col_x[wc],
                                rh,
                                facecolor=featured_fill,
                                edgecolor="none",
                                zorder=1.2,
                            )
                        )

        # Crisp left accent stripes only (no muddy full-row background washes so the
        # booktabs surface stays airy and in-cell graphics / entity text carry the colour).
        stripe_w = min(0.009, 1.8 / max(total_w, 1.0))
        for r in range(n_rows):
            y0 = row_y[r]
            rh = row_units[r]
            rk = row_keys[r]
            if rk in hl:
                accent = ctx.colors.get(rk, theme.series_colors[0])
                ax.add_patch(
                    Rectangle(
                        (0.0, y0 + 0.14 * rh),
                        stripe_w,
                        0.72 * rh,
                        facecolor=accent,
                        edgecolor="none",
                        alpha=0.95,
                        zorder=2,
                    )
                )
            elif base is not None and rk == base:
                ax.add_patch(
                    Rectangle(
                        (0.0, y0 + 0.14 * rh),
                        stripe_w,
                        0.72 * rh,
                        facecolor=theme.ink,
                        edgecolor="none",
                        alpha=0.85,
                        zorder=2,
                    )
                )

        # Grid rules via hlines / vlines (LineCollection -> never trips struck-by-line)
        if grid == "box":
            ax.add_patch(
                Rectangle(
                    (0.0, 0.02),
                    1.0,
                    total_y - 0.04,
                    facecolor="none",
                    edgecolor=theme.axis,
                    linewidth=0.75 * sz.scale,
                    zorder=3.2,
                    clip_on=False,
                )
            )
            ax.hlines(head_units, 0.0, 1.0, color=theme.ink, linewidth=0.75 * sz.scale, zorder=3)
            if n_all > 1:
                ax.vlines(
                    col_x[1:-1],
                    0.02,
                    total_y - 0.02,
                    color=theme.grid,
                    linewidth=0.48 * sz.scale,
                    zorder=2.5,
                )
        else:
            ax.hlines(0.02, 0.0, 1.0, color=theme.ink, linewidth=0.9 * sz.scale, zorder=3)
            ax.hlines(head_units, 0.0, 1.0, color=theme.ink, linewidth=0.8 * sz.scale, zorder=3)
            ax.hlines(total_y - 0.02, 0.0, 1.0, color=theme.ink, linewidth=0.9 * sz.scale, zorder=3)

        if n_rows > 1:
            if group_col is not None:
                group_ys = [row_y[r] for r in range(1, n_rows) if group_starts[r]]
                intra_ys = [row_y[r] for r in range(1, n_rows) if not group_starts[r]]
                if group_ys:
                    ax.hlines(
                        group_ys,
                        0.0,
                        1.0,
                        color=theme.ink,
                        alpha=0.55,
                        linewidth=0.72 * sz.scale,
                        zorder=3,
                    )
                if intra_ys:
                    # Keep the category column visually open between rows of the same group
                    if group_col > 0:
                        ax.hlines(
                            intra_ys,
                            0.0,
                            col_x[group_col],
                            color=theme.grid,
                            linewidth=0.4 * sz.scale,
                            zorder=2,
                        )
                    if group_col + 1 < n_all:
                        ax.hlines(
                            intra_ys,
                            col_x[group_col + 1],
                            1.0,
                            color=theme.grid,
                            linewidth=0.4 * sz.scale,
                            zorder=2,
                        )
            else:
                inner_ys = [row_y[r] for r in range(1, n_rows)]
                ax.hlines(
                    inner_ys,
                    0.0,
                    1.0,
                    color=theme.grid,
                    linewidth=(0.48 if grid == "box" else 0.45) * sz.scale,
                    zorder=2,
                )

        # Full-height accent border box around highlight_col (drawn on top of gridlines & fills)
        if hc_col is not None:
            ax.add_patch(
                Rectangle(
                    (col_x[hc_col], 0.02),
                    col_x[hc_col + 1] - col_x[hc_col],
                    total_y - 0.04,
                    facecolor="none",
                    edgecolor=hc_color,
                    linewidth=1.5 * sz.scale,
                    zorder=4.5,
                    clip_on=False,
                )
            )

        pad_frac = pad_pt / max(total_w, 1.0)
        stripe_frac = stripe_pad_pt / max(total_w, 1.0)
        gap_frac = gap_pt / max(total_w, 1.0)

        def _span(c: int) -> tuple[float, float]:
            return col_x[c] + (stripe_frac if c == 0 else 0.0) + pad_frac, col_x[c + 1] - pad_frac

        # Where each graphic column puts its number (right edge) and its graphic.
        text_right: dict[int, float] = {}
        g_span: dict[int, tuple[float, float]] = {}
        for c, g in graphics.items():
            left_x, right_x = _span(c)
            dw = data_widths[c] / max(total_w, 1.0)
            if g["lead"]:
                text_right[c] = left_x + dw
                g_span[c] = (left_x + dw + gap_frac, right_x)
            else:
                text_right[c] = right_x
                g_span[c] = (left_x, right_x - dw - gap_frac)

        # Column header text
        for c in range(n_all):
            if not drawn_headers[c]:
                continue
            al = "left" if c in graphics else col_align[c]
            left_x, right_x = _span(c)
            if al == "right":
                tx, ha = right_x, "right"
            elif al == "center":
                tx, ha = 0.5 * (left_x + right_x), "center"
            else:
                tx, ha = left_x, "left"
            is_sub_head = c == sub_col
            t = ax.text(
                tx,
                head_units * 0.52,
                _plain(drawn_headers[c], theme),
                ha=ha,
                va="center",
                fontsize=sub_fs if is_sub_head else sz.small,
                fontweight="normal" if is_sub_head else "bold",
                color=theme.muted if is_sub_head else theme.ink,
                zorder=4,
            )
            t._mintfig_heatmap_text = True  # type: ignore[attr-defined]

        def _unit_of(c: int) -> str | None:
            if c >= n_cols:
                return unit_map.get(col_title[c])
            return unit_map.get(col_names[c]) or (unit if col_numeric[c] and not unit_map else None)

        def _record(r: int, c: int) -> dict[str, Any]:
            g = graphics.get(c)
            if c >= n_cols:
                value: Any = g["values"][r] if g else None
            else:
                value = col_floats[c][r] if col_numeric[c] else raw_rows[r][c]
            rec: dict[str, Any] = {"name": row_keys[r], "x": col_title[c], "unit": _unit_of(c),
                                   "value": value}
            if g and g["kind"] == "interval" and g["bounds"][r]:
                rec["lo"], rec["hi"] = g["bounds"][r]
            return rec

        # Data cell text (supports group_by suppression, sublabel_col styling, and ~ rich lines)
        for r in range(n_rows):
            y0 = row_y[r]
            y1 = row_y[r + 1]
            yc = 0.5 * (y0 + y1)
            rk = row_keys[r]
            is_hl = rk in hl
            is_base = base is not None and rk == base
            for c in range(n_all):
                if c == group_col and not group_starts[r]:
                    continue
                al = col_align[c]
                left_x, right_x = _span(c)
                if c in graphics:
                    tx, ha = text_right[c], "right"
                elif al == "right":
                    tx, ha = right_x, "right"
                elif al == "center":
                    tx, ha = 0.5 * (left_x + right_x), "center"
                else:
                    tx, ha = left_x, "left"

                cell_str = formatted[r][c]
                is_dash = cell_str == "\N{EM DASH}"
                is_winner = (r, c) in all_winners
                is_group_cell = c == group_col
                is_sub_cell = c == sub_col
                rich_lines = _split_rich_lines(cell_str)

                if len(rich_lines) == 1:
                    line_txt, is_m = rich_lines[0]
                    if not line_txt:
                        continue
                    if is_m:
                        weight = "normal"
                        color = theme.muted
                        fs = muted_fs
                    else:
                        weight = (
                            "bold"
                            if (
                                is_winner
                                or (c == 0 and not is_group_cell and (is_hl or is_base))
                            )
                            else "normal"
                        )
                        if is_dash or is_group_cell or is_sub_cell:
                            color = theme.muted
                        elif c == 0 and is_hl:
                            accent = ctx.colors.get(rk, theme.series_colors[0])
                            color = _text_color(accent, background=theme.background, ink=theme.ink)
                        else:
                            color = theme.ink
                        fs = sub_fs if is_sub_cell else sz.small
                    t = ax.text(
                        tx,
                        yc,
                        _plain(line_txt, theme),
                        ha=ha,
                        va="center",
                        fontsize=fs,
                        fontweight=weight,
                        color=color,
                        zorder=5,
                    )
                    t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                    if c > 0 and not is_dash:
                        tag(ctx, t, **_record(r, c))
                else:
                    slot_hs = [_MUTED_LINE_U if is_m else _PRIMARY_LINE_U for _, is_m in rich_lines]
                    block_h = sum(slot_hs)
                    y_cur = yc - 0.5 * block_h
                    tagged_cell = False
                    for (line_txt, is_m), sh in zip(rich_lines, slot_hs):
                        yl = y_cur + 0.5 * sh
                        y_cur += sh
                        if not line_txt.strip():
                            continue
                        if is_m:
                            weight = "normal"
                            color = theme.muted
                            fs = muted_fs
                        else:
                            weight = (
                                "bold"
                                if (
                                    is_winner
                                    or (c == 0 and not is_group_cell and (is_hl or is_base))
                                )
                                else "normal"
                            )
                            if is_dash or is_group_cell or is_sub_cell:
                                color = theme.muted
                            elif c == 0 and is_hl:
                                accent = ctx.colors.get(rk, theme.series_colors[0])
                                color = _text_color(
                                    accent, background=theme.background, ink=theme.ink
                                )
                            else:
                                color = theme.ink
                            fs = sub_fs if is_sub_cell else sz.small
                        t = ax.text(
                            tx,
                            yl,
                            _plain(line_txt, theme),
                            ha=ha,
                            va="center",
                            fontsize=fs,
                            fontweight=weight,
                            color=color,
                            zorder=5,
                        )
                        t._mintfig_heatmap_text = True  # type: ignore[attr-defined]
                        if not tagged_cell and c > 0 and not is_dash:
                            tag(ctx, t, **_record(r, c))
                            tagged_cell = True

        # In-cell graphics, one scale per column
        def _row_color(rk: str, other: str) -> str:
            if rk in hl:
                return ctx.colors.get(rk, theme.series_colors[0])
            if base is not None and rk == base:
                return ctx.colors.get(rk, theme.ink)
            return other

        lw = 0.9 * sz.scale
        for c, g in graphics.items():
            g0, g1 = g_span[c]
            lo, hi = float(g["lo"]), float(g["hi"])
            if g["kind"] == "bars":
                if hi <= lo:
                    continue
                def _bx(v: float, g0: float = g0, g1: float = g1, lo: float = lo, hi: float = hi) -> float:
                    return g0 + (v - lo) / (hi - lo) * (g1 - g0)
                if lo < 0:
                    ax.vlines(_bx(0.0), head_units + 0.12, total_y - 0.12, color=theme.zero_line,
                              linewidth=theme.zero_line_lw * sz.scale, zorder=3)
                for r, v in enumerate(g["values"]):
                    if v is None or v == 0:
                        continue
                    x0, x1 = sorted((_bx(0.0), _bx(v)))
                    yc_r = 0.5 * (row_y[r] + row_y[r + 1])
                    bar = ax.add_patch(
                        Rectangle(
                            (x0, yc_r - 0.18), x1 - x0, 0.36,
                            facecolor=_row_color(row_keys[r], theme.context_fill),
                            edgecolor="none", zorder=3,
                        )
                    )
                    tag(ctx, bar, quiet=True, **_record(r, c))
            elif g["kind"] == "interval":
                pad = 0.06 * (hi - lo) or abs(hi) * 0.05 or 1.0
                lo, hi = lo - pad, hi + pad
                def _ix(v: float, g0: float = g0, g1: float = g1, lo: float = lo, hi: float = hi) -> float:
                    return g0 + (v - lo) / (hi - lo) * (g1 - g0)
                for r, v in enumerate(g["values"]):
                    if v is None:
                        continue
                    yc = 0.5 * (row_y[r] + row_y[r + 1])
                    col = _row_color(row_keys[r], theme.axis)
                    if g["bounds"][r]:
                        b0, b1 = (_ix(b) for b in g["bounds"][r])
                        whisker = ax.hlines(yc, b0, b1, color=col, linewidth=lw, zorder=3)
                        ax.vlines([b0, b1], yc - 0.16, yc + 0.16, color=col, linewidth=lw, zorder=3)
                        tag(ctx, whisker, quiet=True, **_record(r, c))
                    dot = ax.scatter([_ix(v)], [yc], s=(3.8 * sz.scale) ** 2, color=col,
                                     edgecolor=theme.background, linewidth=0.6, zorder=3.5)
                    tag(ctx, dot, quiet=True, **_record(r, c))
            else:
                end_r = 2.6 * sz.scale / max(total_w, 1.0)  # room for the end dot
                g1 -= end_r
                for r, series in enumerate(g["series"]):
                    if not series:
                        continue
                    yc = 0.5 * (row_y[r] + row_y[r + 1])
                    step = (g1 - g0) / max(len(series) - 1, 1)
                    segs: list[list[tuple[float, float]]] = [[]]
                    for i, v in enumerate(series):
                        if v is None:
                            segs.append([])
                            continue
                        y = yc + 0.3 - ((v - lo) / (hi - lo) * 0.6 if hi > lo else 0.3)
                        segs[-1].append((g0 + i * step, y))
                    end = next(s[-1] for s in reversed(segs) if s)
                    col = _row_color(row_keys[r], theme.context_line)
                    line = ax.add_collection(
                        LineCollection([s for s in segs if len(s) > 1], colors=col, linewidths=lw,
                                       capstyle="round", joinstyle="round", zorder=3)
                    )
                    tag(ctx, line, quiet=True, **_record(r, c))
                    dot = ax.scatter([end[0]], [end[1]], s=(3.4 * sz.scale) ** 2,
                                     color=col, edgecolor="none", zorder=3.5)
                    tag(ctx, dot, quiet=True, **_record(r, c))
        return None

    spec: dict[str, Any] = {
        "rows": [_jsonable(r) for r in spec_rows],
        "columns": list(spec_cols),
        "title": title,
        "label": label,
        "unit": unit,
        "units": dict(unit_map) if unit_map else None,
        "highlight": hl or None,
        "baseline": base,
        "bold_best": bold_best if bold_best else None,
        "align": dict(align) if align else None,
        "fmt": fmt,
        "bars": list(bar_cols) or None,
        "interval": _jsonable(iv_spec) or None,
        "interval_label": interval_label if iv_spec else None,
        "spark": _jsonable(spark_spec) or None,
    }
    if group_by is not None:
        spec["group_by"] = group_by
    if highlight_col is not None:
        spec["highlight_col"] = highlight_col
    if highlight_col_color is not None:
        spec["highlight_col_color"] = highlight_col_color
    if highlight_col_fill is not None:
        spec["highlight_col_fill"] = highlight_col_fill
    if row_best is not None:
        spec["row_best"] = _jsonable(row_best)
    if row_best_cols is not None:
        spec["row_best_cols"] = [str(c) for c in row_best_cols]
    if row_best_fill is not None:
        spec["row_best_fill"] = [str(row_best_fill[0]), str(row_best_fill[1])]
    if sublabel_col is not None:
        spec["sublabel_col"] = sublabel_col
    if grid != "booktabs":
        spec["grid"] = grid
    describe = f"Table of {n_rows} rows across {', '.join(col_title)}"
    drawn = [
        f"{word} in {', '.join(col_title[c] for c, g in graphics.items() if g['kind'] == kind)}"
        for kind, word in (("bars", "bars"), ("interval", "intervals"), ("spark", "sparklines"))
        if any(g["kind"] == kind for g in graphics.values())
    ]
    if drawn:
        describe += "; in-cell " + "; ".join(drawn)
    panel = Panel(
        kind="table",
        title=title,
        label=label,
        unit=unit,
        spec=spec,
        facts=facts,
        describe=describe,
        _height_mm=_height_mm,
        _min_height_mm=_min_height_mm,
        _draw=_draw,
        color_items=tuple(row_keys),
        color_focus=tuple(hl),
        color_mode="highlight" if hl else "none",
        color_baseline=base,
        alt_facts=facts[: min(4, len(facts))],
        issues=panel_issues,
        measure_note=f"intervals: {interval_label}" if iv_bounds and interval_label else None,
    )
    panel._markdown = markdown_text  # type: ignore[attr-defined]
    # What the text and HTML surfaces need to draw the same cells on the same scales.
    panel._table_view = {  # type: ignore[attr-defined]
        "headers": list(header_labels),
        "aligns": list(col_align),
        "cells": [list(row) for row in formatted],
        "row_keys": list(row_keys),
        "highlight": list(hl),
        "graphics": graphics,
        "interval_label": interval_label,
    }
    return panel
