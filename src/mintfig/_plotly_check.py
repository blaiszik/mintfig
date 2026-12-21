"""Duck-typed auditing for Plotly ``go.Figure`` objects and ``pymatviz`` widgets.

Zero hard dependency on ``plotly``, ``kaleido``, or ``pymatviz``: inspects the
JSON-serializable ``fig.to_dict()`` representation (``data`` + ``layout``) to
compute per-subplot panel facts, verify claims through :mod:`mintfig.epistemic`,
and flag visual/integrity defects (rainbow colormaps, truncated bar baselines,
small text at target reading width, malformed text, unlabelled axes/intervals).
"""

from __future__ import annotations

import html
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "PLOTLY_BANNED_CMAPS",
    "check_matterviz_widget",
    "check_plotly_figure",
    "detect_colorscale_name",
    "extract_plotly_text",
    "is_banned_colorscale",
    "is_matterviz_widget",
    "is_plotly_figure",
    "plotly_to_dict",
    "strip_html",
]

PLOTLY_BANNED_CMAPS = frozenset(
    {
        "jet",
        "rainbow",
        "hsv",
        "gist_rainbow",
        "nipy_spectral",
        "prism",
        "flag",
        "turbo",
        "portland",
        "gist_ncar",
    }
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_AXIS_REF_RE = re.compile(r"^([xy])(\d*)$")
_PARITY_HINT_RE = re.compile(
    r"\b(?:dft|predicted|prediction|pred|mlip|ml|true|reference|ref|actual|target|"
    r"calculated|computed|experiment(?:al)?|measured)\b",
    re.IGNORECASE,
)

# Known start/end RGB signatures for expanded Plotly list colorscales.
_LIST_CMAP_SIGNATURES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "jet": (("rgb(0,0,131)", "#000083"), ("rgb(128,0,0)", "#800000")),
    "rainbow": (("rgb(150,0,90)", "#96005a"), ("rgb(255,0,0)", "#ff0000")),
    "portland": (("rgb(12,51,131)", "#0c3383"), ("rgb(217,30,30)", "#d91e1e")),
    "turbo": (("rgb(48,18,59)", "#30123b"), ("rgb(122,4,3)", "#7a0403")),
}


def _norm_color_token(color: Any) -> str:
    return re.sub(r"\s+", "", str(color or "").strip().lower())


def detect_colorscale_name(cs: Any) -> str | None:
    """Return a canonical lowercase colorscale name (without ``_r``) if recognizable."""
    if isinstance(cs, str):
        raw = cs.strip()
        if not raw:
            return None
        low = raw.lower()
        for suffix in ("_r", "_reversed", " reversed"):
            if low.endswith(suffix):
                low = low[: -len(suffix)].strip()
                break
        return low or None
    if isinstance(cs, Sequence) and not isinstance(cs, (str, bytes)) and len(cs) >= 2:
        first, last = cs[0], cs[-1]
        if (
            isinstance(first, Sequence)
            and not isinstance(first, (str, bytes))
            and len(first) == 2
            and isinstance(last, Sequence)
            and not isinstance(last, (str, bytes))
            and len(last) == 2
        ):
            c0 = _norm_color_token(first[1])
            c1 = _norm_color_token(last[1])
            for name, (starts, ends) in _LIST_CMAP_SIGNATURES.items():
                if (c0 in starts and c1 in ends) or (c0 in ends and c1 in starts):
                    return name
    return None


def is_banned_colorscale(cs: Any) -> str | None:
    """Return the matched banned colorscale name, or ``None`` if allowed/unrecognized."""
    name = detect_colorscale_name(cs)
    if name is not None and name in PLOTLY_BANNED_CMAPS:
        return name
    return None


def strip_html(text: str) -> str:
    """Remove Plotly HTML formatting tags and unescape entities for plain-text checks."""
    if not text:
        return ""
    cleaned = _HTML_BR_RE.sub(" ", str(text))
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    return " ".join(cleaned.split())


def extract_plotly_text(obj: Any) -> str:
    """Extract raw string text from a Plotly title/label spec (string or ``{'text': ...}``)."""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        t = obj.get("text")
        return str(t) if t is not None else ""
    t = getattr(obj, "text", None)
    return str(t) if isinstance(t, str) else ""


def is_plotly_figure(obj: Any) -> bool:
    """Duck-typed check for Plotly ``go.Figure`` / ``BaseFigure`` (zero plotly import)."""
    if obj is None or isinstance(obj, (str, bytes, numbers.Number, Mapping, list, tuple, set)):
        return False
    # Exclude mint.Explanation and Matplotlib objects explicitly.
    if hasattr(obj, "takeaway") and hasattr(obj, "fig"):
        return False
    cls = type(obj)
    mod = getattr(cls, "__module__", "") or ""
    if mod.startswith("matplotlib."):
        return False
    if mod.startswith("plotly.") and callable(getattr(obj, "to_dict", None)):
        return True
    to_dict = getattr(obj, "to_dict", None)
    if not callable(to_dict):
        return False
    # Guard against calling to_dict() on arbitrary containers like pandas DataFrames.
    looks_like_plotly = (
        (hasattr(obj, "data") and hasattr(obj, "layout"))
        or hasattr(obj, "update_layout")
        or "plotly" in cls.__name__.lower()
        or "figure" in cls.__name__.lower()
    )
    if not looks_like_plotly:
        return False
    try:
        d = to_dict()
    except Exception:  # noqa: BLE001
        return False
    return isinstance(d, Mapping) and isinstance(d.get("data"), (list, tuple)) and isinstance(d.get("layout"), Mapping)


def is_matterviz_widget(obj: Any) -> bool:
    """Duck-typed check for ``pymatviz`` ``MatterVizWidget`` instances (zero pymatviz import)."""
    if obj is None or isinstance(obj, (str, bytes, numbers.Number, Mapping, list, tuple, set)):
        return False
    cls = type(obj)
    mro_names = {c.__name__ for c in cls.__mro__}
    mro_mods = [getattr(c, "__module__", "") or "" for c in cls.__mro__]
    if "MatterVizWidget" in mro_names:
        return True
    if any(m.startswith(("pymatviz.widgets", "pymatviz.")) for m in mro_mods) and (
        "widget" in cls.__name__.lower() or callable(getattr(obj, "describe", None))
    ):
        return True
    # Duck-typed test doubles: widget class name + describe() or matterviz traits
    return bool("widget" in cls.__name__.lower() and (callable(getattr(obj, "describe", None)) or any(hasattr(obj, attr) for attr in ("structure", "entries", "band_structs", "patterns", "heatmap_values", "trajectory"))))


def plotly_to_dict(fig: Any) -> dict[str, Any]:
    """Convert a Plotly figure (or already-dict representation) into a plain dict."""
    if isinstance(fig, Mapping):
        data = fig.get("data")
        layout = fig.get("layout")
        return {
            "data": list(data) if isinstance(data, (list, tuple)) else [],
            "layout": dict(layout) if isinstance(layout, Mapping) else {},
        }
    d = fig.to_dict()
    return {
        "data": list(d.get("data") or []),
        "layout": dict(d.get("layout") or {}),
    }


def _axis_layout_key(ref: str) -> str:
    """Map Plotly trace axis ref (``'x'``, ``'x2'``, ``'y3'``) to layout key (``'xaxis'``, ``'xaxis2'``, ...)."""
    m = _AXIS_REF_RE.match(str(ref or "").strip())
    if not m:
        return "xaxis" if str(ref).startswith("x") else "yaxis"
    prefix = "xaxis" if m.group(1) == "x" else "yaxis"
    return f"{prefix}{m.group(2)}"


def _as_float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _numeric_list(seq: Any) -> list[float]:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        try:
            # Handle numpy arrays without requiring numpy import
            seq = list(seq)
        except TypeError:
            return []
    out: list[float] = []
    for v in seq:
        f = _as_float(v)
        if f is not None:
            out.append(f)
    return out


def _flatten_numeric(seq: Any) -> list[float]:
    if seq is None or isinstance(seq, (str, bytes)):
        return []
    f = _as_float(seq)
    if f is not None:
        return [f]
    out: list[float] = []
    try:
        it = iter(seq)
    except TypeError:
        return []
    for item in it:
        out.extend(_flatten_numeric(item))
    return out


def _paired_numeric(xs: Any, ys: Any) -> tuple[list[float], list[float]]:
    if xs is None or ys is None or isinstance(xs, (str, bytes)) or isinstance(ys, (str, bytes)):
        return [], []
    try:
        x_list, y_list = list(xs), list(ys)
    except TypeError:
        return [], []
    ox: list[float] = []
    oy: list[float] = []
    for xv, yv in zip(x_list, y_list):
        fx, fy = _as_float(xv), _as_float(yv)
        if fx is not None and fy is not None:
            ox.append(fx)
            oy.append(fy)
    return ox, oy


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _pearson_and_slope(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, float | None]:
    n = len(xs)
    if n < 2:
        return None, None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None, None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    r = sxy / math.sqrt(sxx * syy)
    slope = sxy / sxx
    return r, slope


def _parity_metrics(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    n = len(xs)
    if n == 0:
        return {}
    diffs = [y - x for x, y in zip(xs, ys)]
    mae = sum(abs(d) for d in diffs) / n
    rmse = math.sqrt(sum(d * d for d in diffs) / n)
    out: dict[str, float] = {"mae": mae, "rmse": rmse}
    mx = sum(xs) / n
    ss_tot = sum((x - mx) ** 2 for x in xs)
    ss_res = sum(d * d for d in diffs)
    if ss_tot > 0:
        out["r2"] = 1.0 - ss_res / ss_tot
    return out


def _trace_colorscales(trace: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Return ``(where_label, colorscale_value)`` pairs present on a trace."""
    found: list[tuple[str, Any]] = []
    if trace.get("colorscale") is not None:
        found.append(("trace.colorscale", trace["colorscale"]))
    marker = trace.get("marker")
    if isinstance(marker, Mapping) and marker.get("colorscale") is not None:
        found.append(("marker.colorscale", marker["colorscale"]))
    line = trace.get("line")
    if isinstance(line, Mapping) and line.get("colorscale") is not None:
        found.append(("line.colorscale", line["colorscale"]))
    return found


def _layout_coloraxes(layout: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for k, v in layout.items():
        if re.match(r"^coloraxis\d*$", str(k)) and isinstance(v, Mapping):
            out[str(k)] = v
    return out


def _subplot_groups(data: Sequence[Mapping[str, Any]], layout: Mapping[str, Any]) -> list[tuple[str, str, list[Mapping[str, Any]]]]:
    """Group Plotly traces by ``(xaxis_ref, yaxis_ref)`` in encounter order."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for trace in data:
        if not isinstance(trace, Mapping):
            continue
        if trace.get("visible") is False or trace.get("visible") == "legendonly":
            continue
        xref = str(trace.get("xaxis") or "x")
        yref = str(trace.get("yaxis") or "y")
        groups.setdefault((xref, yref), []).append(trace)
    if not groups and ("xaxis" in layout or "yaxis" in layout or not data):
        return [("x", "y", [])]
    return [(xr, yr, trs) for (xr, yr), trs in groups.items()]


def _collect_texts_and_sizes(
    data: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any],
) -> tuple[list[tuple[str, float]], list[str]]:
    """Return ``([(raw_text, css_px_size), ...], [all_raw_texts])`` for visible Plotly text."""
    base_font = layout.get("font") if isinstance(layout.get("font"), Mapping) else {}
    base_size = _as_float(base_font.get("size")) or 12.0

    sized: list[tuple[str, float]] = []
    raw_texts: list[str] = []

    def _add(text: str, size: float | None) -> None:
        s = str(text or "").strip()
        if not s:
            return
        raw_texts.append(s)
        sized.append((s, float(size) if size is not None else base_size))

    # Layout title
    title_obj = layout.get("title")
    title_text = extract_plotly_text(title_obj)
    title_font = title_obj.get("font") if isinstance(title_obj, Mapping) and isinstance(title_obj.get("font"), Mapping) else {}
    title_size = _as_float(title_font.get("size")) or round(base_size * 1.4, 1)
    _add(title_text, title_size)

    # Axes titles & tickfonts
    for key, val in layout.items():
        if not re.match(r"^[xy]axis\d*$", str(key)) or not isinstance(val, Mapping):
            continue
        ax_title = val.get("title")
        ax_title_text = extract_plotly_text(ax_title)
        ax_title_font = (
            ax_title.get("font")
            if isinstance(ax_title, Mapping) and isinstance(ax_title.get("font"), Mapping)
            else {}
        )
        ax_title_size = _as_float(ax_title_font.get("size")) or round(base_size * 1.15, 1)
        _add(ax_title_text, ax_title_size)

        tickfont = val.get("tickfont") if isinstance(val.get("tickfont"), Mapping) else {}
        tick_size = _as_float(tickfont.get("size")) or base_size
        ticktext = val.get("ticktext")
        if isinstance(ticktext, Sequence) and not isinstance(ticktext, (str, bytes)) and ticktext:
            for tt in ticktext:
                _add(str(tt), tick_size)
        elif val.get("showticklabels") is not False:
            # Numeric/auto tick labels render at tick_size even when ticktext isn't explicit.
            sized.append((f"{key} ticks", tick_size))

    # Annotations
    for ann in layout.get("annotations") or ():
        if not isinstance(ann, Mapping) or ann.get("visible") is False:
            continue
        ann_text = extract_plotly_text(ann)
        ann_font = ann.get("font") if isinstance(ann.get("font"), Mapping) else {}
        ann_size = _as_float(ann_font.get("size")) or base_size
        _add(ann_text, ann_size)

    # Legend
    legend = layout.get("legend") if isinstance(layout.get("legend"), Mapping) else {}
    leg_font = legend.get("font") if isinstance(legend.get("font"), Mapping) else {}
    leg_size = _as_float(leg_font.get("size")) or base_size
    showlegend = layout.get("showlegend")
    for trace in data:
        if not isinstance(trace, Mapping) or trace.get("visible") is False:
            continue
        tname = trace.get("name")
        if tname and showlegend is not False and trace.get("showlegend") is not False:
            _add(str(tname), leg_size)
        ttext = trace.get("text")
        tfont = trace.get("textfont") if isinstance(trace.get("textfont"), Mapping) else {}
        tsize = _as_float(tfont.get("size")) or base_size
        if isinstance(ttext, str):
            _add(ttext, tsize)
        elif isinstance(ttext, Sequence) and not isinstance(ttext, (str, bytes)):
            for item in ttext:
                if item is not None:
                    _add(str(item), tsize)

    # Coloraxis colorbar titles
    for ca in _layout_coloraxes(layout).values():
        cb = ca.get("colorbar") if isinstance(ca.get("colorbar"), Mapping) else {}
        cb_title = extract_plotly_text(cb.get("title"))
        _add(cb_title, base_size)

    return sized, raw_texts


def _subplot_shapes(layout: Mapping[str, Any], xref: str, yref: str) -> list[tuple[str, float]]:
    """Extract horizontal/vertical reference lines from ``layout.shapes`` for a subplot."""
    refs: list[tuple[str, float]] = []
    for shp in layout.get("shapes") or ():
        if not isinstance(shp, Mapping):
            continue
        if shp.get("type", "line") != "line":
            continue
        s_xref = str(shp.get("xref") or "x")
        s_yref = str(shp.get("yref") or "y")
        x0, x1 = _as_float(shp.get("x0")), _as_float(shp.get("x1"))
        y0, y1 = _as_float(shp.get("y0")), _as_float(shp.get("y1"))
        if y0 is not None and y1 is not None and abs(y0 - y1) < 1e-12:
            if s_yref == yref or (s_yref == "y" and yref == "y"):
                refs.append(("y", y0))
        elif x0 is not None and x1 is not None and abs(x0 - x1) < 1e-12 and (
            s_xref == xref or (s_xref == "x" and xref == "x")
        ):
            refs.append(("x", x0))
    return refs


def _read_plotly_subplot(
    idx: int,
    xref: str,
    yref: str,
    traces: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any],
    cands: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Read traces for one Plotly subplot into a ``figcheck`` panel dict + local issues."""
    from .figcheck import _MAX_POINTS, _crossings, _fmt, _issue

    x_cfg = layout.get(_axis_layout_key(xref))
    y_cfg = layout.get(_axis_layout_key(yref))
    x_cfg = x_cfg if isinstance(x_cfg, Mapping) else {}
    y_cfg = y_cfg if isinstance(y_cfg, Mapping) else {}

    x_label_raw = extract_plotly_text(x_cfg.get("title"))
    y_label_raw = extract_plotly_text(y_cfg.get("title"))
    x_label = strip_html(x_label_raw) or None
    y_label = strip_html(y_label_raw) or None

    panel: dict[str, Any] = {
        "axes": idx,
        "kind": "empty",
        "title": None,
        "x_label": x_label,
        "y_label": y_label,
        "values": {},
        "facts": [],
    }
    facts: list[str] = panel["facts"]
    kinds: list[str] = []
    local_issues: list[dict[str, Any]] = []
    has_intervals = False
    is_parity_hint = bool(
        x_label and y_label and x_label != y_label and _PARITY_HINT_RE.search(x_label) and _PARITY_HINT_RE.search(y_label)
    )

    refs = _subplot_shapes(layout, xref, yref)
    ref_y_levels: list[float] = []
    if refs:
        panel["references"] = [f"{axis}={_fmt(val)}" for axis, val in refs]
        for axis, val in refs:
            cands.other.append((f"reference line {axis}={_fmt(val)}", val))
            if axis == "y":
                ref_y_levels.append(val)

    bars_by_series: dict[str, dict[str, float]] = {}
    bar_orient = "v"
    bar_vals_all: list[float] = []
    bar_has_custom_base = False
    line_series: dict[str, tuple[list[float], list[float]]] = {}
    scatter_means: dict[str, tuple[float, float]] = {}
    box_groups: dict[str, dict[str, float]] = {}
    violin_groups: dict[str, dict[str, float]] = {}
    has_numeric_x = False
    has_numeric_y = False

    for t_i, trace in enumerate(traces):
        ttype = str(trace.get("type") or "scatter").lower()
        tname = strip_html(str(trace.get("name") or "")) or f"{ttype} {t_i + 1}"

        # Error bars on any trace
        for err_key in ("error_y", "error_x"):
            err_cfg = trace.get(err_key)
            if isinstance(err_cfg, Mapping) and err_cfg.get("visible") is not False and err_cfg.get("array") is not None:
                arr = _numeric_list(err_cfg.get("array"))
                if arr:
                    has_intervals = True
                    kinds.append("intervals")

        if ttype == "bar":
            orient = str(trace.get("orientation") or "v").lower()
            bar_orient = orient
            if trace.get("base") is not None:
                bar_has_custom_base = True
            cats_raw = trace.get("x") if orient == "v" else trace.get("y")
            vals_raw = trace.get("y") if orient == "v" else trace.get("x")
            if orient == "v":
                has_numeric_y = True
            else:
                has_numeric_x = True
            vals_map: dict[str, float] = {}
            if vals_raw is not None:
                vals_seq = list(vals_raw) if not isinstance(vals_raw, (str, bytes)) else []
                cats_seq = (
                    list(cats_raw)
                    if cats_raw is not None and not isinstance(cats_raw, (str, bytes))
                    else [str(i) for i in range(len(vals_seq))]
                )
                for ci, (cat, val) in enumerate(zip(cats_seq, vals_seq)):
                    fv = _as_float(val)
                    if fv is None:
                        continue
                    key = strip_html(str(cat))
                    if key in vals_map:
                        key = f"{key} ({ci + 1})"
                    vals_map[key] = fv
                    bar_vals_all.append(fv)
            if vals_map:
                sname = strip_html(str(trace.get("name") or "")) or (f"series {len(bars_by_series) + 1}" if len(traces) > 1 else "bars")
                if sname in bars_by_series:
                    sname = f"{sname} ({t_i + 1})"
                bars_by_series[sname] = vals_map

        elif ttype in {"scatter", "scattergl"}:
            mode = str(trace.get("mode") or "lines+markers").lower()
            xs_num, ys_num = _paired_numeric(trace.get("x"), trace.get("y"))
            if xs_num and ys_num:
                has_numeric_x = True
                has_numeric_y = True
            elif trace.get("y") is not None and _numeric_list(trace.get("y")):
                has_numeric_y = True
                # Categorical x with numeric y -> treat as named points
                y_list = list(trace.get("y") or [])
                x_list = list(trace.get("x") or range(len(y_list)))
                pts_map: dict[str, float] = {}
                for ci, (xc, yv) in enumerate(zip(x_list, y_list)):
                    fv = _as_float(yv)
                    if fv is not None:
                        k = strip_html(str(xc))
                        if k in pts_map:
                            k = f"{k} ({ci + 1})"
                        pts_map[k] = fv
                if pts_map:
                    kinds.append("points")
                    panel["values"].setdefault("points", {}).update(pts_map)
                    cands.add_group(pts_map, "" if len(traces) == 1 else tname)
                    if len(pts_map) >= 2:
                        ranked = sorted(pts_map.items(), key=lambda kv: kv[1], reverse=True)
                        facts.append(
                            f"{tname}: highest {ranked[0][0]} {_fmt(ranked[0][1])}; "
                            f"lowest {ranked[-1][0]} {_fmt(ranked[-1][1])}"
                        )
                continue

            if len(xs_num) >= 2 and "lines" in mode:
                lname = strip_html(str(trace.get("name") or "")) or f"line {len(line_series) + 1}"
                if lname in line_series:
                    lname = f"{lname} ({t_i + 1})"
                line_series[lname] = (xs_num, ys_num)

            if len(xs_num) >= 2 and ("markers" in mode or "lines" not in mode):
                kinds.append("scatter")
                sname = strip_html(str(trace.get("name") or "")) or f"points {len(panel['values'].get('scatter', {})) + 1}"
                n_pts = len(xs_num)
                mx = sum(xs_num) / n_pts
                my = sum(ys_num) / n_pts
                entry: dict[str, Any] = {
                    "n": n_pts,
                    "x_range": [min(xs_num), max(xs_num)],
                    "y_range": [min(ys_num), max(ys_num)],
                }
                r, slope = _pearson_and_slope(xs_num, ys_num)
                if r is not None and slope is not None:
                    entry.update(r=round(r, 4), slope=float(slope))
                    cands.other += [(f"{sname} correlation r", r), (f"{sname} slope", float(slope))]
                pm = _parity_metrics(xs_num, ys_num)
                if pm:
                    entry["mae"] = round(pm["mae"], 6)
                    entry["rmse"] = round(pm["rmse"], 6)
                    cands.other += [(f"{sname} MAE", pm["mae"]), (f"{sname} RMSE", pm["rmse"])]
                    if "r2" in pm:
                        entry["r2"] = round(pm["r2"], 4)
                        cands.other.append((f"{sname} R²", pm["r2"]))
                if is_parity_hint and pm:
                    r2_str = f", R² = {pm['r2']:.3f}" if "r2" in pm else ""
                    facts.append(
                        f"{sname}: n = {n_pts}, MAE = {_fmt(pm['mae'])}, RMSE = {_fmt(pm['rmse'])}{r2_str}"
                    )
                elif r is not None and slope is not None:
                    facts.append(f"{sname}: r = {r:.2f} across {n_pts} points; slope {_fmt(slope)} per x unit")
                scatter_means[sname] = (mx, my)
                cands.other += [
                    (f"{sname} n", float(n_pts)),
                    (f"{sname} mean x", mx),
                    (f"{sname} mean y", my),
                    (f"{sname} max y", max(ys_num)),
                    (f"{sname} min y", min(ys_num)),
                    (f"{sname} max x", max(xs_num)),
                    (f"{sname} min x", min(xs_num)),
                ]
                panel["values"].setdefault("scatter", {})[sname] = entry

        elif ttype in {"heatmap", "histogram2d", "histogram2dcontour", "contour"}:
            z_vals = _flatten_numeric(trace.get("z"))
            if z_vals:
                kinds.append("heatmap")
                lo, hi = min(z_vals), max(z_vals)
                mean_v = sum(z_vals) / len(z_vals)
                svals = sorted(z_vals)
                med_v = _quantile(svals, 0.5)
                panel["values"]["heatmap"] = {
                    "cells": len(z_vals),
                    "min": lo,
                    "max": hi,
                    "mean": mean_v,
                    "median": med_v,
                }
                facts.append(f"heatmap cells span {_fmt(lo)}–{_fmt(hi)} (median {_fmt(med_v)}, {len(z_vals)} cells)")
                cands.other += [
                    ("highest cell", hi),
                    ("lowest cell", lo),
                    ("mean cell", mean_v),
                    ("median cell", med_v),
                ]
                cands.pairs.append(("highest vs lowest cell", hi, lo))
                if lo > 0:
                    cands.other.append(("highest/lowest cell ratio", hi / lo))
                if len(z_vals) <= 64:
                    cands.add_group({f"cell {ci}": v for ci, v in enumerate(z_vals)}, "heatmap")
            elif ttype in {"histogram2d", "histogram2dcontour"}:
                xs_num, ys_num = _paired_numeric(trace.get("x"), trace.get("y"))
                if xs_num and ys_num:
                    has_numeric_x = True
                    has_numeric_y = True
                    kinds.append("histogram2d")
                    pm = _parity_metrics(xs_num, ys_num)
                    entry = {
                        "n": len(xs_num),
                        "x_range": [min(xs_num), max(xs_num)],
                        "y_range": [min(ys_num), max(ys_num)],
                    }
                    if pm:
                        entry.update(mae=round(pm["mae"], 6), rmse=round(pm["rmse"], 6))
                        cands.other += [(f"{tname} MAE", pm["mae"]), (f"{tname} RMSE", pm["rmse"])]
                        if "r2" in pm:
                            entry["r2"] = round(pm["r2"], 4)
                            cands.other.append((f"{tname} R²", pm["r2"]))
                    panel["values"].setdefault("histogram2d", {})[tname] = entry
                    cands.other.append((f"{tname} n", float(len(xs_num))))
                    facts.append(
                        f"{tname}: {len(xs_num)} points spanning x={_fmt(min(xs_num))}–{_fmt(max(xs_num))}, "
                        f"y={_fmt(min(ys_num))}–{_fmt(max(ys_num))}"
                    )

        elif ttype == "histogram":
            orient = str(trace.get("orientation") or "v").lower()
            vals = _numeric_list(trace.get("x") if orient == "v" else trace.get("y"))
            if vals:
                if orient == "v":
                    has_numeric_x = True
                else:
                    has_numeric_y = True
                kinds.append("histogram")
                svals = sorted(vals)
                lo, hi = svals[0], svals[-1]
                mean_v = sum(vals) / len(vals)
                med_v = _quantile(svals, 0.5)
                panel["values"].setdefault("histogram", {})[tname] = {
                    "n": len(vals),
                    "min": lo,
                    "max": hi,
                    "mean": mean_v,
                    "median": med_v,
                }
                facts.append(f"{tname}: n = {len(vals)}, median {_fmt(med_v)}, range {_fmt(lo)}–{_fmt(hi)}")
                cands.add_group({"median": med_v, "mean": mean_v, "min": lo, "max": hi}, tname)

        elif ttype in {"box", "violin"}:
            orient = str(trace.get("orientation") or ("h" if trace.get("x") is not None and trace.get("y") is None else "v")).lower()
            vals_raw = trace.get("y") if orient == "v" else trace.get("x")
            cats_raw = trace.get("x") if orient == "v" else trace.get("y")
            if orient == "v":
                has_numeric_y = True
            else:
                has_numeric_x = True
            target_groups = box_groups if ttype == "box" else violin_groups

            vals_seq = list(vals_raw) if vals_raw is not None and not isinstance(vals_raw, (str, bytes)) else []
            grouped: dict[str, list[float]] = {}
            if cats_raw is not None and not isinstance(cats_raw, (str, bytes)):
                cats_seq = list(cats_raw)
                for cat, v in zip(cats_seq, vals_seq):
                    fv = _as_float(v)
                    if fv is not None:
                        grouped.setdefault(strip_html(str(cat)), []).append(fv)
            else:
                nums = [fv for v in vals_seq if (fv := _as_float(v)) is not None]
                if nums:
                    grouped[tname] = nums

            for gname, gvals in grouped.items():
                svals = sorted(gvals)
                q1 = _quantile(svals, 0.25)
                med = _quantile(svals, 0.50)
                q3 = _quantile(svals, 0.75)
                key = gname if gname not in target_groups else f"{gname} ({t_i + 1})"
                target_groups[key] = {
                    "median": med,
                    "q1": q1,
                    "q3": q3,
                    "iqr": q3 - q1,
                    "min": svals[0],
                    "max": svals[-1],
                }

    # Summarize bars
    if bars_by_series:
        kinds.append("bars")
        panel["values"]["bars"] = bars_by_series
        for sname, vals in bars_by_series.items():
            cands.add_group(vals, "" if len(bars_by_series) == 1 else sname)
            if len(vals) >= 2:
                ranked = sorted(vals.items(), key=lambda kv: kv[1], reverse=True)
                (top, vt), (second, v2) = ranked[0], ranked[1]
                low, vl = ranked[-1]
                prefix = "" if len(bars_by_series) == 1 else f"{sname}: "
                gap = vt - v2
                fact = f"{prefix}highest {top} {_fmt(vt)}, {_fmt(gap)} above {second} ({_fmt(v2)})"
                if v2 > 0 and vt > 0:
                    fact += f", {vt / v2:.2f}×"
                facts.append(fact + f"; lowest {low} {_fmt(vl)}")
        if len(bars_by_series) > 1:
            cats = {c for vals in bars_by_series.values() for c in vals}
            for cat in sorted(cats):
                row = {s: vals[cat] for s, vals in bars_by_series.items() if cat in vals}
                if len(row) >= 2:
                    cands.add_group(row, cat)

        # Truncated baseline check on bar charts
        val_ax_cfg = y_cfg if bar_orient == "v" else x_cfg
        ax_type = str(val_ax_cfg.get("type") or "linear").lower()
        ax_range = val_ax_cfg.get("range")
        if (
            ax_type != "log"
            and not bar_has_custom_base
            and bar_vals_all
            and isinstance(ax_range, Sequence)
            and len(ax_range) == 2
        ):
            r0, r1 = _as_float(ax_range[0]), _as_float(ax_range[1])
            if r0 is not None and r1 is not None:
                lo_lim, hi_lim = min(r0, r1), max(r0, r1)
                if (min(bar_vals_all) >= 0 and lo_lim > 0) or (max(bar_vals_all) <= 0 and hi_lim < 0):
                    local_issues.append(
                        _issue(
                            "bar_baseline_nonzero",
                            "error",
                            f"Bar length is read from zero, but the value axis runs{_fmt(lo_lim)}–{_fmt(hi_lim)}, "
                            "so bar lengths overstate the differences.",
                            "Let the value axis include 0 (remove range truncation or set rangemode='tozero'), "
                            "or draw points instead of bars if differences are what matters.",
                            idx,
                        )
                    )

    # Summarize lines
    if line_series:
        kinds.append("lines")
        panel["values"]["lines"] = {
            n: {
                "x": xs if len(xs) <= _MAX_POINTS else [xs[0], xs[-1]],
                "y": ys if len(ys) <= _MAX_POINTS else [ys[0], ys[-1]],
                "n": len(ys),
            }
            for n, (xs, ys) in line_series.items()
        }
        ends: dict[str, float] = {}
        peaks_x: dict[str, float] = {}
        for name, (xs, ys) in line_series.items():
            cands.series.append((name, xs, ys))
            for level in ref_y_levels:
                for xc in _crossings(xs, ys, [level] * len(ys)):
                    facts.append(f"{name} crosses {_fmt(level)} near x={_fmt(xc)}")
                    cands.other.append((f"{name} crosses {_fmt(level)} at x", xc))
            start, end = ys[0], ys[-1]
            imax = max(range(len(ys)), key=ys.__getitem__)
            imin = min(range(len(ys)), key=ys.__getitem__)
            change = end - start
            fact = f"{name}: {_fmt(start)} at x={_fmt(xs[0])} → {_fmt(end)} at x={_fmt(xs[-1])} ({change:+.3g}"
            if start != 0:
                fact += f", {100 * change / abs(start):+.0f}%"
            fact += ")"
            if imax not in (0, len(ys) - 1):
                fact += f"; peak {_fmt(ys[imax])} at x={_fmt(xs[imax])}"
            facts.append(fact)
            ends[name] = end
            cands.add_group(
                {"start": start, "end": end, "max": ys[imax], "min": ys[imin], "mean": sum(ys) / len(ys)},
                name,
            )
            cands.other.append((f"{name} peak at x", xs[imax]))
            peaks_x[name] = xs[imax]
            cands.other.append((f"{name} low at x", xs[imin]))
            if len(ys) <= _MAX_POINTS:
                for xv, yv in zip(xs, ys):
                    cands.levels.append((f"{name} at x={_fmt(xv)}", yv))
                    cands.other.append((f"x={_fmt(xv)}", xv))
            if len(xs) >= 2 and xs[-1] != xs[0]:
                cands.other.append((f"{name} slope per x", change / (xs[-1] - xs[0])))
        if len(line_series) >= 2:
            cands.add_group(ends, "end values")
            names = list(line_series)
            for i, a in enumerate(names):
                for b in names[i + 1 :]:
                    cands.pairs.append((f"peak x of {a} vs {b}", peaks_x[a], peaks_x[b]))
                    (xa, ya), (xb, yb) = line_series[a], line_series[b]
                    if xa == xb:
                        if len(ya) <= _MAX_POINTS:
                            for xv, va, vb in zip(xa, ya, yb):
                                cands.pairs.append((f"{a} vs {b} at x={_fmt(xv)}", va, vb))
                        for xc in _crossings(xa, ya, yb):
                            facts.append(f"{a} and {b} cross near x={_fmt(xc)}")
                            cands.other.append((f"{a}/{b} crossing x", xc))

    # Summarize boxplots & violins
    for gkind, groups in (("boxplot", box_groups), ("violin", violin_groups)):
        if not groups:
            continue
        kinds.append(gkind)
        panel["values"][gkind] = groups
        cands.add_group({g: d["median"] for g, d in groups.items()}, f"{gkind} medians")
        for g, d in groups.items():
            cands.other += [
                (f"{g} Q1", d["q1"]),
                (f"{g} Q3", d["q3"]),
                (f"{g} IQR", d["iqr"]),
                (f"{g} min", d["min"]),
                (f"{g} max", d["max"]),
            ]
            cands.pairs.append((f"{g} Q3 vs Q1", d["q3"], d["q1"]))
        if len(groups) >= 2:
            ranked = sorted(groups.items(), key=lambda kv: kv[1]["median"], reverse=True)
            (top, dt), (low, dl) = ranked[0], ranked[-1]
            facts.append(
                f"highest {gkind} median {top} {_fmt(dt['median'])} "
                f"(IQR {_fmt(dt['q1'])}–{_fmt(dt['q3'])}); lowest {low} {_fmt(dl['median'])}"
            )
        else:
            g, d = next(iter(groups.items()))
            facts.append(
                f"{g}: {gkind} median {_fmt(d['median'])}, IQR {_fmt(d['q1'])}–{_fmt(d['q3'])}, "
                f"range {_fmt(d['min'])}–{_fmt(d['max'])}"
            )

    if len(scatter_means) >= 2:
        snames = list(scatter_means)
        for axis_i, axis in enumerate(("x", "y")):
            vals = [v[axis_i] for v in scatter_means.values()]
            if len({round(v, 12) for v in vals}) > 1:
                for i, a in enumerate(snames):
                    for b in snames[i + 1 :]:
                        cands.pairs.append((f"mean {axis} of {a} vs {b}", scatter_means[a][axis_i], scatter_means[b][axis_i]))

    # Unlabelled numeric value axes
    if has_numeric_x and not x_label and x_cfg.get("visible") is not False:
        local_issues.append(
            _issue(
                "axis_unlabelled",
                "warning",
                f"Axes {idx} has numbers on its x axis but no label saying what they measure.",
                "fig.update_xaxes(title_text='Quantity (unit)').",
                idx,
            )
        )
    if has_numeric_y and not y_label and y_cfg.get("visible") is not False:
        local_issues.append(
            _issue(
                "axis_unlabelled",
                "warning",
                f"Axes {idx} has numbers on its y axis but no label saying what they measure.",
                "fig.update_yaxes(title_text='Quantity (unit)').",
                idx,
            )
        )

    panel["kind"] = "+".join(dict.fromkeys(kinds)) or "empty"
    return panel, local_issues, has_intervals


def check_plotly_figure(
    fig: Any,
    claim: str | None = None,
    *,
    width: str | int = "chat",
    strict_claims: bool | None = None,
) -> Any:
    """Audit a Plotly ``go.Figure`` (or duck-typed figure) against its own data and reading width.

    Returns a :class:`mintfig.figcheck.FigureCheck` with the exact same schema as
    :func:`mintfig.figcheck.check`.
    """
    from .figcheck import (
        _ASCII_MINUS,
        _DOUBLED,
        _JUNK,
        _UNCERTAINTY_WORDS,
        _UNIT_IN_LABEL,
        _UNRESOLVED_FMT,
        BLOCKING,
        MIN_TEXT_PX,
        WIDTHS,
        FigureCheck,
        _Candidates,
        _claim_issues,
        _issue,
    )

    if isinstance(width, str):
        if width not in WIDTHS:
            raise ValueError(f"width= must be one of {sorted(WIDTHS)} or a number of pixels, not {width!r}.")
        width_px = WIDTHS[width]
    else:
        width_px = int(width)
        if width_px <= 0:
            raise ValueError("width= in pixels must be positive.")

    fig_dict = plotly_to_dict(fig)
    data = fig_dict["data"]
    layout = fig_dict["layout"]

    cands = _Candidates()
    panels: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    any_intervals = False

    groups = _subplot_groups(data, layout)
    for idx, (xref, yref, traces) in enumerate(groups):
        panel, local_issues, has_iv = _read_plotly_subplot(idx, xref, yref, traces, layout, cands)
        panels.append(panel)
        issues.extend(local_issues)
        any_intervals = any_intervals or has_iv

    # Collect visible text, font sizes, malformed text, and ASCII minus
    sized_texts, raw_texts = _collect_texts_and_sizes(data, layout)
    plain_texts = [strip_html(t) for t in raw_texts]
    all_text = " ".join(plain_texts)

    # Display sizing & text_too_small
    fig_w = _as_float(layout.get("width")) or 700.0
    fig_h = _as_float(layout.get("height")) or 450.0
    shown = min(float(width_px), fig_w)
    scale = shown / fig_w if fig_w > 0 else 1.0
    scaled_sizes = sorted(((sz * scale, txt) for txt, sz in sized_texts), key=lambda pair: pair[0])
    min_text_px = round(scaled_sizes[0][0], 1) if scaled_sizes else None

    small = [(px, txt) for px, txt in scaled_sizes if px < MIN_TEXT_PX]
    if small:
        need_px = MIN_TEXT_PX / scale if scale > 0 else MIN_TEXT_PX
        sample = ", ".join(f"{strip_html(txt)[:30]!r} {px:.1f} px" for px, txt in small[:3])
        if scale < 0.999:
            why = (
                f"The {round(fig_w)} px figure is shown {round(shown)} px wide, "
                f"so text shrinks to {scale:.0%} of its layout size."
            )
            hint = (
                f"Set fig.update_layout(width={round(shown)}, font=dict(size={math.ceil(MIN_TEXT_PX + 1)})) "
                f"or raise font sizes to at least {math.ceil(need_px)} px."
            )
        else:
            why = f"Text under {MIN_TEXT_PX:g} px is too small to read comfortably."
            hint = f"Raise font sizes to at least {math.ceil(need_px)} px (fig.update_layout(font=dict(size={math.ceil(need_px)})))."
        issues.append(
            _issue(
                "text_too_small",
                "warning",
                f"{len(small)} text(s) under {MIN_TEXT_PX:g} px as read: {sample}. {why}",
                hint,
            )
        )

    # Malformed text & ASCII minus
    faults: list[str] = []
    ascii_minus_hits: list[str] = []
    for raw in dict.fromkeys(raw_texts):
        no_math = re.sub(r"\$[^$]*\$", "", raw)
        plain = strip_html(no_math)
        if "%%" in plain:
            faults.append(f"doubled %: {plain[:40]!r}")
        m = _DOUBLED.search(plain)
        if m and not m.group(1).isdigit():
            faults.append(f"repeated words {m.group(0)!r}: {plain[:40]!r}")
        if _ASCII_MINUS.search(plain) and not re.search(r"\d{4}-\d{2}", plain):
            ascii_minus_hits.append(f"{plain[:40]!r}")
        if _JUNK.search(plain):
            faults.append(f"junk value: {plain[:40]!r}")
        if _UNRESOLVED_FMT.search(plain):
            faults.append(f"unresolved placeholder: {plain[:40]!r}")
    if faults:
        issues.append(
            _issue(
                "text_malformed",
                "warning",
                f"Malformed drawn text: {'; '.join(faults[:4])}.",
                "Fix the format string: one '%', no repeated words, no unresolved '{...}' placeholders, "
                "and drop NaN/None values before labelling.",
            )
        )
    if ascii_minus_hits:
        advisories.append(
            _issue(
                "ascii_minus",
                "warning",
                f"ASCII hyphen used as minus sign: {'; '.join(ascii_minus_hits[:4])}.",
                "Use the typographic minus sign '\N{MINUS SIGN}' (U+2212) for negative numbers.",
            )
        )

    # Banned / rainbow colormaps across traces and layout coloraxes
    banned_found: list[str] = []
    for trace in data:
        if not isinstance(trace, Mapping) or trace.get("visible") is False:
            continue
        for _, cs in _trace_colorscales(trace):
            hit = is_banned_colorscale(cs)
            if hit is not None:
                banned_found.append(hit)
    for ca in _layout_coloraxes(layout).values():
        if ca.get("colorscale") is not None:
            hit = is_banned_colorscale(ca["colorscale"])
            if hit is not None:
                banned_found.append(hit)
    banned_unique = sorted(set(banned_found))
    if banned_unique:
        names = ", ".join(banned_unique)
        issues.append(
            _issue(
                "rainbow_colormap",
                "error",
                f"Rainbow colormap ({names}) invents boundaries and fails for colour-blind readers.",
                "Use 'Viridis' or 'Cividis' for one-sided values, 'RdBu_r' centred on 0 for signed ones.",
            )
        )

    # Intervals unlabelled
    if any_intervals and not _UNCERTAINTY_WORDS.search(all_text):
        issues.append(
            _issue(
                "interval_unlabelled",
                "warning",
                "The figure draws error bars or bands but never says what they are.",
                "Name the interval where it is read: '95% CI, 5 seeds' or '±1 s.d., n = 12' in the "
                "axis label, title or legend.",
            )
        )

    # Units & claim check
    fig_units: list[str | None] = [None]
    for p in panels:
        for lbl in (p.get("x_label"), p.get("y_label")):
            m = _UNIT_IN_LABEL.search(lbl or "")
            if m and m.group(1).strip() not in fig_units:
                fig_units.append(m.group(1).strip())

    headline = strip_html(extract_plotly_text(layout.get("title"))) or None
    claim_text = claim if claim is not None else headline
    claim_report = None
    if claim_text:
        claim_report, claim_issues, claim_advisories = _claim_issues(
            claim_text,
            fig_units,
            cands,
            from_headline=claim is None,
            context=all_text,
            strict_claims=strict_claims,
        )
        issues.extend(claim_issues)
        advisories.extend(claim_advisories)
    else:
        advisories.append(
            _issue(
                "no_headline",
                "warning",
                "The figure has no title, so the reader has to find the point themselves.",
                "fig.update_layout(title='<the takeaway, with its number>'), or pass claim= to check the reply's sentence.",
            )
        )

    order = {"error": 0, "claim_number_mismatch": 1}
    issues.sort(key=lambda i: order.get(i["severity"], order.get(i["rule"], 2)))
    for i in issues:
        i["blocks_ship"] = i["severity"] == "error" or i["rule"] in BLOCKING
    for a in advisories:
        a["blocks_ship"] = False
    ship = not any(i["blocks_ship"] for i in issues)

    display: dict[str, Any] = {
        "png_px": [round(fig_w), round(fig_h)],
        "shown_px": [round(shown), round(fig_h * scale)],
        "width_px": width_px,
        "min_text_px": min_text_px,
        "texts": len(raw_texts),
        "backend": "plotly",
    }

    return FigureCheck(
        ship=ship,
        claim=claim_report,
        issues=issues,
        advisories=advisories,
        panels=panels,
        display=display,
    )


def check_matterviz_widget(
    widget: Any,
    claim: str | None = None,
    *,
    width: str | int = "chat",
    strict_claims: bool | None = None,
) -> Any:
    """Audit a duck-typed ``pymatviz`` ``MatterVizWidget`` (zero pymatviz import)."""
    from .figcheck import (
        WIDTHS,
        FigureCheck,
        _Candidates,
        _claim_issues,
        _fmt,
    )

    width_px = WIDTHS[width] if isinstance(width, str) and width in WIDTHS else int(width)
    cls_name = type(widget).__name__
    cands = _Candidates()
    facts: list[str] = []
    values: dict[str, Any] = {}
    title: str | None = None

    desc: Any = None
    if callable(getattr(widget, "describe", None)):
        try:
            desc = widget.describe()
        except Exception:  # noqa: BLE001
            desc = None

    if isinstance(desc, Mapping):
        for k, v in desc.items():
            if isinstance(v, (str, int, float, bool)):
                values[str(k)] = v
                fv = _as_float(v)
                if fv is not None:
                    cands.levels.append((str(k), fv))
                    facts.append(f"{k}: {_fmt(fv)}")
                elif isinstance(v, str) and v.strip():
                    if k in {"formula", "title", "name", "chemsys"} and title is None:
                        title = v.strip()
                    facts.append(f"{k}: {v.strip()}")
    else:
        for attr in ("formula", "title", "name"):
            v = getattr(widget, attr, None)
            if isinstance(v, str) and v.strip():
                title = v.strip()
                break
        if hasattr(widget, "entries") and isinstance(widget.entries, Sequence):
            n_entries = len(widget.entries)
            values["n_entries"] = n_entries
            cands.other.append(("entries", float(n_entries)))
            facts.append(f"{cls_name}: {n_entries} entries")
        if hasattr(widget, "heatmap_values") and isinstance(widget.heatmap_values, Mapping):
            num_map = {str(k): fv for k, v in widget.heatmap_values.items() if (fv := _as_float(v)) is not None}
            if num_map:
                values["elements"] = len(num_map)
                cands.add_group(num_map, "elements")
                facts.append(
                    f"{cls_name}: {len(num_map)} elements ({_fmt(min(num_map.values()))}–{_fmt(max(num_map.values()))})"
                )

    panel = {
        "axes": 0,
        "kind": f"matterviz.{cls_name}",
        "title": title,
        "x_label": None,
        "y_label": None,
        "values": values,
        "facts": facts,
    }

    issues: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    claim_report = None
    if claim:
        claim_report, claim_issues, claim_advisories = _claim_issues(
            claim,
            [None],
            cands,
            from_headline=False,
            context=" ".join(facts),
            strict_claims=strict_claims,
        )
        issues.extend(claim_issues)
        advisories.extend(claim_advisories)

    for i in issues:
        i["blocks_ship"] = i["severity"] == "error"
    for a in advisories:
        a["blocks_ship"] = False
    ship = not any(i["blocks_ship"] for i in issues)

    return FigureCheck(
        ship=ship,
        claim=claim_report,
        issues=issues,
        advisories=advisories,
        panels=[panel],
        display={
            "png_px": None,
            "shown_px": None,
            "width_px": width_px,
            "min_text_px": None,
            "backend": "matterviz",
            "widget": cls_name,
        },
    )
