"""From a data file to a panel: the form is chosen by what the columns are."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .registry import IMAGE_SUFFIXES, TABLE_SUFFIXES, _flat, _path, fail, load_array, load_columns

__all__ = ["panel_for"]

_UNIT = re.compile(r"^(?P<label>.*?)\s*[\(\[](?P<unit>[^\)\]]+)[\)\]]\s*$")
_X_NAMES = ("time", "t", "step", "steps", "epoch", "iteration", "day", "days", "hour", "hours", "week", "month", "year", "date", "batch", "distance", "depth", "position",
            "temperature", "energy", "wavelength", "wavenumber", "frequency", "angle", "2theta", "twotheta", "q", "x")  # fmt: skip
_GROUPS = ("condition", "treatment", "genotype", "arm", "group", "cluster", "celltype", "strain", "line", "method", "model", "variant", "series", "sample", "class")


def _pick(cols: Mapping[str, Any], *names: str) -> str | None:
    """The column called one of ``names``, ignoring case, punctuation and a unit in brackets."""
    flat = {_flat(_split(k)[0]): k for k in cols}
    return next((flat[_flat(n)] for n in names if _flat(n) in flat), None)


def _split(name: str) -> tuple[str, str | None]:
    m = _UNIT.match(name)
    return (m["label"], m["unit"]) if m else (name, None)


def _axis(spec: dict[str, Any], name: str, label: str, unit: str) -> None:
    text, u = _split(name)
    pretty = text.replace("_", " ").strip()
    spec[label] = pretty[:1].upper() + pretty[1:] if pretty.islower() else pretty
    if u:
        spec[unit] = u


def panel_for(source: str | Path, *, base: Path | None = None) -> Any:
    """A panel spec (or, for lab formats, a mintmatter panel) that suits the file."""
    p = _path(str(source), base)
    suffix = p.suffix.lower()
    if suffix in {".npy", ".npz"} or suffix in IMAGE_SUFFIXES:
        arr, _, _ = load_array(str(p))
        if arr.ndim == 3 and arr.shape[2] not in (3, 4):
            raise fail(f"{p.name} is a stack of shape {arr.shape}.", "Save one 2-D slice, or a projection.")
        return {"kind": "field", "data": str(source)}
    if suffix not in TABLE_SUFFIXES:
        return _lab_file(p)
    return _table(load_columns(str(p)), str(source), p.name)


def _lab_file(p: Path) -> Any:
    try:
        from mintmatter.agent import auto
    except ImportError:
        raise fail(
            f"{p.name}: mintfig does not read {p.suffix or 'this'} files.",
            "Install mintmatter for CIF, XRD, spectra, electrochemistry and microscopy files, or convert it to CSV.",
            "unsupported_file",
        ) from None
    return auto(p)


def _table(cols: dict[str, np.ndarray], source: str, name: str) -> dict[str, Any]:
    text = [k for k, v in cols.items() if v.dtype == object]
    nums = [k for k, v in cols.items() if v.dtype != object]
    if not nums:
        raise fail(f"{name} has no numeric columns.", "Check the delimiter and the header row.")
    spec: dict[str, Any] = {"data": source}
    group = _pick({k: 0 for k in text}, *_GROUPS) or next((k for k in text if 1 < len(set(cols[k])) <= 12), None)

    fold, p = _pick(cols, "log2foldchange", "log2fc", "logfc", "lfc", "avg_log2fc"), _pick(cols, "padj", "adj_pval", "adj.p.val", "p_val_adj", "qvalue", "fdr", "pvalue", "p_value", "pval", "p")
    if fold and p:
        out = {"kind": "volcano", **spec, "x": fold, "p": p}
        if text:
            out["names"] = _pick({k: 0 for k in text}, "gene", "symbol", "protein", "name", "feature", "id") or text[0]
        if _flat(p) in {"pvalue", "pval", "p"}:
            out["p_label"] = "P"
        return out

    for a, b, m in (("umap1", "umap2", "UMAP"), ("tsne1", "tsne2", "t-SNE "), ("pc1", "pc2", "PC"), ("pca1", "pca2", "PC")):
        if (x := _pick(cols, a)) and (y := _pick(cols, b)):
            return {"kind": "embedding", **spec, "x": x, "y": y, "method": m, **({"group": group} if group else {})}

    t, e = _pick(cols, "time", "duration", "months", "days", "years", "os_time", "pfs_time", "followup"), _pick(cols, "event", "status", "died", "death", "os_event", "pfs_event")
    if t and e and set(np.unique(cols[e][np.isfinite(cols[e])] if cols[e].dtype != object else [9])) <= {0.0, 1.0}:
        out = {"kind": "survival", **spec, "time": t, "event": e, **({"group": group} if group else {})}
        _axis(out, t, "x_label", "x_unit")
        if _flat(_split(t)[0]) in {"months", "days", "years"} and "x_unit" not in out:
            out.update(x_label="Time", x_unit=_split(t)[0].lower())
        return out

    lo, hi = _pick(cols, "low", "lower", "ci_low", "ci_lower", "lcl"), _pick(cols, "high", "upper", "ci_high", "ci_upper", "ucl")
    est = _pick(cols, "estimate", "effect", "hr", "or", "rr", "coef", "beta", "mean")
    if lo and hi and est and text:
        long = {"hr": "Hazard ratio", "or": "Odds ratio", "rr": "Risk ratio"}.get(_flat(est))
        return {"kind": "forest", **spec, "name": text[0], "estimate": est, "low": lo, "high": hi, **({"effect_label": long} if long else {}), **({"n": n} if (n := _pick(cols, "n", "weight")) else {})}

    true, pred = _pick(cols, "true", "observed", "actual", "reference", "dft", "experiment"), _pick(cols, "predicted", "prediction", "pred", "model")
    if true in nums and pred in nums:
        out = {"kind": "scatter", **spec, "x": true, "y": pred, "identity": True}
        _axis(out, true, "x_label", "x_unit")
        _axis(out, pred, "y_label", "y_unit")
        return out

    d, r = _pick(cols, "dose", "concentration", "conc"), _pick(cols, "response", "inhibition", "viability", "signal", "activity", "value")
    if d in nums and r in nums and (cols[d][np.isfinite(cols[d])] > 0).all() and len(np.unique(cols[d])) >= 5:
        out = {"kind": "dose", **spec, "dose": d, "response": r, **({"group": group} if group else {})}
        _axis(out, d, "x_label", "dose_unit")
        _axis(out, r, "y_label", "unit")
        return out

    x = next((k for n in _X_NAMES if (k := _pick({c: 0 for c in nums}, n)) and len(np.unique(cols[k])) >= 3), None)
    rest = [k for k in nums if k != x and _flat(k) not in {"replicate", "rep", "id", "index", "seed"}]
    if x and rest and len(np.unique(cols[x])) >= 5:
        out = {"kind": "lines", **spec, "x": x}
        _axis(out, x, "x_label", "x_unit")
        if group or len(rest) == 1:
            out.update(y=rest[0], **({"group": group} if group else {}))
            _axis(out, rest[0], "y_label", "unit")
        return out

    if len(text) >= 2 and len(nums) == 1:
        a, b = text[:2]
        cells = {(i, j) for i, j in zip(cols[a], cols[b], strict=True)}
        if len(cells) == cols[a].size:
            sums = [float(cols[nums[0]][cols[a] == k].sum()) for k in set(cols[a])]
            if min(sums) > 0 and max(sums) - min(sums) < 0.02 * max(sums) and (abs(max(sums) - 100) < 2 or abs(max(sums) - 1) < 0.02):
                return {"kind": "stack", **spec, "sample": a, "part": b, "value": nums[0]}
        out = {"kind": "bars", **spec, "name": a, "group": b, "value": nums[0]}
        _axis(out, nums[0], "y_label", "unit")
        return out

    if text and len(set(cols[text[0]])) == cols[text[0]].size and len(rest) >= 4:
        return {"kind": "heatmap", **spec, **({"cluster": "rows"} if cols[text[0]].size >= 12 else {})}

    if group and rest:
        out = {**spec, "group": group, "value": rest[0]}
        _axis(out, rest[0], "y_label", "unit")
        sizes = [int((cols[group] == k).sum()) for k in set(cols[group])]
        if min(sizes) >= 3:
            return {"kind": "groups", **out}
        out["name"] = out.pop("group")
        return {"kind": "bars", **out}
    if text and rest:
        out = {"kind": "bars", **spec, "name": text[0], "value": rest[0]}
        _axis(out, rest[0], "y_label", "unit")
        return out
    if len(nums) == 2:
        out = {"kind": "scatter", **spec, "x": nums[0], "y": nums[1], "fit": True}
        _axis(out, nums[0], "x_label", "x_unit")
        _axis(out, nums[1], "y_label", "y_unit")
        return out
    if len(nums) >= 12:
        return {"kind": "heatmap", **spec}
    return {"kind": "groups", **spec}
