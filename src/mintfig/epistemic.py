"""Epistemic / slant auditing and four-level semantic narratives for ``mint.explain``.

Implements:
- Four-level semantic narrative (Lundgard & Satyanarayan, IEEE VIS 2021):
  :func:`build_narrative` produces structured L1 (encoded construction), L2
  (statistical facts), L3 (perceptual/pattern facts), L4 (domain takeaway),
  and a compact reader-first ``summary`` string.
- Takeaway audit (after Kong, Liu & Karahalios, CHI 2018): :func:`audit_epistemic`
  checks every number in the takeaway against the panel data. A number the data
  contradicts is a ``claim_number_mismatch`` error that blocks ``ship``; a number it
  cannot check is an advisory ``claim_number_unverified``; certainty wording against
  overlapping intervals is an advisory ``claim_overstates_uncertainty``.
"""

from __future__ import annotations

import itertools
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from typing import Any

# --------------------------------------------------------------------------- #
# Panel accessors (work with both Panel instances and plain dict specs/summaries)
# --------------------------------------------------------------------------- #


def _pget(panel: Any, key: str, default: Any = None) -> Any:
    if isinstance(panel, Mapping):
        return panel.get(key, default)
    return getattr(panel, key, default)


def _pspec(panel: Any) -> Mapping[str, Any]:
    spec = _pget(panel, "spec")
    if isinstance(spec, Mapping):
        return spec
    if isinstance(panel, Mapping):
        return panel
    return {}


def _pfacts(panel: Any) -> list[str]:
    facts = _pget(panel, "facts") or []
    return [str(f) for f in facts if isinstance(f, str) and f.strip()]


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, numbers.Real):
        return math.isfinite(float(value))
    # Support numpy scalar types without importing numpy
    cls_name = type(value).__module__
    if cls_name.startswith("numpy") and not isinstance(value, (str, bytes)):
        try:
            fval = float(value)
            return math.isfinite(fval)
        except (TypeError, ValueError):
            return False
    return False


# --------------------------------------------------------------------------- #
# Part 1: Four-Level Semantic Narrative (Lundgard & Satyanarayan, VIS 2021)
# --------------------------------------------------------------------------- #

# Patterns classifying computed panel facts into L3 (perceptual/cognitive patterns)
# vs L2 (concrete statistical facts).
_L3_PATTERN_RE = re.compile(
    r"(?:"
    r"\N{RIGHTWARDS ARROW}|"  # trajectory / before->after shift
    r"\bbefore\s+.+\bfrom it on\b|"
    r"\bcrosses?\b|"
    r"\bstay(?:s)?\s+(?:above|below)\b|"
    r"\bPareto frontier\b|"
    r"\bleads\s+\d+\s+of\s+\d+|"
    r"\bleader\b|"
    r"\bnext highest\b|"
    r"\bnext lowest\b|"
    r"\brank\s+1\s+of\b|"
    r"\bfar from the rest\b|"
    r"\bpeak bin\b|"
    r"\boverlaps?\b|"
    r"\bdoes not overlap\b|"
    r"\bevery\s+.+\s+value\s+is\s+(?:above|below)\b|"
    r"\ball but\s+\d+\s+of\s+\d+\s+.+\s+lie\s+(?:above|below)\b|"
    r"\bPearson r\s*=|"
    r"\br\s*=\s*[\-\N{MINUS SIGN}]?\d|"
    r"\bfitted line\b|"
    r"\blog\N{SUBSCRIPT ONE}\N{SUBSCRIPT ZERO}\s+slope\b|"
    r"y\s*\N{PROPORTIONAL TO}\s*x|"
    r"\bpooled across groups\b|"
    r"\bstrongest off-diagonal\b|"
    r"\blargest off-diagonal\b|"
    r"\blargest change:|"
    r"\blargest\s+.+\s+gain:|"
    r"\blargest\s+(?:positive\s+driver|negative\s+drag|drop):|"
    r"\blongest\s+stage:|"
    r"\blinear\s+fit\s+slope\b|"
    r"\bpeak\s+\d+\s+stages\s+overlapping\b|"
    r"\b\d+\s+up,\s+\d+\s+down\b|"
    r"\bchange(?:s)?\s+by\s+.+\s+from first to last\b|"
    r"\bend at\s+.+\s+their first values\b|"
    r"\bpeak within\s+.+\s+of their own medians\b|"
    r"\btop\s+\d+\s+together:|"
    r"\btogether:\s+\d+(?:\.\d+)?%"
    r")",
    re.IGNORECASE,
)

# Metadata/housekeeping facts that belong in L2 but are skipped in the compact summary
# when higher-signal facts exist.
_META_FACT_RE = re.compile(
    r"^(?:"
    r"intervals read as\b|"
    r"bands read as\b|"
    r"binned into\b|"
    r"\d+\s+(?:rows|categories)\s*\N{MULTIPLICATION SIGN}\s*\d+\s+(?:columns|series)$|"
    r"diagonal is\b|"
    r"\d+\s+empty cell|"
    r"\d+\s+of\s+\d+\s+cells empty"
    r")",
    re.IGNORECASE,
)


def _label_has_unit(label: str, unit: str) -> bool:
    u = unit.strip()
    if not u:
        return True
    return bool(re.search(rf"[(\[]\s*{re.escape(u)}\s*[)\]]\s*$", label.strip()))


def _table_columns(spec: Mapping[str, Any]) -> list[str]:
    """The columns a table shows: ``interval={col: ("lo", "hi")}`` bound columns are hidden."""
    hidden: set[str] = set()
    interval = spec.get("interval")
    if isinstance(interval, Mapping):
        for bounds in interval.values():
            if (
                isinstance(bounds, Sequence)
                and not isinstance(bounds, (str, bytes))
                and len(bounds) == 2
                and all(isinstance(b, str) for b in bounds)
            ):
                hidden.update(bounds)
    found: list[str] = []
    cols = spec.get("columns")
    rows = spec.get("rows")
    if isinstance(cols, Sequence) and not isinstance(cols, (str, bytes)):
        found = [str(c) for c in cols if str(c).strip()]
    elif isinstance(rows, Mapping):
        found = [str(k) for k in rows]
    elif isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and rows:
        first = rows[0]
        if isinstance(first, Mapping):
            found = [str(k) for k in first]
    return [c for c in found if c not in hidden]


def _describe_panel_l1(panel: Any) -> str:
    kind = str(_pget(panel, "kind", "panel") or "panel")
    label = _pget(panel, "label")
    unit = _pget(panel, "unit")
    spec = _pspec(panel)

    parts: list[str] = []
    if kind == "table":
        cols = _table_columns(spec)
        if cols:
            shown = cols[:4]
            if len(cols) > 4:
                shown.append(f"+{len(cols) - 4} more")
            parts.append(", ".join(shown))
        elif label:
            parts.append(str(label))
    elif kind == "relate":
        x_label = spec.get("x_label")
        y_label = spec.get("y_label") or label
        if x_label and y_label:
            parts.append(f"{x_label} vs {y_label}")
        elif y_label:
            parts.append(str(y_label))
        elif x_label:
            parts.append(str(x_label))
        if spec.get("log_x") and spec.get("log_y"):
            parts.append("log-log")
        elif spec.get("log_x"):
            parts.append("log x")
        elif spec.get("log_y"):
            parts.append("log y")
        if spec.get("frontier"):
            parts.append("Pareto frontier")
        if spec.get("facet"):
            parts.append("faceted")
    elif kind == "trend":
        if label:
            parts.append(str(label))
            if unit and not _label_has_unit(str(label), str(unit)):
                parts.append(str(unit))
        elif unit:
            parts.append(str(unit))
        x_label = spec.get("x_label")
        if x_label:
            if parts:
                parts[-1] = f"{parts[-1]} vs {x_label}"
            else:
                parts.append(str(x_label))
        if spec.get("log") and spec.get("log_x"):
            parts.append("log-log")
        elif spec.get("log"):
            parts.append("log y")
        elif spec.get("log_x"):
            parts.append("log x")
        if spec.get("facet"):
            parts.append("faceted")
    elif kind == "matrix":
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        rows = spec.get("rows")
        cols = spec.get("cols")
        if isinstance(rows, Sequence) and isinstance(cols, Sequence):
            parts.append(f"{len(rows)}\N{MULTIPLICATION SIGN}{len(cols)}")
        tri = spec.get("triangle")
        if isinstance(tri, str) and tri:
            parts.append(f"{tri} triangle")
    elif kind == "change":
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        pair_labels = spec.get("labels")
        if (
            isinstance(pair_labels, Sequence)
            and not isinstance(pair_labels, (str, bytes))
            and len(pair_labels) == 2
        ):
            parts.append(f"{pair_labels[0]} \N{RIGHTWARDS ARROW} {pair_labels[1]}")
    elif kind == "distribution":
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        if spec.get("bins") is not None:
            parts.append("histogram")
        elif spec.get("mode") == "ecdf":
            parts.append("ECDF")
        if spec.get("log"):
            parts.append("log scale")
        if spec.get("facet"):
            parts.append("faceted")
    elif kind == "forest":
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        if spec.get("error_label"):
            parts.append(str(spec["error_label"]))
        if spec.get("log"):
            parts.append("log scale")
    elif kind == "waterfall":
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        steps = spec.get("steps")
        if isinstance(steps, Mapping):
            parts.append(f"{len(steps)} steps")
    elif kind == "timeline":
        x_label = spec.get("x_label") or label
        tl_unit = unit or spec.get("unit")
        if x_label:
            parts.append(str(x_label))
        if tl_unit and (not x_label or not _label_has_unit(str(x_label), str(tl_unit))):
            parts.append(str(tl_unit))
        spans = spec.get("spans")
        if isinstance(spans, Sequence) and not isinstance(spans, (str, bytes)):
            parts.append(f"{len(spans)} stages")
    elif kind == "flow":
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        stages = spec.get("stages")
        if isinstance(stages, Sequence) and not isinstance(stages, (str, bytes)):
            parts.append(f"{len(stages)} stages")
    elif kind == "custom" or "." in kind:  # free-form: custom() or an extension kind
        desc = _pget(panel, "describe")
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        if not parts and desc:
            parts.append(str(desc))
    else:
        # compare, share, or unknown future form
        if label:
            parts.append(str(label))
        if unit and (not label or not _label_has_unit(str(label), str(unit))):
            parts.append(str(unit))
        if spec.get("log"):
            parts.append("log scale")
        if spec.get("facet"):
            parts.append("faceted")

    if not parts:
        desc = _pget(panel, "describe")
        if desc:
            parts.append(str(desc))
    return f"{kind} ({', '.join(parts)})" if parts else kind


def build_narrative(
    takeaway: str,
    panels: Mapping[str, Any],
    *,
    subtitle: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Build a four-level semantic narrative (Lundgard & Satyanarayan, IEEE VIS 2021).

    Returns a dict with keys:
    - ``"L1"``: concise structural construction summary (panel count, kinds, labels/units)
    - ``"L2"``: ``list[str]`` of concrete statistical facts (extrema, ranges, CIs, counts, deltas)
    - ``"L3"``: ``list[str]`` of perceptual/pattern facts (trends, crossings, shifts, leaders,
      Pareto frontier, correlations, overlap/clusters)
    - ``"L4"``: domain takeaway sentence (+ subtitle scope if present)
    - ``"summary"``: compact reader-first string prioritizing L4 + top L3/L2 facts
    """
    n_panels = len(panels)
    panel_noun = "panel" if n_panels == 1 else "panels"
    l1_descs = [_describe_panel_l1(p) for p in panels.values()]
    l1 = f"{n_panels} {panel_noun}: {'; '.join(l1_descs)}" if l1_descs else "0 panels"

    l2: list[str] = []
    l3: list[str] = []
    multi = n_panels > 1
    for key, panel in panels.items():
        prefix = f"[{key}] " if multi else ""
        for fact in _pfacts(panel):
            tagged = f"{prefix}{fact}"
            if _L3_PATTERN_RE.search(fact):
                l3.append(tagged)
            else:
                l2.append(tagged)

    clean_takeaway = " ".join(str(takeaway).split()).strip()
    l4_parts: list[str] = []
    if clean_takeaway:
        l4_parts.append(clean_takeaway.rstrip(".") + ".")
    if subtitle and str(subtitle).strip():
        clean_sub = " ".join(str(subtitle).split()).strip()
        l4_parts.append(clean_sub.rstrip(".") + ".")
    l4 = " ".join(l4_parts)

    # Compact reader-first summary: L4 + up to 3 high-signal facts (L3 first, then L2) + source.
    summary_parts: list[str] = []
    if l4:
        summary_parts.append(l4)

    def _strip_prefix(text: str) -> str:
        return re.sub(r"^\[[^\]]+\]\s*", "", text)

    top_l3 = [f for f in l3 if not _META_FACT_RE.search(_strip_prefix(f))][:2]
    top_l2 = [f for f in l2 if not _META_FACT_RE.search(_strip_prefix(f))][:2]
    highlights = [*top_l3, *top_l2][:3]
    if not highlights:
        highlights = (l3 + l2)[:2]
    for fact in highlights:
        summary_parts.append(fact.rstrip(".") + ".")
    if source and str(source).strip():
        clean_src = " ".join(str(source).split()).strip().rstrip(".")
        summary_parts.append(f"Source: {clean_src}.")

    return {
        "L1": l1,
        "L2": l2,
        "L3": l3,
        "L4": l4,
        "summary": " ".join(summary_parts),
    }


# --------------------------------------------------------------------------- #
# Part 2: Tightly Scoped Epistemic / Slant Audit (Kong et al., CHI 2018)
# --------------------------------------------------------------------------- #


def _advisory(
    rule: str,
    message: str,
    fix_hint: str,
    *,
    panel: str | None = None,
    severity: str = "warning",
    blocks_ship: bool = False,
) -> dict[str, Any]:
    return {
        "rule": rule,
        "severity": severity,
        "panel": panel,
        "message": message,
        "fix_hint": fix_hint,
        "blocks_ship": blocks_ship,
    }


# Tight allowlist of explicit strong certainty / significance claims.
_STRONG_CERTAINTY_RE = re.compile(
    r"\b("
    r"statistically\s+significant|"
    r"proves|proven|disproves|disproven|"
    r"conclusively|conclusive|"
    r"unambiguously|unambiguous|"
    r"decisively|decisive|"
    r"definitively|definitive|"
    r"clearly\s+(?:beats?|outperforms?|hurts?|lower|higher|better|worse|exceeds?|leads?|wins?|reduces?|increases?|improves?|cuts?|drops?)|"
    r"outside\s+(?:seed\s+)?noise|"
    r"beyond\s+(?:seed\s+)?noise|"
    r"beyond\s+doubt"
    r")\b",
    re.IGNORECASE,
)

_OVERLAP_WORD_RE = re.compile(r"\boverlaps?\b", re.IGNORECASE)
_OVERLAP_NEGATED_RE = re.compile(
    r"\b(?:no|not|never|non|do\s+not|does\s+not|did\s+not|without)\s+overlaps?\b"
    r"|\bclear\s+of\b"
    r"|\boutside\b",
    re.IGNORECASE,
)
_SMALL_N_CAUTION_RE = re.compile(
    r"\b(?:rough\s+estimate|small\s+n|quartiles\s+are\s+not\s+meaningful)\b",
    re.IGNORECASE,
)


def _fact_has_conflicting_uncertainty(fact: str) -> str | None:
    """Return a concise reason string if ``fact`` reports overlapping intervals or small-n caution."""
    if _SMALL_N_CAUTION_RE.search(fact):
        return "small-n rough estimate"
    for clause in fact.split(";"):
        if _OVERLAP_WORD_RE.search(clause) and not _OVERLAP_NEGATED_RE.search(clause):
            return "overlapping intervals"
    return None


def _check_overstates_uncertainty(
    takeaway: str,
    panels: Mapping[str, Any],
) -> list[dict[str, Any]]:
    match = _STRONG_CERTAINTY_RE.search(takeaway)
    if match is None:
        return []
    phrase = match.group(0)

    conflicts: list[tuple[str, str, str]] = []
    for key, panel in panels.items():
        for fact in _pfacts(panel):
            reason = _fact_has_conflicting_uncertainty(fact)
            if reason is not None:
                conflicts.append((str(key), reason, fact))
                break

    if not conflicts:
        return []

    reasons = list(dict.fromkeys(r for _, r, _ in conflicts))
    panel_keys = [k for k, _, _ in conflicts]
    panel_ref = panel_keys[0] if len(panel_keys) == 1 else None
    sample_fact = conflicts[0][2]
    reason_text = " and ".join(reasons)
    return [
        _advisory(
            "claim_overstates_uncertainty",
            f"Takeaway uses strong certainty wording ({phrase!r}), while panel facts indicate "
            f"{reason_text} ({sample_fact}).",
            "Hedge the takeaway wording to match the overlapping intervals or small n "
            "(e.g. 'tends to', 'suggests', or state the observed difference directly), "
            "or report the formal statistical test and p-value in note=.",
            panel=panel_ref,
        )
    ]


# Hedge markers in takeaway: if present, skip claim_number_mismatch completely.
_HEDGE_RE = re.compile(
    r"[~≈]"
    r"|\b(?:about|approx\.?|approximately|roughly|nearly|around|almost|over|under)\b",
    re.IGNORECASE,
)

# Explicit percentage claim (excludes confidence/interval level descriptors like "95% CI").
_PCT_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_.~≈<>≤≥±/])"
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*%"
    r"(?!\s*(?:CIs?\b|confidence\b|credible\b|prediction\b|intervals?\b|quantiles?\b|percentiles?\b|IQR\b|"
    r"bootstrap\b|bands?\b|bounds?\b))",
    re.IGNORECASE,
)

# Explicit fold/ratio claim ("4x", "2.3×") with value > 1.2 (excludes "10×10", "GPT-4x", "v2x").
_FOLD_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_.~≈<>≤≥±/])"
    r"(?<![A-Za-z]-)"
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*[x\N{MULTIPLICATION SIGN}]"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_SUP_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_FACT_SCI_RE = re.compile(
    r"[\-\N{MINUS SIGN}+]?(\d+(?:,\d{3})*(?:\.\d+)?)\s*\N{MULTIPLICATION SIGN}\s*10([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
)
_FACT_NUM_RE = re.compile(
    r"(?<![A-Za-z_])[\-\N{MINUS SIGN}+]?(\d+(?:,\d{3})*(?:\.\d+)?)(?:[eE]([+\-]?\d+))?"
)


def _parse_fact_numbers(facts: Sequence[str]) -> list[float]:
    out: list[float] = []
    for text in facts:
        cleaned = text
        for m in _FACT_SCI_RE.finditer(text):
            try:
                mant = float(m.group(1).replace(",", ""))
                exp = int(m.group(2).translate(_SUP_TRANS))
                val = mant * (10.0**exp)
                if math.isfinite(val):
                    out.append(abs(val))
            except ValueError:
                pass
        cleaned = _FACT_SCI_RE.sub(" ", cleaned)
        for m in _FACT_NUM_RE.finditer(cleaned):
            try:
                num_str = m.group(1).replace(",", "")
                if m.group(2):
                    num_str = f"{num_str}e{m.group(2)}"
                val = float(num_str)
                if math.isfinite(val):
                    out.append(abs(val))
            except ValueError:
                pass
    return out


def _extract_numeric_seq(obj: Any) -> list[float]:
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return [float(v) for v in obj if _is_finite_number(v)]
    return []


def _quantile(sorted_vals: Sequence[float], prob: float) -> float:
    pos = prob * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _fmt(v: float) -> str:
    if not math.isfinite(v):
        return str(v)
    if v != 0 and (abs(v) >= 1e6 or abs(v) < 1e-3):
        return f"{v:.3g}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.3g}"


# --------------------------------------------------------------------------- #
# Claim candidates: what a panel's data lets a takeaway number state, by kind
# --------------------------------------------------------------------------- #

#: Units whose values are themselves ratios (a fold change of 2.75 is "2.75x").
_RATIO_UNITS = frozenset({"x", "×", "fold", "-fold", "fold change"})
#: Items beyond this are sampled (extremes kept) before forming pairs.
_MAX_PAIR_ITEMS = 30


class _Pool:
    """Candidates one panel offers a takeaway number, kept apart by the kind of quantity.

    ``values`` are levels (label, value, unit); ``pairs`` give differences, ratios and
    percent changes; ``ratios``, ``changes`` (percent changes), ``diffs``, ``shares``
    and ``pct_values`` are quantities the panel states directly, typed by how its facts
    print them ("1.2×", "+18%", "+13 points", "35%"). ``opaque`` marks a panel whose
    data the audit cannot read (``custom``), so a number it misses is unverified.
    """

    def __init__(self, unit: str | None, pct_ok: bool) -> None:
        self.unit = unit
        self.pct_ok = pct_ok
        self.opaque = False
        self.values: list[tuple[str, float, str | None]] = []
        #: (label, a, b) or (label, a, b, sign): sign is +1/-1 when the pair is ordered in
        #: time (a series rose or fell from one to the other), else absent
        self.pairs: list[tuple[Any, ...]] = []
        #: differences between positions on the x axis (a peak shift), in ``x_unit``
        self.xpairs: list[tuple[str, float, float]] = []
        self.x_unit: str | None = None
        #: words the panel prints (labels, titles, names, facts), for naming checks
        self.text = ""
        #: (label, later, earlier): a change over time, whose percent base is the earlier value
        self.directed: list[tuple[str, float, float]] = []
        self.ratios: list[tuple[str, float]] = []
        #: (label, percent) or (label, percent, sign)
        self.changes: list[tuple[Any, ...]] = []
        self.diffs: list[tuple[str, float]] = []
        self.shares: list[tuple[str, float]] = []
        self.pct_values: list[tuple[str, float]] = []
        self.counts: list[tuple[str, float]] = []
        #: same-measure (name, value) sets, for "93% of the top score"
        self.measures: list[list[tuple[str, float]]] = []
        self.series: list[tuple[str, list[float], list[float]]] = []
        self.samples: list[tuple[str, list[float]]] = []
        self.names: list[str] = []
        self.items: list[str] = []
        self.metric_words: set[str] = set()
        #: the plotted values are themselves changes ("Peak shift", "Δ accuracy")
        self.change_values = False
        #: the panel orders values in time (change, trend, waterfall)
        self.temporal = False
        #: every item the panel shows is known (False for a Matplotlib figure read back)
        self.items_complete = True
        #: category labels on the x axis (positions, not items)
        self.x_names: set[str] = set()
        #: items the panel itself compares against (``compare(baseline=...)``)
        self.baseline_items: list[str] = []
        #: the panel's measure (label, axis labels, unit), for expanding acronyms
        self.label_text = ""
        #: what the values measure (label, y label, unit): names the subject of a figure
        #: that has no items
        self.measure_text = ""
        #: words naming each axis of a ``relate`` panel
        self.axis_words: dict[str, list[str]] = {}
        #: not every plotted value is a candidate (scatter points, long lines): a level
        #: that matches none is not shown to be wrong
        self.levels_partial = False
        #: numbers the figure prints in its own text but not in its data (a Matplotlib
        #: legend "ECE 0.017"): a claim that repeats one is unverified, not contradicted
        self.printed: list[float] = []
        #: further axis units (a Matplotlib figure's other axes)
        self.extra_units: list[str] = []
        self.own_baseline = False
        #: quantities an extension kind states (``Panel.quantities``), see ``_quantity_verdict``
        self.quantities: list[_Quantity] = []

    def value(self, label: str, v: Any, unit: str | None = None) -> None:
        if _is_finite_number(v):
            self.values.append((label, float(v), unit if unit is not None else self.unit))

    def pairs_of(self, items: Sequence[tuple[str, Any]], *, limit: int = _MAX_PAIR_ITEMS) -> None:
        clean = [(str(n), float(v)) for n, v in items if _is_finite_number(v)]
        if len(clean) > limit:
            ordered = sorted(clean, key=lambda nv: nv[1])
            idx = sorted({round(i * (len(ordered) - 1) / (limit - 1)) for i in range(limit)})
            clean = [ordered[i] for i in idx]
        for i, (a, va) in enumerate(clean):
            for b, vb in clean[i + 1 :]:
                if abs(vb) > abs(va):
                    self.pairs.append((f"{b} vs {a}", vb, va))
                else:
                    self.pairs.append((f"{a} vs {b}", va, vb))

    def shares_of(self, items: Sequence[tuple[str, float]], what: str = "") -> None:
        """Part-of-whole percentages of non-negative ``items``, single and cumulative."""
        pos = [(n, v) for n, v in items if v >= 0]
        total = sum(v for _, v in pos)
        if len(pos) < 2 or total <= 0 or len(pos) != len(items):
            return
        for n, v in pos:
            self.shares.append((f"{n} share{what}", 100.0 * v / total))
        running = 0.0
        ordered = sorted(pos, key=lambda nv: -nv[1])
        for k, (_, v) in enumerate(ordered[:-1], start=1):
            running += v
            if k > 1:
                members = " + ".join(n for n, _ in ordered[:k])
                self.shares.append((f"top {k} together ({members}){what}", 100.0 * running / total))


def _panel_unit(panel: Any) -> str | None:
    unit = _pget(panel, "unit") or _pspec(panel).get("unit")
    if isinstance(unit, str) and unit.strip():
        return unit.strip()
    for label in (_pspec(panel).get("label"), _pget(panel, "label"), _pspec(panel).get("y_label")):
        m = re.search(r"\(([^()\d]+)\)\s*$", str(label or ""))
        if m:
            return m.group(1).strip()
    return None


def _ref_value(spec: Mapping[str, Any]) -> float | None:
    ref = spec.get("reference")
    if _is_finite_number(ref):
        return float(ref)
    if isinstance(ref, Sequence) and not isinstance(ref, (str, bytes)) and ref and _is_finite_number(ref[0]):
        return float(ref[0])
    return None


def _interval_bounds(pool: _Pool, err: Any) -> None:
    if not isinstance(err, Mapping):
        return
    for k, ev in err.items():
        if _is_finite_number(ev):
            pool.value(f"{k} error", ev)
        elif isinstance(ev, Sequence) and not isinstance(ev, (str, bytes)):
            for x in ev:
                pool.value(f"{k} interval bound", x)


def _group_stats(pool: _Pool, name: str, nums: Sequence[float]) -> dict[str, float]:
    s = sorted(nums)
    stats = {
        "min": s[0],
        "max": s[-1],
        "median": _quantile(s, 0.5),
        "mean": sum(s) / len(s),
    }
    if len(s) >= 4:
        for prob in (0.05, 0.1, 0.25, 0.75, 0.9, 0.95, 0.99):
            stats[f"p{round(prob * 100)}"] = _quantile(s, prob)
    for stat, v in stats.items():
        pool.value(f"{name} {stat}", v)
    pool.pairs.append((f"{name} max vs min", stats["max"], stats["min"]))
    pool.pairs.append((f"{name} max vs median", stats["max"], stats["median"]))
    return stats


def _fill_compare(pool: _Pool, spec: Mapping[str, Any]) -> None:
    vals = spec.get("values")
    boost = spec.get("boost")
    if not isinstance(vals, Mapping):
        return
    flat: list[tuple[str, float]] = []
    by_series: dict[str, list[float]] = {}
    for k, v in vals.items():
        if _is_finite_number(v):
            fv = float(v)
            flat.append((str(k), fv))
            pool.value(str(k), fv)
            if isinstance(boost, Mapping) and _is_finite_number(boost.get(k)):
                bv = float(boost[k])
                pool.value(f"{k} gain", bv)
                pool.value(f"{k} total", fv + bv)
                pool.pairs.append((f"{k} total vs {k}", fv + bv, fv))
                flat.append((f"{k} total", fv + bv))
        elif isinstance(v, Mapping):
            sub = [(f"{sk} ({k})", float(sv)) for sk, sv in v.items() if _is_finite_number(sv)]
            for n, sv in sub:
                pool.value(n, sv)
            pool.pairs_of(sub)
            pool.measures.append(sub)
            for sk, sv in v.items():
                if _is_finite_number(sv):
                    by_series.setdefault(str(sk), []).append(float(sv))
    pool.pairs_of(flat)
    pool.measures.append(flat)
    aside = spec.get("aside")
    if isinstance(aside, Mapping):  # the quiet value column: a second quantity a headline may cite
        a_label = str(spec.get("aside_label") or "aside")
        a_unit = "$" if "$" in str(spec.get("aside_fmt") or "") else None
        asides = [(f"{k} {a_label}", float(v)) for k, v in aside.items() if _is_finite_number(v)]
        for n, v in asides:
            pool.value(n, v, unit=a_unit)
        pool.pairs_of(asides)
        pool.measures.append(asides)
    parts = [(n, v) for n, v in flat if not n.endswith(" total")]
    if all(v >= 0 and float(v).is_integer() for _, v in parts):
        pool.shares_of(parts)  # counts (pass/fail, requests) split a whole; scores do not
    means = [(f"{sk} mean", sum(vs) / len(vs)) for sk, vs in by_series.items() if vs]
    for n, mv in means:
        pool.value(n, mv)
    pool.pairs_of(means)
    pool.counts.append(("items", float(len(vals))))
    if by_series:
        pool.counts.append(("series", float(len(by_series))))
    err = spec.get("error")
    if isinstance(err, Mapping) and spec.get("facet"):
        err = {
            f"{k}/{sk}": sv for k, v in err.items() if isinstance(v, Mapping) for sk, sv in v.items()
        }
    _interval_bounds(pool, err)
    ref = _ref_value(spec)
    if ref is not None:
        pool.value("reference", ref)
        for n, v in flat:
            pool.pairs.append((f"{n} vs reference", v, ref))


def _fill_share(pool: _Pool, spec: Mapping[str, Any]) -> None:
    parts = spec.get("parts")
    if not isinstance(parts, Mapping):
        return
    items = [(str(k), float(v)) for k, v in parts.items() if _is_finite_number(v) and float(v) >= 0]
    if not items:
        return
    total = sum(v for _, v in items)
    for n, v in items:
        pool.value(n, v)
    pool.value("total", total)
    pool.pairs_of(items)
    pool.measures.append(items)
    pool.shares_of(items)
    if total > 0 and len(items) <= 8:
        for size in (2, 3):
            for combo in itertools.combinations(items, size):
                names = " + ".join(n for n, _ in combo)
                pool.shares.append((f"{names} together", 100.0 * sum(v for _, v in combo) / total))
    hl = spec.get("highlight")
    hl_list = [hl] if isinstance(hl, str) else (list(hl) if isinstance(hl, Sequence) else [])
    hl_sum = sum(v for n, v in items if n in hl_list)
    if hl_sum > 0 and total > 0:
        pool.shares.append(("highlighted parts together", 100.0 * hl_sum / total))
    pool.counts.append(("parts", float(len(items))))


def _fill_change(pool: _Pool, spec: Mapping[str, Any]) -> None:
    before, after = spec.get("before"), spec.get("after")
    if not (isinstance(before, Mapping) and isinstance(after, Mapping)):
        return
    labels = spec.get("labels")
    lb0, lb1 = (
        (str(labels[0]), str(labels[1]))
        if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)) and len(labels) == 2
        else ("before", "after")
    )
    bs: list[tuple[str, float]] = []
    as_: list[tuple[str, float]] = []
    for k in before:
        bv, av = before.get(k), after.get(k)
        if _is_finite_number(bv) and _is_finite_number(av):
            fb, fa = float(bv), float(av)
            pool.value(f"{k} {lb0}", fb)
            pool.value(f"{k} {lb1}", fa)
            pool.directed.append((f"{k} {lb1} vs {lb0}", fa, fb))
            bs.append((f"{k} {lb0}", fb))
            as_.append((f"{k} {lb1}", fa))
    pool.pairs_of(bs)
    pool.pairs_of(as_)
    pool.measures.extend([bs, as_])
    if bs:
        mb, ma = sum(v for _, v in bs) / len(bs), sum(v for _, v in as_) / len(as_)
        pool.value(f"mean {lb0}", mb)
        pool.value(f"mean {lb1}", ma)
        pool.directed.append((f"mean {lb1} vs {lb0}", ma, mb))
        pool.counts.append(("items", float(len(bs))))


def _aligned(xs: Sequence[Any], ys: Sequence[Any]) -> tuple[list[float], list[float]]:
    out_x: list[float] = []
    out_y: list[float] = []
    for x, y in zip(xs, ys):
        if _is_finite_number(x) and _is_finite_number(y):
            out_x.append(float(x))
            out_y.append(float(y))
    return out_x, out_y


def _x_unit(spec: Mapping[str, Any]) -> str | None:
    """The x axis unit: ``x_unit=``, else a parenthesised unit ending ``x_label``."""
    if isinstance(spec.get("x_unit"), str) and spec["x_unit"].strip():
        return str(spec["x_unit"]).strip()
    m = re.search(r"\(([^()\d]+)\)\s*$", str(spec.get("x_label") or ""))
    return m.group(1).strip() if m else None


def _sign(v: float) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


def _fill_trend(pool: _Pool, spec: Mapping[str, Any]) -> None:
    x = spec.get("x")
    xs: list[Any] = list(x) if isinstance(x, Sequence) and not isinstance(x, (str, bytes)) else []
    x_unit = _x_unit(spec)
    pool.x_unit = x_unit
    numeric_x = bool(xs) and all(_is_finite_number(v) for v in xs)
    lines: dict[str, list[Any]] = {}
    series = spec.get("series")
    if isinstance(series, Mapping):
        for name, seq in series.items():
            if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
                lines[str(name)] = list(seq)
    points = spec.get("points")
    if isinstance(points, Mapping):
        for name, buckets in points.items():
            if isinstance(buckets, Sequence) and not isinstance(buckets, (str, bytes)):
                means: list[Any] = []
                for bucket in buckets:
                    bnums = _extract_numeric_seq(bucket) if not _is_finite_number(bucket) else [float(bucket)]
                    means.append(sum(bnums) / len(bnums) if bnums else None)
                lines.setdefault(str(name), means)
    firsts: list[tuple[str, float]] = []
    lasts: list[tuple[str, float]] = []
    peaks: list[tuple[str, float]] = []
    medians: list[tuple[str, float]] = []
    means: list[tuple[str, float]] = []
    peak_xs: list[tuple[str, float]] = []
    for name, seq in lines.items():
        idx = [i for i, v in enumerate(seq) if _is_finite_number(v)]
        if not idx:
            continue
        vals = [float(seq[i]) for i in idx]

        def at(i: int, name: str = name) -> str:
            return f"{name} at {xs[i]}" if i < len(xs) else f"{name} point {i + 1}"

        if len(vals) <= 60:
            for i in idx:
                pool.value(at(i), seq[i])
        first, last = vals[0], vals[-1]
        hi_i = idx[max(range(len(vals)), key=vals.__getitem__)]
        lo_i = idx[min(range(len(vals)), key=vals.__getitem__)]
        hi, lo = float(seq[hi_i]), float(seq[lo_i])
        s = sorted(vals)
        median, mean = _quantile(s, 0.5), sum(vals) / len(vals)
        for stat, v in (("first", first), ("last", last), ("peak", hi), ("low", lo), ("median", median), ("mean", mean)):
            pool.value(f"{name} {stat}", v)
        pool.directed.append((f"{at(idx[-1])} vs {at(idx[0])}", last, first))
        # Pairs within one series are ordered in x: the sign says whether it rose or fell.
        pool.pairs.append((f"{name} peak vs low", hi, lo, _sign(hi_i - lo_i)))
        pool.pairs.append((f"{name} peak vs last", hi, last, -_sign(hi - last)))
        pool.pairs.append((f"{name} low vs last", lo, last, _sign(last - lo)))
        pool.pairs.append((f"{name} peak vs first", hi, first, _sign(hi - first)))
        pool.pairs.append((f"{name} low vs first", lo, first, -_sign(first - lo)))
        if numeric_x and hi_i < len(xs) and lo_i < len(xs):
            pool.value(f"{name} peak position (x)", xs[hi_i], unit=x_unit or "")
            pool.value(f"{name} low position (x)", xs[lo_i], unit=x_unit or "")
            peak_xs.append((f"{name} peak at x = {_fmt(float(xs[hi_i]))}", float(xs[hi_i])))
        firsts.append((f"{name} first", first))
        lasts.append((f"{name} last", last))
        peaks.append((f"{name} peak", hi))
        medians.append((f"{name} median", median))
        means.append((f"{name} mean", mean))
        if numeric_x:
            ax, ay = _aligned(xs, seq)
            if len(ax) >= 2:
                pool.series.append((name, ax, ay))
    for group in (firsts, lasts, peaks, medians, means):
        pool.pairs_of(group)
    for i, (a, xa) in enumerate(peak_xs):  # "shifts the peak by 25 nm"
        for b, xb in peak_xs[i + 1 :]:
            pool.xpairs.append((f"{a} vs {b}", xa, xb))
    pool.measures.extend([lasts, peaks])
    if len(lines) >= 2 and xs:
        names = list(lines)
        step = max(1, len(xs) // 20)
        for i in range(0, len(xs), step):
            at_i = [(f"{n} at {xs[i]}", lines[n][i]) for n in names if i < len(lines[n])]
            pool.pairs_of(at_i, limit=8)
    if numeric_x:
        for v in xs:
            pool.value(f"x = {v}", v, unit=x_unit or "")
    band = spec.get("band")
    if isinstance(band, Mapping):
        for bk, bv in band.items():
            if _is_finite_number(bv):
                pool.value(f"{bk} band", bv)
            elif isinstance(bv, Sequence) and not isinstance(bv, (str, bytes)):
                for item in bv:
                    for v in [item] if _is_finite_number(item) else _extract_numeric_seq(item):
                        pool.value(f"{bk} band", v)
    ref = _ref_value(spec)
    if ref is not None:
        pool.value("reference", ref)
    pool.counts.append(("series", float(len(lines))))
    if xs:
        pool.counts.append(("x positions", float(len(xs))))


def _fill_distribution(pool: _Pool, spec: Mapping[str, Any], label: str) -> None:
    grp_map = spec.get("groups")
    if isinstance(grp_map, Sequence) and not isinstance(grp_map, (str, bytes)):
        grp_map = {label or "values": grp_map}
    if isinstance(grp_map, Mapping) and spec.get("facet") and spec.get("bins") is None:
        grp_map = {
            f"{k}/{g}": obs for k, v in grp_map.items() if isinstance(v, Mapping) for g, obs in v.items()
        }
    if not isinstance(grp_map, Mapping):
        return
    ref = _ref_value(spec)
    if ref is not None:
        pool.value("reference", ref)
    medians: list[tuple[str, float]] = []
    means: list[tuple[str, float]] = []
    for g, seq in grp_map.items():
        nums = _extract_numeric_seq(seq)
        if not nums:
            continue
        stats = _group_stats(pool, str(g), nums)
        medians.append((f"{g} median", stats["median"]))
        means.append((f"{g} mean", stats["mean"]))
        pool.samples.append((str(g), nums))
        pool.counts.append((f"{g} n", float(len(nums))))
        if ref is not None:
            n = len(nums)
            pool.shares.append((f"{g} share above reference", 100.0 * sum(v > ref for v in nums) / n))
            pool.shares.append((f"{g} share below reference", 100.0 * sum(v < ref for v in nums) / n))
    pool.pairs_of(medians)
    pool.pairs_of(means)
    pool.measures.extend([medians, means])
    pool.counts.append(("groups", float(len(grp_map))))
    pooled = [v for _, nums in pool.samples for v in nums]
    if len(pool.samples) >= 2 and pooled:  # "all 60 average 64.6"
        _group_stats(pool, "all groups pooled", pooled)
        pool.counts.append(("all groups pooled n", float(len(pooled))))


def _fill_relate(pool: _Pool, spec: Mapping[str, Any]) -> None:
    x_unit = spec.get("x_unit") if isinstance(spec.get("x_unit"), str) else ""
    for axis in ("x", "y"):
        words = re.findall(r"[a-z][a-z-]{2,}", str(spec.get(f"{axis}_label") or "").lower())
        pool.axis_words[axis] = [w for w in words if w not in _STOPWORDS]
    for axis, unit in (("x", x_unit), ("y", None)):
        arr = _extract_numeric_seq(spec.get(axis))
        if not arr:
            continue
        s = sorted(arr)
        for stat, v in (("min", s[0]), ("max", s[-1]), ("median", _quantile(s, 0.5)), ("mean", sum(s) / len(s))):
            pool.value(f"{axis} {stat}", v, unit=unit)
        pool.pairs.append((f"{axis} max vs min", s[-1], s[0]))
        if len(arr) <= 60:
            names = spec.get("names")
            points: list[tuple[str, float]] = []
            for i, v in enumerate(spec.get(axis) or []):
                nm = names[i] if isinstance(names, Sequence) and i < len(names) else f"point {i + 1}"
                pool.value(f"{nm} {axis}", v, unit=unit)
                if _is_finite_number(v):
                    points.append((f"{nm} {axis}", float(v)))
            pool.measures.append(points)
    n = len(_extract_numeric_seq(spec.get("y")))
    pool.counts.append(("points", float(n)))
    # Correlation and R² per group and pooled, linear and (for log axes) in log space.
    xs_raw, ys_raw = spec.get("x") or [], spec.get("y") or []
    groups = spec.get("groups")
    labels = list(groups) if isinstance(groups, Sequence) and not isinstance(groups, (str, bytes)) else []
    sets: dict[str, list[tuple[float, float]]] = {"pooled": []}
    for i, (xv, yv) in enumerate(zip(xs_raw, ys_raw)):
        if _is_finite_number(xv) and _is_finite_number(yv):
            sets["pooled"].append((float(xv), float(yv)))
            if i < len(labels) and labels[i] is not None:
                sets.setdefault(str(labels[i]), []).append((float(xv), float(yv)))
    for name, pts in sets.items():
        for space in ("", "log "):
            if space and not (spec.get("log_x") or spec.get("log_y")):
                continue
            lx, ly = bool(space and spec.get("log_x")), bool(space and spec.get("log_y"))
            ok = [(px, py) for px, py in pts if (px > 0 or not lx) and (py > 0 or not ly)]
            tx = [math.log10(px) if lx else px for px, _ in ok]
            ty = [math.log10(py) if ly else py for _, py in ok]
            r = _pearson(tx, ty)
            if r is not None:
                pool.value(f"{name} {space}correlation r", r, unit=_STAT_UNIT)
                pool.value(f"{name} {space}R²", r * r, unit=_STAT_UNIT)


#: The "unit" of a statistic (r, R²): never read as a percent or a fraction x100.
_STAT_UNIT = "(statistic)"


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def _fill_matrix(pool: _Pool, spec: Mapping[str, Any]) -> None:
    mat = spec.get("values")
    if not (isinstance(mat, Sequence) and not isinstance(mat, (str, bytes))):
        return
    rows = spec.get("rows") if isinstance(spec.get("rows"), Sequence) else []
    cols = spec.get("cols") if isinstance(spec.get("cols"), Sequence) else []
    grid: list[list[float | None]] = []
    cells: list[tuple[str, float]] = []
    for ri, row in enumerate(mat):
        if not (isinstance(row, Sequence) and not isinstance(row, (str, bytes))):
            continue
        grid.append([float(v) if _is_finite_number(v) else None for v in row])
        for ci, v in enumerate(row):
            if _is_finite_number(v):
                rn = rows[ri] if ri < len(rows) else f"row {ri + 1}"
                cn = cols[ci] if ci < len(cols) else f"column {ci + 1}"
                cells.append((f"{rn} × {cn}", float(v)))
    for n, v in cells[:400]:
        pool.value(n, v)
    pool.measures.append(cells[:400])
    row_means = []
    for ri, r in enumerate(grid):
        rv = [v for v in r if v is not None]
        if rv:
            row_means.append((f"{rows[ri] if ri < len(rows) else ri + 1} row mean", sum(rv) / len(rv)))
    n_c = max((len(r) for r in grid), default=0)
    col_means = []
    for ci in range(n_c):
        cv = [r[ci] for r in grid if ci < len(r) and r[ci] is not None]
        if cv:
            col_means.append((f"{cols[ci] if ci < len(cols) else ci + 1} column mean", sum(cv) / len(cv)))
    for n, v in (*row_means, *col_means):
        pool.value(n, v)
    pool.pairs_of(row_means)
    pool.pairs_of(col_means)
    if len(cells) <= 36:
        pool.pairs_of(cells)
    elif cells:
        hi = max(cells, key=lambda nv: nv[1])
        lo = min(cells, key=lambda nv: nv[1])
        pool.pairs.append((f"{hi[0]} vs {lo[0]}", hi[1], lo[1]))
    norm_mode = spec.get("normalize")
    if norm_mode in {"row", "col"} and grid:
        col_tots = [sum(r[c] for r in grid if c < len(r) and r[c] is not None) for c in range(n_c)]
        diag: list[float] = []
        diag_raw = total_raw = 0.0
        for ri, r in enumerate(grid):
            r_tot = sum(v for v in r if v is not None)
            for ci, v in enumerate(r):
                if v is None:
                    continue
                total_raw += v
                denom = r_tot if norm_mode == "row" else col_tots[ci]
                pct = (100.0 * v / denom) if denom > 0 else 0.0
                pool.shares.append((f"cell {ri + 1},{ci + 1} {norm_mode} share", pct))
                if ri == ci:
                    diag.append(pct)
                    diag_raw += v
        square = len(grid) == n_c and n_c > 1
        if diag and square:
            pool.shares.append(("mean diagonal share", sum(diag) / len(diag)))
        if total_raw > 0 and square:
            pool.shares.append(("overall diagonal share", 100.0 * diag_raw / total_raw))
            pool.value("diagonal total", diag_raw)
            pool.value("grand total", total_raw)
    pool.counts.append(("rows", float(len(grid))))
    pool.counts.append(("columns", float(n_c)))


def _fill_table(pool: _Pool, spec: Mapping[str, Any]) -> None:
    rows = spec.get("rows")
    cols = [str(c) for c in spec.get("columns") or []] if isinstance(spec.get("columns"), Sequence) else []
    units = spec.get("units") if isinstance(spec.get("units"), Mapping) else {}
    records: list[list[Any]] = []
    if isinstance(rows, Mapping):
        cols = [str(k) for k in rows]
        seqs = [list(v) if isinstance(v, Sequence) and not isinstance(v, (str, bytes)) else [v] for v in rows.values()]
        n = max((len(s) for s in seqs), default=0)
        records = [[s[i] if i < len(s) else None for s in seqs] for i in range(n)]
    elif isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        for row in rows:
            if isinstance(row, Mapping):
                if not cols:
                    cols = [str(k) for k in row]
                records.append([row.get(c) for c in cols])
            elif isinstance(row, Sequence) and not isinstance(row, (str, bytes)):
                records.append(list(row))
    if not records:
        return
    width = max(len(r) for r in records)
    cols = cols + [f"column {i + 1}" for i in range(len(cols), width)]
    label_col = next(
        (ci for ci in range(width) if all(isinstance(r[ci], str) for r in records if ci < len(r) and r[ci] is not None)),
        None,
    )
    row_names = [
        str(r[label_col]) if label_col is not None and label_col < len(r) else f"row {i + 1}"
        for i, r in enumerate(records)
    ]
    ranges: dict[int, tuple[float, float]] = {}
    for ci in range(width):
        if ci == label_col:
            continue
        col = cols[ci]
        unit = units.get(col) if isinstance(units.get(col), str) else None
        items = [(f"{col}: {row_names[i]}", r[ci]) for i, r in enumerate(records) if ci < len(r)]
        for n, v in items:
            pool.value(n, v, unit=unit)
        pool.pairs_of(items)
        pool.measures.append([(n, float(v)) for n, v in items if _is_finite_number(v)])
        nums = [float(v) for _, v in items if _is_finite_number(v)]
        if nums:
            ranges[ci] = (min(nums), max(nums))
    # Across a row, only columns whose ranges overlap (before/after, two runs) form pairs.
    peer = [
        (a, b) for a in ranges for b in ranges if a < b and ranges[a][0] <= ranges[b][1] and ranges[b][0] <= ranges[a][1]
    ]
    for i, r in enumerate(records):
        for a, b in peer:
            if a < len(r) and b < len(r) and _is_finite_number(r[a]) and _is_finite_number(r[b]):
                va, vb = float(r[a]), float(r[b])
                if abs(vb) > abs(va):
                    pool.pairs.append((f"{row_names[i]}: {cols[b]} vs {cols[a]}", vb, va))
                else:
                    pool.pairs.append((f"{row_names[i]}: {cols[a]} vs {cols[b]}", va, vb))
    pool.counts.append(("rows", float(len(records))))
    pool.counts.append(("columns", float(width)))


def _fill_waterfall(pool: _Pool, spec: Mapping[str, Any]) -> None:
    steps = spec.get("steps")
    if not isinstance(steps, Mapping):
        return
    start_raw = spec.get("start")
    s_val = 0.0
    if _is_finite_number(start_raw):
        s_val = float(start_raw)
    elif (
        isinstance(start_raw, Sequence)
        and not isinstance(start_raw, (str, bytes))
        and len(start_raw) == 2
        and _is_finite_number(start_raw[1])
    ):
        s_val = float(start_raw[1])
    pool.value("start", s_val)
    deltas = [(str(k), float(v)) for k, v in steps.items() if _is_finite_number(v)]
    running = s_val
    for n, d in deltas:
        pool.directed.append((f"{n} step: {_fmt(running)} → {_fmt(running + d)}", running + d, running))
        running += d
        pool.value(f"{n} step", d)
        pool.value(f"running total with {n}", running)
    net = sum(d for _, d in deltas)
    pool.value("net change", net)
    pool.value("end", running)
    pool.directed.append(("end vs start", running, s_val))
    pool.pairs_of([(f"{n} step", abs(d)) for n, d in deltas])
    pos_sum = sum(d for _, d in deltas if d > 0)
    neg_sum = sum(-d for _, d in deltas if d < 0)
    abs_sum = pos_sum + neg_sum
    for what, denom in (("net", abs(net)), ("gains", pos_sum), ("losses", neg_sum), ("all steps", abs_sum), ("start", abs(s_val))):
        if denom > 0:
            for n, d in deltas:
                pool.shares.append((f"{n} as a share of {what}", 100.0 * abs(d) / denom))
            pool.shares.append((f"net as a share of {what}", 100.0 * abs(net) / denom))
    pool.counts.append(("steps", float(len(deltas))))


def _fill_timeline(pool: _Pool, spec: Mapping[str, Any]) -> None:
    spans = spec.get("spans")
    if not (isinstance(spans, Sequence) and not isinstance(spans, (str, bytes))):
        return
    durs: list[tuple[str, float]] = []
    starts: list[float] = []
    ends: list[float] = []
    by_group: dict[str, float] = {}
    spans_by_group: dict[str, list[tuple[float, float]]] = {}
    for item in spans:
        if (
            isinstance(item, Sequence)
            and not isinstance(item, (str, bytes))
            and len(item) >= 3
            and _is_finite_number(item[1])
            and _is_finite_number(item[2])
        ):
            sv, ev = float(item[1]), float(item[2])
            dv = max(0.0, ev - sv)
            group = str(item[3]) if len(item) >= 4 and item[3] is not None else None
            # a member's label names its group, so "worker stages run 6.7 s" can match it
            name = f"{item[0]} ({group})" if group else str(item[0])
            pool.value(f"{name} start", sv)
            pool.value(f"{name} end", ev)
            pool.value(f"{name} duration", dv)
            durs.append((f"{name} duration", dv))
            starts.append(sv)
            ends.append(ev)
            if group:
                by_group[group] = by_group.get(group, 0.0) + dv
                spans_by_group.setdefault(group, []).append((sv, ev))
    if not durs:
        return
    wall = max(ends) - min(starts)
    total_w = sum(d for _, d in durs)
    pool.value("wall-clock span", wall)
    pool.value("summed durations", total_w)
    for g, gd in by_group.items():
        pool.value(f"{g} total", gd)
    for g, ivs in spans_by_group.items():
        pool.value(f"{g} span", max(e for _, e in ivs) - min(st for st, _ in ivs))
        busy, cur_s, cur_e = 0.0, None, None
        for st, e in sorted(ivs):
            if cur_e is None or st > cur_e:
                busy += 0.0 if cur_e is None else cur_e - cur_s
                cur_s, cur_e = st, e
            else:
                cur_e = max(cur_e, e)
        busy += cur_e - cur_s
        pool.value(f"{g} busy time", busy)
    pool.measures.append(durs)
    pool.pairs_of(durs)
    pool.pairs_of([(f"{g} total", gd) for g, gd in by_group.items()])
    for what, denom in (("wall-clock span", wall), ("summed durations", total_w)):
        if denom > 0:
            for n, d in durs:
                pool.shares.append((f"{n} share of {what}", 100.0 * d / denom))
            for g, gd in by_group.items():
                pool.shares.append((f"{g} share of {what}", 100.0 * gd / denom))
    pool.counts.append(("spans", float(len(durs))))


def _fill_flow(pool: _Pool, spec: Mapping[str, Any]) -> None:
    stages = spec.get("stages")
    if not (isinstance(stages, Sequence) and not isinstance(stages, (str, bytes))):
        return
    items = [
        (str(st[0]), float(st[1]))
        for st in stages
        if isinstance(st, Sequence) and not isinstance(st, (str, bytes)) and len(st) >= 2 and _is_finite_number(st[1])
    ]
    if not items:
        return
    for n, v in items:
        pool.value(n, v)
    pool.pairs_of(items)
    first_n, first_v = items[0]
    for idx, (n, v) in enumerate(items):
        if first_v > 0:
            pool.shares.append((f"{n} as a share of {first_n}", 100.0 * v / first_v))
            pool.shares.append((f"loss from {first_n} to {n}", 100.0 * abs(first_v - v) / first_v))
        if idx:
            pn, pv = items[idx - 1]
            pool.value(f"drop {pn} → {n}", abs(pv - v))
            if pv > 0:
                pool.shares.append((f"{n} as a share of {pn}", 100.0 * v / pv))
                pool.shares.append((f"loss from {pn} to {n}", 100.0 * abs(pv - v) / pv))
    pool.counts.append(("stages", float(len(items))))


def _fill_forest(pool: _Pool, spec: Mapping[str, Any]) -> None:
    data_map = spec.get("data")
    if isinstance(data_map, Mapping):
        items = [(str(k), float(v)) for k, v in data_map.items() if _is_finite_number(v)]
        ratio_ref = _ref_value(spec) in (None, 1.0)
        for n, v in items:
            pool.value(n, v)
            if v > 0:
                pool.ratios.append((f"{n} = {_fmt(v)}×", v, 2 * _sign(v - 1) if ratio_ref else 0))
                # a ratio against 1: below it "cuts" the odds, above it "raises" them
                sign = 2 * _sign(v - 1) if ratio_ref else 0
                change = f"{n} = {_fmt(v)}, a {_fmt(100 * abs(1 - v))}% {'decrease' if v < 1 else 'increase'}"
                pool.changes.append((change, 100 * abs(1 - v), sign))
        pool.pairs_of(items)
        pool.measures.append(items)
        pool.counts.append(("rows", float(len(items))))
        ref = _ref_value(spec)
        if ref is not None:
            pool.value("reference", ref)
            for n, v in items:
                pool.directed.append((f"{n} vs reference", v, ref))  # relative to the reference
    _interval_bounds(pool, spec.get("error"))
    pooled = spec.get("pooled")
    if isinstance(pooled, Mapping):
        for pk in ("value", "lo", "hi"):
            pool.value(f"pooled {pk}", pooled.get(pk))
        if _is_finite_number(pooled.get("n")):
            pool.counts.append(("pooled n", float(pooled["n"])))
    n_map = spec.get("n")
    if isinstance(n_map, Mapping):
        nvals = [float(v) for v in n_map.values() if _is_finite_number(v)]
        pool.counts.extend((f"n {k}", float(v)) for k, v in n_map.items() if _is_finite_number(v))
        if nvals:
            pool.counts.append(("total n", sum(nvals)))


_FILLERS: dict[str, Any] = {
    "compare": _fill_compare,
    "share": _fill_share,
    "change": _fill_change,
    "trend": _fill_trend,
    "relate": _fill_relate,
    "matrix": _fill_matrix,
    "table": _fill_table,
    "waterfall": _fill_waterfall,
    "timeline": _fill_timeline,
    "flow": _fill_flow,
    "forest": _fill_forest,
}

#: A number in a fact, with its sign, scientific exponent and type suffix.
_FACT_TOKEN_RE = re.compile(
    r"(?<![\w.])(?P<sign>[+\-\N{MINUS SIGN}]?)\$?(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:\s*\N{MULTIPLICATION SIGN}\s*10(?P<exp>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))?"
    r"(?P<tail>\s*%(?!\s*(?:CIs?|confidence|credible|prediction|intervals?)\b)"
    r"|\s*\N{MULTIPLICATION SIGN}(?!\s*10)|-fold\b|\s+(?:percentage[- ])?points?\b|\s*pts?\b|\s*pp\b)?",
    re.IGNORECASE,
)
_FACT_COUNT_BEFORE_RE = re.compile(r"(?:\b[nN]\s*=\s*|\brank\s+|\btop\s+|\bof\s+|\bleads\s+|\(n=)$")
_FACT_COUNT_AFTER_RE = re.compile(
    r"^\s*(?:(?:out\s+)?of\s+\d|rows?\b|columns?\b|categor|series\b|bins?\b|cells?\b|values?\b|"
    r"up\b|down\b|unchanged\b|quantiles?\b|observations?\b|shared\b|parts?\b|smaller\b|empty\b|more\b|"
    r"far\b|points?\s+missing|stages?\b|steps?\b|spans?\b)",
    re.IGNORECASE,
)
_FACT_UNIT_RE = re.compile(r"^\s*([^\s\d(),;:]+)")
_FACT_KEY_RE = re.compile(r"([A-Za-z][A-Za-z\-]*)\s*[:=]?\s*\(?$")
_FACT_KEY_SKIP = frozenset(
    {"is", "at", "vs", "to", "from", "and", "by", "above", "below", "of", "the", "with", "than", "on", "in", "as", "its"}
)


def _fact_quantities(pool: _Pool, facts: Sequence[str]) -> None:
    """Add what the panel's facts state, typed by how each number is printed.

    A number printed with "×" is a ratio, with a signed "%" a percent change, with an
    unsigned "%" a level or share, with "points" a difference; a signed bare number is
    a difference (or a negative level), anything else a level. Counts ("n = 80",
    "4 of 4", "rank 1 of 6") are counts only. Numbers that share a keyword across facts
    ("slope 302", "slope 131") also form pairs, so "2.3x the slope" can be checked.
    """
    keyed: dict[str, list[tuple[str, float]]] = {}
    for fact in facts:
        subject = fact.split(":", 1)[0].strip() if ":" in fact[:48] else ""
        short = fact if len(fact) <= 72 else fact[:69] + "..."
        for m in _FACT_TOKEN_RE.finditer(fact):
            try:
                v = float(m.group("num").replace(",", ""))
                if m.group("exp"):
                    v *= 10.0 ** int(m.group("exp").translate(_SUP_TRANS))
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            before, after = fact[: m.start()], fact[m.end() :]
            if after.startswith(("-", ":")) and after[1:2].isdigit():
                continue  # a date or a clock time
            tail = (m.group("tail") or "").strip().lower()
            signed = m.group("sign") in {"+", "-", "\N{MINUS SIGN}"}
            label = f'"{short}"'
            if _FACT_COUNT_BEFORE_RE.search(before) or (not tail and _FACT_COUNT_AFTER_RE.match(after)):
                pool.counts.append((label, v))
                continue
            if tail == "%":
                if signed:
                    # in a panel over time a fact's sign is the change's direction
                    sign = (-1 if m.group("sign") != "+" else 1) if pool.temporal else 0
                    pool.changes.append((label, v, sign))
                if not signed or pool.pct_ok:
                    pool.pct_values.append((label, v))
                continue
            if tail in {"×", "-fold"}:
                pool.ratios.append((label, v))
                continue
            if tail:
                pool.diffs.append((label, v))
                continue
            um = _FACT_UNIT_RE.match(after)
            unit = pool.unit
            if um and (um.group(1) in _UNIT_CANON or um.group(1) in _SCALE_UNIT_MAP or um.group(1) == pool.unit):
                unit = um.group(1)
            if signed:
                pool.diffs.append((label, v))
            if re.search(r"(?:\b(?:r|ρ|rho|R²|r²|p|q|t|z)\s*[=:]\s*|\bR²\s*)$", before):
                unit = _STAT_UNIT  # "r = 0.97": a statistic, never a percent
            pool.values.append((label, v, unit))
            km = _FACT_KEY_RE.search(before[-24:])
            if km and km.group(1).lower() not in _FACT_KEY_SKIP:
                keyed.setdefault(f"{km.group(1).lower()}|{unit}", []).append(
                    # quoted: fact-derived, never an exact quantity
                    ('"' + f"{subject} {km.group(1)}".strip() + '"', -v if signed and m.group("sign") != "+" else v)
                )
    for items in keyed.values():
        if len(items) >= 2:
            pool.pairs_of(items, limit=12)


def _panel_pool(panel: Any) -> _Pool:
    kind = str(_pget(panel, "kind", "") or "")
    spec = _pspec(panel)
    unit = _panel_unit(panel)
    pool = _Pool(unit, bool(unit) and "%" in str(unit))
    filler = _FILLERS.get(kind)
    pool.own_baseline = kind in {"change", "forest", "waterfall"}
    pool.temporal = kind in {"change", "trend", "waterfall"}
    if kind == "distribution":
        _fill_distribution(pool, spec, str(_pget(panel, "label") or ""))
    elif filler is not None:
        filler(pool, spec)
    else:
        pool.opaque = True  # custom or unknown form: its data cannot be read
    names: list[Any] = []
    for key in ("values", "series", "groups", "parts", "before", "data", "steps", "names"):
        val = spec.get(key)
        if isinstance(val, Mapping):
            names.extend(val)
            names.extend(k for v in val.values() if isinstance(v, Mapping) for k in v)
        elif key == "names" and isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            names.extend(val)
    for key in ("x", "rows", "cols", "columns", "stages", "spans"):
        seq = spec.get(key)
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                if isinstance(item, Mapping):
                    names.extend(item.values())
                elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                    names.extend(item)
                else:
                    names.append(item)
    if kind == "relate" and isinstance(spec.get("groups"), Sequence) and not isinstance(spec.get("groups"), str):
        names.extend(g for g in spec["groups"] if isinstance(g, str))
    pool.names = list(dict.fromkeys(str(n) for n in names if isinstance(n, str) and n.strip()))
    # Table columns are metrics, not items: they name what a number is, not whose it is.
    columns = set(spec.get("columns") or []) if kind == "table" else set()
    pool.items = [n for n in pool.names if n not in columns]
    if kind in {"trend", "timeline"} and isinstance(spec.get("x"), Sequence):
        pool.x_names = {str(v) for v in spec.get("x") or [] if isinstance(v, str)}
    if isinstance(spec.get("baseline"), str) and spec["baseline"] in pool.items:
        pool.baseline_items = [spec["baseline"]]
    words = " ".join(str(_pget(panel, k) or spec.get(k) or "") for k in ("label", "y_label", "x_label", "title"))
    pool.metric_words = {w for w in re.findall(r"[a-z][a-z0-9-]+", words.lower()) if len(w) > 1}
    extra = " ".join(
        str(_pget(panel, k) or spec.get(k) or "")
        for k in ("unit", "x_unit", "error_label", "points_label", "note", "describe", "subtitle")
    )
    pool.text = " ".join([words, extra, " ".join(pool.names), " ".join(_pfacts(panel))])
    if kind == "relate":
        pool.text += " r R² correlation"  # computed for every relate panel
    pool.label_text = " ".join(str(_pget(panel, k) or spec.get(k) or "") for k in ("label", "y_label", "x_label", "unit"))
    pool.measure_text = " ".join(str(_pget(panel, k) or spec.get(k) or "") for k in ("label", "y_label"))
    pool.change_values = bool(_CHANGE_QUANTITY_RE.search(" ".join([words, str(pool.unit or "")])))
    prose = " ".join(str(_pget(panel, k) or spec.get(k) or "") for k in ("title", "subtitle", "note", "kicker"))
    pool.printed = _printed_numbers(prose)
    _fact_quantities(pool, _pfacts(panel))
    _log_fold(pool, words)
    if "." in kind:  # an extension kind may state checkable quantities
        pool.quantities = _panel_quantities(panel)
    return pool


#: "log2 fold change", "log₁₀ ratio": values on a log scale whose fold is base**value.
_LOG_SCALE_RE = re.compile(r"\blog\s*(?:_?\{?)(2|10|₂|₁₀)\}?|\bln\b", re.IGNORECASE)


def _log_fold(pool: _Pool, words: str) -> None:
    """On a log-scale panel, a fold claim ("rose 2.5x") is base**value, or its inverse."""
    m = _LOG_SCALE_RE.search(words)
    if m is None:
        return
    base = {"2": 2.0, "₂": 2.0, "10": 10.0, "₁₀": 10.0}.get(m.group(1) or "", math.e)
    for label, v, _ in list(pool.values):
        if abs(v) <= 30:
            fold = base**v
            pool.ratios.append(
                (f"{label} = {_fmt(v)} on a log scale = {_fmt(max(fold, 1 / fold))}×", max(fold, 1 / fold), 2 * _sign(v))
            )
    for p in list(pool.pairs):
        if abs(p[1] - p[2]) <= 30:
            fold = base ** abs(p[1] - p[2])
            pool.ratios.append((f"{p[0]}: {_fmt(abs(p[1] - p[2]))} apart on a log scale = {_fmt(fold)}×", fold))


def pair_derivations(a: float, b: float, claim_kind: str) -> list[tuple[str, float]]:
    """What a claim about two values ``a`` and ``b`` may state, as ``(derivation, value)``.

    Always the difference. A percent claim may also be the difference in points
    (fractions x100: 0.08 -> "8%") or the change relative to either value ("relative:b"
    is relative to ``b``); any other claim may be the ratio. ``claim_number_mismatch``
    and the compare brackets share it.
    """
    diff = abs(a - b)
    out = [("difference", diff)]
    if claim_kind == "percent":
        if diff <= 1.0:
            out.append(("points", diff * 100.0))
        if abs(b) > 0:
            out.append(("relative:b", 100.0 * diff / abs(b)))
        if abs(a) > 0:
            out.append(("relative:a", 100.0 * diff / abs(a)))
    elif abs(a) > 0 and abs(b) > 0:
        out.append(("ratio", max(abs(a), abs(b)) / min(abs(a), abs(b))))
    return out


#: A number stated as a difference in points ("8 points", "8.2 pts", "3 pp").
_POINTS_TAIL_RE = re.compile(r"\s*(?:percentage[- ]points?|points?|pts?|pp)\b(?!/)", re.IGNORECASE)
#: Any unsigned number not glued to a word, version, date or range ("GPT-4", "v2.3", "p99").
_ANY_NUM_RE = re.compile(r"(?<![\w.=/^~≈±])(?<!\w-)(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)(?![\w.]*\d)")
_PLAIN_END_RE = re.compile(r"\s*(?:[,;:)!?]|\.(?!\d)|$)")

# Non-metric identifiers / statistical boilerplate ignored by claim_numbers.
_NON_METRIC_RE = re.compile(
    r"(?:"
    # Statistical test boilerplate: p < 0.05, p = 0.01, q <= 0.001, FDR < 0.05, alpha = 0.05
    r"\b(?:p|q|FDR|p-?val(?:ue)?|alpha|α)\s*(?:<=|>=|<|>|=|≤|≥)\s*"
    r"(?:0?\.\d+(?:[eE][+-]?\d+)?|\d+(?:\.\d+)?(?:[eE][+-]?\d+|\s*[×x]\s*10\^?[+-]?\d+))\b"
    # Sample-size / top-k / pass@k design labels
    r"|\b[nN]\s*=\s*\d+(?:,\d{3})*(?:\.\d+)?[kKmM]?\b"
    r"|\btop[-\s]+\d+\b"
    r"|\b(?:pass|best|recall|hit|ndcg|precision)@\d+\b"
    # Model / architecture / hardware identifiers (both hyphenated and space-separated)
    r"|\b(?:GPT|Llama|LLaMA|Qwen|Claude|Gemini|Mistral|Mixtral|Gemma|Phi|DeepSeek|"
    r"ResNet|DenseNet|EfficientNet|MobileNet|ConvNeXt|ViT|Swin|CLIP|BERT|RoBERTa|DeBERTa|"
    r"T5|Flan|Whisper|YOLO|SDXL|RTX|GTX|Tesla|AlphaFold|ESM)\s*[-/]?\s*v?\d+(?:\.\d+)*[A-Za-z0-9_./-]*\b"
    # Precision / quantization / bit-width / percentile tokens
    r"|\b(?:FP|BF|INT|UINT|NF|TF)(?:4|8|16|32|64)\b"
    r"|\bQ\d+_[A-Za-z0-9_]+\b"
    r"|\b\d+[- ]bits?\b"
    r"|\bv\d+(?:\.\d+)*\b"
    # Parameter counts (8B, 70B, 1.5B, 125M) when not preceded by a currency sign
    r"|(?<![$€£])\b\d+(?:\.\d+)?[BM]\b"
    r")",
    re.IGNORECASE,
)

# Trailing design/sample count nouns ("5 seeds", "3 replicates", "10k steps").
_DESIGN_COUNT_NOUN_RE = re.compile(
    r"^\s+(?:(?:parallel|random|independent|separate|different|distinct|new|more|extra|additional|"
    r"concurrent|identical|repeated|held-out|test|training|eval(?:uation)?)\s+)?(?P<noun>seeds?|replicates?|triplicates?|duplicates?|runs?|trials?|epochs?|steps?|"
    r"iterations?|iters?|folds?|layers?|heads?|experts?|GPUs?|TPUs?|CPUs?|nodes?|workers?|"
    r"threads?|models?|variants?|benchmarks?|datasets?|tasks?|prompts?|subjects?|patients?|"
    r"mice|wells?|plates?|batches?|classes?|groups?|clusters?|panels?)\b",
    re.IGNORECASE,
)

# Unit canonicalization: unit string -> (dimension, scale_in_base_unit)
_UNIT_CANON: dict[str, tuple[str, float]] = {
    # Time (base: s)
    "ps": ("time", 1e-12),
    "ns": ("time", 1e-9),
    "us": ("time", 1e-6),
    "µs": ("time", 1e-6),
    "μs": ("time", 1e-6),
    "ms": ("time", 1e-3),
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "secs": ("time", 1.0),
    "second": ("time", 1.0),
    "seconds": ("time", 1.0),
    "min": ("time", 60.0),
    "mins": ("time", 60.0),
    "minute": ("time", 60.0),
    "minutes": ("time", 60.0),
    "h": ("time", 3600.0),
    "hr": ("time", 3600.0),
    "hrs": ("time", 3600.0),
    "hour": ("time", 3600.0),
    "hours": ("time", 3600.0),
    # Length (base: m)
    "pm": ("length", 1e-12),
    "nm": ("length", 1e-9),
    "um": ("length", 1e-6),
    "µm": ("length", 1e-6),
    "μm": ("length", 1e-6),
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "m": ("length", 1.0),
    "km": ("length", 1e3),
    # Concentration (base: M)
    "pM": ("conc", 1e-12),
    "nM": ("conc", 1e-9),
    "uM": ("conc", 1e-6),
    "µM": ("conc", 1e-6),
    "μM": ("conc", 1e-6),
    "mM": ("conc", 1e-3),
    "M": ("conc", 1.0),
    # Mass (base: g)
    "ng": ("mass", 1e-9),
    "ug": ("mass", 1e-6),
    "µg": ("mass", 1e-6),
    "μg": ("mass", 1e-6),
    "mg": ("mass", 1e-3),
    "g": ("mass", 1.0),
    "kg": ("mass", 1e3),
    # Power (base: W)
    "uW": ("power", 1e-6),
    "µW": ("power", 1e-6),
    "μW": ("power", 1e-6),
    "mW": ("power", 1e-3),
    "W": ("power", 1.0),
    "kW": ("power", 1e3),
    "MW": ("power", 1e6),
    "GW": ("power", 1e9),
    # Energy (base: J / Wh)
    "mJ": ("energy", 1e-3),
    "J": ("energy", 1.0),
    "kJ": ("energy", 1e3),
    "MJ": ("energy", 1e6),
    "Wh": ("watt_hour", 1.0),
    "kWh": ("watt_hour", 1e3),
    "MWh": ("watt_hour", 1e6),
    # Frequency (base: Hz)
    "Hz": ("freq", 1.0),
    "kHz": ("freq", 1e3),
    "MHz": ("freq", 1e6),
    "GHz": ("freq", 1e9),
    # Bytes (base: B)
    "B": ("bytes", 1.0),
    "kB": ("bytes", 1e3),
    "KB": ("bytes", 1e3),
    "MB": ("bytes", 1e6),
    "GB": ("bytes", 1e9),
    "TB": ("bytes", 1e12),
    "KiB": ("bytes", 1024.0),
    "MiB": ("bytes", 1024.0**2),
    "GiB": ("bytes", 1024.0**3),
    "TiB": ("bytes", 1024.0**4),
    # Voltage / Current / Pressure
    "mV": ("volt", 1e-3),
    "V": ("volt", 1.0),
    "kV": ("volt", 1e3),
    "uA": ("curr", 1e-6),
    "µA": ("curr", 1e-6),
    "μA": ("curr", 1e-6),
    "mA": ("curr", 1e-3),
    "A": ("curr", 1.0),
    "Pa": ("press", 1.0),
    "kPa": ("press", 1e3),
    "MPa": ("press", 1e6),
    "GPa": ("press", 1e9),
}

_SCALE_UNIT_MAP: dict[str, float] = {
    "k": 1e3,
    "K": 1e3,
    "$k": 1e3,
    "thousand": 1e3,
    "thousands": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "$M": 1e6,
}


def unit_scale_factor(from_unit: str | None, to_unit: str | None) -> float | None:
    """Return ``f`` such that ``1 from_unit == f to_unit``, or ``None`` if incompatible."""
    fu = (from_unit or "").strip()
    tu = (to_unit or "").strip()
    if fu == tu and fu:
        return 1.0
    a = _UNIT_CANON.get(fu)
    b = _UNIT_CANON.get(tu)
    if a is not None and b is not None and a[0] == b[0]:
        return a[1] / b[1]
    if fu in _SCALE_UNIT_MAP and not tu:
        return _SCALE_UNIT_MAP[fu]
    if tu in _SCALE_UNIT_MAP and not fu:
        return 1.0 / _SCALE_UNIT_MAP[tu]
    return None


def _compatible_units(unit: str) -> list[str]:
    u = unit.strip()
    info = _UNIT_CANON.get(u)
    if info is None:
        return [u] if u else []
    dim = info[0]
    peers = [k for k, (d, _) in _UNIT_CANON.items() if d == dim]
    return sorted(set(peers), key=len, reverse=True)


def _match_unit_tail(rest: str, unit: str | None) -> str | None:
    if not unit or not unit.strip():
        return None
    for cand_unit in _compatible_units(unit):
        m = re.match(rf"\s*({re.escape(cand_unit)})(?!\w)", rest)
        if m:
            return m.group(1)
    return None


def claim_numbers(takeaway: str, unit: str | None = None) -> list[tuple[str, float, str]]:
    """Numbers the takeaway states, in order, as ``(kind, value, text)``.

    ``kind`` is "percent" ("12%", not "95% CI"), "fold" ("4x", "2.3×"), "points"
    ("8 points", "3 pp") or "plain": a bare number that ends a clause ("costs 13"),
    uses a ``k`` magnitude suffix ("1.5k"), or carries ``unit`` (or an SI-compatible
    unit, e.g. "80 ms" when ``unit="s"``). Model/precision tokens, p-values, sample
    counts ("5 seeds", "10k steps"), and calendar years (1990–2035) are left out.
    """
    if not isinstance(takeaway, str):
        return []
    ignored: list[tuple[int, int]] = [m.span() for m in _NON_METRIC_RE.finditer(takeaway)]
    found: list[tuple[int, str, float, str]] = []
    taken: list[tuple[int, int]] = []
    for kind, rx in (("percent", _PCT_CLAIM_RE), ("fold", _FOLD_CLAIM_RE)):
        for m in rx.finditer(takeaway):
            if any(s <= m.start() < e for s, e in ignored):
                continue
            val = float(m.group("num").replace(",", ""))
            if math.isfinite(val) and (kind == "percent" or (val > 0 and (val != 1.0 or "." in m.group("num")))):
                found.append((m.start(), kind, val, m.group(0).strip()))
                taken.append(m.span())
    for m in _ANY_NUM_RE.finditer(takeaway):
        if any(s <= m.start() < e for s, e in taken) or any(s <= m.start() < e for s, e in ignored):
            continue
        text, rest = m.group("num"), takeaway[m.end() :]
        if rest[:1] in {"%", "x", "\N{MULTIPLICATION SIGN}"}:
            continue
        val = float(text.replace(",", ""))
        # Support k/K magnitude suffix ("1.5k" -> 1500), unless followed by a design count noun ("10k steps").
        k_match = re.match(r"([kK])(?![A-Za-z0-9_])", rest)
        if k_match:
            after_k = rest[1:]
            noun_m = _DESIGN_COUNT_NOUN_RE.match(after_k)
            if noun_m and (not unit or noun_m.group("noun").lower() != unit.strip().lower()):
                continue
            u_match = _match_unit_tail(after_k, unit)
            if u_match or _PLAIN_END_RE.match(after_k):
                raw = f"{text}{k_match.group(1)}" + (f" {u_match}" if u_match else "")
                found.append((m.start(), "plain", val * 1000.0, raw))
            continue
        tail = _POINTS_TAIL_RE.match(rest)
        if tail:
            found.append((m.start(), "points", val, text + tail.group(0)))
            continue
        noun_m = _DESIGN_COUNT_NOUN_RE.match(rest)
        if noun_m and (not unit or noun_m.group("noun").lower() != unit.strip().lower()):
            continue
        u_match = _match_unit_tail(rest, unit)
        if u_match:
            # Include unit in raw when it differs from exact axis unit so callers can scale it.
            raw = f"{text} {u_match}" if unit and u_match != unit.strip() else text
            found.append((m.start(), "plain", val, raw))
            continue
        if re.fullmatch(r"\d{4}", text) and 1990 <= int(text) <= 2035:
            continue  # a calendar year
        if _PLAIN_END_RE.match(rest):
            found.append((m.start(), "plain", val, text))
    return [(kind, val, text) for _, kind, val, text in sorted(found)]


def stated_match(claim: float, text: str, candidate: float) -> bool:
    """True when ``candidate`` rounds to ``claim`` as written ("8" is 7.5..8.5, "8.2" is
    8.15..8.25): tighter than the mismatch audit, for marks drawn on the strength of it."""
    digits = re.search(r"\.(\d+)", text)
    half = 0.5 * 10.0 ** -(len(digits.group(1)) if digits else 0)
    if re.search(r"\d[kK](?!\w)", text):
        half *= 1000.0
    return math.isfinite(candidate) and abs(abs(candidate) - claim) <= half * (1 + 1e-9)


#: A claim printed coarsely: a whole number ending in zero ("40", "1,200") or a "k" magnitude.
_COARSE_RE = re.compile(r"^\d[\d,]*0(?![\d.])|(?<![.\d])\d+[kK](?!\w)")


def claim_close(claim: float, text: str, candidate: float) -> bool:
    """True when the takeaway's ``claim`` (printed as ``text``) states ``candidate``.

    The match is at the claim's printed precision (:func:`stated_match`: "0.84" is
    0.835..0.845, "91.4%" is 91.35..91.45, "3x" is 2.5..3.5). A claim printed coarsely
    ("1,200 ms", "40", "3k") may also be within 2% of the candidate, since its trailing
    zeros say nothing about precision. A claim that truncates the value instead of
    rounding it ("2.4x" for 2.454) also matches. No absolute tolerance: the rule scales
    with the number. ``claim_number_mismatch`` and ``mint.check`` both use it.
    """
    if not math.isfinite(candidate):
        return False
    if stated_match(claim, text, candidate):
        return True
    digits = re.search(r"\.(\d+)", text)
    if not re.search(r"\d[kK](?!\w)", text):
        places = len(digits.group(1)) if digits else 0
        scale = 10.0**places
        if abs(math.floor(abs(candidate) * scale + 1e-9) / scale - claim) <= 0.5 / scale * 1e-6 + 1e-12:
            return True  # truncated, not rounded
    return bool(_COARSE_RE.search(text.strip())) and candidate != 0 and abs(abs(candidate) - claim) <= 0.02 * abs(candidate)


def claimed_pairs(
    claim: tuple[str, float, str], values: Mapping[str, float], *, percent_unit: bool = False
) -> list[tuple[str, str, str]]:
    """Pairs of ``values`` whose difference (or ratio, or change) is the claimed number.

    Returns ``(a, b, derivation)`` for every pair that matches; a claim that equals an
    item's own value (or that value x100) is a level, not a difference, and matches none.
    On a "%" quantity (``percent_unit``) a percent claim is read as a difference in
    points only: a relative change of a percentage would be a second, ambiguous reading.
    """
    kind, val, text = claim
    for v in values.values():
        if stated_match(val, text, v) or (abs(v) <= 1 and stated_match(val, text, 100 * v)):
            return []
    wanted = {
        "percent": {"difference"} if percent_unit else {"difference", "points", "relative"},
        "fold": {"ratio"},
    }.get(kind, {"difference", "points"})
    names = list(values)
    out: list[tuple[str, str, str]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            derivs = pair_derivations(values[a], values[b], "fold" if kind == "fold" else "percent")
            for how, v in derivs:
                if how.split(":")[0] in wanted and stated_match(val, text, v):
                    out.append((a, b, how))
                    break
    return out


def fact_states(claim: tuple[str, float, str], fact: str) -> bool:
    """True when a fact (or fact segment) prints the claimed number, as is or x100
    (a fraction stated in points or percent)."""
    kind, val, text = claim
    for num in _parse_fact_numbers([fact]):
        if stated_match(val, text, num):
            return True
        if kind != "fold" and num <= 1 and stated_match(val, text, 100 * num):
            return True
    return False


#: A hedged number ("about 40%", "~3x") may be off by this much, relative to the true value.
HEDGED_TOLERANCE = 0.25

_HEDGE_BEFORE_RE = re.compile(
    r"\b(?:about|approx\.?|approximately|roughly|nearly|around|almost|near|circa|some|"
    r"close\s+to|just\s+(?:over|under))\s+(?:an?\s+)?$",
    re.IGNORECASE,
)
_LOWER_BOUND_RE = re.compile(
    r"(?:[>≥]\s*|\b(?:over|more\s+than|greater\s+than|at\s+least|above|beyond|exceeding|past|"
    r"upwards\s+of|in\s+excess\s+of)\s+(?:an?\s+|the\s+)?)$",
    re.IGNORECASE,
)
_UPPER_BOUND_RE = re.compile(
    r"(?:[<≤]\s*|\b(?:under|less\s+than|fewer\s+than|at\s+most|below|up\s+to|within|"
    r"no\s+more\s+than)\s+(?:an?\s+|the\s+)?)$",
    re.IGNORECASE,
)
#: "by 13 points", "a gap of 0.13": the number is a difference (or, for "%", a change).
_BY_CUE_RE = re.compile(
    r"(?:\bby|\b(?:gap|margin|lead|difference|delta|improvement|gain|drop|deficit|advantage)\s+of|"
    r"\b(?:gap|margin|difference|delta|spread)\b(?:\s+[\w/'-]+){0,2}?\s+(?:is|of|reaches|hits|widens\s+to|"
    r"narrows\s+to|grows\s+to|shrinks\s+to|stays\s+at|=))\s+"
    r"(?:(?:about|approx\.?|approximately|roughly|nearly|around|almost|over|more\s+than|at\s+least|"
    r"under|less\s+than|up\s+to)\s+)?(?:an?\s+)?$",
    re.IGNORECASE,
)
_RATIO_CUE_RE = re.compile(r"\b(?:ratio|factor|speed-?up)\s+(?:of\s+)?(?:about\s+|roughly\s+|~)?$", re.IGNORECASE)
_TIMES_AFTER_RE = re.compile(r"^\s*(?:times\b|-fold\b|fold\b)", re.IGNORECASE)
#: "93% of top accuracy", "60% of the best score": a fraction of the measure's extreme.
_OF_EXTREME_RE = re.compile(
    r"^\s*of\s+(?:the\s+)?(?:(?P<hi>top|best|max(?:imum)?|peak|highest|leader'?s?|leading)|"
    r"(?P<lo>lowest|min(?:imum)?|worst|bottom))\b",
    re.IGNORECASE,
)
_OF_AFTER_RE = re.compile(r"^\s*(?:of|share)\b(?:\s+the)?\s*", re.IGNORECASE)
#: "falls 85%", "cuts latency 25%": a change verb shortly before the number makes it a change.
_CHANGE_VERB_RE = re.compile(
    r"\b(?:fall|falls|fell|drop|drops|dropped|cut|cuts|reduce|reduces|reduced|lower|lowers|lowered|"
    r"decrease|decreases|decreased|decline|declines|declined|shrink|shrinks|shrank|rise|rises|rose|"
    r"grow|grows|grew|gain|gains|gained|improve|improves|improved|increase|increases|increased|"
    r"climb|climbs|climbed|jump|jumps|jumped|boost|boosts|boosted|lift|lifts|lifted|raise|raises|"
    r"raised|trim|trims|trimmed|slash|slashes|slashed|shave|shaves|shaved|beat|beats|leads|trails|"
    r"dip|dips|dipped|slip|slips|slipped|sink|sinks|sank|lose|loses|lost|add|adds|added|"
    r"save|saves|saved|shed|sheds|soar|soars|soared|surge|surges|surged|plunge|plunges|plunged|shift|shifts|shifted|move|moves|moved)\b"
    r"(?:\s+[\w'-]+){0,3}\s+$",
    re.IGNORECASE,
)
#: "rises from 60% to 72%", "reaches 0.84": the number is a level even after a change verb.
_LEVEL_BEFORE_RE = re.compile(
    r"\b(?:from|to|at|of|is|was|are|were|the|past|reach(?:es|ed)?|hits?|above|below|near|around|under|over|=)\s+"
    r"(?:about\s+|roughly\s+|nearly\s+)?$",
    re.IGNORECASE,
)
#: "25% more accurate", "a 50% drop": a comparative or change noun after the number makes it a change.
_COMPARATIVE_AFTER_RE = re.compile(
    r"^\s*(?:more|less|fewer|higher|lower|ahead|behind|faster|slower|better|worse|cheaper|"
    r"costlier|larger|smaller|bigger|greater|shorter|longer|drop|decline|decrease|reduction|cut|"
    r"increase|gain|rise|improvement|jump|boost|uplift|lift|speedup|speed-up|slowdown|regression)\b",
    re.IGNORECASE,
)
_BELOW_ABOVE_AFTER_RE = re.compile(
    r"^\s*(?:(?i:above|below|ahead\s+of|behind)\b|(?i:over|under)\s+(?:the\s+)?[A-Z])",  # "134 over PPO-base"
)
_COUNT_BEFORE_RE = re.compile(
    r"(?:\b\d+\s+(?:out\s+)?of\s+(?:the\s+)?|\b(?:all|first|last|rank|leads?|wins?|#)\s*)$",
    re.IGNORECASE,
)
_COUNT_AFTER_RE = re.compile(r"^\s+(?:out\s+)?of\s+(?:the\s+)?(?:\d|all\b)", re.IGNORECASE)
#: "week 5", "epoch 7", "Pass 3": a position on an axis, not a measured quantity.
_INDEX_BEFORE_RE = re.compile(
    r"\b(?:weeks?|days?|months?|quarters?|epochs?|steps?|pass(?:es)?|rounds?|phases?|stages?|versions?|"
    r"layers?|seeds?|cycles?|generations?|laps?|trials?|iterations?|levels?|tiers?|grades?|figs?\.?|"
    r"figures?|tables?|panels?|rows?|columns?|sections?|chapters?|items?|questions?|runs?|batch(?:es)?|"
    r"waves?|blocks?|lots?|hours?|minutes?|days?|years?|sites?|cohorts?|arms?|groups?|cells?|lines?|"
    r"[QHW]|FY)\s*$",
    re.IGNORECASE,
)
_CONNECTOR_AFTER_RE = re.compile(
    r"^\s*(?:to|and|or|vs\.?|versus|than|while|but|overall|in|on|for|after|before|at|with|when|"
    r"whereas|compared|across|over|under|against|from|per|→|->|[–—-]\s*\d)\b",
    re.IGNORECASE,
)
_UNIT_AFTER_RE = re.compile(r"^\s*([^\s\d(),;:.!?]+)")
_SPLIT_HEDGE_RE = re.compile(
    r"^\s*[%x\N{MULTIPLICATION SIGN}]?\s*(?:[^\s\d(),;:]+\s*)?(?:and|or|to|vs\.?|versus|,|–|-)\s*$"
)

#: What each derivation of a claim is called in a message.
_HOW_NAMES = {
    "value": "value",
    "difference": "difference",
    "ratio": "ratio",
    "relative": "percent change",
    "share": "share",
    "count": "count",
    "of_extreme": "fraction of the extreme",
}

#: A change's direction is the last of these words before the number in its clause.
_DOWN_RE = re.compile(
    r"\b(?:fall|falls|fell|fallen|falling|drop|drops|dropped|dropping|cut|cuts|cutting|reduce|reduces|"
    r"reduced|reducing|lowers|lowered|lowering|decrease|decreases|decreased|decline|declines|declined|"
    r"shrink|shrinks|shrank|trim|trims|trimmed|slash|slashes|slashed|shave|shaves|shaved|dip|dips|"
    r"dipped|slip|slips|slipped|sink|sinks|sank|lose|loses|lost|down|plunge|plunges|plunged|"
    r"tumble|tumbles|tumbled|halve|halves|halved|saves?|saved|sheds?)\b",
    re.IGNORECASE,
)
_UP_RE = re.compile(
    r"\b(?:rise|rises|rose|risen|rising|grow|grows|grew|grown|growing|gain|gains|gained|increase|"
    r"increases|increased|climb|climbs|climbed|jump|jumps|jumped|boost|boosts|boosted|lift|lifts|"
    r"lifted|raise|raises|raised|up|soar|soars|soared|surge|surges|surged|double|doubles|doubled|"
    r"triple|triples|tripled|spike|spikes|spiked|adds?|added)\b",
    re.IGNORECASE,
)
#: Words whose direction depends on the measure ("faster", "improves") or on which
#: item is named first ("higher than"): after one, the direction is unknown.
_DIR_UNKNOWN_RE = re.compile(
    r"\b(?:improve|improves|improved|improving|better|worse|worsens?|worsened|faster|slower|"
    r"regress(?:es|ed)?|changes?|changed|shifts?|shifted|moves?|moved|vs\.?|versus|than|"
    r"higher|lower|more|less|above|below|ahead|behind)\b",
    re.IGNORECASE,
)
_DOWN_AFTER_RE = re.compile(r"^\s*(?:drop|decline|decrease|reduction|cut|fall|loss|slowdown)\b", re.IGNORECASE)
_UP_AFTER_RE = re.compile(r"^\s*(?:increase|gain|rise|jump|boost|uplift|lift|growth|spike)\b", re.IGNORECASE)
#: "not 42%", "rather than 3x": a number the takeaway rejects.
_NEGATED_BEFORE_RE = re.compile(r"\b(?:not|rather\s+than|instead\s+of|never)\s+(?:the\s+)?$", re.IGNORECASE)
#: Panels whose values are themselves changes ("Peak shift Δ2θ", "Accuracy gain").
_CHANGE_QUANTITY_RE = re.compile(
    r"\b(?:shift|change|delta|difference|gain|improvement|reduction|uplift|lift|drop|increase|decrease|"
    r"savings?|speed-?up|effect)s?\b|Δ",
    re.IGNORECASE,
)
#: Words that make a number one item's own change ("checkout rises 4x"), not a comparison.
_OWN_CHANGE_RE = re.compile(
    r"\b(?:chang|shift|mov|grow|grew|rose|rise|ris|fell|fall|drop|cut|gain|lost|los|jump|climb|declin|"
    r"increas|decreas|improv|doubl|tripl|halv|spik|slip|dip|shrank|shrink|recover)\w*",
    re.IGNORECASE,
)
_CHANGE_VERB_ANY = re.compile(
    r"\b(?:ris|rose|grow|grew|fall|fell|drop|cut|climb|jump|declin|increas|decreas|improv|gain|reach|mov|shift|"
    r"lift|slip|dip|recover)\w*",
    re.IGNORECASE,
)
#: "per 50,000 units": a normalising base, not a finding.
_PER_BEFORE_RE = re.compile(r"\bper\s+$", re.IGNORECASE)
#: "the 24 h exposure", "its 989 TFLOP/s roof", "the (111) peak": a number naming a thing.
_ATTRIBUTIVE_BEFORE_RE = re.compile(r"(?:^|\b)(?:the|its|their|this|that|our|each)\s+\(?$", re.IGNORECASE)
#: "683 to 409 MB", "53 vs 85 kJ/mol", "63–87%": the first number shares the second's unit.
_SHARED_UNIT_RE = re.compile(r"^\s*(?:to|vs\.?|versus|and|or|→|->|–|—|-)\s*$", re.IGNORECASE)
#: Statistic, threshold or fit-parameter names that say what a number is.
_QUANTITY_WORDS = frozenset(
    {
        "slope", "intercept", "exponent", "barrier", "half-life", "roof", "ceiling", "cap", "limit",
        "budget", "target", "threshold", "sla", "slo", "spec", "goal", "cutoff", "auc", "auroc", "ece",
        "r", "r²", "r2", "t", "z", "p", "df", "ci", "sd", "sem", "se", "iqr",
    }
)  # fmt: skip
_TOKEN_RE = re.compile(r"[^\s,;:()\[\]{}\"'“”=<>|≤≥]+")
#: "95% CI -112 to -53", "CI [-3.3, 8.0]": the bounds of an interval.
_INTERVAL_BEFORE_RE = re.compile(
    r"\b(?:CIs?|confidence\s+interval|credible\s+interval|interval|IQR|range)\b[^.;:\n]{0,24}$", re.IGNORECASE
)
#: A clause about the axes or about data left out: its numbers are not findings.
_CONTEXT_CLAUSE_RE = re.compile(
    r"\b(?:axis|axes|y-axis|x-axis|ticks?|gridlines?|excluded|excludes|exclude|omitted|removed|dropped\s+from)\b",
    re.IGNORECASE,
)
#: "Nov 13", "13 Nov": a date.
_MONTH_RE = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_DATE_BEFORE_RE = re.compile(rf"\b{_MONTH_RE}\s+$")
_DATE_AFTER_RE = re.compile(rf"^\s+{_MONTH_RE}\b")
#: "rose 0.020% to 0.140%", "80.2% → 85.0%": the first of a from–to pair is a level.
_TO_LEVEL_AFTER_RE = re.compile(r"^\s*(?:[^\s\d]{1,8}\s*)?(?:to|→|->)\s*[+\-\N{MINUS SIGN}]?[$€£]?\d")
_TIME_NOUNS = frozenset({"days", "weeks", "months", "years", "quarters", "cycles", "epochs", "steps"})
#: "3 orders", "20 metrics": an integer counting things.
_PLURAL_AFTER_RE = re.compile(r"^\s+([a-z][a-z-]*s)\b")
#: A unit the panel does not declare ("85 kJ/mol", "3.0 pts/hr", "230 °C").
_UNITLIKE_AFTER_RE = re.compile(r"^\s*((?:°\s?[CFK])|[A-Za-zµμ°%$·]+(?:/[A-Za-zµμ²·]+)+)(?![\w/])")


class _Claim:
    __slots__ = (
        "direction", "end", "foreign", "hedge", "hows", "kind", "of_extreme", "of_item", "raw", "scale", "shown",
        "start", "unit", "val",
    )  # fmt: skip

    def __init__(self, kind: str, val: float, raw: str, start: int, end: int) -> None:
        self.kind = kind
        self.val = val
        self.raw = raw
        self.start = start
        self.end = end
        m = re.match(r"^[\d,.]+[kK]?\s+(\S.*)$", raw.strip())
        self.unit: str | None = m.group(1).strip() if m and kind == "plain" else None
        self.hedge: str | None = None
        self.hows: list[str] = []
        self.shown = raw
        self.of_item = False
        self.of_extreme: str | None = None
        #: +1 a rise, -1 a fall, 0 unknown or not a change
        self.direction = 0
        #: the clause names a quantity the figure does not plot ("AUROC of 0.91")
        self.foreign = ""
        #: 10**exponent of a number in scientific notation ("2.2 × 10⁻⁵"); its printed
        #: precision is the mantissa's, so it is compared as mantissa = value / scale
        self.scale = 1.0


_SUP_EXP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
#: "2.2 × 10⁻⁵", "2.2x10^-5", "2.2 × 10^{-5}", "2.21e-05", "2.21E−5"
_SCI_RE = re.compile(
    r"(?<![\w.])(?P<m>\d+(?:\.\d+)?)\s*(?:[eE](?P<e>[+\-\N{MINUS SIGN}]?\d+)"
    r"|[×xX·]\s*10\s*(?:\^\s*\{?(?P<c>[+\-\N{MINUS SIGN}]?\d+)\}?|(?P<u>[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))(?![\w.])"
)


def _sci_claims(text: str) -> list[_Claim]:
    """Numbers written in scientific notation, as plain claims with their ``scale``."""
    out = []
    for m in _SCI_RE.finditer(text):
        exp_txt = m.group("e") or m.group("c") or (m.group("u") or "").translate(_SUP_EXP)
        try:
            exp = int(exp_txt.replace("\N{MINUS SIGN}", "-"))
            mant = float(m.group("m"))
        except ValueError:
            continue
        c = _Claim("plain", mant * 10.0**exp, m.group(0), m.start(), m.end())
        c.unit, c.scale, c.hows = None, 10.0**exp, ["value"]
        out.append(c)
    return out


def _name_spans(text: str, pools: Sequence[_Pool]) -> list[tuple[int, int]]:
    """Where the takeaway quotes an item name that holds a digit ("2 at.%", "W5")."""
    spans: list[tuple[int, int]] = []
    lower = text.lower()
    for pool in pools:
        for name in [*pool.names, *(w for q in pool.quantities for w in (q.item, q.name) if w)]:
            n = name.strip().lower()
            if not any(ch.isdigit() for ch in n):
                continue
            for m in re.finditer(re.escape(n), lower):
                spans.append(m.span())
        # a stated quantity's item written in part: its tokens that mix digits and
        # letters ("2p" of "Ti⁴⁺ 2p", "(110)") name the item; they are not numbers
        for item in {q.item for q in pool.quantities if q.item}:
            # an item named in another word order ("At 1000 K Li⁺" for "Li⁺ 1000 K"): its
            # numbers are part of the name too
            whole = _item_named(item, text)
            for tok in item.lower().split():
                if re.search(r"\d", tok) and (whole or re.search(r"[^\d.,]", tok)):
                    for m in re.finditer(rf"(?<![\w.]){re.escape(tok)}(?![\w]|[.,]\d)", lower):
                        spans.append(m.span())
    return spans


def _within(pos: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def _clause_start(text: str, pos: int) -> int:
    return max([0, *(m.end() for m in _CLAUSE_BREAK_RE.finditer(text) if m.end() <= pos)])


def _clause_text(text: str, claim: _Claim) -> str:
    """The clause around ``claim``, up to the next clause break or sentence end."""
    lo = _clause_start(text, claim.start)
    ends = [m.start() for m in _CLAUSE_BREAK_RE.finditer(text) if m.start() >= claim.end]
    ends += [m.start() for m in re.finditer(r"\.(?:\s|$)", text) if m.start() >= claim.end]
    return text[lo : min(ends) if ends else len(text)]


def _direction(text: str, claim: _Claim) -> int:
    """+1 / -1 when the clause says the number rose or fell ("cuts", "rises", "+18%")."""
    lo = _clause_start(text, claim.start)
    before = text[lo : claim.start]
    after = text[claim.end :]
    if _DOWN_AFTER_RE.match(after):
        return -1
    if _UP_AFTER_RE.match(after):
        return 1
    if before.endswith("+"):
        return 1
    if before.endswith("\N{MINUS SIGN}") or re.search(r"(?:^|[\s(])-$", before):
        return -1
    hits = [(m.start(), -1) for m in _DOWN_RE.finditer(before)]
    hits += [(m.start(), 1) for m in _UP_RE.finditer(before)]
    hits += [(m.start(), 0) for m in _DIR_UNKNOWN_RE.finditer(before)]
    hits = [h for h in hits if not re.search(r"\b(?:make|makes|made|making|add|adds|sum|sums)\s+$", before[: h[0]])]
    # "speeds up", "sped up": faster says nothing about which way the measure moved
    phrasal = [m.span() for m in re.finditer(r"\b(?:speed(?:s|ed)?|sped|scales?|scaled)\s+(?:up|down)\b", before, re.IGNORECASE)]
    hits = [h if not any(a <= h[0] < b for a, b in phrasal) else (h[0], 0) for h in hits]
    return max(hits)[1] if hits else 0


_STOPWORDS = frozenset(
    ["a", "an", "the", "of", "in", "on", "at", "to", "by", "for", "from", "with", "and", "or", "vs", "is", "are", "was", "were", "its", "their", "this", "that", "as", "than", "per", "only", "all", "each", "both", "while", "but"]
)


def _known_word(tok: str, words: set[str], initials: set[str]) -> bool:
    low = tok.lower().strip(".")
    if low in words or (tok.isupper() and low in initials):
        return True
    return len(low) >= 3 and any(len(w) >= 3 and (low.startswith(w) or w.startswith(low)) for w in words)


def _quantity_token(tok: str, at_sentence_start: bool) -> bool:
    """A token that names a quantity: an acronym, a symbol, a fit parameter or a threshold."""
    bare = tok.strip(".!?")
    if not bare or bare[0].isdigit():
        return False
    if bare.lower() in _QUANTITY_WORDS:
        return True
    if re.search(r"[²³₀-₉⁰-⁹α-ωΑ-ΩΔ½]", bare):
        return True
    if not bare[0].isupper():
        return False
    if sum(ch.isupper() for ch in bare) >= 2 or any(ch.isdigit() for ch in bare):
        return True
    return not at_sentence_start and len(bare) <= 4 and bare[1:].isalpha()


def _foreign_quantity(text: str, claim: _Claim, words: set[str], initials: set[str], stops: set[str]) -> str:
    """The quantity name nearest before ``claim`` in its clause, if the figure never names it.

    Walking back from the number, the first quantity-like token (an acronym, a symbol,
    a fit parameter or threshold word) decides: unknown to the figure, the number is
    about something else ("AUROC of 0.91" on a calibration curve). A word the figure
    does use (its metric or an item name) ends the walk.
    """
    lo = _clause_start(text, claim.start)
    for m in reversed(list(_TOKEN_RE.finditer(text[lo : claim.start]))):
        tok = m.group(0).strip(".!?")
        if not tok or tok.lower() in _STOPWORDS or not re.search(r"[A-Za-zα-ωΑ-Ω]", tok):
            continue
        pos = lo + m.start()
        start = pos == 0 or bool(re.search(r"[.;!?]\s*$", text[:pos]))
        if _quantity_token(tok, start):
            if _known_word(tok, words, initials):
                return ""
            if tok not in _UNIT_CANON:
                return tok
        elif tok.lower() in stops:
            return ""
    return ""


def _extract_claims(text: str, pools: Sequence[_Pool]) -> list[_Claim]:
    """Every number the takeaway states, typed by the quantity it claims.

    Starts from :func:`claim_numbers` (shared with ``mint.check``), read with each
    panel's unit, and adds the numbers it leaves out that still read as quantities
    ("from 0.71 to 0.84", "3 times", "10 nM" on a "%" panel). A number the engine
    cannot type ("3 domains", "week 5", "per 50,000 units", "the 24 h window") is kept
    with ``hows=["any"]``: it is checked against everything and reported unverified,
    never contradicted.
    """
    units = [None, *dict.fromkeys(u for p in pools for u in (p.unit, *p.extra_units) if u)]
    by_start: dict[int, _Claim] = {}
    for unit in units:
        pos = 0
        for kind, val, raw in claim_numbers(text, unit):
            found = re.compile(rf"(?<![\w.,]){re.escape(raw)}").search(text, pos)
            if found is None:
                continue
            idx, pos = found.start(), found.end()
            prev = by_start.get(idx)
            if prev is None or len(raw) > len(prev.raw):
                by_start[idx] = _Claim(kind, val, raw, idx, idx + len(raw))
    ignored = [m.span() for m in _NON_METRIC_RE.finditer(text)]
    names = _name_spans(text, pools)
    known_units = set(_UNIT_CANON) | set(_SCALE_UNIT_MAP) | {u for p in pools for u in (p.unit, *p.extra_units) if u}
    metric_words = set().union(*(p.metric_words for p in pools))
    item_names = [n.lower() for p in pools for n in p.names]
    for m in _ANY_NUM_RE.finditer(text):
        start = m.start()
        if any(c.start <= start < c.end for c in by_start.values()) or _within(start, ignored):
            continue
        num, rest = m.group("num"), text[m.end() :]
        if rest[:1] in {"%", "x", "X", "\N{MULTIPLICATION SIGN}"}:
            continue  # claim_numbers left it out on purpose ("95% CI", "1x")
        if re.fullmatch(r"\d{4}", num) and 1990 <= int(num) <= 2035:
            continue
        if _DESIGN_COUNT_NOUN_RE.match(rest):
            continue
        val = float(num.replace(",", ""))
        if _TIMES_AFTER_RE.match(rest):
            by_start[start] = _Claim("fold", val, num + "x", start, m.end())
            continue
        um = _UNIT_AFTER_RE.match(rest)
        if um and um.group(1) in known_units:
            if um.group(1) in _SCALE_UNIT_MAP and _DESIGN_COUNT_NOUN_RE.match(rest[um.end() :]):
                continue  # "40k steps": a design count
            if um.group(1) in _SCALE_UNIT_MAP and um.group(0) == um.group(1):  # "41.2k (": a magnitude
                by_start[start] = _Claim(
                    "plain", val * _SCALE_UNIT_MAP[um.group(1)], f"{num}{um.group(1)}", start, m.end() + um.end()
                )
                continue
            by_start[start] = _Claim("plain", val, f"{num} {um.group(1)}", start, m.end() + um.end())
            continue
        ul = _UNITLIKE_AFTER_RE.match(rest) or re.match(r"\s+(days|weeks|months|years|quarters)\b", rest)
        if ul:  # "85 kJ/mol": checked only against values in that unit
            by_start[start] = _Claim("plain", val, f"{num} {ul.group(1)}", start, m.end() + ul.end())
            continue
        claim = _Claim("plain", val, num, start, m.end())
        nxt = re.match(r"\s*([A-Za-z][\w-]*)", rest)
        if not (
            _CONNECTOR_AFTER_RE.match(rest)
            or _COMPARATIVE_AFTER_RE.match(rest)
            or _BELOW_ABOVE_AFTER_RE.match(rest)
            or (nxt and nxt.group(1).lower() in metric_words)
        ):
            claim.hows = ["any"]
        by_start[start] = claim

    claims = [c for c in sorted(by_start.values(), key=lambda c: c.start) if not _within(c.start, names)]
    if any(p.quantities for p in pools):  # scientific notation, read only for stated quantities
        sci = _sci_claims(text)
        spans = [(c.start, c.end) for c in sci]
        claims = sorted([c for c in claims if not _within(c.start, spans)] + sci, key=lambda c: c.start)
    # "683 to 409 MB", "63–87%": a bare first number takes the second's unit (or "%").
    for a, b in itertools.pairwise(claims):
        if a.kind == "plain" and a.unit is None and b.kind == "fold" and re.fullmatch(r"\s*[–—-]\s*", text[a.end : b.start]):
            a.kind, a.raw = "fold", f"{a.raw}x"  # "3–5×"
        if a.kind == "plain" and a.unit is None and _SHARED_UNIT_RE.match(text[a.end : b.start]):
            if b.kind == "plain" and b.unit:
                a.unit, a.raw = b.unit, f"{a.raw} {b.unit}"
                a.hows = [] if a.hows == ["any"] else a.hows
            elif b.kind == "percent":
                a.kind, a.raw = "percent", f"{a.raw}%"
                a.hows = []
    words = {w.lower() for p in pools for w in _TOKEN_RE.findall(p.text)}
    words |= {w.lower().strip(".") for p in pools for n in p.names for w in n.split()}
    stops = (metric_words | {w for n in item_names for w in n.split()}) - _STOPWORDS
    initials: set[str] = set()
    for p in pools:
        seq = re.findall(r"[A-Za-z][\w-]*", p.label_text or p.text)  # what the panel measures
        for i in range(len(seq)):
            for k in (2, 3, 4, 5):
                if i + k <= len(seq):
                    initials.add("".join(w[0] for w in seq[i : i + k]).lower())
    prev: _Claim | None = None
    out: list[_Claim] = []
    for c in claims:
        before, after = text[: c.start], text[c.end :]
        for hedge, rx in (("approx", _HEDGE_BEFORE_RE), ("lower", _LOWER_BOUND_RE), ("upper", _UPPER_BOUND_RE)):
            hm = rx.search(before)
            if hm:
                c.hedge, c.shown = hedge, text[hm.start() : c.end]
                break
        else:
            if prev is not None and prev.hedge and _SPLIT_HEDGE_RE.match(text[prev.end : c.start]):
                c.hedge = prev.hedge  # "near 18 ms and 44 ms"
            elif (
                prev is not None
                and prev.hedge is None
                and prev.kind == c.kind
                and re.fullmatch(r"\s*[–—]\s*|-", text[prev.end : c.start])
            ):
                prev.hedge, c.hedge = "lower", "upper"  # "3–5×", "63–87%": a range bounds the values
        if c.kind == "plain" and (_PER_BEFORE_RE.search(before) or _ATTRIBUTIVE_BEFORE_RE.search(before)):
            c.hows = ["any"]
        elif (
            c.kind == "percent"
            and _ATTRIBUTIVE_BEFORE_RE.search(before)
            and re.match(r"\s+[a-z]+\b", after)
            and not (_COMPARATIVE_AFTER_RE.match(after) or _DOWN_AFTER_RE.match(after) or _UP_AFTER_RE.match(after))
            and not _OF_AFTER_RE.match(after)
        ):
            c.hows = ["any"]  # "the 50% target line": a number naming a thing
        if (
            prev is not None
            and prev.hows == ["any"]
            and c.kind == "plain"
            and c.unit is None
            and re.fullmatch(r"\s*(?:to|through|and|–|—|-)\s*", text[prev.end : c.start])
        ):
            c.hows = ["any"]  # "from epoch 1 to 6": the second index of a range of indices
        if _NEGATED_BEFORE_RE.search(before):
            c.hows = ["any"]  # "31% of failures, not 42%": the number the takeaway rejects
        if re.search(r"\^\s*[+\-\N{MINUS SIGN}]?$", before) or (
            prev is not None and prev.hows == ["any"] and re.search(r"\^", text[max(0, prev.start - 3) : prev.start])
            and re.fullmatch(r"\s*(?:vs\.?|versus|and|or|,)\s*[+\-\N{MINUS SIGN}]?", text[prev.end : c.start])
        ):
            c.hows = ["any"]  # "compute^−0.064 vs −0.050": exponents of a fit
        if (
            _INTERVAL_BEFORE_RE.search(re.sub(r"[+\-\N{MINUS SIGN}]$", "", before))
            or _CONTEXT_CLAUSE_RE.search(_clause_text(text, c))
            or _DATE_BEFORE_RE.search(before)
            or _DATE_AFTER_RE.match(after)
        ):
            c.hows = ["any"]  # an interval bound, an axis or excluded point, a date
        pm = _PLURAL_AFTER_RE.match(after)
        if (
            c.kind == "plain"
            and c.unit is None
            and re.fullmatch(r"\d[\d,]*", c.raw)
            and pm
            and pm.group(1) not in metric_words
            and pm.group(1).rstrip("s") not in metric_words
            and pm.group(1) not in _UNIT_CANON
            and pm.group(1) not in _TIME_NOUNS
        ):
            c.hows = ["any"]  # "3 orders", "20 metrics": a count of things
        if not c.hows:
            bare = re.sub(r"\\?[$€£]$", "", before)  # "rose \\$41.2k"
            signed = bool(re.search(r"(?:^|[\s(])[+\-\N{MINUS SIGN}]$", bare))
            unsigned = bare[:-1] if signed else bare
            after_np = after
            um_after = re.match(r"\s*([^\s\d(),;:.!?]+)(?=\s)", after_np)
            if um_after and um_after.group(1) in known_units:  # "84.6 ms slower than"
                after_np = after_np[um_after.end() :]
            after_np = re.sub(r"^\s*\([^()]*\)", "", after_np)  # "31% (192 req/s) more than"
            if re.search(r"\(\s*[^()]*$", before):
                after_np = re.sub(r"^\s*\)", "", after_np)  # "2.8 ms (2%) faster"
            clause = unsigned[_clause_start(text, c.start) :]
            change = bool(
                _BY_CUE_RE.search(unsigned)
                or (_CHANGE_VERB_RE.search(unsigned) and not _LEVEL_BEFORE_RE.search(unsigned))
                or _COMPARATIVE_AFTER_RE.match(after_np)
                or (signed and c.kind == "percent")  # "+18%", "−4%": a signed percent is a change
                or re.search(r"\b(?:is|are|was|were|now|ends?|ended)\s+(?:up|down)\s+(?:by\s+)?$", unsigned)
                or re.search(r"(?<!make )(?<!makes )(?<!made )\b(?:up|down)\s+$", unsigned)  # "shifts it up 16"
                # "improved as much as treated ones (14% vs 15%)": a percent in a changing clause
                or (
                    c.kind == "percent"
                    and re.search(r"\(\s*[^()]*$", unsigned) is not None
                    and (_DOWN_RE.search(clause) or _UP_RE.search(clause) or re.search(r"\b(?:improv|unchanged|flat)", clause))
                )
            )
            either = False
            if _TO_LEVEL_AFTER_RE.match(after) and c.kind in {"plain", "percent"}:
                # "rose 0.020% to 0.140%" (from-to) or "raises accuracy 8% to 82%" (by-to):
                # after a change verb both readings are possible, so both are tried
                either, change = change, False
            # "by 260 ms (43%)": a parenthetical percent restates the change before it
            restates = (
                re.match(r"\s*(?:[^\s\d()]+\s*)?\)", after) is not None  # "(7,056)", "(192 req/s)": one number restated
                and prev is not None
                and re.fullmatch(r"(?:\s*[^\s\d(),;]+){0,3}\s*,?\s*\(\s*[+\-\N{MINUS SIGN}]?", text[prev.end : c.start]) is not None
                and any(h in prev.hows for h in ("relative", "difference"))
            )
            # "cut use 18% at the Library and 28% at the Lab annex": the second shares the first's reading
            parallel = (
                prev is not None
                and prev.kind == c.kind
                and (("relative" in prev.hows) if c.kind == "percent" else prev.hows == ["difference"])
                and re.fullmatch(r"[^.;:\n\d]{0,40}(?:\s(?:and|while|but)|,)\s*(?:by\s+)?", text[prev.end : c.start]) is not None
            )
            restates = restates or parallel
            of_m = _OF_AFTER_RE.match(after)
            if c.kind == "plain" and (
                _COUNT_BEFORE_RE.search(before) or _COUNT_AFTER_RE.match(after) or _INDEX_BEFORE_RE.search(before)
            ):
                c.hows = ["any"]
            elif c.kind == "fold" or _RATIO_CUE_RE.search(before):
                c.hows = ["ratio"]
            elif c.kind == "points":
                # "75 pts" on a panel measured in points is a level; elsewhere a difference
                in_points = any((p.unit or "").strip().lower() in {"pt", "pts", "point", "points"} for p in pools)
                c.hows = ["difference", "value"] if in_points else ["difference"]
            elif c.kind == "percent" and _OF_EXTREME_RE.match(after):
                c.of_extreme = "hi" if _OF_EXTREME_RE.match(after).group("hi") else "lo"
                c.hows = ["of_extreme"]
            elif either:
                c.hows = ["value", "relative", "difference"] if c.kind == "percent" else ["value", "difference"]
            elif c.kind == "percent":
                if change or restates or _BELOW_ABOVE_AFTER_RE.match(after_np):
                    c.hows = ["relative", "difference"] + (["value"] if signed else [])
                elif of_m:
                    # "85% of baseline" is a ratio to an item; "45% of revenue" a share
                    tail = after[of_m.end() :].lower()
                    c.of_item = any(n and tail.startswith(n) for n in item_names)
                    c.hows = ["share", "value", "relative"] if c.of_item else ["share", "value"]
                else:
                    # A bare percent is a level or a share; a change needs a word that says so.
                    c.hows = ["value", "share"]
            elif change or parallel or restates or _BELOW_ABOVE_AFTER_RE.match(after_np):
                c.hows = ["difference"]
            elif signed or re.search(r"\bcost(?:s|ing)?\s+$", unsigned):
                c.hows = ["value", "difference"]  # "−83 ms", "costs 13": a level or a change
            else:
                c.hows = ["value"]  # a difference needs a word that says so ("by", "more", "below")
        if c.hedge and c.hows == ["value", "difference"]:
            c.hows = ["value"]  # "under 5 ms", "about 40 ms": a level, unless a change is named
        if any(h in c.hows for h in ("relative", "difference")):
            c.direction = _direction(text, c)
            if not c.direction and prev is not None and prev.direction and re.fullmatch(
                r"[^.;:\n\d]{0,40}(?:\s(?:and|while|but)|,)\s*(?:by\s+)?", text[prev.end : c.start]
            ):
                c.direction = prev.direction  # "cut use 18% at the Library and 28% at the Lab annex"
        c.foreign = _foreign_quantity(text, c, words, initials, stops)
        out.append(c)
        prev = c
    return out


def _scale_of(unit: str | None) -> float | None:
    """The magnitude a unit implies: "$k", "k USD", "$ thousands", "millions" -> 1e3/1e6."""
    if not unit:
        return None
    if unit in _SCALE_UNIT_MAP:
        return _SCALE_UNIT_MAP[unit]
    bare = re.sub(r"[$€£]|\b(?:USD|EUR|GBP|dollars?)\b", " ", unit).strip()
    for word in bare.split():
        if word in _SCALE_UNIT_MAP:
            return _SCALE_UNIT_MAP[word]
    return None


def _unit_factors(claim: _Claim, unit: str | None, pool: _Pool) -> list[float]:
    """Factors that put a data value in ``unit`` into the claim's unit."""
    if claim.unit:
        if unit == _STAT_UNIT or unit == "":
            return []
        units = [unit] if unit else [u for u in (pool.unit, *pool.extra_units) if u]
        fs = list(dict.fromkeys(f for u in units if (f := unit_scale_factor(u, claim.unit)) is not None))
        if fs or units:
            return fs
        # a unit the engine does not know ("req/s", "°C") may be an undeclared panel's
        # own; a known one ("10 nM") on a unitless panel is not checked
        return [] if claim.unit in _UNIT_CANON or claim.unit in _SCALE_UNIT_MAP else [1.0]
    factors = [1.0]
    for u in (unit, pool.unit, *pool.extra_units):
        f = _scale_of(u)
        if f is not None and f not in factors:
            factors.append(f)
    if pool.pct_ok and claim.kind == "plain" and 0 < claim.val <= 1:
        factors.append(0.01)
    return factors


#: A candidate: (how it was derived, label naming where it comes from, value, sign).
#: ``sign`` is +1/-1 for a change known to be a rise/fall, else 0.
_Cand = tuple[str, str, float, int]


def _pair_items(pool: _Pool) -> list[tuple[str, float, float, int]]:
    """Every pair as (label, a, b, sign): ``directed`` pairs are signed later minus earlier.
    A pair of equal values (a peak that is also the last point) says nothing."""
    out = [(p[0], p[1], p[2], p[3] if len(p) > 3 else 0) for p in pool.pairs if len(p) < 4 or p[1] != p[2]]
    out.extend((label, later, earlier, _sign(later - earlier)) for label, later, earlier in pool.directed)
    return out


def _derive(pool: _Pool, how: str, claim: _Claim, others: Sequence[float]) -> list[_Cand]:
    """Candidates for ``claim`` read as ``how`` from one panel."""
    out: list[_Cand] = []

    def add(label: str, v: float, sign: int = 0) -> None:
        out.append((how, label, v, sign))

    pct = claim.kind == "percent"
    ratio_unit = (pool.unit or "").strip().lower() in _RATIO_UNITS
    if how == "value":
        for label, v, unit in pool.values:
            a = abs(v)
            if pct:
                if unit == _STAT_UNIT or (unit == "" and "%" not in (pool.x_unit or "")):
                    continue  # a statistic, or a position on an x axis not measured in %
                if pool.pct_ok or (not unit and not pool.unit):
                    add(f"{label} = {_fmt(v)}{'%' if pool.pct_ok else ''}", a)
                if a <= 1 and unit != "":
                    add(f"{label} = {_fmt(v)} ({_fmt(100 * a)}%)", 100 * a)
                continue
            for f in _unit_factors(claim, unit, pool):
                suffix = f" ({_fmt(a * f)} {claim.unit})" if claim.unit and f != 1 else ""
                add(f"{label} = {_fmt(v)}{suffix}", a * f)
            if not claim.unit and a <= 1 and not pool.pct_ok and claim.kind == "plain" and unit not in {_STAT_UNIT, ""}:
                add(f"{label} = {_fmt(v)} ({_fmt(100 * a)} points)", 100 * a)
        if pct or not claim.unit:
            for label, v in pool.pct_values:
                add(f"{label}: {_fmt(v)}%", v)
        xf: float | None = 1.0
        if claim.unit:  # a crossing is a position on the x axis: units must agree
            xf = unit_scale_factor(pool.x_unit, claim.unit) if pool.x_unit else None
        refs = [v for label, v, _ in pool.values if label == "reference"]
        for name, xs, ys in pool.series if xf is not None else ():
            for y in [*others, *refs]:  # a stated level, or the panel's reference line
                for level in {y, y / 100.0}:
                    for i in range(len(ys) - 1):
                        y0, y1 = ys[i] - level, ys[i + 1] - level
                        if y0 == 0 or y0 * y1 < 0:
                            xc = xs[i] + (xs[i + 1] - xs[i]) * (0 if y0 == 0 else y0 / (y0 - y1))
                            add(f"{name} crosses {_fmt(level)} at x = {_fmt(xc)}", abs(xc) * xf)
    elif how == "difference":
        for label, a, b, sign in _pair_items(pool):
            d = abs(a - b)
            frac = abs(a) <= 1 and abs(b) <= 1
            if pct or claim.kind == "points":
                if pool.pct_ok or claim.kind == "points":
                    add(f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(d)} points", d, sign)
                if frac and not pool.pct_ok:
                    add(f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(100 * d)} points", 100 * d, sign)
                continue
            for f in _unit_factors(claim, pool.unit, pool):
                suffix = f" ({_fmt(d * f)} {claim.unit})" if claim.unit and f != 1 else ""
                add(f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(d)}{suffix}", d * f, sign)
            if frac and not pool.pct_ok and not claim.unit:
                add(f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(100 * d)} points", 100 * d, sign)
        if not pct and claim.kind != "points":
            for label, a, b in pool.xpairs:
                fx = (unit_scale_factor(pool.x_unit, claim.unit) if pool.x_unit else None) if claim.unit else 1.0
                if fx is not None:
                    add(f"{label}: shift of {_fmt(abs(a - b))}{' ' + pool.x_unit if pool.x_unit else ''}", abs(a - b) * fx)
        if not pct and claim.kind != "points" and len(pool.series) >= 2:
            # "FEC reaches 80% 230 cycles later": two series crossing a stated level
            xf = (unit_scale_factor(pool.x_unit, claim.unit) if pool.x_unit else None) if claim.unit else 1.0
            for y in others if xf is not None else ():
                for level in {y, y / 100.0}:
                    hits = [(n, xc) for n, xs, ys in pool.series for xc in _first_crossing(xs, ys, level)]
                    for i, (na, xa) in enumerate(hits):
                        for nb, xb in hits[i + 1 :]:
                            add(f"{na} vs {nb} crossing {_fmt(level)}: x {_fmt(xa)} vs {_fmt(xb)}", abs(xa - xb) * xf)
        if not claim.unit and (not pct or pool.pct_ok):  # stated differences carry no unit
            for label, v in pool.diffs:
                add(f"{label}: {_fmt(v)}", v)
        if pool.change_values and (not pct or pool.pct_ok):  # the panel plots the changes themselves
            for label, v, unit in pool.values:
                for f in _unit_factors(claim, unit, pool):
                    add(f"{label} = {_fmt(v)}", abs(v) * f, _sign(v))
    elif how == "ratio":
        if 0 < claim.val < 1:  # "0.6x as long": the same ratios, read the other way up
            inverse = [(lb, 1 / v, sg) for _, lb, v, sg in _derive(pool, "ratio", _as_inverse(claim), others) if v > 0]
            for lb, v, sg in inverse:
                add(lb, v, sg)
            return out
        for label, a, b, sign in _pair_items(pool):
            if a * b > 0:
                r = max(abs(a), abs(b)) / min(abs(a), abs(b))
                add(f"{label}: {_fmt(r)}×", r, sign)
        for item in pool.ratios:  # (label, ratio) or (label, ratio, sign against 1)
            add(f"{item[0]}: {_fmt(item[1])}×", item[1], item[2] if len(item) > 2 else 0)
        if ratio_unit:  # a fold-change panel: each value is the item's own ratio
            for label, v, _ in pool.values:
                if v > 0:
                    add(f"{label} = {_fmt(v)}×", v, 2 * _sign(v - 1))
                    add(f"{label} = {_fmt(v)}× ({_fmt(1 / v)}× lower)", 1 / v, 2 * _sign(v - 1))
    elif how == "relative":
        for label, a, b, sign in [(p[0], p[1], p[2], p[3] if len(p) > 3 else 0) for p in pool.pairs if len(p) < 4 or p[1] != p[2]]:
            # "cuts 30%" is relative to the larger value, "rises 30%" to the smaller
            bases: tuple[tuple[float, float], ...] = ((b, a), (a, b))
            if claim.direction and not claim.of_item and abs(a) != abs(b):
                big, small = (a, b) if abs(a) > abs(b) else (b, a)
                bases = ((big, small),) if claim.direction < 0 else ((small, big),)
            for base, other in bases:
                if base != 0:
                    if not claim.of_item:  # "62% of visitors" is a ratio, not a change
                        add(f"{label}: {_fmt(100 * abs(a - b) / abs(base))}% change", 100 * abs(a - b) / abs(base), sign)
                    if claim.of_item:  # "85% of baseline"
                        add(f"{label}: {_fmt(100 * abs(other) / abs(base))}%", 100 * abs(other) / abs(base))
        for label, later, earlier in pool.directed:
            if earlier != 0:
                change = 100 * abs(later - earlier) / abs(earlier)
                sign = _sign(later - earlier)
                word = "rise" if sign > 0 else "fall"
                if not claim.of_item:
                    add(f"{label}: {_fmt(earlier)} → {_fmt(later)}, a {_fmt(change)}% {word}", change, sign)
                if claim.of_item:
                    add(f"{label}: {_fmt(100 * abs(later) / abs(earlier))}%", 100 * abs(later) / abs(earlier))
        for item in pool.changes:
            add(item[0] if len(item) > 2 else f"{item[0]}: {_fmt(item[1])}% change", item[1], item[2] if len(item) > 2 else 0)
    elif how == "share":
        for label, v in pool.shares:
            add(f"{label} = {_fmt(v)}%", v)
        for label, v in pool.pct_values:
            add(f"{label}: {_fmt(v)}%", v)
        for name, nums in pool.samples:
            n = len(nums)
            for t in others:
                above = sum(v > t for v in nums)
                below = sum(v < t for v in nums)
                add(f"{name}: {_fmt(100 * above / n)}% above {_fmt(t)}", 100 * above / n)
                add(f"{name}: {_fmt(100 * below / n)}% below {_fmt(t)}", 100 * below / n)
    elif how == "of_extreme":
        for items in pool.measures:
            pos = [(n, v) for n, v in items if v > 0]
            if len(pos) < 2:
                continue
            ref_n, ref_v = (max if claim.of_extreme == "hi" else min)(pos, key=lambda nv: nv[1])
            for n, v in pos:
                p = 100.0 * v / ref_v
                add(f"{n} = {_fmt(v)}, {_fmt(p)}% of {ref_n} ({_fmt(ref_v)})", p)
    elif how == "count":
        for label, v in pool.counts:
            add(f"{label}: {_fmt(v)}", v)
        for name in pool.names:
            for n in re.findall(r"\d+(?:\.\d+)?", name):
                add(f"{name!r}", float(n))
    return out


def _first_crossing(xs: Sequence[float], ys: Sequence[float], level: float) -> list[float]:
    for i in range(len(ys) - 1):
        y0, y1 = ys[i] - level, ys[i + 1] - level
        if y0 == 0 or y0 * y1 < 0:
            return [xs[i] + (xs[i + 1] - xs[i]) * (0 if y0 == 0 else y0 / (y0 - y1))]
    return []


def _as_inverse(claim: _Claim) -> _Claim:
    twin = _Claim(claim.kind, 1 / claim.val, claim.raw, claim.start, claim.end)
    twin.hows, twin.of_item = claim.hows, claim.of_item
    return twin


def _cross_panel_pool(pools: Sequence[_Pool]) -> _Pool | None:
    """Ratios and differences between panels (an IC50 in one panel vs a toxic dose in another)."""
    if len(pools) < 2:
        return None
    cross = _Pool(None, False)
    heads: list[list[tuple[str, float, str | None]]] = []
    for pool in pools:
        vals = [(lb, v, u) for lb, v, u in pool.values if v != 0]
        if not vals:
            heads.append([])
            continue
        lo = min(vals, key=lambda t: t[1])
        hi = max(vals, key=lambda t: t[1])
        stated = [t for t in vals if t[0].startswith('"')][:12]
        heads.append(list(dict.fromkeys([lo, hi, *stated])))
    for i, a_vals in enumerate(heads):
        for b_vals in heads[i + 1 :]:
            for la, va, ua in a_vals:
                for lb, vb, ub in b_vals:
                    if not ua or not ub:
                        continue  # two unitless panels may measure unrelated things
                    f = 1.0 if ua == ub else unit_scale_factor(ub, ua)
                    if f is not None:
                        cross.pairs.append((f"{la} vs {lb}", va, vb * f))
    return cross if cross.pairs else None


#: Summary statistics a takeaway may name; a number about one is not matched by another.
_STAT_FAMILIES: dict[str, re.Pattern[str]] = {
    "median": re.compile(r"\b(?:medians?|p50)\b", re.IGNORECASE),
    "mean": re.compile(r"\b(?:mean|average|avg)\b", re.IGNORECASE),
    "max": re.compile(r"\b(?:peak|peaks|max|maximum|highest)\b", re.IGNORECASE),
    "min": re.compile(r"\b(?:low|min|minimum|lowest|bottoms?)\b", re.IGNORECASE),
}
_LOSS_WORDS_RE = re.compile(
    r"\b(?:los[est]|losing|lost|drops?|dropped|leaks?|churn\w*|abandon\w*|exits?|falls?|fell|bounce\w*|missing)\b",
    re.IGNORECASE,
)
#: Where in time a value sits; a hedged level is held to the position its words name.
_POSITION_FAMILIES: dict[str, re.Pattern[str]] = {
    "end": re.compile(r"\b(?:ends?|ended|final|last|after)\b", re.IGNORECASE),
    "start": re.compile(r"\b(?:starts?|started|initial|first|before)\b", re.IGNORECASE),
}
#: Where a clause ends, for binding a number to the items named beside it.
_CLAUSE_BREAK_RE = re.compile(r"[;:\n]|,\s|\s(?:and|but|while|whereas)\s|\s[—–]\s", re.IGNORECASE)


def _name_rx(name: str) -> re.Pattern[str]:
    """Matches an item name as a word; a one-word name also as a prefix ("val" in "Validation")."""
    flags = re.IGNORECASE if len(name) >= 3 else 0
    tail = r"[a-z]*(?![\w-])" if len(name) >= 3 and name.isalpha() else r"(?![\w-])"
    return re.compile(rf"(?<![\w-]){re.escape(name)}{tail}", flags)


def _clause_names(
    claim: _Claim, text: str, name_rxs: Sequence[re.Pattern[str]], claims: Sequence[_Claim]
) -> tuple[set[str], set[str]]:
    """Items named in the claim's clause: those nearer this number than any other number
    in it, and all of them. "and" between two item names lists them; it does not end a
    clause ("Compile and tests take 68%")."""

    def joins(m: re.Match[str]) -> bool:
        if m.group(0).strip().lower() != "and":
            return False
        left, right = text[: m.start()], text[m.end() :]
        return any(rx.search(left[-40:]) and rx.search(left[-40:]).end() == len(left[-40:]) for rx in name_rxs) and any(
            (hit := rx.match(right)) is not None and hit.start() == 0 for rx in name_rxs
        )

    breaks = [m for m in _CLAUSE_BREAK_RE.finditer(text) if not joins(m)]
    lo = max([0, *(m.end() for m in breaks if m.end() <= claim.start)])
    ends = [m.start() for m in breaks if m.start() >= claim.end]
    hi = min(ends) if ends else len(text)
    clause_full = text[lo:hi]
    for other in claims:
        if lo <= other.end <= claim.start:
            lo = max(lo, (other.end + claim.start) // 2)
        elif claim.end <= other.start < hi:
            hi = min(hi, (claim.end + other.start) // 2)
    clause = text[lo:hi]
    named = {rx.pattern for rx in name_rxs if rx.search(clause)}
    named_full = {rx.pattern for rx in name_rxs if rx.search(clause_full)}
    return named, named_full


def _bound_names(
    claim: _Claim, text: str, name_rxs: Sequence[re.Pattern[str]], claims: Sequence[_Claim], complete: bool = True
) -> set[str]:
    """The items a number is about: those its clause names (a level needs exactly one, a
    pair exactly two); with several numbers and several items in the clause, those nearest
    the number; failing that, the figure's only item."""
    if re.search(r"\b(?:vs\.?|versus|against|compared\s+(?:with|to))\s*[+\-\N{MINUS SIGN}]?\s*$", text[: claim.start]):
        return set()  # "(1.28 vs 1.01)": the second number is someone else's
    _named, named_full = _clause_names(claim, text, name_rxs, claims)
    lo = _clause_start(text, claim.start)
    clause = _clause_text(text, claim)
    numbers_here = [c for c in claims if lo <= c.start < lo + len(clause) and c.hows != ["any"]]
    if len(numbers_here) > 1 and len(named_full) > 1:
        return set()  # "Placebo improved as much as treated (14% vs 15%)": which is whose is a guess
    if named_full:
        return named_full  # "Dense falls from 2.0 to 0.75": both numbers are about dense
    if len(name_rxs) == 1 and complete:
        return {name_rxs[0].pattern}  # one item in the figure: nothing else it could be about
    return set()


#: Stands for "the figure's one measure" when a figure has no items at all.
_MEASURE = "(the measure)"


def _measure_named(text: str, claim: _Claim, pools: Sequence[_Pool]) -> bool:
    """A figure with no items (one histogram, one heatmap, one scatter): its only subject
    is its measure, so a level is bound when the clause names that measure."""
    words = {w for p in pools for w in re.findall(r"[a-z][a-z-]{2,}", p.measure_text.lower())} - _STOPWORDS
    clause = _clause_text(text, claim).lower()
    return any(re.search(rf"\b{re.escape(w)}\b", clause) for w in words)


def _is_bound(
    how: str, label: str, named: set[str], name_rxs: Sequence[re.Pattern[str]], base: set[str], sign: int = 0
) -> bool:
    """True when candidate ``label`` is the exact quantity the claim's named items fix.

    A level is bound to one named item and the candidate names only it. A difference,
    ratio or change is bound to two named items and the candidate names exactly those,
    or to one named item and the candidate names only it (its own before/after, its own
    series) or it and the baseline or reference the panel defines. A share is bound to
    the parts the clause names. A fact's text is never an exact quantity.
    """
    if not named or label.startswith('"'):
        return False
    in_label = {rx.pattern for rx in name_rxs if rx.search(label)}
    if named == {_MEASURE}:
        if not name_rxs:
            return how == "value" and not in_label
        # items exist but none is named: only the measure's extreme is fixed ("peak cell")
        return how == "value" and not in_label and bool(re.search(
            r"\b(?:max|maximum|highest|peak|min|minimum|lowest)\b", label, re.IGNORECASE))
    if not named <= in_label:
        return False
    extra = in_label - named
    if how in {"value", "of_extreme"}:
        if how == "value" and len(named) == 2 and not extra and " × " in label:
            return True  # a matrix cell: its row and its column
        return len(named) == 1 and (not extra or how == "of_extreme")
    if how in {"difference", "ratio", "relative"}:
        if len(named) == 2:
            return not extra
        # one named item: against the panel's baseline, or its own change over time
        if len(named) != 1:
            return False
        if extra:
            return extra <= base  # against the panel's baseline item
        # its own change (sign ±1, when the clause says it changed) or its ratio to the
        # reference the panel defines (sign ±2: an odds ratio against 1, a fold change)
        return sign != 0
    if how == "share":
        return not extra
    return False


def _bind(
    claim: _Claim,
    text: str,
    name_rxs: Sequence[re.Pattern[str]],
    claims: Sequence[_Claim],
    metric_words: set[str],
    *,
    strict: bool = True,
) -> Any:
    """A filter keeping candidates consistent with the items named beside the claim.

    "large improves on small by 9 points" may not be matched by large vs baseline: a
    candidate that names items must name one the clause names, and a difference, ratio
    or change must name two when the clause names two. Where each item has its own
    baseline (``change``: before to after; ``forest``: against the reference), a change
    claim naming one item is not matched by a pair with another item, and a share of
    several parts needs the takeaway to name them all. A takeaway that names a summary
    statistic ("median") is not matched by a computed candidate of another ("mean"),
    unless the word is part of what the panel measures ("peak memory" on "Peak RSS").
    Candidates naming no item ("top 3 together") always pass, as do all when the clause
    names none. With several numbers in a clause, each gets the names nearer to it than
    to the others.
    """
    named, named_full = _clause_names(claim, text, name_rxs, claims)
    in_text = {rx.pattern for rx in name_rxs if rx.search(text)}
    stats = {
        fam
        for fam, rx in _STAT_FAMILIES.items()
        if any(not set(re.findall(r"[a-z]+", m.group(0).lower())) <= metric_words for m in rx.finditer(text))
    }

    hedged = claim.hedge is not None and strict
    signed = bool(re.search(r"(?:^|[\s(])[+\-\N{MINUS SIGN}]$", text[: claim.start]))
    subject = text[_clause_start(text, claim.start) : claim.start].lower()
    clause_positions = {fam for fam, rx in _POSITION_FAMILIES.items() if rx.search(subject)}

    def keep(how: str, label: str, pool: _Pool) -> bool:
        if signed and how == "value" and re.match(r"x ?=|.*\bposition \(x\)", label):
            return False  # "+6 months": a change, not a tick on the x axis
        if clause_positions and how == "value" and re.search(r" at [^ ]+(?: = .*)?$", label):
            return False  # "ends at 82.8": the last point, not any point
        if how == "value" and not label.startswith('"'):
            positions = {fam for fam, rx in _POSITION_FAMILIES.items() if rx.search(label.split(" = ")[0])}
            said = {fam for fam, rx in _POSITION_FAMILIES.items() if rx.search(text)}
            if positions and (positions.isdisjoint(said) if said else claim.hedge is not None):
                return False  # "bravo ends at": not its before; "takes about 40 s": not an end time
        if pool.axis_words:  # "Throughput scales 7x": not the x axis' 16x
            on ="x" if re.match(r"x\b|.* x$", label) else ("y" if re.match(r"y\b|.* y$", label) else "")
            other = {"x": "y", "y": "x"}.get(on)
            if other and any(w in subject for w in pool.axis_words[other]) and not any(w in subject for w in pool.axis_words[on]):
                return False
        if stats and not label.startswith('"'):
            in_stat = {fam for fam, rx in _STAT_FAMILIES.items() if rx.search(label)}
            if in_stat and not in_stat & stats:
                return False  # "median 12 ms" is not matched by the mean
        if not named:
            return True
        in_label = {rx.pattern for rx in name_rxs if rx.search(label)}
        if hedged:
            # A hedge widens the tolerance, so it must say what it is about: a candidate
            # has to name every item the clause names, and nothing else for a level. A
            # number with its own unit ("near 10 nM") is pinned by the unit instead.
            if not in_label and how == "value" and claim.unit:
                return True
            if not in_label or not (named <= in_label or (how == "value" and in_label <= named_full and len(named) > 2)):
                return False
            if how in {"value", "share"} and not in_label <= named_full:
                return False
            if how == "share" and "loss" in label.lower() and not _LOSS_WORDS_RE.search(text):
                return False
            positions = {fam for fam, rx in _POSITION_FAMILIES.items() if rx.search(label)} if how == "value" else set()
            if positions and not positions & {fam for fam, rx in _POSITION_FAMILIES.items() if rx.search(text)}:
                return False  # "takes about 40 s" is not a span's end time
            return not (pool.own_baseline and how in {"difference", "ratio", "relative"} and len(named) == 1 and len(in_label) >= 2)
        if not in_label:
            # "A is 3x B": a candidate that names neither item is about something else
            return not (how in {"difference", "ratio", "relative"} and len(named) >= 2)
        if how == "share" and "loss" in label.lower() and not _LOSS_WORDS_RE.search(text):
            return False  # "24% of visitors pay" is not the 76% lost
        if how == "value" and len(in_label) == 1 and in_label <= named_full:
            return True  # an item's own level, named anywhere in the clause
        pair_how = how in {"difference", "ratio", "relative"}
        if pool.own_baseline and pair_how and len(named) == 1 and len(in_label) >= 2:
            return False
        if how == "share" and len(in_label) >= 2 and not in_label <= in_text:
            return False  # "compute + network together" needs both named
        need = min(len(named), 2, len(in_label)) if pair_how else 1
        return len(in_label & named) >= need

    return keep


def _matches(claim: _Claim, candidate: float) -> bool:
    """The claim states ``candidate`` (:func:`claim_close`), loosened for a hedged number
    and one-sided for a bound: "under 3 ms" is not met by 3.1 ms."""
    c = abs(candidate)
    # one-sided, with 1% for rounding at the bound ("up to 8 points" holds 8.07)
    if claim.hedge == "lower":
        return math.isfinite(c) and c >= claim.val * 0.99
    if claim.hedge == "upper":
        return math.isfinite(c) and c <= claim.val * 1.01
    if claim_close(claim.val, claim.raw, candidate):
        return True
    if claim.hedge == "approx":
        return c > 0 and abs(c - claim.val) <= HEDGED_TOLERANCE * c
    return False


def _closest(claim: _Claim, cands: Sequence[_Cand], text: str) -> _Cand:
    """The candidate nearest the claim, preferring one that names what the takeaway names.
    For a bound, the candidate nearest the bound on the side it requires."""
    words = set(re.findall(r"[a-z][a-z0-9-]{1,}", text.lower()))

    def named(label: str) -> int:
        return sum(1 for w in set(re.findall(r"[a-z][a-z0-9-]{1,}", label.lower())) if w in words)

    pool = [c for c in cands if math.isfinite(c[2]) and c[2] > 0] or list(cands)
    # Computed candidates name one quantity; a fact's text names many, so it is a fallback.
    pool = [c for c in pool if not c[1].startswith('"')] or pool
    best = max(named(c[1]) for c in pool)
    pool = [c for c in pool if named(c[1]) == best]
    stats = [rx for rx in _STAT_FAMILIES.values() if rx.search(text)]
    pool = [c for c in pool if any(rx.search(c[1]) for rx in stats)] or pool  # "median 95 ms": the median
    if claim.hedge == "lower":
        return max(pool, key=lambda c: abs(c[2]))
    if claim.hedge == "upper":
        return min(pool, key=lambda c: abs(c[2]))
    if claim.val > 0:
        return min(pool, key=lambda c: abs(math.log(c[2] / claim.val)) if c[2] > 0 else math.inf)
    return min(pool, key=lambda c: abs(c[2]))


class _Verdict:
    """What the data says about one claimed number."""

    __slots__ = ("claim", "closest", "match", "opposite", "reason", "status")

    def __init__(self, claim: _Claim) -> None:
        self.claim = claim
        #: "matched", "contradicted" or "unverified"
        self.status = "unverified"
        self.match: _Cand | None = None
        self.closest: _Cand | None = None
        #: a candidate of the claimed size whose change runs the other way
        self.opposite: _Cand | None = None
        self.reason = ""


def _missing_statistic(text: str, claim: _Claim, cands: Sequence[_Cand], metric_words: set[str] = frozenset()) -> str:
    """A statistic the claim's clause names ("its median") that the data computes others
    of (mean, max) but not this one: the number cannot be checked."""
    clause = _clause_text(text, claim)
    named = [
        fam
        for fam, rx in _STAT_FAMILIES.items()
        if any(not set(re.findall(r"[a-z]+", m.group(0).lower())) <= metric_words for m in rx.finditer(clause))
    ]
    if not named:
        return ""
    # a series named "control (median 424 ms)" does not make its values medians
    have = {fam for fam, rx in _STAT_FAMILIES.items() for c in cands if rx.search(re.sub(r"\([^()]*\d[^()]*\)", "", c[1]))}
    if not have:
        return ""
    missing = next((fam for fam in named if fam not in have), "")
    sentence = re.split(r"[.;](?:\s|$)", text[: claim.start])[-1] + clause
    pooled_words = re.search(r"\b(?:all|overall|pooled|combined)\b", sentence, re.IGNORECASE)
    if not missing and pooled_words and not any(
        re.search(r"\b(?:pooled|overall|all groups)\b", c[1], re.IGNORECASE) for c in cands
    ):
        missing = f"pooled {named[0]}"  # "all 60 average 64.6" with only per-group means
    return missing


def _segment(text: str, claim: _Claim, claims: Sequence[_Claim]) -> str:
    """The words that belong to this number: its clause, cut halfway to the numbers
    beside it ("a peak of 84.7% at 241 °C": "peak" is 84.7's word, not 241's)."""
    lo = _clause_start(text, claim.start)
    hi = lo + len(_clause_text(text, claim))
    for other in claims:
        if other is claim:
            continue
        if lo <= other.end <= claim.start:
            lo = max(lo, (other.end + claim.start) // 2)
        elif claim.end <= other.start < hi:
            hi = min(hi, (claim.end + other.start) // 2)
    return text[lo:hi]


def _narrow(
    bound: list[_Cand], claim: _Claim, text: str, pools: Sequence[_Pool], claims: Sequence[_Claim]
) -> list[_Cand]:
    """Keep the bound candidates the number's own words select: the statistic it names
    ("median"), the quantity ("slope", "R²"), the position ("ends at", "from ... to") or
    none when it names none ("takes 40 s" is not a start or end time), the x position
    ("in 2024"), and the axis its measure is on. A quantity named that no bound candidate
    is ("slope of 327" where only r and R² are computed) leaves nothing bound."""
    seg = _segment(text, claim, claims)
    low = seg.lower()

    def head(cd: _Cand) -> str:
        return re.split(r":| = ", cd[1], maxsplit=1)[0]

    fams = [rx for rx in _STAT_FAMILIES.values() if rx.search(seg)]
    if fams:
        bound = [cd for cd in bound if any(rx.search(head(cd)) for rx in fams)] or bound
    # an interval bound is a value of the item only when the number is about an interval
    if not re.search(r"\b(?:CI|interval|range|bounds?|error|±|band)\b", seg, re.IGNORECASE):
        bound = [cd for cd in bound if not re.search(r"\b(?:interval bound|error|band)\b", head(cd))]
    item_words = {w.lower() for p in pools for n in p.items for w in re.findall(r"[\w²]+", n)}

    def quantity_words(cd: _Cand) -> set[str]:
        words = {w.lower() for w in re.findall(r"[^\W\d_][\w²]*|R²", head(cd))}
        return words - item_words - _STOPWORDS - {"at", "vs"}

    near = {w.lower() for w in re.findall(r"[^\W\d_][\w²-]*", text[max(0, claim.start - 40) : claim.start])[-4:]}
    after = {w.lower() for w in re.findall(r"[^\W\d_][\w²-]*", text[claim.end : claim.end + 30])[:3]}
    # "a +2.3 pp pooled lift", "54 ms net": a total over items, not one item's or one pair's
    pooled = {"pooled", "overall", "combined", "aggregate", "net", "total", "sum", "together"}
    known_q = set(_QUANTITY_WORDS) | pooled | {w for cd in bound for w in quantity_words(cd)}
    asked = ((near & known_q) | (after & pooled)) - item_words - {"peak", "low", "first", "last", "start", "end"}
    if asked:
        bound = [cd for cd in bound if quantity_words(cd) & asked]  # may leave nothing bound
    before = text[: claim.start]
    # a position word describes the number it precedes ("ends at 0.80", "after the change,
    # ... 345 ms"), not one it follows ("310 ms ... before recovering")
    pos_text = seg[: max(0, seg.find(claim.raw.split()[0]))].lower() if claim.raw.split()[0] in seg else low
    if re.search(r"\bto\s+(?:about\s+)?$", before) and _CHANGE_VERB_ANY.search(_clause_text(text, claim)):
        pos_text += " end"  # "rises from 60% to 72%": the second is where it ends
    elif re.search(r"\bfrom\s+(?:about\s+)?$", before):
        pos_text += " start"
    # "in 2024", "in June": the point at that x position (not the number itself: "at 128")
    at_x = []
    for cd in bound:
        m = re.search(r" at (\S+)$", head(cd))
        if m and len(m.group(1)) >= 2:
            tok = re.escape(m.group(1)[:3])
            if re.search(rf"\b(?:at|in|on|by|for|during)\s+(?:\w+\s+)?{tok}", _clause_text(text, claim), re.IGNORECASE):
                at_x.append(cd)
    if at_x and not any(rx.search(pos_text) for rx in _POSITION_FAMILIES.values()):
        bound = at_x
    said = [rx for rx in _POSITION_FAMILIES.values() if rx.search(pos_text)]
    if said:
        bound = [cd for cd in bound if any(rx.search(head(cd)) for rx in said)] or bound
    elif "value" in claim.hows:
        bound = [cd for cd in bound if not any(rx.search(head(cd)) for rx in _POSITION_FAMILIES.values())] or bound
    whole = _clause_text(text, claim).lower()
    for p in pools:
        if p.axis_words:
            on_y = any(w in whole for w in p.axis_words.get("y", []))
            on_x = any(w in whole for w in p.axis_words.get("x", []))
            if on_y != on_x:
                drop = "x" if on_y else "y"
                bound = [cd for cd in bound if not re.search(rf"(?:^|\s){drop}(?:\s|$)", head(cd))] or bound
    return bound


def _pinned(bound: Sequence[_Cand]) -> bool:
    """True when the bound candidates are one quantity: a single label, or a single value
    (a fraction and its x100 count once). "Sparse ends at 0.80" on a series with a last
    point is pinned; "Cu-Zn reaches 327" on a group with a dozen statistics is not."""
    bases = {re.split(r":| = ", cd[1], maxsplit=1)[0].strip() for cd in bound}
    if len(bases) <= 1:
        return True
    vals = {float(f"{abs(cd[2]):.6g}") for cd in bound}
    # a fraction and its x100, or a ratio and its reciprocal, are one quantity
    vals = {
        v
        for v in vals
        if not any(
            w != v and (math.isclose(v, 100 * w, rel_tol=1e-6) or (w < v and math.isclose(v * w, 1e4, rel_tol=1e-4))
                        or (w < v and math.isclose(v * w, 1.0, rel_tol=1e-4)))
            for w in vals
        )
    }
    return len(vals) <= 1


def _derived_from_matched(v: _Verdict, verdicts: Sequence[_Verdict]) -> str:
    """A number that follows from two numbers the data confirms (one as a share of the
    other, their ratio or difference) is as good as they are."""
    c = v.claim
    sure = [o.claim for o in verdicts if o is not v and o.status == "matched"]
    for a in sure:
        for b in sure:
            if a is b or b.val == 0:
                continue
            forms = {"percent": [(100 * a.val / b.val, "share"), (100 * abs(a.val - b.val) / abs(b.val), "change")],
                     "fold": [(a.val / b.val, "ratio")]}.get(c.kind, [(abs(a.val - b.val), "difference")])
            for x, what in forms:
                if claim_close(c.val, c.raw, x):
                    return f"the {what} of {a.raw!r} and {b.raw!r}, which the data confirms"
    return ""


def _derived_from_unverified(v: _Verdict, verdicts: Sequence[_Verdict], text: str) -> bool:
    """A contradicted number that follows from other numbers in the takeaway, one of
    which the figure cannot confirm ("0.02%" from "10 per 50,000"; "49% of its 989
    TFLOP/s roof"), is unverified: it is as good as the number it comes from."""
    c = v.claim
    others = [o for o in verdicts if o is not v]
    if not any(o.status == "unverified" for o in others):
        return False
    of = re.match(r"\s*of\s+(?:the\s+|its\s+|their\s+|a\s+)?", text[c.end :])
    if of and any(o.status == "unverified" and o.claim.start == c.end + of.end() for o in others):
        return True  # a percentage of a number the figure does not hold
    for i, oa in enumerate(others):
        for j, ob in enumerate(others):
            a, b = oa.claim.val, ob.claim.val
            if i == j or b == 0 or "unverified" not in (oa.status, ob.status):
                continue
            forms = {
                "percent": (100 * a / b, 100 * abs(a - b) / abs(b)),
                "fold": (a / b,),
            }.get(c.kind, (abs(a - b), a * b, a / b))
            if any(claim_close(c.val, c.raw, x) for x in forms):
                return True
    return False


# --------------------------------------------------------------------------- #
# Stated quantities (extension kinds): a number the takeaway names is checked
# against the quantity it names
# --------------------------------------------------------------------------- #

#: Prefix of a verdict reached through a stated quantity (kept out of the derived-number pass).
_QTY_REASON = "stated quantity"
_QTY_HOWS = frozenset({"value", "relative", "difference", "ratio"})
_SUB_SUP_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁻₋⁺₊", "01234567890123456789--++")


class _Quantity:
    """One checkable quantity a panel states (``Panel.quantities``)."""

    __slots__ = ("how", "item", "name", "provenance", "unit", "value", "words")

    def __init__(self, name: str, value: float, unit: str, item: str | None, words: tuple[str, ...],
                 provenance: str, how: str) -> None:  # fmt: skip
        self.name, self.value, self.unit, self.item = name, value, unit, item
        self.words, self.provenance, self.how = words, provenance, how

    def label(self) -> str:
        head = self.name + (f" of {self.item}" if self.item else "")
        unit = "" if not self.unit else (self.unit if self.unit in {"%", "°"} else f" {self.unit}")
        return f"{head} = {_fmt_quantity(self.value)}{unit}"


def _fmt_quantity(v: float) -> str:
    """Enough digits that a value never prints as a rounder number ("0.9997", not "1")."""
    if v == round(v) and abs(v) < 1e7:
        return f"{v:.0f}"
    for digits in (3, 4, 5, 6):
        text = f"{v:.{digits}g}"
        if v == round(v) or float(text) != round(v):
            return text
    return f"{v:.6g}"


def _panel_quantities(panel: Any) -> list[_Quantity]:
    """``Panel.quantities`` as :class:`_Quantity`; malformed entries are skipped."""
    out: list[_Quantity] = []
    for q in _pget(panel, "quantities") or ():
        if not isinstance(q, Mapping):
            continue
        name, value = q.get("name"), q.get("value")
        if not isinstance(name, str) or not name.strip() or not _is_finite_number(value):
            continue
        aliases = q.get("aliases") or ()
        if isinstance(aliases, str):
            aliases = (aliases,)
        words = tuple(dict.fromkeys(w.strip() for w in (name, *aliases) if isinstance(w, str) and w.strip()))
        unit = q.get("unit") or ""
        item = q.get("item")
        how = q.get("how") if q.get("how") in _QTY_HOWS else "value"
        prov = "supplied" if q.get("provenance") == "supplied" else "computed"
        out.append(_Quantity(name.strip(), float(value), str(unit).strip(),
                             str(item).strip() if isinstance(item, str) and item.strip() else None,
                             words, prov, how))  # fmt: skip
    return out


def _qnorm(text: str) -> tuple[str, list[int]]:
    """``text`` lowercased with markup and script forms flattened ("R_{wp}" -> "rwp",
    "E½" -> "e1/2", "R²" -> "r2"), and the index in ``text`` of each output character."""
    out: list[str] = []
    where: list[int] = []
    for i, ch in enumerate(text):
        if ch in "_{}$\\^":
            continue
        rep = "1/2" if ch == "\N{VULGAR FRACTION ONE HALF}" else ch.translate(_SUB_SUP_DIGITS)
        rep = re.sub("[\N{MINUS SIGN}\N{EN DASH}\N{EM DASH}]", "-", rep).lower()
        for c in rep:
            out.append(c)
            where.append(i)
    return "".join(out).replace("mathregular", " " * len("mathregular")), where


def _quantity_mentions(text: str, quantities: Sequence[_Quantity]) -> list[tuple[int, int, _Quantity]]:
    """Where ``text`` names each quantity: (start, end, quantity), by any of its words.
    A one-letter word ("a", "n") counts only when an "=" follows it."""
    norm, where = _qnorm(text)
    out: list[tuple[int, int, _Quantity]] = []
    for q in quantities:
        for word in q.words:
            w, _ = _qnorm(word)
            w = w.strip()
            if not w:
                continue
            tail = r"(?=\s*[=:])" if len(w) == 1 else ""
            plural = "(?:e?s)?" if len(w) > 3 and w[-1].isalpha() else ""  # "distances", "losses"
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(w)}{plural}(?![a-z0-9]){tail}", norm):
                out.append((where[m.start()], where[m.end() - 1] + 1, q))
    # a word inside a longer name is that name ("uptake" in "uptake ratio")
    return [
        (a, b, q) for a, b, q in out if not any(a2 <= a and b <= b2 and (b2 - a2) > (b - a) for a2, b2, _ in out)
    ]


_UNIT_PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3, "c": 1e-2, "k": 1e3, "M": 1e6, "G": 1e9}
_UNIT_BASE = {"eV": ("eV", 1.0), "V": ("V", 1.0), "A": ("A", 1.0), "Ω": ("Ω", 1.0), "ohm": ("Ω", 1.0),
              "S": ("S", 1.0), "g": ("g", 1.0), "Hz": ("Hz", 1.0), "s": ("s", 1.0), "Pa": ("Pa", 1.0),
              "J": ("J", 1.0), "W": ("W", 1.0), "m": ("m", 1.0), "Å": ("m", 1e-10), "L": ("L", 1.0),
              "K": ("K", 1.0), "°C": ("°C", 1.0), "°": ("°", 1.0), "mol": ("mol", 1.0),
              "at%": ("at%", 1.0), "at.%": ("at%", 1.0), "wt%": ("wt%", 1.0), "wt.%": ("wt%", 1.0),
              "mol%": ("mol%", 1.0), "ppm": ("ppm", 1.0)}  # fmt: skip
#: Composition units: what follows them names a component ("at% B"), not a unit factor.
_COMPOSITION_BASES = frozenset({"at%", "wt%", "mol%"})
_UNIT_REF_RE = re.compile(r"\s*\(?\s*vs\.?\s.*$|\s*\(STP\)", re.IGNORECASE)


def _unit_head(token: str) -> tuple[str, float] | None:
    """(base, scale) of one unit token: "meV" -> ("eV", 1e-3), "nm" -> ("m", 1e-9)."""
    if token in _UNIT_BASE:
        return _UNIT_BASE[token]
    if len(token) > 1 and token[0] in _UNIT_PREFIX and token[1:] in _UNIT_BASE:
        base, scale = _UNIT_BASE[token[1:]]
        return base, scale * _UNIT_PREFIX[token[0]]
    return None


#: A unit written in words after "per" (or "/"), as the factor it stands for: "95 mV per
#: decade" reads as "mV dec⁻¹". Keys are lowercase, singular.
_PER_WORDS = {"decade": "dec", "dec": "dec", "atom": "atom", "gram": "g", "g": "g", "second": "s", "s": "s",
              "cycle": "cycle", "formula unit": "f.u.", "f.u.": "f.u.", "fu": "f.u."}  # fmt: skip
_PER_RE = re.compile(
    r"\s+(?:(?:more|less|higher|lower)\s+|of\s+[a-z]+\s+)?per\s+"
    r"(?P<w>formula[\s-]units?|f\.u\.|decades?|dec|atoms?|grams?|g|seconds?|s|cycles?|fu)(?![\w.])",
    re.IGNORECASE,
)


def _per_word(word: str) -> str:
    """The unit symbol for a word after "per": "decades" -> "dec", "formula unit" -> "f.u."."""
    w = re.sub(r"[\s-]+", " ", word.lower())
    return _PER_WORDS.get(w) or _PER_WORDS.get(w.removesuffix("s"), w)


def _per_suffix(rest: str) -> tuple[str, int]:
    """For the text right after a claim's unit: " dec⁻¹" and the characters it spans when it
    starts with "per <unit word>" ("per decade", "of surface per gram"), else ("", 0)."""
    m = _PER_RE.match(rest)
    return (f" {_per_word(m.group('w'))}\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ONE}", m.end()) if m else ("", 0)


def _unit_parts(unit: str) -> tuple[str, float, str] | None:
    """A unit as (base of its first factor, scale, the rest normalised): "meV/Å" ->
    ("eV", 1e-3, "Å^-1"), "mS cm⁻¹" -> ("S", 1e-3, "cm^-1"), "mV/decade" -> ("V", 1e-3,
    "dec^-1")."""
    u = _UNIT_REF_RE.sub("", unit.strip()).replace("\N{MINUS SIGN}", "-").translate(_SUB_SUP_DIGITS)
    u = re.sub(r"(?<=/)\s*(formula[\s-]units?|decades?|atoms?|grams?|seconds?|cycles?)\b",
               lambda w: _per_word(w.group(1)), u, flags=re.IGNORECASE)
    u = re.sub(r"(?<=[A-Za-zÅΩ.])\^?\{?(-?\d)\}?", r"^\1", u)  # "cm-1", "cm^{-1}", "f.u.-1" -> "cm^-1"
    m = re.match(r"([^\s/·*^]+)(.*)$", u)
    if not m:
        return None
    head = _unit_head(m.group(1))
    if head is None:
        return None
    rest = "" if head[0] in _COMPOSITION_BASES else m.group(2).strip()
    rest = re.sub(r"\s*/\s*([^\s/·*]+)", lambda r: f" {r.group(1)}^-1", rest)  # "/Å" -> "Å^-1"
    rest = re.sub(r"\^-1\^-1", "^-1", rest)
    return head[0], head[1], " ".join(rest.replace("·", " ").replace("*", " ").split())


def _qty_unit_factor(q_unit: str, claim_unit: str) -> float | None:
    """``f`` with ``1 q_unit == f claim_unit`` (prefix scaling of the first factor:
    meV/eV, mV/V, mΩ/Ω, nm/Å), or None when the units differ in kind."""
    qa, ca = q_unit.strip(), claim_unit.strip()
    if _UNIT_REF_RE.sub("", qa) == _UNIT_REF_RE.sub("", ca):
        return 1.0
    known = unit_scale_factor(qa, ca)
    if known is not None:
        return known
    qp, cp = _unit_parts(qa), _unit_parts(ca)
    if qp is None or cp is None or qp[0] != cp[0]:
        return None
    if qp[2] != cp[2] and _unit_core(qp[2]) != _unit_core(cp[2]):
        return None
    return qp[1] / cp[1]


def _unit_core(rest: str) -> str:
    """The unit factors of a normalised unit tail, without qualifiers: "mg^-1 Pt" -> "mg^-1"
    (the "Pt" of "A/mg Pt" names what is weighed, not a unit)."""
    keep = [t for t in rest.split() if "^" in t or _unit_head(t) is not None]
    return " ".join(keep)


def _claim_unit_after(text: str, claim: _Claim) -> str | None:
    """The unit written with a claim: its own, else the unit-like words right after it
    ("99 meV/Å MAE" -> "meV/Å"; "45 Ω cm² Rct" -> "Ω cm²")."""
    if claim.unit:
        # "140 g mol⁻¹": the claim's own unit may continue past where it was cut
        rest = re.match(r"((?:\s+[^\s\d,;:()]+){1,2})", text[claim.end :])
        extra: list[str] = []
        used = 0
        for w in (rest.group(1).split() if rest else []):
            w = w.rstrip(".,;:!?")
            if re.search(r"[⁻^]|-1$", w) and _unit_head(re.sub(r"\^?\{?[-−⁻]?[0-9¹²³]+\}?$", "", w)) is not None:
                extra.append(w)
                used = text.index(w, claim.end + used) + len(w) - claim.end
            else:
                break
        per, _ = _per_suffix(text[claim.end + used :])  # "95 mV per decade" -> "mV dec⁻¹"
        return " ".join([claim.unit, *extra]) + per
    after = re.sub(r"^(\s*\S+)\s*\(STP\)", r"\1", text[claim.end :])  # "cm³ (STP) g⁻¹"
    toks = re.match(r"\s*((?:[^\s\d,;:()]+)(?:\s+[^\s\d,;:()]+){0,2})", after)
    if not toks or not toks.group(1)[:1].strip():
        return None
    words = [w.rstrip(".,;:!?") for w in toks.group(1).split()]
    if words[0] in {"%", "°"}:
        return words[0]
    if _unit_parts(words[0]) is None:
        return words[0] if "%" in words[0] else None  # "at.%" unread is still not a bare number
    k = 1
    while k < len(words) and (re.sub(r"[⁻¹^\-1]+$", "", words[k]) in {"atom", "dec", "decade", "f.u.", "cycle"} or _unit_head(
        re.sub(r"\^?\{?[-−⁻]?[0-9¹²³]+\}?$", "", words[k])
    ) is not None):
        k += 1  # "Ω cm²", "mA cm⁻²", "m² g⁻¹"
    raw = toks.group(1).split()[:k]
    head = re.match(r"\s*" + r"\s+".join(map(re.escape, raw)), after)
    per, _ = _per_suffix(after[head.end() :]) if head and raw[-1] == words[k - 1] else ("", 0)
    return " ".join(words[:k]) + per


def _qty_factors(claim: _Claim, unit: str | None, q: _Quantity) -> list[float]:
    """Factors putting ``q.value`` in the claim's terms; empty when they cannot agree."""
    if claim.kind == "percent":
        if q.unit == "%":
            return [1.0]
        return [100.0] if not q.unit and abs(q.value) <= 1.5 else []
    if claim.kind in {"fold", "points"}:
        return [1.0] if (claim.kind == "fold") == (q.how == "ratio") and not q.unit else []
    if unit is None:  # in the quantity's unit; a fraction may be quoted as a percent and back
        if q.unit == "" and abs(q.value) <= 1 and claim.val > 1:
            return [1.0, 100.0]
        return [1.0, 0.01] if q.unit == "%" and claim.val < 1 <= abs(q.value) else [1.0]
    if not q.unit:
        return []
    f = _qty_unit_factor(q.unit, unit)
    return [f] if f is not None else []


def _qty_how_ok(claim: _Claim, q: _Quantity) -> bool:
    """The claim reads the number the way the quantity is one: a level, a change, a ratio."""
    if claim.hows == ["any"]:
        return True  # an untyped number takes the reading of the quantity it names
    if q.how == "value":
        # "a gap of 1.73 eV", "38 meV/atom above the hull": the named quantity is itself
        # a difference, so a difference reading with no direction is a level of it
        return bool({"value", "share"} & set(claim.hows)) or ("difference" in claim.hows and not claim.direction)
    if q.how == "ratio":
        return "ratio" in claim.hows or "value" in claim.hows
    if q.how == "difference":  # "the shift is 0.35°": a stated difference is a level of it
        return "difference" in claim.hows or "value" in claim.hows
    return q.how in claim.hows


#: Why a number is not a reading of the quantity named beside it.
_QTY_SKIP_BEFORE_RE = re.compile(r"(?:\bper\s+|\^\s*[+\-\N{MINUS SIGN}]?)$", re.IGNORECASE)


def _qty_window(text: str, claim: _Claim, items: Sequence[str] = ()) -> tuple[int, int]:
    """The claim's clause, extended back over a "Name:" or "Name =" label before it and
    over an item name that holds a clause break ("Coated NMC811, cycle 100")."""
    lo = _clause_start(text, claim.start)
    hi = lo + len(_clause_text(text, claim))
    if lo > 0 and re.search(r"[:=]\s*$", text[:lo]):
        lo = _clause_start(text, max(0, lo - 2))
    for item in items:
        for m in re.finditer(re.escape(item), text, re.IGNORECASE):
            if m.start() < lo < m.end():
                lo = _clause_start(text, m.start())
    return lo, hi


def _item_named(item: str, text: str) -> bool:
    """True when ``text`` names ``item``: as written (dashes and case aside: "Co–O",
    "co-o"), or, for an item of several words, every one of its words in any order
    ("At 1000 K Li⁺" names "Li⁺ 1000 K"; "In AIMD, Li–O" names "Li–O (AIMD)")."""
    dash = "[\N{MINUS SIGN}\N{EN DASH}\N{EM DASH}]"
    flat, it = re.sub(dash, "-", text), re.sub(dash, "-", item)
    if _name_rx(it).search(flat):
        return True
    words = [w for w in re.findall(r"[^\s()\[\],;]+", it) if w.lower() not in _STOPWORDS]
    return len(words) >= 2 and all(
        re.search(rf"(?<![\w.-]){re.escape(w)}(?![\w-]|[.,]\d)", flat, 0 if len(w) < 3 else re.IGNORECASE)
        for w in words
    )


#: A number stated as a condition of the measurement, not a reading of it: "at 0.90 V",
#: "under 1 bar", "after 2 h", "at 25 °C", "at 10 mA cm⁻²" (a preposition before it and a
#: unit of potential, temperature, gas pressure, current density, time or concentration after
#: it; not Pa, which is as often a modulus or a stress as a pressure).
_CONDITION_BEFORE_RE = re.compile(
    r"\b(?:at|under|after|during|over|in|for|across|near|from)\s+(?:about\s+|approximately\s+|roughly\s+)?$",
    re.IGNORECASE,
)
_CONDITION_UNIT_RE = re.compile(
    r"^(?:[mµμk]?V\b|K\b|°C|°F|m?bar\b|atm\b|Torr\b|[mµμn]?A\s*(?:cm|m)\b|[mµμn]?A\s*(?:g|mg)\b|"
    r"h\b|hours?\b|min\b|minutes?\b|s\b|seconds?\b|days?\b|cycles?\b|[mµμ]?M\b|mol\s*L|C\b|rpm\b)"
)
#: A number counting things ("30,000 components", "240,000 test structures"): it is the count,
#: never a reading of a quantity named beside it.
_COUNT_NOUN_AFTER_RE = re.compile(
    r"^\s+(?:[A-Za-z-]+\s+){0,2}(?:components|structures|configurations|atoms|points|data\s+points|pairs|samples|"
    r"cycles|compounds|molecules|materials|frames|predictions|systems|entries|candidates|images|particles|"
    r"spectra|cells|grains|sites|snapshots)\b",
    re.IGNORECASE,
)
_COUNT_QTY_RE = re.compile(
    r"\b(?:n|count|number|points|pairs|structures|samples|atoms|compounds|components|candidates|"
    r"configurations|particles|data\s+points)\b",
    re.IGNORECASE,
)


def _is_condition(text: str, claim: _Claim, unit: str | None) -> bool:
    """True for a number that states a condition ("at 0.90 V") rather than a result."""
    return bool(unit) and bool(_CONDITION_BEFORE_RE.search(text[: claim.start])) and bool(
        _CONDITION_UNIT_RE.match(str(unit).strip())
    )


def _is_count_claim(text: str, claim: _Claim) -> bool:
    """True for a number followed by a count noun ("30,000 components")."""
    return claim.val == round(claim.val) and bool(_COUNT_NOUN_AFTER_RE.match(text[claim.end :]))


def _is_count_quantity(q: _Quantity) -> bool:
    """A count a panel states (n, points compared, "2308 training points"): whole, and
    unitless or counted in things."""
    if q.value != round(q.value):
        return False
    if q.unit:
        return bool(_COUNT_NOUN_AFTER_RE.match(" " + q.unit))
    return bool(_COUNT_QTY_RE.search(" ".join([q.name, *q.words])))


def _qty_bind(
    text: str,
    claims: Sequence[_Claim],
    mentions: Sequence[tuple[int, int, _Quantity]],
    quantities: Sequence[_Quantity] = (),
) -> dict[int, list[_Quantity]]:
    """Which quantities each claim (by index) is about.

    1. A quantity named in the clause (by its label or a synonym) goes to the claim in the
       clause whose unit fits it best, then the nearest one; a number stated as a condition
       ("at 0.90 V") is chosen last.
    2. Failing a name, a claim with a unit (or a percent) whose clause names an item the
       panels know binds to the one computed quantity of that item its unit fits.
    3. Failing that, it binds to the one computed quantity in the figure its unit fits,
       when no other quantity shares that dimension.
    A condition ("at 0.90 V", "after 2 h") never binds by unit alone (2, 3): it is not a
    reading of an unrelated quantity of the same dimension. A count ("30,000 components")
    binds only to a count the panels state (by name, else the one count in the figure),
    never to a quantity named beside it.
    Two or more candidates with nothing to choose between them bind nothing.
    """
    units = [_claim_unit_after(text, c) for c in claims]
    cond = [_is_condition(text, c, units[i]) for i, c in enumerate(claims)]
    count = [_is_count_claim(text, c) for c in claims]
    # item names and quantity names that hold a clause break ("Ni and Co", "Plateau level, left")
    items = list(dict.fromkeys(
        w for q in quantities for w in (q.item, *q.words) if w and _CLAUSE_BREAK_RE.search(w)
    ))  # fmt: skip
    windows = [_qty_window(text, c, items) for c in claims]
    bound: dict[int, list[_Quantity]] = {}
    for start, end, q in mentions:
        best: tuple[int, int, int] | None = None
        for i, c in enumerate(claims):
            lo, hi = windows[i]
            if not (lo <= start < hi) or c.start <= start < c.end:
                continue
            if count[i] and not _is_count_quantity(q):
                continue  # "30,000 components" reads a count, never the quantity named beside it
            if not _qty_how_ok(c, q) or not _qty_factors(c, units[i], q):
                continue
            fit = 2 if (units[i] is not None or c.kind == "percent" or not q.unit) else 1
            gap = c.start - end if end <= c.start else start - c.end
            key = (-fit, int(cond[i]), max(gap, 0), i)
            if best is None or key < best:
                best = key
        if best is not None and all(q is not b for b in bound.get(best[-1], [])):
            bound.setdefault(best[-1], []).append(q)
    counts = [q for q in quantities if _is_count_quantity(q) and q.provenance == "computed"]
    for i, c in enumerate(claims):
        if not count[i] or i in bound or not counts:
            continue
        if len({(q.name, q.item) for q in counts}) == 1:
            bound[i] = list(counts)  # "on 30,000 components": the figure's count(s) of that name
            continue
        # several counts: the one the clause names, else the one(s) it equals
        lo, hi = windows[i]
        named = [q for q in counts if q.item and _item_named(q.item, text[lo:hi])]
        equal = [q for q in counts if _qty_matches(c, q.value)]
        if named or equal:
            bound[i] = named or equal
    for i, c in enumerate(claims):
        if i in bound or cond[i] or count[i] or (units[i] is None and c.kind != "percent"):
            continue  # a bare number, a condition or a count says too little to bind by unit
        # by unit alone a percent is a percent: a unitless fraction is reached only by name
        same_dim = [q for q in quantities if _qty_factors(c, units[i], q) and (c.kind != "percent" or q.unit == "%")]
        lo, hi = windows[i]
        named = {q.item for q in quantities if q.item and _item_named(q.item, text[lo:hi])}
        # an item named is also every item that contains it ("Coated NMC811" names
        # "Coated NMC811, cycle 300" too), so a partial name never picks one by default
        of_item = [q for q in same_dim if q.item and any(_item_named(n, q.item) for n in named)]
        for pool in (of_item, same_dim):
            groups = {(q.name, q.item) for q in pool if q.provenance == "computed"}
            if not groups:
                continue
            if len(groups) == 1 and all(_qty_how_ok(c, q) for q in pool if (q.name, q.item) in groups):
                bound[i] = [q for q in pool if (q.name, q.item) in groups]
            break  # an item named, or the whole figure: the first pool with candidates decides
    return bound


def _quantity_verdict(v: _Verdict, text: str, named: Sequence[_Quantity], unit: str | None) -> bool:
    """Decide ``v`` against the stated quantities its clause names; False leaves it to
    the general rules.

    Among the named quantities, those of an item the clause names are kept. A computed
    quantity outranks a supplied value of the same quantity and item, so a supplied
    number the data contradicts cannot confirm a claim. The claim matches by
    :func:`_matches` (printed precision, hedges, bounds); a quantity that is a change
    must also run the way the claim says. No match against one quantity is a
    contradiction naming its value; against several, unverified. A match against a
    supplied value alone is unverified: the panel was told it, not shown it.
    """
    claim = v.claim
    lo, hi = _qty_window(text, claim, [w for q in named for w in (q.item, *q.words) if w and _CLAUSE_BREAK_RE.search(w)])
    clause = text[lo:hi]
    items = [q for q in named if q.item and _item_named(q.item, clause)]
    if items:
        # the most specific item named ("MOF-5 / Activated carbon" over "MOF-5")
        longest = max(len(q.item or "") for q in items)
        named = [q for q in items if len(q.item or "") == longest]
    elif any(q.item is None for q in named):
        # no item named: the panel's overall quantity, not one of its per-item breakdowns
        named = [q for q in named if q.item is None]
    groups: dict[tuple[str, str | None], list[_Quantity]] = {}
    for q in named:
        groups.setdefault((q.name, q.item), []).append(q)
    cands: list[tuple[_Quantity, float]] = []
    supplied: list[tuple[_Quantity, float]] = []
    for qs in groups.values():
        computed = [q for q in qs if q.provenance == "computed"]
        for q in qs:
            for f in _qty_factors(claim, unit, q):
                (supplied if computed and q.provenance == "supplied" else cands).append((q, q.value * f))
    if not cands:
        return False
    if all(q.how == "value" for q, _ in cands):
        claim.hows = ["value"]  # read as the level of the quantity it names
    if unit and not claim.unit and claim.kind == "plain":
        claim.unit = unit

    def cand(q: _Quantity, val: float) -> _Cand:
        label = q.label() + (" (computed from the plotted data)" if q.provenance == "computed" else " (supplied)")
        others = [s for s, _ in supplied if (s.name, s.item) == (q.name, q.item)]
        if others:
            label += "; the supplied " + ", ".join(dict.fromkeys(_fmt_quantity(s.value) for s in others)) + " disagrees"
        sign = _sign(q.value) if q.how in {"relative", "difference"} else 0
        return ("value", label, val, sign)

    hits = [(q, val) for q, val in cands if _qty_matches(claim, val)]
    same_way = [(q, val) for q, val in hits if not (claim.direction and q.how != "value" and _sign(q.value) != claim.direction)]
    if same_way:
        q, val = same_way[0]
        if q.provenance == "supplied":
            v.reason = f"{_QTY_REASON}: matches only a value supplied to the panel, not one computed from its data"
            return True
        v.status, v.match, v.reason = "matched", cand(q, val), _QTY_REASON
        return True
    v.reason = _QTY_REASON
    if hits:
        v.status, v.opposite = "contradicted", cand(*hits[0])
        return True
    # several quantities named and no word saying which: unverified, unless they agree
    distinct = {(q.name, q.item) for q, _ in cands}
    values = [val for _, val in cands]
    if len(distinct) > 1 and max(values) - min(values) > 1e-9 * max(abs(x) for x in values):
        v.reason = f"{_QTY_REASON}: the clause names several quantities and no word says which"
        return True
    best = min(cands, key=lambda qv: abs(math.log(abs(qv[1]) / claim.val)) if qv[1] and claim.val > 0 else abs(abs(qv[1]) - claim.val))
    v.status, v.closest = "contradicted", cand(*best)
    return True


def _qty_matches(claim: _Claim, value: float) -> bool:
    """:func:`_matches`, at the mantissa's precision for a number in scientific notation."""
    if claim.scale == 1.0:
        return _matches(claim, value)
    m = re.match(r"\d+(?:\.\d+)?", claim.raw)
    twin = _Claim(claim.kind, claim.val / claim.scale, m.group(0) if m else claim.raw, claim.start, claim.end)
    twin.hedge = claim.hedge
    return _matches(twin, value / claim.scale)


def _qty_claim_ok(text: str, claim: _Claim) -> bool:
    """A number that may be a reading of a quantity: not negated, an interval bound,
    a date, "per 100", an exponent, or a count of things."""
    before, after = text[: claim.start], text[claim.end :]
    if claim.hows == ["any"]:
        return not (
            _NEGATED_BEFORE_RE.search(before)
            or _INTERVAL_BEFORE_RE.search(re.sub(r"[+\-\N{MINUS SIGN}]$", "", before))
            or _DATE_BEFORE_RE.search(before)
            or _DATE_AFTER_RE.match(after)
            or _QTY_SKIP_BEFORE_RE.search(before)
        )
    return any(h in claim.hows for h in ("value", "relative", "difference", "ratio", "share"))


def _verdicts(takeaway: str, pools: Sequence[_Pool], *, opaque: bool = False) -> list[_Verdict]:
    """A verdict for every number ``takeaway`` states, against the candidates in ``pools``.

    A number is contradicted when its kind is known (value, difference, ratio, percent
    change, share), the panels offer candidates of that kind, and none matches: by
    :func:`claim_close` (printed precision; 2% for a coarsely printed number), within
    :data:`HEDGED_TOLERANCE` for a hedged one ("about", "~", "nearly"), one-sided for a
    bound ("over 40%", "under 5 ms", "up to 3x"), and in the stated direction for a
    change ("cuts", "rises", "+18%") where the data orders it in time. It is unverified
    when its kind is unknown, nothing of its kind is plotted, a panel is opaque, its
    clause names a quantity the figure never names ("AUROC of 0.91"), or it follows from
    another number the figure cannot confirm.
    """
    text = re.sub(r"\s*[~≈]\s*", " about ", takeaway)
    claims = _extract_claims(text, pools)
    if not claims:
        return []
    others = [c.val for c in claims]
    if re.search(r"\bmedian\b", text, re.IGNORECASE):
        others.append(50.0)  # on a CDF or survival curve the median is where it crosses 50% (0.5)
    name_rxs = [_name_rx(n) for n in dict.fromkeys(n for p in pools for n in p.items) if len(n) <= 60]
    # Positions on an x axis ("Jan", "W12") locate a value; they are not what it is about.
    bind_rxs = [
        _name_rx(n) for n in dict.fromkeys(n for p in pools for n in p.items if n not in p.x_names) if len(n) <= 60
    ]
    # words of what the panels measure ("Peak RSS"): a statistic word there names the measure
    measure_words = {w for p in pools for w in re.findall(r"[a-z]+", p.label_text.lower())}
    # Quantities extension kinds state: a number whose clause names one is judged by it.
    quantities = [q for p in pools for q in p.quantities]
    q_bound: dict[int, list[_Quantity]] = {}
    if quantities:
        eligible = [c for c in claims if _qty_claim_ok(text, c)]
        by_index = _qty_bind(text, eligible, _quantity_mentions(text, quantities), quantities)
        q_bound = {id(eligible[i]): qs for i, qs in by_index.items()}
    out: list[_Verdict] = []
    for claim in claims:
        v = _Verdict(claim)
        out.append(v)
        named_qs = q_bound.get(id(claim))
        if named_qs and _quantity_verdict(v, text, named_qs, _claim_unit_after(text, claim)):
            continue
        if claim.scale != 1.0:  # its precision is the mantissa's: only a stated quantity can judge it
            v.reason = "scientific notation, not tied to a stated quantity"
            continue
        any_kind = claim.hows == ["any"]
        hows = ["value", "difference", "ratio", "relative", "share", "count"] if any_kind else claim.hows
        keep = (
            (lambda how, label, pool: True)
            if any_kind
            else _bind(claim, text, name_rxs, claims, measure_words, strict=False)
        )
        cands = [
            cand
            for how in hows
            for pool in pools
            for cand in _derive(pool, how, claim, [o for o in others if o != claim.val])
            if keep(how, cand[1], pool)
        ]
        # Bound: the clause names the items and the panel holds that exact quantity for
        # them. A bound number is judged against those quantities only, so neither a
        # coincidence elsewhere nor a hedge can let a wrong one through.
        named = set() if any_kind else _bound_names(claim, text, bind_rxs, claims, all(p.items_complete for p in pools))
        extreme = {f for f in ("max", "min") if _STAT_FAMILIES[f].search(_clause_text(text, claim))}
        if not named and not any_kind and (not bind_rxs or extreme) and _measure_named(text, claim, pools):
            named = {_MEASURE}  # "Latency peaks at 180 ms": the measure's own level, or its extreme
        # "0.16 below dense": the named item is what the number is compared with, not
        # whose change it is, so the item's own change is not the quantity
        clause_now = _clause_text(text, claim)
        cut = claim.end - _clause_start(text, claim.start)
        own_change = bool(
            (claim.direction or _OWN_CHANGE_RE.search(clause_now[: max(0, cut - len(claim.raw))]))
            and not re.search(r"\b(?:than|below|above|versus|vs\.?|behind|ahead\s+of|the\s+next)\b", clause_now[cut:])
        )
        base = {_name_rx(b).pattern for p in pools for b in p.baseline_items}
        # "4x slower than search": the partner is stated, so neither the panel's baseline
        # nor the item's own change is the quantity
        compared = bool(re.search(r"\b(?:than|below|above|versus|vs\.?|behind|ahead\s+of)\b", clause_now[cut:]))
        bound = [
            cd
            for cd in cands
            if _is_bound(
                cd[0], cd[1], named, bind_rxs, set() if compared else base,
                cd[3] if own_change or abs(cd[3]) == 2 else 0,
            )
        ]
        bound = _narrow(bound, claim, text, pools, claims)
        if any(re.search(rf" at {re.escape(claim.raw.split()[0])}$", re.split(r":| = ", cd[1])[0]) for cd in bound) \
                and re.search(r"\b(?:at|by|in)\s+(?:[a-z]+\s+)?$", text[: claim.start]):
            bound = []  # "falls 19% below at 128": the number is the x position, not a value
        bound_hows = {cd[0] for cd in bound}
        # Only a bound quantity verifies a number. An unbound number is unverified even if
        # some candidate happens to equal it: a coincidence is not a check.
        hits = [cd for cd in bound if _matches(claim, cd[2])]
        if any_kind and any(_matches(claim, cd[2]) for cd in cands):
            # a context number ("epoch 7", "of the 1,175 s build") that the figure shows
            v.status, v.match = "matched", next(cd for cd in cands if _matches(claim, cd[2]))
            continue
        same_way = [cd for cd in hits if not (claim.direction and cd[3] and _sign(cd[3]) != claim.direction)]
        if same_way and not opaque:
            v.status, v.match = "matched", same_way[0]
            continue
        # another reading of the number, with no bound quantity, may be what it means
        other_reading = not claim.hedge and any(
            cd[0] not in bound_hows and _matches(claim, cd[2]) for cd in cands
        )
        if other_reading and not hits:
            v.reason = "matches only under a reading not tied to a named item"
            continue
        if bound and not _pinned(bound):
            v.reason = "the figure holds several such quantities for what it names; the takeaway does not say which"
            continue
        if any_kind or not bound or opaque:
            v.reason = (
                "unknown kind"
                if any_kind
                else ("opaque" if opaque else ("not tied to a named item" if cands else "nothing of its kind"))
            )
            continue
        cands = bound
        if claim.foreign:
            v.reason = f"names {claim.foreign!r}, which the figure does not plot"
            continue
        missing_stat = _missing_statistic(text, claim, cands, measure_words)
        if missing_stat:
            v.reason = f"the figure gives no {missing_stat}"
            continue
        if "value" in claim.hows and any(p.levels_partial for p in pools):
            v.reason = "not every plotted value can be read back"
            continue
        if any(claim_close(claim.val, claim.raw, x) for p in pools for x in p.printed):
            v.reason = "printed in the figure, not found in its plotted data"
            continue
        v.status = "contradicted"
        v.opposite = hits[0] if hits else None
        v.closest = _closest(claim, cands, text)
    for v in [v for v in out if v.status == "contradicted" and v.opposite is None and not v.reason.startswith(_QTY_REASON)]:
        derived = _derived_from_matched(v, out)
        if derived:  # "GPU inference added $34.8k, 84% of the $41.2k rise"
            v.status, v.match, v.closest = "matched", ("derived", derived, v.claim.val, 0), None
            continue
        if _derived_from_unverified(v, out, text):
            v.status, v.reason = "unverified", "follows from a number the figure cannot confirm"
    return out


def _fmt_like(claim: _Claim, value: float) -> str:
    """``value`` written the way the claim writes its number ("18%", "2.5×", "110 ms")."""
    if claim.kind == "percent":
        return f"{_fmt(value)}%"
    if claim.kind == "fold" or claim.hows == ["ratio"]:
        return f"{_fmt(value)}×"
    if claim.kind == "points":
        return f"{_fmt(value)} points"
    return f"{_fmt(value)} {claim.unit}" if claim.unit else _fmt(value)


def strict_claims_default(strict_claims: bool | None = None) -> bool:
    """``strict_claims`` as given, else the ``MINTFIG_STRICT_CLAIMS`` environment variable.

    By default a bound, contradicted number is a warning that does not block ``ship``;
    strict mode makes it an error that blocks.
    """
    if strict_claims is not None:
        return bool(strict_claims)
    import os

    return os.environ.get("MINTFIG_STRICT_CLAIMS", "").strip().lower() in {"1", "true", "yes", "on"}


def _claim_number_issues(
    verdicts: Sequence[_Verdict], subject: str = "Takeaway", *, strict: bool = False
) -> list[dict[str, Any]]:
    """``claim_number_mismatch`` (blocking) per contradicted number; one advisory
    ``claim_number_unverified`` for the numbers the data cannot check. Shared by
    ``mint.explain`` and ``mint.check`` so both say the same thing about a number."""
    issues: list[dict[str, Any]] = []
    unverified: list[str] = []
    for v in verdicts:
        c = v.claim
        if v.status == "unverified":
            unverified.append(c.raw)
            continue
        if v.status != "contradicted":
            continue
        kinds = " or ".join(dict.fromkeys(_HOW_NAMES[h] for h in c.hows if h in _HOW_NAMES))
        fix_remove = f"or remove {c.raw!r} if it does not come from this figure (say where it comes from in note=)."
        if v.opposite is not None:
            said = "a decrease" if c.direction < 0 else "an increase"
            message = (
                f"{subject} says {c.shown!r}, {said}, but the data shows the opposite: {v.opposite[1]}."
            )
            fix = f"State the direction the data shows ({'up' if c.direction < 0 else 'down'}), {fix_remove}"
        else:
            assert v.closest is not None
            how, label, value, _ = v.closest
            true = _fmt_like(c, value)
            if c.hedge == "approx":
                off = abs(value - c.val) / value * 100 if value else math.inf
                message = (
                    f"{subject} says {c.shown!r}, read as a {kinds}. A hedged number may be off by "
                    f"{round(HEDGED_TOLERANCE * 100)}%; the closest {_HOW_NAMES.get(how, how)} in the data "
                    f"is {label}, {_fmt(off)}% away."
                )
            elif c.hedge in {"lower", "upper"}:
                side = "at least" if c.hedge == "lower" else "at most"
                extreme = "largest" if c.hedge == "lower" else "smallest"
                message = (
                    f"{subject} says {c.shown!r}, a bound on a {kinds}, but no {kinds} in the data is "
                    f"{side} {_fmt_like(c, c.val)}; the {extreme} is {label}."
                )
            else:
                message = (
                    f"{subject} says {c.raw!r}, read as a {kinds}, but no {kinds} in the data matches it "
                    f"at its printed precision; the closest is {label}."
                )
            fix = f"Write the number the data shows ({true}), {fix_remove}"
        issues.append(
            _advisory(
                "claim_number_mismatch",
                message,
                fix[0].upper() + fix[1:],
                severity="error" if strict else "warning",
                blocks_ship=strict,
            )
        )
    if unverified:
        listed = ", ".join(repr(u) for u in dict.fromkeys(unverified))
        issues.append(
            _advisory(
                "claim_number_unverified",
                f"{subject} cites {listed}, which the audit could not check against the panel data "
                "(not tied to an item the figure names, an unknown kind of quantity, a quantity the figure "
                "does not plot, or several such quantities and no word saying which).",
                "Make sure each number is right; if it comes from outside this figure, say so in note=.",
            )
        )
    return issues


def _checked_by_mint_check(panels: Mapping[str, Any]) -> bool:
    """A lone Matplotlib figure wrapped by ``mint.explain``: ``mint.check`` already checked
    the takeaway's numbers against the figure's data (see ``byo.figure_to_panel``)."""
    if len(panels) != 1:
        return False
    panel = next(iter(panels.values()))
    return str(_pget(panel, "kind", "")) == "custom" and _pspec(panel).get("source") == "matplotlib"


def _check_number_mismatch(takeaway: str, panels: Mapping[str, Any], *, strict: bool = False) -> list[dict[str, Any]]:
    """``claim_number_mismatch`` for numbers the data contradicts; ``claim_number_unverified``
    for numbers it can neither confirm nor refute. See :func:`_verdicts` for the rule."""
    if not panels or _checked_by_mint_check(panels):
        return []
    pools = [_panel_pool(p) for p in panels.values()]
    opaque = any(p.opaque for p in pools)
    cross = _cross_panel_pool(pools)
    if cross is not None:
        pools.append(cross)
    return _claim_number_issues(_verdicts(takeaway, pools, opaque=opaque), strict=strict)


def figure_pool(
    *,
    levels: Sequence[tuple[str, float]],
    pairs: Sequence[tuple[str, float, float]],
    shares: Sequence[tuple[str, float]],
    other: Sequence[tuple[str, float]],
    series: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    units: Sequence[str | None],
    text: str = "",
) -> _Pool:
    """A candidate pool from what ``mint.check`` reads out of a Matplotlib figure, so a
    figure's claim is judged by the same rules as a ``mint.explain`` takeaway."""
    def clean(label: str) -> str:
        return re.sub(r"\s+", " ", label).strip()

    levels = [(clean(lb), v) for lb, v in levels]
    pairs = [(clean(lb), a, b) for lb, a, b in pairs]
    shares = [(clean(lb), v) for lb, v in shares]
    other = [(clean(lb), v) for lb, v in other]
    real = list(dict.fromkeys(u for u in units if u))
    # Which axis a value sits on is not known here: values carry no unit and a claim's
    # unit is matched against any of the figure's axis units.
    pool = _Pool(None, any("%" in u for u in real))
    pool.extra_units = real
    for label, v in levels:
        pool.value(label, v)
    refs = [(label, v) for label, v in other if label.startswith("reference line")]
    for label, v in other:
        on_x = label.startswith("x=") or re.search(r"\b(?:at x|crossing x|low at x)\b", label)
        pool.value(label, v, unit=None if on_x else "")
        if re.search(r"\b(?:mean|max|min) [xy]\b", label):
            pool.levels_partial = True  # scatter points are read as summaries only
    bars = [(lb, v) for lb, v in levels if not re.search(r" at x=|\(line \d+\)|\((?:histogram|points) \d+\)", lb)]
    if 2 <= len(bars) <= 30:  # bars drawn one series each still compare with one another
        known = {(p[1], p[2]) for p in pairs} | {(p[2], p[1]) for p in pairs}
        pool.pairs.extend(
            (f"{la} vs {lb}", va, vb)
            for i, (la, va) in enumerate(bars)
            for lb, vb in bars[i + 1 :]
            if (va, vb) not in known
        )
    for ref_label, rv in refs:  # "TiN-3 is 2.8 points over the 5.0% limit"
        for label, v in levels:
            pool.pairs.append((f"{label} vs {ref_label}", v, rv))
    if any(len(ys) > 200 for _, _, ys in series):
        pool.levels_partial = True
    for label, a, b in pairs:
        head = label.split(" (", 1)[0]
        if head in {"start vs end", "end vs start"}:  # a line's first and last point, in order
            first, last = (a, b) if head == "start vs end" else (b, a)
            pool.pairs.append((label, a, b, _sign(last - first)))
        else:
            pool.pairs.append((label, a, b))
    pool.shares.extend(shares)
    pool.series.extend((n, list(xs), list(ys)) for n, xs, ys in series)
    # Items are what the reader sees named: tick labels and legend entries.
    generic = re.compile(
        r"^(?:start|end|max|min|mean|median|peak center|highest cell|lowest cell|total of .*|"
        r"(?:line|series|points|histogram|bars|cell|band|image|heatmap|boxplot|violin)\b.*|.* at x=.*|"
        r"reference line.*|x=.*)$",
        re.IGNORECASE,
    )
    names: list[str] = []
    for label, _ in levels:  # what the reader sees named: tick labels, legend entries
        m = re.match(r"^(.*?)(?: \(([^()]*)\))?$", label)
        for part in (m.group(1), m.group(2)) if m else (label,):
            if part and not generic.match(part.strip()) and len(part) <= 40:
                names.append(part.strip())
    pool.names = pool.items = list(dict.fromkeys(names))
    pool.items_complete = False
    pool.text = text
    pool.measure_text = text  # axis labels and legends, the headline removed
    pool.metric_words = {w for w in re.findall(r"[a-z][a-z0-9-]+", text.lower()) if len(w) > 1}
    pool.change_values = bool(_CHANGE_QUANTITY_RE.search(text)) or bool(re.search(r"\(pp\)|\bpp\b", text))
    pool.printed = _printed_numbers(text)
    # values annotated "34.8k" are in thousands, whatever the axis label says
    level_vals = [abs(v) for _, v in levels]
    for m in re.finditer(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*([kKM])(?![\w])", text):
        num = float(m.group(1).replace(",", ""))
        if num and any(abs(num - lv) <= 1e-6 * max(1.0, lv) for lv in level_vals):
            pool.extra_units.append("k" if m.group(2) in "kK" else "million")
            break
    # "only 23.5% reach the last stage": each level as a share of the largest (a funnel's top)
    top = max((v for _, v in levels if v > 0), default=0.0)
    if top > 0 and len(levels) <= 60:
        pool.shares.extend((f"{label} as a share of the largest ({_fmt(top)})", 100 * v / top) for label, v in levels if v > 0)
    return pool


def _printed_numbers(text: str) -> list[float]:
    """Numbers a figure prints in its own prose, with a k/M magnitude applied too."""
    out: list[float] = []
    for m in re.finditer(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*([kKM])?(?![\w])", text):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if v:
            out.append(v)
            if m.group(2):
                out.append(v * (1e6 if m.group(2) == "M" else 1e3))
    return out


def figure_claim_verdicts(
    takeaway: str, pool: _Pool, *, strict_claims: bool | None = None
) -> tuple[list[_Verdict], list[dict[str, Any]]]:
    """Verdicts and issues for ``takeaway`` against a :func:`figure_pool`."""
    verdicts = _verdicts(takeaway, [pool])
    return verdicts, _claim_number_issues(verdicts, subject="The claim", strict=strict_claims_default(strict_claims))


def audit_epistemic(
    takeaway: str, panels: Mapping[str, Any], *, strict_claims: bool | None = None
) -> list[dict[str, Any]]:
    """Check ``takeaway`` against ``panels``; every issue carries ``blocks_ship``.

    - ``claim_number_mismatch``: a number bound to named items that the data contradicts.
      A ``warning`` that does not block ``ship`` by default; with ``strict_claims=True``
      (or ``MINTFIG_STRICT_CLAIMS=1``) an ``error`` that blocks. A hedged number ("about
      5x") that misses by more than :data:`HEDGED_TOLERANCE`, a bound ("over 90%") the
      data violates, and a change in the wrong direction ("cuts" on a rise) are
      contradictions too. See :func:`_verdicts`.
    - ``claim_number_unverified``: numbers the audit could not check (advisory).
    - ``claim_overstates_uncertainty``: strong certainty wording in ``takeaway`` paired
      with overlapping intervals or small-n rough-estimate warnings (advisory).
    """
    if not isinstance(takeaway, str) or not takeaway.strip() or not panels:
        return []
    issues: list[dict[str, Any]] = []
    issues.extend(_check_overstates_uncertainty(takeaway, panels))
    issues.extend(_check_number_mismatch(takeaway, panels, strict=strict_claims_default(strict_claims)))
    return issues


__all__ = [
    "audit_epistemic",
    "build_narrative",
    "strict_claims_default",
]
