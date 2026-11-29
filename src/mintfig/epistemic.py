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
    elif kind == "custom":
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
        self.pairs: list[tuple[str, float, float]] = []
        #: (label, later, earlier): a change over time, whose percent base is the earlier value
        self.directed: list[tuple[str, float, float]] = []
        self.ratios: list[tuple[str, float]] = []
        self.changes: list[tuple[str, float]] = []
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
        self.own_baseline = False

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
    for label in (_pspec(panel).get("label"), _pget(panel, "label")):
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


def _fill_trend(pool: _Pool, spec: Mapping[str, Any]) -> None:
    x = spec.get("x")
    xs: list[Any] = list(x) if isinstance(x, Sequence) and not isinstance(x, (str, bytes)) else []
    x_unit = spec.get("x_unit") if isinstance(spec.get("x_unit"), str) else None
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
    centers: list[tuple[str, float]] = []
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
        pool.pairs.append((f"{name} peak vs low", hi, lo))
        pool.pairs.append((f"{name} peak vs last", hi, last))
        pool.pairs.append((f"{name} low vs last", lo, last))
        pool.pairs.append((f"{name} peak vs first", hi, first))
        pool.pairs.append((f"{name} low vs first", lo, first))
        firsts.append((f"{name} first", first))
        lasts.append((f"{name} last", last))
        peaks.append((f"{name} peak", hi))
        centers.append((f"{name} median", median))
        centers.append((f"{name} mean", mean))
        if numeric_x:
            ax, ay = _aligned(xs, seq)
            if len(ax) >= 2:
                pool.series.append((name, ax, ay))
    for group in (firsts, lasts, peaks, centers):
        pool.pairs_of(group)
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


def _fill_relate(pool: _Pool, spec: Mapping[str, Any]) -> None:
    x_unit = spec.get("x_unit") if isinstance(spec.get("x_unit"), str) else ""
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
        running += d
        pool.value(f"{n} step", d)
        pool.value(f"level after {n}", running)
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
        for n, v in items:
            pool.value(n, v)
            if v > 0:
                pool.ratios.append((f"{n} = {_fmt(v)}×", v))
                pool.changes.append((f"{n} = {_fmt(v)}, a {_fmt(100 * abs(1 - v))}% change", 100 * abs(1 - v)))
        pool.pairs_of(items)
        pool.measures.append(items)
        pool.counts.append(("rows", float(len(items))))
        ref = _ref_value(spec)
        if ref is not None:
            pool.value("reference", ref)
            for n, v in items:
                pool.pairs.append((f"{n} vs reference", v, ref))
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
                    pool.changes.append((label, v))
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
            pool.values.append((label, v, unit))
            km = _FACT_KEY_RE.search(before[-24:])
            if km and km.group(1).lower() not in _FACT_KEY_SKIP:
                keyed.setdefault(f"{km.group(1).lower()}|{unit}", []).append(
                    (f"{subject} {km.group(1)}".strip(), -v if signed and m.group("sign") != "+" else v)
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
    pool.own_baseline = kind in {"change", "forest"}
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
    pool.names = list(dict.fromkeys(str(n) for n in names if isinstance(n, str) and n.strip()))
    # Table columns are metrics, not items: they name what a number is, not whose it is.
    columns = set(spec.get("columns") or []) if kind == "table" else set()
    pool.items = [n for n in pool.names if n not in columns]
    words = " ".join(str(_pget(panel, k) or spec.get(k) or "") for k in ("label", "y_label", "x_label", "title"))
    pool.metric_words = {w for w in re.findall(r"[a-z][a-z0-9-]+", words.lower()) if len(w) > 1}
    _fact_quantities(pool, _pfacts(panel))
    return pool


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
_POINTS_TAIL_RE = re.compile(r"\s*(?:percentage[- ]points?|points?|pts?|pp)\b", re.IGNORECASE)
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
    r"^\s+(?P<noun>seeds?|replicates?|triplicates?|duplicates?|runs?|trials?|epochs?|steps?|"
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
            if math.isfinite(val) and (kind == "percent" or val > 1.0):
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
_COARSE_RE = re.compile(r"^\d[\d,]*0(?![\d.])|\d[kK](?!\w)")


def claim_close(claim: float, text: str, candidate: float) -> bool:
    """True when the takeaway's ``claim`` (printed as ``text``) states ``candidate``.

    The match is at the claim's printed precision (:func:`stated_match`: "0.84" is
    0.835..0.845, "91.4%" is 91.35..91.45, "3x" is 2.5..3.5). A claim printed coarsely
    ("1,200 ms", "40", "3k") may also be within 2% of the candidate, since its trailing
    zeros say nothing about precision. No absolute tolerance: the rule scales with the
    number. ``claim_number_mismatch`` uses it; ``mint.check`` should too, so the two agree.
    """
    if not math.isfinite(candidate):
        return False
    if stated_match(claim, text, candidate):
        return True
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
    r"raised|trim|trims|trimmed|slash|slashes|slashed|shave|shaves|shaved|beat|beats|leads|trails)\b"
    r"(?:\s+[\w'-]+){0,3}\s+$",
    re.IGNORECASE,
)
#: "rises from 60% to 72%", "reaches 0.84": the number is a level even after a change verb.
_LEVEL_BEFORE_RE = re.compile(
    r"\b(?:from|to|at|of|is|was|are|were|the|past|reach(?:es|ed)?|hits?|=)\s+(?:about\s+|roughly\s+|nearly\s+)?$",
    re.IGNORECASE,
)
#: "25% more accurate", "a 50% drop": a comparative or change noun after the number makes it a change.
_COMPARATIVE_AFTER_RE = re.compile(
    r"^\s*(?:more|less|fewer|higher|lower|ahead|behind|faster|slower|better|worse|cheaper|"
    r"costlier|larger|smaller|bigger|greater|shorter|longer|drop|decline|decrease|reduction|cut|"
    r"increase|gain|rise|improvement|jump|boost|uplift|lift|speedup|speed-up|slowdown|regression)\b",
    re.IGNORECASE,
)
_BELOW_ABOVE_AFTER_RE = re.compile(r"^\s*(?:above|below)\b", re.IGNORECASE)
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
_SPLIT_HEDGE_RE = re.compile(r"^\s*[%x\N{MULTIPLICATION SIGN}]?\s*(?:[^\s\d(),;:]+\s*)?(?:and|or|to|,|–|-)\s*$")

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


class _Claim:
    __slots__ = ("end", "hedge", "hows", "kind", "of_extreme", "of_item", "raw", "shown", "start", "unit", "val")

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


def _name_spans(text: str, pools: Sequence[_Pool]) -> list[tuple[int, int]]:
    """Where the takeaway quotes an item name that holds a digit ("2 at.%", "W5")."""
    spans: list[tuple[int, int]] = []
    lower = text.lower()
    for pool in pools:
        for name in pool.names:
            n = name.strip().lower()
            if not any(ch.isdigit() for ch in n):
                continue
            for m in re.finditer(re.escape(n), lower):
                spans.append(m.span())
    return spans


def _within(pos: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def _extract_claims(text: str, pools: Sequence[_Pool]) -> list[_Claim]:
    """Every number the takeaway states, typed by the quantity it claims.

    Starts from :func:`claim_numbers` (shared with ``mint.check``), read with each
    panel's unit, and adds the numbers it leaves out that still read as quantities
    ("from 0.71 to 0.84", "3 times", "10 nM" on a "%" panel). A number the engine
    cannot type ("3 domains", "week 5") is kept with ``hows=["any"]``: it is checked
    against everything and reported unverified, never contradicted.
    """
    units = [None, *dict.fromkeys(p.unit for p in pools if p.unit)]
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
    known_units = set(_UNIT_CANON) | set(_SCALE_UNIT_MAP) | {p.unit for p in pools if p.unit}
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
            by_start[start] = _Claim("plain", val, f"{num} {um.group(1)}", start, m.end() + um.end())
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

    claims = sorted(by_start.values(), key=lambda c: c.start)
    prev: _Claim | None = None
    out: list[_Claim] = []
    for c in claims:
        if _within(c.start, names):
            continue  # part of an item name the takeaway quotes
        before, after = text[: c.start], text[c.end :]
        for hedge, rx in (("approx", _HEDGE_BEFORE_RE), ("lower", _LOWER_BOUND_RE), ("upper", _UPPER_BOUND_RE)):
            hm = rx.search(before)
            if hm:
                c.hedge, c.shown = hedge, text[hm.start() : c.end]
                break
        else:
            if prev is not None and prev.hedge and _SPLIT_HEDGE_RE.match(text[prev.end : c.start]):
                c.hedge = prev.hedge  # "near 18 ms and 44 ms"
        if not c.hows:
            change = bool(
                _BY_CUE_RE.search(before)
                or (_CHANGE_VERB_RE.search(before) and not _LEVEL_BEFORE_RE.search(before))
                or _COMPARATIVE_AFTER_RE.match(after)
            )
            of_m = _OF_AFTER_RE.match(after)
            if c.kind == "plain" and (
                _COUNT_BEFORE_RE.search(before) or _COUNT_AFTER_RE.match(after) or _INDEX_BEFORE_RE.search(before)
            ):
                c.hows = ["any"]
            elif c.kind == "fold" or _RATIO_CUE_RE.search(before):
                c.hows = ["ratio"]
            elif c.kind == "points":
                c.hows = ["difference"]
            elif c.kind == "percent" and _OF_EXTREME_RE.match(after):
                c.of_extreme = "hi" if _OF_EXTREME_RE.match(after).group("hi") else "lo"
                c.hows = ["of_extreme"]
            elif c.kind == "percent":
                if change:
                    c.hows = ["relative", "difference"]
                elif of_m:
                    # "85% of baseline" is a ratio to an item; "45% of revenue" a share
                    tail = after[of_m.end() :].lower()
                    c.of_item = any(n and tail.startswith(n) for n in item_names)
                    c.hows = ["share", "value", "relative"] if c.of_item else ["share", "value"]
                else:
                    c.hows = ["value", "relative", "difference", "share"]
            elif change or _BELOW_ABOVE_AFTER_RE.match(after):
                c.hows = ["difference"]
            else:
                c.hows = ["value", "difference"]
        out.append(c)
        prev = c
    return out


def _unit_factors(claim: _Claim, unit: str | None, pool: _Pool) -> list[float]:
    """Factors that put a data value in ``unit`` into the claim's unit."""
    if claim.unit:
        if not unit:
            return []
        f = unit_scale_factor(unit, claim.unit)
        return [f] if f is not None else []
    factors = [1.0]
    if unit in _SCALE_UNIT_MAP:
        f = unit_scale_factor(unit, "")
        if f is not None:
            factors.append(f)
    if pool.pct_ok and claim.kind == "plain" and 0 < claim.val <= 1:
        factors.append(0.01)
    return factors


def _derive(pool: _Pool, how: str, claim: _Claim, others: Sequence[float]) -> list[tuple[str, float]]:
    """``(label, value)`` candidates for ``claim`` read as ``how`` from one panel."""
    out: list[tuple[str, float]] = []
    pct = claim.kind == "percent"
    ratio_unit = (pool.unit or "").strip().lower() in _RATIO_UNITS
    if how == "value":
        for label, v, unit in pool.values:
            a = abs(v)
            if pct:
                if pool.pct_ok or not unit:
                    out.append((f"{label} = {_fmt(v)}{'%' if pool.pct_ok else ''}", a))
                if a <= 1:
                    out.append((f"{label} = {_fmt(v)} ({_fmt(100 * a)}%)", 100 * a))
                continue
            for f in _unit_factors(claim, unit, pool):
                suffix = f" ({_fmt(a * f)} {claim.unit})" if claim.unit and f != 1 else ""
                out.append((f"{label} = {_fmt(v)}{suffix}", a * f))
            if not claim.unit and a <= 1 and not pool.pct_ok and claim.kind == "plain":
                out.append((f"{label} = {_fmt(v)} ({_fmt(100 * a)} points)", 100 * a))
        if pct or not claim.unit:
            out.extend((f"{label}: {_fmt(v)}%", v) for label, v in pool.pct_values)
        for name, xs, ys in pool.series:
            for y in others:
                for level in {y, y / 100.0}:
                    for i in range(len(ys) - 1):
                        y0, y1 = ys[i] - level, ys[i + 1] - level
                        if y0 == 0 or y0 * y1 < 0:
                            xc = xs[i] + (xs[i + 1] - xs[i]) * (0 if y0 == 0 else y0 / (y0 - y1))
                            out.append((f"{name} crosses {_fmt(level)} at x = {_fmt(xc)}", abs(xc)))
    elif how == "difference":
        for label, a, b in (*pool.pairs, *pool.directed):
            d = abs(a - b)
            frac = abs(a) <= 1 and abs(b) <= 1
            if pct or claim.kind == "points":
                if pool.pct_ok or not pool.unit or claim.kind == "points":
                    out.append((f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(d)} points", d))
                if frac and not pool.pct_ok:
                    out.append((f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(100 * d)} points", 100 * d))
                continue
            for f in _unit_factors(claim, pool.unit, pool):
                suffix = f" ({_fmt(d * f)} {claim.unit})" if claim.unit and f != 1 else ""
                out.append((f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(d)}{suffix}", d * f))
            if frac and not pool.pct_ok and not claim.unit:
                out.append((f"{label}: {_fmt(max(a, b))} − {_fmt(min(a, b))} = {_fmt(100 * d)} points", 100 * d))
        if not claim.unit:  # stated differences carry no unit: "10 nM" is not "−30 points"
            out.extend((f"{label}: {_fmt(v)}", v) for label, v in pool.diffs)
    elif how == "ratio":
        for label, a, b in (*pool.pairs, *pool.directed):
            if a * b > 0:
                r = max(abs(a), abs(b)) / min(abs(a), abs(b))
                out.append((f"{label}: {_fmt(r)}×", r))
        out.extend((f"{label}: {_fmt(v)}×", v) for label, v in pool.ratios)
        if ratio_unit:
            for label, v, _ in pool.values:
                if v > 0:
                    out.append((f"{label} = {_fmt(v)}×", v))
                    out.append((f"{label} = {_fmt(v)}× ({_fmt(1 / v)}× lower)", 1 / v))
    elif how == "relative":
        for label, a, b in pool.pairs:
            for base, other in ((b, a), (a, b)):
                if base != 0:
                    out.append((f"{label}: {_fmt(100 * abs(a - b) / abs(base))}% change", 100 * abs(a - b) / abs(base)))
                    if claim.of_item:  # "85% of baseline"
                        out.append((f"{label}: {_fmt(100 * abs(other) / abs(base))}%", 100 * abs(other) / abs(base)))
        for label, later, earlier in pool.directed:
            if earlier != 0:
                change = 100 * abs(later - earlier) / abs(earlier)
                out.append((f"{label}: {_fmt(earlier)} → {_fmt(later)}, {_fmt(change)}% change", change))
                if claim.of_item:
                    out.append((f"{label}: {_fmt(100 * abs(later) / abs(earlier))}%", 100 * abs(later) / abs(earlier)))
        out.extend((f"{label}: {_fmt(v)}% change", v) for label, v in pool.changes)
    elif how == "share":
        out.extend((f"{label} = {_fmt(v)}%", v) for label, v in pool.shares)
        out.extend((f"{label}: {_fmt(v)}%", v) for label, v in pool.pct_values)
        for name, nums in pool.samples:
            n = len(nums)
            for t in others:
                above = sum(v > t for v in nums)
                below = sum(v < t for v in nums)
                out.append((f"{name}: {_fmt(100 * above / n)}% above {_fmt(t)}", 100 * above / n))
                out.append((f"{name}: {_fmt(100 * below / n)}% below {_fmt(t)}", 100 * below / n))
    elif how == "of_extreme":
        for items in pool.measures:
            pos = [(n, v) for n, v in items if v > 0]
            if len(pos) < 2:
                continue
            ref_n, ref_v = (max if claim.of_extreme == "hi" else min)(pos, key=lambda nv: nv[1])
            for n, v in pos:
                pct = 100.0 * v / ref_v
                out.append((f"{n} = {_fmt(v)}, {_fmt(pct)}% of {ref_n} ({_fmt(ref_v)})", pct))
    elif how == "count":
        out.extend((f"{label}: {_fmt(v)}", v) for label, v in pool.counts)
        for name in pool.names:
            out.extend((f"{name!r}", float(n)) for n in re.findall(r"\d+(?:\.\d+)?", name))
    return out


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
    "median": re.compile(r"\b(?:median|p50)\b", re.IGNORECASE),
    "mean": re.compile(r"\b(?:mean|average|avg)\b", re.IGNORECASE),
    "max": re.compile(r"\b(?:peak|peaks|max|maximum|highest)\b", re.IGNORECASE),
    "min": re.compile(r"\b(?:low|min|minimum|lowest|bottoms?)\b", re.IGNORECASE),
}
#: Where a clause ends, for binding a number to the items named beside it.
_CLAUSE_BREAK_RE = re.compile(r"[;:]|,\s|\s(?:and|but|while|whereas)\s", re.IGNORECASE)


def _name_rx(name: str) -> re.Pattern[str]:
    """Matches an item name as a word; a one-word name also as a prefix ("val" in "Validation")."""
    flags = re.IGNORECASE if len(name) >= 3 else 0
    tail = r"[a-z]*(?![\w-])" if len(name) >= 3 and name.isalpha() else r"(?![\w-])"
    return re.compile(rf"(?<![\w-]){re.escape(name)}{tail}", flags)


def _bind(claim: _Claim, text: str, name_rxs: Sequence[re.Pattern[str]], claims: Sequence[_Claim]) -> Any:
    """A filter keeping candidates consistent with the items named beside the claim.

    "large improves on small by 9 points" may not be matched by large vs baseline: a
    candidate that names items must name one the clause names, and a difference, ratio
    or change must name two when the clause names two. Where each item has its own
    baseline (``change``: before to after; ``forest``: against the reference), a change
    claim naming one item is not matched by a pair with another item, and a share of
    several parts needs the takeaway to name them all. A takeaway that names a summary
    statistic ("median") is not matched by a computed candidate of another ("mean"). Candidates naming no item ("top 3
    together") always pass, as do all when the clause names none.
    With several numbers in a clause, each gets the names nearer to it than to the others.
    """
    lo = max([0, *(m.end() for m in _CLAUSE_BREAK_RE.finditer(text) if m.end() <= claim.start)])
    ends = [m.start() for m in _CLAUSE_BREAK_RE.finditer(text) if m.start() >= claim.end]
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
    in_text = {rx.pattern for rx in name_rxs if rx.search(text)}
    stats = {fam for fam, rx in _STAT_FAMILIES.items() if rx.search(text)}

    def keep(how: str, label: str, pool: _Pool) -> bool:
        if stats and not label.startswith('"'):
            in_stat = {fam for fam, rx in _STAT_FAMILIES.items() if rx.search(label)}
            if in_stat and not in_stat & stats:
                return False  # "median 12 ms" is not matched by the mean
        if not named:
            return True
        in_label = {rx.pattern for rx in name_rxs if rx.search(label)}
        if not in_label:
            return True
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
    and one-sided for a bound."""
    if claim_close(claim.val, claim.raw, candidate):
        return True
    c = abs(candidate)
    if claim.hedge == "approx":
        return c > 0 and abs(c - claim.val) <= HEDGED_TOLERANCE * c
    if claim.hedge == "lower":
        return c >= claim.val * 0.98 or stated_match(claim.val, claim.raw, c)
    if claim.hedge == "upper":
        return c <= claim.val * 1.02 or stated_match(claim.val, claim.raw, c)
    return False


def _closest(claim: _Claim, cands: Sequence[tuple[str, float]], text: str) -> str:
    """The candidate nearest the claim, preferring one that names what the takeaway names."""
    words = set(re.findall(r"[a-z][a-z0-9-]{1,}", text.lower()))

    def named(label: str) -> int:
        return sum(1 for w in set(re.findall(r"[a-z][a-z0-9-]{1,}", label.lower())) if w in words)

    pool = [(lb, v) for lb, v in cands if math.isfinite(v) and v > 0] or list(cands)
    # Computed candidates name one quantity; a fact's text names many, so it is a fallback.
    pool = [(lb, v) for lb, v in pool if not lb.startswith('"')] or pool
    best = max(named(lb) for lb, _ in pool)
    pool = [(lb, v) for lb, v in pool if named(lb) == best]
    if claim.val > 0:
        label, _ = min(pool, key=lambda lv: abs(math.log(lv[1] / claim.val)) if lv[1] > 0 else math.inf)
    else:
        label, _ = min(pool, key=lambda lv: abs(lv[1]))
    return label


def _check_number_mismatch(takeaway: str, panels: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``claim_number_mismatch`` for numbers the data contradicts; ``claim_number_unverified``
    for numbers it can neither confirm nor refute.

    A number is contradicted when it is unhedged, its kind is known (value, difference,
    ratio, percent change or share), the panels offer candidates of that kind, and none
    matches by :func:`claim_close` (printed precision; 2% for a coarsely printed number).
    That issue is an error and blocks ``ship``; its message names the closest true value
    of the same kind. A hedged number ("about", "~", "nearly") may be off by
    :data:`HEDGED_TOLERANCE` and a bound ("over 40%") is checked one-sided; missing even
    that is a warning that does not block. A number of unknown kind, or with no
    candidates, or beside a ``custom`` panel the audit cannot read, is unverified.
    """
    if not panels:
        return []
    text = re.sub(r"[~≈]\s*", "about ", takeaway)
    pools = [_panel_pool(p) for p in panels.values()]
    cross = _cross_panel_pool(pools)
    if cross is not None:
        pools.append(cross)
    claims = _extract_claims(text, pools)
    if not claims:
        return []
    opaque = any(p.opaque for p in pools)
    others = [c.val for c in claims]
    name_rxs = [_name_rx(n) for n in dict.fromkeys(n for p in pools for n in p.items) if len(n) <= 60]
    issues: list[dict[str, Any]] = []
    unverified: list[str] = []
    for claim in claims:
        hows = ["value", "difference", "ratio", "relative", "share", "count"] if claim.hows == ["any"] else claim.hows
        keep = _bind(claim, text, name_rxs, claims) if claim.hows != ["any"] else (lambda how, label, pool: True)
        cands = [
            cand
            for how in hows
            for pool in pools
            for cand in _derive(pool, how, claim, [o for o in others if o != claim.val])
            if keep(how, cand[0], pool)
        ]
        if any(_matches(claim, v) for _, v in cands):
            continue
        if claim.hows == ["any"] or not cands or opaque:
            unverified.append(claim.raw)
            continue
        kind_name = " or ".join(dict.fromkeys(_HOW_NAMES[h] for h in claim.hows))
        closest = _closest(claim, cands, text)
        if claim.hedge is None:
            issues.append(
                _advisory(
                    "claim_number_mismatch",
                    f"Takeaway says {claim.raw!r}, but no {kind_name} in the data matches it "
                    f"at its printed precision; the closest is {closest}.",
                    "Correct the number to what the data shows (summary['panels'][...]['facts'] "
                    "lists the computed values); a number from outside this figure belongs in note=.",
                    severity="error",
                    blocks_ship=True,
                )
            )
        else:
            allowed = (
                f"within {round(HEDGED_TOLERANCE * 100)}% for a hedged number"
                if claim.hedge == "approx"
                else "as a bound"
            )
            issues.append(
                _advisory(
                    "claim_number_mismatch",
                    f"Takeaway says {claim.shown!r}, but no {kind_name} in the data matches it {allowed}; "
                    f"the closest is {closest}.",
                    "Check the number against summary['panels'][...]['facts'] and state the value "
                    "the data shows; a number from outside this figure belongs in note=.",
                )
            )
    if unverified:
        listed = ", ".join(repr(u) for u in dict.fromkeys(unverified))
        issues.append(
            _advisory(
                "claim_number_unverified",
                f"Takeaway cites {listed}, which the audit could not check against the panel data "
                "(unknown kind of quantity, or nothing of that kind is plotted).",
                "Make sure each number is right; if it comes from outside this figure, say so in note=.",
            )
        )
    return issues


def audit_epistemic(takeaway: str, panels: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Check ``takeaway`` against ``panels``; every issue carries ``blocks_ship``.

    - ``claim_number_mismatch``: a number the data contradicts. Unhedged, it is an
      ``error`` with ``blocks_ship=True``; hedged or a bound, a ``warning`` that does not
      block. See :func:`_check_number_mismatch` for the rule.
    - ``claim_number_unverified``: numbers the audit could not check (advisory).
    - ``claim_overstates_uncertainty``: strong certainty wording in ``takeaway`` paired
      with overlapping intervals or small-n rough-estimate warnings (advisory).
    """
    if not isinstance(takeaway, str) or not takeaway.strip() or not panels:
        return []
    issues: list[dict[str, Any]] = []
    issues.extend(_check_overstates_uncertainty(takeaway, panels))
    issues.extend(_check_number_mismatch(takeaway, panels))
    return issues


__all__ = [
    "audit_epistemic",
    "build_narrative",
]
