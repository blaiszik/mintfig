"""The statistics a journal legend has to state, in NumPy alone (mintfig has no SciPy dependency).

Two-sided tests throughout. Every result carries the name a legend uses for it, so a drawn
P value is never separated from the test that produced it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "Test",
    "compare_groups",
    "format_p",
    "hill_fit",
    "holm",
    "kaplan_meier",
    "kde",
    "linear_fit",
    "linkage_order",
    "log_rank",
    "mean_interval",
    "t_ppf",
]


# --------------------------------------------------------------------------- #
# Distribution functions
# --------------------------------------------------------------------------- #


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf2(t: float, df: float) -> float:
    """Two-sided P value of Student's t."""
    if not math.isfinite(t) or df <= 0:
        return 0.0 if math.isinf(t) else math.nan
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(q: float, df: float) -> float:
    """Quantile of Student's t by bisection on the two-sided tail."""
    if df <= 0 or not 0.5 < q < 1.0:
        return math.nan
    target = 2.0 * (1.0 - q)
    lo, hi = 0.0, 2.0
    while t_sf2(hi, df) > target:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if t_sf2(mid, df) > target else (lo, mid)
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def norm_sf2(z: float) -> float:
    """Two-sided P value of a standard normal."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of chi-squared (regularised upper incomplete gamma)."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    log_front = a * math.log(z) - z - math.lgamma(a)
    if z < a + 1.0:
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1.0
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(log_front))
    tiny = 1e-300
    b = z + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h * math.exp(log_front)


# --------------------------------------------------------------------------- #
# Tests between groups
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Test:
    """One comparison: the P value, and the words a legend needs beside it."""

    a: str
    b: str
    p: float
    name: str
    statistic: float
    df: float | None = None
    p_raw: float | None = None
    corrected: str | None = None

    @property
    def described(self) -> str:
        return f"{self.name} with {self.corrected} correction" if self.corrected else self.name


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    na, nb = a.size, b.size
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se2 = va + vb
    if se2 <= 0:
        same = a.mean() == b.mean()
        return (0.0 if same else math.inf), float(na + nb - 2), (1.0 if same else 0.0)
    t = float((a.mean() - b.mean()) / math.sqrt(se2))
    df = float(se2**2 / (va**2 / (na - 1) + vb**2 / (nb - 1)))
    return t, df, t_sf2(t, df)


def paired_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    d = a - b
    sd = d.std(ddof=1)
    if sd == 0:
        same = d.mean() == 0
        return (0.0 if same else math.inf), float(d.size - 1), (1.0 if same else 0.0)
    t = float(d.mean() / (sd / math.sqrt(d.size)))
    return t, float(d.size - 1), t_sf2(t, d.size - 1)


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties shared."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, float)
    srt = values[order]
    i = 0
    while i < srt.size:
        j = i
        while j + 1 < srt.size and srt[j + 1] == srt[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def mann_whitney(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """U and its two-sided P: exact without ties up to 20 per group, else the tie-corrected
    normal approximation with a continuity correction."""
    na, nb = a.size, b.size
    both = np.concatenate([a, b])
    ranks = _ranks(both)
    u = float(ranks[:na].sum() - na * (na + 1) / 2.0)
    _, counts = np.unique(both, return_counts=True)
    if counts.max() == 1 and na <= 20 and nb <= 20:
        # Number of ways to reach each U: a partition count by dynamic programming.
        ways = np.zeros((na + 1, na * nb + 1))
        ways[0, 0] = 1.0
        for j in range(1, na + nb + 1):
            for i in range(min(j, na), 0, -1):
                shift = j - i
                if shift > nb:
                    continue
                ways[i, shift:] += ways[i - 1, : ways.shape[1] - shift]
        dist = ways[na] / ways[na].sum()
        tail = min(u, na * nb - u)
        return u, float(min(1.0, 2.0 * dist[: int(tail) + 1].sum()))
    n = na + nb
    tie = float(((counts**3 - counts).sum()) / (n * (n - 1))) if n > 1 else 0.0
    sigma = math.sqrt(na * nb / 12.0 * ((n + 1) - tie))
    if sigma == 0:
        return u, 1.0
    z = max(0.0, abs(u - na * nb / 2.0) - 0.5) / sigma
    return u, norm_sf2(z)


def holm(ps: Sequence[float]) -> list[float]:
    """Holm step-down adjusted P values, in the order given."""
    order = np.argsort(ps)
    m = len(ps)
    out = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[idx]))
        out[int(idx)] = running
    return out


_TEST_NAMES = {
    "welch": "two-sided Welch’s t-test",
    "mannwhitney": "two-sided Mann–Whitney U test",
    "paired": "two-sided paired t-test",
}
TESTS = tuple(_TEST_NAMES)


def compare_groups(
    groups: dict[str, np.ndarray], pairs: Sequence[tuple[str, str]], test: str = "welch"
) -> list[Test]:
    """Test every pair; more than one pair is Holm corrected, and the result says so."""
    raw: list[tuple[float, float | None, float]] = []
    for a, b in pairs:
        va, vb = groups[a], groups[b]
        if test == "welch":
            stat, df, p = welch_t(va, vb)
        elif test == "paired":
            if va.size != vb.size:
                raise ValueError(f"a paired test needs equal group sizes; {a} has {va.size} and {b} has {vb.size}")
            stat, df, p = paired_t(va, vb)
        elif test == "mannwhitney":
            stat, p = mann_whitney(va, vb)
            df = None
        else:
            raise ValueError(f"unknown test {test!r}; use one of {', '.join(TESTS)}")
        raw.append((stat, df, p))
    many = len(raw) > 1
    adjusted = holm([r[2] for r in raw]) if many else [r[2] for r in raw]
    return [
        Test(a, b, p_adj, _TEST_NAMES[test], stat, df, p_raw=p, corrected="Holm" if many else None)
        for (a, b), (stat, df, p), p_adj in zip(pairs, raw, adjusted, strict=True)
    ]


_SUPER = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def format_p(p: float, *, math_text: bool = False) -> str:
    """An exact P value as journals print it: ``P = 0.013``, ``P = 2.1 × 10⁻⁶``."""
    sym = r"$\mathit{P}$" if math_text else "P"

    def power(exp: int) -> str:
        return f"10$^{{{exp}}}$".replace("-", "−") if math_text else f"10{str(exp).translate(_SUPER)}"

    if not math.isfinite(p):
        return f"{sym} n/a"
    if p < 1e-15:
        return f"{sym} < {power(-15)}"
    if p < 0.001:
        exp = math.floor(math.log10(p))
        mant = p / 10**exp
        if round(mant, 1) >= 10.0:
            mant, exp = 1.0, exp + 1
        return f"{sym} = {mant:.1f} × {power(exp)}"
    if p >= 0.995:
        return f"{sym} > 0.99"
    return f"{sym} = {p:.3f}" if p < 0.1 else f"{sym} = {p:.2f}"


# --------------------------------------------------------------------------- #
# Estimates and curves
# --------------------------------------------------------------------------- #

INTERVALS = {
    "ci95": "95% confidence intervals",
    "sd": "s.d.",
    "sem": "s.e.m.",
}


def mean_interval(values: np.ndarray, kind: str = "ci95") -> tuple[float, float, float]:
    """Mean with the lower and upper end of the named interval."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    m = float(v.mean()) if v.size else math.nan
    if v.size < 2:
        return m, m, m
    sd = float(v.std(ddof=1))
    if kind == "sd":
        half = sd
    elif kind == "sem":
        half = sd / math.sqrt(v.size)
    elif kind == "ci95":
        half = t_ppf(0.975, v.size - 1) * sd / math.sqrt(v.size)
    else:
        raise ValueError(f"unknown interval {kind!r}; use one of {', '.join(INTERVALS)}")
    return m, m - half, m + half


def kde(values: np.ndarray, grid: np.ndarray, bandwidth: float | None = None) -> np.ndarray:
    """Gaussian kernel density with Silverman's rule on the smaller of s.d. and IQR/1.34."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if bandwidth is None:
        q75, q25 = np.percentile(v, [75, 25])
        spreads = [s for s in (v.std(ddof=1) if v.size > 1 else 0.0, (q75 - q25) / 1.349) if s > 0]
        spread = min(spreads) if spreads else (np.ptp(grid) or 1.0) / 20.0
        bandwidth = 0.9 * spread * v.size ** (-0.2)
    out = np.zeros_like(grid, float)
    for chunk in np.array_split(v, max(1, v.size // 2000)):
        z = (grid[:, None] - chunk[None, :]) / bandwidth
        out += np.exp(-0.5 * z * z).sum(axis=1)
    return out / (v.size * bandwidth * math.sqrt(2 * math.pi))


@dataclass(frozen=True)
class LinearFit:
    slope: float
    intercept: float
    r: float
    p: float
    n: int
    _xm: float
    _sxx: float
    _s: float

    def line(self, x: np.ndarray) -> np.ndarray:
        return self.slope * x + self.intercept

    def band(self, x: np.ndarray, q: float = 0.975) -> tuple[np.ndarray, np.ndarray]:
        """95% confidence band of the fitted mean."""
        half = t_ppf(q, self.n - 2) * self._s * np.sqrt(1.0 / self.n + (x - self._xm) ** 2 / self._sxx)
        y = self.line(x)
        return y - half, y + half


def linear_fit(x: np.ndarray, y: np.ndarray) -> LinearFit | None:
    """Least squares with Pearson's r and its two-sided P; None when a slope is undefined."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    sxx = float(((x - x.mean()) ** 2).sum()) if n else 0.0
    if n < 3 or sxx <= 0:
        return None
    slope = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    intercept = float(y.mean() - slope * x.mean())
    syy = float(((y - y.mean()) ** 2).sum())
    r = 0.0 if syy <= 0 else slope * math.sqrt(sxx / syy)
    r = max(-1.0, min(1.0, r))
    resid = y - (slope * x + intercept)
    s = math.sqrt(float((resid**2).sum()) / (n - 2))
    t = math.inf if abs(r) >= 1.0 else r * math.sqrt((n - 2) / (1 - r * r))
    return LinearFit(slope, intercept, r, t_sf2(t, n - 2), n, float(x.mean()), sxx, s)


@dataclass(frozen=True)
class SurvivalCurve:
    time: np.ndarray
    survival: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    censored: np.ndarray
    n: int
    events: int

    @property
    def median(self) -> float | None:
        below = np.nonzero(self.survival <= 0.5)[0]
        return float(self.time[below[0]]) if below.size else None

    def at(self, t: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.time, t, side="right") - 1
        return self.survival[np.clip(idx, 0, None)]


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> SurvivalCurve:
    """Kaplan–Meier estimate with log–log 95% confidence limits (Greenwood variance)."""
    time = np.asarray(time, float)
    event = np.asarray(event, float) > 0
    ts, s, lo, hi = [0.0], [1.0], [1.0], [1.0]
    surv, green = 1.0, 0.0
    for t in np.unique(time[event]):
        at_risk = int((time >= t).sum())
        d = int((event & (time == t)).sum())
        surv *= 1.0 - d / at_risk
        green += d / (at_risk * (at_risk - d)) if at_risk > d else math.inf
        ts.append(float(t))
        s.append(surv)
        if 0 < surv < 1 and math.isfinite(green):
            se = math.sqrt(green) / abs(math.log(surv))
            lo.append(surv ** math.exp(1.959964 * se))
            hi.append(surv ** math.exp(-1.959964 * se))
        else:
            lo.append(lo[-1] if surv > 0 else 0.0)
            hi.append(hi[-1])
    end = float(time.max())
    if end > ts[-1]:
        ts.append(end)
        s.append(s[-1])
        lo.append(lo[-1])
        hi.append(hi[-1])
    return SurvivalCurve(
        np.array(ts), np.array(s), np.array(lo), np.array(hi),
        np.sort(time[~event]), int(time.size), int(event.sum()),
    )  # fmt: skip


def log_rank(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> dict[str, Any]:
    """Log-rank test across groups; two groups also get the Peto one-step hazard ratio."""
    names = list(dict.fromkeys(group.tolist()))
    k = len(names)
    ev = np.asarray(event, float) > 0
    o_minus_e = np.zeros(k)
    cov = np.zeros((k, k))
    for t in np.unique(time[ev]):
        risk = np.array([((time >= t) & (group == g)).sum() for g in names], float)
        died = np.array([(ev & (time == t) & (group == g)).sum() for g in names], float)
        n, d = risk.sum(), died.sum()
        o_minus_e += died - d * risk / n
        if n > 1:
            f = d * (n - d) / (n - 1)
            cov += f * (np.diag(risk / n) - np.outer(risk, risk) / n**2)
    sub = cov[:-1, :-1]
    z = o_minus_e[:-1]
    chi2 = float(z @ np.linalg.pinv(sub) @ z)
    out: dict[str, Any] = {"chi2": chi2, "df": k - 1, "p": chi2_sf(chi2, k - 1), "groups": names}
    if k == 2 and cov[1, 1] > 0:
        log_hr, se = o_minus_e[1] / cov[1, 1], 1.0 / math.sqrt(cov[1, 1])
        out["hr"] = tuple(math.exp(log_hr + d * se) for d in (0.0, -1.959964, 1.959964))
        out["hr_of"] = (names[1], names[0])
    return out


@dataclass(frozen=True)
class HillFit:
    bottom: float
    top: float
    ec50: float
    slope: float
    log_ec50_se: float
    n: int

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.bottom + (self.top - self.bottom) / (1.0 + (self.ec50 / np.asarray(x, float)) ** self.slope)

    @property
    def interval(self) -> tuple[float, float]:
        half = t_ppf(0.975, max(1, self.n - 4)) * self.log_ec50_se
        c = math.log10(self.ec50)
        return 10 ** (c - half), 10 ** (c + half)


def hill_fit(x: np.ndarray, y: np.ndarray) -> HillFit | None:
    """Four-parameter logistic fit by Levenberg–Marquardt in log10 dose; None if it diverges."""
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    lx, y = np.log10(x[ok]), y[ok]
    if lx.size < 5 or np.ptp(lx) == 0:
        return None

    def model(p: np.ndarray) -> np.ndarray:
        return p[0] + (p[1] - p[0]) / (1.0 + 10.0 ** np.clip((p[2] - lx) * p[3], -60, 60))

    def jac(p: np.ndarray) -> np.ndarray:
        cols = []
        for i in range(4):
            h = 1e-6 * max(1.0, abs(p[i]))
            q, r = p.copy(), p.copy()
            q[i] += h
            r[i] -= h
            cols.append((model(q) - model(r)) / (2 * h))
        return np.stack(cols, axis=1)

    order = np.argsort(lx)
    k = max(1, lx.size // 6)
    low, high = float(y[order[:k]].mean()), float(y[order[-k:]].mean())
    best: tuple[float, np.ndarray] | None = None
    for mid in np.percentile(lx, [30, 50, 70]):
        p = np.array([low, high, mid, 1.0])
        lam = 1e-2
        sse = float(((y - model(p)) ** 2).sum())
        for _ in range(300):
            j = jac(p)
            a = j.T @ j
            step = np.linalg.pinv(a + lam * np.diag(np.diag(a) + 1e-12)) @ (j.T @ (y - model(p)))
            trial = p + step
            trial[3] = np.clip(trial[3], 0.05, 12.0)
            new = float(((y - model(trial)) ** 2).sum())
            if new < sse:
                done = sse - new < 1e-12 * max(sse, 1e-30)
                p, sse, lam = trial, new, max(lam / 5.0, 1e-9)
                if done:
                    break
            else:
                lam *= 4.0
                if lam > 1e10:
                    break
        if best is None or sse < best[0]:
            best = (sse, p)
    assert best is not None
    sse, p = best
    if not (np.isfinite(p).all() and lx.min() - 2 < p[2] < lx.max() + 2):
        return None
    dof = max(1, lx.size - 4)
    j = jac(p)
    cov = np.linalg.pinv(j.T @ j) * (sse / dof)
    return HillFit(float(p[0]), float(p[1]), 10 ** float(p[2]), float(p[3]), math.sqrt(max(0.0, cov[2, 2])), lx.size)


# --------------------------------------------------------------------------- #
# Hierarchical clustering
# --------------------------------------------------------------------------- #


def linkage_order(matrix: np.ndarray, metric: str = "correlation") -> tuple[list[int], list[tuple[float, float, float, float]]]:
    """Average-linkage clustering of rows.

    Returns the leaf order and the dendrogram as ``(left, right, height, ...)`` joins in leaf
    coordinates: each join is ``(x_left, x_right, h_left, h_right)`` followed by its own
    height, packed as ``(x_left, x_right, h_left, h_right, h)``. Heights are scaled to 0..1.
    """
    m = np.where(np.isfinite(matrix), matrix, np.nan)
    m = np.where(np.isnan(m), np.nanmean(m), m).astype(float)
    n = m.shape[0]
    if n < 2:
        return list(range(n)), []
    if metric == "correlation" and m.shape[1] > 2:
        c = m - m.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(c, axis=1)
        if (norm > 0).all():
            c /= norm[:, None]
            d = 1.0 - np.clip(c @ c.T, -1, 1)
        else:
            metric = "euclidean"
    if metric != "correlation" or m.shape[1] <= 2:
        sq = (m**2).sum(axis=1)
        d = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * m @ m.T, 0.0))
    d = d.copy()
    np.fill_diagonal(d, np.inf)
    size = np.ones(n)
    active = np.ones(n, bool)
    trees: list[Any] = list(range(n))
    heights = [0.0] * n
    level = m.mean(axis=1)
    for _ in range(n - 1):
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        h = float(d[i, j])
        # The lower-mean branch goes first, so the ordered matrix reads low to high.
        first, second = (i, j) if level[i] <= level[j] else (j, i)
        trees[i] = (trees[first], trees[second], heights[first], heights[second], h)
        level[i] = (level[i] * size[i] + level[j] * size[j]) / (size[i] + size[j])
        merged = (d[i] * size[i] + d[j] * size[j]) / (size[i] + size[j])
        size[i] += size[j]
        d[i], d[:, i] = merged, merged
        d[i, i] = np.inf
        d[j], d[:, j] = np.inf, np.inf
        active[j] = False
        heights[i] = h
    root = trees[int(np.nonzero(active)[0][0])]

    order: list[int] = []
    joins: list[tuple[float, ...]] = []

    def leaves(node: Any) -> None:
        stack = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, tuple):
                stack.extend((cur[1], cur[0]))
            else:
                order.append(cur)

    leaves(root)
    at = {leaf: k for k, leaf in enumerate(order)}
    done: dict[int, float] = {}
    stack: list[tuple[Any, bool]] = [(root, False)]
    while stack:
        node, seen = stack.pop()
        if not isinstance(node, tuple):
            continue
        if not seen:
            stack.extend([(node, True), (node[0], False), (node[1], False)])
            continue
        xs = [done[id(c)] if isinstance(c, tuple) else float(at[c]) for c in node[:2]]
        joins.append((xs[0], xs[1], node[2], node[3], node[4]))
        done[id(node)] = 0.5 * (xs[0] + xs[1])
    top = max((j[4] for j in joins), default=1.0) or 1.0
    return order, [(j[0], j[1], j[2] / top, j[3] / top, j[4] / top) for j in joins]
