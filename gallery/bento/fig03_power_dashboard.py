"""Launch dashboard: a big number, an isometric hero, and six cards that each make one point.

Use it when readers will study the page: every card has a sentence for a title, one accent
gradient means "the subject", and gray always means "the comparison".
"""

from __future__ import annotations

import math
from collections import defaultdict

from iconic._common import credit, rows
from matplotlib.patches import Circle, Polygon

from ._board import PX, Board, Tile, iso, ramp

STEM = "03_power_dashboard"
TODAY, YEAR_AGO = "2026-12-21", "2025-12-21"
SEA = ("#2FE0C2", "#38A6EE", "#2C5FDB")
BLUE, GRAY, PALE = "#2C62DB", "#5F6168", "#EEF0F3"
STEPS = (("2023", "2023-12-31"), ("2024", "2024-12-31"), ("2025", "2025-12-31"), ("Today", TODAY))


def build() -> dict:
    timeline = defaultdict(list)
    for r in sorted(rows("ai_data_centers.csv"), key=lambda r: r["date"]):
        timeline[r["site"]].append((r["date"], float(r["power_mw"]), r["owner"], r["country"] == "United States"))

    def at(day: str) -> dict[str, tuple]:
        """Each site's latest step on ``day``: megawatts, owner, in the US."""
        past = {s: [p for p in t if p[0] <= day] for s, t in timeline.items()}
        return {s: p[-1][1:] for s, p in past.items() if p and p[-1][1] > 0}

    def gw(day: str, keep=lambda v: True) -> float:
        return sum(v[0] for v in at(day).values() if keep(v)) / 1000

    now, total, plan = at(TODAY), gw(TODAY), gw("2099-01-01")
    end = max(d for t in timeline.values() for d, *_ in t)[:4]
    home, away = (lambda v: v[2]), (lambda v: not v[2])

    b = Board(cols=20, rows=12, ground="#FAFBFC", tile="#FFFFFF", ink="#14161A", muted="#63666D", edge="#E6E8EC",
              radius=20, height=1400)

    def card(place: tuple, title: str, note: str) -> Tile:
        t = b.tile(*place)
        b.text(t.x + 26, t.y + 44, title, 28, weight="semibold", within=t)
        b.text(t.x + 26, t.y + 73, note, 19, b.muted, within=t)
        return t

    # --- hero: the number, and every running site as a block ---------------------------------
    t = b.tile(0, 0, 20, 6)
    left = t.x + 34
    b.text(left, t.y + 88, "AI data centers", 70, weight="bold", within=t)
    b.text(left, t.y + 136, "Every site tracked by Epoch AI", 26, b.muted, within=t)
    x = left
    for chip in (f"{len(now)} running sites", f"{len({r['country'] for r in rows('ai_data_centers.csv') if r['site'] in now})} countries",
                 "21 Dec 2026"):
        box = b.text(x + 16, t.y + 190, chip, 19, weight="semibold", within=t)
        b.box(x, t.y + 166, box.x1 - x + 16, 36, "#F0F1F4", 18, z=2)
        x = box.x1 + 28
    b.text(left - 6, t.y + 414, f"{total:.1f}", 250, SEA, weight="bold", within=t)
    b.text(left, t.y + 478, "gigawatts switched on", 36, weight="semibold", within=t)
    before = gw("2024-12-31")
    b.text(left, t.y + 514, f"{total / before:.1f}x the {before:.1f} GW at the end of 2024", 23, b.muted, within=t)

    tall, cell = 0.115, 36.0  # pixels per megawatt, pixels per ground cell
    ground = {}
    for name, keep, n, m, ox, colors in (("us", home, 8, 8, 1050, SEA), ("else", away, 5, 4, 1610, None)):
        sites = sorted(((v[0], s) for s, v in now.items() if keep(v)), reverse=True)
        assert len(sites) <= n * m
        p = iso(ox, t.y + (207 if name == "us" else 285), cell)
        slab = [p(-0.35, -0.35, 0), p(n + 0.35, -0.35, 0), p(n + 0.35, m + 0.35, 0), p(-0.35, m + 0.35, 0)]
        if colors:
            b.glow([Polygon(slab).get_path()], SEA, t, blur=42, strength=0.42, z=1.5)
        b.cuboid(p, -0.35, -0.35, -16, n + 0.7, m + 0.7, 16, "#F4F6F9", "#D5D9E0", "#C6CBD4", order=2)
        spots = sorted(((i, j) for i in range(n) for j in range(m)), key=lambda c: (c[0] + c[1], abs(c[0] - c[1]), c))
        for (mw, site), (i, j) in zip(sites, spots):
            hue = ramp(colors, 0.25 + 0.75 * min(1, mw / 900)) if colors else "#A3A7AF"
            b.cuboid(p, i + 0.08, j + 0.08, 0, 0.84, 0.84, mw * tall, ramp((hue, "#FFFFFF"), 0.38), hue,
                     ramp((hue, "#10204A" if colors else "#3A3D44"), 0.32), order=3 + (i + j) * 0.05)
            ground[site] = p(i + 0.5, j + 0.5, mw * tall)
        label, lx, ly = ("United States", 660, t.y + 474) if colors else ("Everywhere else", 1370, t.y + 474)
        b.text(lx, ly, label, 24, BLUE if colors else GRAY, weight="semibold", within=t)
        b.text(lx, ly + 28, f"{len(sites)} sites", 20, b.muted, within=t)
    first, second = sorted(now, key=lambda s: -now[s][0])[:2]
    top_away = max((s for s in now if away(now[s])), key=lambda s: now[s][0])
    for site, tx, ty, ha, color in ((first, 1210, t.y + 46, "left", BLUE), (second, 868, t.y + 128, "right", BLUE),
                                    (top_away, 1700, t.y + 150, "left", GRAY)):
        gx, gy = ground[site]
        b.text(tx, ty, site.replace("Anthropic-Amazon ", ""), 22, weight="semibold", ha=ha, within=t)
        b.text(tx, ty + 27, f"{now[site][0] / 1000:.2f} GW", 20, color, weight="semibold", ha=ha, within=t)
        near = tx + (-12 if ha == "left" else 12)
        b.ax.plot([gx, near], [gy, ty + 4], color=color, lw=2 * PX, zorder=6, solid_capstyle="round")
        b.ax.scatter([gx], [gy], s=(9 * PX) ** 2, color=color, lw=0, zorder=6)

    bx0, bx1 = 830, t.right - 150
    scale = (bx1 - bx0) / 18
    for i, (label, keep, solid, light, ink) in enumerate((
        ("United States", home, SEA, "#A8D2F7", BLUE), ("Everywhere else", away, GRAY, "#BDBFC7", GRAY),
    )):
        y = t.bottom - 116 + i * 40
        then, today = gw(YEAR_AGO, keep), gw(TODAY, keep)
        b.text(660, y + 20, label, 20, ink, weight="semibold", within=t)
        b.box(bx0, y, bx1 - bx0, 28, PALE, 8, z=2)
        b.box(bx0, y, today * scale, 28, light, 8, z=3)
        b.box(bx0, y, then * scale, 28, solid, 8, z=4)
        b.text(t.right - 30, y + 22, f"{today:.1f} GW", 24, ink, weight="semibold", ha="right", within=t)
    b.text(bx0, t.bottom - 16, "Solid was running a year ago, light was added since.", 18, b.muted, within=t)

    # --- gauge: how much of the plan is on ---------------------------------------------------
    t = card((0, 6, 6, 6), f"{100 * total / plan:.0f}% of the plan is on", f"GW, gray is every step planned through {end}")
    cx, cy, top = t.cx, t.y + 314, 60
    turn = lambda v: -120 + 240 * v / top
    b.arc(cx, cy, 196, 32, -120, 120, PALE)
    b.arc(cx, cy, 196, 32, -120, turn(total), SEA, z=4)
    b.arc(cx, cy, 158, 10, -120, 120, PALE)
    b.arc(cx, cy, 158, 10, -120, turn(plan), GRAY, z=4)
    for v in range(0, top + 1, 2):
        a, long = math.radians(turn(v)), v % 10 == 0
        r0, r1 = 142, 128 if long else 134
        b.ax.plot([cx + r0 * math.sin(a), cx + r1 * math.sin(a)], [cy - r0 * math.cos(a), cy - r1 * math.cos(a)],
                  color="#9CA0A8" if v > total else b.ink, lw=(3 if long else 1.6) * PX, zorder=4)
        if v % 20 == 0:
            b.text(cx + 218 * math.sin(a), cy - 214 * math.cos(a) + 6, str(v), 20, b.muted, within=t,
                   ha={0: "right", 60: "left"}.get(v, "right" if v < 30 else "left"))
    a = math.radians(turn(total))
    tip, side = (cx + 122 * math.sin(a), cy - 122 * math.cos(a)), (9 * math.cos(a), 9 * math.sin(a))
    b.ax.add_patch(Polygon([tip, (cx + side[0], cy + side[1]), (cx - side[0], cy - side[1])], fc=BLUE, zorder=5))
    b.ax.add_patch(Circle((cx, cy), 25, fc="#E3E7EE", ec="#C9CED8", lw=1, zorder=6))
    b.ax.add_patch(Circle((cx, cy), 9, fc=BLUE, zorder=7))
    b.text(cx, cy + 158, f"{total:.1f}", 92, SEA, weight="bold", ha="center", within=t)
    b.text(cx, cy + 194, f"of {plan:.1f} GW", 24, GRAY, weight="semibold", ha="center", within=t)
    w = (t.w - 52 - 3 * 10) / 4
    for i, (name, day) in enumerate(STEPS):
        x, y, on = t.x + 26 + i * (w + 10), t.bottom - 92, day == TODAY
        b.box(x, y, w, 68, BLUE if on else "#F2F3F6", 10, z=2)
        b.text(x + w / 2, y + 27, name, 18, "#FFFFFF" if on else b.muted, ha="center", within=t)
        b.text(x + w / 2, y + 54, f"{gw(day):.1f}", 24, "#FFFFFF" if on else b.ink, weight="bold", ha="center", within=t)

    # --- owners ------------------------------------------------------------------------------
    owner = lambda day, who: gw(day, lambda v: v[1] == who)
    names = sorted({v[1] for v in now.values()} - {""}, key=lambda o: -owner(TODAY, o))[:5]
    share = sum(owner(TODAY, o) for o in names) / total
    t = card((6, 6, 8.6, 3), f"Five owners hold {100 * share:.0f}% of it", "GW running today, gray is a year ago")
    x0, x1 = t.x + 160, t.right - 190
    most = owner(TODAY, names[0]) * 1.04
    for i, o in enumerate(names):
        y, today, then = t.y + 98 + i * 42, owner(TODAY, o), owner(YEAR_AGO, o)
        b.text(t.x + 26, y + 20, o, 21, weight="semibold", within=t)
        for dy, h, v, color in ((0, 17, today, SEA), (20, 9, then, GRAY)):
            b.box(x0, y + dy, x1 - x0, h, PALE, h / 2, z=2)
            clip = b.box(x0, y + dy, max(h, v / most * (x1 - x0)), h, color if isinstance(color, str) else "none", h / 2, z=3)
            if not isinstance(color, str):
                b.gradient(clip, color, (x0, x1, y, y + h), z=3)
        b.text(t.right - 104, y + 22, f"{today:.2f}", 24, BLUE, weight="semibold", ha="right", within=t)
        b.text(t.right - 26, y + 22, f"{then:.2f}", 24, GRAY, ha="right", within=t)

    # --- blocks ------------------------------------------------------------------------------
    big, old = now[first][0] / 1000, gw("2023-12-31")
    t = card((14.6, 6, 5.4, 3), f"One site, {big / old:.1f}x all of 2023", "One block is 0.1 GW")
    for cx, value, name, colors in ((t.x + t.w * 0.29, big, first, SEA), (t.x + t.w * 0.73, old, "All sites, end of 2023", None)):
        p = iso(cx, t.bottom - 142, 30)
        cells = [(i, j, k) for k in range(9) for i in range(3) for j in range(2)][: round(value * 10)]
        for i, j, k in cells:
            hue = ramp(colors, 0.2 + 0.25 * k) if colors else "#8B8E96"
            b.cuboid(p, i, j, k * 25, 1, 1, 25, ramp((hue, "#FFFFFF"), 0.35), hue,
                     ramp((hue, "#10204A" if colors else "#3A3D44"), 0.3), order=3 + k + (i + j) * 0.1, lw=1.6)
        b.text(cx + 13, t.bottom - 42 + 6, f"{value:.2f} GW", 27, BLUE if colors else GRAY, weight="bold", ha="center", within=t)
        b.text(cx + 13, t.bottom - 13, name, 18, b.muted, ha="center", within=t)

    # --- lines -------------------------------------------------------------------------------
    t = card((6, 9, 6, 3), "The US keeps pulling ahead", "GW running at each year’s end, and today")
    xs = [t.x + 62 + i * (t.w - 124) / 3 for i in range(4)]
    floor, scale = t.bottom - 58, (t.h - 175) / gw(TODAY, home)
    for keep, color, dy in ((away, GRAY, 27), (home, BLUE, -15)):
        vals = [gw(day, keep) for _, day in STEPS]
        ys = [floor - 14 - v * scale for v in vals]
        b.ax.plot(xs, ys, color=color, lw=4.5 * PX, zorder=3, solid_joinstyle="round")
        b.ax.scatter(xs, ys, s=(15 * PX) ** 2, fc="#FFFFFF", ec=color, lw=3.4 * PX, zorder=4)
        for x, y, v in zip(xs, ys, vals):
            b.text(x, y + dy, f"{v:.1f}", 21, color, weight="semibold", ha="center", within=t)
    for x, (name, _) in zip(xs, STEPS):
        b.text(x, t.bottom - 16, name, 19, b.muted, ha="center", within=t)

    # --- rings -------------------------------------------------------------------------------
    power, count = gw(TODAY, home) / total, sum(map(home, now.values())) / len(now)
    t = card((12, 9, 4, 3), f"{100 * power:.0f}% of it is in the US", f"but only {100 * count:.0f}% of the sites")
    for cx, v, name, color, ink in ((t.x + t.w * 0.27, power, "Power", SEA, BLUE), (t.x + t.w * 0.73, count, "Sites", GRAY, GRAY)):
        cy = t.y + 178
        b.arc(cx, cy, 72, 18, 0, 360, PALE)
        b.arc(cx, cy, 72, 18, 0, 360 * v, color, z=4)
        b.text(cx, cy + 11, f"{100 * v:.0f}%", 31, ink, weight="bold", ha="center", within=t)
        b.text(cx, t.bottom - 24, name, 20, weight="semibold", ha="center", within=t)

    # --- waffle ------------------------------------------------------------------------------
    t = card((16, 9, 4, 3), f"{len(now)} of {len(timeline)} are running", f"{len(timeline) - len(now)} sites have no power yet")
    cols, step = 15, (t.w - 52) / 15
    for i in range(len(timeline)):
        c, r = i % cols, i // cols
        on = i < len(now)
        b.box(t.x + 26 + c * step + 1.5, t.y + 106 + r * step, step - 4.5, step - 4.5,
              ramp(SEA, c / (cols - 1)) if on else "#FFFFFF", 5, edge="none" if on else "#A9ADB6", lw=1.8, z=3)
    b.text(t.x + 26, t.bottom - 20, "One square is one site", 18, b.muted, within=t)

    return b.ship(STEM, credit("ai_data_centers.csv") + ". Estimates from permits and satellite images; not every site is tracked. "
                  "Block heights are to scale, their positions are not a map.")


if __name__ == "__main__":
    build()
