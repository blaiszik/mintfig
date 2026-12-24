"""Light spec sheet: one object in the middle, its numbers around it, one gradient across all.

Use it for a model, a device or a release whose story is its specification. Every number is
worked out from the model's published shape, so nothing is downloaded.
"""

from __future__ import annotations

from matplotlib.patches import FancyBboxPatch

from ._board import PX, Board, Tile, W, ramp

STEM = "02_spec_sheet"
SUNSET = ("#F7A11A", "#F4622C", "#E5386D", "#B42FC4", "#7B2FE3")
VOCAB, CONTEXT, WIDTH, LAYERS, HEADS = 50257, 1024, 768, 12, 12  # GPT-2 small


def build() -> dict:
    attention = LAYERS * ((WIDTH * 3 * WIDTH + 3 * WIDTH) + (WIDTH * WIDTH + WIDTH))
    neurons = LAYERS * ((WIDTH * 4 * WIDTH + 4 * WIDTH) + (4 * WIDTH * WIDTH + WIDTH))
    total = (VOCAB + CONTEXT) * WIDTH + attention + neurons + (2 * LAYERS + 1) * 2 * WIDTH

    b = Board(cols=20, rows=12, ground="#FFFFFF", tile="#EDEDEF", ink="#1D1D1F", muted="#6E6E73", radius=26)
    sweep = (0.0, float(W))

    def hue(x: float) -> str:
        return ramp(SUNSET, x / W)

    def fact(place: tuple, *lines: tuple) -> Tile:
        """Lines are ``(text, size)``; sizes over 30 take the gradient, the rest are ink."""
        t = b.tile(*place)
        b.stack(t, [(s, size, "semibold" if size > 30 else "medium", SUNSET if size > 30 else b.ink)
                    for s, size in lines], across=sweep)
        return t

    # Left column
    fact((0, 0, 6, 3), ("Up to", 25), (f"{CONTEXT:,}", 96), ("tokens of context", 25))
    fact((0, 3, 6, 3), ("Decoder-only", 54), ("transformer", 54))

    t = b.tile(0, 6, 3, 3)
    b.box(t.cx - 84, t.y + 62, 168, 76, "none", 18, edge=hue(t.cx), lw=5, z=3)
    b.text(t.cx, t.y + 114, "GELU", 42, SUNSET, weight="semibold", ha="center", within=t, across=sweep)
    b.text(t.cx, t.bottom - 34, "activation", 24, ha="center", within=t)

    t = b.tile(3, 6, 3, 3)  # one table, read on the way in and again on the way out
    b.box(t.cx - 34, t.y + 56, 68, 92, SUNSET[1:3], 10, z=3)
    for side in (-1, 1):
        b.ax.annotate("", (t.cx + side * 46 + 48, t.y + 102), (t.cx + side * 46 - 40 + 0, t.y + 102),
                      arrowprops={"arrowstyle": "-|>", "color": hue(t.cx), "lw": 5 * PX, "mutation_scale": 18}, zorder=2)
    b.text(t.cx, t.bottom - 34, "one table, in and out", 24, ha="center", within=t)

    fact((0, 9, 6, 3), (f"{VOCAB:,}", 96), ("words and word pieces", 25))

    # Center
    fact((6, 0, 5, 2), ("Next-word prediction", 38), ("is all it learns", 38))
    fact((11, 0, 3, 2), (f"{WIDTH}", 58), ("numbers per token", 23))

    t = b.tile(6, 2, 8, 8)
    side = 420
    x, y = t.cx - side / 2, t.y + t.h / 2 - side / 2
    chip = FancyBboxPatch((x, y), side, side, boxstyle="round,pad=0,rounding_size=20")
    halo = chip.get_path().transformed(chip.get_patch_transform())
    b.glow([halo], SUNSET, t, blur=46, strength=1.7)
    b.glow([halo], SUNSET, t, blur=12, strength=1.4)
    b.box(x, y, side, side, ("#2B2B30", "#050507"), 20, edge="#5A5A62", lw=2, z=3)
    b.text(t.cx, t.y + t.h / 2 + 24, "GPT-2", 112, ("#FFFFFF", "#C9C9D2"), weight="semibold", ha="center", within=t)
    b.text(t.cx, t.y + t.h / 2 + 82, "small", 44, "#B9B9C2", ha="center", within=t)

    fact((6, 10, 5, 2), ("Same weights at", 38), ("every position", 38))
    fact((11, 10, 3, 2), (f"{100 * neurons / total:.0f}%", 58), ("of weights are neurons", 23))

    # Right column
    fact((14, 0, 6, 4), (f"{total / 1e6:.0f} million", 88), ("trained weights", 42),
         (f"{LAYERS * HEADS} attention heads in all", 25))

    t = b.tile(14, 4, 3, 4)  # layers, drawn as a stack
    for i in range(LAYERS):
        b.box(t.cx - 70, t.y + 34 + i * 12.5, 140, 8, "none", 3, edge=hue(t.cx - 60 + 10 * i), lw=2.4, z=3)
    b.stack(t, [(f"{LAYERS}", 62, "semibold", SUNSET), ("layers", 27, "medium", b.ink)], cy=t.bottom - 62, across=sweep)

    t = b.tile(17, 4, 3, 4)  # heads, drawn side by side
    for i in range(HEADS):
        b.box(t.cx - 84 + i * 14.2, t.y + 34, 9.5, 146, "none", 3, edge=hue(t.cx - 60 + 10 * i), lw=2.4, z=3)
    b.stack(t, [(f"{HEADS}", 62, "semibold", SUNSET), ("heads per layer", 27, "medium", b.ink)], cy=t.bottom - 62,
            across=sweep)

    fact((14, 8, 3, 2), (f"{100 * attention / total:.0f}%", 58), ("of weights are attention", 22))
    fact((17, 8, 3, 2), (f"{total / 1e6:.0f} MB", 58), ("at 8 bits per weight", 23))
    fact((14, 10, 6, 2), (f"{total * 4 / 1e6:.0f} MB", 74), ("at full 32-bit precision", 23))
    return b.ship(STEM, "Counted from the published GPT-2 small shape: Radford et al. 2019.")


if __name__ == "__main__":
    build()
