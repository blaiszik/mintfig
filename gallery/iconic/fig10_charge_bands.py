"""Starfield with a diverging third measure: 5,600 OMol25 molecules sort themselves by charge.

Use it whenever a category with an order (charge, grade, dose) might explain a cloud.
"""

from __future__ import annotations

from statistics import median

import mintfig as mint

from ._common import credit, rows, ship

STEM = "10_charge_bands"
CHARGE_RAMP = ["#4AA8FF", "#7FBDF5", "#B9D3EC", "#E9E6DE", "#FFC98A", "#FF8F5A", "#F2495C"]


def build() -> dict:
    data = [(int(r["atoms"]), float(r["homo_ev"]), int(r["charge"])) for r in rows("omol25_sample.csv")]

    def apart(lo: int, hi: int) -> float:
        """How far the typical anion (-1) sits above the typical cation (+1), in eV."""
        mid = {q: median(e for n, e, c in data if c == q and lo <= n < hi) for q in (-1, 1)}
        return mid[-1] - mid[1]

    small, large = apart(0, 25), apart(150, 10_000)
    seen = [(n, e, max(-3, min(3, q))) for n, e, q in data if -26 <= e]
    card = mint.poster(
        "Charge sets how tightly a molecule holds its electrons, but less so as it grows",
        mint.iconic.starfield(
            [n for n, _, _ in seen], [e for _, e, _ in seen], value=[q for _, _, q in seen], value_name="charge",
            vmin=-3, vmax=3, key=["charge −3", "+3"], ramp=CHARGE_RAMP, log_x=True, size=2.4,
            x_label="Atoms in the molecule", label="Energy of the outermost electron, loosely held at the top", unit="eV",
        ),
        kicker="OMol25 / quantum chemistry at scale",
        subtitle=f"{len(data):,} molecules drawn at random from OMol25. Typical −1 and +1 ions sit {small:.0f} eV apart below 25 atoms, "
                 f"and {large:.0f} eV apart above 150.",
        source=credit("omol25_sample.csv") + f". {len(data) - len(seen)} molecules below −26 eV are off the plot.",
        aspect="square", style="starlight",
    )
    return ship(card, STEM)


if __name__ == "__main__":
    build()
