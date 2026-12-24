"""Redraw the pictures and data of the journal-plates page (``gallery/plates/index.html``).

Run from the repository root:

    python gallery/plates_page.py [part ...] [--mintmatter ../mintmatter]

Parts: ``plates looks compare forms glyphs`` (all by default, about 40 seconds). The page's words
are edited in ``index.html`` itself; this script only replaces ``img/`` and the JSON in its
``<script id="data">`` block. The instrument-file plate needs a mintmatter checkout for its test
files; without one, the plate already on the page is kept. GitHub Pages serves the folder at
https://blaiszik.github.io/mintfig/plates/. ``card.jpg``, the README and link-preview picture, is
a 1200 x 630 screenshot of the page's first screen at twice the resolution.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import mintfig as mint
from mintfig._compose import glyphs
from mintfig._compose.api import form_catalog
from mintfig._compose.blueprints import BLUEPRINTS, blueprint
from mintfig._compose.looks import LOOKS, get_look
from mintfig._compose.terrain import render, resample

PAGE = Path(__file__).resolve().parent / "plates" / "index.html"
IMG = PAGE.parent / "img"
DATA = re.compile(r'(<script type="application/json" id="data">)(.*?)(</script>)', re.DOTALL)
LAB_FILES = ("LiCoO2.cif", "NaCl_CuKa.xye", "peis_biologic.mpt", "cv_biologic.mpt", "gcd_biologic_capacity.mpt")
#: The blueprint whose panel illustrates a form, where the first one is not the clearest.
FORM_FROM = {
    "groups": "microbiology", "field": "imaging", "ridges": "materials", "forest": "clinical",
    "lines": "microbiology", "scatter": "microbiology", "schematic": "ml",
}  # fmt: skip


def save(image: Image.Image, name: str) -> None:
    image.save(IMG / f"{name}.webp", quality=88, method=6)


def picture(plate: mint.Composition, name: str, px: int) -> None:
    dpi = px / (plate.width_mm / 25.4)
    save(Image.open(io.BytesIO(plate.png(dpi, spec=False))).convert("RGB"), name)


def about(plate: mint.Composition, name: str, seconds: float = 0.0) -> dict[str, Any]:
    """What the page says about a plate: its legend by panel, and where each panel sits (%)."""
    caption = re.sub(r"\s+", " ", plate.caption_markdown.strip())
    upper = plate.journal.panel_label_case == "upper"
    letters = [k.upper() if upper else k for k in plate.cells]
    cuts = [m for k in letters if (m := re.search(rf"\*\*{k}\*\*,? ", caption))]
    ends = [m.start() for m in cuts[1:]] + [len(caption)]
    w, h = plate.width_mm, plate.height_mm
    return {
        "name": name, "w": round(w), "h": round(h), "journal": plate.journal.display_name, "look": plate.look.name,
        "head": caption[: cuts[0].start()].strip(" *"),
        "say": {k: caption[m.end() : end].strip() for k, m, end in zip(letters, cuts, ends, strict=True)},
        "box": {
            k: [round(100 * v, 2) for v in (c.x / w, c.y / h, c.w / w, c.h / h)]
            for k, c in zip(letters, plate.cells.values(), strict=True)
        },
        "secs": round(seconds, 1), "kinds": [f.kind for f in plate.forms.values()],
    }  # fmt: skip


def plates(data: dict[str, Any], lab: Path | None) -> None:
    kept = [p for p in data["plates"] if p["name"] == "labfiles"]
    out = []
    for name in BLUEPRINTS:
        start = time.perf_counter()
        plate = mint.compose(blueprint(name))
        out.append(about(plate, name, time.perf_counter() - start))
        picture(plate, name, 1800)
        if name == "materials":
            with tempfile.TemporaryDirectory() as tmp:
                proof = Path(tmp) / "page.png"
                plate.save_page(proof, dpi=170)
                save(Image.open(proof).convert("RGB"), "page")
    if lab:
        start = time.perf_counter()
        plate = mint.compose(
            "Five instrument files, read and drawn as one plate", *(str(lab / f) for f in LAB_FILES),
            journal="nature", look="mineral", note="All files are synthetic test fixtures in instrument formats",
        )  # fmt: skip
        kept = [about(plate, "labfiles", time.perf_counter() - start)]
        picture(plate, "labfiles", 1800)
    data["plates"] = out + kept


def looks(data: dict[str, Any], lab: Path | None) -> None:
    spec = blueprint("materials")["panels"][0]
    xs, ys, z = (np.array(spec[k], float) for k in ("x", "y", "values"))

    def unit(points: Any) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.array(points, float).T
        return (x - xs[0]) / (xs[-1] - xs[0]), (y - ys[0]) / (ys[-1] - ys[0])

    for name in LOOKS:
        scene = render(z, get_look(name).field, width_px=1500, cap=spec["cap"], levels=16, azimuth=38, elevation=38, relief=0.36)
        rgba = (np.clip(scene.image[::-1], 0, 1) * 255).astype("uint8")
        land = Image.fromarray(rgba)
        save(land, f"land_{name}")
        picture(mint.recompose(blueprint("microbiology"), look=name), f"look_{name}", 1500)
    path = np.array(spec["path"], float)
    u, v = unit(resample(np.column_stack([path, path]), 160, 4)[:, :2])
    flags = scene.project(*unit([m[:2] for m in spec["marks"]]))
    data["land"] = {
        "size": land.size,
        "path": [[round(a, 4), round(1 - b, 4)] for a, b in scene.project(u, v).tolist()],
        "seen": scene.visible(u, v).astype(int).tolist(),
        "marks": [[round(a, 4), round(1 - b, 4), m[2]] for (a, b), m in zip(flags.tolist(), spec["marks"], strict=True)],
    }
    data["looks"] = {k: list(v.cats[:3]) for k, v in LOOKS.items()}


def compare(data: dict[str, Any], lab: Path | None) -> None:
    """One synthetic study as a converted chat figure, and as a plate at three widths."""
    rng = np.random.default_rng(3)
    t = np.linspace(0, 48, 25)
    strains = {"Wild type": (1.0, 14, 0.35), "ΔrpoS": (0.68, 18, 0.30), "ΔrpoS + pRpoS": (0.95, 15, 0.33)}
    raw = {
        k: np.stack([v * (1 + rng.normal(0, 0.03, 6)) + rng.normal(0, 0.02, 6) for v in top / (1 + np.exp(-rate * (t - lag)))]).round(4)
        for k, (top, lag, rate) in strains.items()
    }
    half = {k: 2.571 / np.sqrt(6) * v.std(1, ddof=1) for k, v in raw.items()}  # t(0.975, 5 d.f.)
    mean = {k: v.mean(1).round(4).tolist() for k, v in raw.items()}
    band = {k: ((v.mean(1) - half[k]).round(4).tolist(), (v.mean(1) + half[k]).round(4).tolist()) for k, v in raw.items()}
    depth = {k: rng.normal(m, 5, 24).round(2).tolist() for k, m in zip(strains, (42, 28, 40), strict=True)}
    genes, hours = ["csgA", "csgD", "bcsA", "adrA", "flhD", "katE", "osmY", "dps"], ["6 h", "12 h", "24 h", "48 h"]
    fold = np.outer([-3, -2.6, -1.5, -2.2, 1.6, -3.4, -3.1, -2.4], [0.3, 0.7, 1, 1.05]) + rng.normal(0, 0.2, (8, 4))
    fold = fold.round(1).tolist()
    a = rng.normal(0, 1, 60)
    b = 0.8 * a + rng.normal(0, 0.4, 60)
    curli, thick = (a * 8 + 30).round(2).tolist(), (b * 6 + 38).round(2).tolist()
    finding = "Losing RpoS thins the biofilm by a third"
    named = {"highlight": ["ΔrpoS"], "baseline": "Wild type"}

    chat = mint.explain(
        finding,
        mint.trend(t.tolist(), mean, band=band, band_label="95% CI, n = 6", label="Biofilm biomass", unit="OD₅₉₅",
                   x_label="Time", x_unit="h", title="Biofilm growth", **named),
        mint.distribution(depth, label="Biofilm thickness", unit="µm", title="Thickness at 24 h", **named),
        mint.matrix(fold, rows=genes, cols=hours, diverging=True, label="log₂ fold change", title="Matrix genes fall first"),
        mint.relate(curli, thick, x_label="Curli intensity", y_label="Thickness", title="Curli predicts thickness", fit="linear"),
        layout=[["a", "b"], ["c", "d"]],
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        mint.pub.to_publication(chat, journal="nature", width="double", out_dir=tmp)
        shown = Image.open(Path(tmp) / "preview.png").convert("RGB")
        save(shown.resize((1800, round(shown.height * 1800 / shown.width)), Image.Resampling.LANCZOS), "before")
        data["capb"] = (Path(tmp) / "caption.txt").read_text(encoding="utf-8").strip()

    plate = mint.compose(
        finding,
        {"kind": "lines", "x": t.tolist(), "series": {k: v.tolist() for k, v in raw.items()}, "y_label": "Biomass", "unit": "OD₅₉₅",
         "x_label": "Time", "x_unit": "h", "n_of": "cultures", "title": "Biofilm growth", "hero": True},
        {"kind": "groups", "groups": depth, "y_label": "Biofilm thickness", "unit": "µm", "compare": "Wild type",
         "n_of": "fields of view", "title": "Thickness at 24 h"},
        {"kind": "heatmap", "values": fold, "rows": genes, "cols": hours, "label": "log₂ fold change", "title": "Matrix genes fall first"},
        {"kind": "scatter", "x": curli, "y": thick, "x_label": "Curli intensity", "x_unit": "a.u.", "y_label": "Thickness",
         "unit": "µm", "fit": True, "title": "Curli predicts thickness"},
        control="Wild type", journal="nature", note="All data are synthetic, for illustration",
    )  # fmt: skip
    picture(plate, "after", 1800)
    data["before"] = [about(plate, "after")]
    for journal, width, name in (("nature", "double", "j183"), ("cell", "mid", "j114"), ("nature", "single", "j89")):
        sized = mint.recompose(plate, journal=journal, width=width)
        picture(sized, name, round(sized.width_mm * 9))
        data["before"].append(about(sized, name))


def forms(data: dict[str, Any], lab: Path | None) -> None:
    found: dict[str, dict[str, tuple[Any, Any]]] = {}
    for name in BLUEPRINTS:
        spec = blueprint(name)
        for panel in spec["panels"]:
            found.setdefault(panel["kind"], {}).setdefault(name, (spec, panel))
    data["forms"] = {}
    for kind, entry in form_catalog()["kinds"].items():
        spec, panel = found[kind].get(FORM_FROM.get(kind, "")) or next(iter(found[kind].values()))
        panel = {k: v for k, v in panel.items() if k not in ("hero", "title")}
        control = spec.get("control")
        plate = mint.compose(
            "", panel, look=spec.get("look"), control=control if control and control in str(panel) else None,
            width=120 if kind == "schematic" else 89,
        )  # fmt: skip
        picture(plate, f"f_{kind}", 720)
        data["forms"][kind] = {"q": entry["question"]}


def pictograms(data: dict[str, Any], lab: Path | None) -> None:
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    names = list(LOOKS)
    for i, name in enumerate(glyphs.GLYPHS):
        main, accent = LOOKS[names[i % len(names)]].cats[:2]
        fig = plt.figure(figsize=(1, 1))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(-0.08, 1.08), ylim=(-0.08, 1.08))
        ax.axis("off")
        glyphs.draw_glyph(ax, name, 0, 0, 1, main, accent, lw=1.3)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=200, transparent=True)
        plt.close(fig)
        save(Image.open(buf), f"g_{name}")
    data["glyphs"] = list(glyphs.GLYPHS)


PARTS = {"plates": plates, "looks": looks, "compare": compare, "forms": forms, "glyphs": pictograms}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("parts", nargs="*", metavar="part", help=" ".join(PARTS))
    parser.add_argument("--mintmatter", type=Path, help="a mintmatter checkout, for the instrument-file plate")
    args = parser.parse_args()
    unknown = set(args.parts) - set(PARTS)
    if unknown:
        parser.error(f"unknown part {', '.join(sorted(unknown))}; choose from {', '.join(PARTS)}")
    lab = args.mintmatter / "tests" / "fixtures" if args.mintmatter else None
    page = PAGE.read_text(encoding="utf-8")
    block = DATA.search(page)
    if block is None:
        raise SystemExit(f"{PAGE} has no data block to fill")
    data = json.loads(block[2])
    IMG.mkdir(exist_ok=True)
    for name in args.parts or PARTS:
        PARTS[name](data, lab)
        print("drew", name)
    text = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    PAGE.write_text(page[: block.start(2)] + text + page[block.end(2) :], encoding="utf-8")


if __name__ == "__main__":
    main()
