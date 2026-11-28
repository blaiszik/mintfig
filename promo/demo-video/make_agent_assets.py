"""Real mintchip and mintfig output for the agent-experience video (src/AgentVideo.tsx).

Everything the video shows inside the chat window and the terminal comes from here:
mintchip's HTML chips, popover and table; mintfig's interactive HTML fragment (with its
script removed, since the video drives the hover itself); and the plain-text forms of both.

Run from this folder with mintchip importable, e.g.
    PYTHONPATH=../../../mintchip/src ../../.venv/bin/python make_agent_assets.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mintchip as mc

import mintfig as mint
from mintfig.interactive import render_html_fragment

HERE = Path(__file__).parent
GALLERY_DIR = HERE.parents[1] / "gallery"
if str(GALLERY_DIR) not in sys.path:
    sys.path.insert(0, str(GALLERY_DIR))

from braille_terminal_gallery import render_ansi_to_png

# The ablation from mintchip's README: four variants, five seeds, 8k steps.
STEPS = list(range(9))
LOSS = {
    "retrieval": [1.84, 1.32, 0.96, 0.74, 0.61, 0.52, 0.46, 0.43, 0.42],
    "reranker": [1.86, 1.41, 1.05, 0.83, 0.69, 0.6, 0.55, 0.52, 0.51],
    "warmup": [1.8, 1.52, 1.25, 1.04, 0.9, 0.81, 0.75, 0.72, 0.7],
    "baseline": [1.85, 1.6, 1.36, 1.15, 0.99, 0.89, 0.83, 0.8, 0.78],
}
LOSS_BAND = {
    "retrieval": 0.05,
    "reranker": 0.05,
    "warmup": 0.06,
    "baseline": 0.06,
}
ACC = {
    "retrieval": 0.82,
    "reranker": 0.79,
    "warmup": 0.75,
    "baseline": 0.74,
}
ACC_CI = {
    "retrieval": (0.79, 0.85),
    "reranker": (0.76, 0.82),
    "warmup": (0.72, 0.78),
    "baseline": (0.71, 0.77),
}
ROWS = [
    {"variant": "retrieval", "acc": 0.82, "lift": [0.08, 0.05, 0.11], "loss": LOSS["retrieval"]},
    {"variant": "reranker", "acc": 0.79, "lift": [0.05, 0.02, 0.08], "loss": LOSS["reranker"]},
    {"variant": "warmup", "acc": 0.75, "lift": [0.01, -0.02, 0.04], "loss": LOSS["warmup"]},
    {"variant": "baseline", "acc": 0.74, "lift": None, "loss": LOSS["baseline"]},
]

BEFORE = (
    "The ablation finished (5 seeds, 8k steps each). Retrieval did best: validation loss went "
    "from 1.84 to 1.32, 0.96, 0.74, 0.61, 0.52, 0.46, 0.43 and finally 0.42, which is inside "
    "the 0.38–0.48 target band, and accuracy reached 0.82, a lift of +0.08 over the baseline "
    "(95% CI +0.05 to +0.11). The reranker reached 0.79 accuracy (+0.05, 95% CI +0.02 to "
    "+0.08) with a final validation loss of 0.51. Warmup reached 0.75 (+0.01, 95% CI −0.02 to "
    "+0.04), so its effect is not distinguishable from zero; its validation loss ended at "
    "0.70. The baseline reached 0.74 accuracy and a final validation loss of 0.78."
)
PROSE = (
    "The ablation finished (5 seeds, 8k steps). Retrieval wins: val loss settled at {loss}, "
    "inside the target band, and accuracy rose by {lift}. Warmup's interval crosses zero, "
    "so drop it."
)
DIRECTIVES = (
    "The ablation finished (5 seeds, 8k steps). Retrieval wins: val loss settled at "
    "{{spark 1.84 1.32 0.96 0.74 0.61 0.52 0.46 0.43 0.42 band=0.38:0.48}}, inside the target "
    "band, and accuracy rose by {{ci 0.08 0.05:0.11 level=0.95}}. Warmup's interval crosses "
    "zero, so drop it."
)
COLUMNS = {
    "variant": "text",
    "acc": {"chip": "num", "header": "accuracy"},
    "lift": {"chip": "ci", "header": "lift, 95% CI", "level": 0.95},
    "loss": {"chip": "spark", "header": "val loss"},
}


def chips() -> dict:
    loss = mc.spark(LOSS["retrieval"], band=(0.38, 0.48))
    lift = mc.ci(0.08, (0.05, 0.11), level=0.95)
    prose_html = mc.format_prose(PROSE, format="html", theme="light", loss=loss, lift=lift)
    prose_text = mc.format_prose(PROSE, loss=loss, lift=lift)
    table = mc.table([dict(r, lift=tuple(r["lift"]) if r["lift"] else None) for r in ROWS], COLUMNS)
    return {
        "css": mc.css(),
        "prose_html": prose_html,
        "prose_text": prose_text,
        "table_html": table.html(theme="light"),
        "table_text": table.text(),
        "directives": DIRECTIVES,
        "numbers_before": len(re.findall(r"[-+−]?\d+(?:\.\d+)?", BEFORE)),
    }


def _build_ablation_fig(*, style: str = "prism") -> mint.Explanation:
    return mint.explain(
        "Only retrieval gets validation loss under 0.48 (0.42) and lifts accuracy +8 pts",
        mint.compare(
            ACC,
            error=ACC_CI,
            error_label="95% CI, 5 seeds",
            baseline="baseline",
            highlight=["retrieval", "reranker"],
            label="Test accuracy",
            fmt=".2f",
            title="Retrieval & reranker beat noise",
        ),
        mint.trend(
            STEPS,
            LOSS,
            band=LOSS_BAND,
            band_label="± 1 s.d.",
            baseline="baseline",
            highlight=["retrieval", "reranker"],
            x_label="Training step (k)",
            label="Validation loss",
            reference=(0.48, "target 0.48"),
            title="Crosses 0.48 target by step 6k",
        ),
        kicker="ABLATION STUDY · 5 SEEDS",
        source="runs/ablation_8k · 5 seeds per variant",
        style=style,
        color_names=True,
        density="compact",
    )


def figure() -> dict:
    fig = _build_ablation_fig(style="prism")
    summary = fig.save(HERE / "public" / "loss.png")
    assert summary["ship"], summary
    frag = render_html_fragment(fig)
    plt.close(fig.fig)
    script = re.search(r"<script>.*?</script>", frag, flags=re.DOTALL)
    marks = json.loads(
        re.search(r"var M=(\{.*?\}),SPEC=", script.group(0), flags=re.DOTALL).group(1)
    )
    file = json.loads(re.search(r"FILE=(\"[^\"]*\");", script.group(0)).group(1))
    key = next(k for k, r in marks.items() if r.get("name") == "retrieval" and r.get("x") == "6")
    rec = marks[key]
    # The page script's cite(): FILE · panel · "name @ x = value".
    cite = f"{file} · {rec['panel']} · {rec['name']} @ {rec['x']} = {rec['value']}"

    # Color-aligned 2×4 dot-matrix terminal version (style="obsidian", mode="matrix")
    matrix_fig = _build_ablation_fig(style="obsidian")
    matrix_ansi = matrix_fig.to_text(mode="matrix", color=True, width=108)
    matrix_png = HERE / "public" / "ablation_matrix.png"
    render_ansi_to_png(
        matrix_ansi,
        matrix_png,
        title="mintfig show ablation.png --matrix --style obsidian --width 108",
        badge="108-col 2-Panel · 2×4 Dot-Matrix + CI Ribbons",
        font_size=17,
        supersample=2,
    )
    plain_text = matrix_fig.to_text(width=72)
    plt.close(matrix_fig.fig)

    return {
        "fragment": frag.replace(script.group(0), ""),
        "hover_key": key,
        "cite": cite,
        "caption": summary["deliver"]["caption"],
        "text": plain_text,
        "matrix_png": "ablation_matrix.png",
    }


def main() -> None:
    out = {"chips": chips(), "figure": figure()}
    with open(HERE / "src" / "agent_assets.json", "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(out["chips"]["prose_text"])
    print(out["chips"]["table_text"])
    print(out["figure"]["text"])
    print("numbers in the before text:", out["chips"]["numbers_before"])
    print("cite:", out["figure"]["cite"], "| caption:", out["figure"]["caption"])


if __name__ == "__main__":
    main()
