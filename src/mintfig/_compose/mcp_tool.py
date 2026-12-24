"""The ``mint_compose`` MCP tool: a journal plate drawn for, and shown to, an agent."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

__all__ = ["KINDS", "LOOK_NAMES", "definition", "run"]

#: Written out so that listing the tools does not import Matplotlib; a test keeps them in step.
KINDS = (
    "groups", "lines", "bars", "scatter", "dose", "survival", "forest", "ridges", "stack", "embedding", "volcano", "heatmap", "dotplot", "field", "surface", "schematic",
)  # fmt: skip
LOOK_NAMES = ("atlas", "ember", "lagoon", "orchid", "mineral")
_SETTINGS = ("journal", "look", "layout", "width", "height", "control", "focus", "colors", "source", "note")


def definition(out_description: str) -> dict[str, Any]:
    text = lambda d: {"type": "string", "description": d}
    return {
        "name": "mint_compose",
        "title": "Compose a Journal Plate",
        "description": (
            "Draw a finished multi-panel figure for a paper (Nature, Science, Cell, PNAS...) in one call: exact column width, "
            "solved layout, one color per condition across panels, exact P values and intervals computed from the raw data, and a "
            "drafted legend. Returns the image, facts, the legend and every check. Panels are data files (the form is chosen from "
            f"the columns) or objects with a kind: {', '.join(KINDS)}; matter.* kinds work when mintmatter is installed. "
            "Call with help='kinds', or help='<kind>' for one form's arguments. Edit a saved plate by passing figure= and edits=."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "takeaway": text("The sentence the figure proves; it opens the legend and its numbers are checked against the data."),
                "panels": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 12,
                    "description": (
                        "Panels in reading order. A file path, or an object: {\"kind\": \"groups\", \"data\": \"assay.csv\", \"group\": \"arm\", "
                        "\"value\": \"od\", \"compare\": \"Control\", \"y_label\": \"Biomass\", \"unit\": \"µg\"}. Mark the most important with \"hero\": true."
                    ),
                    "items": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                },
                "figure": {"description": "Edit instead of drawing anew: a PNG or .json saved by compose, or a spec object.", "anyOf": [{"type": "string"}, {"type": "object"}]},
                "edits": {"type": "object", "description": "With figure=: changes per panel letter, e.g. {\"b\": {\"log\": true}}; null removes an argument."},
                "journal": text("nature (default), science, cell, pnas, ... sets widths, type sizes and panel letters."),
                "look": {"type": "string", "enum": list(LOOK_NAMES), "description": "Color family (default atlas)."},
                "layout": {"description": "Rows of panel letters, e.g. \"aab/aac/ddd\". Leave out to have it solved."},
                "width": {"description": "Page width in mm, or the journal's name for it (single, double).", "anyOf": [{"type": "number"}, {"type": "string"}]},
                "height": {"type": "number", "description": "Figure height in mm; solved when left out."},
                "control": text("Reference condition, drawn in gray on every panel."),
                "focus": {"description": "Condition(s) that keep their color; the rest go quiet.", "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                "colors": {"type": "object", "description": "Fixed colors, {condition: hex}."},
                "source": text("Data source, added to the legend."),
                "note": text("A closing sentence for the legend."),
                "review": {"type": "boolean", "description": "Add a measured design critique (hierarchy, unused page, color distance)."},
                "help": text("'kinds' lists the forms; a kind's name lists its arguments. Nothing is drawn."),
                "out": text(out_description + " A PNG keeps its spec and can be edited later."),
            },
        },
    }


def run(args: Mapping[str, Any], validate_out: Callable[[Any, str], str | None]) -> dict[str, Any]:
    from .api import compose, form_catalog, recompose
    from .registry import fail

    if args.get("help"):
        topic = str(args["help"]).strip()
        info = form_catalog(None if topic in {"kinds", "all", "true", "True"} else topic)
        return {"isError": False, "content": [{"type": "text", "text": json.dumps(info, indent=1, ensure_ascii=False)}], "structuredContent": {"tool": "mint_compose", **info}}

    out = validate_out(args.get("out"), "mint_compose")
    settings = {k: args[k] for k in _SETTINGS if args.get(k) is not None}
    figure, panels = args.get("figure"), args.get("panels")
    if figure is not None:
        if args.get("takeaway") is not None:
            settings["takeaway"] = args["takeaway"]
        plate = recompose(figure, panel=args.get("edits") or {}, **({"panels": list(panels)} if panels else {}), **settings)
    elif not isinstance(panels, list) or not panels:
        raise fail("mint_compose needs panels (or figure= to edit a saved plate).", 'Pass panels=["assay.csv"] or [{"kind": "groups", ...}]; help="kinds" lists the forms.', "missing_argument")
    else:
        plate = compose(str(args.get("takeaway") or ""), *panels, **settings)
    if out:
        plate.save(out)
    info: dict[str, Any] = {"tool": "mint_compose", **plate.summary()}
    if args.get("review"):
        info["review"] = plate.review().to_dict()
    if out:
        info["out"] = str(Path(out).resolve())
    text = json.dumps(info, indent=1, ensure_ascii=False, default=str)
    image = base64.b64encode(plate.png(200, spec=False)).decode("ascii")
    return {
        "isError": False,
        "content": [{"type": "text", "text": text}, {"type": "image", "data": image, "mimeType": "image/png"}],
        "structuredContent": json.loads(text),
    }
