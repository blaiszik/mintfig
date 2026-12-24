"""``mintfig compose``: a journal plate from a spec, a saved plate, or data files."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .._explain.core import ExplainError

__all__ = ["cli_compose"]

_EPILOG = """examples:
  mintfig compose --blueprint omics --into fig1      a finished plate with data files to overwrite
  mintfig compose fig1/plate.json --out fig1.pdf --page proof.png
  mintfig compose growth.csv counts.csv scan.cif -t "Losing RpoS thins the biofilm" --out fig1.png
  mintfig compose fig1.png --look ember --set b.log=true --out fig1b.png
  mintfig compose --kinds groups                     one form's arguments
"""


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mintfig compose", description="Draw a finished journal plate: solved layout, computed statistics, drafted legend.",
        epilog=_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    p.add_argument("inputs", nargs="*", help="A plate spec (.json, or - for stdin), a PNG saved by compose, or data files (one panel each).")
    p.add_argument("--takeaway", "-t", help="The sentence the figure proves.")
    p.add_argument("--out", "-o", action="append", default=[], help="Output file (.png .pdf .svg .tiff); repeat for several.")
    p.add_argument("--bundle", metavar="DIR", help="Write the submission folder: PDF, SVG, PNG, legend, spec, checks.")
    p.add_argument("--page", metavar="PNG", help="Write a page proof: the plate at true size with its legend set beneath.")
    p.add_argument("--journal", "-j", help="nature (default), science, cell, pnas, ... sets widths, type and panel letters.")
    p.add_argument("--look", help="atlas (default), ember, lagoon, orchid or mineral.")
    p.add_argument("--width", help="Page width in mm, or the journal's name for it (single, double).")
    p.add_argument("--layout", help='Rows of panel letters, e.g. "aab/aac/ddd"; solved when left out.')
    p.add_argument("--control", help="Reference condition, drawn in gray on every panel.")
    p.add_argument("--focus", help="Comma-separated conditions that keep their color.")
    p.add_argument("--set", action="append", default=[], metavar="PANEL.ARG=VALUE", help="Change one panel argument, e.g. b.log=true (JSON values).")
    p.add_argument("--dpi", type=int, help="Raster resolution (default: the journal's).")
    p.add_argument("--review", action="store_true", help="Add a measured design critique.")
    p.add_argument("--json", action="store_true", dest="as_json", help="Print the summary as JSON.")
    p.add_argument("--kinds", nargs="?", const="", metavar="KIND", help="List the panel forms, or one form's arguments, and exit.")
    p.add_argument("--blueprint", metavar="NAME", help="Start from a finished plate; 'list' prints the names.")
    p.add_argument("--into", metavar="DIR", help="With --blueprint: write plate.json and its data files here.")
    return p


def cli_compose(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; exit code 0 = ready, 1 = drawn but blocked by a check, 2 = error."""
    parser = _parser()
    a = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return _run(a, parser)
    except (ExplainError, OSError, ValueError, KeyError) as exc:
        hint = exc.fix_hint if isinstance(exc, ExplainError) else None
        if a.as_json:
            print(json.dumps({"ok": False, "ship": False, "error": str(exc), **({"fix_hint": hint} if hint else {})}, indent=2, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
            if hint and hint not in str(exc):
                print(f"hint: {hint}", file=sys.stderr)
        return 2


def _run(a: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if a.kinds is not None:
        from .api import form_catalog

        info = form_catalog(a.kinds or None)
        if a.as_json:
            print(json.dumps(info, indent=2, ensure_ascii=False))
        elif a.kinds:
            print(f"{info['kind']}: {info['question']}\n")
            print("\n".join(f"  {k:<13} {v}" for k, v in {**info["args"], **info["common"]}.items()))
        else:
            print("\n".join(f"  {k:<10} {v['question']}" for k, v in info["kinds"].items()))
            print("\nmintfig compose --kinds NAME lists a form's arguments. matter.* kinds come with mintmatter.")
        return 0

    spec: Any = None
    if a.blueprint:
        from .blueprints import BLUEPRINTS, blueprint, scaffold

        if a.blueprint == "list":
            print("\n".join(f"  {k:<13} {v[0]}" for k, v in BLUEPRINTS.items()))
            return 0
        if a.into:
            files = scaffold(a.blueprint, a.into)
            if a.as_json:
                print(json.dumps({"ok": True, "files": [str(f) for f in files]}, indent=2))
            else:
                print("\n".join(str(f) for f in files))
                print(f"\nPut your data in these files, then: mintfig compose {files[0]} --out fig.pdf", file=sys.stderr)
            if not (a.out or a.bundle or a.page):
                return 0
            spec = files[0]
        else:
            spec = blueprint(a.blueprint)
    elif not a.inputs:
        parser.print_help()
        return 2

    from .api import compose, recompose

    changes: dict[str, Any] = {k: v for k, v in {"journal": a.journal, "look": a.look, "width": a.width, "control": a.control}.items() if v is not None}
    if a.takeaway is not None:
        changes["takeaway"] = a.takeaway
    if a.layout:
        changes["layout"] = a.layout
    if a.focus:
        changes["focus"] = [s.strip() for s in a.focus.split(",") if s.strip()]
    edits: dict[str, dict[str, Any]] = {}
    for item in a.set:
        target, eq, value = item.partition("=")
        key, dot, arg = target.strip().partition(".")
        if not (eq and dot and arg):
            raise ExplainError(f"--set {item!r} is not PANEL.ARG=VALUE.", fix_hint="e.g. --set b.log=true", rule="bad_argument")
        edits.setdefault(key, {})[arg] = _value(value)

    first = None if spec is not None or not a.inputs else a.inputs[0]
    base: Path | None = None
    if first == "-":
        spec, base = json.loads(sys.stdin.read()), Path.cwd()
    elif first is not None and len(a.inputs) == 1 and _is_plate(Path(first)):
        spec = first
    if spec is not None:
        plate = recompose(spec, panel=edits, base=base, **changes)
    else:
        plate = compose(changes.pop("takeaway", ""), *a.inputs, **changes)
        if edits:
            plate = recompose(plate, panel=edits)

    wrote = [str(plate.save(f, dpi=a.dpi)) for f in a.out]
    if a.bundle:
        wrote.append(str(plate.bundle(a.bundle)))
    if a.page:
        wrote.append(str(plate.save_page(a.page)))
    info = plate.summary()
    if a.review:
        info["review"] = plate.review().to_dict()
    if a.as_json:
        print(json.dumps({**info, "files": wrote}, indent=2, ensure_ascii=False, default=str))
    else:
        print(_text(plate, a.review, wrote))
    return 0 if plate.ship else 1


def _is_plate(path: Path) -> bool:
    """True for a spec, or a PNG that carries one; other files are data."""
    from .api import _extract

    if path.suffix.lower() == ".png":
        return path.is_file() and _extract(path.read_bytes()) is not None
    if path.suffix.lower() != ".json" or not path.is_file():
        return path.suffix.lower() == ".json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return True  # reported as bad JSON by the reader
    return isinstance(doc, dict) and "panels" in doc


def _text(plate: Any, review: bool, wrote: list[str]) -> str:
    lines = [repr(plate)[1:-1], ""]
    for k, facts in plate.facts.items():
        lines += [f"  {k}  {plate.forms[k].title or plate.forms[k].kind}"] + [f"     {f}" for f in facts[:5]]
    lines += ["", "Legend", f"  {plate.caption}"]
    if plate.issues:
        lines += ["", "Checks"] + [
            f"  {'BLOCKS' if i.get('blocks_ship') else 'note'}: {i.get('message', '')}" + (f" {i['fix_hint']}" if i.get("fix_hint") else "") for i in plate.issues
        ]
    if review:
        lines += ["", "Design review", *(f"  {q}" for q in str(plate.review()).splitlines())]
    if wrote:
        lines += ["", *(f"wrote {w}" for w in wrote)]
    return "\n".join(lines)
