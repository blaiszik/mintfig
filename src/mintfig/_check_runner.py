"""Subprocess entry point for ``mintfig check`` under a project's own Python interpreter.

Invoked automatically by :func:`mintfig.figcheck.check_script` and
:func:`mintfig.figcheck.check_notebook` when the resolved interpreter (explicit
``--python`` or an auto-detected ``.venv`` / ``VIRTUAL_ENV`` / ``CONDA_PREFIX``)
differs from ``sys.executable``, or when the caller asks for isolation (MCP
``mint_check``, the hook's opt-in auto-run). Runs the target script or notebook with
the project's installed scientific stack (pandas, seaborn, scipy, etc.) while
injecting ``mintfig`` on ``sys.path`` only.

The output file is written in phases so the parent knows whether user code started:
a ``"phase": "preflight"`` result means the target was never run (matplotlib or mintfig
could not be imported, or the target's bytes did not match ``--expect-sha256``);
``"phase": "running"`` is written immediately before the target runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run mintfig check inside a target Python environment.")
    parser.add_argument("--target", required=True, help="Path to .py script or .ipynb notebook.")
    parser.add_argument("--mode", choices=("script", "notebook"), required=True)
    parser.add_argument("--output", required=True, help="JSON output file path.")
    parser.add_argument("--width", default="chat", help="Display width preset or integer pixels.")
    parser.add_argument("--claim", default=None, help="Optional explicit claim text.")
    parser.add_argument("--capture-dir", default=None, help="Optional directory for PNG previews.")
    parser.add_argument("--mintfig-root", default=None, help="Directory containing the mintfig package.")
    parser.add_argument(
        "--expect-sha256",
        default=None,
        help="Run the target only if its bytes hash to this value, and run exactly those bytes.",
    )
    parser.add_argument(
        "--no-script-path",
        action="store_true",
        help="Do not put the target's folder on sys.path (sibling files cannot shadow imports).",
    )
    parser.add_argument(
        "--checker",
        default=None,
        help="Optional 'module:callable' figure checker overriding mintfig.figcheck.check.",
    )
    return parser.parse_args(argv)


def _write(out_path: Path, payload: dict) -> None:
    out_path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")


def _preflight_error(error_type: str, error: str) -> dict:
    return {"ok": False, "phase": "preflight", "error_type": error_type, "error": error}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mintfig_root:
        root = str(Path(args.mintfig_root))
        if root not in sys.path:
            # Prefer target venv's compiled dependencies (numpy/matplotlib) if root is site-packages;
            # prepend when root is a source tree (e.g. src/) containing only mintfig.
            if Path(root).name in {"site-packages", "dist-packages"}:
                sys.path.append(root)
            else:
                sys.path.insert(0, root)

    out_path = Path(args.output)
    # Preflight: nothing below may run user code.
    has_mpl = False
    try:
        import matplotlib  # noqa: F401
        has_mpl = True
    except ImportError as mpl_exc:
        try:
            import plotly  # noqa: F401
        except ImportError:
            _write(out_path, _preflight_error("MatplotlibMissing", str(mpl_exc)))
            return 1
    _ = has_mpl
    try:
        from mintfig.figcheck import WIDTHS, _run_notebook_in_process, _run_script_in_process
    except Exception as exc:  # noqa: BLE001
        _write(out_path, _preflight_error(type(exc).__name__, str(exc)))
        return 1

    target = Path(args.target)
    source: bytes | None = None
    if args.expect_sha256 is not None:
        try:
            source = target.read_bytes()
        except OSError as exc:
            _write(out_path, _preflight_error("FileNotFoundError", str(exc)))
            return 1
        if hashlib.sha256(source).hexdigest() != args.expect_sha256:
            _write(
                out_path,
                _preflight_error("SourceChanged", f"{target.name} changed after it was checked; not run."),
            )
            return 1

    width: str | int = args.width
    _write(out_path, {"ok": False, "phase": "running"})
    try:
        if width not in WIDTHS:
            width = int(str(width))
        runner = _run_notebook_in_process if args.mode == "notebook" else _run_script_in_process
        reports = runner(
            args.target,
            claim=args.claim,
            width=width,
            capture_dir=args.capture_dir,
            source=source,
            script_dir_on_path=not args.no_script_path,
            checker=args.checker,
        )
        payload = {"ok": True, "phase": "done", "reports": reports}
    except Exception as exc:  # noqa: BLE001 - propagate script/runner errors cleanly via JSON
        payload = {
            "ok": False,
            "phase": "done",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    _write(out_path, payload)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
