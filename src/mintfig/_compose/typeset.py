"""Characters that journal fonts draw badly, swapped for ones they draw well."""

from __future__ import annotations

import re

__all__ = ["tidy_text"]

_SUB = {ord(c): str(i) for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")} | {ord("₊"): "+", ord("₋"): "−"}
_SUP = {ord(c): str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")} | {ord("⁺"): "+", ord("⁻"): "−"}
_SCRIPTS = re.compile("([₀-₋]+)|([⁰¹²³⁴-⁻]+)")


def tidy_text(text: str) -> str:
    """Swap characters that journal fonts draw badly for ones they draw well.

    Helvetica's MICRO SIGN is slanted and Arial has no superscript minus; the Greek mu and
    real sub- and superscripts look right in both."""
    if not isinstance(text, str) or text.isascii():
        return text
    parts = re.split(r"(?<!\\)\$", text.replace("\u00b5", "\u03bc"))
    if len(parts) % 2 == 0:
        return text
    for i in range(0, len(parts), 2):  # odd pieces are already math
        parts[i] = _SCRIPTS.sub(lambda m: f"$_{{{m[1].translate(_SUB)}}}$" if m[1] else f"$^{{{m[2].translate(_SUP)}}}$", parts[i])
    return "$".join(parts)
