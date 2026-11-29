"""Automated README, documentation link/anchor, asset parity, and launch-hygiene checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mintfig.themes import EXPLAIN_PALETTES, THEMES

REPO_ROOT = Path(__file__).resolve().parents[1]

_RAW_PREFIX = "https://raw.githubusercontent.com/blaiszik/mintfig/main/"
_BLOB_PREFIX = "https://github.com/blaiszik/mintfig/blob/main/"
_TREE_PREFIX = "https://github.com/blaiszik/mintfig/tree/main/"

_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_HTML_SRC_RE = re.compile(r"""(?:src|href)=["']([^"']+)["']""")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", flags=re.MULTILINE)
_FENCED_CODE_RE = re.compile(r"```.*?```", flags=re.DOTALL)


def _strip_code_blocks(text: str) -> str:
    return _FENCED_CODE_RE.sub("", text)


def _github_slug(heading: str) -> str:
    """Match GitHub's Markdown heading anchor slugifier."""
    # Strip inline markdown formatting like links, backticks, emphasis
    cleaned = re.sub(r"`([^`]*)`", r"\1", heading)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.replace("*", "").replace("_", "")
    slug = cleaned.strip().lower()
    # Keep unicode word chars (alphanumerics), spaces, and hyphens; drop punctuation
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"\s", "-", slug)
    return slug


def _headings_for(md_path: Path) -> set[str]:
    text = _strip_code_blocks(md_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for m in _HEADING_RE.finditer(text):
        base = _github_slug(m.group(1))
        n = counts.get(base, 0)
        counts[base] = n + 1
        slugs.add(base if n == 0 else f"{base}-{n}")
    return slugs


def _iter_doc_files() -> list[Path]:
    files = [REPO_ROOT / "README.md", REPO_ROOT / "gallery" / "README.md"]
    files.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
    return files


@pytest.mark.parametrize("doc_path", _iter_doc_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_doc_links_images_and_anchors_resolve_locally(doc_path: Path) -> None:
    text = _strip_code_blocks(doc_path.read_text(encoding="utf-8"))
    targets = _MD_LINK_RE.findall(text) + _HTML_SRC_RE.findall(text)
    local_anchors = _headings_for(doc_path)

    broken: list[str] = []
    for raw_target in targets:
        target = raw_target.strip()
        if not target or target.startswith("mailto:"):
            continue

        # 1. Same-document anchor
        if target.startswith("#"):
            anchor = target[1:]
            if anchor not in local_anchors:
                broken.append(f"missing anchor #{anchor}")
            continue

        # 2. Absolute GitHub raw/blob/tree links into this repo
        if target.startswith(_RAW_PREFIX):
            rel_path = target[len(_RAW_PREFIX) :].split("#", 1)[0]
            if not (REPO_ROOT / rel_path).is_file():
                broken.append(f"missing raw image/file: {rel_path}")
            continue

        if target.startswith((_BLOB_PREFIX, _TREE_PREFIX)):
            prefix = _BLOB_PREFIX if target.startswith(_BLOB_PREFIX) else _TREE_PREFIX
            rest = target[len(prefix) :]
            rel_path, _, anchor = rest.partition("#")
            resolved = REPO_ROOT / rel_path
            if not resolved.exists():
                broken.append(f"missing repo path: {rel_path}")
            elif (
                anchor
                and resolved.is_file()
                and resolved.suffix == ".md"
                and anchor not in _headings_for(resolved)
            ):
                broken.append(f"missing anchor #{anchor} in {rel_path}")
            continue

        # 3. Other external URLs (skip network check)
        if target.startswith(("http://", "https://")):
            continue

        # 4. Relative filesystem path (with optional anchor)
        rel_path, _, anchor = target.partition("#")
        resolved = (doc_path.parent / rel_path).resolve()
        if not resolved.exists():
            broken.append(f"missing relative target: {target}")
        elif (
            anchor
            and resolved.is_file()
            and resolved.suffix == ".md"
            and anchor not in _headings_for(resolved)
        ):
            broken.append(f"missing anchor #{anchor} in {rel_path}")

    assert not broken, f"Broken links/anchors in {doc_path.relative_to(REPO_ROOT)}: {broken}"


def test_readme_uses_absolute_urls_for_pypi() -> None:
    readme = _strip_code_blocks((REPO_ROOT / "README.md").read_text(encoding="utf-8"))
    targets = _MD_LINK_RE.findall(readme) + _HTML_SRC_RE.findall(readme)
    relative = [
        t for t in targets if not t.startswith(("http://", "https://", "#", "mailto:"))
    ]
    assert not relative, f"README.md must use absolute URLs for PyPI rendering, found: {relative}"


def test_skill_directories_byte_identical_to_package_assets() -> None:
    src_dir = REPO_ROOT / "src" / "mintfig" / "assets"
    mirrors = [
        REPO_ROOT / "skills" / "mintfig",
        REPO_ROOT / "plugins" / "claude-code" / "skills" / "mintfig",
    ]
    rel_files = [
        Path("SKILL.md"),
        Path("references/science.md"),
        Path("references/recipes.md"),
        Path("references/publication.md"),
    ]
    for mirror in mirrors:
        for rel in rel_files:
            src_file = src_dir / rel
            dst_file = mirror / rel
            assert dst_file.is_file(), f"Missing mirrored skill file: {dst_file}"
            assert dst_file.read_bytes() == src_file.read_bytes(), (
                f"Drift detected between {src_file.relative_to(REPO_ROOT)} "
                f"and {dst_file.relative_to(REPO_ROOT)}"
            )


def test_llms_txt_exists_and_is_synced() -> None:
    llms = REPO_ROOT / "llms.txt"
    assert llms.is_file(), "Repo-root llms.txt is missing"
    text = llms.read_text(encoding="utf-8")

    for theme in THEMES:
        assert re.search(rf"\b{re.escape(theme)}\b", text), f"Theme {theme!r} missing from llms.txt"
    for palette in EXPLAIN_PALETTES:
        assert re.search(rf"\b{re.escape(palette)}\b", text), (
            f"Palette {palette!r} missing from llms.txt"
        )
    for tool in (
        "mint_explain",
        "mint_check",
        "mint_plot_file",
        "mint_card",
        "mint_edit",
        "mint_diff",
        "mint_chip",
    ):
        assert tool in text, f"MCP tool {tool!r} missing from llms.txt"
    assert "--matrix" in text
    assert "--braille" not in text


def test_no_stale_planning_doc_references() -> None:
    stale_names = ("HANDOFF.md", "ADOPTION_PLAN.md", "PRESENTATION_PLAN.md")
    checked = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "GEMINI.md",
        REPO_ROOT / "llms.txt",
        REPO_ROOT / "gallery" / "README.md",
        REPO_ROOT / "plugins" / "claude-code" / "README.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "src" / "mintfig" / "assets").rglob("*.md")),
        *sorted((REPO_ROOT / "skills" / "mintfig").rglob("*.md")),
    ]
    hits: list[str] = []
    for path in checked:
        text = path.read_text(encoding="utf-8")
        for name in stale_names:
            if name in text:
                hits.append(f"{path.relative_to(REPO_ROOT)} references {name}")
    assert not hits, f"Stale internal planning doc references found: {hits}"


def test_no_stale_braille_flags_in_user_and_agent_docs() -> None:
    checked = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "GEMINI.md",
        REPO_ROOT / "llms.txt",
        REPO_ROOT / "docs" / "terminal-braille.md",
        REPO_ROOT / "gallery" / "README.md",
        REPO_ROOT / "plugins" / "claude-code" / "README.md",
        *sorted((REPO_ROOT / "src" / "mintfig" / "assets").rglob("*.md")),
        *sorted((REPO_ROOT / "skills" / "mintfig").rglob("*.md")),
    ]
    hits: list[str] = []
    for path in checked:
        text = path.read_text(encoding="utf-8")
        for bad in ("--braille", 'mode="braille"', "braille=True"):
            if bad in text:
                hits.append(f"{path.relative_to(REPO_ROOT)} contains {bad}")
    assert not hits, f"Stale braille flags found in docs: {hits}"


# Fenced ```python blocks in these docs must run as written. Mark a deliberate excerpt by
# putting ``<!-- snippet: fragment -->`` on the line just above its opening fence.
_SNIPPET_DOCS = ("README.md", "docs/terminal-braille.md")
_FRAGMENT_MARKER = "<!-- snippet: fragment -->"
_PY_FENCE_RE = re.compile(r"^```python[^\n]*\n(.*?)^```[ \t]*$", flags=re.DOTALL | re.MULTILINE)


def _python_snippets(rel: str, text: str | None = None) -> list[tuple[str, str]]:
    if text is None:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    out: list[tuple[str, str]] = []
    for m in _PY_FENCE_RE.finditer(text):
        before = text[: m.start()].rstrip("\n").rsplit("\n", 1)[-1].strip()
        if before == _FRAGMENT_MARKER:
            continue
        line = text.count("\n", 0, m.start()) + 1
        out.append((f"{rel}:{line}", m.group(1)))
    return out


_SNIPPETS = [s for rel in _SNIPPET_DOCS for s in _python_snippets(rel)]


def test_snippet_docs_have_python_blocks() -> None:
    for rel in _SNIPPET_DOCS:
        assert _python_snippets(rel), f"no runnable ```python blocks found in {rel}"


@pytest.mark.parametrize("where,code", _SNIPPETS, ids=[w for w, _ in _SNIPPETS])
def test_doc_python_snippet_runs(where: str, code: str, tmp_path: Path, monkeypatch) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if re.search(r"^\s*import mintchip\b", code, flags=re.MULTILINE):
        pytest.importorskip("mintchip")
    monkeypatch.chdir(tmp_path)
    try:
        exec(compile(code, where, "exec"), {"__name__": "__snippet__"})  # noqa: S102 - repo docs
    finally:
        plt.close("all")
