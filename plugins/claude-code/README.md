# mintfig Plugin for Claude Code

Automatically teaches Claude Code how to build message-first scientific figures (`mint.explain`, `mint.table`, `mint.card`, and publication-ready journal plates), wires the zero-dependency `mintfig` MCP server (with interactive `ui://mintfig/figure` MCP App views and `mintchip` companion support), and installs a zero-noise `PostToolUse` guardrail that audits any plain Matplotlib or Seaborn script before its figure is shared.

## Prerequisites

Install the `mintfig` CLI in your environment (once) — or rely on `uvx` (both the bundled `.mcp.json` server and the `PostToolUse` hook run via `uvx` automatically when `mintfig` is not on `PATH`):

```bash
pip install "mintfig[chip]"
# or core only: pip install mintfig
# or: uv tool install "mintfig[chip]"
```

## 1-Command Installation

Install directly from the repository marketplace (`.claude-plugin/marketplace.json`):

```bash
claude plugin install https://github.com/blaiszik/mintfig --path plugins/claude-code
```

Or load directly from a local checkout:

```bash
claude --plugin-dir ./plugins/claude-code
```

Alternatively, install the global skill, `PostToolUse` hook, and MCP server registration via the `mintfig` CLI:

```bash
mintfig skill --install --global
mintfig hook --install --global
mintfig mcp --install
```

## What Is Included

| Component | Path | Purpose |
| :--- | :--- | :--- |
| MCP Server & Interactive App | `.mcp.json` | Launches `uvx --from "mintfig[chip]" mintfig mcp` over stdio, exposing 7 tools (`mint_explain`, `mint_check`, `mint_plot_file`, `mint_card`, `mint_edit`, `mint_diff`, `mint_chip`) and the interactive `ui://mintfig/figure` MCP App view. |
| Agent skill + references | `skills/mintfig/` | Teaches `mint.explain`, `mint.table`, `mint.card`, `mint.forest`, `mint.check`, `--matrix` terminal rendering, and journal plate specs (`references/{science,recipes,publication}.md`). |
| Automatic `PostToolUse` hook | `hooks/hooks.json` | Runs `mintfig hook run` after `Bash`, `Write`, or `Edit`. Silent on non-plot files and clean figures; injects `fix_hint` feedback when a Matplotlib/Seaborn figure has blocking defects. |
| Slash command | `commands/check.md` | Adds `/mintfig:check <plot.py \| analysis.ipynb \| figure.pdf>` for on-demand figure and PDF auditing. |

Set `MINTFIG_DISABLE_HOOK=1` in your environment at any time to temporarily pause the automatic `PostToolUse` audit hook.
