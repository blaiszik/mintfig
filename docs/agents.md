# mintfig for coding agents

## Which tool for which reply

| What you are showing | Use |
| :--- | :--- |
| One to three numbers, or a routine coding reply (edits, tests, stack traces, configs) | Plain prose. Do not plot. |
| Word-sized charts inside text: sparklines, intervals and deltas in Markdown, PR comments or a terminal table | [`mintchip`](https://github.com/blaiszik/mintchip) (or the `mint_chip` MCP tool) |
| Five or more numbers as an image: comparisons, trends, distributions, relationships, multi-panel arguments, Matplotlib audits, journal plates | `mintfig` |

## Skill

`mintfig skill --install --global` copies `SKILL.md` and `references/{science,recipes,compose,publication}.md` into each detected agent's home folder: `~/.claude/skills/mintfig/`, `~/.codex/skills/mintfig/`, `~/.gemini/config/skills/mintfig/` and `~/.gemini/skills/mintfig/`, and writes the Cursor rule `~/.cursor/rules/mintfig.mdc` with its references beside it. If `mintchip` is installed its skill is installed too (`--no-chip` skips it). Without `--global` the skill goes into the current project (`.claude/skills/`, `.agents/skills/`, and a marked block in `AGENTS.md`); `--target` picks agents explicitly, including `copilot`, `agents-md` and `claude-md`. `mintfig skill --print` prints the skill without writing anything. The source is [`skills/mintfig/SKILL.md`](https://github.com/blaiszik/mintfig/blob/main/skills/mintfig/SKILL.md); a short index is in [`llms.txt`](https://github.com/blaiszik/mintfig/blob/main/llms.txt).

## MCP server and MCP App

`mintfig mcp` is a stdio JSON-RPC server with no dependencies beyond mintfig. `mintfig mcp --install` merges a `mintfig` entry into the `mcpServers` object of `~/.claude.json`, the Claude Desktop config, `~/.cursor/mcp.json`, `~/.gemini/settings.json` and `~/.gemini/antigravity/mcp_config.json`, creating files that do not exist; `--dry-run` shows the plan, `--target` narrows it, `--status` reports it and `--print-config` prints the JSON for manual setup. With Claude Code alone you can run `claude mcp add mintfig -- uvx --from "mintfig[chip]" mintfig mcp`.

Its figure tools return a verified PNG, a 72-column text rendering, computed `facts`, a `ship` verdict and, in hosts that support MCP Apps, an interactive `ui://mintfig/figure` view with hover-to-cite:

- `mint_explain`: a figure from a JSON spec (takeaway and panels).
- `mint_check` runs the script or notebook you name and audits its figures. It executes that file's code in a subprocess with a timeout and closed stdin, with your user's permissions; it is not a sandbox. Only `.py` and `.ipynb` are accepted, the timeout is `MINTFIG_MCP_CHECK_TIMEOUT` (default 60 s), the optional `python` argument must be a Python interpreter (use it when the script needs the project's packages), unknown arguments are errors, and `strict_claims: true` (also on `mint_explain`) makes a `claim_number_mismatch` block `ship`. When no `python` is given, `mint_check` and `mintfig check` use a `.venv/bin/python` found next to the script.
- `mint_compose`: a finished journal plate from data files or panel objects, returned as an image with its legend, facts and checks. `help="kinds"` lists the panel forms; `figure` and `edits` change a saved plate.
- `mint_plot_file`, `mint_card`, `mint_edit`, `mint_diff` and `mint_chip`: plot a data file, build a KPI card, edit a saved figure, diff two benchmark runs, and draw a mintchip chip or table.

## Hook

`mintfig hook --install --global` adds a `PostToolUse` entry to `~/.claude/settings.json`, and to `~/.cursor/hooks.json` and `~/.codex/hooks.json` (Codex asks you to trust it with `/hooks`) when those agents are installed; without `--global` it writes to the project's `.claude/settings.json`. It is idempotent and keeps your other settings; `--status` and `--uninstall` do what they say, and `MINTFIG_DISABLE_HOOK=1` pauses it.

It fires after a Write, Edit, MultiEdit or NotebookEdit (Codex: `apply_patch`; Cursor: file edits). For a `.py` or `.ipynb` file that imports Matplotlib or seaborn it runs nothing: it reads the file and tells the agent to run `mintfig check <file>` before sharing, so the run goes through the agent's normal permission prompt; it does not repeat itself for unchanged content in a session. Other files get no response, and it never fires on Bash. Automatic checking needs both `mintfig hook --install --auto-run` and `MINTFIG_HOOK_AUTORUN=1` in the agent's environment. It then executes the edited file's code with your permissions, in an isolated subprocess with a timeout; a filter only skips obvious non-plot scripts (imports outside a short list that excludes scipy, file writers, URLs, dynamic code or backend changes). `--bash` with `MINTFIG_HOOK_BASH=1` adds audits after `python plot.py`. `mintfig hook --status` shows which mode is installed. Cursor does not document passing hook output to its agent, so there the note may not appear.

## Claude Code plugin

`claude plugin install mintfig --marketplace https://github.com/blaiszik/mintfig.git`, or inside Claude Code `/plugin marketplace add blaiszik/mintfig` then `/plugin install mintfig@mintfig`. The plugin bundles the skill, the MCP server, the hook and a `/mintfig:check` command; see the [plugin guide](https://github.com/blaiszik/mintfig/blob/main/plugins/claude-code/README.md).

## Gemini CLI and Antigravity

The repository ships a `gemini-extension.json` manifest and [`GEMINI.md`](https://github.com/blaiszik/mintfig/blob/main/GEMINI.md). The command `gemini extensions install https://github.com/blaiszik/mintfig` has not been verified yet; `mintfig skill --install --global` and `mintfig mcp --install` cover both hosts in the meantime.

## CI pull-request gate

The [`mintfig-check` GitHub Action](https://github.com/blaiszik/mintfig/blob/main/.github/actions/mintfig-check/README.md) audits changed `.py` scripts, `.ipynb` notebooks and journal `.pdf` plates on every pull request.
