# Upgrading

The full history is in the [changelog](https://github.com/blaiszik/mintfig/blob/main/CHANGELOG.md); compatibility rules are in the [stability policy](STABILITY_POLICY.md).

## From 0.3.x to the next release

- In `mint.check` and `mint.explain`, the takeaway check now reports a contradicted number (`claim_number_mismatch`, with the closest true value) and numbers it could not check (`claim_number_unverified`); neither blocks `ship` by default; `strict_claims=True` / `MINTFIG_STRICT_CLAIMS=1` / `--strict-claims` make a contradiction block. Only a number tied to a named item whose quantity the figure plots can be a mismatch, and hedging does not hide one. Write the number the data gives, or drop it. Every issue now carries `blocks_ship`; [docs/claim-check.md](https://github.com/blaiszik/mintfig/blob/main/docs/claim-check.md) has the measured rates.
- With no `highlight=` or `baseline=`, a one-colour panel takes its emphasis from the items the takeaway names, reported under `summary["emphasis_inferred"]`. Pass `highlight=` (or `highlight=[]`) to choose it yourself.
- The hook no longer executes edited files and never fires on Bash by default. After an edit of a `.py`/`.ipynb` file that imports Matplotlib or seaborn it asks the agent to run `mintfig check <file>`. Existing installs become suggest-only on upgrade; reinstall with `mintfig hook --install` (add `--global` if you installed it globally) to pick up the new matcher. Automatic checking is opt-in: `mintfig hook --install --auto-run` plus `MINTFIG_HOOK_AUTORUN=1`, and `--bash`/`MINTFIG_HOOK_BASH=1` now require it. Codex hooks moved to `~/.codex/hooks.json`.
- CLI colour is off when stdout is not a terminal; set `FORCE_COLOR=1` to keep it in a pipe.
- `mintfig check` on a missing or unsupported file exits `2` with a fix hint (a JSON object under `--json`) instead of a traceback.
- MCP `mint_check` accepts only `.py` and `.ipynb`, runs them in a subprocess with a timeout, requires `python` to be a real Python interpreter, and rejects unknown arguments.

## From 0.2 to 0.3

- Publication helpers moved to `mint.pub.*`; `mint.Plate` and `mint.figure` stay top-level.
- Themes moved to `mint.themes`, audit helpers to `mint.audit`, skill helpers to `mint.skill`.
- `explain_from_spec` became `mint.load(spec)`.
- Renderers are methods: `fig.to_html()`, `fig.to_text()`, `fig.show()`.
- PDF checks need `pip install "mintfig[pub]"`.
