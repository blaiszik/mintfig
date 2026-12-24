# mintfig command line

Every command takes `--help`. Exit codes are stable (see the [stability policy](STABILITY_POLICY.md)): `0` the figure can ship, `1` it needs fixes, `2` an error such as a missing or unsupported file.

```bash
# Audit existing figures (zero rewrite)
mintfig check plot.py --claim "..." --width chat --json
mintfig check plot.py --claim "..." --strict-claims      # a contradicted number blocks (exit 1)
mintfig check plot.py --python .venv/bin/python     # use the project's interpreter and packages
mintfig check analysis.ipynb --json

# Plot, diff, watch and KPI cards (PNG, Markdown, or 2×4 dot-matrix terminal)
mintfig inspect data.csv
mintfig plot data.csv --kind auto --takeaway auto --out fig.png
mintfig plot data.csv --matrix --style obsidian
mintfig watch train.csv --matrix --style obsidian --width auto
mintfig diff main_bench.json pr_bench.json --matrix
mintfig card spec.json --out card.png --pair            # light/dark <picture> (or --terminal)
mintfig edit fig.png --style folio --out fig2.png

# Showcase, diagnostics, agent wiring and publication bundles
uvx mintfig demo --html showcase.html
mintfig doctor --json
mintfig skill --install --global
mintfig hook --install --global
mintfig mcp --install --dry-run
mintfig run plot.py --journal nature --bundle out/ --json   # needs pip install "mintfig[pub]"
```

## `mintfig check`

`mintfig check` runs the script or notebook you name (it executes your code) and audits each Matplotlib figure it draws, as `mint.check` does in Python. It accepts `.py`, `.ipynb` and, with `pip install "mintfig[pub]"`, journal `.pdf` plates. Any other file, or a missing one, exits `2` with a fix hint on stderr, or a JSON object with `ok: false`, `error` and `fix_hint` under `--json`; a data file gets a pointer to `mintfig plot` or `mintfig inspect`.

`--python` picks the interpreter that runs the script; without it, mintfig looks for the project's `.venv`, `VIRTUAL_ENV` or `CONDA_PREFIX`, so `uvx mintfig check plot.py` still finds packages such as pandas or scipy.

`--strict-claims` (on `check`, `plot` and `explain`, or `MINTFIG_STRICT_CLAIMS=1`) makes a `claim_number_mismatch` block `ship`; by default it is a warning, and `claim_number_unverified` is never a failure. See [the claim check](claim-check.md).

In Jupyter or IPython, `%load_ext mintfig` checks each new Matplotlib figure after its cell runs and adds a `%mintfig_check` line magic.

## `mintfig plot`

`mintfig plot` reads CSV, TSV and JSON, plus the output formats of `hyperfine`, `pytest-benchmark`, `go test -bench`, `cargo bench` and JUnit XML, picks a form with `--kind auto`, and can draft the takeaway with `--takeaway auto`.

## `mintfig compose`

`mintfig compose [plate.json | fig.png | data files...] [--takeaway T] [--out F]... [--bundle DIR] [--page PNG] [--journal J] [--look L] [--layout "aab/ccd"] [--control C] [--focus A,B] [--set b.log=true] [--review] [--json]`

Draws a finished journal plate. `--blueprint NAME --into DIR` writes a starter plate with its data files, `--blueprint list` names them, and `--kinds [KIND]` lists the panel forms or one form's arguments. A PNG saved by compose is also an input. Exit `0` ready, `1` blocked by a check, `2` error.

## Colour

The CLI colours output only when stdout is a terminal, so piped output and log files stay plain. `FORCE_COLOR=1` keeps colour in a pipe; `--no-color`, `NO_COLOR=1` or `TERM=dumb` always turn it off. Without colour, terminal charts tell series apart by glyph and line texture.
