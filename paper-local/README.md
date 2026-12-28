# Paper: local 8 GB GPU run

`main.tex` is the paper for the local run (eight self-hosted open-weight models on one 8 GB GPU).
`main.pdf` is the latest build.

Every number in the paper is a `\res{key}` macro. The keys are defined in
`experiments/results/local-run-2026-11/results/values.tex`, which
`experiments/analysis/export_latex.py` writes from the logged model responses. The tables and
figures come from the same analysis. Nothing in the results is typed in by hand, except a few planned
or rounded numbers and a few counts that stand in the text as words, for example how many models also
claim conformance for pages that fail axe-core's rules (Section VI);
`experiments/tests/test_axe_only_claims.py` checks that one against the run data. Values that have not
been computed yet show up as a red question mark.

Two more files next to `values.tex` hold keys that `run_all` does not write: `extra_values.tex`
(serving speed, GPU memory, E1 diagnostics and two counts of E2: as keys `e2-parts-...`, how many
completed steps lack a requested part, and as keys `e2-kept-fresh-capped-...`, how many fresh controls
behind DCDI ended at the limit of 10 tool calls) and `e2_sizes_values.tex` (keys `e2-sizes-...`: the
later long sessions of December 2026 in the paragraph "Later sessions", counted from
`experiments/runs/e2-sizes-2026-12/`).

```bash
cd experiments && .venv/bin/python -m analysis.run_all --paper results/local-run-2026-11 \
    --summary results/local-run-2026-11/summary.md      # regenerate values, tables, figures
.venv/bin/python local/e2_request_parts.py                # completed steps that lack a requested part (6 minutes)
.venv/bin/python local/extra_values.py                    # serving speed, GPU memory, E1 diagnostics, those two counts
.venv/bin/python local/e2_sizes_values.py                 # the later long sessions (keys e2-sizes-...)
cd ../paper-local && bash build.sh                        # build main.pdf with Tectonic
python3 check_keys.py                                     # list undefined or repeated keys; flag stale extra values
```

`run_all` does not write `extra_values.tex`; run `local/extra_values.py` after it (from
`experiments/`). `check_keys.py` exits 1 if a key is missing, if a key is defined more than once,
or if `extra_values.tex` is more than two seconds older than `values.tex`. `make_bundle.sh` runs
`local/extra_values.py` itself and checks the keys before it removes the old bundle; `ALLOW_MISSING=1`
lets a draft through with missing keys, never with a key that is defined twice or when
`check_keys.py` could not run to its end.
`local/e2_sizes_values.py` reads only the later sessions and the published E2 step scores, so it
needs no new run after `run_all`; it stops without writing if the rows of a session are not whole
or if one of its counts for the published Qwen3 8B sessions differs from `values.tex` (the full
list is at the top of the script). `experiments/tests/test_e2_sizes_values.py` checks that the
file in the repository is what the script writes.

`build.sh` uses [Tectonic](https://tectonic-typesetting.github.io), which needs no TeX
installation. Any LaTeX distribution works too: run `pdflatex main && bibtex main`, then
`pdflatex main` twice.
