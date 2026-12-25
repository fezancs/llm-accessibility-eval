#!/usr/bin/env bash
# Package the paper as a self-contained LaTeX folder (compiles anywhere, e.g. Overleaf) plus PDF:
#   paper-local/final/                     main.tex, refs.bib, generated/{results,figures}, main.pdf
#   paper-local/final-latex.zip            the same folder without build logs
# The generated inputs (values, tables, figures) are copied from the analysis output of the local
# run (experiments/results/local-run-2026-11, written by `python -m analysis.run_all --paper ...`);
# main.tex is copied with \resdir pointing at the local copy. Nothing is edited by hand.
# The bundle is built with Tectonic to prove it compiles on its own.
set -euo pipefail
cd "$(dirname "$0")"
SRC=../experiments/results/local-run-2026-11
OUT=final
# extra_values.tex is not written by run_all: refresh it before copying, so check_keys does not find it stale. Its
# values come from the logs (serving speed, GPU memory, E1 diagnostics) and from the stored list of completed E2
# steps that lack a requested part (results/e2-request-parts-2026-12/steps.jsonl). e2_sizes_values.tex (the later
# long sessions of 2026-12, local/e2_sizes_values.py) is copied as it is in the repository; the test
# experiments/tests/test_e2_sizes_values.py compares it with what its script writes from the run data.
(cd ../experiments && .venv/bin/python local/extra_values.py > /dev/null)
# The keys are checked before the old bundle is removed: a failed check leaves final/ and the zip as they were.
# check_keys.py exits 1 for a missing key, for a key defined twice and for stale values. ALLOW_MISSING=1 waives
# that for a draft, but never a key defined twice: the PDF would show the later value without any marker.
# Nor a check that did not run to its end (no summary line): it could not have named such a key.
rc=0; out=$(python3 check_keys.py) || rc=$?; printf '%s\n' "$out"
case "$out" in *" keys used, "*) ;; *)
  echo "check_keys.py did not run to its end (exit $rc, see above): not waived by ALLOW_MISSING" >&2; exit 1;; esac
case "$out" in *"  defined twice:"*)
  echo "a \\res key is defined twice (see above): the PDF would show the later value without a marker (not waived by ALLOW_MISSING)" >&2; exit 1;; esac
[ "$rc" -eq 0 ] || [ "${ALLOW_MISSING:-0}" = 1 ] \
  || { echo "missing \\res keys or stale values (see above): the bundle would show red markers or old values (ALLOW_MISSING=1 for a draft)" >&2; exit 1; }
rm -rf "$OUT" final-latex.zip
mkdir -p "$OUT/generated/results" "$OUT/generated/figures"
cp "$SRC"/results/*.tex "$OUT/generated/results/"
if compgen -G "$SRC/figures/*.pdf" > /dev/null; then cp "$SRC"/figures/*.pdf "$OUT/generated/figures/"; fi
cp refs.bib "$OUT/"
if compgen -G "sections/*.tex" > /dev/null; then mkdir -p "$OUT/sections"; cp sections/*.tex "$OUT/sections/"; fi
sed 's|^\\newcommand{\\resdir}{\.\./experiments/results/local-run-2026-11}|\\newcommand{\\resdir}{generated}|' \
  main.tex > "$OUT/main.tex"
grep -q '^\\newcommand{\\resdir}{generated}' "$OUT/main.tex" || { echo "resdir not rewritten" >&2; exit 1; }
cat > "$OUT/README.md" <<'EOF'
# Paper (self-contained LaTeX)

Compile with any LaTeX distribution (`pdflatex main && bibtex main && pdflatex main && pdflatex main`),
with Tectonic (`tectonic main.tex`) or on Overleaf (upload this folder or the zip).

`generated/` holds the values (`results/values.tex`, `results/extra_values.tex`,
`results/e2_sizes_values.tex`), table bodies and figures written by the project's analysis code from
the logged model responses (`experiments/analysis/run_all.py`, `experiments/local/extra_values.py`,
`experiments/local/e2_sizes_values.py`). Do not edit them by hand; regenerate them in the repository
and re-run `paper-local/make_bundle.sh`.
EOF
(cd "$OUT" && "${TECTONIC:-tectonic}" --keep-logs main.tex > build.log 2>&1) || { tail -30 "$OUT/build.log"; exit 1; }
(cd "$OUT" && zip -qr ../final-latex.zip main.tex refs.bib README.md generated main.pdf $( [ -d sections ] && echo sections ))
echo "bundle: $(pwd)/$OUT  (PDF: $(pwd)/$OUT/main.pdf, zip: $(pwd)/final-latex.zip)"
