#!/usr/bin/env bash
# Build paper-local/main.pdf with Tectonic (a self-contained LaTeX engine; no TeX Live needed).
# Values, tables and figures come from the analysis output of the local run:
#   experiments/results/local-run-2026-11/{results,figures}   (python -m analysis.run_all)
set -euo pipefail
cd "$(dirname "$0")"
python3 check_keys.py || echo "(draft: see the lines above; a missing key is shown in red, a key defined twice or stale values are not)"
"${TECTONIC:-tectonic}" --keep-logs main.tex
echo "built $(pwd)/main.pdf"
