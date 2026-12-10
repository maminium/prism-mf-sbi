#!/usr/bin/env bash
# Regenerate manuscript figures 1–8 (PNG + PDF + TIFF + EPS) from the processed data in data/.
#
#   fig1, fig8 : static artwork, exported byte-identical from figures/static/
#   fig2–fig7  : re-plotted from data/ (see scripts/figures/plot_all.py)
#   --rebuild-fig8 : re-plot fig8 panels (a)–(b) from data and compose with figures/e.png
#
# Uses the project virtualenv when present (PYTHON overrides).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
fi
"$PY" -m scripts.figures.plot_all --figures 1,2,3,4,5,6,7,8 "$@"
