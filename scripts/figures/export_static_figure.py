#!/usr/bin/env python3
"""Export a static (non-data) manuscript figure.

Figures 1 (workflow schematic) and 8 (composite with the hand-drawn panel (c)
schematic) are artwork, not data plots.  Their final versions are
kept byte-identical in ``figures/static/figN.{png,pdf}``; this script copies them
to ``figures/figN.{png,pdf}`` and writes the PLOS TIFF/EPS derivatives.  Use
``python -m scripts.figures.plot_fig8`` to re-plot fig8 panels (a)-(b) from data.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.figures._lib.output_formats import export_external_png_submission_formats  # noqa: E402

STATIC_FIGURES = ("1", "8")


def export_static_figure(fig: str, figures_dir: Path = PROJECT_ROOT / "figures") -> Path:
    if fig not in STATIC_FIGURES:
        raise ValueError(f"fig{fig} is not a static figure (static: {STATIC_FIGURES})")
    src_dir = figures_dir / "static"
    png_src = src_dir / f"fig{fig}.png"
    if not png_src.is_file():
        raise FileNotFoundError(f"Missing static master {png_src}")
    png = figures_dir / f"fig{fig}.png"
    shutil.copy2(png_src, png)
    pdf_src = src_dir / f"fig{fig}.pdf"
    if pdf_src.is_file():
        shutil.copy2(pdf_src, figures_dir / f"fig{fig}.pdf")
    export_external_png_submission_formats(png)
    return png


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figure", choices=STATIC_FIGURES, required=True)
    args = ap.parse_args(argv)
    png = export_static_figure(args.figure)
    print(f"Wrote {png} (+ TIFF/EPS) from figures/static/")


if __name__ == "__main__":
    main()
