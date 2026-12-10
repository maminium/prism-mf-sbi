#!/usr/bin/env python3
"""Regenerate paper figures 1–8 from the processed data in data/.

Each figure is produced by its own module, run here in a separate process so
that every figure has exactly one entry point.

Mapping (manuscript numbering):
  fig1  — workflow schematic: static artwork, exported from figures/static/
  fig2  — PRISM screening (proliferating)            scripts.figures.plot_fig2
  fig3  — scoreboard + post-training metrics         scripts.figures.plot_fig3
  fig4  — HF-SMC-ABC / HF-NPE / HF-SNPE / MF-SBI     scripts.figures.plot_fig4
  fig5  — MF-SBI calibration (TARP/SBC) at ΔT0.05    scripts.figures.plot_fig5
  fig6  — PRISM + post-training metrics (pupal)      scripts.figures.plot_fig6
  fig7  — pairwise posteriors (pupal)                scripts.figures.plot_fig7
  fig8  — failure map / seed failures / allocation:  exported from figures/static/
          by default; ``--rebuild-fig8`` re-plots panels (a)-(b) from
          lf_selection/cells.csv and composes them with figures/e.png.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALL_FIGURES = ("1", "2", "3", "4", "5", "6", "7", "8")


def _parse_want(s: str) -> list[str]:
    out = [p.strip() for p in s.split(",") if p.strip()]
    bad = [p for p in out if p not in ALL_FIGURES]
    if bad:
        raise SystemExit(f"Unknown figure id(s): {bad}; choose from {ALL_FIGURES}")
    return out


def _run(module: str, *extra: str) -> None:
    cmd = [sys.executable, "-m", module, *extra]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", type=str, default=",".join(ALL_FIGURES), help="Comma-separated figure ids (1..8)")
    ap.add_argument(
        "--rebuild-fig8",
        action="store_true",
        help="Re-plot fig8 panels from data (+ figures/e.png) instead of exporting the submitted composite",
    )
    args = ap.parse_args(argv)

    for fig in _parse_want(args.figures):
        if fig == "1" or (fig == "8" and not args.rebuild_fig8):
            _run("scripts.figures.export_static_figure", "--figure", fig)
        else:
            _run(f"scripts.figures.plot_fig{fig}")


if __name__ == "__main__":
    main()
