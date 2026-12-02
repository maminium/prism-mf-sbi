#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prism_vertex.benchmark.comparison_paths import results_dir
from scripts.figures._lib.panels_fig3 import plot_manuscript_fig3
from scripts.figures._lib.output_formats import manuscript_fig_stem

PAPER_DPI = 300


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_root", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--out_stem", type=Path, default=None)
    ap.add_argument("--obs_id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=PAPER_DPI)
    args = ap.parse_args()

    exp_dir = results_dir(args.results_root)
    out_stem = args.out_stem or manuscript_fig_stem(exp_dir, 3)
    png, pdf = plot_manuscript_fig3(
        exp_dir, out_stem, obs_id=args.obs_id, seed=args.seed, dpi=args.dpi
    )
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
