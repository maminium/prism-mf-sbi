"""Metric tables vs posteriors, and the figure pipeline entry points.

The full figure regeneration (~15 min) is opt-in:

    PRISM_VERTEX_TEST_FIGURES=1 .venv/bin/python -m unittest tests.test_data_and_figures
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_FIGS = ROOT.parent / "8th Mo" / "8 latest" / "Figs"


class MetricsVsPosteriorsTest(unittest.TestCase):
    def test_all_tables_recompute_from_posteriors(self) -> None:
        from scripts.verify_metrics_vs_posteriors import run_all

        results = run_all()
        for r in results:
            self.assertEqual(r.n_failed, 0, f"{r.name}: {r.failures[:5]}")
            self.assertGreater(r.n_checked, 0, r.name)


class Fig3BaselineTest(unittest.TestCase):
    def test_hf_baselines_are_five_seed_mean_sd(self) -> None:
        from scripts.figures._lib.fig3_nltp_translation import hf_baseline_nltp_across_seeds

        stats = hf_baseline_nltp_across_seeds(ROOT / "data" / "proliferating_vertex")
        # Values read off paper Fig 3B (lines and grey bands).
        expected = {"hf_smc_abc": (-0.08, 0.31), "hf_npe": (-4.40, 0.89), "hf_snpe": (-6.37, 1.74)}
        for method, (mean, sd) in expected.items():
            m, s, n = stats[method]
            self.assertEqual(n, 5, method)
            self.assertAlmostEqual(m, mean, delta=0.02, msg=method)
            self.assertAlmostEqual(s, sd, delta=0.02, msg=method)


class StaticFigureTest(unittest.TestCase):
    @unittest.skipUnless(PAPER_FIGS.is_dir(), "manuscript figures not available")
    def test_static_figures_byte_identical_to_paper(self) -> None:
        for n in (1, 8):
            ours = (ROOT / "figures" / "static" / f"fig{n}.png").read_bytes()
            paper = (PAPER_FIGS / f"fig{n}.png").read_bytes()
            self.assertEqual(ours, paper, f"fig{n}")


class PlotAllCliTest(unittest.TestCase):
    def test_help(self) -> None:
        out = subprocess.run(
            [sys.executable, "-m", "scripts.figures.plot_all", "--help"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("--figures", out.stdout)

    @unittest.skipUnless(os.environ.get("PRISM_VERTEX_TEST_FIGURES") == "1", "set PRISM_VERTEX_TEST_FIGURES=1")
    def test_reproduce_figures_end_to_end(self) -> None:
        subprocess.run(["bash", "reproduce_figures.sh"], cwd=ROOT, check=True)
        for n in range(1, 9):
            self.assertTrue((ROOT / "figures" / f"fig{n}.png").is_file(), n)
            self.assertTrue((ROOT / "figures" / f"fig{n}.pdf").is_file() or n in (1, 8), n)


if __name__ == "__main__":
    unittest.main()
