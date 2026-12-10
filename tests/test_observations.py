"""Primary vs calibration observations (no Chaste needed)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROLIF_OBS = ROOT / "data" / "proliferating_vertex" / "observations"


class ProliferatingObservationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from prism_vertex.experiments import get_task

        cls.task = get_task("proliferating_vertex")

    def test_obs0_is_primary_root_observation(self) -> None:
        x0 = np.asarray(self.task.get_observation(0), dtype=float).reshape(-1)
        root = np.load(PROLIF_OBS / "s_obs.npy").astype(float).reshape(-1)
        np.testing.assert_allclose(x0, root)

    def test_obs0_theta_is_theta_star(self) -> None:
        th = np.asarray(self.task.get_true_parameters(0), dtype=float).reshape(-1)
        np.testing.assert_allclose(th, [0.12, 0.04])

    def test_obs0_differs_from_calibration_obs_00(self) -> None:
        # observations/obs_00/s_obs.npy is a *calibration* draw.
        x0 = np.asarray(self.task.get_observation(0), dtype=float).reshape(-1)
        cal = np.asarray(self.task.get_observation(0, calibration=True), dtype=float).reshape(-1)
        np.testing.assert_allclose(cal, np.load(PROLIF_OBS / "obs_00" / "s_obs.npy").reshape(-1))
        self.assertFalse(np.allclose(x0, cal))

    def test_calibration_obs_k_reads_obs_dir(self) -> None:
        cal = np.asarray(self.task.get_observation(3, calibration=True), dtype=float).reshape(-1)
        np.testing.assert_allclose(cal, np.load(PROLIF_OBS / "obs_03" / "s_obs.npy").reshape(-1))

    def test_non_primary_id_uses_obs_dir(self) -> None:
        # Only id 0 is redirected to the primary root observation; other ids keep
        # the per-id obs_XX layout, so they agree with calibration=True.
        np.testing.assert_allclose(
            np.asarray(self.task.get_observation(3)).reshape(-1),
            np.asarray(self.task.get_observation(3, calibration=True)).reshape(-1),
        )
        np.testing.assert_allclose(
            np.asarray(self.task.get_true_parameters(3)).reshape(-1),
            np.asarray(self.task.get_true_parameters(3, calibration=True)).reshape(-1),
        )


class CalibrationRunDirTest(unittest.TestCase):
    def test_calibration_requires_run_group(self) -> None:
        import os

        from prism_vertex.runners.run_method import _resolve_inference_run_dir

        old = os.environ.pop("PRISM_VERTEX_RUN_GROUP", None)
        try:
            with self.assertRaises(ValueError):
                _resolve_inference_run_dir(
                    exp_dir=Path("/nonexistent"),
                    method="hf_npe",
                    budget_hf=10,
                    budget_lf=0,
                    obs_id=3,
                    seed=0,
                    task=None,
                    calibration=True,
                )
            os.environ["PRISM_VERTEX_RUN_GROUP"] = "calibration"
            path, _, _ = _resolve_inference_run_dir(
                exp_dir=Path("/x"),
                method="hf_npe",
                budget_hf=10,
                budget_lf=0,
                obs_id=3,
                seed=0,
                task=None,
                calibration=True,
            )
            self.assertIn("calibration", path.parts)
            self.assertEqual(path.parts[-2:], ("obs_03", "seed_00"))
        finally:
            os.environ.pop("PRISM_VERTEX_RUN_GROUP", None)
            if old is not None:
                os.environ["PRISM_VERTEX_RUN_GROUP"] = old


if __name__ == "__main__":
    unittest.main()
