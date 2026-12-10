"""Configurable method switches: parsing, presets, CLI and dispatch helpers."""

from __future__ import annotations

import os
import unittest

import numpy as np


class ResolverTest(unittest.TestCase):
    def test_loss_mode(self) -> None:
        from prism_vertex.inference.method_options import resolve_loss_mode

        self.assertEqual(resolve_loss_mode({}), "ml")
        self.assertEqual(resolve_loss_mode({"loss_mode": "apt"}), "apt")
        self.assertEqual(resolve_loss_mode({"loss_mode": "atomic"}), "apt")
        self.assertEqual(resolve_loss_mode({"force_first_round_loss": True}), "ml")
        self.assertEqual(resolve_loss_mode({"force_first_round_loss": False}), "apt")
        self.assertEqual(resolve_loss_mode({"loss_mode": "ml", "force_first_round_loss": False}), "ml")
        with self.assertRaises(ValueError):
            resolve_loss_mode({"loss_mode": "nope"})

    def test_bounds_and_ensemble(self) -> None:
        from prism_vertex.inference.method_options import resolve_n_ensemble, resolve_proposal_bounds_mode

        self.assertEqual(resolve_proposal_bounds_mode({}), "clip")
        self.assertEqual(resolve_proposal_bounds_mode({"proposal_bounds_mode": "rejection"}), "rejection")
        with self.assertRaises(ValueError):
            resolve_proposal_bounds_mode({"proposal_bounds_mode": "wrap"})
        self.assertEqual(resolve_n_ensemble({}), 5)
        self.assertEqual(resolve_n_ensemble({"ensemble_size": 3}), 3)
        self.assertEqual(resolve_n_ensemble({"n_ensemble": 1, "ensemble_size": 3}), 1)
        with self.assertRaises(ValueError):
            resolve_n_ensemble({"n_ensemble": 0})

    def test_drop_on_fail(self) -> None:
        from prism_vertex.inference.method_options import resolve_baseline_drop_on_fail

        self.assertTrue(resolve_baseline_drop_on_fail("hf_npe", {}))
        self.assertFalse(resolve_baseline_drop_on_fail("hf_smc_abc", {}))
        self.assertFalse(resolve_baseline_drop_on_fail("hf_npe", {"baseline_drop_on_fail": "false"}))
        self.assertTrue(resolve_baseline_drop_on_fail("hf_smc_abc", {"baseline_drop_on_fail": True}))

    def test_smc_initial_population(self) -> None:
        from prism_vertex.inference.method_options import resolve_smc_initial_population

        n0, mode = resolve_smc_initial_population({}, budget_hf=1000, population_size=300)
        self.assertEqual((n0, mode), (1000, "single_round_rejection"))  # default: whole budget
        n0, mode = resolve_smc_initial_population({"smc_mode": "multi_round"}, budget_hf=1000, population_size=300)
        self.assertEqual(mode, "multi_round")
        self.assertLess(n0, 1000)
        self.assertLessEqual(n0, 500)
        self.assertGreater(n0, 300)
        n0, _ = resolve_smc_initial_population({"num_initial_pop": 400}, budget_hf=1000, population_size=300)
        self.assertEqual(n0, 400)
        with self.assertRaises(ValueError):
            resolve_smc_initial_population({"smc_mode": "x"}, budget_hf=1000, population_size=300)


class ProfileAndCliTest(unittest.TestCase):
    def _cfg(self, *argv: str) -> dict:
        from scripts.inference.run_method import build_method_config, build_parser

        return build_method_config(build_parser().parse_args(list(argv)))

    def test_default_preset(self) -> None:
        from prism_vertex.inference.method_options import (
            resolve_loss_mode,
            resolve_n_ensemble,
            resolve_proposal_bounds_mode,
            resolve_smc_initial_population,
        )

        base = ("--exp", "proliferating_vertex", "--seed", "0", "--budget_hf", "1000")
        mf = self._cfg(*base, "--method", "mf_sbi")
        self.assertEqual(resolve_loss_mode(mf), "ml")
        self.assertEqual(resolve_n_ensemble(mf), 5)
        self.assertEqual(float(mf["validation_fraction"]), 0.5)
        self.assertEqual(resolve_proposal_bounds_mode(mf), "clip")
        snpe = self._cfg(*base, "--method", "hf_snpe")
        self.assertEqual(resolve_loss_mode(snpe), "ml")
        smc = self._cfg(*base, "--method", "hf_smc_abc")
        n0, mode = resolve_smc_initial_population(smc, budget_hf=1000, population_size=int(smc.get("population_size", 300)))
        self.assertEqual(mode, "single_round_rejection")
        self.assertEqual(n0, 1000)
        self.assertFalse(smc["baseline_drop_on_fail"])

    def test_alternative_preset(self) -> None:
        from prism_vertex.inference.method_options import resolve_loss_mode, resolve_proposal_bounds_mode

        base = ("--exp", "proliferating_vertex", "--seed", "0", "--budget_hf", "1000", "--preset", "alternative")
        mf = self._cfg(*base, "--method", "mf_sbi")
        self.assertEqual(resolve_loss_mode(mf), "apt")
        self.assertEqual(float(mf["validation_fraction"]), 0.1)
        self.assertEqual(resolve_proposal_bounds_mode(mf), "rejection")
        self.assertEqual(resolve_loss_mode(self._cfg(*base, "--method", "hf_snpe")), "apt")
        self.assertEqual(self._cfg(*base, "--method", "hf_smc_abc")["smc_mode"], "multi_round")
        self.assertEqual(self._cfg(*base, "--method", "hf_npe")["prior_type"], "box")

    def test_explicit_flags_override_preset(self) -> None:
        cfg = self._cfg(
            "--exp", "proliferating_vertex", "--seed", "0", "--budget_hf", "1000", "--method", "mf_sbi",
            "--loss_mode", "apt", "--n_ensemble", "1", "--validation_fraction", "0.2",
            "--proposal_bounds_mode", "rejection", "--baseline_drop_on_fail", "false",
            "--set", "num_rounds=3",
        )
        self.assertEqual(cfg["loss_mode"], "apt")
        self.assertEqual(cfg["n_ensemble"], 1)
        self.assertEqual(cfg["validation_fraction"], 0.2)
        self.assertEqual(cfg["proposal_bounds_mode"], "rejection")
        self.assertEqual(cfg["num_rounds"], 3)
        from prism_vertex.inference.method_options import resolve_baseline_drop_on_fail

        self.assertFalse(resolve_baseline_drop_on_fail("mf_sbi", cfg))
        smc = self._cfg(
            "--exp", "proliferating_vertex", "--seed", "0", "--budget_hf", "1000", "--method", "hf_smc_abc",
            "--smc_mode", "multi_round", "--num_initial_pop", "350", "--epsilon_decay", "0.3",
            "--kernel_variance_scale", "0.8",
        )
        self.assertEqual(
            (smc["smc_mode"], smc["num_initial_pop"], smc["epsilon_decay"], smc["kernel_variance_scale"]),
            ("multi_round", 350, 0.3, 0.8),
        )

    def test_timestep_flag_parses(self) -> None:
        from scripts.inference.run_method import build_parser

        ns = build_parser().parse_args(
            ["--exp", "proliferating_vertex", "--method", "hf_npe", "--seed", "0", "--budget_hf", "10",
             "--timestep_mode", "fixed"]
        )
        self.assertEqual(ns.timestep_mode, "fixed")


class SimulationEnvTest(unittest.TestCase):
    def test_configure_simulation_env(self) -> None:
        from prism_vertex.runners.run_method import _DROP_ENV_KEYS, _configure_simulation_env

        saved = {k: os.environ.get(k) for k in _DROP_ENV_KEYS}
        try:
            self.assertTrue(_configure_simulation_env(method="hf_npe"))
            self.assertTrue(all(os.environ[k] == "1" for k in _DROP_ENV_KEYS))
            self.assertFalse(_configure_simulation_env(method="hf_smc_abc"))
            self.assertTrue(all(os.environ[k] == "0" for k in _DROP_ENV_KEYS))
            self.assertFalse(_configure_simulation_env(method="hf_npe", drop_on_fail=False))
            self.assertTrue(all(os.environ[k] == "0" for k in _DROP_ENV_KEYS))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class BoundsModeDispatchTest(unittest.TestCase):
    def test_sanitize_clip_vs_rejection(self) -> None:
        import torch
        from sbi.utils import BoxUniform

        from prism_vertex.inference.mf_sbi_core import _sanitize_theta_batch

        lo, hi = np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32)
        prior = BoxUniform(torch.zeros(2), torch.ones(2))
        theta = np.array([[0.0001, 0.5], [0.5, 0.9999], [0.3, 0.4]], dtype=np.float32)
        clipped = _sanitize_theta_batch(theta=theta, prior=prior, theta_min=lo, theta_max=hi, bounds_mode="clip")
        kept = _sanitize_theta_batch(theta=theta, prior=prior, theta_min=lo, theta_max=hi, bounds_mode="rejection")
        np.testing.assert_allclose(kept, theta)  # valid rows untouched
        self.assertFalse(np.allclose(clipped[:2], theta[:2]))  # interior margin applied
        np.testing.assert_allclose(clipped[2], theta[2])

    def test_reject_outside_box_stays_inside(self) -> None:
        import torch
        from sbi.utils import BoxUniform

        from prism_vertex.inference.mf_sbi_core import _reject_outside_box

        torch.manual_seed(0)
        prior = BoxUniform(torch.zeros(2), torch.ones(2))
        wide = torch.distributions.Independent(torch.distributions.Normal(torch.full((2,), 0.5), torch.ones(2)), 1)
        out = _reject_outside_box(
            dist=wide, prior=prior, n=200, theta_min=np.zeros(2), theta_max=np.ones(2)
        )
        self.assertEqual(out.shape, (200, 2))
        self.assertTrue(((out >= 0) & (out < 1)).all())
        # Rejection keeps the distribution's shape: no pile-up on the faces.
        self.assertLess(float(np.mean((out < 0.01) | (out > 0.99))), 0.1)


if __name__ == "__main__":
    unittest.main()
