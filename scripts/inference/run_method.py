"""Run one inference method (HF-SMC-ABC, HF-NPE, HF-SNPE or MF-SBI).

Method settings come from a YAML preset:

* ``--preset default``: ``configs/methods/<method>.yaml`` (settings used for the
  results in ``data/``).
* ``--preset alternative``: ``configs/methods/alternative/<method>.yaml``
  (APT loss, multi-round SMC-ABC, rejection-bounded proposals, box prior).
* ``--method_config PATH``: any other YAML file (overrides ``--preset``).

Individual switches can then be overridden with explicit flags (``--loss_mode``,
``--n_ensemble``, ``--validation_fraction``, ``--proposal_bounds_mode``,
``--smc_mode``, ``--num_initial_pop``, ``--epsilon_decay``,
``--kernel_variance_scale``, ``--baseline_drop_on_fail``) or generically with
``--set key=value`` (repeatable; values are parsed as YAML scalars).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METHODS = ("hf_smc_abc", "hf_npe", "hf_snpe", "mf_sbi")
PRESETS = ("default", "alternative")


def preset_config_path(method: str, preset: str) -> Path:
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, got {preset!r}")
    base = PROJECT_ROOT / "configs" / "methods"
    return (base / f"{method}.yaml") if preset == "default" else (base / preset / f"{method}.yaml")


def _parse_scalar(raw: str) -> Any:
    import yaml

    return yaml.safe_load(raw)


def build_method_config(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve preset/YAML + explicit flags + ``--set`` overrides into one dict."""
    from prism_vertex.config.loaders import load_yaml

    path = Path(args.method_config) if args.method_config else preset_config_path(args.method, args.preset)
    cfg: dict[str, Any] = dict(load_yaml(path) or {}) if path.is_file() else {}
    try:
        cfg["_config_source"] = str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        cfg["_config_source"] = path.name

    explicit = {
        "loss_mode": args.loss_mode,
        "n_ensemble": args.n_ensemble,
        "validation_fraction": args.validation_fraction,
        "proposal_bounds_mode": args.proposal_bounds_mode,
        "smc_mode": args.smc_mode,
        "num_initial_pop": args.num_initial_pop,
        "epsilon_decay": args.epsilon_decay,
        "kernel_variance_scale": args.kernel_variance_scale,
        "baseline_drop_on_fail": args.baseline_drop_on_fail,
    }
    for key, val in explicit.items():
        if val is not None:
            cfg[key] = val
    if args.n_ensemble is not None:
        cfg.pop("ensemble_size", None)
    if args.loss_mode is not None:
        cfg.pop("force_first_round_loss", None)
    for item in args.set or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        cfg[key.strip()] = _parse_scalar(raw)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", "--experiment", dest="exp", required=True, help="proliferating_vertex | nonproliferating_vertex")
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--obs_id", type=int, default=0, help="0 = primary observation (theta* for proliferating)")
    ap.add_argument("--obs_ids", default=None, help="comma-separated obs ids (overrides --obs_id)")
    ap.add_argument(
        "--calibration_obs",
        action="store_true",
        help="target the SBC/TARP calibration observations in observations/obs_XX/ "
        "(requires PRISM_VERTEX_RUN_GROUP, e.g. 'calibration')",
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget_hf", type=int, required=True)
    ap.add_argument("--budget_lf", type=int, default=0)
    ap.add_argument("--num_posterior_samples", type=int, default=2000)
    ap.add_argument("--preset", choices=list(PRESETS), default="default")
    ap.add_argument("--method_config", default=None, help="YAML file (overrides --preset)")
    ap.add_argument("--experiment_config", default=None)
    ap.add_argument("--results_root", default="data")
    # Algorithmic switches (None = keep the preset value).
    ap.add_argument("--loss_mode", choices=["ml", "apt"], default=None, help="hf_snpe / mf_sbi")
    ap.add_argument("--n_ensemble", type=int, default=None, help="mf_sbi: 1 = single network")
    ap.add_argument("--validation_fraction", type=float, default=None)
    ap.add_argument("--proposal_bounds_mode", choices=["clip", "rejection"], default=None, help="mf_sbi")
    ap.add_argument("--smc_mode", choices=["single_round_rejection", "multi_round"], default=None, help="hf_smc_abc")
    ap.add_argument("--num_initial_pop", type=int, default=None, help="hf_smc_abc")
    ap.add_argument("--epsilon_decay", type=float, default=None, help="hf_smc_abc")
    ap.add_argument("--kernel_variance_scale", type=float, default=None, help="hf_smc_abc")
    ap.add_argument(
        "--baseline_drop_on_fail",
        type=_parse_scalar,
        default=None,
        metavar="{true,false}",
        help="drop failed simulations from training (true) or keep failure summaries (false)",
    )
    ap.add_argument(
        "--timestep_mode",
        choices=["adaptive", "fixed"],
        default=None,
        help="Chaste time stepping (exports PRISM_VERTEX_TIMESTEP_MODE). Default: experiment config "
        "'timestep_mode', else the model default (proliferating: adaptive, pupal: fixed)",
    )
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="generic method-config override")
    ap.add_argument("--print_config", action="store_true", help="print the resolved method config and exit")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    method_cfg = build_method_config(args)
    if args.print_config:
        import json

        print(json.dumps(method_cfg, indent=2, sort_keys=True, default=str))
        return

    from prism_vertex.config.loaders import load_yaml
    from prism_vertex.runners.run_method import run_method, run_method_for_obs_ids

    exp_cfg = load_yaml(args.experiment_config) if args.experiment_config else {}
    timestep_mode = args.timestep_mode or (exp_cfg or {}).get("timestep_mode")
    if timestep_mode:
        from prism_vertex.simulator.timestep_mode import set_timestep_mode

        set_timestep_mode(str(timestep_mode))
    common = dict(
        experiment_id=args.exp,
        method=args.method,
        seed=args.seed,
        budget_hf=args.budget_hf,
        budget_lf=args.budget_lf,
        num_posterior_samples=args.num_posterior_samples,
        method_config=method_cfg,
        experiment_config=exp_cfg,
        results_root=args.results_root,
        calibration=bool(args.calibration_obs),
    )
    if args.obs_ids:
        obs_ids = [int(v.strip()) for v in str(args.obs_ids).split(",") if v.strip()]
        for d in run_method_for_obs_ids(obs_ids=obs_ids, **common):
            print(str(d))
    else:
        print(str(run_method(obs_id=args.obs_id, **common)))


if __name__ == "__main__":
    main()
