"""Configurable algorithmic switches shared by the inference methods.

Defaults live in ``configs/methods/*.yaml`` (the ``default`` preset);
``configs/methods/alternative/*.yaml`` collects the alternative settings
(``--preset alternative`` in ``scripts/inference/run_method.py``).
"""

from __future__ import annotations

from typing import Any, Mapping

PROPOSAL_BOUNDS_MODES = ("clip", "rejection")
LOSS_MODES_ML = {"ml", "mle", "first_round", "uncorrected"}
LOSS_MODES_APT = {"apt", "atomic", "snpe_c", "proposal_corrected", "corrected"}


def resolve_loss_mode(cfg: Mapping[str, Any], default: str = "ml") -> str:
    """Return ``"ml"`` (maximum-likelihood loss on every round) or ``"apt"``
    (atomic SNPE-C / APT proposal correction on non-prior rounds).

    ``force_first_round_loss`` is accepted as a boolean alias: ``True`` -> ``"ml"``,
    ``False`` -> ``"apt"``.  An explicit ``loss_mode`` takes precedence.
    """
    raw = cfg.get("loss_mode", None)
    if raw is None and "force_first_round_loss" in cfg:
        return "ml" if bool(cfg["force_first_round_loss"]) else "apt"
    mode = str(raw if raw is not None else default).lower().strip()
    if mode in LOSS_MODES_ML:
        return "ml"
    if mode in LOSS_MODES_APT:
        return "apt"
    raise ValueError(f"loss_mode must be one of {sorted(LOSS_MODES_ML | LOSS_MODES_APT)}, got {raw!r}")


def resolve_proposal_bounds_mode(cfg: Mapping[str, Any], default: str = "clip") -> str:
    mode = str(cfg.get("proposal_bounds_mode", default)).lower().strip()
    if mode not in PROPOSAL_BOUNDS_MODES:
        raise ValueError(f"proposal_bounds_mode must be one of {PROPOSAL_BOUNDS_MODES}, got {mode!r}")
    return mode


def resolve_n_ensemble(cfg: Mapping[str, Any], default: int = 5) -> int:
    """``n_ensemble`` (or its alias ``ensemble_size``); 1 = single network."""
    raw = cfg.get("n_ensemble", cfg.get("ensemble_size", default))
    n = int(raw)
    if n < 1:
        raise ValueError(f"n_ensemble must be >= 1, got {raw!r}")
    return n


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def parse_bool(raw: Any, *, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    v = str(raw).strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


# Default: HF-NPE, HF-SNPE and MF-SBI drop failed simulations from the
# training set; HF-SMC-ABC keeps them (as a 1e9 distance, i.e. always rejected).
BASELINE_DROP_ON_FAIL_DEFAULTS: dict[str, bool] = {
    "hf_npe": True,
    "hf_snpe": True,
    "mf_sbi": True,
    "hf_smc_abc": False,
}


def resolve_baseline_drop_on_fail(method: str, cfg: Mapping[str, Any] | None) -> bool:
    """``baseline_drop_on_fail`` from the method config, else the per-method default.

    ``True``: rows whose simulation failed are removed before training (the
    number of usable simulations is then below the nominal budget).
    ``False``: failed rows are replaced by the task's failure summary (an
    observation-opposed penalty vector), so every budgeted call yields a row.
    """
    cfg = dict(cfg or {})
    if "baseline_drop_on_fail" in cfg and cfg["baseline_drop_on_fail"] is not None:
        return parse_bool(cfg["baseline_drop_on_fail"], name="baseline_drop_on_fail")
    return BASELINE_DROP_ON_FAIL_DEFAULTS.get(method, False)


SMC_MODES = ("multi_round", "single_round_rejection")


def resolve_smc_initial_population(
    cfg: Mapping[str, Any], *, budget_hf: int, population_size: int
) -> tuple[int, str]:
    """Return ``(num_initial_pop, smc_mode)`` for sbi ``SMCABC``.

    * ``smc_mode="single_round_rejection"`` (default):
      ``min(budget_hf, max(pop+1, initial_round_factor*pop))``.  With
      ``budget_hf=1000, pop=300`` this is 1000 = the whole budget, so sbi never
      enters its SMC loop and the result is rejection ABC (best 300 of 1000).
    * ``smc_mode="multi_round"``: the initial population is
      capped so that at least ``min_smc_budget_fraction`` of the budget (default
      0.5) remains for SMC generations.
    * An explicit integer ``num_initial_pop`` overrides both rules.
    """
    mode = str(cfg.get("smc_mode", "single_round_rejection")).lower().strip()
    if mode not in SMC_MODES:
        raise ValueError(f"smc_mode must be one of {SMC_MODES}, got {mode!r}")
    budget_hf = int(budget_hf)
    pop = int(population_size)
    explicit = cfg.get("num_initial_pop", None)
    if explicit is not None:
        n0 = int(explicit)
    elif mode == "single_round_rejection":
        factor = int(cfg.get("initial_round_factor", 5))
        n0 = min(budget_hf, max(pop + 1, factor * pop))
    else:
        factor = int(cfg.get("initial_round_factor", 5))
        frac = float(cfg.get("min_smc_budget_fraction", 0.5))
        if not (0.0 < frac < 1.0):
            raise ValueError(f"min_smc_budget_fraction must be in (0,1), got {frac!r}")
        cap = int(budget_hf * (1.0 - frac))
        n0 = min(max(pop + 1, factor * pop), cap)
    n0 = max(pop + 1, min(n0, budget_hf))
    return int(n0), mode
