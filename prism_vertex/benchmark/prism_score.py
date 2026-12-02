from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

PAPER_PUPAL_REGIME: dict[str, str] = {
    "lf_DT2": "Efficiency-optimal",
    "lf_DT5": "Efficiency-optimal",
    "lf_DT10": "Efficiency-optimal",
    "lf_T05": "Efficiency-optimal",
    "lf_T0125": "Fidelity-bound",
    "lf_T025": "Fidelity-bound",
    "lf_MESH4": "Fidelity-bound",
    "lf_MESH8": "Fidelity-bound",
    "lf_HONEY": "Fidelity-bound",
    "lf_R1": "Affordability-bound",
    "lf_R2": "Affordability-bound",
    "lf_R5": "Affordability-bound",
    "lf_VORO_RELAX5": "Affordability-bound",
}

PAPER_PUPAL_LF_IDS: tuple[str, ...] = tuple(PAPER_PUPAL_REGIME.keys())

PRISM_EQ8_FORMULA = (
    r"$\mathrm{PRISM}(j)=\dfrac{\sigma_j\,|R^{2}|\,|\rho_{\min}|}"
    r"{(1+\mathrm{MMD}_{\mathrm{norm}})\,c_j}$"
)


def prism_accuracy_term(r2: float, rho_min: float, mmd_norm: float) -> float:
    if not np.isfinite(r2) or not np.isfinite(rho_min) or not np.isfinite(mmd_norm):
        return float("nan")
    sigma = 1.0 if (r2 >= 0.0 and rho_min >= 0.0) else -1.0
    return float(sigma * abs(r2) * abs(rho_min) / (1.0 + mmd_norm))


def prism_eq8(r2: float, rho_min: float, mmd_norm: float, cost_ratio: float) -> float:
    c = float(cost_ratio)
    if c <= 0.0:
        return float("nan")
    num = prism_accuracy_term(r2, rho_min, mmd_norm)
    if not np.isfinite(num):
        return float("nan")
    return float(num / c)


def attach_prism_eq8(feat: pd.DataFrame) -> pd.DataFrame:
    out = feat.copy()

    def _parts(row: pd.Series) -> tuple[float, float, float]:
        num = prism_accuracy_term(float(row["R2_A"]), float(row["rho_min"]), float(row["mmd_norm"]))
        c = float(row["cost_ratio"])
        if c <= 0.0 or not np.isfinite(num):
            return float("nan"), float("nan"), float("nan")
        return float(num), float(c), float(num / c)

    parts = out.apply(lambda r: pd.Series(_parts(r), index=["S3_num", "S3_den", "S3_val"]), axis=1)
    out[["S3_num", "S3_den", "S3_val"]] = parts
    out["PRISM"] = out["S3_val"]
    out["log10_den"] = np.log10(out["S3_den"].clip(lower=1e-12))
    out["log10_cost"] = np.log10(out["cost_ratio"].clip(lower=1e-12))
    return out


def apply_paper_pupal_regimes(feat: pd.DataFrame, regimes: Mapping[str, str] | None = None) -> pd.DataFrame:
    mapping = dict(regimes or PAPER_PUPAL_REGIME)
    out = feat.copy()
    out = out[out["lf_id"].isin(mapping.keys())].copy()
    out["regime"] = out["lf_id"].map(mapping)
    return out
