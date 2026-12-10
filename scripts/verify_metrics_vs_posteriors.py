"""Check that the shipped metric tables are reproducible from the shipped posteriors.

Pupal-wing (non-proliferating) model, ``results/metrics/runs_metrics.csv``:
every row is recomputed from its ``posterior_samples.csv`` at the reference
θ̂ (``reference/theta_hat_w165.json``):

* ``post_mean_*``, ``post_std_*`` (population SD), ``mean_std``
* ``nltp`` = −log of a Gaussian KDE (scipy, Scott bandwidth) at θ̂
* ``nrmse`` = RMS of (mean − θ̂)/|θ̂| over parameters
* ``crps`` = mean univariate sample CRPS

and every shipped posterior directory must have exactly one table row.

Proliferating model, ``results/main_method_comparison/runs_metrics_per_seed.csv``:
``nltp_exact`` must equal ``diagnostics.json["nltp_exact"]`` of the matching
run (flow log-density at θ*), and ``accuracy_metrics.csv`` (seed 0) NRMSE /
CRPS / KDE-NLTP must match the seed-0 posterior samples at θ*.

Usage::

    python -m scripts.verify_metrics_vs_posteriors          # prints a summary, exit 1 on mismatch
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prism_vertex.metrics import benchmark_unified as bu  # noqa: E402

NONPROLIF = PROJECT_ROOT / "data" / "nonproliferating_vertex"
PROLIF = PROJECT_ROOT / "data" / "proliferating_vertex"
PUPAL_THETA = ("a_r", "b_0", "k")
PROLIF_THETA = ("lambda", "gamma")


@dataclass
class CheckResult:
    name: str
    n_checked: int = 0
    n_failed: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_checked > 0 and self.n_failed == 0

    def fail(self, msg: str) -> None:
        self.n_failed += 1
        if len(self.failures) < 20:
            self.failures.append(msg)


def _kde_nltp(samples: np.ndarray, theta: np.ndarray) -> float:
    from scipy.stats import gaussian_kde

    return float(-gaussian_kde(samples.T).logpdf(theta)[0])


def pupal_table_run_path(run_dir: str) -> Path:
    """Map a table ``run_dir`` (research layout) to the shipped posterior directory."""
    rel = run_dir.replace("method_phase_s/", "mf_sbi/").replace("method_", "").replace("out5d/", "")
    return NONPROLIF / "results" / "posterior_runs" / rel


def check_pupal_metrics(
    table: Path = NONPROLIF / "results" / "metrics" / "runs_metrics.csv",
    *,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> CheckResult:
    res = CheckResult("pupal runs_metrics.csv vs posterior_samples.csv")
    theta_hat = np.asarray(
        json.loads((NONPROLIF / "reference" / "theta_hat_w165.json").read_text())["theta_hat"], dtype=float
    )
    df = pd.read_csv(table)
    seen: set[Path] = set()
    for _, row in df.iterrows():
        run = pupal_table_run_path(str(row["run_dir"]))
        post = run / "posterior_samples.csv"
        tag = f"{row['method']}/{row.get('lf_id', '')}/{row['run_dir']}"
        if not post.is_file():
            res.n_checked += 1
            res.fail(f"{tag}: no posterior_samples.csv at {post.relative_to(PROJECT_ROOT)}")
            continue
        seen.add(run.resolve())
        s = pd.read_csv(post)[list(PUPAL_THETA)].to_numpy(dtype=float)
        mean = s.mean(axis=0)
        sd = s.std(axis=0)
        expect = {
            **{f"post_mean_{n}": mean[j] for j, n in enumerate(PUPAL_THETA)},
            **{f"post_std_{n}": sd[j] for j, n in enumerate(PUPAL_THETA)},
            "mean_std": float(sd.mean()),
            "nltp": _kde_nltp(s, theta_hat),
            "nrmse": float(np.sqrt(np.mean(((mean - theta_hat) / np.abs(theta_hat)) ** 2))),
            "crps": bu.crps_mean_multivariate(s, theta_hat),
        }
        res.n_checked += 1
        bad = [
            f"{k}: table={float(row[k]):.6g} recomputed={v:.6g}"
            for k, v in expect.items()
            if k in row and not np.isclose(float(row[k]), v, rtol=rtol, atol=atol)
        ]
        if bad:
            res.fail(f"{tag}: " + "; ".join(bad))
    shipped = {p.parent.resolve() for p in (NONPROLIF / "results" / "posterior_runs").rglob("posterior_samples.csv")}
    for orphan in sorted(shipped - seen):
        res.n_checked += 1
        res.fail(f"posterior without table row: {orphan.relative_to(PROJECT_ROOT.resolve())}")
    return res


def _prolif_run_dir(method: str, lf_id: str | float, budget_id: str, obs_id: int, seed: int) -> Path:
    base = PROLIF / "results" / "posterior_runs" / method
    if isinstance(lf_id, str) and lf_id:
        base = base / lf_id
    return base / budget_id / f"obs_{int(obs_id):02d}" / f"seed_{int(seed):02d}"


def check_prolif_per_seed(rtol: float = 1e-6, atol: float = 1e-6) -> CheckResult:
    res = CheckResult("proliferating runs_metrics_per_seed.csv vs diagnostics.json")
    df = pd.read_csv(PROLIF / "results" / "main_method_comparison" / "runs_metrics_per_seed.csv")
    for _, row in df.iterrows():
        lf = row["lf_id"] if isinstance(row["lf_id"], str) else ""
        run = _prolif_run_dir(row["method"], lf, row["budget_id"], row["obs_id"], row["seed"])
        diag = run / "diagnostics.json"
        res.n_checked += 1
        if not diag.is_file():
            res.fail(f"missing {diag.relative_to(PROJECT_ROOT)}")
            continue
        d = json.loads(diag.read_text())
        v = d.get("nltp_exact")
        if v is None or not np.isfinite(float(v)):
            # SMC-ABC has no flow density; the table stores the KDE value instead.
            continue
        if not np.isclose(float(row["nltp_exact"]), float(v), rtol=rtol, atol=atol):
            res.fail(f"{run.relative_to(PROJECT_ROOT)}: table={row['nltp_exact']} diagnostics={v}")
    return res


def check_prolif_seed0_accuracy(rtol: float = 1e-5, atol: float = 1e-6) -> CheckResult:
    res = CheckResult("proliferating accuracy_metrics.csv (seed 0) vs posterior_samples.csv")
    theta_star = np.load(PROLIF / "observations" / "theta_true.npy").astype(float)
    acc = pd.read_csv(PROLIF / "results" / "main_method_comparison" / "accuracy_metrics.csv")
    acc = acc[acc["parameter"] == "overall"]
    fns = {
        "nrmse": lambda s: float(np.sqrt(np.mean(((s.mean(0) - theta_star) / np.abs(theta_star)) ** 2))),
        "crps_mean": lambda s: bu.crps_mean_multivariate(s, theta_star),
        "nltp_kde": lambda s: _kde_nltp(s, theta_star),
    }
    for _, row in acc[acc["metric_name"].isin(fns)].iterrows():
        run = _prolif_run_dir("mf_sbi", row["method"], row["budget"], 0, 0)
        post = run / "posterior_samples.csv"
        res.n_checked += 1
        if not post.is_file():
            res.fail(f"missing {post.relative_to(PROJECT_ROOT)}")
            continue
        if not np.isfinite(float(row["metric_value_mean"])):
            # Column not populated in the shipped table (e.g. nltp_kde): nothing to compare.
            res.n_checked -= 1
            continue
        s = pd.read_csv(post)[list(PROLIF_THETA)].to_numpy(dtype=float)
        v = fns[row["metric_name"]](s)
        if not np.isclose(float(row["metric_value_mean"]), v, rtol=rtol, atol=atol):
            res.fail(f"{row['method']}/{row['budget']} {row['metric_name']}: table={row['metric_value_mean']:.6g} recomputed={v:.6g}")
    return res


def run_all() -> list[CheckResult]:
    return [check_pupal_metrics(), check_prolif_per_seed(), check_prolif_seed0_accuracy()]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    results = run_all()
    for r in results:
        status = "PASS" if r.ok else "FAIL"
        print(f"[{status}] {r.name}: {r.n_checked} checked, {r.n_failed} failed")
        for msg in r.failures:
            print(f"    - {msg}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
