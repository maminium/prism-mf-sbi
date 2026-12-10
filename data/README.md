# Processed data

Processed derivatives used to regenerate Figs 2–7 (Figs 1 and 8 are static
artwork under `figures/static/`).  Raw tissue images and vertex meshes are not
redistributed.

The metric tables can be recomputed from the posterior samples with

```bash
python -m scripts.verify_metrics_vs_posteriors
```

## Non-proliferating (pupal wing)

`results/metrics/runs_metrics.csv` has one row per posterior in
`results/posterior_runs/` (230 rows).  Metrics are taken at the reference
θ̂ = (0.23606, 0.35059, 3.81082) from `reference/theta_hat_w165.json`:

- `nltp`: −log of a scipy Gaussian KDE (Scott bandwidth) of the posterior samples at θ̂
- `nrmse`: RMS over parameters of (posterior mean − θ̂)/|θ̂|
- `crps`: mean univariate sample CRPS at θ̂
- `post_std_*`: population SD (ddof = 0); `mean_std`: their mean
- `run_dir`: run identifier; `scripts/verify_metrics_vs_posteriors.pupal_table_run_path`
  maps it onto `posterior_runs/`

`posterior_runs/**/diagnostics.json["nltp_exact"]` is the negative flow log-density
evaluated at `THETA_TRUE = (0.25, 0.15, 5.0)`.

`lf_selection/lf_selection_features_out5d.csv` and
`lf_selection_features_and_truth.csv` list the screened low-fidelity candidates
with their PRISM score (Eq. 8; column `PRISM`), its components (`S3_num`,
`S3_den`), the cost ratio (`cost_ratio`, `log10_cost`) and the regime
assignment (`regime`).

## Proliferating

θ* = (0.12, 0.04) (`observations/theta_00.npy`, primary observation
`observations/s_obs.npy`).  `observations/obs_00/` … `obs_19/` are the
calibration observations used for SBC/TARP.

- `results/main_method_comparison/runs_metrics_per_seed.csv`: per-run metrics for
  all seeds; `nltp_exact` is the negative flow log-density at θ* from `diagnostics.json`.
- `accuracy_metrics.csv` / `efficiency_metrics.csv`: per-method summaries of the
  `seed_00` runs (`n_replicates` column).
- `results/calibration/`: SBC ranks and coverage curves for the calibration
  observations.
