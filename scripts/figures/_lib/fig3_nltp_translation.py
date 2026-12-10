#!/usr/bin/env python3
"""Link Vertex tissue LF scoreboard regions to NLTP-vs-cost behavior.

Outputs:
  - scoreboard_nltp_region_translation.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from prism_vertex.benchmark.comparison_paths import results_dir, fig4_comparison_dir
from prism_vertex.simulator.scoreboard_analysis import LF_ORDER
from scripts.figures._lib.fig4_feasibility_grid import (
    METHOD_LABELS,
    _hf_nltp_at_max_budget,
    _prepare_overall_with_cost,
    _safe_set_log_xscale,
    _to_cost_map,
)
from scripts.figures._lib.lf_selection_atlas import (
    DEN_LOG_FORMULA,
    NUM_FORMULA,
    SHORT,
    _load_features,
)
from scripts.figures._lib.panels_fig2 import SHORT as FIG3_LF_LABELS
from scripts.figures._lib.fig3_style import (
    MANUSCRIPT_REGION_LINE_COLOR,
    MANUSCRIPT_REGION_LINE_LW,
    MANUSCRIPT_CURVE_MS_T_PANEL_B,
    lf_manuscript_linestyle,
    lf_manuscript_marker,
    plot_manuscript_curve,
    plot_manuscript_regime_scatter,
)

# Unified interpretive regime palette (all panels).
REGIME_EFFICIENCY = "Efficiency-optimal"
REGIME_AFFORDABILITY = "Affordability-bound"
REGIME_FIDELITY = "Fidelity-bound"

REGIME_INCONSISTENT = "Score-inference inconsistent"

from scripts.figures._lib.color_palette import REGION_COLORS  # noqa: E402

# manuscript Fig 3 legend: regime names only (no "(LF)" suffix).
REGION_LABEL_SHORT: dict[str, str] = {
    REGIME_EFFICIENCY: "Efficiency-optimal",
    REGIME_AFFORDABILITY: "Affordability-bound",
    REGIME_FIDELITY: "Fidelity-bound",
    REGIME_INCONSISTENT: "Score–inference inconsistent",
}

REGION_BY_LF: dict[str, str] = {
    "lf_T70": REGIME_FIDELITY,
    "lf_T140": REGIME_FIDELITY,
    "lf_T350": REGIME_FIDELITY,
    "lf_DT02": REGIME_AFFORDABILITY,
    "lf_R1": REGIME_AFFORDABILITY,
    "lf_R2": REGIME_AFFORDABILITY,
    "lf_R5": REGIME_AFFORDABILITY,
    "lf_DT05": REGIME_EFFICIENCY,
    "lf_DT10": REGIME_EFFICIENCY,
}

HF_LINE_COLOR = "#334155"
HF_LINE_STYLES: dict[str, str] = {
    "hf_snpe": "--",
    "hf_npe": ":",
    "hf_smc_abc": "-.",
}
SHADE_ALPHA = 0.12

# Panel A — manuscript covers T70 (~−3.4); white bg (no coloured rects in manuscript).
PANEL_A_XLIM = (-3.6, 0.55)
PANEL_A_YLIM = (-0.95, 1.15)
PANEL_A_RECTS: tuple[tuple[float, float, float, float, str], ...] = (
    (-3.6, -0.15, 0.75, 1.15, REGIME_EFFICIENCY),
    (-3.6, -0.15, -0.95, 0.75, REGIME_FIDELITY),
    (-0.15, 0.55, -0.95, 1.15, REGIME_AFFORDABILITY),
)
PANEL_A_NUM_FORMULA = (
    r"$\tilde{n}_j=\sigma_j\dfrac{|R^2_A|\,|\rho_{\min}|}{1+\mathrm{MMD}_{\mathrm{norm}}}$"
)

# Panel B — horizontal bands aligned to HF reference lines.
PANEL_B_XLIM = (450.0, 1050.0)
PANEL_B_YLIM = (-9.2, 2.2)
PANEL_B_RECTS: tuple[tuple[float, float, float, float, str], ...] = (
    (450.0, 1050.0, -9.2, -6.5, REGIME_EFFICIENCY),
    (450.0, 1050.0, -6.5, -5.2, REGIME_AFFORDABILITY),
    (450.0, 1050.0, -5.2, 2.2, REGIME_FIDELITY),
)

# Panel C — gray inconsistent zones + clean regime geometry.
# X limits must cover T70/T140 PRISM (~−110/−213); manuscript Fig 3C ≈ (−220, 50).
PANEL_C_XLIM = (-230.0, 55.0)
# Room for across-seed mean±SD whiskers (e.g. DT10 ≈ −8.3±1.7).
PANEL_C_YLIM = (-10.2, -0.3)
PANEL_C_GRAY_RECTS: tuple[tuple[float, float, float, float], ...] = (
    (2.0, 55.0, -6.6, -0.5),
    (-230.0, 2.0, -9.5, -6.6),
)
PANEL_C_YELLOW_RECT = (-5.0, 2.0, -6.6, -5.0)
PANEL_C_BLUE_RECT = (2.0, 55.0, -9.5, -6.6)
PANEL_C_FIDELITY_POLY: tuple[tuple[float, float], ...] = (
    (-230.0, -0.5),
    (2.0, -0.5),
    (2.0, -5.0),
    (-5.0, -5.0),
    (-5.0, -6.6),
    (-230.0, -6.6),
)

# Point-label anchor offsets from scatter centre (dx, dy, ha, va); SI / non-standalone.
LF_LABEL_TOP_RIGHT = (0.06, 0.04, "left", "bottom")
LF_LABEL_TOP_LEFT = (-0.14, 0.04, "right", "bottom")
LF_LABEL_BOTTOM_RIGHT = (0.08, -0.10, "left", "top")
LF_LABEL_BOTTOM_LEFT = (-0.08, -0.10, "right", "top")

PANEL_A_LABEL_STYLE: dict[str, tuple[float, float, str, str]] = {
    "lf_R5": LF_LABEL_TOP_LEFT,
    "lf_DT05": LF_LABEL_BOTTOM_RIGHT,
    "lf_DT10": LF_LABEL_TOP_LEFT,
    "lf_T70": LF_LABEL_BOTTOM_RIGHT,
}
PANEL_A_LABEL_DEFAULT = LF_LABEL_TOP_RIGHT
PANEL_A_LABEL_DISTANCE_SCALE = 0.82

# Manuscript standalone: offset points (like manuscript / Fig 6) — avoids data-unit pile-ups.
PANEL_A_LABEL_XYTEXT: dict[str, tuple[float, float]] = {
    "lf_T70": (6, -8),
    "lf_T140": (6, 4),
    "lf_T350": (6, 4),
    "lf_DT10": (-4, 9),
    "lf_DT05": (4, -11),
    "lf_DT02": (5, 8),
    "lf_R1": (5, -10),
    "lf_R2": (5, 9),
    "lf_R5": (6, 5),
}
# Offsets tuned for across-seed means (T140≈−3.5, K/ΔT cluster near x=0…45).
# Panel C label offsets (points).  The ΔT / K cluster near PRISM ≈ 0–45 is
# dense, so every label there gets a thin leader line to its own marker.
PANEL_C_LABEL_XYTEXT: dict[str, tuple[float, float]] = {
    "lf_T140": (7, 8),
    "lf_T70": (7, -10),
    "lf_T350": (8, 6),
    "lf_R2": (-14, 8),
    "lf_R5": (-18, -2),
    "lf_R1": (-18, -4),
    "lf_DT02": (4, 24),
    "lf_DT05": (-30, -6),
    "lf_DT10": (-2, -30),
}
PANEL_C_LEADER_LINES = frozenset({"lf_R1", "lf_R2", "lf_R5", "lf_DT02", "lf_DT05", "lf_DT10"})

PANEL_C_LABEL_TOP_RIGHT = (5.0, 0.15, "left", "bottom")
PANEL_C_LABEL_STYLE: dict[str, tuple[float, float, str, str]] = {
    "lf_DT10": (-5.0, -0.25, "right", "top"),
    "lf_DT02": (-5.0, -0.25, "right", "top"),
    "lf_R2": (-5.0, -0.25, "right", "top"),
    "lf_T140": PANEL_C_LABEL_TOP_RIGHT,
    "lf_T70": PANEL_C_LABEL_TOP_RIGHT,
}
PANEL_C_LABEL_DEFAULT = PANEL_C_LABEL_TOP_RIGHT

PANEL_B_HF_LABEL_OFFSET = 0.22
LF_LABEL_ZORDER = 8
LF_LABEL_FONTSIZE = 7


def _lf_point_label(lf_id: str, *, standalone: bool) -> str:
    if standalone:
        return FIG3_LF_LABELS.get(lf_id, lf_id)
    return SHORT.get(lf_id, lf_id)


def _annotate_offset_points(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    *,
    xytext: tuple[float, float],
    color: str,
    leader: bool = False,
) -> None:
    ax.annotate(
        label,
        xy=(x, y),
        xytext=xytext,
        textcoords="offset points",
        arrowprops=(
            dict(arrowstyle="-", color="0.45", lw=0.6, shrinkA=0.5, shrinkB=4.0) if leader else None
        ),
        fontsize=LF_LABEL_FONTSIZE,
        fontweight="bold",
        color=color,
        ha="left" if xytext[0] >= 0 else "right",
        va="bottom" if xytext[1] >= 0 else "top",
        zorder=LF_LABEL_ZORDER,
        clip_on=False,
    )


def _annotate_lf_point(
    ax: plt.Axes,
    x: float,
    y: float,
    lf_id: str,
    *,
    standalone: bool,
    style_map: dict[str, tuple[float, float, str, str]],
    default_style: tuple[float, float, str, str],
    color: str,
) -> None:
    label = _lf_point_label(lf_id, standalone=standalone)
    if standalone:
        _annotate_offset_points(
            ax,
            x,
            y,
            label,
            xytext=PANEL_C_LABEL_XYTEXT.get(lf_id, (6, 4)),
            color=color,
            leader=lf_id in PANEL_C_LEADER_LINES,
        )
        return
    dx, dy, ha, va = 0.05, 0.03, "left", "bottom"
    ax.text(
        x + dx,
        y + dy,
        label,
        fontsize=LF_LABEL_FONTSIZE,
        fontweight="bold",
        color=color,
        ha=ha,
        va=va,
        zorder=LF_LABEL_ZORDER,
        clip_on=False,
    )


def _annotate_panel_a_point(
    ax: plt.Axes, x: float, y: float, lf_id: str, *, standalone: bool
) -> None:
    label = _lf_point_label(lf_id, standalone=standalone)
    if standalone:
        _annotate_offset_points(
            ax,
            x,
            y,
            label,
            xytext=PANEL_A_LABEL_XYTEXT.get(lf_id, (5, 4)),
            color="0.22",
        )
        return
    dx, dy, ha, va = 0.05, 0.03, "left", "bottom"
    ax.text(
        x + dx,
        y + dy,
        label,
        fontsize=LF_LABEL_FONTSIZE,
        fontweight="bold",
        color="0.22",
        ha=ha,
        va=va,
        zorder=LF_LABEL_ZORDER,
        clip_on=False,
    )


def _panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.11,
        1.04,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _stat_box(ax: plt.Axes, text: str, *, x: float = 0.97, y: float = 0.97) -> None:
    box = FancyBboxPatch(
        (x - 0.34, y - 0.11),
        0.33,
        0.10,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        transform=ax.transAxes,
        facecolor="white",
        edgecolor="0.78",
        linewidth=0.9,
        alpha=0.92,
        zorder=6,
    )
    ax.add_patch(box)
    ax.text(x - 0.175, y - 0.06, text, transform=ax.transAxes, ha="center", va="center", fontsize=9, color="0.15")


def _per_seed_nltp_path(exp_dir: Path) -> Path:
    return fig4_comparison_dir(exp_dir) / "runs_metrics_per_seed.csv"


def _load_nltp_curves(exp_dir: Path) -> pd.DataFrame:
    """NLTP-vs-cost curves with across-seed mean±SD (Fig 3B)."""
    per_seed = _per_seed_nltp_path(exp_dir)
    if per_seed.is_file():
        raw = pd.read_csv(per_seed)
        mf = raw[raw["method"] == "mf_sbi"].copy()
        rows: list[dict[str, float | str]] = []
        for (lf_id, budget_id), g in mf.groupby(["lf_id", "budget_id"]):
            y = g["nltp_exact"].to_numpy(dtype=float)
            y = y[np.isfinite(y)]
            if y.size == 0:
                continue
            cost = g["total_cost"].to_numpy(dtype=float)
            cost = cost[np.isfinite(cost)]
            rows.append(
                {
                    "method": str(lf_id),
                    "budget": str(budget_id),
                    "metric_name": "nltp_exact",
                    "metric_value_mean": float(y.mean()),
                    "metric_value_std": float(y.std(ddof=1)) if y.size > 1 else 0.0,
                    "x_cost": float(cost.mean()) if cost.size else np.nan,
                    "region": REGION_BY_LF.get(str(lf_id), ""),
                }
            )
        out = pd.DataFrame(rows)
        return out[np.isfinite(out["x_cost"])].sort_values(["method", "x_cost"])

    comparison_dir = fig4_comparison_dir(exp_dir)
    acc = pd.read_csv(comparison_dir / "accuracy_metrics.csv")
    eff = pd.read_csv(comparison_dir / "efficiency_metrics.csv")
    out = _prepare_overall_with_cost(acc, _to_cost_map(eff))
    out = out[out["metric_name"] == "nltp_exact"].copy()
    out["region"] = out["method"].map(REGION_BY_LF)
    return out[np.isfinite(out["x_cost"])].sort_values(["method", "x_cost"])


def _summarize_best_nltp(feat: pd.DataFrame, nltp_df: pd.DataFrame) -> pd.DataFrame:
    """Fallback when per-seed table is absent: min over budget of curve means."""
    rows: list[dict[str, float | str]] = []
    for lf_id, g in nltp_df.groupby("method"):
        g = g.sort_values("x_cost")
        best = g.loc[g["metric_value_mean"].idxmin()]
        last = g.iloc[-1]
        rows.append(
            {
                "lf_id": lf_id,
                "best_nltp": float(best["metric_value_mean"]),
                "best_nltp_std": float(best.get("metric_value_std", 0.0) or 0.0),
                "best_cost": float(best["x_cost"]),
                "max_cost_nltp": float(last["metric_value_mean"]),
                "nltp_rebound": float(last["metric_value_mean"] - best["metric_value_mean"]),
                "region": str(REGION_BY_LF[lf_id]),
            }
        )
    return feat.merge(pd.DataFrame(rows), on="lf_id", how="left")


def _summarize_best_nltp_across_seeds(feat: pd.DataFrame, exp_dir: Path) -> pd.DataFrame | None:
    """Per LF: mean±SD of each seed's best (min) NLTP over LF budgets — paper Fig 3C."""
    path = _per_seed_nltp_path(exp_dir)
    if not path.is_file():
        return None
    raw = pd.read_csv(path)
    mf = raw[raw["method"] == "mf_sbi"].copy()
    rows: list[dict[str, float | str]] = []
    for lf_id, g in mf.groupby("lf_id"):
        per_seed: list[float] = []
        for _, sg in g.groupby("seed"):
            y = sg["nltp_exact"].to_numpy(dtype=float)
            y = y[np.isfinite(y)]
            if y.size:
                per_seed.append(float(np.min(y)))
        if not per_seed:
            continue
        arr = np.asarray(per_seed, dtype=float)
        rows.append(
            {
                "lf_id": str(lf_id),
                "best_nltp": float(arr.mean()),
                "best_nltp_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "region": str(REGION_BY_LF.get(str(lf_id), "")),
            }
        )
    if not rows:
        return None
    return feat.merge(pd.DataFrame(rows), on="lf_id", how="left")


def _add_rect_patch(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    regime: str,
    *,
    alpha: float | None = None,
) -> None:
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            facecolor=REGION_COLORS[regime],
            edgecolor="none",
            alpha=SHADE_ALPHA if alpha is None else alpha,
            zorder=0,
        )
    )


def _add_rect_shading(
    ax: plt.Axes,
    rects: tuple[tuple[float, float, float, float, str], ...],
) -> None:
    for x0, x1, y0, y1, regime in rects:
        _add_rect_patch(ax, x0, x1, y0, y1, regime)


def _add_panel_c_shading(ax: plt.Axes) -> None:
    for x0, x1, y0, y1 in PANEL_C_GRAY_RECTS:
        _add_rect_patch(ax, x0, x1, y0, y1, REGIME_INCONSISTENT, alpha=SHADE_ALPHA + 0.04)
    ax.add_patch(
        Polygon(
            PANEL_C_FIDELITY_POLY,
            closed=True,
            facecolor=REGION_COLORS[REGIME_FIDELITY],
            edgecolor="none",
            alpha=SHADE_ALPHA,
            zorder=0,
        )
    )
    x0, x1, y0, y1 = PANEL_C_YELLOW_RECT
    _add_rect_patch(ax, x0, x1, y0, y1, REGIME_AFFORDABILITY)
    x0, x1, y0, y1 = PANEL_C_BLUE_RECT
    _add_rect_patch(ax, x0, x1, y0, y1, REGIME_EFFICIENCY)


def _panel_scoreboard_regions(ax: plt.Axes, feat: pd.DataFrame, *, standalone: bool = False) -> None:
    ax.set_xlim(*PANEL_A_XLIM)
    ax.set_ylim(*PANEL_A_YLIM)
    if not standalone:
        _add_rect_shading(ax, PANEL_A_RECTS)
    ax.axhline(0, color=MANUSCRIPT_REGION_LINE_COLOR, lw=MANUSCRIPT_REGION_LINE_LW, zorder=1)
    if not standalone:
        ax.axvline(-0.15, color=MANUSCRIPT_REGION_LINE_COLOR, lw=MANUSCRIPT_REGION_LINE_LW, linestyle=":", zorder=1)
        ax.axhline(0.75, color=MANUSCRIPT_REGION_LINE_COLOR, lw=MANUSCRIPT_REGION_LINE_LW, linestyle=":", zorder=1)

    for _, row in feat.iterrows():
        lf = str(row["lf_id"])
        regime = REGION_BY_LF[lf]
        plot_manuscript_regime_scatter(
            ax,
            [row["log10_den"]],
            [row["S3_num"]],
            color=REGION_COLORS[regime],
            marker=lf_manuscript_marker(lf),
            zorder=4,
        )
    for _, row in feat.iterrows():
        _annotate_panel_a_point(
            ax, float(row["log10_den"]), float(row["S3_num"]), str(row["lf_id"]), standalone=standalone
        )

    ax.set_xlabel(r"$\log_{10} c_j$" if standalone else DEN_LOG_FORMULA, fontsize=8, labelpad=4)
    ylab = PANEL_A_NUM_FORMULA if standalone else NUM_FORMULA
    ax.set_ylabel(ylab, fontsize=8, labelpad=10)
    if standalone:
        from scripts.figures._lib.fig3_style import style_axes_like_fig4

        style_axes_like_fig4(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if not standalone:
        ax.set_title("Scoreboard regimes", fontsize=10, fontweight="bold", loc="left", pad=8)
        _panel_letter(ax, "A")
        ax.grid(True, color="0.92", lw=0.5, zorder=1)


def _plot_lf_curve_regime(ax: plt.Axes, g: pd.DataFrame, lf_id: str) -> None:
    regime = REGION_BY_LF[lf_id]
    color = REGION_COLORS[regime]
    mx = g["x_cost"].to_numpy(dtype=float)
    my = g["metric_value_mean"].to_numpy(dtype=float)
    my_err = (
        g["metric_value_std"].to_numpy(dtype=float)
        if "metric_value_std" in g.columns
        else np.zeros_like(my)
    )
    # Fig 3B / Fig 6-style: coloured error bars under the markers.
    ax.errorbar(
        mx,
        my,
        yerr=np.nan_to_num(my_err, nan=0.0),
        fmt="none",
        ecolor=color,
        elinewidth=1.0,
        capsize=2.2,
        zorder=4,
    )
    plot_manuscript_curve(
        ax,
        mx,
        my,
        color=color,
        linestyle=lf_manuscript_linestyle(lf_id),
        marker=lf_manuscript_marker(lf_id),
        markersize=MANUSCRIPT_CURVE_MS_T_PANEL_B if lf_id.startswith("lf_T") else None,
        zorder=5,
    )


def hf_baseline_nltp_across_seeds(
    exp_dir: Path, *, obs_id: int = 0, seeds: tuple[int, ...] | None = None
) -> dict[str, tuple[float, float, int]]:
    """Per HF method: (mean, SD ddof=1, n) of max-budget NLTP over all seeds.

    NLTP per run is ``diagnostics.json["nltp_exact"]`` when present (flow
    methods); otherwise (SMC-ABC, non-parametric) the Gaussian-fit NLTP at θ*
    computed from the samples, as in ``fig4_feasibility_grid._nltp_exact``.
    """
    from prism_vertex.benchmark.comparison_paths import method_results_dir

    out: dict[str, tuple[float, float, int]] = {}
    for method in ("hf_snpe", "hf_npe", "hf_smc_abc"):
        if seeds is None:
            found = sorted(
                {
                    int(p.name.split("_")[1])
                    for p in method_results_dir(exp_dir, method).glob(f"budget_hf_*/obs_{obs_id:02d}/seed_*")
                    if (p / "posterior_samples.csv").is_file()
                }
            )
        else:
            found = list(seeds)
        vals: list[float] = []
        for sd in found:
            try:
                vals.append(_hf_nltp_at_max_budget(exp_dir, method, obs_id, sd))
            except FileNotFoundError:
                continue
        arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
        if arr.size == 0:
            raise FileNotFoundError(f"No HF posteriors with finite NLTP for {method}")
        sd_v = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
        out[method] = (float(arr.mean()), sd_v, int(arr.size))
    return out


def _panel_nltp_regions(
    ax: plt.Axes, exp_dir: Path, nltp_df: pd.DataFrame, *, obs_id: int, seed: int, standalone: bool = False
) -> None:
    x_lo, x_hi = PANEL_B_XLIM
    # Manuscript Fig 3B: no coloured regime fills (HF lines carry the reference).
    if not standalone:
        _add_rect_shading(ax, PANEL_B_RECTS)

    hf_labels: list[tuple[str, float]] = []
    hf_methods = ("hf_snpe", "hf_npe", "hf_smc_abc")
    # Paper Fig 3B: line = mean over seeds of the max-budget HF NLTP, grey band =
    # ± 1 SD across seeds (same seeds as the MF curves).  ``seed`` is unused here.
    hf_stats = hf_baseline_nltp_across_seeds(exp_dir, obs_id=obs_id)
    for method in hf_methods:
        nltp, hf_band, _n = hf_stats[method]
        if standalone and np.isfinite(hf_band):
            ax.axhspan(
                nltp - hf_band,
                nltp + hf_band,
                xmin=0.0,
                xmax=1.0,
                facecolor="0.82",
                edgecolor="none",
                alpha=0.35,
                zorder=1,
            )
        linestyle = HF_LINE_STYLES[method]
        ax.hlines(
            nltp,
            x_lo,
            x_hi,
            colors=HF_LINE_COLOR,
            linewidth=2.05,
            linestyles=linestyle,
            alpha=0.95,
            zorder=2,
        )
        hf_labels.append((METHOD_LABELS[method], nltp))

    for lf_id in LF_ORDER:
        g = nltp_df[nltp_df["method"] == lf_id]
        if not g.empty:
            _plot_lf_curve_regime(ax, g.sort_values("x_cost"), lf_id)

    _safe_set_log_xscale(ax, np.array([x_lo, x_hi], dtype=float))
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(*PANEL_B_YLIM)
    ax.set_xlabel("Total cost", fontsize=8, labelpad=4)
    ax.set_ylabel("nltp_exact", fontsize=8, labelpad=6)
    # Paper Fig 3B labels the minor log ticks (5×10², …, 9×10², 10³).
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, numticks=4))
    ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10.0, subs=(5, 6, 7, 8, 9), numticks=12))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.LogFormatterSciNotation(labelOnlyBase=False))
    if standalone:
        from scripts.figures._lib.fig3_style import style_axes_like_fig4

        style_axes_like_fig4(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if not standalone:
        ax.set_title("NLTP budget regimes", fontsize=10, fontweight="bold", loc="left", pad=8)
        _panel_letter(ax, "B")
        ax.grid(alpha=0.25, zorder=1)

    label_offset = PANEL_B_HF_LABEL_OFFSET if standalone else 0.15
    for i, (label, yv) in enumerate(hf_labels):
        y_text = yv + label_offset + (0.0 if standalone else (0.15 if i == 0 else 0.0))
        ax.text(
            0.985,
            y_text,
            label,
            transform=ax.get_yaxis_transform(),
            fontsize=7.5,
            color=HF_LINE_COLOR,
            va="bottom",
            ha="right",
            clip_on=False,
        )


def _annotate_points(ax: plt.Axes, df: pd.DataFrame, xcol: str, ycol: str, *, standalone: bool = False) -> None:
    for _, row in df.iterrows():
        _annotate_lf_point(
            ax,
            float(row[xcol]),
            float(row[ycol]),
            str(row["lf_id"]),
            standalone=standalone,
            style_map=PANEL_C_LABEL_STYLE,
            default_style=PANEL_C_LABEL_DEFAULT,
            color="0.20",
        )


def _panel_score_vs_best_nltp(
    ax: plt.Axes, summary: pd.DataFrame, *, standalone: bool = False, show_pearson: bool = True
) -> None:
    xs = summary["S3_val"].to_numpy(float)
    ys = summary["best_nltp"].to_numpy(float)
    yerr = (
        summary["best_nltp_std"].to_numpy(float)
        if "best_nltp_std" in summary.columns
        else np.zeros_like(ys)
    )
    ax.set_xlim(*PANEL_C_XLIM)
    ax.set_ylim(*PANEL_C_YLIM)

    # Same structure as Fig 6B: regime-coloured error bars + family markers.
    for region in (REGIME_EFFICIENCY, REGIME_AFFORDABILITY, REGIME_FIDELITY):
        g = summary[summary["region"] == region]
        for _, row in g.iterrows():
            lf = str(row["lf_id"])
            color = REGION_COLORS[region]
            x = float(row["S3_val"])
            y = float(row["best_nltp"])
            e = float(row["best_nltp_std"]) if "best_nltp_std" in row.index and np.isfinite(row["best_nltp_std"]) else 0.0
            ax.errorbar(
                x,
                y,
                yerr=e,
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=2.2,
                zorder=3,
            )
            plot_manuscript_regime_scatter(
                ax,
                [x],
                [y],
                color=color,
                marker=lf_manuscript_marker(lf),
                zorder=4,
            )
    _annotate_points(ax, summary, "S3_val", "best_nltp", standalone=standalone)
    # manuscript Fig 3C axis names.
    ax.set_xlabel("PRISM", fontsize=8, labelpad=4)
    ax.set_ylabel("mean best NLTP across seeds", fontsize=8, labelpad=6)
    if standalone:
        from scripts.figures._lib.fig3_style import style_axes_like_fig4

        style_axes_like_fig4(ax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if not standalone:
        ax.set_title("Scoreboard predicts best NLTP", fontsize=10, fontweight="bold", loc="left", pad=8)
        _panel_letter(ax, "C")
        ax.grid(alpha=0.25)
    if show_pearson:
        corr = float(np.corrcoef(xs, ys)[0, 1])
        _stat_box(ax, rf"Pearson $r \approx {corr:.2f}$")


def _regime_legend_handles() -> list[Line2D]:
    order = (REGIME_FIDELITY, REGIME_AFFORDABILITY, REGIME_EFFICIENCY)
    return [
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=REGION_COLORS[regime],
            markeredgecolor="none",
            markersize=10,
            alpha=0.85,
            label=REGION_LABEL_SHORT[regime],
        )
        for regime in order
    ]


def plot_scoreboard_nltp_region_translation(
    exp_dir: Path,
    out_path: Path,
    *,
    obs_id: int = 0,
    seed: int = 0,
    dpi: int = 220,
) -> Path:
    feat = _load_features(exp_dir)
    nltp_df = _load_nltp_curves(exp_dir)
    summary = _summarize_best_nltp(feat, nltp_df)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.76, bottom=0.14, wspace=0.30)

    _panel_scoreboard_regions(axes[0], feat)
    _panel_nltp_regions(axes[1], exp_dir, nltp_df, obs_id=obs_id, seed=seed)
    _panel_score_vs_best_nltp(axes[2], summary)

    fig.suptitle(
        "From scoreboard regimes to inference regimes: Vertex tissue LF selection vs NLTP budget behavior",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles=_regime_legend_handles(),
        loc="upper center",
        ncol=3,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.90),
    )
    fig.text(
        0.5,
        0.03,
        "Shaded bands are interpretive operating regimes (not strict boundaries). "
        "Gray = score–inference inconsistent (unreachable under the selection story).",
        ha="center",
        fontsize=8.5,
        color="0.35",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_root", type=Path, default=PROJECT_ROOT / "data")
    ap.add_argument("--obs_id", type=int, default=0)
    ap.add_argument("--seed_id", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    exp_dir = results_dir(args.results_root)
    out = args.out or (
        fig4_comparison_dir(exp_dir) / "plots" / "max_budget_comparison" / "scoreboard_nltp_region_translation.png"
    )
    p = plot_scoreboard_nltp_region_translation(
        exp_dir,
        out,
        obs_id=args.obs_id,
        seed=args.seed_id,
        dpi=args.dpi,
    )
    print(f"Wrote {p}")


if __name__ == "__main__":
    main()
