#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import Patch

from prism_vertex.benchmark.prism_score import (
    PAPER_PUPAL_LF_IDS,
    attach_prism_eq8,
    apply_paper_pupal_regimes,
)
from scripts.figures._lib.color_palette import HF_COLORS, METHOD_COLORS, REGION_COLORS
from scripts.figures._lib.fig3_style import (
    MANUSCRIPT_REGION_LINE_COLOR,
    MANUSCRIPT_REGION_LINE_LW,
    lf_manuscript_marker,
    plot_manuscript_regime_scatter,
    style_axes_like_fig4,
)
from scripts.figures._lib.output_formats import manuscript_fig_stem
from scripts.figures._lib.panels_fig2 import (
    FIG_PAD_IN,
    MAX_X_TICKS,
    _add_axes_inches,
    _fig_height_in,
    _save_figure,
)
from scripts.figures._lib.panels_fig3 import (
    FIG4_ABC_HEIGHT_SCALE,
    FIG4_ABC_WIDTH_SCALE,
    FIG4_BOTTOM_ROW_GAP_IN,
    FIG4_LEGEND_PAD_IN,
    FIG4_LEGEND_REGION_H_IN,
    FIG4_TOP_ROW_GAP_IN,
    FIG4_WIDTH_SCALE,
    _fig4_axes_geometry,
    _fig4_row_title_y_frac,
)

DATA_ROOT = PROJECT_ROOT / "data" / "nonproliferating_vertex"
FEATURES = DATA_ROOT / "lf_selection" / "lf_selection_features_out5d.csv"
METRICS = DATA_ROOT / "results" / "metrics" / "runs_metrics.csv"

REGIME_ORDER = ("Efficiency-optimal", "Fidelity-bound", "Affordability-bound")
HF_SERIES = ("hf_snpe", "hf_npe", "hf_smc_abc")
HF_LABELS = {
    "hf_snpe": "HF-SNPE",
    "hf_npe": "HF-NPE",
    "hf_smc_abc": "HF-SMC-ABC",
}
# Plain labels match Paper Fig 6 / research SHORT14 (not LaTeX subscripts).
SHORT = {
    "lf_T0125": "T12%",
    "lf_T025": "T25%",
    "lf_T05": "T50%",
    "lf_DT2": r"$\Delta t$2",
    "lf_DT5": r"$\Delta t$5",
    "lf_DT10": r"$\Delta t$10",
    "lf_MESH4": "M4",
    "lf_HONEY": "Honey",
    "lf_VORO_RELAX5": "Voro+5",
    "lf_R1": "K1",
    "lf_R2": "K2",
    "lf_R5": "K5",
    "lf_MESH8": "M8",
}
TOP_TITLES = {
    "a": r"$\mathbf{(A)}$ Scoreboard regimes",
    "b": r"$\mathbf{(B)}$ Scoreboard predicts best NLTP",
}
METRIC_SPECS = (
    ("nrmse", r"$\mathbf{(C)}$ NRMSE"),
    ("crps", r"$\mathbf{(D)}$ CRPS"),
    ("mean_std", r"$\mathbf{(E)}$ Mean posterior STD"),
)
NUM_FORMULA = (
    r"$\tilde{n}_j=\sigma_j\dfrac{|R^2_A|\,|\rho_{\min}|}{1+\mathrm{MMD}_{\mathrm{norm}}}$"
)
FIG6_DPI = 300
# Point-label offsets (dx, dy) in points — reduce collisions like Fig 6.
PANEL_A_LABEL_XYTEXT: dict[str, tuple[float, float]] = {
    "lf_VORO_RELAX5": (7, -10),
    "lf_R1": (7, 9),
    "lf_R2": (7, -6),
    "lf_R5": (-12, 8),
    "lf_T05": (0, 10),
    "lf_T025": (6, -9),
    "lf_MESH4": (6, -8),
    "lf_DT2": (7, -3),
    "lf_DT5": (7, 6),
    "lf_HONEY": (-14, 6),
    "lf_MESH8": (6, 4),
}
PANEL_B_LABEL_XYTEXT: dict[str, tuple[float, float]] = {
    "lf_VORO_RELAX5": (8, 7),
    "lf_R1": (6, 5),
    "lf_R2": (-16, -12),
    "lf_R5": (8, 4),
    "lf_HONEY": (7, 10),
    "lf_MESH4": (-14, 6),
    "lf_T05": (8, -10),
    "lf_T025": (7, -10),
    "lf_T0125": (7, 6),
    "lf_DT2": (9, 3),
    "lf_DT5": (-14, -8),
    "lf_DT10": (8, -6),
}


def _apply_paper_rcparams() -> None:
    """Match manuscript Fig 6 fonts (Liberation Sans + DejaVu mathtext)."""
    from matplotlib import font_manager as fm

    for ttf in (
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"),
    ):
        if ttf.is_file():
            fm.fontManager.addfont(str(ttf))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": FIG6_DPI,
        }
    )


# Screening-only candidates shown in panel A.
FIG6_SCREEN_ONLY_REGIMES: dict[str, str] = {"lf_MESH8": "Fidelity-bound"}


def _load_features() -> pd.DataFrame:
    from prism_vertex.benchmark.prism_score import PAPER_PUPAL_REGIME

    regimes = {**PAPER_PUPAL_REGIME, **FIG6_SCREEN_ONLY_REGIMES}
    df = pd.read_csv(FEATURES)
    df = df[df["lf_id"].isin(regimes)].copy()
    df = attach_prism_eq8(df)
    df = apply_paper_pupal_regimes(df, regimes)
    df["log10_den"] = np.log10(np.clip(df["cost_ratio"].to_numpy(float), 1e-12, None))
    return df


def _load_metrics() -> pd.DataFrame:
    df = pd.read_csv(METRICS)
    nltp_col = "nltp_exact_at_theta_hat" if "nltp_exact_at_theta_hat" in df.columns else "nltp"
    if nltp_col not in df.columns and "nltp_kde" in df.columns:
        nltp_col = "nltp_kde"
    out = df.copy()
    out["nltp"] = out[nltp_col]
    keep = out["lf_id"].isna() | out["lf_id"].isin(PAPER_PUPAL_LF_IDS)
    return out.loc[keep].copy()


def _best_nltp_by_lf(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per LF: mean±SD of each seed's best (min) NLTP over LF budgets (K=10 paper runs)."""
    mf = metrics[metrics["method"] == "mf_sbi"].copy()
    rows: list[dict] = []
    for lf_id, g in mf.groupby("lf_id"):
        per_seed: list[float] = []
        for _, sg in g.groupby("seed"):
            y = sg["nltp"].to_numpy(dtype=float)
            y = y[np.isfinite(y)]
            if y.size:
                per_seed.append(float(np.min(y)))
        if not per_seed:
            continue
        arr = np.asarray(per_seed, dtype=float)
        rows.append(
            {
                "lf_id": str(lf_id),
                "nltp_mean": float(arr.mean()),
                "nltp_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "n_seeds": int(arr.size),
            }
        )
    return pd.DataFrame(rows)


def _panel_a(ax: plt.Axes, feat: pd.DataFrame) -> None:
    xs = feat["log10_den"].to_numpy(float)
    ys = feat["S3_num"].to_numpy(float)
    x_pad = 0.12 * max(float(np.nanmax(xs) - np.nanmin(xs)), 0.5)
    y_pad = 0.10 * max(float(np.nanmax(ys) - np.nanmin(ys)), 0.3)
    x_lo = float(np.nanmin(xs) - x_pad)
    x_hi = float(np.nanmax(xs) + x_pad)
    y_lo = float(min(0.0, np.nanmin(ys)) - y_pad)
    y_hi = float(np.nanmax(ys) + y_pad)
    ax.axhline(0.0, color=MANUSCRIPT_REGION_LINE_COLOR, lw=MANUSCRIPT_REGION_LINE_LW, zorder=1)
    for _, row in feat.iterrows():
        lf = str(row["lf_id"])
        regime = str(row.get("regime", "Fidelity-bound"))
        color = REGION_COLORS.get(regime, "#777777")
        plot_manuscript_regime_scatter(
            ax,
            [row["log10_den"]],
            [row["S3_num"]],
            color=color,
            marker=lf_manuscript_marker(lf),
            zorder=4,
        )
        dx, dy = PANEL_A_LABEL_XYTEXT.get(lf, (5, 3))
        ax.annotate(
            SHORT.get(lf, lf),
            xy=(float(row["log10_den"]), float(row["S3_num"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            fontweight="bold",
            color="0.22",
            zorder=8,
            clip_on=False,
        )
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(r"$\log_{10} c_j$", fontsize=8, labelpad=5)
    ax.set_ylabel(NUM_FORMULA, fontsize=8, labelpad=12)
    style_axes_like_fig4(ax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _panel_b(ax: plt.Axes, feat: pd.DataFrame, metrics: pd.DataFrame) -> None:
    best = _best_nltp_by_lf(metrics)
    score_col = "PRISM" if "PRISM" in feat.columns else "S3_val"
    merged = feat.merge(best, on="lf_id", how="inner")
    for _, row in merged.iterrows():
        lf = str(row["lf_id"])
        regime = str(row.get("regime", "Fidelity-bound"))
        color = REGION_COLORS.get(regime, "#777777")
        x = float(row[score_col])
        y = float(row["nltp_mean"])
        yerr = float(row["nltp_std"]) if np.isfinite(row["nltp_std"]) else 0.0
        ax.errorbar(
            x,
            y,
            yerr=yerr,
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
        dx, dy = PANEL_B_LABEL_XYTEXT.get(lf, (5, 3))
        ax.annotate(
            SHORT.get(lf, lf),
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            fontweight="bold",
            color="0.20",
            zorder=8,
            clip_on=False,
        )
    xs = merged[score_col].to_numpy(float)
    ys = merged["nltp_mean"].to_numpy(float)
    ystd = merged["nltp_std"].to_numpy(float)
    x_pad = 0.08 * max(float(np.nanmax(xs) - np.nanmin(xs)), 1.0)
    ax.set_xlim(float(np.nanmin(xs) - x_pad), float(np.nanmax(xs) + x_pad))
    # Top at 0 unless a mean ± SD exceeds it, so no marker is clipped.
    err = np.nan_to_num(ystd, nan=0.0)
    y_lo = float(np.nanmin(ys - err) - 0.4)
    y_hi = max(0.0, float(np.nanmax(ys + err)) + 0.3)
    y_pad = 0.08 * max(y_hi - y_lo, 1.0)
    ax.set_ylim(y_lo - y_pad, y_hi)
    # Paper label is "PRISM" (not "PRISM score").
    ax.set_xlabel("PRISM", fontsize=8, labelpad=5)
    ax.set_ylabel(r"Best NLTP over LF budgets (mean$\pm$SD)", fontsize=8, labelpad=10)
    style_axes_like_fig4(ax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


FIG6_BAR_LF_ORDER: tuple[str, ...] = (
    "lf_T0125",
    "lf_T025",
    "lf_T05",
    "lf_DT2",
    "lf_DT5",
    "lf_DT10",
    "lf_MESH4",
    "lf_HONEY",
    "lf_VORO_RELAX5",
    "lf_R1",
    "lf_R2",
    "lf_R5",
)
# Separators after HF / T / ΔT / M4+Honey groups.
FIG6_BAR_GROUP_BREAKS: tuple[float, ...] = (2.5, 5.5, 8.5, 10.5)


def _max_budget_rows(metrics: pd.DataFrame, feat: pd.DataFrame, col: str) -> list[dict]:
    regime_of = feat.set_index("lf_id")["regime"].astype(str).to_dict() if "regime" in feat.columns else {}
    rows: list[dict] = []
    for method in HF_SERIES:
        sub = metrics[metrics["method"] == method]
        if "budget_hf" in sub.columns:
            sub = sub[sub["budget_hf"] == 1000]
        if sub.empty or col not in sub.columns:
            continue
        rows.append(
            {
                "id": method,
                "mean": float(sub[col].mean()),
                "std": float(sub[col].std(ddof=0)),
                "color": METHOD_COLORS.get(method, HF_COLORS.get(method, "#888888")),
            }
        )
    mf = metrics[metrics["method"] == "mf_sbi"]
    for lf_id in FIG6_BAR_LF_ORDER:
        if lf_id not in regime_of:
            continue
        g = mf[mf["lf_id"] == lf_id]
        g2 = g[g["budget_hf"] == 500] if "budget_hf" in g.columns else g
        if g2.empty:
            continue
        bmax = g2["budget_lf"].max()
        sub = g2[g2["budget_lf"] == bmax]
        rows.append(
            {
                "id": str(lf_id),
                "mean": float(sub[col].mean()),
                "std": float(sub[col].std(ddof=0)),
                "color": REGION_COLORS.get(regime_of.get(str(lf_id), ""), "#777777"),
            }
        )
    return rows


def _draw_metric_bars(ax: plt.Axes, metrics: pd.DataFrame, feat: pd.DataFrame, col: str) -> None:
    rows = _max_budget_rows(metrics, feat, col)
    if not rows:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    x = np.arange(len(rows), dtype=float)
    vals = np.array([r["mean"] for r in rows], dtype=float)
    errs = np.array([r["std"] for r in rows], dtype=float)
    ax.bar(
        x,
        vals,
        yerr=np.nan_to_num(errs, nan=0.0),
        color=[r["color"] for r in rows],
        edgecolor="0.25",
        linewidth=0.6,
        width=0.72,
        align="center",
        zorder=2,
        error_kw=dict(elinewidth=0.9, capsize=2.0, ecolor="0.25"),
    )
    for sep in FIG6_BAR_GROUP_BREAKS:
        if 0 < sep < len(rows) - 0.5:
            ax.axvline(sep, color="0.78", linestyle=":", linewidth=0.8, zorder=0)
    finite = vals[np.isfinite(vals)]
    if finite.size:
        ymax = float(np.nanmax(finite + np.nan_to_num(errs, nan=0.0)))
        ax.set_ylim(0.0, max(ymax * 1.18, 1e-6))
    ax.set_xlim(-0.6, len(rows) - 0.6)
    labels = []
    for r in rows:
        i = r["id"]
        if i.startswith("hf_"):
            labels.append(HF_LABELS.get(i, i))
        else:
            labels.append(SHORT.get(i, i))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=65, ha="right", rotation_mode="anchor", fontsize=5.5)
    ax.set_xlabel("")
    style_axes_like_fig4(ax, show_x_ticks=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=2, width=0.6, pad=2, labelsize=5.5)
    ax.tick_params(axis="y", labelsize=9, length=3, width=0.6, pad=2)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=MAX_X_TICKS, prune=None))
    ax.yaxis.grid(True, alpha=0.22, linewidth=0.55, color="0.82", zorder=1)
    ax.set_axisbelow(True)


def _draw_legends(fig: plt.Figure, *, fig_h: float, region_y: float) -> None:
    handles = [
        Patch(facecolor=REGION_COLORS[lab], edgecolor="0.25", label=lab) for lab in REGIME_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="center",
        ncol=3,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, region_y / fig_h),
    )


def plot_fig6(*, dpi: int = FIG6_DPI) -> tuple[Path, Path]:
    _apply_paper_rcparams()
    feat = _load_features()
    metrics = _load_metrics()

    panel_h_de = _fig_height_in()
    panel_w_de = 2.35 * FIG4_WIDTH_SCALE
    panel_w_abc = panel_w_de * FIG4_ABC_WIDTH_SCALE
    panel_h_abc = panel_h_de * FIG4_ABC_HEIGHT_SCALE

    n_bot = len(METRIC_SPECS)
    bot_content_w = n_bot * panel_w_de + max(0, n_bot - 1) * FIG4_BOTTOM_ROW_GAP_IN
    top_content_w = 2 * panel_w_abc + FIG4_TOP_ROW_GAP_IN
    content_w = max(bot_content_w, top_content_w)
    # Extra left room so panel-A/B math y-labels do not collide with tick numbers.
    left_pad_in = 0.42
    right_pad_in = FIG_PAD_IN
    bot_x0 = left_pad_in + 0.5 * (content_w - bot_content_w)
    top_x0 = left_pad_in + 0.5 * (content_w - top_content_w)

    fig_w = content_w + left_pad_in + right_pad_in
    bar_xlabel_pad_in = 0.95
    bot_y0 = FIG_PAD_IN + bar_xlabel_pad_in
    region_legend_y0 = bot_y0 + panel_h_de + FIG4_LEGEND_PAD_IN
    top_y0 = region_legend_y0 + FIG4_LEGEND_REGION_H_IN + FIG4_LEGEND_PAD_IN
    fig_h = top_y0 + panel_h_abc + FIG_PAD_IN

    grid_y0_abc, grid_h_abc = _fig4_axes_geometry(panel_h_abc)
    grid_y0_de, grid_h_de = _fig4_axes_geometry(panel_h_de)
    ax_w_abc = panel_w_abc - 2 * FIG_PAD_IN
    ax_w_de = panel_w_de - 2 * FIG_PAD_IN

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    top_panels = (
        ("a", lambda ax: _panel_a(ax, feat)),
        ("b", lambda ax: _panel_b(ax, feat, metrics)),
    )
    for i, (panel, draw) in enumerate(top_panels):
        slot_x = top_x0 + i * (panel_w_abc + FIG4_TOP_ROW_GAP_IN)
        ax = _add_axes_inches(fig, slot_x + FIG_PAD_IN, top_y0 + grid_y0_abc, ax_w_abc, grid_h_abc)
        draw(ax)
        fig.text(
            (slot_x + 0.5 * panel_w_abc) / fig_w,
            _fig4_row_title_y_frac(top_y0, panel_h_abc, fig_h),
            TOP_TITLES[panel],
            ha="center",
            va="bottom",
            fontsize=11,
            color="0.12",
        )

    for i, (metric_key, title) in enumerate(METRIC_SPECS):
        slot_x = bot_x0 + i * (panel_w_de + FIG4_BOTTOM_ROW_GAP_IN)
        ax = _add_axes_inches(fig, slot_x + FIG_PAD_IN, bot_y0 + grid_y0_de, ax_w_de, grid_h_de)
        _draw_metric_bars(ax, metrics, feat, metric_key)
        fig.text(
            (slot_x + 0.5 * panel_w_de) / fig_w,
            _fig4_row_title_y_frac(bot_y0, panel_h_de, fig_h),
            title,
            ha="center",
            va="bottom",
            fontsize=11,
            color="0.12",
        )

    _draw_legends(fig, fig_h=fig_h, region_y=region_legend_y0 + 0.5 * FIG4_LEGEND_REGION_H_IN)

    stem = manuscript_fig_stem(PROJECT_ROOT / "data" / "proliferating_vertex", 6)
    return _save_figure(fig, stem, dpi=dpi)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dpi", type=int, default=FIG6_DPI)
    args = ap.parse_args(argv)
    png, pdf = plot_fig6(dpi=args.dpi)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


if __name__ == "__main__":
    main()
