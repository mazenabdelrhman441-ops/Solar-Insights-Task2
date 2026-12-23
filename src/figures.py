"""Generate all publication-quality figures for the report, slides and notebook."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .config import (
    FIG_OUT, FORECAST_HORIZON_MIN, FOLDS, PALETTE, STORM_END, STORM_START,
    TABLE_OUT,
)

STORM_START_TS = pd.Timestamp(STORM_START, tz="UTC")
STORM_END_TS = pd.Timestamp(STORM_END, tz="UTC")
COL = PALETTE
GROUP_COLORS = {"Orbital clock": COL["blue"], "Telemetry history": COL["teal"], "Space weather": COL["orange"]}
MODEL_COLORS = {
    "persistence": COL["grey"], "orbital_phase_reference": COL["navy"],
    "ridge_all": COL["purple"], "rf_all": COL["teal"], "hgb_all": COL["orange"],
    "hgb_orbital": COL["blue"],
}


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 190, "font.family": "DejaVu Sans",
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.edgecolor": "#374151", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#D1D5DB", "grid.alpha": 0.55, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8.8,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _naive(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts)
    if getattr(ts.dt, "tz", None) is not None:
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _save(fig, name: str):
    path = FIG_OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _shade_storm(ax, label: bool = False):
    ax.axvspan(STORM_START_TS.tz_localize(None), STORM_END_TS.tz_localize(None),
               color=COL["red"], alpha=0.10, zorder=0,
               label="Major storm window" if label else None)


def fig01_data_overview(prep):
    df = prep["prepared"].copy()
    t = _naive(df["timestamp"])
    fig, axes = plt.subplots(3, 1, figsize=(12.8, 8.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1, 1]})
    ax = axes[0]
    ax.plot(t, df["total_solar_power_w"], color=COL["blue"], lw=0.45, alpha=0.75)
    _shade_storm(ax, label=True)
    ax.set_ylabel("Total solar power (W)")
    ax.set_title("May 2024 overview: stable orbital power cycle throughout the geomagnetic storm")
    ax.legend(loc="upper right", ncol=2)
    ax.text(0.012, 0.90, "Power is zero for ~50% of every 90-min orbit (eclipse)", transform=ax.transAxes,
            fontsize=8.5, color="#374151", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", alpha=0.9))
    ax = axes[1]
    ax.plot(t, df["sym_h_nt"], color=COL["red"], lw=0.9)
    _shade_storm(ax)
    ax.axhline(-50, color="#6B7280", ls=":", lw=0.9)
    ax.text(t.iloc[10], -65, "SYM-H = -50 nT", fontsize=8, color="#4B5563")
    ax.set_ylabel("SYM-H (nT)")
    ax.annotate(f"minimum {df['sym_h_nt'].min():.0f} nT", xy=(pd.Timestamp("2024-05-11 03:00"), df["sym_h_nt"].min()),
                xytext=(pd.Timestamp("2024-05-14 12:00"), -400), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=COL["red"], lw=0.9), color=COL["red"])
    ax = axes[2]
    ax.plot(t, df["sw_speed_km_s"], color=COL["teal"], lw=0.8)
    _shade_storm(ax)
    ax.set_ylabel("Solar wind speed (km/s)")
    ax.set_xlabel("Date (UTC), May 2024")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlim(t.iloc[0], t.iloc[-1])
    fig.tight_layout()
    return _save(fig, "fig01_data_overview.png")


def fig02_orbit_cycle(prep):
    df = prep["prepared"].copy()
    sub = df[(df["timestamp"] >= pd.Timestamp("2024-05-01 00:00", tz="UTC")) &
             (df["timestamp"] < pd.Timestamp("2024-05-01 03:00", tz="UTC"))].copy()
    t = _naive(sub["timestamp"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 6.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1]})
    # Shade sunlit intervals
    sun = sub["is_sunlit"].to_numpy()
    starts = np.flatnonzero(np.diff(np.r_[0, sun]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[sun, 0]) == -1)
    for i, (a, b) in enumerate(zip(starts, ends)):
        ax1.axvspan(t.iloc[a], t.iloc[b], color=COL["gold"], alpha=0.14, lw=0, zorder=0,
                    label="Sunlit" if i == 0 else None)
        ax2.axvspan(t.iloc[a], t.iloc[b], color=COL["gold"], alpha=0.14, lw=0, zorder=0)
    ax1.plot(t, sub["total_solar_power_w"], color=COL["navy"], lw=1.8, label="Total power")
    ax1.plot(t, sub["panel1_power_w"], color=COL["blue"], lw=1.0, alpha=0.85, label="Panel 1")
    ax1.plot(t, sub["panel2_power_w"], color=COL["orange"], lw=1.0, alpha=0.85, label="Panel 2")
    ax1.set_ylabel("Power (W)")
    ax1.set_title("Orbital signature: 45 min sunlight, 45 min eclipse, 90-min period")
    ax1.legend(loc="upper right", ncol=4)
    ax1.set_ylim(-0.15, 5.9)
    ax1.annotate("Sunlit (~4.43 W total)", xy=(t.iloc[20], 4.4), xytext=(t.iloc[14], 5.25),
                 fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8, color="#374151"))
    ax1.annotate("Eclipse: current = 0, power = 0", xy=(t.iloc[60], 0.05), xytext=(t.iloc[48], 1.6),
                 fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8, color="#374151"))
    ax2.plot(t, sub["panel1_voltage_v"], color=COL["blue"], lw=1.2, label="Panel 1 voltage")
    ax2.plot(t, sub["panel2_voltage_v"], color=COL["orange"], lw=1.2, label="Panel 2 voltage")
    ax2.set_ylabel("Voltage (V)")
    ax2.set_xlabel("Time (UTC), 1 May 2024")
    ax2.legend(loc="center right", ncol=2)
    ax2.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.set_xlim(t.iloc[0], t.iloc[-1])
    ax2.text(0.012, 0.08, "Residual night voltage (~0.05 V) is sensor bias; it is not power generation",
             transform=ax2.transAxes, fontsize=8, color="#374151")
    fig.tight_layout()
    return _save(fig, "fig02_orbit_cycle.png")


def fig03_quality_cleaning(prep):
    cleaning = prep["cleaning"]
    sub = cleaning[cleaning["sentinel_count"] > 0].sort_values("sentinel_count")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    colors = [COL["red"] if "Dropped" in a else COL["orange"] for a in sub["action"]]
    ax.barh(sub["variable"], sub["sentinel_count"], color=colors, height=0.72)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Sentinel cells in timestamped rows (symlog scale)")
    ax.set_title("Weather sentinel values by variable")
    for y, v in enumerate(sub["sentinel_count"]):
        ax.text(v * 1.12 + 0.2, y, f"{v:,}", va="center", fontsize=8)
    ax.legend(handles=[Patch(color=COL["red"], label="100% sentinel -> column dropped"),
                       Patch(color=COL["orange"], label="Sentinel -> NaN, short gaps interpolated")],
              loc="lower right", fontsize=8)
    ax.tick_params(axis="y", labelsize=7.8)
    ax.set_xlim(0, 4e4)

    ax = axes[1]
    w = prep["weather"].reset_index()
    t = _naive(w["timestamp"])
    ax.plot(t, w["sw_speed_km_s"], color=COL["teal"], lw=0.9, label="Solar wind speed (km/s)")
    ax.set_ylabel("Solar wind speed (km/s)", color=COL["teal"])
    ax.tick_params(axis="y", labelcolor=COL["teal"])
    _shade_storm(ax, label=True)
    ax2 = ax.twinx()
    ax2.plot(t, w["sym_h_nt"], color=COL["red"], lw=0.9, alpha=0.85, label="SYM-H (nT)")
    ax2.set_ylabel("SYM-H (nT)", color=COL["red"])
    ax2.tick_params(axis="y", labelcolor=COL["red"])
    ax2.grid(False)
    ax.set_title("Cleaned 5-min weather series (868 untimed rows excluded)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("Date (UTC), May 2024")
    lines = [plt.Line2D([0], [0], color=COL["teal"], lw=1.5, label="Solar wind speed"),
             plt.Line2D([0], [0], color=COL["red"], lw=1.5, label="SYM-H"),
             Patch(color=COL["red"], alpha=0.15, label="Storm window")]
    ax.legend(handles=lines, loc="upper left", ncol=3, fontsize=8)
    ax.text(0.99, 0.02, "3 missing 5-min stamps (1 May 08:30, 08:35, 09:00)\nwere re-indexed; short gaps interpolated ≤ 15 min",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color="#374151",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", alpha=0.9))
    fig.tight_layout()
    return _save(fig, "fig03_quality_cleaning.png")


def fig04_power_distribution_phase(prep):
    df = prep["prepared"]
    sun = df[df["is_sunlit"] == 1]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    ax = axes[0, 0]
    ax.hist(df["total_solar_power_w"], bins=90, color=COL["blue"], alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlabel("Total solar power (W)")
    ax.set_ylabel("Minutes (log scale)")
    ax.set_title("Target distribution: zero-inflated by eclipse")
    ax.axvline(0.1, color=COL["red"], ls="--", lw=1.2)
    ax.text(0.30, 2200, "sunlit threshold\n0.1 W", color=COL["red"], fontsize=8.5)
    ax.annotate("Eclipse\n19,433 min", xy=(0.05, 19000), xytext=(0.55, 8000), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("Sunlit\n19,443 min\n3.26-5.70 W", xy=(4.4, 80), xytext=(1.5, 250), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax = axes[0, 1]
    prof = df.assign(ph=np.rint(df["orbit_phase_min"]).astype(int) % 90).groupby("ph")["total_solar_power_w"].agg(["mean", "std", "count"]).reset_index()
    ax.fill_between(prof["ph"], prof["mean"] - prof["std"], prof["mean"] + prof["std"], color=COL["blue"], alpha=0.18, label="±1 SD")
    ax.plot(prof["ph"], prof["mean"], color=COL["navy"], lw=1.8, label="Mean power")
    ax.axvspan(1, 45, color=COL["gold"], alpha=0.12, label="Clock sunlit phases")
    ax.set_xlabel("Orbital phase (min of 90-min cycle)")
    ax.set_ylabel("Total power (W)")
    ax.set_title("Mean power by orbital phase: a sharp square wave")
    ax.set_xlim(0, 89)
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    ax = axes[1, 0]
    storm = sun["timestamp"].between(STORM_START_TS, STORM_END_TS)
    ax.scatter(sun.loc[~storm, "panel1_power_w"], sun.loc[~storm, "panel2_power_w"], s=6, alpha=0.18,
               color=COL["blue"], label="Other sunlit", rasterized=True)
    ax.scatter(sun.loc[storm, "panel1_power_w"], sun.loc[storm, "panel2_power_w"], s=8, alpha=0.35,
               color=COL["red"], label="Major storm", rasterized=True)
    r = sun["panel1_power_w"].corr(sun["panel2_power_w"])
    ax.set_xlabel("Panel 1 power (W)")
    ax.set_ylabel("Panel 2 power (W)")
    ax.set_title(f"Panels vary independently in sunlight (r = {r:.3f})")
    ax.legend(loc="upper right", markerscale=2.5)
    ax = axes[1, 1]
    ax.hist(sun["panel1_power_w"], bins=55, density=True, alpha=0.55, color=COL["blue"], label="Panel 1")
    ax.hist(sun["panel2_power_w"], bins=55, density=True, alpha=0.55, color=COL["orange"], label="Panel 2")
    ax.axvline(sun["panel1_power_w"].mean(), color=COL["blue"], ls="--", lw=1.2)
    ax.axvline(sun["panel2_power_w"].mean(), color=COL["orange"], ls="--", lw=1.2)
    ax.set_xlabel("Panel power (W)")
    ax.set_ylabel("Density")
    ax.set_title("Sunlit panel power: Panel 1 is systematically higher")
    ax.legend(loc="upper right")
    ax.text(0.02, 0.95, f"P1 mean {sun['panel1_power_w'].mean():.3f} W\nP2 mean {sun['panel2_power_w'].mean():.3f} W\nP2/P1 = {sun['panel2_power_w'].mean()/sun['panel1_power_w'].mean():.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", alpha=0.9))
    fig.tight_layout()
    return _save(fig, "fig04_power_distribution_phase.png")


def fig05_correlation_heatmap(feat):
    frame = feat["frame"]
    cols = {
        "target": "Total power", "p_lag_0": "Power at origin (lag 0)",
        "sun_clock": "Clock sunlit flag", "phase90": "Orbital phase",
        "phase_sin": "sin(orbital phase)",
        "wx_sw_speed_km_s_lag0": "SW speed", "wx_sw_density_p_cc_lag0": "SW density",
        "wx_p5_log_lag0": "log P5", "wx_sym_h_nt_lag0": "SYM-H",
        "wx_ae_nt_lag0": "AE", "wx_b_gse_z_nt_lag0": "Bz (GSE)", "wx_asy_h_nt_lag0": "ASY-H",
    }
    corr = frame[list(cols)].rename(columns=cols).corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10.8, 8.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr.columns, fontsize=8.5)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.55 else "#111827")
    ax.set_title("Spearman correlation matrix: orbital clock dominates; space weather is near zero")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Spearman ρ")
    fig.tight_layout()
    return _save(fig, "fig05_correlation_heatmap.png")


def fig06_feature_importance(feat):
    imp = feat["importance"].copy()
    grp = feat["group_importance"].copy()
    top = imp.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    y = np.arange(len(top))
    vals = top["importance_mean"].to_numpy()
    ax.barh(y, vals, xerr=top["importance_std"].to_numpy(),
            color=[GROUP_COLORS[g] for g in top["group"]], height=0.72, capsize=2)
    ax.set_xscale("symlog", linthresh=1e-4, linscale=0.8)
    ax.axvline(0, color="#111827", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"], fontsize=8.3)
    ax.set_xlabel("Permutation importance: MSE increase when shuffled (W², symlog)")
    ax.set_title("Top 15 features: orbital clock dominates")
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()], loc="lower right")
    ax.set_xlim(-3e-4, 8.0)
    for yi, v in zip(y, vals):
        if v >= 0:
            ax.text(v * 1.6 + 1e-4, yi, f"{v:.4g}", va="center", fontsize=7.5)
    ax = axes[1]
    y = np.arange(len(grp))
    gvals = grp["importance_mean"].to_numpy()
    ax.barh(y, gvals, xerr=grp["importance_std"].to_numpy(),
            color=[GROUP_COLORS[g] for g in grp["group"]], height=0.55, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(grp["group"])
    ax.axvline(0, color="#111827", lw=0.8)
    ax.set_xscale("symlog", linthresh=1e-3, linscale=0.8)
    ax.set_xlabel("Grouped permutation importance (symlog scale)")
    ax.set_title("Grouped importance: history and weather add nothing")
    for i, (v, n) in enumerate(zip(gvals, grp["n_features"])):
        if v >= 0.1:
            ax.text(0.05, i, f"{v:+.4f}\n({n} features)", va="center", ha="left",
                    color="white", fontsize=8.2, fontweight="bold")
        elif v >= 0:
            ax.text(v + grp["importance_std"].iloc[i] + 0.0015, i, f"{v:+.4f}\n({n} features)", va="center", ha="left", fontsize=8.2)
        else:
            ax.text(0.004, i, f"{v:+.4f}\n({n} features)", va="center", ha="left", fontsize=8.2)
    ax.set_xlim(-0.06, 12)
    fig.tight_layout()
    return _save(fig, "fig06_feature_importance.png")


def fig07_phase_response(prep, oof):
    df = prep["prepared"]
    actual = df.assign(ph=np.rint(df["orbit_phase_min"]).astype(int) % 90).groupby("ph")["total_solar_power_w"].mean()
    ref = oof.groupby(oof["orbit_phase_min"].round().astype(int))["orbital_phase_reference"].mean()
    hgb = oof.groupby(oof["orbit_phase_min"].round().astype(int))["hgb_orbital"].mean()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11.6, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax.axvspan(1, 45, color=COL["gold"], alpha=0.10, label="Clock sunlit phases")
    ax.plot(actual.index, actual.values, "o", ms=4.2, color="#111827", label="Observed phase mean (May 2024)")
    ax.plot(ref.index, ref.values, "--", lw=1.4, color=COL["navy"], label="Orbital-phase reference")
    ax.plot(hgb.index, hgb.values, "-", lw=2.0, color=COL["blue"], label="HistGradientBoosting (orbital only)")
    ax.set_ylabel("Total power (W)")
    ax.set_title("Phase response: the boosted orbital model smooths noise and sharpens the eclipse edges")
    ax.legend(loc="center right", ncol=2, fontsize=8)
    ax.set_xlim(0, 89)
    ax2.axhline(0, color="#111827", lw=0.8)
    ax2.axvspan(1, 45, color=COL["gold"], alpha=0.10)
    ax2.plot(actual.index, actual.values - ref.reindex(actual.index).values, color=COL["navy"], lw=1.2, label="Observed - reference")
    ax2.plot(actual.index, actual.values - hgb.reindex(actual.index).values, color=COL["blue"], lw=1.2, label="Observed - HGB orbital")
    ax2.set_ylabel("Residual (W)")
    ax2.set_xlabel("Orbital phase (min of 90-min cycle)")
    ax2.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig07_phase_response.png")


def fig08_model_comparison(summary, fold_cv):
    order = ["hgb_orbital", "orbital_phase_reference", "rf_all", "hgb_all", "ridge_all"]
    sub = summary.set_index("model").loc[order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x = np.arange(len(sub))
    bars = ax.bar(x, sub["cv_rmse_mean"], yerr=sub["cv_rmse_std"], capsize=3,
                  color=[MODEL_COLORS[m] for m in sub["model"]], width=0.64, alpha=0.92)
    for i, m in enumerate(sub["model"]):
        vals = [fold_cv[(fold_cv["model"] == m) & (fold_cv["fold"] == fold)]["RMSE"].iloc[0] for fold in range(1, 6)]
        offsets = np.linspace(-0.18, 0.18, 5)
        ax.scatter(i + offsets, vals, s=16, color="#111827", alpha=0.55, zorder=3)
    for i, (v, s) in enumerate(zip(sub["cv_rmse_mean"], sub["cv_rmse_std"])):
        ax.text(i, max(v + s, max(fold_cv[fold_cv["model"] == sub["model"].iloc[i]]["RMSE"])) + 0.005,
                f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["HGB\norbital", "Phase\nreference", "RF\nall", "HGB\nall", "Ridge\nall"], fontsize=8.6)
    ax.set_ylabel("CV RMSE (W), lower is better")
    ax.set_ylim(0.30, 0.435)
    ax.set_title("Expanding-window CV RMSE (bars: mean ± 1 SD; dots: individual folds)")
    ax.text(0.985, 0.965, "Persistence (naive): 2.578 W\n(off-scale, not shown)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=COL["grey"],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D1D5DB", alpha=0.95))
    ax = axes[1]
    for m in ["orbital_phase_reference", "hgb_orbital", "rf_all", "hgb_all", "ridge_all"]:
        d = fold_cv[fold_cv["model"] == m].sort_values("fold")
        ax.plot(d["fold"], d["RMSE"], "o-", lw=1.8 if m in ("hgb_orbital", "orbital_phase_reference") else 1.1,
                ms=5, color=MODEL_COLORS[m], label=summary.set_index("model").loc[m, "model_label"])
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["Fold 1\n10-13 May\n(storm)", "Fold 2\n14-17 May", "Fold 3\n18-21 May", "Fold 4\n22-24 May", "Fold 5\n25-27 May"])
    ax.set_ylabel("Fold RMSE (W)")
    ax.set_title("Fold-by-fold stability")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.set_ylim(0.30, 0.44)
    fig.tight_layout()
    return _save(fig, "fig08_model_comparison.png")


def fig09_predictions_diagnostics(oof):
    final = oof[oof["fold"] == 5].copy()
    final["t"] = _naive(final["timestamp"])
    zoom = final[(final["t"] >= pd.Timestamp("2024-05-25 06:00")) & (final["t"] < pd.Timestamp("2024-05-25 12:00"))]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    ax = axes[0, 0]
    ax.plot(zoom["t"], zoom["target"], color="#111827", lw=1.8, label="Observed")
    ax.plot(zoom["t"], zoom["hgb_orbital"], color=COL["blue"], lw=1.3, label="HGB orbital")
    ax.plot(zoom["t"], zoom["orbital_phase_reference"], color=COL["navy"], lw=1.0, ls="--", label="Phase reference")
    ax.plot(zoom["t"], zoom["persistence"], color=COL["grey"], lw=0.9, alpha=0.65, ls=":", label="Persistence (15-min lag)")
    ax.set_title("Final fold, 6-hour window: 15-min-ahead forecasts")
    ax.set_ylabel("Total power (W)")
    ax.set_xlabel("Time (UTC), 25 May 2024")
    ax.set_ylim(-0.25, 6.7)
    ax.legend(loc="upper center", ncol=4, fontsize=7.3, framealpha=0.95)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax = axes[0, 1]
    ax.scatter(final["target"], final["hgb_orbital"], s=8, alpha=0.25, color=COL["blue"], rasterized=True)
    lims = [-0.2, 6.0]
    ax.plot(lims, lims, color="#111827", lw=1.0, ls="--")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Observed total power (W)")
    ax.set_ylabel("Predicted total power (W)")
    rmse = np.sqrt(np.mean((final["hgb_orbital"] - final["target"]) ** 2))
    ax.set_title(f"Final fold: predicted vs observed (RMSE = {rmse:.3f} W)")
    ax = axes[1, 0]
    resid = final["hgb_orbital"] - final["target"]
    ax.hist(resid, bins=55, color=COL["blue"], alpha=0.82)
    ax.axvline(0, color="#111827", lw=0.9)
    ax.set_xlabel("Residual: predicted - observed (W)")
    ax.set_ylabel("Minutes")
    ax.set_title("Residual distribution: bounded by eclipse/sunlight states")
    ax = axes[1, 1]
    r = resid.to_numpy()
    lags = np.arange(1, 91)
    acf = [np.corrcoef(r[:-k], r[k:])[0, 1] for k in lags]
    ax.plot(lags, acf, color=COL["blue"], lw=1.3)
    ax.axhline(0, color="#111827", lw=0.8)
    ax.axvspan(43, 47, color=COL["red"], alpha=0.10, label="~45-min half-orbit lag")
    ax.set_xlabel("Lag (min)")
    ax.set_ylabel("Residual autocorrelation")
    ax.set_title("Residual ACF: no slow temporal signal left")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig09_predictions_diagnostics.png")


def fig10_error_by_condition(cond):
    order_models = ["orbital_phase_reference", "hgb_orbital", "rf_all", "hgb_all", "ridge_all"]
    labels = {"orbital_phase_reference": "Phase reference", "hgb_orbital": "HGB orbital", "rf_all": "RF all",
              "hgb_all": "HGB all", "ridge_all": "Ridge all"}
    cond_order = ["All rows", "Sunlit", "Eclipse", "Sunlit interior (phase 1-44)", "Boundary phase (0 or 45)",
                  "Sunrise transition", "Sunset transition", "Major storm, sunlit", "Quiet conditions, sunlit"]
    piv = cond[cond["model"].isin(order_models)].pivot(index="model", columns="condition", values="RMSE").loc[order_models, cond_order]
    fig, ax = plt.subplots(figsize=(13.2, 4.8))
    im = ax.imshow(piv.values, cmap="YlOrRd", aspect="auto", vmin=0.25, vmax=2.2)
    ax.set_xticks(range(len(cond_order)))
    ax.set_xticklabels([c.replace(" (phase 1-44)", "\n(interior)").replace(" (0 or 45)", "\n(boundary)") for c in cond_order],
                       rotation=25, ha="right", fontsize=8.4)
    ax.set_yticks(range(len(order_models)))
    ax.set_yticklabels([labels[m] for m in order_models], fontsize=9)
    for i in range(len(order_models)):
        for j in range(len(cond_order)):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.4,
                    color="white" if v > 1.45 else "#111827")
    ax.set_title("Pooled out-of-fold RMSE (W) by operating condition")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="RMSE (W)")
    fig.tight_layout()
    return _save(fig, "fig10_error_by_condition.png")


def fig11_stat_tests(model_stats, summary):
    tests = model_stats["tests"].copy()
    labels = {"ridge_all": "Ridge (all)", "rf_all": "Random Forest (all)",
              "hgb_all": "HGB (all)", "hgb_orbital": "HGB (orbital only)"}
    tests["label"] = tests["advanced"].map(labels)
    tests = tests.sort_values("rmse_diff_adv_minus_ref")
    fig, ax = plt.subplots(figsize=(9.8, 4.7))
    y = np.arange(len(tests))
    colors = [COL["green"] if hi < 0 else (COL["red"] if lo > 0 else COL["grey"])
              for lo, hi in zip(tests["rmse_diff_ci_low"], tests["rmse_diff_ci_high"])]
    ax.axvline(0, color="#111827", lw=1.0)
    for i, (_, r) in enumerate(tests.iterrows()):
        c = colors[i]
        ax.errorbar(r["rmse_diff_adv_minus_ref"], i,
                    xerr=[[r["rmse_diff_adv_minus_ref"] - r["rmse_diff_ci_low"]],
                          [r["rmse_diff_ci_high"] - r["rmse_diff_adv_minus_ref"]]],
                    fmt="o", ms=7, capsize=4, lw=2, color="#111827", ecolor=c, elinewidth=2.4)
        ax.scatter(r["rmse_diff_adv_minus_ref"], i, s=70, color=c, zorder=3)
        if r["rmse_diff_adv_minus_ref"] >= 0:
            tx, ha = r["rmse_diff_ci_high"] + 0.0015, "left"
        else:
            tx, ha = 0.003, "left"
        ax.text(tx, i,
                f"{r['rmse_diff_adv_minus_ref']:+.4f} W\nDM p={r['dm_p_value']:.2g}, Holm p={r['holm_p_value']:.2g}",
                va="center", ha=ha, fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels(tests["label"])
    ax.set_xlabel("RMSE difference: advanced - reference (W); negative = advanced better")
    ax.set_title("Paired accuracy differences vs orbital-phase reference (95% block-bootstrap CI)")
    ax.set_xlim(-0.045, 0.062)
    ax.set_ylim(-0.6, len(tests) - 0.4)
    ax.grid(axis="x", alpha=0.5)
    fig.tight_layout()
    return _save(fig, "fig11_stat_tests.png")


def fig12_bonus_storm(prep, bonus):
    df = prep["prepared"]
    sun = df[df["is_sunlit"] == 1].copy()
    sun["date"] = sun["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    daily = sun.groupby("date").agg(mean=("total_solar_power_w", "mean"), std=("total_solar_power_w", "std"), n=("total_solar_power_w", "size")).reset_index()
    daily["se"] = daily["std"] / np.sqrt(daily["n"])
    storm = sun["timestamp"].between(STORM_START_TS, STORM_END_TS)
    quiet = (sun["sym_h_nt"] > -20) & (sun["sw_speed_km_s"] < 500)
    cond = bonus["conditions"].set_index("variable")
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    ax = axes[0, 0]
    ax.fill_between(daily["date"], daily["mean"] - 1.96 * daily["se"], daily["mean"] + 1.96 * daily["se"], color=COL["blue"], alpha=0.18)
    ax.plot(daily["date"], daily["mean"], "o-", color=COL["navy"], ms=3.5, lw=1.4)
    ax.axvspan(STORM_START_TS.tz_localize(None).normalize(), STORM_END_TS.tz_localize(None).normalize(), color=COL["red"], alpha=0.10, label="Storm window")
    ax.set_ylabel("Daily mean sunlit power (W)")
    ax.set_title("Daily mean sunlit power is flat through the storm")
    ax.legend(loc="lower right", fontsize=8)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylim(4.38, 4.48)
    ax = axes[0, 1]
    data = [sun.loc[quiet, "total_solar_power_w"].to_numpy(), sun.loc[storm, "total_solar_power_w"].to_numpy()]
    parts = ax.violinplot(data, positions=[1, 2], showmeans=False, showextrema=False, widths=0.75)
    for pc, c in zip(parts["bodies"], [COL["teal"], COL["red"]]):
        pc.set_facecolor(c); pc.set_alpha(0.35); pc.set_edgecolor("none")
    bp = ax.boxplot(data, positions=[1, 2], widths=0.18, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#111827", lw=1.2), whiskerprops=dict(color="#374151"), capprops=dict(color="#374151"))
    for patch, c in zip(bp["boxes"], [COL["teal"], COL["red"]]):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"Quiet\n(n={int(quiet.sum()):,})", f"Major storm\n(n={int(storm.sum()):,})"])
    ax.set_ylabel("Sunlit total power (W)")
    ax.set_title("Storm vs quiet sunlit power distributions overlap almost completely")
    d = cond.loc["total_solar_power_w"]
    ax.text(0.02, 0.96, f"Δmean = {d['diff_storm_minus_quiet']:+.4f} W\n95% CI [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}]\nWelch p = {d['welch_p']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D1D5DB"))
    ax = axes[1, 0]
    vars_plot = ["total_solar_power_w", "panel1_power_w", "panel2_power_w", "panel1_voltage_v", "panel2_voltage_v", "panel1_current_a", "panel2_current_a"]
    labs = ["Total\npower", "Panel 1\npower", "Panel 2\npower", "Panel 1\nvoltage", "Panel 2\nvoltage", "Panel 1\ncurrent", "Panel 2\ncurrent"]
    d = cond.loc[vars_plot]
    y = np.arange(len(vars_plot))
    ax.errorbar(d["diff_storm_minus_quiet"], y,
                xerr=[d["diff_storm_minus_quiet"] - d["ci95_low"], d["ci95_high"] - d["diff_storm_minus_quiet"]],
                fmt="o", color=COL["navy"], ecolor=COL["blue"], capsize=3, ms=5)
    ax.axvline(0, color="#111827", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8)
    ax.set_xlabel("Storm - quiet difference (native units: W, V, A)")
    ax.set_title("Storm effects are tiny and mostly span zero")
    ax = axes[1, 1]
    dc = bonus["daily_corr"]
    dcol = bonus["daily"]
    r = np.corrcoef(dcol["sym_h_min_nt"], dcol["mean_power_w"])[0, 1]
    ax.scatter(dcol["sym_h_min_nt"], dcol["mean_power_w"], s=36, color=COL["blue"], alpha=0.8)
    coef = np.polyfit(dcol["sym_h_min_nt"], dcol["mean_power_w"], 1)
    xs = np.linspace(dcol["sym_h_min_nt"].min(), dcol["sym_h_min_nt"].max(), 50)
    ax.plot(xs, np.polyval(coef, xs), color=COL["red"], lw=1.2, ls="--")
    ax.set_xlabel("Daily minimum SYM-H (nT)")
    ax.set_ylabel("Daily mean sunlit power (W)")
    ax.set_title(f"Daily scale: no association (r = {r:+.2f}, p = {dc.iloc[0]['pearson_p']:.2f})")
    ax.set_ylim(4.38, 4.48)
    fig.tight_layout()
    return _save(fig, "fig12_bonus_storm.png")


def fig13_bonus_bins(bonus):
    bins = bonus["bins"]
    anova = bonus["anova"].set_index("family")
    fams = ["Geomagnetic (SYM-H)", "Solar wind speed", "P5 proton flux"]
    overall = float(bonus["sun"]["total_solar_power_w"].mean())
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5))
    colors = [COL["teal"], COL["blue"], COL["orange"]]
    for ax, fam, c in zip(axes, fams, colors):
        sub = bins[bins["family"] == fam]
        x = np.arange(len(sub))
        ax.errorbar(x, sub["mean_power_w"],
                    yerr=[sub["mean_power_w"] - sub["ci95_low"], sub["ci95_high"] - sub["mean_power_w"]],
                    fmt="o", ms=8, capsize=4, lw=1.8, color=c, ecolor="#111827", zorder=3)
        ax.axhline(overall, color=COL["red"], ls="--", lw=1.1, label="Overall sunlit mean")
        ax.set_xticks(x); ax.set_xticklabels(sub["bin"], rotation=20, ha="right", fontsize=7.8)
        ax.set_ylim(4.40, 4.46)
        ax.set_title(f"{fam}\nANOVA p = {anova.loc[fam, 'anova_p']:.2f}, η² = {anova.loc[fam, 'eta_squared']:.4f}")
        for xi, (v, n, hi) in enumerate(zip(sub["mean_power_w"], sub["n"], sub["ci95_high"])):
            ax.text(xi, hi + 0.0022, f"n={n:,}", ha="center", fontsize=7.2)
        ax.set_ylabel("Mean sunlit total power (W)" if fam == fams[0] else "")
        if fam == fams[0]:
            ax.legend(loc="lower right", fontsize=7.5)
    fig.suptitle("Solar power across environmental condition bins: all means lie within ±0.02 W of 4.43 W", y=1.02, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig13_bonus_condition_bins.png")


def fig14_bonus_lag_heatmap(bonus):
    lags = bonus["lags"]
    summary = bonus["summary"]
    keep = ["sw_speed_km_s", "sw_density_p_cc", "p5_log", "sym_h_nt", "sym_d_nt", "ae_nt",
            "al_nt", "au_nt", "asy_h_nt", "b_gse_z_nt", "b_gse_y_nt", "e2_0_log"]
    nice = {"sw_speed_km_s": "SW speed", "sw_density_p_cc": "SW density", "p5_log": "log P5",
            "sym_h_nt": "SYM-H", "sym_d_nt": "SYM-D", "ae_nt": "AE", "al_nt": "AL", "au_nt": "AU",
            "asy_h_nt": "ASY-H", "b_gse_z_nt": "Bz (GSE)", "b_gse_y_nt": "By (GSE)", "e2_0_log": "log E2.0"}
    sub = lags[lags["variable"].isin(keep) & (lags["lag_min"] % 10 == 0)]
    piv = sub.pivot(index="variable", columns="lag_min", values="spearman_rho_total").loc[keep]
    fig, ax = plt.subplots(figsize=(13.0, 5.6))
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-0.02, vmax=0.02, aspect="auto")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, fontsize=8.5)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([nice[v] for v in piv.index], fontsize=8.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:+.2f}", ha="center", va="center", fontsize=7.2, color="#111827")
    ax.set_xlabel("Weather lag before target time (min); only causal lags 0-180 min")
    ax.set_title(f"Lagged Spearman correlation with sunlit power residual: max |ρ| = {summary['max_abs_lag_correlation']:.4f}")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Spearman ρ (clipped at ±0.02)")
    ax.text(0.0, -0.24, f"All {len(lags):,} variable-lag tests: minimum BH-FDR q = {summary['min_lag_bh_q']:.3f}; no lag is significant after correction.",
            transform=ax.transAxes, fontsize=8.5, color="#374151")
    fig.tight_layout()
    return _save(fig, "fig14_bonus_lag_heatmap.png")


def fig15_bonus_panel_consistency(prep, bonus):
    df = prep["prepared"]
    sun = df[df["is_sunlit"] == 1]
    storm = sun["timestamp"].between(STORM_START_TS, STORM_END_TS)
    quiet = (sun["sym_h_nt"] > -20) & (sun["sw_speed_km_s"] < 500)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0))
    ax = axes[0, 0]
    ax.scatter(sun.loc[quiet, "panel1_power_w"], sun.loc[quiet, "panel2_power_w"], s=7, alpha=0.22, color=COL["teal"], label="Quiet", rasterized=True)
    ax.scatter(sun.loc[storm, "panel1_power_w"], sun.loc[storm, "panel2_power_w"], s=8, alpha=0.35, color=COL["red"], label="Major storm", rasterized=True)
    r = sun["panel1_power_w"].corr(sun["panel2_power_w"])
    ax.set_xlabel("Panel 1 power (W)"); ax.set_ylabel("Panel 2 power (W)")
    ax.set_title(f"Panel responses are uncorrelated in sunlight (r = {r:.3f})")
    ax.legend(loc="upper right", markerscale=2.5)
    ax = axes[0, 1]
    s2 = sun.copy(); s2["date"] = s2["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    ratio = s2.groupby("date").apply(lambda g: g["panel2_power_w"].sum() / g["panel1_power_w"].sum(), include_groups=False)
    ax.plot(ratio.index, ratio.values, "o-", ms=3.5, color=COL["navy"], lw=1.3)
    ax.axvspan(STORM_START_TS.tz_localize(None).normalize(), STORM_END_TS.tz_localize(None).normalize(), color=COL["red"], alpha=0.10)
    ax.set_ylabel("Daily energy ratio: Panel 2 / Panel 1")
    ax.set_title("Panel 2/Panel 1 ratio is stable around 0.85")
    ax.set_ylim(0.80, 0.89)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax = axes[1, 0]
    vd = bonus["var_decomp"]
    x = np.arange(len(vd))
    ax.bar(x, vd["var_share_current_pct"], color=COL["blue"], label="log current variance")
    ax.bar(x, vd["var_share_voltage_pct"], bottom=vd["var_share_current_pct"], color=COL["orange"], label="log voltage variance")
    ax.bar(x, vd["covariance_share_pct"], bottom=vd["var_share_current_pct"] + vd["var_share_voltage_pct"], color=COL["grey"], label="2 × covariance")
    ax.set_xticks(x); ax.set_xticklabels(vd["panel"])
    ax.set_ylabel("Share of variance of log power (%)")
    ax.set_title("Power variation is ~98% current-driven; voltage is nearly regulated")
    ax.legend(loc="lower right", fontsize=7.8)
    for xi, r_ in vd.iterrows():
        ax.text(xi, 101.5, f"V: {r_['sd_log_voltage']:.3f}\nI: {r_['sd_log_current']:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 112)
    ax = axes[1, 1]
    cond = bonus["conditions"].copy()
    order = ["total_solar_power_w", "panel1_power_w", "panel2_power_w", "panel1_voltage_v", "panel2_voltage_v", "panel1_current_a", "panel2_current_a"]
    labs = ["Total power", "P1 power", "P2 power", "P1 voltage", "P2 voltage", "P1 current", "P2 current"]
    c = cond.set_index("variable").loc[order]
    colors = [COL["red"] if "power" in v else (COL["blue"] if "voltage" in v else COL["teal"]) for v in order]
    ax.barh(np.arange(len(order)), c["cohen_d"], color=colors, alpha=0.85)
    ax.axvline(0, color="#111827", lw=0.9)
    ax.axvline(0.2, color=COL["grey"], ls=":", lw=0.9); ax.axvline(-0.2, color=COL["grey"], ls=":", lw=0.9)
    ax.set_yticks(np.arange(len(order))); ax.set_yticklabels(labs, fontsize=8.2)
    ax.set_xlabel("Standardized storm - quiet effect (Cohen's d)")
    ax.set_title("All storm effect sizes are negligible (|d| < 0.06)")
    ax.set_xlim(-0.12, 0.12)
    for i, v in enumerate(c["cohen_d"]):
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
    fig.tight_layout()
    return _save(fig, "fig15_bonus_panel_consistency.png")


def fig16_ablation(ablation):
    fig, ax = plt.subplots(figsize=(10.6, 4.9))
    sets = ["orbital", "orbital_history", "orbital_weather", "all"]
    set_labels = ["Orbital\n(9 features)", "Orbital +\nhistory (29)", "Orbital +\nweather (37)", "All\n(57)"]
    x = np.arange(len(sets))
    width = 0.36
    for i, (family, color) in enumerate([("ridge", COL["purple"]), ("hgb", COL["blue"])]):
        vals, stds = [], []
        for s in sets:
            key = f"{family}_{'all' if s == 'all' else s.replace('orbital_history', 'history').replace('orbital_weather', 'weather').replace('orbital', 'orbital')}"
            row = ablation[ablation["model"] == key]
            vals.append(row["cv_rmse_mean"].iloc[0]); stds.append(row["cv_rmse_std"].iloc[0])
        bars = ax.bar(x + (i - 0.5) * width, vals, width, yerr=stds, capsize=3, color=color, alpha=0.9,
                      label="Ridge" if family == "ridge" else "HistGradientBoosting")
        for xi, v, s in zip(x + (i - 0.5) * width, vals, stds):
            ax.text(xi, v + s + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ref = ablation[ablation["model"] == "orbital_phase_reference"]["cv_rmse_mean"].iloc[0]
    ax.axhline(ref, color=COL["navy"], ls="--", lw=1.2, label=f"Orbital-phase reference ({ref:.3f} W)")
    ax.set_xticks(x); ax.set_xticklabels(set_labels)
    ax.set_ylabel("CV RMSE (W), mean ± 1 SD")
    ax.set_ylim(0.30, 0.435)
    ax.set_title("Feature-set ablation: extra history or space-weather features never improve HGB")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig16_ablation.png")


def fig17_validation_design():
    fig, ax = plt.subplots(figsize=(11.8, 4.1))
    colors_train, colors_test = "#B8C7D9", COL["blue"]
    ylabels = []
    for i, fold in enumerate(FOLDS):
        y = len(FOLDS) - i
        start = pd.Timestamp(fold["test_start"]); end = pd.Timestamp(fold["test_end"])
        t0 = pd.Timestamp("2024-05-01")
        ax.barh(y, (start - t0).days, left=t0, color=colors_train, height=0.55)
        ax.barh(y, (end - start).days, left=start, color=colors_test, height=0.55)
        ax.text(t0 + pd.Timedelta(days=0.2), y, f"Train: all data before {start.strftime('%d %b')} (15-min embargo)",
                va="center", fontsize=8.0, color="#1F2937")
        ax.text(start + (end - start) / 2, y, "Test", va="center", ha="center", fontsize=8.5,
                color="white", fontweight="bold")
        ylabels.append(f"Fold {fold['fold']}\n{start.strftime('%d %b')}–{(end - pd.Timedelta(days=1)).strftime('%d %b')}")
    ax.axvspan(pd.Timestamp(STORM_START), pd.Timestamp(STORM_END), color=COL["red"], alpha=0.10)
    ax.set_yticks([len(FOLDS) - i for i in range(len(FOLDS))])
    ax.set_yticklabels(ylabels, fontsize=8.2)
    ax.set_xlim(pd.Timestamp("2024-05-01"), pd.Timestamp("2024-05-28"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("Date (UTC), May 2024")
    ax.set_title("Expanding-window validation: train on the past, test on the future, storm first out-of-sample")
    ax.legend(handles=[Patch(color=colors_train, label="Training window (expanding)"), Patch(color=colors_test, label="Test block"),
                       Patch(color=COL["red"], alpha=0.25, label="Major storm window")], loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=8)
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    return _save(fig, "fig17_validation_design.png")


def run_figures(prep: dict, feat: dict, model_res: dict, stat_res: dict, verbose: bool = True) -> list[str]:
    _style()
    paths = []
    paths.append(fig01_data_overview(prep))
    paths.append(fig02_orbit_cycle(prep))
    paths.append(fig03_quality_cleaning(prep))
    paths.append(fig04_power_distribution_phase(prep))
    paths.append(fig05_correlation_heatmap(feat))
    paths.append(fig06_feature_importance(feat))
    paths.append(fig07_phase_response(prep, model_res["oof"]))
    paths.append(fig08_model_comparison(model_res["summary"], model_res["fold_cv"]))
    paths.append(fig09_predictions_diagnostics(model_res["oof"]))
    paths.append(fig10_error_by_condition(model_res["conditions"]))
    paths.append(fig11_stat_tests(stat_res["model_stats"], model_res["summary"]))
    paths.append(fig12_bonus_storm(prep, stat_res["bonus"]))
    paths.append(fig13_bonus_bins(stat_res["bonus"]))
    paths.append(fig14_bonus_lag_heatmap(stat_res["bonus"]))
    paths.append(fig15_bonus_panel_consistency(prep, stat_res["bonus"]))
    paths.append(fig16_ablation(model_res["ablation"]))
    paths.append(fig17_validation_design())
    if verbose:
        print(f"Generated {len(paths)} figures in {FIG_OUT}")
    return [str(p) for p in paths]


if __name__ == "__main__":
    from .data_prep import run_data_prep
    from .features import run_feature_engineering
    from .modeling import run_modeling
    from .statistics_analysis import run_statistics
    prep = run_data_prep(verbose=False)
    feat = run_feature_engineering(prep["prepared"], verbose=False)
    model_res = run_modeling(feat["frame"], verbose=False)
    stat_res = run_statistics(model_res["oof"], model_res["summary"], prep["prepared"], verbose=False)
    run_figures(prep, feat, model_res, stat_res)
