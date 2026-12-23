"""Statistical validation of model differences and the space-weather bonus analysis.

Model comparisons:
  * Diebold-Mariano tests with Newey-West HAC variance (lag = 30 min) on paired
    squared-error losses over out-of-fold predictions.
  * Moving-block bootstrap (block = 90 min = one orbit) for RMSE differences.
  * Holm correction across the four advanced-vs-reference comparisons.

Bonus analysis:
  * Major storm (10 May 18:00 - 13 May 12:00 UTC) vs quiet baseline.
  * Welch t, Mann-Whitney, Cohen's d, Cliff's delta, bootstrap/ Welch CI, TOST.
  * Spearman correlations, lagged cross-correlations, condition bins, panel
    interaction tests, log-variance decomposition.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .config import (
    BONUS_WEATHER_VARS, BOOTSTRAP_BLOCK_MIN, BOOTSTRAP_REPS, DATA_OUT,
    QUIET_SPEED_MAX, QUIET_SYMH_MIN, RANDOM_STATE, STORM_END, STORM_START,
    TABLE_OUT,
)

STORM_START_TS = pd.Timestamp(STORM_START, tz="UTC")
STORM_END_TS = pd.Timestamp(STORM_END, tz="UTC")


# ---------------------------------------------------------------------------
# Model comparison statistics
# ---------------------------------------------------------------------------
def dm_test(loss_ref: np.ndarray, loss_adv: np.ndarray, hac_lag: int = 30) -> tuple[float, float, float]:
    """Diebold-Mariano test with Newey-West HAC variance.

    d_t = loss_ref - loss_adv.  Positive DM means the advanced model has lower loss.
    Returns (mean_d, DM_stat, two-sided p_value).
    """
    d = np.asarray(loss_ref, dtype=float) - np.asarray(loss_adv, dtype=float)
    n = len(d)
    dbar = float(d.mean())
    dc = d - dbar
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for k in range(1, hac_lag + 1):
        w = 1.0 - k / (hac_lag + 1.0)
        gamma = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * w * gamma
    var = max(var, 1e-18)
    dm_stat = dbar / np.sqrt(var / n)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
    return dbar, float(dm_stat), float(p)


def moving_block_bootstrap_indices(n: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Return a (reps, n) integer index matrix for a moving-block bootstrap."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(reps, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(reps, -1)[:, :n]
    return idx


def bootstrap_rmse_pair(y: np.ndarray, p_ref: np.ndarray, p_adv: np.ndarray,
                        block: int = BOOTSTRAP_BLOCK_MIN, reps: int = BOOTSTRAP_REPS,
                        seed: int = RANDOM_STATE) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = moving_block_bootstrap_indices(n, block, reps, rng)
    yb = y[idx]
    e_ref = (yb - p_ref[idx]) ** 2
    e_adv = (yb - p_adv[idx]) ** 2
    rmse_ref = np.sqrt(e_ref.mean(axis=1))
    rmse_adv = np.sqrt(e_adv.mean(axis=1))
    diff = rmse_adv - rmse_ref
    return {
        "rmse_ref_boot_mean": float(rmse_ref.mean()),
        "rmse_adv_boot_mean": float(rmse_adv.mean()),
        "rmse_diff_adv_minus_ref": float(np.mean(p_adv - y) ** 2 * 0 + np.sqrt(np.mean((p_adv - y) ** 2)) - np.sqrt(np.mean((p_ref - y) ** 2))),
        "rmse_diff_ci_low": float(np.quantile(diff, 0.025)),
        "rmse_diff_ci_high": float(np.quantile(diff, 0.975)),
        "rmse_ref_ci_low": float(np.quantile(rmse_ref, 0.025)),
        "rmse_ref_ci_high": float(np.quantile(rmse_ref, 0.975)),
        "rmse_adv_ci_low": float(np.quantile(rmse_adv, 0.025)),
        "rmse_adv_ci_high": float(np.quantile(rmse_adv, 0.975)),
        "prob_adv_better": float(np.mean(diff < 0)),
    }


def run_model_comparison_stats(oof: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    ref = "orbital_phase_reference"
    advanced = ["ridge_all", "rf_all", "hgb_all", "hgb_orbital"]
    y = oof["target"].to_numpy(dtype=float)
    e_ref = (y - oof[ref].to_numpy(dtype=float)) ** 2
    rows = []
    for adv in advanced:
        e_adv = (y - oof[adv].to_numpy(dtype=float)) ** 2
        mean_d, dm_stat, p = dm_test(e_ref, e_adv, hac_lag=30)
        boot = bootstrap_rmse_pair(y, oof[ref].to_numpy(dtype=float), oof[adv].to_numpy(dtype=float))
        rmse_ref = float(np.sqrt(e_ref.mean()))
        rmse_adv = float(np.sqrt(e_adv.mean()))
        rows.append({
            "comparison": f"{adv} vs {ref}",
            "reference": ref, "advanced": adv,
            "rmse_ref": rmse_ref, "rmse_advanced": rmse_adv,
            "mean_squared_loss_diff_ref_minus_adv": mean_d,
            "dm_stat": dm_stat, "dm_p_value": p,
            "rmse_diff_adv_minus_ref": boot["rmse_diff_adv_minus_ref"],
            "rmse_diff_ci_low": boot["rmse_diff_ci_low"],
            "rmse_diff_ci_high": boot["rmse_diff_ci_high"],
            "relative_rmse_change_pct": 100.0 * boot["rmse_diff_adv_minus_ref"] / rmse_ref,
            "prob_advanced_better_bootstrap": boot["prob_adv_better"],
        })
    tests = pd.DataFrame(rows)
    tests["holm_p_value"] = multipletests(tests["dm_p_value"], method="holm")[1]
    tests["significant_5pct"] = tests["holm_p_value"] < 0.05
    tests["direction"] = np.where(tests["dm_stat"] > 0, "Advanced lower squared-error loss",
                                  "Reference lower squared-error loss")
    tests.to_csv(TABLE_OUT / "table_model_stat_tests.csv", index=False)

    # Bootstrap CIs for every primary model RMSE
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    idx = moving_block_bootstrap_indices(n, BOOTSTRAP_BLOCK_MIN, BOOTSTRAP_REPS, rng)
    yb = y[idx]
    boot_rows = []
    for _, row in summary.iterrows():
        key = row["model"]
        p = oof[key].to_numpy(dtype=float)
        eb = (yb - p[idx]) ** 2
        rmses = np.sqrt(eb.mean(axis=1))
        boot_rows.append({
            "model": key, "model_label": row["model_label"],
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "rmse_ci_low": float(np.quantile(rmses, 0.025)),
            "rmse_ci_high": float(np.quantile(rmses, 0.975)),
            "bootstrap_se": float(rmses.std(ddof=1)),
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(TABLE_OUT / "table_model_rmse_ci.csv", index=False)

    # Fold-level paired differences
    fold_rows = []
    fold_cv = pd.read_csv(TABLE_OUT / "table_model_cv.csv")
    for adv in advanced:
        a = fold_cv[fold_cv["model"] == ref].set_index("fold")["RMSE"]
        b = fold_cv[fold_cv["model"] == adv].set_index("fold")["RMSE"]
        d = (b - a).dropna()
        fold_rows.append({
            "advanced": adv, "reference": ref,
            "mean_fold_rmse_diff_adv_minus_ref": float(d.mean()),
            "std_fold_rmse_diff": float(d.std(ddof=1)),
            "n_folds_advanced_better": int((d < 0).sum()), "n_folds": int(len(d)),
            "min_fold_diff": float(d.min()), "max_fold_diff": float(d.max()),
        })
    fold_paired = pd.DataFrame(fold_rows)
    fold_paired.to_csv(TABLE_OUT / "table_model_fold_differences.csv", index=False)

    # Selected-vs-best-full comparison (HGB orbital vs RF all), exploratory
    comp_rows = []
    for adv in ["rf_all", "hgb_all", "ridge_all"]:
        e_a = (y - oof["hgb_orbital"].to_numpy(dtype=float)) ** 2
        e_b = (y - oof[adv].to_numpy(dtype=float)) ** 2
        mean_d, dm_stat, p = dm_test(e_a, e_b, hac_lag=30)
        comp_rows.append({"comparison": f"{adv} vs hgb_orbital", "mean_loss_diff_hgb_orbital_minus_other": mean_d,
                          "dm_stat": dm_stat, "p_value": p})
    pd.DataFrame(comp_rows).to_csv(TABLE_OUT / "table_model_selected_vs_full.csv", index=False)

    return {"tests": tests, "rmse_ci": boot_df, "fold_paired": fold_paired,
            "selected_vs_full": pd.DataFrame(comp_rows)}


# ---------------------------------------------------------------------------
# Bonus: space weather vs solar power
# ---------------------------------------------------------------------------
def _welch_ci(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """Welch difference CI (a - b); returns (diff, low, high)."""
    diff = float(np.mean(a) - np.mean(b))
    se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
    df = (np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)) ** 2 / (
        (np.var(a, ddof=1) / len(a)) ** 2 / (len(a) - 1) + (np.var(b, ddof=1) / len(b)) ** 2 / (len(b) - 1)
    )
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return diff, diff - tcrit * se, diff + tcrit * se


def tost_equivalence(a: np.ndarray, b: np.ndarray, margin: float) -> tuple[float, float, float]:
    """Welch TOST for equivalence within +/- margin. Returns (diff, p_tost, df)."""
    diff = float(np.mean(a) - np.mean(b))
    se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
    df = (np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)) ** 2 / (
        (np.var(a, ddof=1) / len(a)) ** 2 / (len(a) - 1) + (np.var(b, ddof=1) / len(b)) ** 2 / (len(b) - 1)
    )
    t_lower = (diff + margin) / se      # H0: diff <= -margin
    t_upper = (diff - margin) / se      # H0: diff >= +margin
    p_lower = 1 - stats.t.cdf(t_lower, df)
    p_upper = stats.t.cdf(t_upper, df)
    return diff, float(max(p_lower, p_upper)), float(df)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2.0 * u / (len(a) * len(b)) - 1.0)


def run_bonus_analysis(prepared: pd.DataFrame, verbose: bool = True) -> dict[str, Any]:
    df = prepared.sort_values("timestamp").reset_index(drop=True).copy()
    df["sunlit"] = df["is_sunlit"].eq(1)
    df["storm"] = df["timestamp"].between(STORM_START_TS, STORM_END_TS)
    df["quiet"] = (df["sym_h_nt"] > QUIET_SYMH_MIN) & (df["sw_speed_km_s"] < QUIET_SPEED_MAX)
    df["e2_0_log"] = np.log1p(df["e2_0"].clip(lower=0))
    df["panel_ratio_p2_p1"] = df["panel2_power_w"] / df["panel1_power_w"].replace(0, np.nan)

    sun = df[df["sunlit"]].copy()
    storm_sun = sun[sun["storm"]]
    quiet_sun = sun[sun["quiet"]]

    # ---- 1. Storm vs quiet condition comparison --------------------------
    variables = [
        ("total_solar_power_w", "Total solar power", "W"),
        ("panel1_power_w", "Panel 1 power", "W"),
        ("panel2_power_w", "Panel 2 power", "W"),
        ("panel_ratio_p2_p1", "Panel 2 / Panel 1 power ratio", "ratio"),
        ("panel1_voltage_v", "Panel 1 voltage", "V"),
        ("panel2_voltage_v", "Panel 2 voltage", "V"),
        ("panel1_current_a", "Panel 1 current", "A"),
        ("panel2_current_a", "Panel 2 current", "A"),
    ]
    cond_rows = []
    for col, label, unit in variables:
        a = storm_sun[col].dropna().to_numpy()
        b = quiet_sun[col].dropna().to_numpy()
        diff, lo, hi = _welch_ci(a, b)
        ttest = stats.ttest_ind(a, b, equal_var=False)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled_sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
        cohen_d = diff / pooled_sd
        margin = 0.01 * abs(float(np.mean(b)))
        _, p_tost, _ = tost_equivalence(a, b, margin)
        cond_rows.append({
            "variable": col, "label": label, "unit": unit,
            "n_storm": len(a), "n_quiet": len(b),
            "mean_storm": float(np.mean(a)), "std_storm": float(np.std(a, ddof=1)),
            "mean_quiet": float(np.mean(b)), "std_quiet": float(np.std(b, ddof=1)),
            "diff_storm_minus_quiet": diff, "ci95_low": lo, "ci95_high": hi,
            "welch_t": float(ttest.statistic), "welch_p": float(ttest.pvalue),
            "mannwhitney_p": float(mw.pvalue),
            "cohen_d": float(cohen_d), "cliffs_delta": cliffs_delta(a, b),
            "relative_diff_pct": 100.0 * diff / abs(float(np.mean(b))),
            "equivalence_margin_1pct": margin, "tost_p_value": p_tost,
            "equivalent_within_1pct": bool(p_tost < 0.05),
        })
    cond = pd.DataFrame(cond_rows)
    cond["bh_q_value"] = multipletests(cond["welch_p"], method="fdr_bh")[1]
    cond["practical_significance"] = np.where(
        cond["equivalent_within_1pct"], "No: statistically equivalent to zero within +/-1%",
        "Inconclusive / small",
    )
    cond.to_csv(TABLE_OUT / "table_bonus_conditions.csv", index=False)

    # Alternative broad storm definition (SYM-H <= -50 nT) as sensitivity check
    broad_storm = sun[sun["sym_h_nt"] <= -50]
    sens_rows = []
    for col, label, unit in variables:
        a = broad_storm[col].dropna().to_numpy()
        b = quiet_sun[col].dropna().to_numpy()
        diff, lo, hi = _welch_ci(a, b)
        tt = stats.ttest_ind(a, b, equal_var=False)
        sens_rows.append({"definition": "SYM-H <= -50 nT (all disturbed periods)", "variable": col,
                          "n_storm": len(a), "n_quiet": len(b), "mean_storm": a.mean(), "mean_quiet": b.mean(),
                          "diff": diff, "ci95_low": lo, "ci95_high": hi, "welch_p": float(tt.pvalue)})
    sensitivity = pd.DataFrame(sens_rows)
    sensitivity.to_csv(TABLE_OUT / "table_bonus_storm_definition_sensitivity.csv", index=False)

    # ---- 2. Overall correlations (sunlit only) ----------------------------
    corr_vars = BONUS_WEATHER_VARS + ["e2_0_log"]
    corr_rows = []
    for c in corr_vars:
        sub = sun[[c, "total_solar_power_w", "panel1_power_w", "panel2_power_w"]].dropna()
        pr = stats.pearsonr(sub[c], sub["total_solar_power_w"])
        sr = stats.spearmanr(sub[c], sub["total_solar_power_w"])
        s1 = stats.spearmanr(sub[c], sub["panel1_power_w"])
        s2 = stats.spearmanr(sub[c], sub["panel2_power_w"])
        corr_rows.append({
            "variable": c, "n": len(sub),
            "pearson_r_total": float(pr.statistic), "pearson_p_total": float(pr.pvalue),
            "spearman_rho_total": float(sr.statistic), "spearman_p_total": float(sr.pvalue),
            "spearman_rho_panel1": float(s1.statistic), "spearman_p_panel1": float(s1.pvalue),
            "spearman_rho_panel2": float(s2.statistic), "spearman_p_panel2": float(s2.pvalue),
        })
    corr = pd.DataFrame(corr_rows)
    corr["bh_q_spearman_total"] = multipletests(corr["spearman_p_total"], method="fdr_bh")[1]
    corr["bh_q_pearson_total"] = multipletests(corr["pearson_p_total"], method="fdr_bh")[1]
    corr.to_csv(TABLE_OUT / "table_bonus_correlations.csv", index=False)

    # ---- 3. Lagged cross-correlations with power residuals ----------------
    # Residual = power - sunlit mean; removes the constant sunlit level.
    resid_total = (sun["total_solar_power_w"] - sun["total_solar_power_w"].mean()).to_numpy()
    resid_p1 = (sun["panel1_power_w"] - sun["panel1_power_w"].mean()).to_numpy()
    resid_p2 = (sun["panel2_power_w"] - sun["panel2_power_w"].mean()).to_numpy()
    lag_rows = []
    lag_list = list(range(0, 181, 5))
    for c in corr_vars:
        s_all = df[c]
        for lag in lag_list:
            s = s_all.shift(lag).loc[sun.index].to_numpy(dtype=float)
            ok = np.isfinite(s) & np.isfinite(resid_total)
            rho = stats.spearmanr(s[ok], resid_total[ok])
            rho1 = stats.spearmanr(s[ok], resid_p1[ok])
            rho2 = stats.spearmanr(s[ok], resid_p2[ok])
            lag_rows.append({
                "variable": c, "lag_min": lag, "n": int(ok.sum()),
                "spearman_rho_total": float(rho.statistic), "p_total": float(rho.pvalue),
                "spearman_rho_panel1": float(rho1.statistic), "spearman_rho_panel2": float(rho2.statistic),
            })
    lags = pd.DataFrame(lag_rows)
    lags["bh_q_total_all_lags"] = multipletests(lags["p_total"], method="fdr_bh")[1]
    lags.to_csv(TABLE_OUT / "table_bonus_lag_correlations.csv", index=False)

    lag_summary_rows = []
    for c in corr_vars:
        sub = lags[lags["variable"] == c]
        idx = sub["spearman_rho_total"].abs().idxmax()
        row = sub.loc[idx]
        lag_summary_rows.append({
            "variable": c, "max_abs_rho": float(abs(row["spearman_rho_total"])),
            "lag_at_max_min": int(row["lag_min"]), "rho_at_max": float(row["spearman_rho_total"]),
            "p_at_max": float(row["p_total"]), "min_bh_q_over_lags": float(sub["bh_q_total_all_lags"].min()),
            "n_lag_tests": len(sub), "any_q_below_0_05": bool((sub["bh_q_total_all_lags"] < 0.05).any()),
        })
    lag_summary = pd.DataFrame(lag_summary_rows).sort_values("max_abs_rho", ascending=False)
    lag_summary.to_csv(TABLE_OUT / "table_bonus_lag_summary.csv", index=False)

    # ---- 4. Environmental condition bins ----------------------------------
    bin_rows = []
    families = {
        "Geomagnetic (SYM-H)": [
            ("Quiet (SYM-H > -20 nT)", sun["sym_h_nt"] > -20),
            ("Active (-50 < SYM-H <= -20 nT)", sun["sym_h_nt"].between(-50, -20, inclusive="right")),
            ("Disturbed (SYM-H <= -50 nT)", sun["sym_h_nt"] <= -50),
        ],
        "Solar wind speed": [
            ("< 400 km/s", sun["sw_speed_km_s"] < 400),
            ("400-500 km/s", sun["sw_speed_km_s"].between(400, 500, inclusive="left")),
            ("500-700 km/s", sun["sw_speed_km_s"].between(500, 700, inclusive="left")),
            (">= 700 km/s", sun["sw_speed_km_s"] >= 700),
        ],
        "P5 proton flux": [
            ("< 1 pfu", sun["p5"] < 1),
            ("1-10 pfu", sun["p5"].between(1, 10, inclusive="left")),
            ("10-100 pfu", sun["p5"].between(10, 100, inclusive="left")),
            (">= 100 pfu", sun["p5"] >= 100),
        ],
    }
    anova_rows = []
    for fam, bins in families.items():
        groups = []
        for bname, mask in bins:
            vals = sun.loc[mask, "total_solar_power_w"].dropna().to_numpy()
            groups.append(vals)
            se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else np.nan
            bin_rows.append({
                "family": fam, "bin": bname, "n": len(vals), "mean_power_w": float(vals.mean()),
                "std_power_w": float(vals.std(ddof=1)), "ci95_low": float(vals.mean() - 1.96 * se),
                "ci95_high": float(vals.mean() + 1.96 * se),
                "min_power_w": float(vals.min()), "max_power_w": float(vals.max()),
            })
        # one-way ANOVA and Kruskal-Wallis across bins
        f_stat, p_anova = stats.f_oneway(*groups)
        k_stat, p_kw = stats.kruskal(*groups)
        grand = np.concatenate(groups)
        ss_between = sum(len(g) * (g.mean() - grand.mean()) ** 2 for g in groups)
        ss_total = ((grand - grand.mean()) ** 2).sum()
        anova_rows.append({"family": fam, "n_bins": len(groups), "anova_F": float(f_stat),
                           "anova_p": float(p_anova), "kruskal_H": float(k_stat), "kruskal_p": float(p_kw),
                           "eta_squared": float(ss_between / ss_total)})
    bins_df = pd.DataFrame(bin_rows)
    anova = pd.DataFrame(anova_rows)
    bins_df.to_csv(TABLE_OUT / "table_bonus_condition_bins.csv", index=False)
    anova.to_csv(TABLE_OUT / "table_bonus_condition_anova.csv", index=False)

    # ---- 5. Panel response similarity / interaction -----------------------
    # Correlation between panels within sunlight (and during storm/quiet).
    panel_corr_rows = []
    for name, sub in [("All sunlit", sun), ("Major storm", storm_sun), ("Quiet", quiet_sun)]:
        pr = stats.pearsonr(sub["panel1_power_w"], sub["panel2_power_w"])
        sr = stats.spearmanr(sub["panel1_power_w"], sub["panel2_power_w"])
        panel_corr_rows.append({"subset": name, "n": len(sub),
                                "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
                                "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue),
                                "mean_p2_minus_p1_w": float((sub["panel2_power_w"] - sub["panel1_power_w"]).mean()),
                                "mean_ratio_p2_p1": float((sub["panel2_power_w"] / sub["panel1_power_w"]).mean())})
    panel_corr = pd.DataFrame(panel_corr_rows)
    panel_corr.to_csv(TABLE_OUT / "table_bonus_panel_correlations.csv", index=False)

    # Interaction: (Panel2 storm effect - Panel1 storm effect) using HC3 OLS on stacked data.
    interaction_rows = []
    for metric, label in [("power_w", "Power"), ("voltage_v", "Voltage"), ("current_a", "Current")]:
        stacked = pd.DataFrame({
            "y": np.r_[storm_sun[f"panel1_{metric}"], storm_sun[f"panel2_{metric}"],
                       quiet_sun[f"panel1_{metric}"], quiet_sun[f"panel2_{metric}"]],
            "storm": np.r_[np.ones(len(storm_sun)), np.ones(len(storm_sun)),
                           np.zeros(len(quiet_sun)), np.zeros(len(quiet_sun))],
            "panel2": np.r_[np.zeros(len(storm_sun)), np.ones(len(storm_sun)),
                            np.zeros(len(quiet_sun)), np.ones(len(quiet_sun))],
        }).dropna()
        X = np.column_stack([np.ones(len(stacked)), stacked["storm"], stacked["panel2"],
                             stacked["storm"] * stacked["panel2"]])
        ols = sm.OLS(stacked["y"], X).fit(cov_type="HC3")
        b = np.asarray(ols.params)
        bse = np.asarray(ols.bse)
        pvals = np.asarray(ols.pvalues)
        ci = np.asarray(ols.conf_int())
        interaction_rows.append({
            "metric": label, "storm_effect_panel1": float(b[1]), "storm_effect_panel2": float(b[1] + b[3]),
            "difference_panel2_minus_panel1": float(b[3]), "interaction_se_hc3": float(bse[3]),
            "interaction_p_hc3": float(pvals[3]),
            "ci95_low": float(ci[3, 0]), "ci95_high": float(ci[3, 1]),
            "n": int(len(stacked)),
        })
    interaction = pd.DataFrame(interaction_rows)
    interaction.to_csv(TABLE_OUT / "table_bonus_panel_interactions.csv", index=False)

    # ---- 6. Variance decomposition of log power ---------------------------
    var_rows = []
    for p in (1, 2):
        sub = sun[[f"panel{p}_voltage_v", f"panel{p}_current_a", f"panel{p}_power_w"]].dropna()
        lnv = np.log(sub[f"panel{p}_voltage_v"])
        lni = np.log(sub[f"panel{p}_current_a"])
        lnp = np.log(sub[f"panel{p}_power_w"])
        vv, vi, vp = np.var(lnv, ddof=1), np.var(lni, ddof=1), np.var(lnp, ddof=1)
        cov = np.cov(lnv, lni, ddof=1)[0, 1]
        var_rows.append({
            "panel": f"Panel {p}", "sd_log_voltage": np.sqrt(vv), "sd_log_current": np.sqrt(vi),
            "sd_log_power": np.sqrt(vp), "var_share_voltage_pct": 100 * vv / vp,
            "var_share_current_pct": 100 * vi / vp, "covariance_share_pct": 100 * 2 * cov / vp,
            "corr_log_v_log_i": np.corrcoef(lnv, lni)[0, 1],
            "mean_voltage_v": sub[f"panel{p}_voltage_v"].mean(), "mean_current_a": sub[f"panel{p}_current_a"].mean(),
        })
    var_decomp = pd.DataFrame(var_rows)
    var_decomp.to_csv(TABLE_OUT / "table_bonus_variance_decomposition.csv", index=False)

    # ---- 7. Daily-scale correlations --------------------------------------
    sun2 = sun.copy()
    sun2["date"] = sun2["timestamp"].dt.strftime("%Y-%m-%d")
    daily = sun2.groupby("date").agg(
        mean_power_w=("total_solar_power_w", "mean"),
        sym_h_min_nt=("sym_h_nt", "min"), sw_speed_max_km_s=("sw_speed_km_s", "max"),
        p5_max=("p5", "max"), ae_max_nt=("ae_nt", "max"),
    ).reset_index()
    daily.to_csv(TABLE_OUT / "table_bonus_daily.csv", index=False)
    daily_corr_rows = []
    for c, label in [("sym_h_min_nt", "Daily minimum SYM-H"), ("sw_speed_max_km_s", "Daily maximum solar-wind speed"),
                     ("p5_max", "Daily maximum P5"), ("ae_max_nt", "Daily maximum AE")]:
        pr = stats.pearsonr(daily[c], daily["mean_power_w"])
        sr = stats.spearmanr(daily[c], daily["mean_power_w"])
        daily_corr_rows.append({"weather_metric": label, "n_days": len(daily),
                                "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
                                "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue)})
    daily_corr = pd.DataFrame(daily_corr_rows)
    daily_corr.to_csv(TABLE_OUT / "table_bonus_daily_correlations.csv", index=False)

    # ---- Summary JSON ------------------------------------------------------
    def get_cond(col):
        r = cond[cond["variable"] == col].iloc[0]
        return {k: (bool(r[k]) if isinstance(r[k], (bool, np.bool_)) else float(r[k]) if isinstance(r[k], (int, float, np.floating, np.integer)) else r[k])
                for k in ["mean_storm", "mean_quiet", "diff_storm_minus_quiet", "ci95_low", "ci95_high",
                          "welch_p", "mannwhitney_p", "cohen_d", "cliffs_delta", "relative_diff_pct",
                          "tost_p_value", "equivalent_within_1pct", "bh_q_value"]}

    summary_json = {
        "storm_window": {"start": STORM_START, "end": STORM_END,
                         "sym_h_min_nt": float(df.loc[df["storm"], "sym_h_nt"].min()),
                         "sw_speed_max_km_s": float(df.loc[df["storm"], "sw_speed_km_s"].max()),
                         "p5_max_pfu": float(df.loc[df["storm"], "p5"].max()),
                         "ae_max_nt": float(df.loc[df["storm"], "ae_nt"].max()),
                         "sunlit_rows": int(len(storm_sun))},
        "quiet_window": {"definition": "SYM-H > -20 nT and SW speed < 500 km/s",
                         "sunlit_rows": int(len(quiet_sun))},
        "conditions": {v[0]: get_cond(v[0]) for v in variables},
        "max_abs_correlation": float(corr["spearman_rho_total"].abs().max()),
        "min_correlation_bh_q": float(corr["bh_q_spearman_total"].min()),
        "max_abs_lag_correlation": float(lag_summary["max_abs_rho"].max()),
        "min_lag_bh_q": float(lag_summary["min_bh_q_over_lags"].min()),
        "panel_correlation_sunlit": panel_corr.iloc[0].to_dict(),
        "panel_interaction": interaction.to_dict(orient="records"),
        "variance_decomposition": var_decomp.to_dict(orient="records"),
        "condition_anova": anova.to_dict(orient="records"),
    }
    with open(TABLE_OUT / "bonus_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, default=lambda o: bool(o) if isinstance(o, (np.bool_,)) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    if verbose:
        print("Bonus analysis complete.")
        print(cond[["label", "mean_storm", "mean_quiet", "diff_storm_minus_quiet", "ci95_low",
                    "ci95_high", "welch_p", "bh_q_value", "tost_p_value"]].round(5).to_string(index=False))
        print("Max |Spearman rho| (sunlit power vs weather):", round(summary_json["max_abs_correlation"], 4))
        print("Max |lagged Spearman rho|:", round(summary_json["max_abs_lag_correlation"], 4))
        print("Panel corr (sunlit):", round(summary_json["panel_correlation_sunlit"]["pearson_r"], 4))
    return {"sun": sun, "storm_sun": storm_sun, "quiet_sun": quiet_sun,
            "conditions": cond, "sensitivity": sensitivity, "correlations": corr,
            "lags": lags, "lag_summary": lag_summary, "bins": bins_df, "anova": anova,
            "panel_corr": panel_corr, "interaction": interaction, "var_decomp": var_decomp,
            "daily": daily, "daily_corr": daily_corr, "summary": summary_json}


def run_statistics(oof: pd.DataFrame, summary: pd.DataFrame, prepared: pd.DataFrame,
                   verbose: bool = True) -> dict[str, Any]:
    model_stats = run_model_comparison_stats(oof, summary)
    bonus = run_bonus_analysis(prepared, verbose=verbose)
    if verbose:
        print("\nModel comparison tests (advanced vs orbital-phase reference):")
        print(model_stats["tests"][["comparison", "rmse_ref", "rmse_advanced", "dm_stat",
                                     "dm_p_value", "holm_p_value", "rmse_diff_adv_minus_ref",
                                     "rmse_diff_ci_low", "rmse_diff_ci_high"]].round(4).to_string(index=False))
    return {"model_stats": model_stats, "bonus": bonus}


if __name__ == "__main__":
    from .data_prep import run_data_prep
    prep = run_data_prep(verbose=False)
    oof = pd.read_csv(DATA_OUT / "oof_predictions.csv", parse_dates=["timestamp"])
    summary = pd.read_csv(TABLE_OUT / "table_model_summary.csv")
    run_statistics(oof, summary, prep["prepared"])
