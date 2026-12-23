"""Build and execute the narrative analysis notebook.

The notebook is generated programmatically so that its text stays aligned with
the report and slide deck.  It reads the artefacts written by ``run_all.py``
(tables, figures, prepared data) instead of retraining the models, so a full
execution takes only a few seconds while still being a genuine, reproducible
end-to-end walkthrough.

Usage::

    python -m src.build_notebook
    python run_all.py --notebook
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from .config import NOTEBOOK_OUT, PROJECT_ROOT

NOTEBOOK_PATH = NOTEBOOK_OUT / "SpaceWeather_Task2_Analysis.ipynb"


def _md(text: str):
    return new_markdown_cell(text.strip("\n"))


def _code(text: str):
    return new_code_cell(text.strip("\n"))


# ---------------------------------------------------------------------------
# Notebook cells
# ---------------------------------------------------------------------------
def _cells() -> list:
    cells: list = []

    # ------------------------------------------------------------------ title
    cells.append(_md(r"""
# Space Weather & Satellite Solar Array Telemetry Analytics
### Task 2 — Executable analysis notebook

**Question.** Can the 15-minute-ahead total solar power of a satellite be forecast causally from orbital geometry, recent telemetry and space-weather drivers — and did the May 2024 geomagnetic storm affect the solar arrays?

This notebook is the narrative companion to the PDF report and the slide deck. It **executes in seconds** because it reads the artefacts produced by the pipeline (`python run_all.py`) rather than retraining the models. Every table and figure below is loaded from `outputs/tables/` and `outputs/figures/`, so the notebook, report and slides cannot drift apart.

**How to run**

1. `python run_all.py --no-docs` — data preparation, feature engineering, modelling, statistics and figures (~3 minutes).
2. `python run_all.py --notebook` — the same plus the PDF report, the PPTX deck and this executed notebook.
3. Or open this notebook and *Run All* after step 1.

**Contents**

1. Problem definition and research questions
2. Data understanding, cleaning and causal integration
3. Feature engineering and relevance
4. Validation design, models and main results
5. Statistical validation
6. Error diagnostics
7. Bonus: space-weather sensitivity
8. Technical decision log
9. Conclusions and recommendations
10. Reproducibility
"""))

    cells.append(_code(r"""
from pathlib import Path
import json

import pandas as pd
from IPython.display import Image, Markdown, display

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 190)
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

ROOT = Path.cwd()
if not (ROOT / "outputs" / "tables").exists():
    ROOT = ROOT.parent
TABLE = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
DATA = ROOT / "outputs" / "data"


def load_json(name: str):
    return json.loads((TABLE / name).read_text(encoding="utf-8"))


def table(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(TABLE / f"{name}.csv", **kwargs)


def show_fig(name: str, width: int = 960):
    display(Image(filename=str(FIG / name), width=width))


print("Project root :", ROOT)
print("Figures      :", len(list(FIG.glob("*.png"))), "PNG files")
print("Result tables:", len(list(TABLE.glob("*.csv"))), "CSV files")
"""))

    # ---------------------------------------------------------- section 1
    cells.append(_md(r"""
## 1. Problem definition and research questions

**Forecast target.** `total_solar_power_w` at target time **t**, issued from origin **t − 15 min**. Predictors may only use measurements available at or before the origin; the only target-time information allowed is the deterministic orbital clock (phase, harmonics, sun-clock flags and time of day).

**Leakage rule.** `Panel_Power_W = Voltage × Current` and `Total = Panel 1 + Panel 2` hold to within 5×10⁻⁹ W. Contemporaneous panel voltages, currents and panel powers are therefore excluded from the predictors and used only for consistency checks and the bonus physics.

**Data.** 1-minute satellite telemetry and a 5-minute space-weather workbook (GOES proton/electron flux, solar-wind plasma, SYM-H / AE / ASY-H indices, IMF B in GSE), 1–27 May 2024 UTC. The 10–13 May geomagnetic storm (SYM-H minimum −497 nT) is kept entirely inside the first out-of-sample test block.

| RQ | Question |
|----|----------|
| RQ1 | Are the two sources internally consistent, alignable in UTC and adequate for causal forecasting? |
| RQ2 | How much predictive information comes from the orbital clock vs recent telemetry vs space weather? |
| RQ3 | Do advanced non-linear models beat a transparent orbital-phase reference, statistically and practically? |
| RQ4 | Where do models fail, and how does accuracy vary across sunlight, eclipse, transition boundaries, storm and quiet conditions? |
| RQ5 | Bonus: is there evidence that space weather, storm conditions or delayed solar-wind drivers are associated with array power or panel-specific responses? |
"""))

    # ---------------------------------------------------------- section 2
    cells.append(_md(r"""
## 2. Data understanding, cleaning and causal integration

Two sources are integrated on a common UTC clock:

* **Satellite telemetry** — 38,876 rows × 12 columns at a strict 1-minute cadence (1 May 00:00 → 27 May 23:55 UTC). The panel identities hold to numerical precision, so the data are internally consistent.
* **Space-weather workbook** — 8,641 rows × 25 columns at a 5-minute cadence. 868 trailing rows have no timestamp, sentinel codes mark invalid readings, two electron channels are 100 % invalid, and three 5-minute stamps are missing on 1 May.

The audit below is the authoritative summary; the exact numbers come from `outputs/tables/data_prep_info.json`.
"""))

    cells.append(_code(r"""
info = load_json("data_prep_info.json")
sat, wx = info["satellite"], info["weather"]

sat_view = pd.Series({
    "raw shape": " × ".join(f"{v:,}" for v in sat["raw_shape"]),
    "time span (UTC)": f"{sat['start'][:16].replace('T', ' ')} → {sat['end'][:16].replace('T', ' ')}",
    "rows / missing cells / duplicate rows": f"{sat['n_rows']:,} / {sat['missing_raw']} / {sat['duplicate_rows_raw']}",
    "cadence": "1 min for every step; 4 tail minutes absent vs a full 27-day month",
    "sunlit / eclipse rows": f"{sat['n_sunlit']:,} / {sat['n_eclipse']:,}",
    "sunlit power range (W)": f"{sat['sunlit_power_min_w']:.3f} – {sat['sunlit_power_max_w']:.3f}",
    "orbit period mean [min–max] (min)": f"{sat['orbit_period_mean_min']:.3f} [{sat['orbit_period_min_max'][0]}–{sat['orbit_period_min_max'][1]}]",
    "sunlit runs": f"{sat['n_sun_runs']}",
    "clock-rule agreement": f"{sat['clock_rule_accuracy'] * 100:.2f}% ({sat['clock_rule_mismatches']} mismatches)",
    "max |P − V·I| or |Total − P1 − P2| (W)": f"{max(v for k, v in sat['consistency'].items() if 'power' in k or 'total' in k):.2e}",
})
display(sat_view.to_frame("Satellite telemetry"))

wx_view = pd.Series({
    "raw shape": " × ".join(f"{v:,}" for v in wx["raw_shape"]),
    "timestamped / untimed rows": f"{wx['n_timestamped_rows']:,} / {wx['n_untimestamped_rows']:,} (untimed rows dropped)",
    "5-min grid": f"{wx['expected_5min_rows']:,} expected; {len(wx['missing_5min_timestamps'])} stamps missing on 1 May",
    "sentinel cells": f"{wx['sentinel_total_cells']:,}",
    "100 %-invalid columns": ", ".join(wx["all_invalid_columns"]) + " (dropped)",
    "final cleaned grid": f"{wx['final_shape'][0]:,} × {wx['final_shape'][1]}",
})
display(wx_view.to_frame("Space-weather sheet"))
"""))

    cells.append(_md(r"""
**Weather cleaning in detail.** Sentinels (−100000, −999.9, −1000, …) are replaced by `NaN`; `E_8` and `E4_0` are 100 % sentinel and dropped. Gaps of at most 15 minutes are interpolated on the 5-minute grid; the 292-sample proton density/temperature gap is left as `NaN` and those channels are not used as predictors. All seven weather variables used for modelling are complete afterwards.

**Causal integration.** Each 1-minute satellite row receives the latest weather timestamp **≤ t** (backward as-of join), followed by a forward fill limited to 30 minutes for the seven model weather predictors. No future weather and no centred interpolation can enter a forecast.
"""))

    cells.append(_code(r"""
prepared = pd.read_csv(DATA / "prepared_integrated.csv", parse_dates=["timestamp"])
print("Prepared integrated panel:", prepared.shape[0], "rows ×", prepared.shape[1], "columns")

cols = ["timestamp", "total_solar_power_w", "panel1_power_w", "panel2_power_w",
        "panel1_voltage_v", "panel2_voltage_v", "is_sunlit", "orbit_phase_min",
        "sw_speed_km_s", "sym_h_nt", "p5"]
display(prepared[cols].head(4))

display(prepared[["total_solar_power_w", "panel1_power_w", "panel2_power_w",
                  "panel1_voltage_v", "panel2_voltage_v", "sw_speed_km_s", "sym_h_nt"]]
        .describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3))

display(table("weather_cleaning")[["variable", "sentinel_count", "valid_after_sentinel_removal",
                                   "missing_after_cleaning", "action"]])
"""))

    cells.append(_md(r"""
**Figure 1** shows the whole month: the 90-minute orbital square wave in total power is uninterrupted while SYM-H plunges to −497 nT and solar-wind speed peaks at 996.5 km/s. **Figure 2** zooms into a three-hour window and makes the exact eclipse state visible.
"""))

    cells.append(_code(r"""
show_fig("fig01_data_overview.png")
show_fig("fig02_orbit_cycle.png", width=900)
"""))

    cells.append(_md(r"""
**Figure 3** summarises weather quality before and after cleaning. **Figure 4** shows the target structure: eclipse is exactly 0 W, sunlit power is a noisy plateau between 3.26 and 5.70 W, the phase response is a sharp square wave, and the two panels vary independently (within-sunlight correlation r = −0.006).
"""))

    cells.append(_code(r"""
show_fig("fig03_quality_cleaning.png")
show_fig("fig04_power_distribution_phase.png", width=900)
"""))

    cells.append(_md(r"""
**Takeaways from Section 2**

* Satellite telemetry needs no imputation; the identities are exact and the 19,433 eclipse rows are a physical state (0 W), not missing data.
* The clock rule (phase 1–45 = sunlit) matches 99.33 % of minutes; the 259 mismatches sit at the eclipse boundaries because of ±1-minute timing jitter.
* Weather cleaning is substantive but leaves the seven model predictors complete after the causal as-of join. The prepared panel has 38,876 × 42 columns; after the 15-minute horizon and 90-minute warm-up the model frame has 38,771 rows and 57 predictors.
"""))

    # ---------------------------------------------------------- section 3
    cells.append(_md(r"""
## 3. Feature engineering and relevance

Fifty-seven causal predictors are organised in three families:

* **Orbital clock (9)** — `phase90`, sin/cos(phase), sin/cos(2×phase), `sun_clock`, `phase_boundary`, time-of-day sin/cos. Deterministic functions of the target timestamp **t**, known in advance.
* **Telemetry history (20)** — power lags 0–89 min (9), rolling mean/std over 5–90 min (8), origin sunlit flag and sun age (3). All are shifted so the newest sample is at the origin **t − 15 min**; the oldest input is t − 104 min.
* **Space weather (28)** — solar-wind speed, density, log1p(P5), SYM-H, AE, Bz(GSE) and ASY-H × {lag 0, lag 15, lag 60, 60-min mean} at the origin.

The **causality contract** is simple: every measurement-based feature ends at the origin, while only the orbital clock is evaluated at the target time. StandardScaler is fitted inside each Ridge fold; tree models are scale-invariant.
"""))

    cells.append(_code(r"""
groups = load_json("feature_groups.json")
group_table = pd.DataFrame({
    "family": ["Orbital clock", "Telemetry history", "Space weather"],
    "n_features": [len(groups["orbital"]), len(groups["history"]), len(groups["weather"])],
    "examples": [", ".join(groups["orbital"][:4]) + ", …",
                 ", ".join(groups["history"][:4]) + ", …",
                 ", ".join(groups["weather"][:4]) + ", …"],
})
display(group_table)

meta = load_json("run_metadata.json")
print("Prepared panel shape :", tuple(meta["prepared_shape"]))
print("Model frame shape    :", tuple(meta["model_frame_shape"]), "→ 57 predictors")

display(table("feature_complexity")[["stage", "time_complexity", "space_complexity", "notes"]])
"""))

    cells.append(_md(r"""
**Figure 5** shows the correlation structure among weather drivers and power; **Figure 6** reports the model-based relevance: permutation importance (top-15 features and grouped importance) plus the ablation study. Grouped permutation shuffles one whole feature family with a single shared row permutation, preserving within-group dependence.
"""))

    cells.append(_code(r"""
show_fig("fig05_correlation_heatmap.png", width=820)
show_fig("fig06_feature_importance.png")
"""))

    cells.append(_code(r"""
gi = table("feature_group_importance")
display(gi.rename(columns={"importance_mean": "mean MSE increase (W²)",
                           "importance_std": "SD across repeats"}))

ablation = table("table_ablation")
view = ablation[["model_label", "feature_set", "n_features", "cv_rmse_mean", "cv_rmse_std",
                 "final_fold_rmse", "mean_fit_time_s"]].sort_values("cv_rmse_mean")
view.columns = ["model", "feature set", "features", "CV RMSE mean", "CV RMSE SD",
                "final-fold RMSE", "fit time (s)"]
display(view.round(4))
"""))

    cells.append(_md(r"""
**Takeaways from Section 3**

* The orbital clock dominates: grouped permutation importance is **+9.70 W²** for the orbital clock versus **+0.011 W²** for telemetry history and **−0.004 W²** for space weather.
* Adding either non-orbital family to HistGradientBoosting makes CV RMSE worse (0.357 W orbital-only vs 0.393 W for orbital + history, orbital + weather or all 57 features). The weather and history features are redundant with the phase signal at this horizon.
* The 9 orbital features are cheap (2.21 million feature cells in total) and fully deterministic at target time.
"""))

    # ---------------------------------------------------------- section 4
    cells.append(_md(r"""
## 4. Validation design, models and main results

**Expanding-window blocked cross-validation** (Figure 17) respects time order:

| Fold | Train on data before | Test block |
|------|----------------------|------------|
| 1 | 10 May | 10–14 May (contains the storm, out-of-sample) |
| 2 | 14 May | 14–18 May |
| 3 | 18 May | 18–22 May |
| 4 | 22 May | 22–25 May |
| 5 | 25 May | 25–28 May (final block, 25–27 May data) |

Each training set is cut at `test_start − 15 min` (an embargo equal to the forecast horizon). Random K-fold would leak neighbouring minutes; the storm block is never seen in training during fold 1. Hyperparameters were fixed *a priori*; the final block is reported as a holdout but is not used for tuning.

**Models**

* **Persistence** — power at t − 15 min (naive diagnostic).
* **Orbital-phase reference** — training mean of power per phase bin (90 bins); transparent, 90 parameters.
* **Ridge** — L2 linear model on all 57 features, scaled inside each fold.
* **Random Forest** — 300 trees, depth ≤ 14, all 57 features.
* **HistGradientBoosting** — 300 iterations, 31 leaves, all 57 features.
* **HistGradientBoosting (orbital only)** — same configuration, 9 orbital features; tests whether smoothing the phase response helps.
"""))

    cells.append(_code(r"""
show_fig("fig17_validation_design.png")

summary = table("table_model_summary")
view = summary[["model_label", "model_group", "n_features", "cv_rmse_mean", "cv_rmse_std",
                "cv_mae_mean", "cv_r2_mean", "final_fold_rmse", "final_fold_mae",
                "final_fold_r2", "final_fold_bias", "mean_fit_time_s"]]
view.columns = ["model", "group", "features", "CV RMSE", "CV SD", "CV MAE", "CV R²",
                "final RMSE", "final MAE", "final R²", "final bias", "fit time (s)"]
display(view.round(4))
"""))

    cells.append(_md(r"""
**Figure 8** compares the CV RMSE distributions (bars = mean ± 1 SD, dots = individual folds) and fold-by-fold stability. **Figure 16** shows the ablation. **Figure 7** explains *why* the orbital-only model wins: it smooths the noisy 90-bin phase means and sharpens the phase-45 eclipse edge.
"""))

    cells.append(_code(r"""
show_fig("fig08_model_comparison.png")
show_fig("fig16_ablation.png", width=860)

cv = table("table_model_cv")
fold_rmse = cv.pivot_table(index="model_label", columns="fold", values="RMSE").round(4)
fold_rmse["mean"] = fold_rmse.mean(axis=1).round(4)
fold_rmse["SD"] = cv.pivot_table(index="model_label", columns="fold", values="RMSE").std(axis=1).round(4)
fold_rmse.index.name = "CV RMSE by fold"
display(fold_rmse)
"""))

    cells.append(_code(r"""
show_fig("fig07_phase_response.png", width=900)
"""))

    cells.append(_md(r"""
**Takeaways from Section 4**

* The reference is strong: 90-bin orbital-phase lookup reaches CV RMSE **0.375 W** (R² 0.972), while persistence fails at **2.58 W** because it cannot anticipate sunrise or sunset.
* **HistGradientBoosting (orbital only) is best** at **0.357 W** (SD 0.027, final fold 0.358 W) — a **−0.015 W** improvement over the reference, better in 4 of 5 folds.
* The improvement is modest and less stable: HGB orbital loses in fold 1 (the storm block) and its fold SD is 0.027 W vs 0.004 W for the reference. Every full-feature model is worse than the reference (Random Forest 0.385 W, HGB all 0.393 W, Ridge 0.398 W).
* The gain comes from regularising the phase response, not from telemetry history or space weather.
"""))

    # ---------------------------------------------------------- section 5
    cells.append(_md(r"""
## 5. Statistical validation

Forecast errors are serially correlated, so paired comparisons use:

* **Diebold–Mariano** test on squared-error loss with Newey–West HAC standard errors (lag 30).
* **Moving-block bootstrap** with 90-minute blocks (= one orbit), 1,000 replicates, for the RMSE difference and its 95 % confidence interval.
* **Holm–Bonferroni** correction across the four comparisons against the reference (HGB orbital, Ridge, Random Forest, HGB all).
* **Fold-level sign and range** as a robustness check that does not assume a single stationary loss difference.
"""))

    cells.append(_code(r"""
tests = table("table_model_stat_tests")
view = tests[["advanced", "rmse_ref", "rmse_advanced", "rmse_diff_adv_minus_ref",
              "rmse_diff_ci_low", "rmse_diff_ci_high", "dm_stat", "dm_p_value",
              "holm_p_value", "prob_advanced_better_bootstrap", "direction"]].copy()
view.columns = ["advanced", "ref RMSE", "advanced RMSE", "ΔRMSE", "CI low", "CI high",
                "DM stat", "DM p", "Holm p", "P(advanced better)", "direction"]
display(view.round(5))

fd = table("table_model_fold_differences")
fd.columns = ["advanced", "reference", "mean fold ΔRMSE", "SD of fold ΔRMSE",
              "folds better", "n folds", "min fold ΔRMSE", "max fold ΔRMSE"]
display(fd.round(4))
"""))

    cells.append(_code(r"""
show_fig("fig11_stat_tests.png", width=860)
"""))

    cells.append(_md(r"""
**Takeaways from Section 5**

* HGB orbital is **significantly better** than the reference: ΔRMSE = −0.0150 W, 95 % block-bootstrap CI [−0.0216, −0.0078], DM = +4.34 (raw p = 1.5×10⁻⁵, Holm p = 2.9×10⁻⁵), better in 100 % of bootstrap replicates.
* All full-feature models are **significantly worse**: Ridge +0.0234 W, HGB all +0.0179 W, Random Forest +0.0095 W (Holm p ≤ 0.001 for all).
* Practical significance is small: 0.015 W is ~0.34 % of the 4.43 W sunlit plateau. Fold-level evidence is mixed in the storm fold (fold 1), where HGB orbital is worse than the reference. The tests are conditional on one 27-day record and fixed model specifications.
"""))

    # ---------------------------------------------------------- section 6
    cells.append(_md(r"""
## 6. Error diagnostics

Aggregate R² flatters every model because half of the rows are exactly zero. Errors must be read **by operating condition** (Figure 10) and on the **final holdout** (Figure 9).
"""))

    cells.append(_code(r"""
cond = table("table_model_conditions")
order = ["orbital_phase_reference", "hgb_orbital", "rf_all", "hgb_all", "ridge_all"]
pivot = cond.pivot_table(index="condition", columns="model", values="RMSE").reindex(columns=order)
pivot.columns = ["phase reference", "HGB orbital", "RF all", "HGB all", "Ridge all"]
display(pivot.round(3))
"""))

    cells.append(_code(r"""
show_fig("fig10_error_by_condition.png")
show_fig("fig09_predictions_diagnostics.png", width=900)
"""))

    cells.append(_md(r"""
**Takeaways from Section 6**

* **Sunlit interior** errors are ~0.32 W for every model — essentially irreducible plateau noise. **Boundary phases** (phase 0 / 45) carry ~1.9–2.2 W RMSE: a one-minute sunrise/sunset timing error at a 4.4 W step dominates the aggregate score.
* **Storm vs quiet** shows no consistent degradation: HGB orbital 0.480 W in the storm vs 0.409 W quiet, while Random Forest is slightly better in the storm (0.417 vs 0.453 W).
* On the final holdout (25–27 May) HGB orbital achieves RMSE 0.358 W, MAE 0.163 W, R² 0.974 and bias +0.002 W. Residuals pile up at the two physical states and the ACF shows a single spike at the ~45-minute half-orbit lag — edge-timing jitter, not a slow trend or weather memory.
* The operational lever is a finer sun sensor or onboard ephemeris, not more weather features.
"""))

    # ---------------------------------------------------------- section 7
    cells.append(_md(r"""
## 7. Bonus: space-weather sensitivity

**Main comparison.** Sunlit total power during the major storm window **10 May 18:00 → 13 May 12:00 UTC** (n = 1,984 minutes) versus quiet conditions **SYM-H > −20 nT and solar-wind speed < 500 km/s** (n = 7,166). The comparison is tested with Welch's t, Mann–Whitney, Cohen's d, Cliff's delta and a **TOST equivalence test** at ±1 % of the sunlit mean (±0.044 W). The family of eight variables is BH-FDR corrected.

**Additional triangulation.**

* Continuous Spearman/Pearson correlations across 14 weather variables and both panels (sunlit only).
* **518 lagged tests**: 14 variables × 37 causal lags (0–180 min in 5-minute steps) against the sunlit power residual, BH-FDR corrected.
* Condition-bin ANOVA / Kruskal–Wallis for SYM-H, solar-wind speed and P5 bins.
* Panel-specific storm interactions (OLS with HC3 errors), P2/P1 ratio stability and a log-variance decomposition of V, I and P.
* Sensitivity with a broader disturbed definition: **SYM-H ≤ −50 nT**.
"""))

    cells.append(_code(r"""
bonus = load_json("bonus_summary.json")
print("Storm window   :", json.dumps(bonus["storm_window"], indent=2))
print("Quiet baseline :", json.dumps(bonus["quiet_window"], indent=2))

bc = table("table_bonus_conditions")
view = bc[["label", "unit", "n_storm", "n_quiet", "mean_storm", "mean_quiet",
           "diff_storm_minus_quiet", "ci95_low", "ci95_high", "welch_p",
           "mannwhitney_p", "cohen_d", "tost_p_value", "equivalent_within_1pct",
           "bh_q_value"]].copy()
view.columns = ["variable", "unit", "n storm", "n quiet", "storm mean", "quiet mean",
                "diff", "CI low", "CI high", "Welch p", "MW p", "Cohen d",
                "TOST p", "equivalent ±1%", "BH q"]
display(view.round(4))
"""))

    cells.append(_code(r"""
show_fig("fig12_bonus_storm.png")
"""))

    cells.append(_md(r"""
**Result.** The main comparison finds **no difference**: storm minus quiet sunlit power = **+0.0026 W** (95 % CI −0.0129 to +0.0182; Welch p = 0.739, Mann–Whitney p = 0.824, BH q = 0.857, Cohen d = +0.008). TOST rejects non-equivalence at the ±1 % margin (p = 8.5×10⁻⁸), which is evidence of *no effect*, not merely a failure to reject. The broader SYM-H ≤ −50 nT sensitivity gives +0.0061 W (p = 0.285).

One small raw effect appears for Panel 1 voltage (+5 mV, raw p = 0.041), but it does not survive FDR (q = 0.330) and is negligible on an 8 V regulated bus.
"""))

    cells.append(_code(r"""
display(table("table_bonus_condition_anova").round(4))
display(table("table_bonus_condition_bins").round(3))

corr = table("table_bonus_correlations")
top = corr.reindex(corr["spearman_rho_total"].abs().sort_values(ascending=False).index).head(8)
view = top[["variable", "n", "pearson_r_total", "pearson_p_total", "spearman_rho_total",
            "spearman_p_total", "bh_q_spearman_total"]].copy()
view.columns = ["variable", "n", "Pearson r", "Pearson p", "Spearman ρ", "Spearman p", "BH q"]
display(view.round(4))
print(f"Max |Spearman ρ| over 14 variables: {bonus['max_abs_correlation']:.4f} | min BH q: {bonus['min_correlation_bh_q']:.3f}")

show_fig("fig13_bonus_condition_bins.png")
"""))

    cells.append(_md(r"""
**Condition bins and continuous drivers** are flat (Figure 13): all ANOVA p ≥ 0.50 and η² ≤ 0.0001, and every bin mean lies within ±0.02 W of 4.43 W. The largest Spearman correlation across 14 weather variables is |ρ| = 0.0077 (solar-wind speed, p = 0.281; BH q = 0.876). Daily-scale correlations (27 days) are noisy and consistent with the same null.

**Lagged relationships.** Because delayed magnetospheric effects are physically plausible, 14 weather variables are scanned over 37 causal lags (0–180 min) against the sunlit power residual — 518 tests in total (Figure 14).
"""))

    cells.append(_code(r"""
lag = table("table_bonus_lag_summary")
view = lag.sort_values("max_abs_rho", ascending=False).head(10).copy()
view.columns = ["variable", "max |ρ|", "lag at max (min)", "ρ at max", "raw p at max",
                "min BH q over lags", "n lag tests", "any q < 0.05"]
display(view.round(4))
print(f"Max |lagged ρ| = {bonus['max_abs_lag_correlation']:.4f} | min BH q = {bonus['min_lag_bh_q']:.3f} across 14 × 37 = 518 tests")

show_fig("fig14_bonus_lag_heatmap.png")
"""))

    cells.append(_md(r"""
**Lagged result.** The largest lagged correlation is **|ρ| = 0.0139** (solar-wind density at a 115-minute lag, raw p = 0.052); the minimum BH q-value is **0.950**, so no variable–lag pair survives multiple-testing correction. The heatmap is uniformly pale (colour scale clipped at ±0.02). This rules out short-term (0–3 h) power effects attributable to the storm in this record; it does not address radiation-induced degradation over months or years.

**Panel physics.** Figure 15 examines whether the storm acted differently on the two panels, and how voltage and current contribute to power.
"""))

    cells.append(_code(r"""
display(table("table_bonus_panel_correlations").round(4))
display(table("table_bonus_panel_interactions").round(4))
display(table("table_bonus_variance_decomposition").round(3))
display(table("table_bonus_storm_definition_sensitivity").head(8).round(4))

show_fig("fig15_bonus_panel_consistency.png")
"""))

    cells.append(_md(r"""
**Panel result.** The two panels are independent within sunlight (r = −0.006, p = 0.390) with a stable P2/P1 ratio of 0.851 (0.850 during the storm; storm − quiet = −0.0016, p = 0.610). Panel-specific storm interactions are not significant: HC3 p = 0.575 (power), 0.463 (voltage), 0.657 (current). In the log-variance decomposition, **~98.5 % of sunlit power variance is current-driven** while voltage is regulated near 8 V (P1 8.001 V, P2 8.100 V) and contributes ~1.5 %.

**Bonus conclusion.** There is no statistically or practically meaningful space-weather effect on solar-array power in this May 2024 record. All effect sizes are small (|d| < 0.06), the main comparison is equivalent within ±1 %, no lagged driver survives FDR correction, and the storm did not alter panel balance or bus regulation. This is a well-supported negative result for this dataset and time window, not a failure to look.
"""))

    # ---------------------------------------------------------- section 8
    cells.append(_md(r"""
## 8. Technical decision log

The full 17-row log (decision, alternatives considered, reason, limitation) is in `docs/decision_log.md` and Section 8 of the report. Condensed version:

| ID | Decision | Choice made | Why it matters / limitation |
|----|----------|-------------|-----------------------------|
| D1 | Forecast target and horizon | `total_solar_power_w` at t from origin t − 15 min | Operationally useful, non-trivial for a 90-min orbit; longer horizons need separate validation. |
| D2 | Exclude contemporaneous panel V/I/P | No panel voltage, current or power at target time | P = V×I exactly and Total = P1 + P2; using them is target leakage, not forecasting. |
| D3 | Drop raw scaled channels | Drop `v_in_*`, `c_in_*` from modelling; retain for audit | Exact duplicates scaled by 1/1000; no information, but misleading importance. |
| D4 | Keep eclipse rows | Retain 19,433 zero-power rows; add `is_sunlit` | Eclipse is a physical state; removing it would bias the forecast and hide the main error regime. |
| D5 | Clock rule as feature, not label | `sun_clock` = phase in [1, 45]; observed `is_sunlit` is the label | 99.33 % agreement but 259 boundary mismatches; boundary rows are the main error regime. |
| D6 | Drop 868 untimed weather rows | Exclude rows without a timestamp | No reliable time key; inventing one could misalign storm drivers by hours. |
| D7 | Sentinel and gap handling | Sentinels → NaN; drop `E_8`/`E4_0`; interpolate gaps ≤ 15 min; long gaps stay NaN | Preserves physical ranges; does not invent data across the 292-sample proton gap. |
| D8 | Causal integration | Backward as-of join + ≤ 30-min forward fill for model predictors | Only past weather may influence a forecast; nearest-time merging would leak future weather. |
| D9 | Feature families and lags | 9 orbital + 20 history + 28 weather; all lags end at origin t − 15 | Covers plausible sources while making the causal boundary explicit; 57 features are redundant. |
| D10 | Scaling | StandardScaler inside each Ridge fold; trees unscaled | Fold-local scaling prevents leakage; trees are scale-invariant. |
| D11 | Reference solution | 90-bin orbital-phase training mean; persistence diagnostic | Transparent, 90 parameters, R² 0.972 — a meaningful baseline, not a straw man. |
| D12 | Advanced models | Ridge, Random Forest, HistGradientBoosting; reduced orbital-only variants | Fast tabular non-linear learners; sequence/probabilistic models are disproportionate for 27 days. |
| D13 | Validation design | Expanding-window blocked CV (5 folds), 15-min embargo, final block holdout | Respects time order, storm out-of-sample in fold 1; folds share training data and are not independent. |
| D14 | Model selection criterion | CV mean RMSE + parsimony + statistical tests + fold robustness | HGB orbital is best on CV and significant, but the reference is more stable and wins the storm fold. |
| D15 | Statistical comparison | DM/HAC (lag 30) + 90-min block bootstrap (1,000 reps) + Holm | Handles serial dependence and family-wise error; conditional on one month and one satellite. |
| D16 | Bonus design | Storm vs quiet, TOST ±1 %, continuous correlations, 518 lag tests with BH-FDR, panel interactions, SYM-H ≤ −50 sensitivity | Triangulates the question and separates "no evidence" from "evidence of no effect". |
| D17 | Visual and report generation | All tables, figures, report, slides and notebook generated from pipeline outputs | Guarantees consistency and reproducibility; every number traces to a CSV/JSON/PNG artefact. |
"""))

    # ---------------------------------------------------------- section 9
    cells.append(_md(r"""
## 9. Conclusions and recommendations

**What we learned**

1. **The orbital clock is the predictive signal.** A 90-bin phase lookup reaches CV RMSE 0.375 W (R² 0.972) versus 2.58 W for persistence; sunlit power is a noisy 4.43 W plateau and eclipse is exactly 0 W.
2. **Orbital-only HistGradientBoosting is best** (0.357 W; −0.015 W vs the reference; Holm p = 2.9×10⁻⁵; better in 4/5 folds), but it is less stable and loses in the storm fold. All full-feature models are significantly worse.
3. **Space weather adds no predictive value at 15 minutes**, and the May 2024 storm shows no material effect on sunlit power (+0.0026 W; TOST equivalent within ±1 %; max |ρ| = 0.0077; no lag among 518 tests survives FDR).
4. **The panels are independent** with a stable ~0.85 power ratio; ~98.5 % of sunlit log-power variance is current-driven while bus voltage is regulated near 8 V.
5. **Eclipse-edge timing (~2 W boundary RMSE)** is the dominant error, not weather.

**What to do next**

* **Deploy orbital-only HGB** with the 90-bin phase lookup as a transparent fallback and sanity check; retrain when orbit, season or array configuration changes.
* **Do not spend telemetry bandwidth on space weather** for short-horizon power forecasting; keep logging it for radiation, charging and long-term degradation studies.
* **Invest in a higher-resolution sun sensor or onboard ephemeris** to resolve the exact sunrise/sunset minute — directly targets the dominant error.
* **Extend the evidence**: more months, satellites and horizons (1–60 min); probabilistic intervals; explicit phase-jitter or state-space modelling.

**Limitations.** 27 days · one satellite · one season · 15-minute horizon · fixed phase clock · tests conditional on the observed record. The bonus null applies to this window and to short-term power; it does not rule out long-term radiation degradation.
"""))

    # ---------------------------------------------------------- section 10
    cells.append(_md(r"""
## 10. Reproducibility

Everything is generated by one command from the raw `AD_Challenge` files:

```bash
python run_all.py --notebook
```

The pipeline runs data preparation → feature engineering → modelling → statistics → figures → PDF report → PPTX presentation → this executed notebook. Seeds are fixed in `src/config.py`; every number in the report, slides and notebook is read from `outputs/tables/*.csv|json` and every chart from `outputs/figures/*.png`.
"""))

    cells.append(_code(r"""
meta = load_json("run_metadata.json")
print(json.dumps(meta, indent=2))

deliverables = pd.DataFrame([
    ("Final report (PDF)", "outputs/SpaceWeather_Task2_Report.pdf", "10 sections, 17 figures, decision log, rubric map"),
    ("Final presentation (PPTX)", "outputs/SpaceWeather_Task2_Presentation.pptx", "24 slides with speaker notes"),
    ("Executed notebook", "notebooks/SpaceWeather_Task2_Analysis.ipynb", "This file, with stored outputs"),
    ("Source pipeline", "run_all.py, src/*.py", "data_prep, features, modeling, statistics_analysis, figures, builders"),
    ("Decision log", "docs/decision_log.md", "17-row markdown log (D1–D17)"),
    ("Result tables", "outputs/tables/*", "CSV/JSON for every number in the report and slides"),
    ("Figures", "outputs/figures/*", "17 PNG figures (fig01–fig17)"),
    ("Prepared data", "outputs/data/*", "Prepared panel, clean weather grid, model features, out-of-fold predictions"),
], columns=["deliverable", "location", "contents"])
display(deliverables)
"""))

    cells.append(_md(r"""
---

*End of notebook. The PDF report is at `outputs/SpaceWeather_Task2_Report.pdf`, the slide deck at `outputs/SpaceWeather_Task2_Presentation.pptx`, and the full decision log at `docs/decision_log.md`.*
"""))

    return cells


# ---------------------------------------------------------------------------
# Build / execute
# ---------------------------------------------------------------------------
def build_notebook() -> nbformat.NotebookNode:
    nb = new_notebook(cells=_cells())
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "title": "Space Weather & Satellite Solar Array Telemetry Analytics — Task 2",
    })
    return nb


def execute_notebook(path: Path | str = NOTEBOOK_PATH, timeout: int = 600) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbformat.validate(nb)
    nbformat.write(nb, str(path))
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute()
    nbformat.write(nb, str(path))
    return path


if __name__ == "__main__":
    out = execute_notebook()
    print(f"Executed notebook written: {out}")
