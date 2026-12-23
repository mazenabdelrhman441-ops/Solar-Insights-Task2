# Space Weather & Satellite Solar Array Telemetry Analytics — Task 2

An end-to-end, fully reproducible data-analysis project built on the `AD_Challenge` data
(1–27 May 2024 UTC): a **leakage-safe 15-minute-ahead forecast of satellite solar-array power**
and a **bonus investigation of whether the May 2024 geomagnetic storm affected the arrays**.

The project delivers a 10-section PDF report, a 24-slide presentation with speaker notes, an
executed Jupyter notebook and a modular, seeded Python pipeline. Every number in the report, slides
and notebook is read from generated CSV/JSON artefacts, and every chart is a generated PNG.

---

## 1. Headline results

| Result | Value |
|--------|-------|
| Reference orbital-phase lookup (90 bins), CV RMSE | **0.375 W** (SD 0.004; R² 0.972) |
| Persistence (power at t − 15 min), CV RMSE | **2.577 W** (R² −0.34) — cannot anticipate eclipse edges |
| Best model: HistGradientBoosting, 9 orbital features, CV RMSE | **0.357 W** (SD 0.027; final fold 0.358 W) |
| Gain vs reference | **−0.0150 W**, 95 % block-bootstrap CI [−0.0216, −0.0078]; DM = +4.34, Holm p = 2.9×10⁻⁵; better in 4/5 folds (loses in the storm fold) |
| Full-feature models (all 57 features) | Random Forest 0.385 W, HGB all 0.393 W, Ridge 0.398 W — all significantly worse than the reference (Holm p ≤ 0.001) |
| Feature relevance (grouped permutation, MSE increase) | orbital clock **+9.70 W²** vs telemetry history **+0.011 W²** vs space weather **−0.004 W²** |
| Bonus: storm minus quiet sunlit power | **+0.0026 W** (95 % CI −0.0129 to +0.0182; Welch p = 0.739; MW p = 0.824; BH q = 0.857; Cohen d = +0.008) |
| Bonus equivalence | TOST at ±1 % (±0.044 W): p = 8.5×10⁻⁸ → equivalent within ±1 % |
| Bonus correlations | max \|Spearman ρ\| = 0.0077 over 14 weather variables (min BH q = 0.876) |
| Bonus lag scan | 518 tests (14 variables × 37 lags, 0–180 min): max \|ρ\| = 0.0139, min BH q = 0.950 |
| Bonus panel physics | panels independent in sunlight (r = −0.006, p = 0.390); P2/P1 ratio 0.851; ~98.5 % of sunlit log-power variance is current-driven; no storm interaction (HC3 p = 0.575 / 0.463 / 0.657 for power / voltage / current) |
| Dominant error | eclipse-boundary timing: boundary-phase RMSE ~1.9–2.2 W vs ~0.32 W in the sunlit interior |

**Bottom line.** The orbital clock is the predictive signal. Compact boosting on the 9 orbital
features gives a small but statistically significant improvement over a transparent phase lookup
and is the recommended model, with the lookup as a stable fallback. Space weather adds no predictive
value at a 15-minute horizon, and the May 2024 storm shows no material effect on array power — a
well-supported negative result for this record.

---

## 2. Deliverables

| Deliverable | Path | Contents |
|-------------|------|----------|
| Final report (PDF, 26 pages) | `outputs/SpaceWeather_Task2_Report.pdf` | Executive summary, 10 sections, 17 figures, 17-row decision log, rubric coverage map |
| Final presentation (PPTX, 24 slides) | `outputs/SpaceWeather_Task2_Presentation.pptx` | Problem definition, methodology, visual evidence, decision log, conclusions, speaker notes |
| Presentation PDF (convenience copy) | `outputs/SpaceWeather_Task2_Presentation.pdf` | Exported from the PPTX via WPS Office for quick viewing |
| Executed notebook | `notebooks/SpaceWeather_Task2_Analysis.ipynb` | Narrative walkthrough that runs in seconds on the generated artefacts; stored outputs |
| Source pipeline | `run_all.py`, `src/*.py` | Modular, seeded, documented pipeline (see Section 4) |
| Technical decision log | `docs/decision_log.md` | Markdown version of D1–D17 with alternatives, reasons and limitations |
| Result tables | `outputs/tables/*.csv`, `*.json` | Every number used in the report, slides and notebook |
| Figures | `outputs/figures/fig01–fig17*.png` | 17 publication-quality PNGs |
| Prepared data | `outputs/data/*` | Prepared integrated panel, clean weather grid, model features, out-of-fold predictions |

---

## 3. Quick start

**Raw data location.** The raw files are read from the sibling `AD_Challenge` folder:

```
Task 2 spaceweather/
├── AD_Challenge/
│   ├── RAW_Satellite_Power_Panel1_Panel2_May2024.csv
│   └── All_spaceweather_5M.xlsx
└── Task2_SpaceWeather_Project/     ← run everything from here
```

**Commands** (from `Task2_SpaceWeather_Project/`, Python 3.10+):

```bash
python -m pip install -r requirements.txt

python run_all.py --notebook     # full build: analysis + PDF + PPTX + executed notebook (~1 min final run; 2-5 min cold cache)
python run_all.py                # analysis + PDF + PPTX (skip notebook execution)
python run_all.py --no-docs      # analysis artefacts only (~55 s final run)
```

Timings on the reference machine (Python 3.15, Windows 11, pandas 3.1) for the final run: data
preparation 2.2 s, feature engineering 6.7 s, modelling 29.6 s, statistics 9.2 s, figures 6.8 s —
54.5 s for the analysis; the report (2.0 s), deck (0.5 s) and executed notebook (2.0 s) bring the
full `--notebook` build to 59.6 s. Cold-cache or slower machines can take 2–4 minutes for the
analysis; the timings shown in the report, deck and notebook are read from `run_metadata.json`.

`run_all.py` writes `outputs/tables/run_metadata.json` (versions, timings, shapes) immediately after
the analysis stage — before the report, deck and notebook are built — and updates it with the
document timings at the end, so the deliverables always report the timings of the run that
produced them.

---

## 4. Repository layout

```
Task2_SpaceWeather_Project/
├── run_all.py                      # one-command reproducible entry point
├── requirements.txt
├── README.md
├── docs/
│   └── decision_log.md             # D1–D17: decisions, alternatives, reasons, limitations
├── notebooks/
│   └── SpaceWeather_Task2_Analysis.ipynb   # generated + executed by src/build_notebook.py
├── src/
│   ├── config.py                   # paths, folds, storm window, feature groups, palette, seeds
│   ├── data_prep.py                # loading, quality audit, weather cleaning, causal as-of join
│   ├── features.py                 # 57 causal features, orbital clock, permutation importance, ablation
│   ├── modeling.py                 # reference + advanced models, blocked CV, out-of-fold predictions
│   ├── statistics_analysis.py      # DM/HAC, block bootstrap, Holm, bonus tests, correlations, lags
│   ├── figures.py                  # fig01–fig17
│   ├── build_report.py             # ReportLab PDF (10 sections)
│   ├── build_presentation.py       # python-pptx 24-slide deck with speaker notes
│   ├── build_notebook.py           # nbformat + nbclient notebook builder/executor
│   └── __init__.py
└── outputs/
    ├── SpaceWeather_Task2_Report.pdf
    ├── SpaceWeather_Task2_Presentation.pptx
    ├── SpaceWeather_Task2_Presentation.pdf   # optional convenience export
    ├── data/        prepared_integrated.csv, weather_clean_5min.csv, satellite_prepared.csv,
    │                model_features.csv.gz, oof_predictions.csv
    ├── figures/     fig01 … fig17 (PNG)
    └── tables/      CSV/JSON result tables + data_prep_info.json, bonus_summary.json, run_metadata.json
```

---

## 5. Data and preparation

**Sources.** `RAW_Satellite_Power_Panel1_Panel2_May2024.csv` (1-minute telemetry) and
`All_spaceweather_5M.xlsx`, sheet `goess_part_flux_P5M` (5-minute space weather: GOES proton and
electron flux, solar-wind plasma, SYM-H/SYM-D/AE/AL/AU/ASY-H/ASY-D, IMF B in GSE).

**Satellite audit.** 38,876 rows × 12 columns, 1 May 00:00 → 27 May 23:55 UTC, strict 1-minute
steps, 0 missing cells, 0 duplicate rows or timestamps, 0 negative values. `v_in/1000 = voltage`
and `c_in/1000 = current` to 5×10⁻¹⁰; `Panel_Power_W = V × I` and `Total = P1 + P2` hold to within
5×10⁻⁹ W. 19,443 sunlit rows (3.259–5.700 W) and 19,433 eclipse rows at exactly 0 W; 432 sunlit
runs; orbit period 89.998 min (median 90, range 89–91). The clock rule (phase 1–45 = sunlit)
agrees with 99.33 % of minutes (259 mismatches at phase 0/45). Night-time panel voltage sits at
0.028–0.069 V sensor bias, not generation. Only the final 4 minutes of a full 27-day month are
absent.

**Weather cleaning.** 8,641 raw rows × 25 columns. 868 untimed trailing rows are dropped (no
reliable time key); 7,773 timestamped rows are reindexed onto the 5-minute grid (7,776 expected;
stamps 08:30, 08:35 and 09:00 on 1 May are missing). Sentinel codes are replaced by `NaN` (16,156
cells); `E_8` and `E4_0` are 100 % sentinel and dropped; gaps ≤ 15 min are interpolated; the
292-sample proton density/temperature gap is left `NaN` and those channels are not model
predictors. The cleaned grid is 7,776 × 22.

**Causal integration.** A backward as-of join gives every 1-minute satellite row the latest weather
timestamp ≤ t; a forward fill of at most 30 minutes completes the seven model weather predictors.
No future weather and no centred interpolation are used. Result: `prepared_integrated.csv`
(38,876 × 42) and `model_features.csv.gz` (38,771 × 76; 57 predictors after the 15-minute horizon
and 90-minute warm-up).

---

## 6. Method summary

### 6.1 Forecast task and leakage rule

Predict `total_solar_power_w` at target time **t** from origin **t − 15 min**. Measurements stop at
the origin; only the deterministic orbital clock at **t** may be contemporaneous with the target.
Contemporaneous panel voltages, currents and powers are excluded because `P = V × I` is an exact
algebraic identity — using them would be target leakage, not forecasting.

### 6.2 Features (57)

| Family | Count | Content |
|--------|-------|---------|
| Orbital clock | 9 | `phase90`, sin/cos(phase), sin/cos(2×phase), `sun_clock`, `phase_boundary`, time-of-day sin/cos — deterministic at **t** |
| Telemetry history | 20 | power lags 0–89 min (9), rolling mean/std over 5–90 min (8), origin sunlit flag and sun age (3) — newest sample at origin t − 15, oldest t − 104 |
| Space weather | 28 | solar-wind speed, density, log1p(P5), SYM-H, AE, Bz(GSE), ASY-H × {lag 0, lag 15, lag 60, 60-min mean} at origin |

### 6.3 Models

| Model | Features | Configuration |
|-------|----------|---------------|
| Persistence | 1 | power at t − 15 min (naive diagnostic) |
| Orbital-phase reference | 90 bins | training mean per phase bin (90 parameters) |
| Ridge | 57 | L2 regularised, `StandardScaler` fitted inside each fold |
| Random Forest | 57 | 300 trees, depth ≤ 14 |
| HistGradientBoosting | 57 | 300 iterations, 31 leaves |
| HistGradientBoosting (orbital only) | 9 | same configuration, orbital features only |

Hyperparameters were fixed *a priori* to avoid optimistic selection bias. Rejected alternatives
(LSTM/1D-CNN, SARIMA/Prophet, Gaussian process, k-NN on phase, XGBoost/LightGBM) are recorded in
the decision log with reasons.

### 6.4 Validation

Expanding-window blocked cross-validation with a 15-minute embargo at each boundary:

| Fold | Train on data before | Test block |
|------|----------------------|------------|
| 1 | 10 May | 10–14 May (contains the storm, out-of-sample) |
| 2 | 14 May | 14–18 May |
| 3 | 18 May | 18–22 May |
| 4 | 22 May | 22–25 May |
| 5 | 25 May | 25–28 May (final block, 25–27 May data) |

All models share the same folds, feature frame and target rows, so paired comparisons are
meaningful. The storm block is never seen in training during fold 1. The final block is reported as
a holdout but was not used for tuning.

### 6.5 Statistical validation

* **Diebold–Mariano** test on squared-error loss with Newey–West HAC standard errors (lag 30).
* **Moving-block bootstrap** with 90-minute blocks (one orbit), 1,000 replicates, for the RMSE
  difference and its 95 % confidence interval.
* **Holm–Bonferroni** correction across the four comparisons against the reference.
* **Fold-level sign and range** as a robustness check (HGB orbital better in 4/5 folds; worse in
  the storm fold by +0.0147 W; fold-difference mean −0.0181 W, SD 0.0283 W).

### 6.6 Bonus: space-weather sensitivity

* **Main comparison:** major storm window **10 May 18:00 → 13 May 12:00 UTC** (n = 1,984 sunlit
  minutes) vs quiet conditions **SYM-H > −20 nT and solar-wind speed < 500 km/s** (n = 7,166),
  sunlit rows only. Welch t, Mann–Whitney, Cohen's d, Cliff's delta, **TOST equivalence at ±1 %**
  (±0.044 W), BH-FDR across eight variables. Sensitivity with the broader disturbed definition
  **SYM-H ≤ −50 nT** (n = 5,318): +0.0061 W, p = 0.285.
* **Continuous drivers:** Spearman and Pearson correlations of 14 weather variables with sunlit
  power and with each panel.
* **Lagged scan:** 14 variables × 37 causal lags (0–180 min, 5-minute steps) against the sunlit
  power residual, BH-FDR corrected (518 tests).
* **Condition bins:** ANOVA and Kruskal–Wallis across SYM-H, solar-wind speed and P5 bins.
* **Panel physics:** P2/P1 ratio stability, within-sunlight panel correlation, OLS storm × panel
  interactions with HC3 errors, and a log-variance decomposition of V, I and P.

The result is a well-supported null for this record: the main comparison is equivalent to zero
within ±1 %, all effect sizes are small (|d| < 0.06), the maximum lagged correlation is 0.0139 and
the minimum BH q-value across the lag scan is 0.950.

---

## 7. Outputs guide

### Figures (`outputs/figures/`)

| File | Content |
|------|---------|
| `fig01_data_overview.png` | May 2024 overview: total power, SYM-H, solar-wind speed, storm window |
| `fig02_orbit_cycle.png` | 3-hour zoom: 45 min sunlight / 45 min eclipse, panel voltage bias |
| `fig03_quality_cleaning.png` | Weather sentinel counts and cleaned 5-min series |
| `fig04_power_distribution_phase.png` | Target distribution, phase response, panel independence |
| `fig05_correlation_heatmap.png` | Correlation structure among weather drivers and power |
| `fig06_feature_importance.png` | Top-15 permutation importance + grouped importance |
| `fig07_phase_response.png` | Phase lookup vs HGB orbital, phase residuals |
| `fig08_model_comparison.png` | CV RMSE by model + fold-by-fold stability |
| `fig09_predictions_diagnostics.png` | Final-fold forecasts, residuals, residual ACF |
| `fig10_error_by_condition.png` | Out-of-fold RMSE heatmap by operating condition |
| `fig11_stat_tests.png` | Paired accuracy differences vs reference (95 % block-bootstrap CI) |
| `fig12_bonus_storm.png` | Daily power, storm vs quiet distributions, effect sizes, daily SYM-H |
| `fig13_bonus_condition_bins.png` | Sunlit power across SYM-H / solar-wind / P5 bins |
| `fig14_bonus_lag_heatmap.png` | Lagged Spearman correlations (14 variables × 37 lags) |
| `fig15_bonus_panel_consistency.png` | Panel scatter, ratio stability, variance decomposition, effect sizes |
| `fig16_ablation.png` | Ablation study: orbital / history / weather feature sets |
| `fig17_validation_design.png` | Expanding-window blocked CV schematic |

### Key tables (`outputs/tables/`)

`table_model_summary.csv` (CV and final-fold metrics), `table_model_cv.csv` (per-fold metrics),
`table_model_stat_tests.csv` (DM/HAC, bootstrap CI, Holm), `table_model_fold_differences.csv`,
`table_model_selected_vs_full.csv`, `table_model_conditions.csv` (RMSE by condition),
`table_model_rmse_ci.csv`, `table_ablation.csv`, `feature_group_importance.csv`,
`feature_importance.csv`, `feature_complexity.csv`, `feature_univariate.csv`,
`table_bonus_conditions.csv`, `table_bonus_condition_anova.csv`, `table_bonus_condition_bins.csv`,
`table_bonus_correlations.csv`, `table_bonus_lag_correlations.csv`, `table_bonus_lag_summary.csv`,
`table_bonus_daily_correlations.csv`, `table_bonus_panel_correlations.csv`,
`table_bonus_panel_interactions.csv`, `table_bonus_variance_decomposition.csv`,
`table_bonus_storm_definition_sensitivity.csv`, `bonus_summary.json`, `data_prep_info.json`,
`quality_summary.csv`, `weather_cleaning.csv`, `data_dictionary.csv`, `descriptive_stats.csv`,
`daily_summary.csv`, `feature_groups.json`, `run_metadata.json`.

### Data (`outputs/data/`)

`prepared_integrated.csv` (38,876 × 42; telemetry + cleaned weather, causal as-of join),
`weather_clean_5min.csv` (7,776 × 22), `satellite_prepared.csv` (38,876 × derived telemetry),
`model_features.csv.gz` (38,771 × 76; 57 predictors + target + metadata),
`oof_predictions.csv` (out-of-fold predictions and losses for every model and fold).

---

## 8. Reproducibility

* **One command:** `python run_all.py --notebook` runs the full pipeline and rebuilds every
  deliverable. Intermediate outputs are deterministic; random seeds are fixed in `src/config.py`
  (`RANDOM_STATE = 42`, `BOOTSTRAP_REPS = 1000`, `BOOTSTRAP_BLOCK_MIN = 90`).
* **No number drift:** the report, presentation and notebook all load the same CSV/JSON/PNG
  artefacts. `run_metadata.json` is written right after the analysis stage (and again with the
  document timings at the end), so slide 24, the report's reproducibility table and the notebook
  Section 10 report the timings of the run that produced them.
* **Notebook:** `notebooks/SpaceWeather_Task2_Analysis.ipynb` is generated and executed by
  `src/build_notebook.py` (nbformat + nbclient) with stored outputs; it runs in seconds because it
  reads the pipeline artefacts rather than retraining models.
* **Environment:** Python 3.15, pandas 3.1.0, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
  statsmodels 0.15.0, matplotlib 3.11.2, seaborn 0.13.2, reportlab 5.1.3, python-pptx 1.0.2,
  nbformat 5.11.1, nbclient 0.11.0 (Windows 11). Minimum versions are listed in
  `requirements.txt`.
* **Presentation PDF:** `outputs/SpaceWeather_Task2_Presentation.pdf` is an optional convenience
  export produced with WPS Office; the authoritative deck is the PPTX generated by
  `src/build_presentation.py`.

---

## 9. Limitations and honest caveats

* **One 27-day record, one satellite, one season.** All tests are conditional on this record;
  seasonal effects, aging and other orbits are not covered.
* **15-minute horizon only.** Longer horizons need separate validation; the conclusion that space
  weather adds no value applies to this horizon.
* **The storm fold is a caveat, not a footnote.** HGB orbital is better in 4/5 folds but worse in
  fold 1 (the storm block), and its fold-to-fold SD (0.027 W) is much larger than the reference's
  (0.004 W). The report recommends HGB orbital for accuracy with the phase lookup as a stable
  fallback.
* **The gain is statistically significant but practically small:** −0.015 W is ~0.34 % of the
  4.43 W sunlit plateau.
* **The bonus null is scoped to short-term power.** A null at 0–180 min does not rule out
  radiation-induced degradation or charging over months or years.
* **Daily-scale tests have only 27 points** and are reported as supporting evidence, not decisive.
* **The TOST ±1 % margin is an engineering choice**, stated explicitly in the report.
* **The eclipse-edge timing error (~2 W at boundary phases) is unresolved** by any model in this
  study; it needs a finer sun sensor or ephemeris, not more weather features.

---

## 10. Rubric coverage map

| Rubric area | Where it is addressed |
|-------------|-----------------------|
| Problem definition and research questions | Report §1; deck slides 2–3; notebook §1 |
| Data understanding, preparation and integration | Report §2; deck slides 4–8; notebook §2; `src/data_prep.py` |
| Feature engineering and algorithmic complexity | Report §3; deck slides 9–10; notebook §3; `feature_complexity.csv`, `fig06` |
| Model development (reference + ≥ 2 advanced approaches) | Report §4; deck slides 11–14; notebook §4; `src/modeling.py` |
| Evaluation and diagnostics | Report §5–6; deck slides 13–17; notebook §4–6; `fig08`–`fig11`, `fig16` |
| Statistical validation | Report §7; deck slide 17; notebook §5; `table_model_stat_tests.csv`, `fig11` |
| Bonus space-weather investigation | Report §7 (bonus); deck slides 18–21; notebook §7; `fig12`–`fig15`; `bonus_summary.json` |
| Technical decision log | Report §8; deck slide 22; notebook §8; `docs/decision_log.md` |
| Conclusions and recommendations | Report §9; deck slide 23; notebook §9 |
| Final presentation | `outputs/SpaceWeather_Task2_Presentation.pptx` (24 slides, speaker notes) |
| Executable notebook / source code | `notebooks/SpaceWeather_Task2_Analysis.ipynb`, `run_all.py`, `src/*.py` |
| Reproducibility | Report §10; deck slide 24; notebook §10; `run_metadata.json`, fixed seeds |

---

## 11. Data source

Raw data are the `AD_Challenge` files supplied with the course task:

* `AD_Challenge/RAW_Satellite_Power_Panel1_Panel2_May2024.csv` — 1-minute satellite power telemetry, May 2024.
* `AD_Challenge/All_spaceweather_5M.xlsx`, sheet `goess_part_flux_P5M` — 5-minute space-weather and geomagnetic indices, May 2024.

The raw files are never modified; all cleaning happens in memory and every derived artefact is
written under `outputs/`.
