# Technical Decision Log

**Project:** Space Weather & Satellite Solar Array Telemetry Analytics (Task 2)  
**Data:** 1–27 May 2024 UTC — 1-minute satellite telemetry + 5-minute space-weather workbook  
**Scope:** 15-minute-ahead causal forecast of `total_solar_power_w` and a bonus investigation of space-weather sensitivity

This log records the important decisions, the alternatives that were considered, the reason for the
choice and the resulting limitation or impact. It mirrors Section 8 of `outputs/SpaceWeather_Task2_Report.pdf`
and is summarised in the final presentation (slide 22) and the executed notebook (Section 8).

| ID | Decision | Choice made | Alternatives considered | Reason | Limitation / impact |
|----|----------|-------------|-------------------------|--------|---------------------|
| D1 | Forecast target and horizon | Predict `Total_Solar_Power_W` at target time **t** from origin **t − 15 min** | Contemporaneous estimation; 1-min persistence; 60-min horizon | 15 min is operationally useful, non-trivial for a 90-min orbit, and leaves a clear gap to persistence | Results are specific to 15 min; longer horizons need separate validation |
| D2 | Exclude contemporaneous panel V/I/P | No panel voltage, current or power at target time | Use V, I or panel power as predictors | `P = V × I` exactly and `Total = P1 + P2`; using them is target leakage, not forecasting | Forecast must rely on the orbital clock and lagged information; this is the intended operational setting |
| D3 | Drop raw scaled channels | Drop `v_in_*`, `c_in_*` from modelling; retain for audit | Keep both raw and derived columns | Raw channels are exact duplicates scaled by 1/1000; keeping them adds no information and risks misleading importance | Smaller feature matrix; no accuracy loss |
| D4 | Keep eclipse rows | Retain 19,433 zero-power rows and add `is_sunlit` flag | Remove zero rows as "inactive" | Eclipse is a physical state; removing it would bias the forecast and make sunrise/sunset evaluation impossible | Target is zero-inflated; overall metrics must be read with sunlit-only metrics |
| D5 | Clock rule as feature, not label | `sun_clock = phase in [1, 45]`; observed `is_sunlit` is the label | Use clock rule as ground truth; drop boundary rows | Clock rule agrees 99.33 % but fails at 259 boundary minutes due to ±1 min jitter; boundary rows are the main error regime and must be evaluated | Boundary RMSE remains ~2 W; needs a finer sun sensor/ephemeris to improve |
| D6 | Drop 868 untimed weather rows | Exclude rows with no timestamp | Impute timestamps from row spacing; keep as unaligned table | No reliable time key; inventing one could misalign storm drivers by hours | Lose ~3 days of weather at the end of the record; satellite coverage is unaffected |
| D7 | Sentinel and gap handling | Replace sentinels with `NaN`; drop 100 % invalid `E_8`/`E4_0`; interpolate gaps ≤ 15 min; leave long gaps `NaN` | Mean/median imputation; drop all rows with any sentinel; keep −100000 as numeric | Preserves physical ranges and avoids inventing data across the 292-sample proton gap | Proton density/temperature not used as predictors; other variables complete after cleaning |
| D8 | Causal integration | Backward as-of join from 1-min satellite to 5-min weather; ≤ 30-min forward fill only for model predictors | Nearest-time merge; linear interpolation of weather onto 1-min grid; unlimited forward fill | Only past weather may influence a forecast at **t**; the as-of join guarantees causality | Weather at origin may be up to 5 min old; acceptable at this cadence |
| D9 | Feature families and lags | 9 orbital + 20 telemetry-history + 28 weather features; all lags end at origin **t − 15** | Only phase; only lags; only weather; raw timestamps as features | Covers the plausible information sources while making the causal boundary explicit | 57 features are redundant; ablation shows the 48 non-orbital features hurt tree models |
| D10 | Scaling | `StandardScaler` inside each Ridge fold; trees unscaled | Scale globally before CV; scale trees too | Fold-local scaling prevents leakage; trees are scale-invariant | Ridge remains linear and underfits the square wave; scaling does not rescue it |
| D11 | Reference solution | 90-bin orbital-phase training mean; persistence as naive diagnostic | Persistence only; linear regression only; use an advanced model as its own reference | Domain-meaningful, transparent, cheap (90 parameters), and already strong (R² 0.972) | Bin means are noisy at boundaries; HGB orbital improves by smoothing |
| D12 | Advanced models | Ridge, Random Forest, HistGradientBoosting; reduced orbital-only variants | LSTM/1D-CNN, SARIMA/Prophet, Gaussian process, k-NN, XGBoost/LightGBM | Tabular, non-linear, fast, and able to capture sharp phase edges; heavier sequence/probabilistic models are disproportionate for 27 days and a near-deterministic square wave | Full-feature models overfit; orbital-only HGB is best but has higher fold variance |
| D13 | Validation design | Expanding-window blocked CV (5 folds), 15-min embargo, final block as holdout | Random K-fold; single train/test split; walk-forward with refit every minute | Respects temporal order, keeps the storm out-of-sample in fold 1, and gives repeated evaluation without leakage | Folds share training data and are not independent; early folds have small training sets |
| D14 | Model selection criterion | CV mean RMSE + parsimony + statistical tests + fold robustness; not final-fold alone | Pick the best final-fold score; pick the most complex model | Final fold alone is noisy; HGB orbital is best on CV and significant, but the reference is more stable and wins the storm fold | Recommend HGB orbital with the phase lookup as fallback; report the fold-1 caveat |
| D15 | Statistical comparison | DM test with Newey–West HAC (lag 30) + moving-block bootstrap (90-min blocks, 1,000 reps) + Holm | Plain paired t-test; unadjusted DM; random row bootstrap | Forecast errors are serially dependent; block resampling preserves orbital dependence; Holm controls four comparisons | Conditional on one month / one satellite; regime changes may violate stationarity |
| D16 | Bonus design | Main storm window vs quiet baseline; TOST ±1 %; continuous correlations; 518 lag tests with BH-FDR; panel interactions; sensitivity with SYM-H ≤ −50 | Single t-test only; one correlation only; no multiple-testing correction | Triangulates the question and distinguishes "no evidence" from "evidence of no effect" | 27 days limits daily-scale power; the TOST margin is an engineering choice |
| D17 | Visual and report generation | All tables, figures, report, slides and notebook generated programmatically from pipeline outputs | Hand-edited numbers and screenshots | Guarantees consistency and reproducibility; every number traces to a CSV/JSON artefact | Figure/table styling requires matplotlib/ReportLab dependencies |

## Summary of the decisions that matter most

* **D2 (leakage rule)** removes the algebraic tautology `P = V × I` from the predictors. Without it,
  any model would appear near-perfect while learning nothing about the future.
* **D8 (causal integration)** makes "no future weather" a property of the data construction, not a
  promise. Nearest-time merging or centred interpolation would silently leak future information.
* **D9 + D11 (features and reference)** set up the central empirical finding: the orbital clock carries
  essentially all predictive signal, and a 90-bin phase lookup is a strong, transparent reference.
* **D13 (validation)** keeps the May 2024 storm entirely inside the first out-of-sample test block and
  blocks target leakage at block boundaries with a 15-minute embargo.
* **D14 + D15 (selection and inference)** prevent over-claiming: HGB orbital is significantly better on
  CV, but the gain is small, less stable, and reverses in the storm fold. The report states this
  explicitly.
* **D16 (bonus)** separates "no evidence of an effect" from "evidence of no effect": the main storm
  comparison is statistically equivalent to zero within ±1 %, and none of the 518 lagged tests
  survives FDR correction.
