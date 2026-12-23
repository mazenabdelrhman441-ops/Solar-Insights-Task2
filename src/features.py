"""Feature engineering, feature-set definitions, and feature-selection evidence.

The forecast problem is a causal 15-minute-ahead regression:

    y_hat(t) = f( orbital_clock(t), telemetry(t-15, t-16, ...), weather(t-15, ...) )

The target-time orbital phase is deterministic and known in advance; every
measurement-based feature ends at the forecast origin t - H.  Contemporaneous
panel voltages/currents/powers are never used as predictors because
P = V x I exactly (target leakage).
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from .config import (
    DATA_OUT, FORECAST_HORIZON_MIN, ORBIT_PERIOD_MIN, RANDOM_STATE, TABLE_OUT,
    TARGET, WARMUP_MIN, WEATHER_FEATURES,
)

ORBITAL_FEATURES = [
    "phase90", "phase_sin", "phase_cos", "phase_sin2", "phase_cos2",
    "sun_clock", "phase_boundary", "tod_sin", "tod_cos",
]
TARGET_HISTORY_FEATURES = [
    "p_lag_0", "p_lag_1", "p_lag_2", "p_lag_5", "p_lag_10", "p_lag_15",
    "p_lag_30", "p_lag_45", "p_lag_60", "p_lag_89",
    "p_rollmean_5", "p_rollstd_5", "p_rollmean_15", "p_rollstd_15",
    "p_rollmean_45", "p_rollstd_45", "p_rollmean_90", "p_rollstd_90",
    "sun_origin", "origin_sun_age",
]
WX_MODEL_FEATURES = [
    f"wx_{c}_{suffix}"
    for c in WEATHER_FEATURES
    for suffix in ("lag0", "lag15", "lag60", "roll60")
]
ALL_FEATURES = ORBITAL_FEATURES + TARGET_HISTORY_FEATURES + WX_MODEL_FEATURES
FEATURE_SETS = {
    "orbital": ORBITAL_FEATURES,
    "orbital_history": ORBITAL_FEATURES + TARGET_HISTORY_FEATURES,
    "orbital_weather": ORBITAL_FEATURES + WX_MODEL_FEATURES,
    "all": ALL_FEATURES,
}


def feature_group_map() -> dict[str, str]:
    g = {}
    for f in ORBITAL_FEATURES:
        g[f] = "Orbital clock"
    for f in TARGET_HISTORY_FEATURES:
        g[f] = "Telemetry history"
    for f in WX_MODEL_FEATURES:
        g[f] = "Space weather"
    return g


def _run_age(state: pd.Series) -> pd.Series:
    """Consecutive minutes in the current binary state, ending at each row."""
    state = state.reset_index(drop=True)
    new_run = state.ne(state.shift()).cumsum()
    return state.groupby(new_run).cumcount() + 1


def build_feature_frame(prepared: pd.DataFrame, horizon: int = FORECAST_HORIZON_MIN) -> pd.DataFrame:
    """Construct the causal modelling frame and return it sorted by timestamp."""
    df = prepared.sort_values("timestamp").reset_index(drop=True)
    H = horizon
    y = df[TARGET]

    feats: dict[str, pd.Series] = {}
    # --- deterministic orbital clock at target time t ----------------------
    phase = df["orbit_phase_min"]
    feats["phase90"] = phase
    feats["phase_sin"] = np.sin(2 * np.pi * phase / ORBIT_PERIOD_MIN)
    feats["phase_cos"] = np.cos(2 * np.pi * phase / ORBIT_PERIOD_MIN)
    feats["phase_sin2"] = np.sin(4 * np.pi * phase / ORBIT_PERIOD_MIN)
    feats["phase_cos2"] = np.cos(4 * np.pi * phase / ORBIT_PERIOD_MIN)
    feats["sun_clock"] = ((phase >= 1.0) & (phase <= 45.0)).astype(float)
    feats["phase_boundary"] = ((phase == 0.0) | (phase == 45.0)).astype(float)
    feats["tod_sin"] = np.sin(2 * np.pi * df["elapsed_min"] / 1440.0)
    feats["tod_cos"] = np.cos(2 * np.pi * df["elapsed_min"] / 1440.0)

    # --- telemetry history ending at origin j = t - H ----------------------
    y_origin = y.shift(H)
    feats["p_lag_0"] = y_origin
    for lag in (1, 2, 5, 10, 15, 30, 45, 60, 89):
        feats[f"p_lag_{lag}"] = y.shift(H + lag)
    for w in (5, 15, 45, 90):
        feats[f"p_rollmean_{w}"] = y_origin.rolling(w, min_periods=w).mean()
        feats[f"p_rollstd_{w}"] = y_origin.rolling(w, min_periods=w).std()
    feats["sun_origin"] = df["is_sunlit"].shift(H).astype(float)
    feats["origin_sun_age"] = _run_age(df["is_sunlit"]).shift(H).clip(upper=90).astype(float)

    # --- space weather at the forecast origin and earlier ------------------
    for c in WEATHER_FEATURES:
        s = df[c]
        feats[f"wx_{c}_lag0"] = s.shift(H)
        feats[f"wx_{c}_lag15"] = s.shift(H + 15)
        feats[f"wx_{c}_lag60"] = s.shift(H + 60)
        feats[f"wx_{c}_roll60"] = s.shift(H).rolling(60, min_periods=60).mean()

    F = pd.DataFrame(feats, index=df.index)
    meta = pd.DataFrame({
        "timestamp": df["timestamp"],
        "target": y,
        "panel1_power_w": df["panel1_power_w"],
        "panel2_power_w": df["panel2_power_w"],
        "panel1_voltage_v": df["panel1_voltage_v"],
        "panel1_current_a": df["panel1_current_a"],
        "panel2_voltage_v": df["panel2_voltage_v"],
        "panel2_current_a": df["panel2_current_a"],
        "is_sunlit": df["is_sunlit"],
        "clock_sun_flag": df["is_sunlit_clock"],
        "orbit_phase_min": df["orbit_phase_min"],
        "orbit_boundary": df["orbit_boundary"],
        "origin_is_sunlit": df["is_sunlit"].shift(H),
        "elapsed_min": df["elapsed_min"],
        "sym_h_nt": df["sym_h_nt"],
        "sw_speed_km_s": df["sw_speed_km_s"],
        "sw_density_p_cc": df["sw_density_p_cc"],
        "p5": df["p5"],
        "ae_nt": df["ae_nt"],
    }, index=df.index)

    frame = pd.concat([meta, F], axis=1)
    frame = frame.iloc[H + WARMUP_MIN:].reset_index(drop=True)
    if frame[ALL_FEATURES].isna().any().any():
        bad = frame[ALL_FEATURES].isna().sum()[lambda s: s > 0]
        raise ValueError(f"Unexpected NaNs in feature frame: {bad.to_dict()}")
    return frame


def run_feature_engineering(prepared: pd.DataFrame, verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    frame = build_feature_frame(prepared)
    build_time = time.perf_counter() - t0

    # Permutation importance: fit HGB on all rows before the final block, explain final block.
    train = frame[frame["timestamp"] < pd.Timestamp("2024-05-25", tz="UTC")]
    test = frame[frame["timestamp"] >= pd.Timestamp("2024-05-25", tz="UTC")]
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, random_state=RANDOM_STATE,
    )
    t1 = time.perf_counter()
    model.fit(train[ALL_FEATURES], train["target"])
    perm = permutation_importance(
        model, test[ALL_FEATURES], test["target"], n_repeats=5,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    perm_time = time.perf_counter() - t1
    gmap = feature_group_map()
    imp = pd.DataFrame({
        "feature": ALL_FEATURES,
        "group": [gmap[f] for f in ALL_FEATURES],
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    imp.to_csv(TABLE_OUT / "feature_importance.csv", index=False)

    # Grouped permutation importance: apply one shared row permutation to all
    # columns of a group, preserving within-group dependence while breaking the
    # group's relation to the target.
    grouped_rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    X_test = test[ALL_FEATURES].copy()
    y_test = test["target"].to_numpy()
    base_pred = model.predict(X_test)
    base_mse = float(np.mean((y_test - base_pred) ** 2))
    for group_name in ("Orbital clock", "Telemetry history", "Space weather"):
        cols = [f for f in ALL_FEATURES if gmap[f] == group_name]
        deltas = []
        for _ in range(5):
            Xp = X_test.copy()
            perm_idx = rng.permutation(len(Xp))
            for c in cols:
                Xp[c] = Xp[c].to_numpy()[perm_idx]
            mse = float(np.mean((y_test - model.predict(Xp)) ** 2))
            deltas.append(mse - base_mse)
        grouped_rows.append({
            "group": group_name, "n_features": len(cols),
            "importance_mean": float(np.mean(deltas)),
            "importance_std": float(np.std(deltas)),
        })
    grouped = pd.DataFrame(grouped_rows)
    grouped.to_csv(TABLE_OUT / "feature_group_importance.csv", index=False)

    # Univariate association (Spearman) for interpretability, not for selection alone.
    uni_rows = []
    for f in ALL_FEATURES:
        sub = frame[[f, "target"]].dropna()
        rho = sub[f].corr(sub["target"], method="spearman")
        pear = sub[f].corr(sub["target"])
        uni_rows.append({"feature": f, "group": gmap[f], "spearman_rho": rho, "pearson_r": pear})
    pd.DataFrame(uni_rows).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False).to_csv(
        TABLE_OUT / "feature_univariate.csv", index=False
    )

    # Complexity evidence
    n, p = frame.shape[0], len(ALL_FEATURES)
    complexity = pd.DataFrame([
        {"stage": "Feature construction (lags, rolling windows, weather joins)",
         "time_complexity": "O(N * L) for L <= 90 fixed lags/windows; effectively O(N)",
         "space_complexity": f"O(N * F) = O({n:,} x {p}) ~ {n*p/1e6:.2f}M cells",
         "measured_time_s": build_time,
         "notes": "All lags are causal shifts ending at t-15 min; rolling windows use only past values."},
        {"stage": "Permutation importance (5 repeats, 57 features, final block)",
         "time_complexity": "O(R * F * (N_test + T_fit)); T_fit for HGB",
         "space_complexity": "O(F * N_test) predictions plus model",
         "measured_time_s": perm_time,
         "notes": "Diagnostic only; not used to fit the deployed reference model."},
        {"stage": "Orbital-phase reference (90-bin lookup)",
         "time_complexity": "O(N_train + N_test)",
         "space_complexity": "O(90) parameters (~360 bytes as float64)",
         "measured_time_s": np.nan,
         "notes": "One group-by mean per phase bin, fitted inside each fold."},
        {"stage": "Ridge regression (all features)",
         "time_complexity": "O(N * F^2 + F^3) with F = 57",
         "space_complexity": "O(F) coefficients + O(F^2) solver state",
         "measured_time_s": np.nan,
         "notes": "Linear; scaling fitted inside each fold."},
        {"stage": "Random Forest (300 trees, depth <= 14)",
         "time_complexity": "O(T * N * F * log N) approximate training",
         "space_complexity": "O(T * nodes) model; 300 x up to ~16k nodes",
         "measured_time_s": np.nan,
         "notes": "Measured fit/predict times are reported per fold in table_model_cv.csv."},
        {"stage": "HistGradientBoosting (300 iterations, 31 leaves)",
         "time_complexity": "O(I * L * N * F) with histogram binning",
         "space_complexity": "O(I * L) tree nodes + O(N) binned features",
         "measured_time_s": np.nan,
         "notes": "Histogram-based; measured times reported per fold."},
    ])
    complexity.to_csv(TABLE_OUT / "feature_complexity.csv", index=False)

    frame.to_csv(DATA_OUT / "model_features.csv.gz", index=False, compression="gzip")
    groups = {
        "orbital": ORBITAL_FEATURES, "history": TARGET_HISTORY_FEATURES,
        "weather": WX_MODEL_FEATURES, "all": ALL_FEATURES,
    }
    with open(TABLE_OUT / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2)

    if verbose:
        print("Feature engineering complete.")
        print(f"  Frame: {frame.shape[0]:,} rows x {frame.shape[1]} columns; {len(ALL_FEATURES)} predictors")
        print(f"  Build time: {build_time*1000:.1f} ms; permutation diagnostic: {perm_time:.1f} s")
        print("  Top 5 features:", ", ".join(imp["feature"].head(5).tolist()))
        print("  Grouped importance:", grouped.set_index("group")["importance_mean"].round(5).to_dict())
    return {"frame": frame, "importance": imp, "group_importance": grouped,
            "univariate": pd.DataFrame(uni_rows), "complexity": complexity,
            "build_time_s": build_time}


if __name__ == "__main__":
    from .data_prep import run_data_prep
    prep = run_data_prep(verbose=False)
    run_feature_engineering(prep["prepared"])
