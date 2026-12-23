"""Reference solution, advanced models, expanding-window validation and diagnostics."""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DATA_OUT, FOLDS, FORECAST_HORIZON_MIN, QUIET_SPEED_MAX, QUIET_SYMH_MIN,
    RANDOM_STATE, STORM_END, STORM_START, TABLE_OUT,
)
from .features import ALL_FEATURES, FEATURE_SETS, ORBITAL_FEATURES

H = FORECAST_HORIZON_MIN
STORM_START_TS = pd.Timestamp(STORM_START, tz="UTC")
STORM_END_TS = pd.Timestamp(STORM_END, tz="UTC")


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "n": int(len(y_true)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "Bias": float(np.mean(y_pred - y_true)),
    }


class Persistence:
    """Naive baseline: the last observed power at t-H is carried forward."""
    name = "persistence"

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return X["p_lag_0"].to_numpy(dtype=float)


class OrbitalPhaseReference:
    """Transparent engineering reference: 90-bin orbital-phase climatology.

    For target time t the model returns the training mean power of the orbital
    phase bin (elapsed_min mod 90).  It uses only the deterministic orbital
    clock and a 90-value lookup table fitted causally inside each fold.
    """
    name = "orbital_phase_reference"

    def fit(self, X, y):
        d = pd.DataFrame({"phase": X["phase90"].to_numpy(), "y": np.asarray(y, dtype=float)})
        self.means_ = d.groupby("phase")["y"].mean().to_dict()
        self.fallback_ = float(np.mean(y))
        return self

    def predict(self, X):
        return X["phase90"].map(self.means_).fillna(self.fallback_).to_numpy(dtype=float)


def _make_model(model_key: str):
    """Return (estimator, feature_list, display_name, group, feature_set)."""
    if model_key == "persistence":
        return Persistence(), ["p_lag_0"], "Persistence (naive)", "Naive baseline", "lag0"
    if model_key == "orbital_phase_reference":
        return OrbitalPhaseReference(), ["phase90"], "Orbital-phase reference", "Reference", "orbital"
    if model_key == "ridge_all":
        return (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), ALL_FEATURES,
                "Ridge (all features)", "Advanced", "all")
    if model_key == "ridge_orbital":
        return (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), ORBITAL_FEATURES,
                "Ridge (orbital only)", "Advanced", "orbital")
    if model_key == "ridge_history":
        return (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), FEATURE_SETS["orbital_history"],
                "Ridge (orbital + history)", "Advanced", "orbital_history")
    if model_key == "ridge_weather":
        return (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), FEATURE_SETS["orbital_weather"],
                "Ridge (orbital + weather)", "Advanced", "orbital_weather")
    if model_key == "rf_all":
        return (RandomForestRegressor(
                    n_estimators=300, max_depth=14, min_samples_leaf=3, max_features=0.5,
                    n_jobs=-1, random_state=RANDOM_STATE),
                ALL_FEATURES, "Random Forest (all features)", "Advanced", "all")
    hgb_params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                      l2_regularization=1.0, random_state=RANDOM_STATE)
    if model_key == "hgb_all":
        return HistGradientBoostingRegressor(**hgb_params), ALL_FEATURES, "HistGradientBoosting (all features)", "Advanced", "all"
    if model_key == "hgb_orbital":
        return HistGradientBoostingRegressor(**hgb_params), ORBITAL_FEATURES, "HistGradientBoosting (orbital only)", "Advanced", "orbital"
    if model_key == "hgb_history":
        return HistGradientBoostingRegressor(**hgb_params), FEATURE_SETS["orbital_history"], "HistGradientBoosting (orbital + history)", "Advanced", "orbital_history"
    if model_key == "hgb_weather":
        return HistGradientBoostingRegressor(**hgb_params), FEATURE_SETS["orbital_weather"], "HistGradientBoosting (orbital + weather)", "Advanced", "orbital_weather"
    raise KeyError(model_key)


PRIMARY_MODELS = [
    "persistence", "orbital_phase_reference", "ridge_all", "rf_all", "hgb_all", "hgb_orbital",
]
ABLATION_MODELS = [
    "orbital_phase_reference", "ridge_orbital", "ridge_history", "ridge_weather", "ridge_all",
    "hgb_orbital", "hgb_history", "hgb_weather", "hgb_all",
]
MODEL_LABELS = {
    "persistence": "Persistence (naive)",
    "orbital_phase_reference": "Orbital-phase reference",
    "ridge_all": "Ridge (all features)",
    "ridge_orbital": "Ridge (orbital only)",
    "ridge_history": "Ridge (orbital + history)",
    "ridge_weather": "Ridge (orbital + weather)",
    "rf_all": "Random Forest (all features)",
    "hgb_all": "HistGradientBoosting (all features)",
    "hgb_orbital": "HistGradientBoosting (orbital only)",
    "hgb_history": "HistGradientBoosting (orbital + history)",
    "hgb_weather": "HistGradientBoosting (orbital + weather)",
}
MODEL_GROUPS = {
    "persistence": "Naive baseline", "orbital_phase_reference": "Reference",
}


def condition_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Named evaluation conditions used for stratified error analysis."""
    sun = df["is_sunlit"].eq(1)
    eclipse = df["is_sunlit"].eq(0)
    storm = df["timestamp"].between(STORM_START_TS, STORM_END_TS)
    quiet = (df["sym_h_nt"] > QUIET_SYMH_MIN) & (df["sw_speed_km_s"] < QUIET_SPEED_MAX)
    return {
        "All rows": pd.Series(True, index=df.index),
        "Sunlit": sun,
        "Eclipse": eclipse,
        "Sunlit interior (phase 1-44)": sun & df["orbit_phase_min"].between(1, 44),
        "Boundary phase (0 or 45)": df["orbit_boundary"].eq(1),
        "Sunrise transition": df["origin_is_sunlit"].eq(0) & sun,
        "Sunset transition": df["origin_is_sunlit"].eq(1) & eclipse,
        "Major storm, sunlit": sun & storm,
        "Quiet conditions, sunlit": sun & quiet,
    }


def _fold_slices(frame: pd.DataFrame, fold: dict):
    start = pd.Timestamp(fold["test_start"], tz="UTC")
    end = pd.Timestamp(fold["test_end"], tz="UTC")
    train = frame[frame["timestamp"] < start - pd.Timedelta(minutes=H)]
    test = frame[(frame["timestamp"] >= start) & (frame["timestamp"] < end)]
    return train, test


def _evaluate_model_cv(model_key: str, frame: pd.DataFrame, record_fold_conditions: bool = True):
    model, feats, label, group, fset = _make_model(model_key)
    preds = np.full(len(frame), np.nan, dtype=float)
    fold_rows = []
    cond_rows = []
    for fold in FOLDS:
        train, test = _fold_slices(frame, fold)
        est, _, _, _, _ = _make_model(model_key)
        t0 = time.perf_counter()
        est.fit(train[feats], train["target"].to_numpy())
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = np.asarray(est.predict(test[feats]), dtype=float)
        pred_time = time.perf_counter() - t0
        preds[test.index] = p
        m = regression_metrics(test["target"], p)
        sun = test["is_sunlit"].eq(1)
        storm = test["timestamp"].between(STORM_START_TS, STORM_END_TS)
        quiet = (test["sym_h_nt"] > QUIET_SYMH_MIN) & (test["sw_speed_km_s"] < QUIET_SPEED_MAX)
        row = {
            "model": model_key, "model_label": label, "model_group": group,
            "feature_set": fset, "n_features": len(feats), "fold": fold["fold"],
            "test_start": fold["test_start"], "test_end": fold["test_end"],
            "n_train": int(len(train)), "n_test": int(len(test)),
            **m, "fit_time_s": fit_time, "predict_time_s": pred_time,
            "RMSE_sunlit": float(np.sqrt(np.mean((p[sun] - test.loc[sun, "target"]) ** 2))),
            "RMSE_eclipse": float(np.sqrt(np.mean((p[~sun] - test.loc[~sun, "target"]) ** 2))),
            "RMSE_storm_sunlit": float(np.sqrt(np.mean((p[sun & storm] - test.loc[sun & storm, "target"]) ** 2)))
                if (sun & storm).any() else np.nan,
            "RMSE_quiet_sunlit": float(np.sqrt(np.mean((p[sun & quiet] - test.loc[sun & quiet, "target"]) ** 2)))
                if (sun & quiet).any() else np.nan,
        }
        fold_rows.append(row)
        if record_fold_conditions:
            tmp = test.copy()
            tmp["pred"] = p
            for cname, mask in condition_masks(tmp).items():
                if int(mask.sum()) == 0:
                    continue
                mm = regression_metrics(tmp.loc[mask, "target"], tmp.loc[mask, "pred"])
                cond_rows.append({"model": model_key, "model_label": label, "model_group": group,
                                  "condition": cname, **mm})
    fold_df = pd.DataFrame(fold_rows)
    cond_df = pd.DataFrame(cond_rows)
    return preds, fold_df, cond_df


def run_modeling(frame: pd.DataFrame, verbose: bool = True) -> dict[str, Any]:
    # Evaluate primary models (record all predictions and fold-condition metrics)
    fold_series = pd.Series(0, index=frame.index, dtype=int)
    for fold in FOLDS:
        start = pd.Timestamp(fold["test_start"], tz="UTC")
        end = pd.Timestamp(fold["test_end"], tz="UTC")
        fold_series.loc[frame["timestamp"].between(start, end, inclusive="left")] = fold["fold"]
    test_mask = fold_series.gt(0).to_numpy()
    oof = frame.loc[test_mask, ["timestamp", "target", "is_sunlit", "orbit_phase_min", "orbit_boundary",
                                "origin_is_sunlit", "sym_h_nt", "sw_speed_km_s", "p5", "ae_nt"]].copy()
    oof["fold"] = fold_series.loc[test_mask].to_numpy()

    all_fold_rows, all_cond_rows = [], []
    for key in PRIMARY_MODELS:
        p_full, fold_df, cond_df = _evaluate_model_cv(key, frame, record_fold_conditions=True)
        oof[key] = p_full[test_mask]
        all_fold_rows.append(fold_df)
        all_cond_rows.append(cond_df)
        if verbose:
            print(f"  {MODEL_LABELS[key]:38s} CV RMSE={fold_df['RMSE'].mean():.4f} "
                  f"final={fold_df.loc[fold_df['fold'] == 5, 'RMSE'].iloc[0]:.4f}")
    fold_cv = pd.concat(all_fold_rows, ignore_index=True)
    fold_cv.to_csv(TABLE_OUT / "table_model_cv.csv", index=False)

    # Pooled out-of-fold performance by operating / environmental condition
    pooled_cond_rows = []
    for key in PRIMARY_MODELS:
        tmp = oof.copy()
        tmp["pred"] = oof[key]
        for cname, mask in condition_masks(tmp).items():
            mm = regression_metrics(tmp.loc[mask, "target"], tmp.loc[mask, "pred"])
            pooled_cond_rows.append({
                "model": key, "model_label": MODEL_LABELS[key],
                "model_group": MODEL_GROUPS.get(key, "Advanced"), "condition": cname, **mm,
            })
    cond_cv = pd.DataFrame(pooled_cond_rows)
    cond_cv.to_csv(TABLE_OUT / "table_model_conditions.csv", index=False)

    # Summary table
    summary_rows = []
    for key in PRIMARY_MODELS:
        sub = fold_cv[fold_cv["model"] == key]
        final = sub[sub["fold"] == 5].iloc[0]
        summary_rows.append({
            "model": key, "model_label": MODEL_LABELS[key], "model_group": MODEL_GROUPS.get(key, "Advanced"),
            "n_features": int(final["n_features"]),
            "cv_rmse_mean": sub["RMSE"].mean(), "cv_rmse_std": sub["RMSE"].std(ddof=1),
            "cv_mae_mean": sub["MAE"].mean(), "cv_r2_mean": sub["R2"].mean(),
            "cv_rmse_sunlit_mean": sub["RMSE_sunlit"].mean(),
            "cv_rmse_eclipse_mean": sub["RMSE_eclipse"].mean(),
            "cv_rmse_storm_sunlit": sub["RMSE_storm_sunlit"].mean(),
            "cv_rmse_quiet_sunlit": sub["RMSE_quiet_sunlit"].mean(),
            "final_fold_rmse": final["RMSE"], "final_fold_mae": final["MAE"],
            "final_fold_r2": final["R2"], "final_fold_bias": final["Bias"],
            "mean_fit_time_s": sub["fit_time_s"].mean(), "mean_predict_time_s": sub["predict_time_s"].mean(),
        })
    summary = pd.DataFrame(summary_rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    summary.to_csv(TABLE_OUT / "table_model_summary.csv", index=False)

    # Save out-of-fold predictions
    oof.to_csv(DATA_OUT / "oof_predictions.csv", index=False)

    # Ablation over feature sets (models trained/evaluated inside every fold)
    ablation_rows = []
    for key in ABLATION_MODELS:
        _, feats, label, group, fset = _make_model(key)
        if key == "orbital_phase_reference":
            # already evaluated above
            sub = fold_cv[fold_cv["model"] == key]
            final = sub[sub["fold"] == 5].iloc[0]
            ablation_rows.append({
                "model": key, "model_label": label, "feature_set": fset, "n_features": len(feats),
                "cv_rmse_mean": sub["RMSE"].mean(), "cv_rmse_std": sub["RMSE"].std(ddof=1),
                "cv_mae_mean": sub["MAE"].mean(), "final_fold_rmse": final["RMSE"],
                "mean_fit_time_s": sub["fit_time_s"].mean(),
            })
            continue
        _, fdf, _ = _evaluate_model_cv(key, frame, record_fold_conditions=False)
        final = fdf[fdf["fold"] == 5].iloc[0]
        ablation_rows.append({
            "model": key, "model_label": label, "feature_set": fset, "n_features": len(feats),
            "cv_rmse_mean": fdf["RMSE"].mean(), "cv_rmse_std": fdf["RMSE"].std(ddof=1),
            "cv_mae_mean": fdf["MAE"].mean(), "final_fold_rmse": final["RMSE"],
            "mean_fit_time_s": fdf["fit_time_s"].mean(),
        })
    ablation = pd.DataFrame(ablation_rows).sort_values(["model", "feature_set"]).reset_index(drop=True)
    ablation.to_csv(TABLE_OUT / "table_ablation.csv", index=False)

    if verbose:
        print("\nModel summary (CV folds 1-5):")
        print(summary[["model_label", "n_features", "cv_rmse_mean", "cv_rmse_std",
                       "cv_mae_mean", "final_fold_rmse", "mean_fit_time_s"]].to_string(index=False))
    return {"oof": oof, "fold_cv": fold_cv, "summary": summary, "conditions": cond_cv,
            "ablation": ablation}


if __name__ == "__main__":
    from .data_prep import run_data_prep
    from .features import run_feature_engineering
    prep = run_data_prep(verbose=False)
    feat = run_feature_engineering(prep["prepared"], verbose=False)
    run_modeling(feat["frame"])
