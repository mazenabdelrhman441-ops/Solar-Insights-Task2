"""Data understanding, quality checks, cleaning and causal integration.

Inputs (read-only):  AD_Challenge/RAW_Satellite_Power_Panel1_Panel2_May2024.csv
                     AD_Challenge/All_spaceweather_5M.xlsx  [goess_part_flux_P5M]
Outputs:             outputs/data/prepared_integrated.csv
                     outputs/data/weather_clean_5min.csv
                     outputs/data/satellite_prepared.csv
                     outputs/tables/quality_summary.csv
                     outputs/tables/weather_cleaning.csv
                     outputs/tables/data_dictionary.csv
                     outputs/tables/descriptive_stats.csv
                     outputs/tables/daily_summary.csv
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DATA_OUT, SATELLITE_FILE, TABLE_OUT, TARGET, WEATHER_FEATURES, WEATHER_FILE,
    WEATHER_SHEET, ORBIT_PERIOD_MIN, SUN_THRESHOLD_W,
)

# ---------------------------------------------------------------------------
# Column name mapping: raw Excel headers -> analysis-friendly names
# ---------------------------------------------------------------------------
WEATHER_RENAME = {
    "time (yyyy-MM-dd'T'HH:mm:ss'Z')": "timestamp",
    "P1 (Protons/cm^2 - s^-1 - sr)": "p1",
    "P5 (Protons/cm^2 - s^-1 - sr)": "p5",
    "P10 (Protons/cm^2 - s^-1 - sr)": "p10",
    "P30 (Protons/cm^2 - s^-1 - sr)": "p30",
    "P50 (Protons/cm^2 - s^-1 - sr)": "p50",
    "P100 (Protons/cm^2 - s^-1 - sr)": "p100",
    "E_8 (Electrons/cm^2 - s^-1 - sr)": "e_8",
    "E2_0 (Electrons/cm^2 - s^-1 - sr)": "e2_0",
    "E4_0 (Electrons/cm^2 - s^-1 - sr)": "e4_0",
    "Proton density (particles/cm³)": "proton_density_p_cc",
    "Proton Temp (Kelvin)": "proton_temp_k",
    "SW_density (p/cc)": "sw_density_p_cc",
    "SW_speed (km/s)": "sw_speed_km_s",
    "SW_temperature (K)": "sw_temperature_k",
    "AE": "ae_nt",
    "AL": "al_nt",
    "AU": "au_nt",
    "SYM_D": "sym_d_nt",
    "SYM_H": "sym_h_nt",
    "ASY_D": "asy_d_nt",
    "ASY_H": "asy_h_nt",
    "BGSEc._1 (nT)": "b_gse_x_nt",
    "BGSEc._2 (nT)": "b_gse_y_nt",
    "BGSEc._3 (nT)": "b_gse_z_nt",
}
SENTINELS = [-100000.0, -999.9, -1000.0]


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return str(obj)


def load_and_prepare_satellite() -> tuple[pd.DataFrame, dict]:
    """Load satellite telemetry, validate it, and add physics/orbit columns."""
    raw = pd.read_csv(SATELLITE_FILE)
    info: dict[str, Any] = {"raw_shape": list(raw.shape), "raw_columns": list(raw.columns)}

    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="raise")
    raw = raw.sort_values("timestamp").reset_index(drop=True)
    info["missing_raw"] = int(raw.isna().sum().sum())
    info["duplicate_rows_raw"] = int(raw.duplicated().sum())
    info["duplicate_timestamps_raw"] = int(raw["timestamp"].duplicated().sum())
    info["monotonic"] = bool(raw["timestamp"].is_monotonic_increasing)
    steps = raw["timestamp"].diff().dropna().value_counts()
    info["step_counts"] = {str(k): int(v) for k, v in steps.items()}
    info["n_rows"] = int(len(raw))
    info["start"] = raw["timestamp"].iloc[0].isoformat()
    info["end"] = raw["timestamp"].iloc[-1].isoformat()
    info["expected_1min_rows"] = int(
        (raw["timestamp"].iloc[-1] - raw["timestamp"].iloc[0]).total_seconds() / 60 + 1
    )
    # A complete 27-day month (1-27 May) would have 27 * 1440 = 38,880 minute stamps.
    info["expected_full_27day_rows"] = 27 * 24 * 60
    info["missing_tail_minutes"] = int(info["expected_full_27day_rows"] - len(raw))
    info["negative_values_raw"] = int((raw.select_dtypes(include=[np.number]) < 0).sum().sum())

    # --- Physical consistency checks --------------------------------------
    checks = {}
    for p, vraw, craw in [(1, "v_in_0", "c_in_0"), (2, "v_in_1", "c_in_1")]:
        v = raw[f"Panel{p}_Voltage_V"]
        c = raw[f"Panel{p}_Current_A"]
        pw = raw[f"Panel{p}_Power_W"]
        checks[f"panel{p}_power_identity_max_abs_err_w"] = float((pw - v * c).abs().max())
        checks[f"panel{p}_voltage_scaling_max_abs_err_v"] = float((raw[vraw] / 1000.0 - v).abs().max())
        checks[f"panel{p}_current_scaling_max_abs_err_a"] = float((raw[craw] / 1000.0 - c).abs().max())
    checks["total_sum_max_abs_err_w"] = float(
        (raw["Total_Solar_Power_W"] - raw["Panel1_Power_W"] - raw["Panel2_Power_W"]).abs().max()
    )
    info["consistency"] = checks

    # --- Standardise names, keep raw ADC-like values alongside derived ----
    df = pd.DataFrame({"timestamp": raw["timestamp"]})
    df["v_in_0_mv"] = raw["v_in_0"]
    df["c_in_0_ma"] = raw["c_in_0"]
    df["v_in_1_mv"] = raw["v_in_1"]
    df["c_in_1_ma"] = raw["c_in_1"]
    for p in (1, 2):
        df[f"panel{p}_voltage_v"] = raw[f"Panel{p}_Voltage_V"]
        df[f"panel{p}_current_a"] = raw[f"Panel{p}_Current_A"]
        df[f"panel{p}_power_w"] = raw[f"Panel{p}_Power_W"]
    df["total_solar_power_w"] = raw["Total_Solar_Power_W"]

    # --- Derived state / orbital-clock features ---------------------------
    df["elapsed_min"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() / 60.0
    df["orbit_index"] = np.floor(df["elapsed_min"] / ORBIT_PERIOD_MIN).astype(int)
    df["orbit_phase_min"] = df["elapsed_min"] % ORBIT_PERIOD_MIN
    df["is_sunlit"] = (df["total_solar_power_w"] > SUN_THRESHOLD_W).astype(int)
    # Clock-only sunlight rule (phases 1..45).  Deliberately kept as a *feature*;
    # it is not used as the ground-truth sunlit label.
    df["is_sunlit_clock"] = (
        (df["orbit_phase_min"] >= 1.0) & (df["orbit_phase_min"] <= 45.0)
    ).astype(int)
    df["orbit_boundary"] = (
        (df["orbit_phase_min"] == 0.0) | (df["orbit_phase_min"] == 45.0)
    ).astype(int)
    df["clock_rule_mismatch"] = (df["is_sunlit"] != df["is_sunlit_clock"]).astype(int)

    # Diagnostics about the eclipse state
    night = df[df["is_sunlit"] == 0]
    sun = df[df["is_sunlit"] == 1]
    info["n_eclipse"] = int(len(night))
    info["n_sunlit"] = int(len(sun))
    info["sunlit_fraction"] = float(df["is_sunlit"].mean())
    info["zero_power_rows"] = int((df["total_solar_power_w"] == 0).sum())
    info["clock_rule_mismatches"] = int(df["clock_rule_mismatch"].sum())
    info["clock_rule_accuracy"] = float(1.0 - df["clock_rule_mismatch"].mean())
    info["night_voltage_p1_range_v"] = [float(night["panel1_voltage_v"].min()), float(night["panel1_voltage_v"].max())]
    info["night_voltage_p2_range_v"] = [float(night["panel2_voltage_v"].min()), float(night["panel2_voltage_v"].max())]
    info["sunlit_voltage_p1_range_v"] = [float(sun["panel1_voltage_v"].min()), float(sun["panel1_voltage_v"].max())]
    info["sunlit_power_min_w"] = float(sun["total_solar_power_w"].min())
    info["sunlit_power_max_w"] = float(sun["total_solar_power_w"].max())

    # Orbit statistics: sunlight run lengths and sunrise-to-sunrise period
    sun_arr = df["is_sunlit"].to_numpy()
    changes = np.flatnonzero(sun_arr[1:] != sun_arr[:-1]) + 1
    boundaries = np.r_[0, changes, len(df)]
    runs = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        runs.append({"start": df["timestamp"].iloc[a], "sun": int(sun_arr[a]), "length_min": int(b - a)})
    runs_df = pd.DataFrame(runs)
    sunrise_times = runs_df.loc[runs_df["sun"] == 1, "start"]
    periods = sunrise_times.diff().dropna().dt.total_seconds() / 60.0
    info["n_sun_runs"] = int((runs_df["sun"] == 1).sum())
    info["sun_run_lengths"] = runs_df.loc[runs_df["sun"] == 1, "length_min"].value_counts().sort_index().to_dict()
    info["eclipse_run_lengths"] = runs_df.loc[runs_df["sun"] == 0, "length_min"].value_counts().sort_index().to_dict()
    info["orbit_period_mean_min"] = float(periods.mean())
    info["orbit_period_median_min"] = float(periods.median())
    info["orbit_period_min_max"] = [float(periods.min()), float(periods.max())]
    info["n_orbits_complete"] = int(len(periods))

    return df, info


def load_and_prepare_weather() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load the GOES/space-weather sheet, remove unusable rows/sentinels, and reindex."""
    raw = pd.read_excel(WEATHER_FILE, sheet_name=WEATHER_SHEET)
    raw.columns = [str(c) for c in raw.columns]
    info: dict[str, Any] = {"raw_shape": list(raw.shape), "raw_columns": list(raw.columns)}

    time_col = raw.columns[0]
    raw = raw.rename(columns=WEATHER_RENAME)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    n_raw = len(raw)
    n_untimestamped = int(raw["timestamp"].isna().sum())
    untimed = raw[raw["timestamp"].isna()]
    info["n_raw_rows"] = int(n_raw)
    info["n_untimestamped_rows"] = n_untimestamped
    info["untimestamped_nonnull_counts"] = {
        k: int(v) for k, v in untimed.drop(columns=["timestamp"]).notna().sum().items() if v > 0
    }
    info["untimestamped_rows_with_15_values"] = int(
        (untimed.drop(columns=["timestamp"]).notna().sum(axis=1) == 15).sum()
    )
    info["untimestamped_rows_with_3_values"] = int(
        (untimed.drop(columns=["timestamp"]).notna().sum(axis=1) == 3).sum()
    )

    timed = raw.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    info["n_timestamped_rows"] = int(len(timed))
    info["start"] = timed["timestamp"].iloc[0].isoformat()
    info["end"] = timed["timestamp"].iloc[-1].isoformat()
    info["duplicate_timestamps"] = int(timed["timestamp"].duplicated().sum())
    info["monotonic"] = bool(timed["timestamp"].is_monotonic_increasing)

    full_index = pd.date_range(timed["timestamp"].iloc[0], timed["timestamp"].iloc[-1], freq="5min", tz="UTC")
    missing_stamps = full_index.difference(pd.DatetimeIndex(timed["timestamp"]))
    info["expected_5min_rows"] = int(len(full_index))
    info["missing_5min_timestamps"] = [t.isoformat() for t in missing_stamps]

    value_cols = [c for c in timed.columns if c != "timestamp"]
    timed[value_cols] = timed[value_cols].apply(pd.to_numeric, errors="coerce")

    # Sentinel counts on timestamped rows (before cleaning)
    sentinel_counts = {c: int(timed[c].isin(SENTINELS).sum()) for c in value_cols}
    info["sentinel_counts"] = sentinel_counts
    info["sentinel_total_cells"] = int(sum(sentinel_counts.values()))
    info["rows_with_any_sentinel"] = int(timed[value_cols].isin(SENTINELS).any(axis=1).sum())

    # Replace sentinels with NaN
    clean = timed.copy()
    clean[value_cols] = clean[value_cols].replace(SENTINELS, np.nan)

    # Drop columns that are entirely sentinel
    all_invalid = [c for c in value_cols if clean[c].notna().sum() == 0]
    info["all_invalid_columns"] = all_invalid
    clean = clean.drop(columns=all_invalid)
    value_cols = [c for c in clean.columns if c != "timestamp"]

    # Reindex to the complete 5-min grid so gaps are explicit
    clean = clean.set_index("timestamp").reindex(full_index)
    clean.index.name = "timestamp"

    # Short gaps (<= 3 samples = 15 min) are linearly interpolated in time;
    # longer gaps (e.g., 292 consecutive sentinel proton-density samples) remain NaN.
    clean_interp = clean.copy()
    for c in value_cols:
        clean_interp[c] = clean_interp[c].interpolate(method="time", limit=3, limit_area="inside")

    info["missing_cells_after_sentinel_removal"] = {c: int(clean[c].isna().sum()) for c in value_cols}
    info["missing_cells_after_short_gap_interpolation"] = {
        c: int(clean_interp[c].isna().sum()) for c in value_cols
    }
    info["n_columns_final"] = int(clean_interp.shape[1])
    info["final_shape"] = list(clean_interp.shape)

    # Cleaning audit table
    rows = []
    for c in timed.columns:
        if c == "timestamp":
            continue
        sent = sentinel_counts.get(c, 0)
        if c in all_invalid:
            action = "Dropped: 100% sentinel (-100000)"
        elif sent > 0:
            action = "Sentinel -> NaN; short gaps interpolated (<=15 min)"
        else:
            action = "No sentinels; short gaps interpolated (<=15 min)"
        rows.append({
            "variable": c,
            "raw_non_null": int(timed[c].notna().sum()),
            "sentinel_count": int(sent),
            "valid_after_sentinel_removal": int(clean[c].notna().sum()) if c in clean.columns else 0,
            "missing_after_cleaning": int(clean_interp[c].isna().sum()) if c in clean_interp.columns else None,
            "action": action,
        })
    cleaning_table = pd.DataFrame(rows)

    # Add derived log proton flux for modelling (P5 spans orders of magnitude)
    clean_interp["p5_log"] = np.log1p(clean_interp["p5"].clip(lower=0))
    return clean, clean_interp, info, cleaning_table


def causal_integrate(sat: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach 5-min weather to 1-min satellite rows using a causal backward as-of join.

    For a satellite row at time t only the most recent weather observation with
    timestamp <= t is used (no future weather).  The three missing 5-min stamps
    (May 1, 08:30-09:00) simply leave the previous observation in place, and
    short sentinel gaps are forward-filled for at most 30 minutes for the
    model's weather features.  Proton density/temperature are not used as
    predictors because of their long sentinel gaps.
    """
    wx = weather.reset_index().sort_values("timestamp")
    left = sat[["timestamp"]].sort_values("timestamp")
    merged = pd.merge_asof(left, wx, on="timestamp", direction="backward", tolerance=None)
    merged.index = left.index
    # Keep original satellite row order (already time-sorted)
    out = sat.copy()
    for c in wx.columns:
        if c == "timestamp":
            continue
        out[c] = merged[c].to_numpy()
    # Forward-fill only short weather gaps for the predictor columns; this is
    # causal (uses the last available observation, never a future one).
    for c in WEATHER_FEATURES:
        if c in out.columns:
            out[c] = out[c].ffill(limit=30)
    out["p5_log"] = np.log1p(out["p5"].clip(lower=0))
    return out


def descriptive_tables(sat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary statistics overall / sunlit / eclipse and daily aggregates."""
    cols = [
        "panel1_voltage_v", "panel1_current_a", "panel1_power_w",
        "panel2_voltage_v", "panel2_current_a", "panel2_power_w",
        "total_solar_power_w",
    ]
    rows = []
    for state_name, mask in [("All rows", np.ones(len(sat), dtype=bool)),
                             ("Sunlit", sat["is_sunlit"].eq(1).to_numpy()),
                             ("Eclipse", sat["is_sunlit"].eq(0).to_numpy())]:
        sub = sat.loc[mask, cols]
        for c in cols:
            s = sub[c]
            rows.append({
                "subset": state_name, "variable": c, "n": int(s.notna().sum()),
                "mean": s.mean(), "std": s.std(), "min": s.min(), "q01": s.quantile(0.01),
                "median": s.median(), "q99": s.quantile(0.99), "max": s.max(),
            })
    desc = pd.DataFrame(rows)

    sat2 = sat.copy()
    sat2["date"] = sat2["timestamp"].dt.strftime("%Y-%m-%d")
    daily = sat2.groupby("date").agg(
        n_minutes=("timestamp", "size"),
        total_power_mean_w=("total_solar_power_w", "mean"),
        total_power_std_w=("total_solar_power_w", "std"),
        total_power_max_w=("total_solar_power_w", "max"),
        panel1_power_mean_w=("panel1_power_w", "mean"),
        panel2_power_mean_w=("panel2_power_w", "mean"),
        sunlit_fraction=("is_sunlit", "mean"),
        panel1_voltage_sunlit_mean_v=("panel1_voltage_v", lambda s: s[s.index.isin(sat2.index[sat2["is_sunlit"] == 1])].mean()),
        panel2_voltage_sunlit_mean_v=("panel2_voltage_v", lambda s: s[s.index.isin(sat2.index[sat2["is_sunlit"] == 1])].mean()),
        sym_h_min_nt=("sym_h_nt", "min"),
        sw_speed_max_km_s=("sw_speed_km_s", "max"),
        p5_max=("p5", "max"),
        ae_max_nt=("ae_nt", "max"),
    ).reset_index()
    # Simpler, robust sunlit voltage means
    sun = sat2[sat2["is_sunlit"] == 1].groupby("date").agg(
        panel1_voltage_sunlit_mean_v=("panel1_voltage_v", "mean"),
        panel2_voltage_sunlit_mean_v=("panel2_voltage_v", "mean"),
    )
    daily = daily.drop(columns=["panel1_voltage_sunlit_mean_v", "panel2_voltage_sunlit_mean_v"]).merge(
        sun.reset_index(), on="date", how="left"
    )
    return desc, daily


def data_dictionary() -> pd.DataFrame:
    rows = [
        # satellite
        ("Satellite", "timestamp", "Observation timestamp", "UTC", "datetime", "1-min sampling, 2024-05-01 00:00 to 2024-05-27 23:55"),
        ("Satellite", "v_in_0_mv", "Raw panel-1 voltage channel", "mV", "float", "Exactly 1000 x Panel1_Voltage_V"),
        ("Satellite", "c_in_0_ma", "Raw panel-1 current channel", "mA", "float", "Exactly 1000 x Panel1_Current_A"),
        ("Satellite", "v_in_1_mv", "Raw panel-2 voltage channel", "mV", "float", "Exactly 1000 x Panel2_Voltage_V"),
        ("Satellite", "c_in_1_ma", "Raw panel-2 current channel", "mA", "float", "Exactly 1000 x Panel2_Current_A"),
        ("Satellite", "panel1_voltage_v", "Panel 1 voltage", "V", "float", "Derived = v_in_0/1000; ~8.00 V sunlit, ~0.05 V in eclipse"),
        ("Satellite", "panel1_current_a", "Panel 1 current", "A", "float", "Derived = c_in_0/1000; 0 in eclipse"),
        ("Satellite", "panel1_power_w", "Panel 1 power", "W", "float", "Derived = V x I (max error 4.7e-9 W)"),
        ("Satellite", "panel2_voltage_v", "Panel 2 voltage", "V", "float", "Derived = v_in_1/1000; ~8.10 V sunlit"),
        ("Satellite", "panel2_current_a", "Panel 2 current", "A", "float", "Derived = c_in_1/1000; 0 in eclipse"),
        ("Satellite", "panel2_power_w", "Panel 2 power", "W", "float", "Derived = V x I"),
        ("Satellite", "total_solar_power_w", "Total solar array power (TARGET)", "W", "float", "Exactly Panel1 + Panel2; 0 in eclipse"),
        ("Satellite", "elapsed_min", "Minutes since first timestamp", "min", "float", "Derived; used for orbital phase"),
        ("Satellite", "orbit_index", "Orbital revolution index", "count", "int", "floor(elapsed_min / 90)"),
        ("Satellite", "orbit_phase_min", "Orbital phase within 90-min cycle", "min", "float", "elapsed_min mod 90; 0-89"),
        ("Satellite", "is_sunlit", "Observed illumination state", "0/1", "int", "1 if total power > 0.1 W (gap between 0 and 3.26 W)"),
        ("Satellite", "is_sunlit_clock", "Clock-only sunlight rule", "0/1", "int", "1 if orbit phase in [1, 45]; 99.33% agreement with observed state"),
        ("Satellite", "orbit_boundary", "Ambiguous phase-0/45 indicator", "0/1", "int", "1 if phase is exactly 0 or 45 min"),
        # weather
        ("Weather", "timestamp", "Space-weather observation timestamp", "UTC", "datetime", "5-min sampling; 3 stamps missing; 868 rows untimed and dropped"),
        ("Weather", "p1 ... p100", "GOES integral proton fluxes (6 channels)", "protons cm^-2 s^-1 sr^-1", "float", "4 sentinel -100000 values per channel -> NaN"),
        ("Weather", "e_8, e4_0", "GOES electron fluxes", "electrons cm^-2 s^-1 sr^-1", "float", "100% sentinel -100000 -> columns dropped"),
        ("Weather", "e2_0", "GOES electron flux", "electrons cm^-2 s^-1 sr^-1", "float", "2 sentinel values -> NaN; not used as predictor"),
        ("Weather", "p5_log", "log1p-transformed P5 proton flux", "log(1 + pfu)", "float", "Derived; heavy-tailed predictor"),
        ("Weather", "proton_density_p_cc", "Proton density (separate instrument)", "p/cc", "float", "292 sentinel -999.9 -> NaN; long gaps; not used as predictor"),
        ("Weather", "proton_temp_k", "Proton temperature", "K", "float", "292 sentinel -1000 -> NaN; long gaps; not used as predictor"),
        ("Weather", "sw_density_p_cc", "Solar-wind plasma density", "p/cc", "float", "Complete after cleaning"),
        ("Weather", "sw_speed_km_s", "Solar-wind bulk speed", "km/s", "float", "Complete; 306-997 km/s"),
        ("Weather", "sw_temperature_k", "Solar-wind plasma temperature", "K", "float", "Complete; not used as predictor"),
        ("Weather", "ae_nt, al_nt, au_nt", "Auroral electrojet indices", "nT", "float", "AL is negative by definition; AU can be slightly negative"),
        ("Weather", "sym_h_nt, sym_d_nt", "SYM-H / SYM-D ring-current indices", "nT", "float", "SYM-H reaches -497 nT during 10-13 May storm"),
        ("Weather", "asy_h_nt, asy_d_nt", "ASY-H / ASY-D asymmetric disturbance indices", "nT", "float", "Complete"),
        ("Weather", "b_gse_x/y/z_nt", "Magnetic field components in GSE frame", "nT", "float", "Bz = b_gse_z_nt is the southward IMF indicator"),
    ]
    return pd.DataFrame(rows, columns=["source", "variable", "description", "unit", "dtype", "notes"])


def run_data_prep(verbose: bool = True) -> dict:
    sat, sat_info = load_and_prepare_satellite()
    weather_clean, weather_interp, wx_info, cleaning_table = load_and_prepare_weather()
    prepared = causal_integrate(sat, weather_interp)

    desc, daily = descriptive_tables(prepared)

    # Save data artefacts
    prepared.to_csv(DATA_OUT / "prepared_integrated.csv", index=False)
    sat.to_csv(DATA_OUT / "satellite_prepared.csv", index=False)
    weather_interp.reset_index().to_csv(DATA_OUT / "weather_clean_5min.csv", index=False)

    # Quality summary (before -> after evidence)
    checks = sat_info["consistency"]
    qrows = [
        ("Satellite CSV", "Rows x columns", f"{sat_info['raw_shape'][0]:,} x {sat_info['raw_shape'][1]}", f"{prepared.shape[0]:,} x {prepared.shape[1]}", "Kept all rows; added derived columns"),
        ("Satellite CSV", "Time span", "2024-05-01 00:00 to 2024-05-27 23:55 UTC", "Same", "Uniform 1-min steps; final 4 minutes of May 27 absent"),
        ("Satellite CSV", "Missing cells", f"{sat_info['missing_raw']}", "0 in all telemetry/target columns", "No imputation needed for telemetry"),
        ("Satellite CSV", "Duplicate rows / timestamps", f"{sat_info['duplicate_rows_raw']} / {sat_info['duplicate_timestamps_raw']}", "0 / 0", "No duplicates"),
        ("Satellite CSV", "Non-monotonic timestamps", "0", "0", "Sorted and verified"),
        ("Satellite CSV", "Negative telemetry values", f"{sat_info['negative_values_raw']}", "0", "No negative voltage/current/power"),
        ("Satellite CSV", "Panel 1 power = V x I", "max |err| = %.2e W" % checks["panel1_power_identity_max_abs_err_w"], "Identity holds", "No correction required"),
        ("Satellite CSV", "Panel 2 power = V x I", "max |err| = %.2e W" % checks["panel2_power_identity_max_abs_err_w"], "Identity holds", "No correction required"),
        ("Satellite CSV", "Total = Panel1 + Panel2", "max |err| = %.2e W" % checks["total_sum_max_abs_err_w"], "Identity holds", "No correction required"),
        ("Satellite CSV", "Raw vs derived scaling", "max |err| <= 5e-10", "Exact scaling /1000", "Raw channels are redundant copies; kept only for audit"),
        ("Satellite CSV", "Zero-power eclipse rows", f"{sat_info['zero_power_rows']:,} ({sat_info['zero_power_rows']/sat_info['n_rows']:.1%})", "Retained as physical state", "Eclipse is physical, not missing; is_sunlit flag added"),
        ("Satellite CSV", "Clock rule vs observed sunlight", f"{sat_info['clock_rule_mismatches']} mismatches", f"accuracy {sat_info['clock_rule_accuracy']:.2%}", "Boundary phase jitter kept; clock rule is a feature, not a label"),
        ("Weather XLSX", "Rows x columns (raw sheet)", f"{wx_info['raw_shape'][0]:,} x {wx_info['raw_shape'][1]}", f"{wx_info['final_shape'][0]:,} x {wx_info['final_shape'][1] + 1} (incl. p5_log)", "Reindexed to 5-min grid; 2 all-sentinel columns dropped; 868 untimed rows dropped"),
        ("Weather XLSX", "Rows with missing timestamp", f"{wx_info['n_untimestamped_rows']}", "0", "Untimed rows carry SW/geomagnetic values but cannot be aligned; excluded"),
        ("Weather XLSX", "Expected 5-min timestamps", f"{wx_info['expected_5min_rows']:,}", "7,776 rows retained", "3 missing stamps on May 1 (08:30, 08:35, 09:00)"),
        ("Weather XLSX", "Sentinel cells (-100000, -999.9, -1000)", f"{wx_info['sentinel_total_cells']:,} cells", "Replaced by NaN; E_8/E4_0 dropped", "Short gaps interpolated <=15 min; long gaps remain NaN"),
        ("Weather XLSX", "Duplicate timestamps", f"{wx_info['duplicate_timestamps']}", "0", "Verified after dropping untimed rows"),
        ("Integration", "Sampling alignment", "Satellite 1-min vs weather 5-min", "38,876 rows; causal backward as-of join", "No future weather used; 1-min prepared data saved"),
    ]
    quality = pd.DataFrame(qrows, columns=["dataset", "check", "before", "after", "action_or_status"])
    quality.to_csv(TABLE_OUT / "quality_summary.csv", index=False)
    cleaning_table.to_csv(TABLE_OUT / "weather_cleaning.csv", index=False)
    data_dictionary().to_csv(TABLE_OUT / "data_dictionary.csv", index=False)
    desc.to_csv(TABLE_OUT / "descriptive_stats.csv", index=False)
    daily.to_csv(TABLE_OUT / "daily_summary.csv", index=False)

    info = {"satellite": sat_info, "weather": wx_info, "prepared_shape": list(prepared.shape)}
    with open(TABLE_OUT / "data_prep_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=_json_default)
    if verbose:
        print("Data preparation complete.")
        print(f"  Satellite: {sat_info['n_rows']:,} rows, {sat_info['n_sunlit']:,} sunlit, "
              f"{sat_info['n_eclipse']:,} eclipse, {sat_info['n_sun_runs']} sun runs")
        print(f"  Weather: {wx_info['n_timestamped_rows']:,} timestamped rows, "
              f"{wx_info['n_untimestamped_rows']} untimed dropped, "
              f"{wx_info['sentinel_total_cells']:,} sentinel cells handled")
        print(f"  Prepared integrated frame: {prepared.shape[0]:,} x {prepared.shape[1]}")
    return {"prepared": prepared, "satellite": sat, "weather": weather_interp,
            "sat_info": sat_info, "wx_info": wx_info, "quality": quality,
            "cleaning": cleaning_table, "descriptive": desc, "daily": daily}


if __name__ == "__main__":
    run_data_prep()
