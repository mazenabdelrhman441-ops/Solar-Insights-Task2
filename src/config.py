"""Central configuration for the Space Weather & Satellite Solar Power project.

All paths are resolved relative to this file so the project is reproducible from
any working directory. Raw data are read from the sibling ``AD_Challenge`` folder;
all generated artefacts are written under ``Task2_SpaceWeather_Project/outputs``.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_ROOT = PROJECT_ROOT.parent
RAW_DIR = TASK_ROOT / "AD_Challenge"
SATELLITE_FILE = RAW_DIR / "RAW_Satellite_Power_Panel1_Panel2_May2024.csv"
WEATHER_FILE = RAW_DIR / "All_spaceweather_5M.xlsx"
WEATHER_SHEET = "goess_part_flux_P5M"

OUT_DIR = PROJECT_ROOT / "outputs"
DATA_OUT = OUT_DIR / "data"
TABLE_OUT = OUT_DIR / "tables"
FIG_OUT = OUT_DIR / "figures"
DOC_OUT = PROJECT_ROOT / "docs"
NOTEBOOK_OUT = PROJECT_ROOT / "notebooks"

for _p in (OUT_DIR, DATA_OUT, TABLE_OUT, FIG_OUT, DOC_OUT, NOTEBOOK_OUT):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Problem / experiment configuration
# ---------------------------------------------------------------------------
TARGET = "total_solar_power_w"
FORECAST_HORIZON_MIN = 15          # primary operational forecast horizon
ORBIT_PERIOD_MIN = 90.0            # inferred from the telemetry (45 min sun / 45 min eclipse)
ORBIT_SUN_START = 1.0              # first sunlight minute relative to 00:00 UTC on May 1
SUN_THRESHOLD_W = 0.1              # lies in the empty gap between 0 W and >3.25 W
WARMUP_MIN = 90                    # longest target lag used to build features
RANDOM_STATE = 42
BOOTSTRAP_REPS = 1000
BOOTSTRAP_BLOCK_MIN = 90           # one orbital period

# Chronological, expanding-window evaluation blocks.  Fold 5 is the final block.
FOLDS = [
    {"fold": 1, "test_start": "2024-05-10", "test_end": "2024-05-14"},
    {"fold": 2, "test_start": "2024-05-14", "test_end": "2024-05-18"},
    {"fold": 3, "test_start": "2024-05-18", "test_end": "2024-05-22"},
    {"fold": 4, "test_start": "2024-05-22", "test_end": "2024-05-25"},
    {"fold": 5, "test_start": "2024-05-25", "test_end": "2024-05-28"},
]

# Main May 2024 geomagnetic storm window (SYM-H reaches -497 nT on 11 May).
STORM_START = "2024-05-10 18:00"
STORM_END = "2024-05-13 12:00"
QUIET_SYMH_MIN = -20.0             # nT; quiet if SYM-H > -20 and speed < 500 km/s
QUIET_SPEED_MAX = 500.0            # km/s

# Space-weather variables used as predictors (all available at the forecast origin)
WEATHER_FEATURES = [
    "sw_speed_km_s",
    "sw_density_p_cc",
    "p5_log",
    "sym_h_nt",
    "ae_nt",
    "b_gse_z_nt",
    "asy_h_nt",
]
# Variables retained for the bonus / statistical analysis (including redundant ones)
BONUS_WEATHER_VARS = [
    "sw_speed_km_s", "sw_density_p_cc", "p5_log", "sym_h_nt", "sym_d_nt",
    "ae_nt", "al_nt", "au_nt", "asy_h_nt", "asy_d_nt",
    "b_gse_x_nt", "b_gse_y_nt", "b_gse_z_nt",
]

# Plot style
PALETTE = {
    "navy": "#102A43", "blue": "#1F6FEB", "teal": "#0E9AA7", "green": "#2E8B57",
    "orange": "#E07A2D", "red": "#C0392B", "purple": "#6C4AB6", "grey": "#6B7280",
    "light": "#E8EEF5", "gold": "#C9A227",
}
