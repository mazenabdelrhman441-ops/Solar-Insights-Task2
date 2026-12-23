"""End-to-end reproducible entry point.

Usage (from the project folder):

    python run_all.py                 # data -> features -> models -> stats -> figures -> report -> slides
    python run_all.py --no-docs       # analysis artefacts only (skip PDF/PPTX/notebook builds)
    python run_all.py --notebook      # also execute the notebook (slow, optional)

All random seeds are fixed in ``src/config.py``.  Raw data are read only from the
sibling ``AD_Challenge`` directory; every output is written under ``outputs/``.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import OUT_DIR, TABLE_OUT  # noqa: E402
from src.data_prep import run_data_prep  # noqa: E402
from src.features import run_feature_engineering  # noqa: E402
from src.figures import run_figures  # noqa: E402
from src.modeling import run_modeling  # noqa: E402
from src.statistics_analysis import run_statistics  # noqa: E402


def run_analysis(verbose: bool = True) -> dict:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    prep = run_data_prep(verbose=verbose)
    timings["data_prep_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    feat = run_feature_engineering(prep["prepared"], verbose=verbose)
    timings["feature_engineering_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    model_res = run_modeling(feat["frame"], verbose=verbose)
    timings["modeling_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    stat_res = run_statistics(model_res["oof"], model_res["summary"], prep["prepared"], verbose=verbose)
    timings["statistics_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    figures = run_figures(prep, feat, model_res, stat_res, verbose=verbose)
    timings["figures_s"] = time.perf_counter() - t0

    return {
        "prep": prep, "feat": feat, "model_res": model_res, "stat_res": stat_res,
        "figures": figures, "timings": timings,
    }


def write_metadata(res: dict) -> dict:
    """Write run metadata so downstream builders read the timings of *this* run."""
    meta = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "timings_s": {k: round(v, 2) for k, v in res["timings"].items()},
        "n_figures": len(res["figures"]),
        "prepared_shape": list(res["prep"]["prepared"].shape),
        "model_frame_shape": list(res["feat"]["frame"].shape),
    }
    with open(TABLE_OUT / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Run the complete Space Weather Task 2 pipeline.")
    parser.add_argument("--no-docs", action="store_true", help="Skip PDF report and PPTX build.")
    parser.add_argument("--notebook", action="store_true", help="Also execute the notebook (nbclient).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 78)
    print("Space Weather & Satellite Solar Array Telemetry Analytics - Task 2 pipeline")
    print("=" * 78)
    res = run_analysis(verbose=True)
    res["timings"]["total_s"] = time.perf_counter() - t_start   # analysis pipeline only
    write_metadata(res)   # report, slides and notebook read these timings

    if not args.no_docs:
        from src.build_report import build_report
        from src.build_presentation import build_presentation

        t0 = time.perf_counter()
        report_path = build_report()
        print(f"Report written: {report_path}")
        t0b = time.perf_counter()
        pptx_path = build_presentation()
        print(f"Presentation written: {pptx_path}")
        res["timings"]["report_s"] = t0b - t0
        res["timings"]["presentation_s"] = time.perf_counter() - t0b

    if args.notebook:
        from src.build_notebook import execute_notebook
        t0 = time.perf_counter()
        nb_path = execute_notebook()
        print(f"Executed notebook written: {nb_path}")
        res["timings"]["notebook_s"] = time.perf_counter() - t0

    res["timings"]["total_with_docs_s"] = time.perf_counter() - t_start
    write_metadata(res)
    print("\nTimings (s):", {k: round(v, 1) for k, v in res["timings"].items()})
    print("Done. Outputs are under:", OUT_DIR)


if __name__ == "__main__":
    main()
