"""Shared paths and helpers for the HKO-augmented Random Forest track."""
import argparse
from datetime import datetime
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODEL_SUITE_DIR = os.path.join(PROJECT_ROOT, "model_suite_code")
sys.path.insert(0, MODEL_SUITE_DIR)

import suite_common as SUITE  # noqa: E402

XGB_REPO = os.path.join(PROJECT_ROOT, "ISOM3360_XGBoost_for_repo", "ISOM 3360")
TRAINING_SET = os.path.join(PROJECT_ROOT, "Storage", "HKO", "processed", "hko_training_set.csv")
PM_PRICE_10MIN = os.path.join(PROJECT_ROOT, "Storage", "PM", "pm_price_10min.csv")
PM_PRICE_10MIN_LEGACY = SUITE.PM_PRICES_10MIN
PM_PRICE_HOURLY = os.path.join(PROJECT_ROOT, "Storage", "PM", "cleaned", "pm_price_history_hourly_cleaned.csv")
OUT = os.path.join(SCRIPT_DIR, "out")
DAILY_OUT = os.path.join(OUT, "daily")
HOURLY_OUT = os.path.join(OUT, "hourly")
BACKTEST_OUT = os.path.join(OUT, "backtest")
HKO_BULLETIN_DIR = os.path.join(OUT, "hko_flw_raw")
HKO_DAILY_FORECASTS = os.path.join(DAILY_OUT, "hko_daily_forecasts.csv")
CANONICAL_TEST_END = pd.Timestamp("2026-11-23")


def parse_test_end(value):
    if value.lower() == "none":
        return None
    try:
        return pd.Timestamp(datetime.strptime(value, "%Y-%m-%d"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("test end must be YYYY-MM-DD or 'none'") from exc


def add_test_end_argument(parser):
    parser.add_argument(
        "--test-end",
        type=parse_test_end,
        default=CANONICAL_TEST_END,
        metavar="YYYY-MM-DD|none",
        help="last test date; use 'none' to include every available 2024+ row",
    )


def filter_test_window(data, test_end):
    mask = data.date >= pd.Timestamp("2024-01-01")
    if test_end is not None:
        mask &= data.date <= test_end
    return data.loc[mask].copy()


def format_test_end(test_end):
    return test_end.strftime("%Y-%m-%d") if test_end is not None else "none"


def load_hko_daily_forecasts():
    ensure_files(HKO_DAILY_FORECASTS)
    forecasts = pd.read_csv(HKO_DAILY_FORECASTS, parse_dates=["date"])
    required = {"date", "hko_fcst"}
    missing = required - set(forecasts.columns)
    if missing:
        raise ValueError(f"HKO daily forecast file is missing columns: {sorted(missing)}")
    if forecasts.date.duplicated().any():
        raise ValueError("HKO daily forecast file contains duplicate target dates.")
    return forecasts.set_index("date").hko_fcst


def load_prices():
    for path in (PM_PRICE_10MIN, PM_PRICE_10MIN_LEGACY):
        if os.path.isfile(path):
            prices = pd.read_csv(path, parse_dates=["obs_date", "time_hkt"])
            return prices.rename(columns={"obs_date": "date"}), 10, "10min"
    if os.path.isfile(PM_PRICE_HOURLY):
        prices = pd.read_csv(PM_PRICE_HOURLY, parse_dates=["obs_date", "time_hkt"])
        prices = prices.rename(columns={"obs_date": "date"})
        return prices, 70, "hourly_fallback"
    raise FileNotFoundError(
        "No Polymarket price history found. Expected either "
        f"{PM_PRICE_10MIN} or {PM_PRICE_HOURLY}."
    )


def ensure_files(*paths):
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("Required input file(s) not found:\n" + "\n".join(missing))
