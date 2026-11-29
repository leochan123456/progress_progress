"""Build one pre-target-day HKO max-temperature forecast per date from bulletin XML."""
import argparse
import glob
import os
import sys

import pandas as pd

import rf_common as C

sys.path.insert(0, os.path.join(C.PROJECT_ROOT, "hourly_benchmark_code"))
import benchmarks as BM  # noqa: E402


def select_daily_forecasts(bulletins):
    forecasts = bulletins.copy()
    forecasts["issued"] = pd.to_datetime(forecasts["issued"], errors="raise")
    forecasts["target"] = pd.to_datetime(forecasts["target"], errors="coerce")
    forecasts["fmax"] = pd.to_numeric(forecasts["fmax"], errors="coerce")
    forecasts = forecasts.dropna(subset=["issued", "target", "fmax"])
    forecasts = forecasts[forecasts.issued < forecasts.target.dt.normalize()]
    forecasts = (
        forecasts.sort_values("issued")
        .drop_duplicates("target", keep="last")
        .rename(columns={"target": "date", "fmax": "hko_fcst"})
    )
    return forecasts[["date", "hko_fcst", "issued"]].sort_values("date").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=C.HKO_BULLETIN_DIR)
    parser.add_argument("--output", default=C.HKO_DAILY_FORECASTS)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.raw_dir, "*.xml")))
    if not paths:
        raise FileNotFoundError(
            f"No HKO bulletin XML files found in {args.raw_dir}. "
            "Fetch the historical bulletins before building daily forecasts."
        )
    rows = []
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as source:
            bulletin = BM.parse_bulletin(source.read())
        if bulletin:
            rows.append(bulletin)
    forecasts = select_daily_forecasts(pd.DataFrame(rows))
    if forecasts.empty:
        raise ValueError("No pre-target-day HKO maximum-temperature forecasts were parsed.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    forecasts.to_csv(args.output, index=False, date_format="%Y-%m-%d")
    print(
        f"saved {len(forecasts)} daily HKO forecasts "
        f"({forecasts.date.min():%Y-%m-%d} .. {forecasts.date.max():%Y-%m-%d}) "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
