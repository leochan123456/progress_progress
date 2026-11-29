import argparse
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rf_backtest
import rf_common
import build_hko_daily_forecasts


class BacktestTests(unittest.TestCase):
    def test_hko_forecast_selection_uses_latest_value_strictly_before_target_midnight(self):
        bulletins = pd.DataFrame({
            "issued": [
                "2023-12-31 22:00:00",
                "2024-01-01 00:00:00",
                "2024-01-01 00:15:00",
                "2024-01-01 22:00:00",
                "2024-01-02 00:00:00",
            ],
            "target": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02"],
            "fmax": [20, 21, 22, 23, None],
        })
        daily = build_hko_daily_forecasts.select_daily_forecasts(bulletins)
        self.assertEqual(len(daily), 1)
        self.assertEqual(daily.iloc[0].hko_fcst, 20)
        self.assertEqual(daily.iloc[0].issued, pd.Timestamp("2023-12-31 22:00:00"))

    def test_test_window_defaults_and_unbounded_option(self):
        data = pd.DataFrame({
            "date": pd.to_datetime(["2023-12-31", "2024-01-01", "2026-11-23", "2026-11-24"]),
        })
        canonical = rf_common.filter_test_window(data, rf_common.CANONICAL_TEST_END)
        live = rf_common.filter_test_window(data, None)
        self.assertEqual(canonical.date.dt.strftime("%Y-%m-%d").tolist(), ["2024-01-01", "2026-11-23"])
        self.assertEqual(live.date.dt.strftime("%Y-%m-%d").tolist(), ["2024-01-01", "2026-11-23", "2026-11-24"])
        self.assertEqual(rf_common.parse_test_end("none"), None)
        self.assertEqual(rf_common.format_test_end(rf_common.CANONICAL_TEST_END), "2026-11-23")
        parser = argparse.ArgumentParser()
        rf_common.add_test_end_argument(parser)
        self.assertEqual(parser.parse_args([]).test_end, rf_common.CANONICAL_TEST_END)
        self.assertIsNone(parser.parse_args(["--test-end", "none"]).test_end)

    def test_walkforward_probabilities_use_walkforward_forecast(self):
        date = pd.Timestamp("2026-03-20")
        forecasts = pd.DataFrame({
            "date": [date], "rf_tuned": [20.0], "rf_walkforward": [24.0],
        })
        markets = pd.DataFrame({
            "obs_date": [date, date], "bracket": ["low", "high"],
            "lo": [float("-inf"), 22.0], "hi": [22.0, float("inf")],
        })
        probabilities = rf_backtest.build_daily_probabilities(
            forecasts, markets, "rf_walkforward", 1.0
        )
        self.assertGreater(probabilities.loc[1, "model_p"], 0.97)
        self.assertAlmostEqual(probabilities.model_p.sum(), 1.0)
        self.assertEqual(probabilities.loc[0, "time_hkt"], date)

    def test_canonical_ten_minute_file_takes_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "prices.csv")
            pd.DataFrame({
                "obs_date": ["2026-03-20"], "time_hkt": ["2026-03-20 00:10:00"],
                "bracket": ["high"], "yes_price": [0.4],
            }).to_csv(path, index=False)
            with patch.object(rf_common, "PM_PRICE_10MIN", path):
                prices, lag, source = rf_common.load_prices()
        self.assertEqual((lag, source), (10, "10min"))
        self.assertEqual(prices.loc[0, "date"], pd.Timestamp("2026-03-20"))

    def test_hourly_prices_are_labeled_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "hourly.csv")
            pd.DataFrame({
                "obs_date": ["2026-03-20"], "time_hkt": ["2026-03-20 00:00:00"],
                "bracket": ["high"], "yes_price": [0.4],
            }).to_csv(path, index=False)
            with (
                patch.object(rf_common, "PM_PRICE_10MIN", os.path.join(directory, "missing.csv")),
                patch.object(rf_common, "PM_PRICE_10MIN_LEGACY", os.path.join(directory, "also-missing.csv")),
                patch.object(rf_common, "PM_PRICE_HOURLY", path),
            ):
                _, lag, source = rf_common.load_prices()
        self.assertEqual((lag, source), (70, "hourly_fallback"))

    def test_daily_backtest_uses_latest_price_at_or_before_0010(self):
        date = pd.Timestamp("2026-03-20")
        forecasts = pd.DataFrame({"date": [date], "rf_walkforward": [24.0]})
        markets = pd.DataFrame({
            "obs_date": [date, date], "bracket": ["low", "high"],
            "lo": [float("-inf"), 22.0], "hi": [22.0, float("inf")],
            "resolved_yes": [0, 1],
        })
        prices = pd.DataFrame({
            "date": [date, date, date], "bracket": ["high"] * 3,
            "time_hkt": [date, date + pd.Timedelta(minutes=10), date + pd.Timedelta(minutes=20)],
            "yes_price": [0.2, 0.4, 0.8],
        })
        probabilities = rf_backtest.build_daily_probabilities(
            forecasts, markets, "rf_walkforward", 1.0
        )
        trades, _, summary = rf_common.SUITE.backtest(
            probabilities, prices, markets, 10, "walk-forward"
        )
        self.assertEqual(summary["days"], 1)
        self.assertEqual(trades.iloc[0]["price"], 0.4)


if __name__ == "__main__":
    unittest.main()
