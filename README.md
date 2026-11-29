# Hong Kong Temperature Prediction — RF Track

The primary implementation is the HKO-augmented Random Forest in `ISOM 3360/ISOM3360_RF_HKO/`. It predicts daily maximum temperature using historical HKO features plus the latest official forecast issued before the target day. The original model remains preserved separately. Run commands from the repository root.

## Current model: HKO-augmented Random Forest

The daily HKO-informed RF improved the canonical holdout RMSE from 1.6978 °C to 1.4711 °C. See [canonical results](#canonical-metrics) and the [implementation folder](<ISOM 3360/ISOM3360_RF_HKO/>).

### Setup and run

```bash
python -m venv .venv
```

```text
PowerShell: .\.venv\Scripts\Activate.ps1
macOS/Linux: source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

Before the first run, prepare the HKO forecast feature as described in [Inputs and refresh](#inputs-and-refresh). Then run the canonical daily evaluation:

```bash
python "ISOM 3360/ISOM3360_RF_HKO/rf_daily.py" --test-end 2026-11-23
python "ISOM 3360/ISOM3360_RF_HKO/rf_walkforward.py" --test-end 2026-11-23
python "ISOM 3360/ISOM3360_RF_HKO/rf_backtest.py" --test-end 2026-11-23
```

## Inputs and refresh

The daily RF reads `ISOM 3360/Storage/HKO/processed/hko_training_set.csv`. To rebuild the daily HKO training data and clean its predictors:

```bash
python "ISOM 3360/hko_build_training_set.py"
python "ISOM 3360/cleaning.py"
```

To refresh Polymarket markets and settlements (network access required):

```bash
python "ISOM 3360/polymarket_hk_temp_scraper.py"
python "ISOM 3360/clean_pm_data.py"
```

The RF backtest reads cleaned markets and the 10-minute price history at `ISOM 3360/Storage/PM/pm_price_10min.csv`. Refresh that history with:

```bash
python "ISOM 3360/hourly_benchmark_code/fetch_pm_10min.py" "ISOM 3360/Storage/PM/cleaned/pm_markets_cleaned.csv" "ISOM 3360/Storage/PM/pm_price_10min.csv"
```

The RF track can fall back to cleaned hourly prices when the 10-minute file is unavailable. The backtest summary records which source it used; canonical runs should report `10min`.

The HKO-augmented RF uses the latest official maximum-temperature forecast issued strictly before midnight on each target date. The daily RF requires the parsed daily forecast file. Fetch and parse the historical bulletin archive once from the repository root:

```bash
python "ISOM 3360/hourly_benchmark_code/fetch_flw.py" 20200101 20261123 "ISOM 3360/ISOM3360_RF_HKO/out/hko_flw_raw"
python "ISOM 3360/ISOM3360_RF_HKO/build_hko_daily_forecasts.py"
```

The raw bulletin cache is ignored by Git. Forecast coverage starts in 2020; earlier training rows are missing the HKO feature and are median-imputed by the RF pipeline.

## Reproduce the daily RF results

`rf_daily.py` trains through 2022, selects hyperparameters on 2023 validation data, and evaluates 2024 onward. The default cutoff, `--test-end 2026-11-23`, reproduces the 1,058-day date window in [HK_Temp_Model_Suite.xlsx](HK_Temp_Model_Suite.xlsx). Pass `--test-end none` to each evaluation script to include every available 2024+ row in the live checkout.

```bash
python "ISOM 3360/ISOM3360_RF_HKO/rf_daily.py" --test-end none
python "ISOM 3360/ISOM3360_RF_HKO/rf_walkforward.py" --test-end none
python "ISOM 3360/ISOM3360_RF_HKO/rf_backtest.py" --test-end none
```

The default RF uses 22 selected features, 100 trees, `max_features=0.7`, `min_samples_leaf=3`, and `random_state=42`. Its 2023 validation residual sigma is estimated independently from the tuned model's sigma. Daily predictions include `rf_default`, `rf_tuned`, and `rf_hko`; the HKO variant adds the official forecast as a feature and selects hyperparameters against 2023 validation RMSE. The walk-forward model refits monthly using only observations before each test month; run it after `rf_daily.py`.

### Canonical metrics

Daily metrics below use the 2024-01-01 through 2026-11-23 test window. P&L is per share; the confidence interval is a 5,000-draw day-block bootstrap with `seed=0`.

| Model | Test days | RMSE (°C) | MAE (°C) | Bracket log-loss | First-signal P&L (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF default | 1,058 | 1.6978 | 1.3396 | 1.9617 | +4.58 (-14.92, +24.61) |
| RF validation-tuned | 1,058 | 1.7013 | 1.3494 | 1.9646 | +5.80 (-13.37, +25.42) |
| RF with HKO forecast | 1,058 | 1.4711 | 1.1422 | 1.8203 | +7.65 (-11.99, +27.76) |
| RF monthly walk-forward | 1,058 | 1.7006 | 1.3465 | 1.9641 | +4.16 (-14.92, +23.51) |

The frozen Excel snapshot ends on 2026-11-23. Newer daily observations are intentionally excluded from these canonical metrics; use `--test-end none` for the live range.

On this same test window, adding the eligible HKO forecast reduced daily RF RMSE from 1.6978 °C to 1.4711 °C and bracket log-loss from 1.9617 to 1.8203. The selected HKO model used 300 trees, `max_features=1.0`, and `min_samples_leaf=1`. The archive provided an HKO forecast for 361/365 validation days and 1,035/1,058 test days; missing forecasts are median-imputed. The workbook's hourly results are a different task and granularity, so their hourly metrics should not be compared directly with these daily scores.

## Backtest configuration and outputs

Run `rf_backtest.py` after the daily and walk-forward scripts. For daily forecasts it compares the model probabilities with the latest 10-minute market prices at or before 00:10 HKT. It uses `FEE = 0.05`, `MIN_EDGE = 0.05`, accepts prices in `[0.01, 0.99]`, and excludes 2026-03-13, 2026-03-14, 2026-05-18, and 2026-05-19. Trade ledgers keep all qualifying quotes; the first-signal ledger deduplicates by date, bracket, and side. Confidence intervals resample daily total P&L.

Each run replaces the generated evidence under `ISOM 3360/ISOM3360_RF_HKO/out/`:

```text
out/
├── daily/
│   ├── hko_daily_forecasts.csv
│   ├── daily_test_predictions.csv
│   ├── daily_val_predictions.csv
│   ├── daily_final_settings.csv
│   └── daily_leaderboard.csv
├── backtest/
│   ├── rf_backtest_summary.csv
│   ├── rf_backtest_trades.csv
│   └── rf_backtest_first_signal_trades.csv
├── rf_walkforward_test_predictions.csv
├── rf_walkforward_metrics.csv
└── rf_walkforward_drift.csv
```

Summary CSVs record the selected `test_end` and `n_test_days`. The backtest summary also records `price_source` (`10min` or `hourly_fallback`) and the price lag.

## Hourly RF extension audit trail

`ISOM 3360/ISOM3360_RF_HKO/rf_hourly.py` uses the shared 39 intraday features in `ISOM 3360/ISOM3360_XGBoost_for_repo/ISOM 3360/xgb_features.py`. It requires `hourly_frame.csv` and `daily_table.csv`, built from HKO's multi-year raw hourly archive. The raw archive is multi-GB and excluded from Git; do not commit it or the locally generated tables.

If either table is missing, `rf_hourly.py` exits cleanly and prints the rebuild commands. Verified hourly RF results are documented in [HK_Temp_Model_Suite.xlsx](HK_Temp_Model_Suite.xlsx), tabs B1–B5: **64.8% bracket hit rate, 1.003 log-loss, and +3.97 first-signal P&L**. To rebuild from the repository root:

```bash
python "ISOM 3360/ISOM3360_XGBoost_for_repo/ISOM 3360/hko_hourly_scraper.py" 2020-07-01 2026-11-25 "ISOM 3360/ISOM3360_XGBoost_for_repo/ISOM 3360/Storage/HKO/hourly/archive"
python "ISOM 3360/ISOM3360_XGBoost_for_repo/ISOM 3360/xgb_build_hourly_dataset.py"
python "ISOM 3360/ISOM3360_RF_HKO/rf_hourly.py"
```

## Archived baseline

The original Step 5a model and Step 6a Polymarket backtest remain unchanged at `ISOM 3360/random_forest_models.py` and `ISOM 3360/polymarket_backtest.py`. The progress-report RF snapshot is also copied to `ISOM 3360/ISOM3360_RF_Old/old ver.py`; the original root-level `ISOM 3360/old ver.py` remains unchanged. Use the root-level original script when running the legacy baseline so its data paths resolve as intended.
