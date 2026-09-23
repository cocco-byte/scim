"""
Demand forecasting: a per-SKU/warehouse model bake-off between Prophet
and Holt-Winters (statsmodels ETS), each evaluated on a 60-day holdout
before the winner is refit on the full history to produce a genuine
92-day forward forecast ("next quarter" demand).

Why a bake-off instead of picking one model up front: fast-moving,
holiday-sensitive SKUs (electronics, apparel) tend to favor Prophet's
explicit seasonality + US-holiday regressors, while low-volume, steady
SKUs often do just as well -- or better -- with a much cheaper
Holt-Winters fit. Comparing both, per series, on held-out error is how
you'd actually defend a model choice to a demand-planning team.
"""
from __future__ import annotations

import logging
import sqlite3
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from tqdm import tqdm

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
PROCESSED_DIR = ROOT / "data" / "processed"

HOLDOUT_DAYS = 60
FORECAST_HORIZON_DAYS = 92


def _smape(actual: np.ndarray, pred: np.ndarray) -> float:
    denom = np.abs(actual) + np.abs(pred) + 1e-6
    return float(np.mean(2 * np.abs(actual - pred) / denom) * 100)


def _fit_prophet(train: pd.DataFrame, periods: int) -> pd.DataFrame:
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False, interval_width=0.90)
    m.add_country_holidays(country_name="US")
    m.fit(train)
    future = m.make_future_dataframe(periods=periods)
    fc = m.predict(future)
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)


def _fit_ets(y: pd.Series, periods: int) -> pd.DataFrame | None:
    try:
        y_pos = y.clip(lower=0.01)
        model = ETSModel(y_pos, error="add", trend="add", damped_trend=True, seasonal="add", seasonal_periods=7)
        fit = model.fit(disp=False)
        pred = fit.get_prediction(start=len(y_pos), end=len(y_pos) + periods - 1)
        summ = pred.summary_frame(alpha=0.10)
        return summ.rename(columns={"mean": "yhat", "pi_lower": "yhat_lower", "pi_upper": "yhat_upper"}).reset_index(drop=True)
    except Exception:
        return None


def forecast_all() -> None:
    conn = sqlite3.connect(DB_PATH)
    inv = pd.read_sql("SELECT date, sku_id, warehouse_id, units_sold FROM clean_daily_inventory", conn)
    inv["date"] = pd.to_datetime(inv["date"])
    pairs = inv[["sku_id", "warehouse_id"]].drop_duplicates().values.tolist()

    forecast_rows = []
    metric_rows = []
    t0 = time.time()

    for sku_id, warehouse_id in tqdm(pairs, desc="Forecasting SKU x Warehouse pairs"):
        g = inv[(inv["sku_id"] == sku_id) & (inv["warehouse_id"] == warehouse_id)].sort_values("date")
        full_range = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        g = g.set_index("date").reindex(full_range).fillna(0.0).rename_axis("date").reset_index()
        y_full = g["units_sold"].astype(float)

        if len(g) < HOLDOUT_DAYS * 2:
            continue

        train_df = g.iloc[:-HOLDOUT_DAYS]
        test_df = g.iloc[-HOLDOUT_DAYS:]
        actual = test_df["units_sold"].values

        prophet_train = train_df.rename(columns={"date": "ds", "units_sold": "y"})[["ds", "y"]]
        prophet_test_fc = _fit_prophet(prophet_train, HOLDOUT_DAYS)
        mae_prophet = float(np.mean(np.abs(actual - prophet_test_fc["yhat"].values)))
        smape_prophet = _smape(actual, prophet_test_fc["yhat"].values)

        y_train_idx = pd.Series(train_df["units_sold"].values, index=pd.DatetimeIndex(train_df["date"]).to_period("D"))
        ets_test_fc = _fit_ets(y_train_idx, HOLDOUT_DAYS)
        if ets_test_fc is not None:
            mae_ets = float(np.mean(np.abs(actual - ets_test_fc["yhat"].values)))
            smape_ets = _smape(actual, ets_test_fc["yhat"].values)
        else:
            mae_ets, smape_ets = np.inf, np.inf

        winner = "Prophet" if mae_prophet <= mae_ets else "HoltWinters"
        metric_rows.append(
            (sku_id, warehouse_id, mae_prophet, smape_prophet, mae_ets, smape_ets, winner)
        )

        # refit the winning model on the FULL series for the real forward forecast
        if winner == "Prophet":
            full_df = g.rename(columns={"date": "ds", "units_sold": "y"})[["ds", "y"]]
            final_fc = _fit_prophet(full_df, FORECAST_HORIZON_DAYS)
            fc_dates = final_fc["ds"].values
            yhat, lo, hi = final_fc["yhat"].values, final_fc["yhat_lower"].values, final_fc["yhat_upper"].values
        else:
            y_full_idx = pd.Series(y_full.values, index=pd.DatetimeIndex(g["date"]).to_period("D"))
            final_fc = _fit_ets(y_full_idx, FORECAST_HORIZON_DAYS)
            if final_fc is None:
                continue
            fc_dates = pd.date_range(g["date"].max() + pd.Timedelta(days=1), periods=FORECAST_HORIZON_DAYS, freq="D")
            yhat, lo, hi = final_fc["yhat"].values, final_fc["yhat_lower"].values, final_fc["yhat_upper"].values

        yhat = np.clip(yhat, 0, None)
        lo = np.clip(lo, 0, None)
        hi = np.clip(hi, 0, None)
        for d, yh, l, h in zip(fc_dates, yhat, lo, hi):
            forecast_rows.append((sku_id, warehouse_id, pd.Timestamp(d).strftime("%Y-%m-%d"), yh, l, h, winner))

    print(f"\nForecasted {len(pairs)} pairs in {time.time() - t0:.1f}s")

    forecast_df = pd.DataFrame(
        forecast_rows, columns=["sku_id", "warehouse_id", "date", "forecast_units", "forecast_lower", "forecast_upper", "model_used"]
    )
    metrics_df = pd.DataFrame(
        metric_rows, columns=["sku_id", "warehouse_id", "mae_prophet", "smape_prophet", "mae_holtwinters", "smape_holtwinters", "winning_model"]
    )

    forecast_df.to_sql("demand_forecast", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_forecast_sku_wh ON demand_forecast (sku_id, warehouse_id)")
    metrics_df.to_sql("forecast_backtest_metrics", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    forecast_df.to_csv(PROCESSED_DIR / "demand_forecast.csv", index=False)
    metrics_df.to_csv(PROCESSED_DIR / "forecast_backtest_metrics.csv", index=False)

    print(f"Model win rate: {metrics_df['winning_model'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"Median sMAPE -- Prophet: {metrics_df['smape_prophet'].median():.1f}%, "
          f"Holt-Winters: {metrics_df.replace(np.inf, np.nan)['smape_holtwinters'].median():.1f}%")
    print("Forecast + backtest metrics written to DB and data/processed/.")


if __name__ == "__main__":
    forecast_all()
