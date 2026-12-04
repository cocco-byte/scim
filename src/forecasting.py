"""
Demand forecasting with a rolling-origin backtest across all 291
SKU x warehouse series.

What this module does, in order:

1. Builds the forecasting target from *demand*, not *sales*.
   On a stocked-out day the shelf caps sales, so `units_sold` under-states
   what customers wanted. The target is `units_sold + lost_sales_units`
   (the e-commerce front end logs out-of-stock purchase attempts). Training
   on raw sales would teach every model to under-forecast exactly the items
   that stock out most -- the classic censored-demand trap.

2. Compares five models on the same rolling-origin backtest
   (4 folds x 28-day horizon, each fold trains only on data before its
   cutoff):
     - Seasonal naive   : same weekday last week (the bar to beat)
     - Moving average   : trailing 28-day mean
     - Holt-Winters     : damped additive ETS, weekly seasonality, per series
     - Prophet          : yearly + weekly seasonality + US holidays, per series
     - LightGBM (global): ONE model trained across all series on lag,
                          rolling, calendar, holiday and product features,
                          with quantile models for a 90% interval

3. Scores every forecast with metrics that compare across series:
     - WAPE  = sum|e| / sum(actual)     (portfolio-level accuracy)
     - MASE  = MAE / in-sample seasonal-naive MAE (scale-free, per series)
     - Bias  = sum(e) / sum(actual)     (systematic over/under-forecast)
     - 90% interval coverage            (are the bands honest?)

4. Picks a champion per series by backtest WAPE and produces the 92-day
   forward forecast with it. LightGBM forecasts forward in 28-day blocks,
   feeding each block's predictions back in as lags for the next.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
PROCESSED_DIR = ROOT / "data" / "processed"

HORIZON = 28                 # days per backtest fold / LightGBM block
N_FOLDS = 4                  # rolling origins, the last ending on the final day of data
FORECAST_HORIZON_DAYS = 92   # forward "next quarter" forecast
SEASON = 7                   # weekly seasonality
MODELS = ["SeasonalNaive", "MovingAverage", "HoltWinters", "Prophet", "LightGBM"]

# Lags must be >= HORIZON so a 28-day-ahead forecast never uses a value
# it would not have at forecast time (no leakage).
LAGS = [28, 35, 42, 49, 56, 364]
ROLL_WINDOWS = [7, 28, 91]


# --------------------------------------------------------------------------- metrics
def wape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    denom = np.abs(actual).sum()
    return float(np.abs(actual - pred).sum() / denom) if denom > 0 else np.nan


def bias(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    denom = np.abs(actual).sum()
    return float((pred - actual).sum() / denom) if denom > 0 else np.nan


def mase(actual, pred, train, season: int = SEASON) -> float:
    """MAE scaled by the in-sample MAE of a seasonal-naive forecast.
    < 1 means better than 'same day last week' on average."""
    train = np.asarray(train, float)
    if len(train) <= season:
        return np.nan
    scale = np.mean(np.abs(train[season:] - train[:-season]))
    if scale == 0:
        return np.nan
    return float(np.mean(np.abs(np.asarray(actual, float) - np.asarray(pred, float))) / scale)


def coverage(actual, lower, upper) -> float:
    actual = np.asarray(actual, float)
    return float(np.mean((actual >= np.asarray(lower, float)) & (actual <= np.asarray(upper, float))))


# --------------------------------------------------------------------------- data
def load_demand(conn: sqlite3.Connection) -> pd.DataFrame:
    """Daily demand per SKU x warehouse on a complete date grid."""
    inv = pd.read_sql(
        "SELECT date, sku_id, warehouse_id, units_sold, lost_sales_units, is_stockout FROM clean_daily_inventory",
        conn,
    )
    inv["date"] = pd.to_datetime(inv["date"])
    inv["demand"] = inv["units_sold"] + inv["lost_sales_units"]

    full_dates = pd.date_range(inv["date"].min(), inv["date"].max(), freq="D")
    pairs = inv[["sku_id", "warehouse_id"]].drop_duplicates()
    grid = pairs.merge(pd.DataFrame({"date": full_dates}), how="cross")
    df = grid.merge(inv, on=["sku_id", "warehouse_id", "date"], how="left")
    df[["units_sold", "lost_sales_units", "demand", "is_stockout"]] = (
        df[["units_sold", "lost_sales_units", "demand", "is_stockout"]].fillna(0.0)
    )
    return df.sort_values(["sku_id", "warehouse_id", "date"]).reset_index(drop=True)


def fold_cutoffs(last_date: pd.Timestamp, n_folds: int = N_FOLDS, horizon: int = HORIZON) -> list[pd.Timestamp]:
    """Last training day of each fold; fold k tests the `horizon` days after its cutoff."""
    return [last_date - pd.Timedelta(days=horizon * (n_folds - k)) for k in range(n_folds)]


# --------------------------------------------------------------------------- per-series models
def seasonal_naive(train: np.ndarray, h: int) -> np.ndarray:
    last_week = train[-SEASON:]
    return np.resize(last_week, h)


def moving_average(train: np.ndarray, h: int, window: int = 28) -> np.ndarray:
    return np.full(h, train[-window:].mean())


def holt_winters(train: np.ndarray, start: pd.Timestamp, h: int):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    y = pd.Series(np.clip(train, 0.01, None), index=pd.period_range(start, periods=len(train), freq="D"))
    try:
        fit = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                       seasonal_periods=SEASON).fit(disp=False)
        sf = fit.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=0.10)
        return sf["mean"].values, sf["pi_lower"].values, sf["pi_upper"].values
    except Exception:
        fc = seasonal_naive(train, h)
        return fc, fc, fc


def prophet_fc(train: np.ndarray, start: pd.Timestamp, h: int):
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)  # workers don't inherit the parent's log levels
    ds =pd.date_range(start, periods=len(train), freq="D")
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False, interval_width=0.90)
    m.add_country_holidays(country_name="US")
    m.fit(pd.DataFrame({"ds": ds, "y": train}))
    fc = m.predict(m.make_future_dataframe(periods=h)).tail(h)
    return fc["yhat"].values, fc["yhat_lower"].values, fc["yhat_upper"].values


def _series_backtest(key, y: np.ndarray, dates: pd.DatetimeIndex, cutoffs, run_prophet: bool):
    """All per-series models on every fold for one SKU x warehouse."""
    rows = []
    for fold, cutoff in enumerate(cutoffs):
        n_train = int(np.searchsorted(dates, cutoff, side="right"))
        train, actual = y[:n_train], y[n_train:n_train + HORIZON]
        test_dates = dates[n_train:n_train + HORIZON]
        preds = {
            "SeasonalNaive": (seasonal_naive(train, HORIZON), None, None),
            "MovingAverage": (moving_average(train, HORIZON), None, None),
            "HoltWinters": holt_winters(train, dates[0], HORIZON),
        }
        if run_prophet:
            preds["Prophet"] = prophet_fc(train, dates[0], HORIZON)
        for model, (p, lo, hi) in preds.items():
            p = np.clip(p, 0, None)
            for i, d in enumerate(test_dates):
                rows.append((*key, fold, d, model, actual[i], p[i],
                             np.nan if lo is None else max(lo[i], 0), np.nan if hi is None else hi[i]))
    return rows


# --------------------------------------------------------------------------- global LightGBM
def add_features(df: pd.DataFrame, holidays: set) -> pd.DataFrame:
    """Lag / rolling / calendar features. Every lag is >= HORIZON days."""
    df = df.copy()
    g = df.groupby(["sku_id", "warehouse_id"], sort=False)["demand"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    sg = shifted.groupby([df["sku_id"], df["warehouse_id"]], sort=False)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = sg.transform(lambda s: s.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = sg.transform(lambda s: s.rolling(28, min_periods=2).std())
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.day_of_year
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_holiday"] = df["date"].dt.normalize().isin(holidays).astype(int)
    # days to the nearest holiday within +/-7 days (captures run-up and Black-Friday week)
    hol = np.array(sorted(holidays), dtype="datetime64[D]")
    d = df["date"].values.astype("datetime64[D]")
    if len(hol) < 2:
        df["days_to_holiday"] = 8 if len(hol) == 0 else np.minimum(np.abs((hol[0] - d).astype(int)), 8)
    else:
        idx = np.clip(np.searchsorted(hol, d), 1, len(hol) - 1)
        dist = np.minimum(np.abs((hol[idx] - d).astype(int)), np.abs((d - hol[idx - 1]).astype(int)))
        df["days_to_holiday"] = np.minimum(dist, 8)
    return df


FEATURES = ([f"lag_{l}" for l in LAGS] + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
            + ["roll_std_28", "dow", "month", "doy", "weekofyear", "is_holiday", "days_to_holiday",
               "sku_id", "warehouse_id", "category", "unit_price_usd"])
CATEGORICAL = ["sku_id", "warehouse_id", "category"]


def _lgbm_models():
    import lightgbm as lgb
    base = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=42)
    return {
        "point": lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.2, **base),
        "lo": lgb.LGBMRegressor(objective="quantile", alpha=0.05, **base),
        "hi": lgb.LGBMRegressor(objective="quantile", alpha=0.95, **base),
    }


def _prep_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def lgbm_fit(train_df: pd.DataFrame) -> dict:
    """Fit the point (Tweedie) and 5%/95% quantile models on rows with a full year of lags."""
    train_df = train_df.dropna(subset=["lag_364"])
    models = _lgbm_models()
    X, y = _prep_X(train_df), train_df["demand"]
    for m in models.values():
        m.fit(X, y)
    return models


def lgbm_predict(models: dict, df: pd.DataFrame) -> dict:
    X = _prep_X(df)
    out = {name: np.clip(m.predict(X), 0, None) for name, m in models.items()}
    out["lo"] = np.minimum(out["lo"], out["point"])
    out["hi"] = np.maximum(out["hi"], out["point"])
    return out


# --------------------------------------------------------------------------- orchestration
def _us_holidays(start, end) -> set:
    import holidays as hol_lib
    years = range(start.year, end.year + 2)
    return {pd.Timestamp(d) for d in hol_lib.US(years=years).keys()}


def _summarise(bt: pd.DataFrame, train_lookup: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-series metrics and portfolio-level metrics per model."""
    per_series = []
    for (sku, wh, model), g in bt.groupby(["sku_id", "warehouse_id", "model"], sort=False):
        mases = []
        for fold, gf in g.groupby("fold"):
            mases.append(mase(gf["actual"], gf["forecast"], train_lookup[(sku, wh, fold)]))
        per_series.append((sku, wh, model, wape(g["actual"], g["forecast"]), float(np.nanmean(mases)),
                           bias(g["actual"], g["forecast"]),
                           coverage(g["actual"], g["lower"], g["upper"]) if g["lower"].notna().any() else np.nan))
    per_series = pd.DataFrame(per_series, columns=["sku_id", "warehouse_id", "model", "wape", "mase", "bias", "coverage_90"])

    overall = []
    for model, g in bt.groupby("model"):
        ps = per_series[per_series["model"] == model]
        overall.append((model, wape(g["actual"], g["forecast"]), ps["mase"].median(), bias(g["actual"], g["forecast"]),
                        coverage(g["actual"], g["lower"], g["upper"]) if g["lower"].notna().any() else np.nan))
    overall = pd.DataFrame(overall, columns=["model", "wape", "median_mase", "bias", "coverage_90"])
    overall["model"] = pd.Categorical(overall["model"], MODELS, ordered=True)
    return per_series, overall.sort_values("wape").reset_index(drop=True)


def _lgbm_forward(hist: pd.DataFrame, static: pd.DataFrame, holidays: set, models: dict) -> pd.DataFrame:
    """Block-recursive forward forecast: 28 days at a time, predictions feed later lags."""
    last = hist["date"].max()
    future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=FORECAST_HORIZON_DAYS, freq="D")
    pairs = hist[["sku_id", "warehouse_id"]].drop_duplicates()
    fut = pairs.merge(pd.DataFrame({"date": future_dates}), how="cross").merge(static, on="sku_id", how="left")
    fut["demand"] = np.nan
    work = pd.concat([hist[["sku_id", "warehouse_id", "date", "demand", "category", "unit_price_usd"]], fut],
                     ignore_index=True).sort_values(["sku_id", "warehouse_id", "date"]).reset_index(drop=True)
    results = []
    for b in range(int(np.ceil(FORECAST_HORIZON_DAYS / HORIZON))):
        block = future_dates[b * HORIZON:(b + 1) * HORIZON]
        feats = add_features(work, holidays)
        mask = feats["date"].isin(block)
        out = lgbm_predict(models, feats[mask])
        p, lo, hi = out["point"], out["lo"], out["hi"]
        work.loc[mask.values, "demand"] = p
        part = feats.loc[mask, ["sku_id", "warehouse_id", "date"]].copy()
        part["forecast_units"], part["forecast_lower"], part["forecast_upper"] = p, lo, hi
        results.append(part)
    return pd.concat(results, ignore_index=True)


def forecast_all(run_prophet: bool = True, n_jobs: int | None = None) -> pd.DataFrame:
    from joblib import Parallel, delayed

    t0 = time.time()
    conn = sqlite3.connect(DB_PATH)
    df = load_demand(conn)
    products = pd.read_sql("SELECT sku_id, category, unit_price_usd FROM clean_products", conn)
    df = df.merge(products, on="sku_id", how="left")
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    last_date = dates[-1]
    cutoffs = fold_cutoffs(last_date)
    holidays = _us_holidays(dates[0], last_date)
    keys = list(df[["sku_id", "warehouse_id"]].drop_duplicates().itertuples(index=False, name=None))
    series = {k: g["demand"].to_numpy(float) for k, g in df.groupby(["sku_id", "warehouse_id"], sort=False)}
    sales = {k: g["units_sold"].to_numpy(float) for k, g in df.groupby(["sku_id", "warehouse_id"], sort=False)}

    stockout_share = df["is_stockout"].mean()
    censored = df["lost_sales_units"].sum() / df["demand"].sum()
    print(f"{len(keys)} series x {len(dates)} days | stockout days {stockout_share:.1%} | "
          f"demand hidden by stockouts {censored:.1%} of total")

    # ---- per-series models, in parallel
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    print(f"Backtesting per-series models on {N_FOLDS} folds x {HORIZON} days ({n_jobs} workers)...")
    chunks = Parallel(n_jobs=n_jobs)(
        delayed(_series_backtest)(k, series[k], dates, cutoffs, run_prophet) for k in keys
    )
    cols = ["sku_id", "warehouse_id", "fold", "date", "model", "actual", "forecast", "lower", "upper"]
    bt = pd.DataFrame([r for c in chunks for r in c], columns=cols)
    print(f"  per-series models done in {time.time() - t0:.0f}s")

    # ---- global LightGBM, one fit per fold across all series
    feats = add_features(df, holidays)
    lgbm_rows = []
    for fold, cutoff in enumerate(cutoffs):
        tr = feats[feats["date"] <= cutoff]
        te = feats[(feats["date"] > cutoff) & (feats["date"] <= cutoff + pd.Timedelta(days=HORIZON))]
        out = lgbm_predict(lgbm_fit(tr), te)
        part = te[["sku_id", "warehouse_id", "date"]].copy()
        part["fold"], part["model"], part["actual"] = fold, "LightGBM", te["demand"].values
        part["forecast"], part["lower"], part["upper"] = out["point"], out["lo"], out["hi"]
        lgbm_rows.append(part[cols])
    bt = pd.concat([bt] + lgbm_rows, ignore_index=True)
    print(f"  LightGBM done in {time.time() - t0:.0f}s")

    # ---- censored-demand check: what if we had trained the champion on sales?
    sales_bias = []
    for fold, cutoff in enumerate(cutoffs):
        n_train = int(np.searchsorted(dates, cutoff, side="right"))
        for k in keys:
            sales_bias.append((series[k][n_train:n_train + HORIZON].sum(),
                               moving_average(sales[k][:n_train], HORIZON).sum(),
                               moving_average(series[k][:n_train], HORIZON).sum()))
    sb = np.array(sales_bias)
    print(f"  Moving average trained on SALES under-forecasts demand by {-(sb[:,1].sum()/sb[:,0].sum()-1):.1%}; "
          f"trained on DEMAND: {-(sb[:,2].sum()/sb[:,0].sum()-1):.1%}")

    train_lookup = {}
    for fold, cutoff in enumerate(cutoffs):
        n_train = int(np.searchsorted(dates, cutoff, side="right"))
        for k in keys:
            train_lookup[(*k, fold)] = series[k][:n_train]
    per_series, overall = _summarise(bt, train_lookup)

    # ---- champion per series: lowest backtest WAPE
    piv = per_series.pivot_table(index=["sku_id", "warehouse_id"], columns="model", values="wape")
    champion = piv.idxmin(axis=1).rename("champion_model").reset_index()
    champion["champion_wape"] = piv.min(axis=1).values
    champion["seasonal_naive_wape"] = piv["SeasonalNaive"].values
    print("\nPortfolio backtest (lower WAPE / MASE is better; bias > 0 = over-forecast):")
    print(overall.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nChampion share:", champion["champion_model"].value_counts(normalize=True).round(3).to_dict())

    # ---- forward 92-day forecast with each series' champion
    print("\nForecasting the next 92 days with each series' champion...")
    final_models = lgbm_fit(feats)
    point_model = final_models["point"]
    lgbm_fwd = _lgbm_forward(df, products, holidays, final_models)

    fwd_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=FORECAST_HORIZON_DAYS, freq="D")
    champ_map = dict(zip(zip(champion["sku_id"], champion["warehouse_id"]), champion["champion_model"]))

    def _forward(k):
        y, model = series[k], champ_map[k]
        h = FORECAST_HORIZON_DAYS
        if model == "SeasonalNaive":
            p = seasonal_naive(y, h); lo = hi = None
        elif model == "MovingAverage":
            p = moving_average(y, h); lo = hi = None
        elif model == "HoltWinters":
            p, lo, hi = holt_winters(y, dates[0], h)
        elif model == "Prophet":
            p, lo, hi = prophet_fc(y, dates[0], h)
        else:
            return []
        p = np.clip(p, 0, None)
        if lo is None:  # empirical 90% band from the last 91 days of seasonal-naive errors
            resid = y[-91:] - np.resize(y[-98:-91], 91) if len(y) > 98 else y - y.mean()
            lo, hi = p + np.quantile(resid, 0.05), p + np.quantile(resid, 0.95)
        return [(*k, d.strftime("%Y-%m-%d"), p[i], max(lo[i], 0), max(hi[i], 0), model) for i, d in enumerate(fwd_dates)]

    fwd_rows = Parallel(n_jobs=n_jobs)(delayed(_forward)(k) for k in keys)
    fwd = pd.DataFrame([r for c in fwd_rows for r in c],
                       columns=["sku_id", "warehouse_id", "date", "forecast_units", "forecast_lower", "forecast_upper", "model_used"])
    lg = lgbm_fwd.merge(champion[champion["champion_model"] == "LightGBM"][["sku_id", "warehouse_id"]])
    lg["date"] = lg["date"].dt.strftime("%Y-%m-%d")
    lg["model_used"] = "LightGBM"
    forecast_df = pd.concat([fwd, lg[fwd.columns]], ignore_index=True).sort_values(["sku_id", "warehouse_id", "date"])

    # ---- outputs (wide per-series table keeps the dashboard schema simple)
    wide = per_series.pivot_table(index=["sku_id", "warehouse_id"], columns="model", values=["wape", "mase"])
    wide.columns = [f"{m}_{model.lower()}" for m, model in wide.columns]
    metrics_df = wide.reset_index().merge(champion, on=["sku_id", "warehouse_id"])
    importance = pd.DataFrame({"feature": FEATURES, "importance": point_model.booster_.feature_importance("gain")})
    importance = importance.sort_values("importance", ascending=False)
    importance["importance_share"] = importance["importance"] / importance["importance"].sum()

    for name, frame in [("demand_forecast", forecast_df), ("forecast_backtest_metrics", metrics_df),
                        ("forecast_model_summary", overall.assign(model=overall["model"].astype(str))),
                        ("forecast_backtest_detail", per_series),
                        ("forecast_feature_importance", importance)]:
        frame.to_sql(name, conn, if_exists="replace", index=False)
        frame.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_forecast_sku_wh ON demand_forecast (sku_id, warehouse_id)")
    conn.commit()
    conn.close()

    print("Top LightGBM features:", importance.head(6)[["feature", "importance_share"]].round(3).to_dict("records"))
    print(f"Forecasting finished in {time.time() - t0:.0f}s")
    return overall


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-prophet", action="store_true", help="skip Prophet (the slowest model)")
    forecast_all(run_prophet=not ap.parse_args().no_prophet)
