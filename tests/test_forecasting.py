import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    HORIZON, LAGS, N_FOLDS, add_features, bias, coverage, fold_cutoffs, mase,
    moving_average, seasonal_naive, wape,
)
from src.inventory_optimization import forecast_lead_time_demand


# ---------------------------------------------------------------- metrics
def test_wape_is_total_abs_error_over_total_actual():
    assert wape([10, 0, 10], [8, 1, 13]) == pytest.approx((2 + 1 + 3) / 20)


def test_wape_handles_zero_actual_days_unlike_mape():
    # a day with actual = 0 would make MAPE infinite; WAPE stays finite
    assert np.isfinite(wape([0, 5], [1, 5]))


def test_bias_sign_means_over_forecast():
    assert bias([10, 10], [12, 12]) == pytest.approx(0.2)
    assert bias([10, 10], [8, 8]) == pytest.approx(-0.2)


def test_mase_equals_one_for_seasonal_naive_on_a_repeating_pattern_plus_constant_error():
    train = np.tile([1, 2, 3, 4, 5, 6, 7], 4) + np.arange(28)  # seasonal-naive in-sample MAE = 7
    assert mase(actual=[0, 0], pred=[7, 7], train=train) == pytest.approx(1.0)


def test_coverage_counts_actuals_inside_band():
    assert coverage([1, 5, 10], [0, 0, 0], [2, 6, 6]) == pytest.approx(2 / 3)


# ---------------------------------------------------------------- baselines
def test_seasonal_naive_repeats_last_week():
    train = np.arange(14, dtype=float)
    np.testing.assert_array_equal(seasonal_naive(train, 10), [7, 8, 9, 10, 11, 12, 13, 7, 8, 9])


def test_moving_average_is_flat_trailing_mean():
    fc = moving_average(np.r_[np.zeros(30), np.full(28, 4.0)], 5)
    np.testing.assert_array_equal(fc, np.full(5, 4.0))


# ---------------------------------------------------------------- backtest design
def test_fold_cutoffs_tile_the_last_n_folds_without_overlap():
    last = pd.Timestamp("2026-09-22")
    cuts = fold_cutoffs(last)
    assert len(cuts) == N_FOLDS
    assert all((b - a).days == HORIZON for a, b in zip(cuts, cuts[1:]))
    assert cuts[-1] + pd.Timedelta(days=HORIZON) == last  # final fold ends on the last day of data


def _toy_panel(n_days=500):
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for sku in ["A", "B"]:
        rows.append(pd.DataFrame({"sku_id": sku, "warehouse_id": "W", "date": dates,
                                  "demand": np.random.default_rng(0).poisson(5, n_days).astype(float),
                                  "category": "C", "unit_price_usd": 9.99}))
    return pd.concat(rows, ignore_index=True)


def test_features_never_see_the_forecast_horizon():
    """Changing demand inside the next HORIZON days must not change any feature
    on those days -- i.e. no leakage from the period being forecast."""
    df = _toy_panel()
    cutoff = df["date"].min() + pd.Timedelta(days=400)
    horizon = (df["date"] > cutoff) & (df["date"] <= cutoff + pd.Timedelta(days=HORIZON))
    holidays = {pd.Timestamp("2024-12-25"), pd.Timestamp("2025-01-01")}

    base = add_features(df, holidays)
    tampered = df.copy()
    tampered.loc[horizon, "demand"] = 1e6
    changed = add_features(tampered, holidays)

    feat_cols = [c for c in base.columns if c.startswith(("lag_", "roll_"))]
    pd.testing.assert_frame_equal(base.loc[horizon, feat_cols], changed.loc[horizon, feat_cols])
    assert min(LAGS) >= HORIZON


def test_lag_features_do_not_cross_series():
    f = add_features(_toy_panel(), set())
    first_b = f[f["sku_id"] == "B"].iloc[0]
    assert np.isnan(first_b["lag_28"])  # B's first row must not borrow A's history


# ---------------------------------------------------------------- forecast -> reorder point
def test_lead_time_demand_uses_only_the_first_lead_time_days_of_forecast():
    conn = sqlite3.connect(":memory:")
    fc = pd.DataFrame({"sku_id": "A", "warehouse_id": "W",
                       "date": pd.date_range("2026-01-01", periods=10).strftime("%Y-%m-%d"),
                       "forecast_units": [2, 2, 2, 10, 10, 10, 10, 10, 10, 10]})
    fc.to_sql("demand_forecast", conn, index=False)
    pos = pd.DataFrame({"sku_id": ["A", "Z"], "warehouse_id": ["W", "W"]})
    out = forecast_lead_time_demand(conn, pos, pd.Series([3.0, 3.0]))
    assert out.iloc[0] == pytest.approx(2.0)
    assert np.isnan(out.iloc[1])  # no forecast -> caller falls back to trailing demand
