"""Unit tests for the cleaning logic in src/data_cleaning.py.

These operate on small, hand-built frames (not the full simulated
dataset) so they run in well under a second and pin down exact
expected behavior for each cleaning rule.
"""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import clean_daily_inventory, clean_shipments, _parse_mixed_date


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


def test_negative_units_sold_treated_as_missing(conn):
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "sku_id": ["SKU-1"] * 3,
            "warehouse_id": ["WH-1"] * 3,
            "on_hand_qty": [10, 10, 10],
            "units_sold": [5, -3, 4],
            "lost_sales_units": [0, 0, 0],
        }
    )
    df.to_sql("raw_daily_inventory", conn, index=False)
    result = clean_daily_inventory(conn)
    assert (result["units_sold"] >= 0).all()


def test_duplicate_rows_removed(conn):
    row = {
        "date": "2024-01-01", "sku_id": "SKU-1", "warehouse_id": "WH-1",
        "on_hand_qty": 10, "units_sold": 5, "lost_sales_units": 0,
    }
    df = pd.DataFrame([row, row, row])
    df.to_sql("raw_daily_inventory", conn, index=False)
    result = clean_daily_inventory(conn)
    assert len(result) == 1


def test_outlier_spike_capped(conn):
    normal = [3, 4, 5, 4, 3, 5, 4] * 10
    dates = pd.date_range("2024-01-01", periods=len(normal) + 1)
    units_sold = normal + [500]  # obvious fat-finger spike
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sku_id": ["SKU-1"] * len(units_sold),
            "warehouse_id": ["WH-1"] * len(units_sold),
            "on_hand_qty": [50] * len(units_sold),
            "units_sold": units_sold,
            "lost_sales_units": [0] * len(units_sold),
        }
    )
    df.to_sql("raw_daily_inventory", conn, index=False)
    result = clean_daily_inventory(conn)
    assert result["units_sold"].max() < 100


def test_missing_units_sold_is_imputed_not_dropped(conn):
    dates = pd.date_range("2024-01-01", periods=10)
    units_sold = [5, 5, np.nan, 5, 5, 5, 5, 5, 5, 5]
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "sku_id": ["SKU-1"] * 10,
            "warehouse_id": ["WH-1"] * 10,
            "on_hand_qty": [50] * 10,
            "units_sold": units_sold,
            "lost_sales_units": [0] * 10,
        }
    )
    df.to_sql("raw_daily_inventory", conn, index=False)
    result = clean_daily_inventory(conn)
    assert len(result) == 10
    assert result["units_sold"].isna().sum() == 0
    assert result.loc[result["was_imputed"] == 1, "units_sold"].iloc[0] == pytest.approx(5, abs=1)


def test_stockout_flag_matches_lost_sales(conn):
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "sku_id": ["SKU-1"] * 2,
            "warehouse_id": ["WH-1"] * 2,
            "on_hand_qty": [0, 10],
            "units_sold": [5, 5],
            "lost_sales_units": [3, 0],
        }
    )
    df.to_sql("raw_daily_inventory", conn, index=False)
    result = clean_daily_inventory(conn)
    result = result.sort_values("date")
    assert result["is_stockout"].tolist() == [1, 0]


def test_parse_mixed_date_formats():
    raw = pd.Series(["2024-03-01", "03/15/2024", "20-Apr-2024", "2024-05-01T00:00:00", ""])
    parsed = _parse_mixed_date(raw)
    assert parsed.notna().sum() == 4
    assert parsed.iloc[0] == pd.Timestamp("2024-03-01")
    assert parsed.iloc[1] == pd.Timestamp("2024-03-15")
    assert parsed.iloc[2] == pd.Timestamp("2024-04-20")
    assert pd.isna(parsed.iloc[4])


def test_otif_requires_both_on_time_and_in_full(conn):
    df = pd.DataFrame(
        {
            "shipment_id": ["S1", "S2", "S3", "S4"],
            "sku_id": ["SKU-1"] * 4,
            "supplier_id": ["SUP-1"] * 4,
            "warehouse_id": ["WH-1"] * 4,
            "order_date": ["2024-01-01"] * 4,
            "promised_date": ["2024-01-10", "2024-01-10", "2024-01-10", "2024-01-10"],
            "actual_delivery_date": ["2024-01-09", "2024-01-15", "2024-01-09", "2024-01-15"],
            "quantity_ordered": [100, 100, 100, 100],
            "quantity_received": [100, 100, 80, 80],
            "status": ["Delivered", "Delivered", "Partial", "Delivered"],
        }
    )
    df.to_sql("raw_shipments", conn, index=False)
    result = clean_shipments(conn).set_index("shipment_id")
    assert result.loc["S1", "is_otif"] == 1   # on time + in full
    assert result.loc["S2", "is_otif"] == 0   # in full but late
    assert result.loc["S3", "is_otif"] == 0   # on time but short
    assert result.loc["S4", "is_otif"] == 0   # neither
