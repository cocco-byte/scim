"""
Python-side cleaning pass.

SQL (see sql/analysis/) handles what SQL is good at: text normalization
with TRIM/UPPER, simple null guards, aggregation. This module handles
what needs more than SQL alone: robust multi-format date parsing,
statistical outlier detection (IQR), gap-aware imputation, and
dedup/validation logic -- then writes curated tables back into the
same SQLite warehouse for the SQL layer (and the dashboard) to consume.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def clean_products(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM raw_products", conn)
    df["category"] = df["category"].str.strip().str.title()
    # a few category variants collapse to the same canonical label after
    # trim+title-case (e.g. " outdoor & garden " -> "Outdoor & Garden")
    return df


def clean_daily_inventory(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM raw_daily_inventory", conn)
    before = len(df)

    df = df.drop_duplicates()
    dupes_removed = before - len(df)

    # negative units_sold are data-entry errors in this domain (no
    # returns modeled) -> treat as erroneous, not signal
    df.loc[df["units_sold"] < 0, "units_sold"] = np.nan

    # outlier detection via IQR per SKU (fat-finger spikes), computed on
    # non-null values only
    def cap_outliers(group: pd.Series) -> pd.Series:
        q1, q3 = group.quantile([0.25, 0.75])
        iqr = q3 - q1
        upper = q3 + 3 * iqr if iqr > 0 else group.max()
        return group.clip(upper=upper)

    df["units_sold"] = df.groupby("sku_id")["units_sold"].transform(cap_outliers)

    # impute remaining nulls with each SKU/warehouse's 7-day rolling
    # median (falls back to SKU-level median, then 0)
    df = df.sort_values(["sku_id", "warehouse_id", "date"]).reset_index(drop=True)
    df["was_imputed"] = (df["units_sold"].isna() | df["on_hand_qty"].isna()).astype(int)

    grp = df.groupby(["sku_id", "warehouse_id"])
    rolling_median = grp["units_sold"].transform(
        lambda s: s.rolling(7, min_periods=1, center=True).median()
    )
    df["units_sold"] = df["units_sold"].fillna(rolling_median)
    df["on_hand_qty"] = grp["on_hand_qty"].transform(lambda s: s.interpolate(limit_direction="both"))

    sku_median = df.groupby("sku_id")["units_sold"].transform("median")
    df["units_sold"] = df["units_sold"].fillna(sku_median).fillna(0)
    df["on_hand_qty"] = df["on_hand_qty"].fillna(0)

    df["is_stockout"] = (df["lost_sales_units"] > 0).astype(int)
    df["units_sold"] = df["units_sold"].round(2)

    print(f"  daily_inventory: removed {dupes_removed:,} duplicate rows, "
          f"imputed {int(df['was_imputed'].sum()):,} rows with missing values")
    return df[["date", "sku_id", "warehouse_id", "on_hand_qty", "units_sold", "lost_sales_units", "is_stockout", "was_imputed"]]


def _parse_mixed_date(series: pd.Series) -> pd.Series:
    """Upstream feeds mix ISO, MM/DD/YYYY, DD-Mon-YYYY, and ISO-with-time
    formats in the same column. pandas' general parser handles all four
    without per-format branching, but we validate the result below."""
    # format="mixed" parses each value independently instead of pandas'
    # default of inferring one format from the first value and coercing
    # every non-matching row to NaT
    return pd.to_datetime(series.replace("", np.nan), errors="coerce", format="mixed")


def clean_shipments(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM raw_shipments", conn)
    before = len(df)
    df = df.drop_duplicates()
    dupes_removed = before - len(df)

    df["status"] = df["status"].str.strip().str.title()
    for col in ["order_date", "promised_date", "actual_delivery_date"]:
        df[col] = _parse_mixed_date(df[col])

    unparsed = df["order_date"].isna().sum()
    if unparsed:
        print(f"  WARNING: {unparsed} shipment order_date values could not be parsed")

    delivered_mask = df["status"].isin(["Delivered", "Partial"])
    df["is_on_time"] = 0
    df.loc[delivered_mask, "is_on_time"] = (
        df.loc[delivered_mask, "actual_delivery_date"] <= df.loc[delivered_mask, "promised_date"]
    ).astype(int)
    df["is_in_full"] = 0
    df.loc[delivered_mask, "is_in_full"] = (
        df.loc[delivered_mask, "quantity_received"] >= df.loc[delivered_mask, "quantity_ordered"]
    ).astype(int)
    df["is_otif"] = df["is_on_time"] & df["is_in_full"]

    for col in ["order_date", "promised_date", "actual_delivery_date"]:
        df[col] = df[col].dt.strftime("%Y-%m-%d")

    print(f"  shipments: removed {dupes_removed:,} duplicate rows, normalized 4 mixed date formats -> ISO-8601")
    return df


def run() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        print("Cleaning products...")
        products = clean_products(conn)
        print("Cleaning daily inventory...")
        inventory = clean_daily_inventory(conn)
        print("Cleaning shipments...")
        shipments = clean_shipments(conn)

        products.to_sql("clean_products", conn, if_exists="replace", index=False)
        inventory.to_sql("clean_daily_inventory", conn, if_exists="replace", index=False)
        shipments.to_sql("clean_shipments", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_clean_inv_sku_wh_date ON clean_daily_inventory (sku_id, warehouse_id, date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_clean_shp_sku_wh ON clean_shipments (sku_id, warehouse_id)")
        conn.commit()

        inventory.to_csv(PROCESSED_DIR / "clean_daily_inventory.csv", index=False)
        shipments.to_csv(PROCESSED_DIR / "clean_shipments.csv", index=False)
        products.to_csv(PROCESSED_DIR / "clean_products.csv", index=False)
        print("Curated tables written to DB + data/processed/.")
    finally:
        conn.close()


if __name__ == "__main__":
    run()
