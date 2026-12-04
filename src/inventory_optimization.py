"""
Inventory optimization: turns cleaned history + demand forecasts into
concrete reorder decisions.

Formulas (standard inventory-theory definitions):
  Safety stock   = z * sigma_LT
                   where sigma_LT = sigma_demand * sqrt(lead_time_days)
                   (demand uncertainty compounded over the supplier's lead time)
  Reorder point  = (avg_daily_demand * lead_time_days) + safety_stock
  EOQ            = sqrt(2 * annual_demand * ordering_cost / (unit_cost * holding_cost_rate))
  Days of supply = on_hand_qty / avg_daily_demand

z is the standard-normal service-level multiplier (e.g. z=1.65 for a 95%
in-stock service level). Higher-value / higher-variability SKUs (per the
ABC/XYZ segment) get a higher target service level -- this is the
differentiated policy an ABC/XYZ matrix is meant to drive.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
PROCESSED_DIR = ROOT / "data" / "processed"

# service level target by ABC class: A-items get tighter stockout risk
# tolerance than C-items (classic differentiated inventory policy)
SERVICE_LEVEL_BY_ABC = {"A": 0.975, "B": 0.95, "C": 0.90}
RECENT_WINDOW_DAYS = 90


def calc_safety_stock(z_score: np.ndarray | float, demand_std: np.ndarray | float, lead_time_days: np.ndarray | float):
    """Safety stock = z * sigma_demand * sqrt(lead_time)."""
    return z_score * demand_std * np.sqrt(lead_time_days)


def calc_reorder_point(avg_daily_demand, lead_time_days, safety_stock):
    """Reorder point = expected demand over lead time + safety buffer."""
    return avg_daily_demand * lead_time_days + safety_stock


def calc_eoq(annual_demand, ordering_cost, unit_cost, holding_cost_rate):
    """Economic Order Quantity minimizing ordering + holding cost."""
    holding_cost_per_unit = unit_cost * holding_cost_rate
    return np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)


def _abc_class(cum_pct: float) -> str:
    if cum_pct <= 0.80:
        return "A"
    if cum_pct <= 0.95:
        return "B"
    return "C"


def compute_abc_classes(conn: sqlite3.Connection) -> pd.DataFrame:
    q = """
    SELECT i.sku_id, SUM(i.units_sold * p.unit_price_usd) AS revenue
    FROM clean_daily_inventory i
    JOIN clean_products p ON p.sku_id = i.sku_id
    GROUP BY i.sku_id
    """
    df = pd.read_sql(q, conn).sort_values("revenue", ascending=False)
    df["cum_pct"] = df["revenue"].cumsum() / df["revenue"].sum()
    df["abc_class"] = df["cum_pct"].map(_abc_class)
    return df[["sku_id", "abc_class"]]


def forecast_lead_time_demand(conn: sqlite3.Connection, positions: pd.DataFrame, lead_time: pd.Series) -> pd.Series:
    """Mean forecast daily demand over each position's next `lead_time` days
    (NaN where no forecast exists, e.g. when forecasting was skipped)."""
    try:
        fc = pd.read_sql("SELECT sku_id, warehouse_id, date, forecast_units FROM demand_forecast", conn)
    except Exception:
        return pd.Series(np.nan, index=positions.index)
    fc = fc.sort_values(["sku_id", "warehouse_id", "date"])
    fc["day"] = fc.groupby(["sku_id", "warehouse_id"]).cumcount() + 1
    lt = positions[["sku_id", "warehouse_id"]].assign(lead_time=np.ceil(lead_time.values).clip(1))
    m = fc.merge(lt, on=["sku_id", "warehouse_id"])
    m = m[m["day"] <= m["lead_time"]]
    mean_fc = m.groupby(["sku_id", "warehouse_id"])["forecast_units"].mean().rename("fc")
    return positions[["sku_id", "warehouse_id"]].merge(mean_fc.reset_index(), how="left")["fc"].set_axis(positions.index)


def build_alerts() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        inv = pd.read_sql("SELECT * FROM clean_daily_inventory", conn)
        inv["date"] = pd.to_datetime(inv["date"])
        products = pd.read_sql("SELECT * FROM clean_products", conn)
        suppliers = pd.read_sql("SELECT * FROM raw_suppliers", conn)
        abc = compute_abc_classes(conn)

        # Demand, not sales: on stocked-out days sales are capped by the empty
        # shelf, so trailing sales would under-state demand for exactly the
        # SKUs that need stock most.
        inv["demand"] = inv["units_sold"] + inv["lost_sales_units"]
        cutoff = inv["date"].max() - pd.Timedelta(days=RECENT_WINDOW_DAYS)
        recent = inv[inv["date"] >= cutoff]
        demand_stats = recent.groupby(["sku_id", "warehouse_id"]).agg(
            hist_daily_demand=("demand", "mean"),
            demand_std=("demand", "std"),
        ).reset_index()
        demand_stats["demand_std"] = demand_stats["demand_std"].fillna(0.0)

        latest_date = inv["date"].max()
        current_stock = inv[inv["date"] == latest_date][["sku_id", "warehouse_id", "on_hand_qty"]]

        df = current_stock.merge(demand_stats, on=["sku_id", "warehouse_id"], how="left")
        df = df.merge(products, on="sku_id", how="left")
        df = df.merge(suppliers[["supplier_id", "base_lead_time_days", "lead_time_std_days", "ordering_cost_usd"]],
                       left_on="primary_supplier_id", right_on="supplier_id", how="left")
        df = df.merge(abc, on="sku_id", how="left")
        df["abc_class"] = df["abc_class"].fillna("C")

        df["service_level"] = df["abc_class"].map(SERVICE_LEVEL_BY_ABC)
        df["z_score"] = norm.ppf(df["service_level"])

        lead_time = df["base_lead_time_days"].astype(float)

        # Expected demand over the coming lead time comes from the forecast
        # (seasonality, holidays, trend), falling back to trailing demand.
        df["avg_daily_demand"] = forecast_lead_time_demand(conn, df, lead_time)
        df["demand_source"] = np.where(df["avg_daily_demand"].notna(), "forecast", "trailing_90d")
        df["avg_daily_demand"] = df["avg_daily_demand"].fillna(df["hist_daily_demand"])
        df["safety_stock_units"] = np.round(calc_safety_stock(df["z_score"], df["demand_std"], lead_time), 1)
        df["reorder_point_units"] = np.round(
            calc_reorder_point(df["avg_daily_demand"], lead_time, df["safety_stock_units"]), 1
        )
        df["days_of_supply"] = np.round(df["on_hand_qty"] / df["avg_daily_demand"].replace(0, np.nan), 1)

        annual_demand = df["avg_daily_demand"] * 365
        df["eoq_units"] = np.round(
            calc_eoq(annual_demand, df["ordering_cost_usd"], df["unit_cost_usd"], df["holding_cost_rate_annual"].replace(0, np.nan)),
            0,
        )

        df["recommended_order_qty"] = np.where(
            df["on_hand_qty"] <= df["reorder_point_units"],
            np.maximum(df["eoq_units"].fillna(0), df["reorder_point_units"] - df["on_hand_qty"]),
            0,
        )
        df["recommended_order_qty"] = np.round(df["recommended_order_qty"], 0)

        def urgency(row):
            if row["on_hand_qty"] <= 0:
                return "CRITICAL - stocked out"
            if row["on_hand_qty"] <= row["safety_stock_units"]:
                return "HIGH - below safety stock"
            if row["on_hand_qty"] <= row["reorder_point_units"]:
                return "MEDIUM - reorder now"
            return "OK"

        df["urgency"] = df.apply(urgency, axis=1)
        df["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")

        out_cols = [
            "sku_id", "warehouse_id", "product_name", "category", "abc_class",
            "on_hand_qty", "avg_daily_demand", "demand_std", "base_lead_time_days",
            "safety_stock_units", "reorder_point_units", "days_of_supply",
            "eoq_units", "recommended_order_qty", "urgency", "demand_source", "generated_at",
        ]
        result = df[out_cols].rename(columns={"base_lead_time_days": "lead_time_days"})
        result = result.sort_values(
            by="urgency", key=lambda s: s.map({"CRITICAL - stocked out": 0, "HIGH - below safety stock": 1, "MEDIUM - reorder now": 2, "OK": 3})
        )

        result.to_sql("reorder_alerts", conn, if_exists="replace", index=False)
        conn.commit()
        result.to_csv(PROCESSED_DIR / "reorder_alerts.csv", index=False)

        n_action = (result["urgency"] != "OK").sum()
        print(f"Reorder alert scan complete: {n_action:,} of {len(result):,} SKU-warehouse positions need action.")
        print(result["urgency"].value_counts().to_string())
        return result
    finally:
        conn.close()


if __name__ == "__main__":
    build_alerts()
