"""
Synthetic supply-chain data generator.

Simulates ~3.7 years (2023-01-01 -> yesterday) of daily demand, inventory
levels, and inbound supplier shipments across a network of warehouses,
suppliers, and SKUs. The simulation is deterministic (fixed RNG seed) so
the whole pipeline is reproducible.

Realism features baked in on purpose:
  - category-specific seasonality (summer peak for outdoor gear, holiday
    peak for electronics/apparel, back-to-school bump for office supplies)
  - weekday effects, trend, and random promo spikes
  - imperfect (non-optimal) reorder policy driving real stockouts
  - supplier lead-time variability, late deliveries, partial fulfillment,
    and occasional cancelled orders

Data-quality issues injected on top (for the cleaning step to fix):
  - missing values in units_sold / on_hand_qty / actual_delivery_date
  - duplicated rows
  - erratic outlier spikes in recorded sales (fat-finger entries)
  - stray negative quantities
  - inconsistent text casing/whitespace in category & status fields
  - mixed date string formats in shipment records
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = dt.date(2023, 1, 1)
END_DATE = dt.date(2026, 9, 22)  # "yesterday" relative to project date
DATES = pd.date_range(START_DATE, END_DATE, freq="D")
N_DAYS = len(DATES)

CATEGORIES = {
    # name: (annual seasonality peak-month, peak strength, base trend/yr, holiday-sensitive)
    "Electronics & Accessories": (11, 0.55, 0.06, True),
    "Home & Kitchen": (1, 0.15, 0.03, False),
    "Outdoor & Garden": (6, 0.75, 0.02, False),
    "Apparel & Footwear": (9, 0.35, 0.01, True),
    "Health & Personal Care": (3, 0.10, 0.08, False),
    "Office & Stationery": (8, 0.45, 0.00, False),
}

WAREHOUSES = pd.DataFrame(
    [
        ("WH-EAST", "Newark, NJ", "East"),
        ("WH-WEST", "Reno, NV", "West"),
        ("WH-CENTRAL", "Dallas, TX", "Central"),
        ("WH-SOUTH", "Atlanta, GA", "South"),
    ],
    columns=["warehouse_id", "location", "region"],
)

N_SUPPLIERS = 12
supplier_ids = [f"SUP-{i:03d}" for i in range(1, N_SUPPLIERS + 1)]
is_overseas = RNG.random(N_SUPPLIERS) < 0.5
SUPPLIERS = pd.DataFrame(
    {
        "supplier_id": supplier_ids,
        "supplier_name": [f"{'Global' if os_ else 'National'} Supply Co. {i+1}" for i, os_ in enumerate(is_overseas)],
        "country": np.where(is_overseas, RNG.choice(["China", "Vietnam", "Germany", "Mexico"], N_SUPPLIERS), "USA"),
        "base_lead_time_days": np.where(is_overseas, RNG.integers(21, 45, N_SUPPLIERS), RNG.integers(3, 9, N_SUPPLIERS)),
        "lead_time_std_days": np.where(is_overseas, RNG.integers(4, 10, N_SUPPLIERS), RNG.integers(1, 3, N_SUPPLIERS)),
        "reliability_score": np.round(np.where(is_overseas, RNG.uniform(0.75, 0.93, N_SUPPLIERS), RNG.uniform(0.88, 0.99, N_SUPPLIERS)), 3),
        "ordering_cost_usd": np.round(RNG.uniform(40, 160, N_SUPPLIERS), 2),
    }
)

N_SKUS = 150
sku_ids = [f"SKU-{i:05d}" for i in range(1, N_SKUS + 1)]
cat_names = list(CATEGORIES.keys())
sku_category = RNG.choice(cat_names, N_SKUS)
sku_supplier = RNG.choice(supplier_ids, N_SKUS)
unit_cost = np.round(RNG.lognormal(mean=3.0, sigma=0.9, size=N_SKUS).clip(2, 600), 2)
markup = RNG.uniform(1.3, 2.6, N_SKUS)
base_daily_demand = np.round(RNG.lognormal(mean=2.2, sigma=0.9, size=N_SKUS).clip(1, 150), 1)

ADJ = ["Pro", "Max", "Lite", "Classic", "Compact", "Deluxe", "Eco", "Ultra", "Prime", "Flex"]
NOUN_BY_CAT = {
    "Electronics & Accessories": ["Charger", "Earbuds", "Power Bank", "USB Hub", "Webcam", "Speaker"],
    "Home & Kitchen": ["Blender", "Cookware Set", "Storage Bin", "Knife Set", "Air Fryer", "Mug Set"],
    "Outdoor & Garden": ["Garden Hose", "Patio Chair", "Grill Tool Set", "Planter", "Sprinkler", "Tent"],
    "Apparel & Footwear": ["Running Shoe", "Hoodie", "Backpack", "Jacket", "Sneaker", "Cap"],
    "Health & Personal Care": ["Vitamin Pack", "Electric Toothbrush", "Massager", "Skincare Kit", "Thermometer"],
    "Office & Stationery": ["Notebook Set", "Desk Organizer", "Whiteboard", "Pen Pack", "Binder", "Monitor Stand"],
}
sku_name = [f"{RNG.choice(ADJ)} {RNG.choice(NOUN_BY_CAT[c])}" for c in sku_category]

# assign each SKU to 1-3 warehouses
warehouse_list = WAREHOUSES["warehouse_id"].tolist()
sku_warehouses = []
for _ in range(N_SKUS):
    k = RNG.choice([1, 2, 3], p=[0.3, 0.45, 0.25])
    sku_warehouses.append(list(RNG.choice(warehouse_list, size=k, replace=False)))

products = pd.DataFrame(
    {
        "sku_id": sku_ids,
        "product_name": sku_name,
        "category": sku_category,
        "unit_cost_usd": unit_cost,
        "unit_price_usd": np.round(unit_cost * markup, 2),
        "primary_supplier_id": sku_supplier,
        "base_daily_demand": base_daily_demand,
        "holding_cost_rate_annual": 0.22,
    }
)

print(f"Simulating {N_DAYS} days across {sum(len(w) for w in sku_warehouses)} SKU-warehouse pairs...")

doy = np.array([d.dayofyear for d in DATES])
dow = np.array([d.dayofweek for d in DATES])  # 0=Mon
weekday_multiplier = np.where(dow >= 5, 1.15, 0.95)  # weekend bump for consumer goods

inventory_rows = []
shipment_rows = []
shipment_id_counter = 1

lead_time_map = SUPPLIERS.set_index("supplier_id")[["base_lead_time_days", "lead_time_std_days", "reliability_score"]]
ordering_cost_map = SUPPLIERS.set_index("supplier_id")["ordering_cost_usd"]

for idx in range(N_SKUS):
    sku = sku_ids[idx]
    cat = sku_category[idx]
    peak_month, peak_strength, trend_per_year, holiday_sensitive = CATEGORIES[cat]
    base = base_daily_demand[idx]
    supplier = sku_supplier[idx]
    base_lt, lt_std, reliability = lead_time_map.loc[supplier]

    # seasonality: cosine curve peaking at peak_month, plus mild trend, plus noise
    peak_doy = peak_month * 30.4
    seasonal = 1 + peak_strength * np.cos(2 * np.pi * (doy - peak_doy) / 365.25)
    trend = 1 + trend_per_year * (np.arange(N_DAYS) / 365.25)
    holiday_boost = np.ones(N_DAYS)
    if holiday_sensitive:
        for d_i, d in enumerate(DATES):
            if d.month == 11 and d.day >= 20:
                holiday_boost[d_i] = 2.4
            elif d.month == 12 and d.day <= 24:
                holiday_boost[d_i] = 2.9
    mean_demand = base * seasonal * trend * weekday_multiplier * holiday_boost
    mean_demand = np.clip(mean_demand, 0.1, None)

    # promo spikes: ~1.2% of days get a 1.8-3x bump (kept as legitimate signal)
    promo_days = RNG.random(N_DAYS) < 0.012
    mean_demand = np.where(promo_days, mean_demand * RNG.uniform(1.8, 3.0, N_DAYS), mean_demand)

    raw_demand = RNG.poisson(mean_demand).astype(float)

    for wh in sku_warehouses[idx]:
        wh_share = RNG.uniform(0.5, 1.0)  # this warehouse's slice of total SKU demand
        demand_series = np.round(raw_demand * wh_share / len(sku_warehouses[idx]) * len(sku_warehouses[idx]) ** 0.4).astype(int)
        demand_series = np.clip(demand_series, 0, None)

        # --- inventory + reorder simulation (imperfect real-world policy) ---
        avg_d = demand_series[:90].mean() if demand_series[:90].mean() > 0 else base
        review_period = int(RNG.integers(10, 21))
        order_up_to = avg_d * (base_lt + review_period) * RNG.uniform(1.1, 1.5)
        on_hand = int(order_up_to * RNG.uniform(0.8, 1.2))
        pending_orders: list[tuple[int, int]] = []  # (arrival_day_index, qty)
        days_since_review = int(RNG.integers(0, review_period))

        for day_i in range(N_DAYS):
            arrivals = [q for (arr, q) in pending_orders if arr == day_i]
            if arrivals:
                on_hand += sum(arrivals)
                pending_orders = [(arr, q) for (arr, q) in pending_orders if arr != day_i]

            d_today = int(demand_series[day_i])
            sold = min(d_today, on_hand)
            lost = d_today - sold
            on_hand -= sold

            inventory_rows.append((DATES[day_i], sku, wh, on_hand, sold, lost))

            days_since_review += 1
            if days_since_review >= review_period:
                days_since_review = 0
                inbound_qty = sum(q for (arr, q) in pending_orders)
                position = on_hand + inbound_qty
                target = avg_d * (base_lt + review_period) * RNG.uniform(1.1, 1.5)
                order_qty = max(0, int(round(target - position)))
                if order_qty > 0 and day_i < N_DAYS - 1:
                    lead = max(1, int(round(RNG.normal(base_lt, lt_std))))
                    late = RNG.random() > reliability
                    if late:
                        lead += int(RNG.integers(3, 15))
                    arrival_day = day_i + lead
                    cancelled = RNG.random() < 0.02
                    partial = RNG.random() < 0.10
                    qty_received = 0 if cancelled else (int(order_qty * RNG.uniform(0.65, 0.95)) if partial else order_qty)
                    status = "Cancelled" if cancelled else ("Partial" if partial else "Delivered")
                    order_date = DATES[day_i]
                    promised_date = order_date + pd.Timedelta(days=base_lt)
                    actual_date = order_date + pd.Timedelta(days=lead) if not cancelled else pd.NaT
                    shipment_rows.append(
                        (
                            f"SHP-{shipment_id_counter:06d}",
                            sku,
                            supplier,
                            wh,
                            order_date,
                            promised_date,
                            actual_date,
                            order_qty,
                            qty_received,
                            status,
                        )
                    )
                    shipment_id_counter += 1
                    if arrival_day < N_DAYS and qty_received > 0:
                        pending_orders.append((arrival_day, qty_received))

print(f"Generated {len(inventory_rows):,} inventory rows and {len(shipment_rows):,} shipment rows.")

daily_inventory = pd.DataFrame(
    inventory_rows, columns=["date", "sku_id", "warehouse_id", "on_hand_qty", "units_sold", "lost_sales_units"]
)
shipments = pd.DataFrame(
    shipment_rows,
    columns=[
        "shipment_id",
        "sku_id",
        "supplier_id",
        "warehouse_id",
        "order_date",
        "promised_date",
        "actual_delivery_date",
        "quantity_ordered",
        "quantity_received",
        "status",
    ],
)

# ---------------------------------------------------------------------------
# Inject data-quality issues (on purpose) for the cleaning stage to resolve
# ---------------------------------------------------------------------------
n_inv = len(daily_inventory)

null_sold_idx = RNG.choice(n_inv, size=int(n_inv * 0.015), replace=False)
daily_inventory.loc[null_sold_idx, "units_sold"] = np.nan

null_onhand_idx = RNG.choice(n_inv, size=int(n_inv * 0.01), replace=False)
daily_inventory.loc[null_onhand_idx, "on_hand_qty"] = np.nan

outlier_idx = RNG.choice(n_inv, size=int(n_inv * 0.002), replace=False)
daily_inventory.loc[outlier_idx, "units_sold"] = daily_inventory.loc[outlier_idx, "units_sold"].fillna(5) * RNG.uniform(
    8, 20, len(outlier_idx)
)

negative_idx = RNG.choice(n_inv, size=int(n_inv * 0.001), replace=False)
daily_inventory.loc[negative_idx, "units_sold"] = -daily_inventory.loc[negative_idx, "units_sold"].fillna(3).abs()

dup_idx = RNG.choice(n_inv, size=int(n_inv * 0.004), replace=False)
daily_inventory = pd.concat([daily_inventory, daily_inventory.loc[dup_idx]], ignore_index=True)

# products: messy category casing/whitespace on a subset
prod_dirty_idx = RNG.choice(N_SKUS, size=int(N_SKUS * 0.08), replace=False)

def _mess_up_text(s):
    variant = RNG.integers(0, 3)
    if variant == 0:
        return f"  {s.upper()}  "
    elif variant == 1:
        return s.lower()
    return f" {s} "

products.loc[prod_dirty_idx, "category"] = products.loc[prod_dirty_idx, "category"].map(_mess_up_text)

# shipments: nulls, duplicates, mixed date formats, messy status text
n_shp = len(shipments)
null_delivery_idx = RNG.choice(n_shp, size=int(n_shp * 0.02), replace=False)
shipments.loc[null_delivery_idx, "actual_delivery_date"] = pd.NaT

dup_shp_idx = RNG.choice(n_shp, size=int(n_shp * 0.003), replace=False)
shipments = pd.concat([shipments, shipments.loc[dup_shp_idx]], ignore_index=True)

status_dirty_idx = RNG.choice(len(shipments), size=int(len(shipments) * 0.06), replace=False)
shipments.loc[status_dirty_idx, "status"] = shipments.loc[status_dirty_idx, "status"].map(_mess_up_text)

# write out: dates as mixed-format strings for a slice of shipments to
# simulate multiple upstream systems feeding the same table
shipments["order_date"] = pd.to_datetime(shipments["order_date"])
shipments["promised_date"] = pd.to_datetime(shipments["promised_date"])
shipments["actual_delivery_date"] = pd.to_datetime(shipments["actual_delivery_date"])


def _format_date_mixed(d, fmt_choice):
    if pd.isna(d):
        return ""
    if fmt_choice == 0:
        return d.strftime("%Y-%m-%d")
    elif fmt_choice == 1:
        return d.strftime("%m/%d/%Y")
    elif fmt_choice == 2:
        return d.strftime("%d-%b-%Y")
    return d.strftime("%Y-%m-%dT%H:%M:%S")


fmt_choices = RNG.integers(0, 4, len(shipments))
for col in ["order_date", "promised_date", "actual_delivery_date"]:
    shipments[col] = [
        _format_date_mixed(d, fc) for d, fc in zip(shipments[col], fmt_choices)
    ]

# ---------------------------------------------------------------------------
# Persist raw (messy) CSVs
# ---------------------------------------------------------------------------
WAREHOUSES.to_csv(DATA_DIR / "warehouses.csv", index=False)
SUPPLIERS.to_csv(DATA_DIR / "suppliers.csv", index=False)
products.to_csv(DATA_DIR / "products.csv", index=False)
daily_inventory.to_csv(DATA_DIR / "daily_inventory.csv", index=False)
shipments.to_csv(DATA_DIR / "shipments.csv", index=False)

print("Raw data written to", DATA_DIR)
for f in ["warehouses.csv", "suppliers.csv", "products.csv", "daily_inventory.csv", "shipments.csv"]:
    print(" -", f, f"({(DATA_DIR / f).stat().st_size / 1e6:.2f} MB)")
