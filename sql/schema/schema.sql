-- Supply Chain & Inventory Optimization -- raw layer schema (SQLite)
-- Mirrors the messy CSVs exactly as they'd land from upstream systems.
-- Cleaning happens downstream (see sql/analysis/*.sql for SQL-side
-- normalization, and src/data_cleaning.py for the Python-side pass).

DROP TABLE IF EXISTS raw_warehouses;
CREATE TABLE raw_warehouses (
    warehouse_id TEXT PRIMARY KEY,
    location     TEXT,
    region       TEXT
);

DROP TABLE IF EXISTS raw_suppliers;
CREATE TABLE raw_suppliers (
    supplier_id         TEXT PRIMARY KEY,
    supplier_name       TEXT,
    country             TEXT,
    base_lead_time_days INTEGER,
    lead_time_std_days  INTEGER,
    reliability_score   REAL,
    ordering_cost_usd   REAL
);

DROP TABLE IF EXISTS raw_products;
CREATE TABLE raw_products (
    sku_id                   TEXT PRIMARY KEY,
    product_name             TEXT,
    category                 TEXT,   -- inconsistent casing/whitespace by design
    unit_cost_usd            REAL,
    unit_price_usd           REAL,
    primary_supplier_id      TEXT REFERENCES raw_suppliers(supplier_id),
    base_daily_demand        REAL,
    holding_cost_rate_annual REAL
);

DROP TABLE IF EXISTS raw_daily_inventory;
CREATE TABLE raw_daily_inventory (
    date              TEXT,   -- ISO date
    sku_id            TEXT REFERENCES raw_products(sku_id),
    warehouse_id      TEXT REFERENCES raw_warehouses(warehouse_id),
    on_hand_qty       REAL,   -- nullable, may contain gaps
    units_sold        REAL,   -- nullable, may contain nulls/negatives/outliers
    lost_sales_units  INTEGER
);

DROP TABLE IF EXISTS raw_shipments;
CREATE TABLE raw_shipments (
    shipment_id           TEXT,
    sku_id                TEXT REFERENCES raw_products(sku_id),
    supplier_id           TEXT REFERENCES raw_suppliers(supplier_id),
    warehouse_id          TEXT REFERENCES raw_warehouses(warehouse_id),
    order_date            TEXT,   -- mixed string formats by design
    promised_date         TEXT,   -- mixed string formats by design
    actual_delivery_date  TEXT,   -- mixed string formats, may be blank
    quantity_ordered      INTEGER,
    quantity_received     INTEGER,
    status                TEXT    -- inconsistent casing/whitespace by design
);

CREATE INDEX idx_inv_sku_wh_date ON raw_daily_inventory (sku_id, warehouse_id, date);
CREATE INDEX idx_inv_date ON raw_daily_inventory (date);
CREATE INDEX idx_shp_sku_wh ON raw_shipments (sku_id, warehouse_id);
CREATE INDEX idx_shp_supplier ON raw_shipments (supplier_id);

-- ---------------------------------------------------------------------
-- Curated layer: populated by src/data_cleaning.py after Python-side
-- cleaning (null handling, outlier treatment, date/text normalization).
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS clean_daily_inventory;
CREATE TABLE clean_daily_inventory (
    date              TEXT,
    sku_id            TEXT,
    warehouse_id      TEXT,
    on_hand_qty       REAL,
    units_sold        REAL,
    lost_sales_units  INTEGER,
    is_stockout       INTEGER,
    was_imputed       INTEGER
);
CREATE INDEX idx_clean_inv_sku_wh_date ON clean_daily_inventory (sku_id, warehouse_id, date);

DROP TABLE IF EXISTS clean_shipments;
CREATE TABLE clean_shipments (
    shipment_id           TEXT,
    sku_id                TEXT,
    supplier_id           TEXT,
    warehouse_id          TEXT,
    order_date            TEXT,
    promised_date         TEXT,
    actual_delivery_date  TEXT,
    quantity_ordered      INTEGER,
    quantity_received     INTEGER,
    status                TEXT,
    is_on_time            INTEGER,
    is_in_full            INTEGER,
    is_otif               INTEGER
);
CREATE INDEX idx_clean_shp_sku_wh ON clean_shipments (sku_id, warehouse_id);

DROP TABLE IF EXISTS clean_products;
CREATE TABLE clean_products (
    sku_id                   TEXT PRIMARY KEY,
    product_name             TEXT,
    category                 TEXT,
    unit_cost_usd            REAL,
    unit_price_usd           REAL,
    primary_supplier_id      TEXT,
    base_daily_demand        REAL,
    holding_cost_rate_annual REAL
);

-- Populated by src/forecasting.py
DROP TABLE IF EXISTS demand_forecast;
CREATE TABLE demand_forecast (
    sku_id           TEXT,
    warehouse_id     TEXT,
    date             TEXT,
    forecast_units   REAL,
    forecast_lower   REAL,
    forecast_upper   REAL,
    model_used       TEXT
);
CREATE INDEX idx_forecast_sku_wh ON demand_forecast (sku_id, warehouse_id);

-- Populated by src/inventory_optimization.py
DROP TABLE IF EXISTS reorder_alerts;
CREATE TABLE reorder_alerts (
    sku_id                TEXT,
    warehouse_id          TEXT,
    product_name          TEXT,
    category              TEXT,
    on_hand_qty           REAL,
    avg_daily_demand      REAL,
    demand_std            REAL,
    lead_time_days        REAL,
    safety_stock_units    REAL,
    reorder_point_units   REAL,
    days_of_supply        REAL,
    eoq_units             REAL,
    recommended_order_qty REAL,
    urgency               TEXT,
    generated_at          TEXT
);
