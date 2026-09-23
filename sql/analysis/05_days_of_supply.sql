-- =====================================================================
-- Days of supply at current snapshot vs. trailing 30-day demand, and a
-- quick "at risk" flag where days of supply is already inside the
-- supplier's own lead time (i.e. even ordering today may arrive late).
-- This is the SQL-only precursor to the full safety-stock/reorder-point
-- model computed in src/inventory_optimization.py.
-- =====================================================================

WITH latest_date AS (SELECT MAX(date) AS d FROM raw_daily_inventory),
current_snapshot AS (
    SELECT sku_id, warehouse_id, on_hand_qty
    FROM raw_daily_inventory, latest_date
    WHERE date = latest_date.d AND on_hand_qty IS NOT NULL
),
trailing_demand AS (
    SELECT
        sku_id,
        warehouse_id,
        AVG(CASE WHEN units_sold IS NULL OR units_sold < 0 THEN 0 ELSE units_sold END) AS avg_daily_demand_30d
    FROM raw_daily_inventory, latest_date
    WHERE date > date(latest_date.d, '-30 day')
    GROUP BY sku_id, warehouse_id
)
SELECT
    c.sku_id,
    c.warehouse_id,
    p.product_name,
    TRIM(p.category)                                       AS category,
    c.on_hand_qty,
    ROUND(t.avg_daily_demand_30d, 2)                        AS avg_daily_demand_30d,
    ROUND(c.on_hand_qty / NULLIF(t.avg_daily_demand_30d, 0), 1) AS days_of_supply,
    sup.base_lead_time_days,
    CASE
        WHEN c.on_hand_qty / NULLIF(t.avg_daily_demand_30d, 0) < sup.base_lead_time_days THEN 'AT RISK'
        WHEN c.on_hand_qty / NULLIF(t.avg_daily_demand_30d, 0) < sup.base_lead_time_days * 1.5 THEN 'WATCH'
        ELSE 'OK'
    END AS risk_flag
FROM current_snapshot c
JOIN trailing_demand t ON t.sku_id = c.sku_id AND t.warehouse_id = c.warehouse_id
JOIN raw_products p ON p.sku_id = c.sku_id
JOIN raw_suppliers sup ON sup.supplier_id = p.primary_supplier_id
WHERE t.avg_daily_demand_30d > 0
ORDER BY days_of_supply ASC
LIMIT 30;
