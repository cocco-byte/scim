-- =====================================================================
-- Stockout event detection
-- A stockout day = demand existed but on-hand inventory could not cover
-- it (lost_sales_units > 0). This query pinpoints every stockout event,
-- how many units of demand were lost, and rolls it up by SKU/warehouse
-- so ops can see who is bleeding the most revenue to unmet demand.
-- =====================================================================

-- 1) Raw stockout events (day-level), cleaned of the null/negative noise
--    that lives in the raw layer.
DROP VIEW IF EXISTS v_stockout_events;
CREATE VIEW v_stockout_events AS
SELECT
    date,
    sku_id,
    warehouse_id,
    on_hand_qty,
    units_sold,
    lost_sales_units
FROM raw_daily_inventory
WHERE lost_sales_units > 0
  AND units_sold IS NOT NULL
  AND units_sold >= 0;

-- 2) SKU x Warehouse stockout summary: frequency, total lost units,
--    estimated lost revenue, using cleaned pricing from raw_products.
SELECT
    e.sku_id,
    e.warehouse_id,
    p.product_name,
    TRIM(p.category)                                  AS category,
    COUNT(*)                                           AS stockout_days,
    SUM(e.lost_sales_units)                            AS total_units_lost,
    ROUND(SUM(e.lost_sales_units) * p.unit_price_usd, 2) AS est_lost_revenue_usd,
    ROUND(
        100.0 * COUNT(*) / (
            SELECT COUNT(DISTINCT date) FROM raw_daily_inventory
        ), 2
    )                                                   AS pct_of_days_out_of_stock
FROM v_stockout_events e
JOIN raw_products p ON p.sku_id = e.sku_id
GROUP BY e.sku_id, e.warehouse_id
ORDER BY est_lost_revenue_usd DESC
LIMIT 25;
