-- =====================================================================
-- Inventory turnover ratio (annualized) and Days Inventory Outstanding
-- Turnover = COGS / Average Inventory Value  ==  Units Sold / Avg Units on Hand
-- (unit cost cancels out of both numerator and denominator)
-- DIO (days of inventory outstanding) = 365 / turnover
-- =====================================================================

DROP VIEW IF EXISTS v_clean_inventory;
CREATE VIEW v_clean_inventory AS
SELECT
    date,
    sku_id,
    warehouse_id,
    on_hand_qty,
    -- guard against the null/negative noise living in the raw layer
    CASE WHEN units_sold IS NULL OR units_sold < 0 THEN 0 ELSE units_sold END AS units_sold_clean
FROM raw_daily_inventory
WHERE on_hand_qty IS NOT NULL;

SELECT
    i.sku_id,
    i.warehouse_id,
    p.product_name,
    TRIM(p.category)                          AS category,
    ROUND(AVG(i.on_hand_qty), 1)              AS avg_on_hand_units,
    SUM(i.units_sold_clean)                    AS total_units_sold,
    ROUND(
        SUM(i.units_sold_clean) * 1.0 / NULLIF(AVG(i.on_hand_qty), 0),
        2
    )                                          AS inventory_turnover_ratio,
    ROUND(
        365.0 / NULLIF(SUM(i.units_sold_clean) * 1.0 / NULLIF(AVG(i.on_hand_qty), 0), 0),
        1
    )                                          AS days_inventory_outstanding
FROM v_clean_inventory i
JOIN raw_products p ON p.sku_id = i.sku_id
GROUP BY i.sku_id, i.warehouse_id
HAVING avg_on_hand_units > 0
ORDER BY inventory_turnover_ratio ASC   -- slowest movers first (excess/obsolete stock risk)
LIMIT 25;
