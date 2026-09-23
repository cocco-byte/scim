-- =====================================================================
-- ABC/XYZ inventory classification
--   ABC = classify SKUs by revenue contribution (Pareto analysis)
--         A = top 80% cumulative revenue, B = next 15%, C = last 5%
--   XYZ = classify SKUs by demand predictability (coefficient of
--         variation of daily demand): X = stable (<0.5), Y = variable
--         (0.5-1.0), Z = erratic (>1.0)
-- The 3x3 ABC/XYZ matrix drives differentiated inventory policy:
-- AX items get tight safety stock + frequent review. CZ items get
-- lean/loose control since they're low value AND unpredictable.
-- =====================================================================

DROP VIEW IF EXISTS v_sku_demand_stats;
CREATE VIEW v_sku_demand_stats AS
SELECT
    sku_id,
    AVG(units_sold_clean)                                            AS avg_daily_demand,
    -- population stddev via SQL (SQLite has no built-in STDEV)
    SQRT(AVG(units_sold_clean * units_sold_clean) - AVG(units_sold_clean) * AVG(units_sold_clean)) AS std_daily_demand
FROM (
    SELECT sku_id, CASE WHEN units_sold IS NULL OR units_sold < 0 THEN 0 ELSE units_sold END AS units_sold_clean
    FROM raw_daily_inventory
)
GROUP BY sku_id;

DROP VIEW IF EXISTS v_sku_revenue;
CREATE VIEW v_sku_revenue AS
SELECT
    i.sku_id,
    SUM(CASE WHEN i.units_sold IS NULL OR i.units_sold < 0 THEN 0 ELSE i.units_sold END * p.unit_price_usd) AS total_revenue_usd
FROM raw_daily_inventory i
JOIN raw_products p ON p.sku_id = i.sku_id
GROUP BY i.sku_id;

WITH ranked AS (
    SELECT
        sku_id,
        total_revenue_usd,
        SUM(total_revenue_usd) OVER (ORDER BY total_revenue_usd DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            / SUM(total_revenue_usd) OVER () AS cum_revenue_pct
    FROM v_sku_revenue
),
abc AS (
    SELECT
        sku_id,
        total_revenue_usd,
        CASE
            WHEN cum_revenue_pct <= 0.80 THEN 'A'
            WHEN cum_revenue_pct <= 0.95 THEN 'B'
            ELSE 'C'
        END AS abc_class
    FROM ranked
),
xyz AS (
    SELECT
        sku_id,
        CASE
            WHEN avg_daily_demand = 0 THEN NULL
            WHEN std_daily_demand / avg_daily_demand < 0.5 THEN 'X'
            WHEN std_daily_demand / avg_daily_demand < 1.0 THEN 'Y'
            ELSE 'Z'
        END AS xyz_class,
        ROUND(std_daily_demand / NULLIF(avg_daily_demand, 0), 2) AS demand_cv
    FROM v_sku_demand_stats
)
SELECT
    p.sku_id,
    p.product_name,
    TRIM(p.category)                    AS category,
    ROUND(abc.total_revenue_usd, 0)     AS total_revenue_usd,
    abc.abc_class,
    xyz.xyz_class,
    abc.abc_class || xyz.xyz_class      AS abc_xyz_segment,
    xyz.demand_cv
FROM abc
JOIN xyz ON xyz.sku_id = abc.sku_id
JOIN raw_products p ON p.sku_id = abc.sku_id
ORDER BY abc.total_revenue_usd DESC;
