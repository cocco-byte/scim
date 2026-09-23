-- =====================================================================
-- Supplier fulfillment: On-Time-In-Full (OTIF) scorecard
--
-- The raw shipment feed mixes four different date string formats
-- (upstream systems each log dates differently) and inconsistent status
-- casing/whitespace -- see src/data_cleaning.py, which normalizes both
-- into clean_shipments. Part 1 below shows what SQL alone can safely
-- do on the raw layer (text normalization, quantity-based fill rate);
-- Part 2 shows the full OTIF metric once dates are normalized.
-- =====================================================================

-- Part 1: raw-layer fill-rate (In-Full only, no date parsing needed)
DROP VIEW IF EXISTS v_raw_fill_rate;
CREATE VIEW v_raw_fill_rate AS
SELECT
    supplier_id,
    UPPER(TRIM(status))                                  AS status_clean,
    quantity_ordered,
    quantity_received,
    CASE WHEN quantity_received >= quantity_ordered THEN 1 ELSE 0 END AS in_full
FROM raw_shipments
WHERE UPPER(TRIM(status)) != 'CANCELLED';

SELECT
    supplier_id,
    COUNT(*)                                    AS shipments,
    ROUND(100.0 * SUM(in_full) / COUNT(*), 1)   AS pct_in_full
FROM v_raw_fill_rate
GROUP BY supplier_id
ORDER BY pct_in_full ASC;

-- Part 2: full OTIF scorecard on the cleaned layer (normalized ISO
-- dates + status), run after src/data_cleaning.py populates
-- clean_shipments.
SELECT
    s.supplier_id,
    sup.supplier_name,
    sup.country,
    COUNT(*)                                              AS total_shipments,
    ROUND(100.0 * SUM(s.is_on_time) / COUNT(*), 1)        AS pct_on_time,
    ROUND(100.0 * SUM(s.is_in_full) / COUNT(*), 1)        AS pct_in_full,
    ROUND(100.0 * SUM(s.is_otif) / COUNT(*), 1)           AS pct_otif,
    ROUND(AVG(sup.base_lead_time_days), 1)                AS avg_quoted_lead_time_days
FROM clean_shipments s
JOIN raw_suppliers sup ON sup.supplier_id = s.supplier_id
WHERE s.status != 'Cancelled'
GROUP BY s.supplier_id
ORDER BY pct_otif ASC;
