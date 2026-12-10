WITH trailing_stats AS (
    SELECT
        store_id,
        item_id,
        day_num,
        COUNT(units_sold) OVER w90 AS obs_days,
        SUM(CASE WHEN units_sold > 0 THEN 1 ELSE 0 END) OVER w90 AS nonzero_days,
        AVG(CASE WHEN units_sold > 0 THEN CAST(units_sold AS DOUBLE) END) OVER w90 AS mean_pos_demand,
        STDDEV_SAMP(CASE WHEN units_sold > 0 THEN CAST(units_sold AS DOUBLE) END) OVER w90 AS std_pos_demand
    FROM {{ ref('stg_sales_enriched') }}
    WINDOW w90 AS (PARTITION BY store_id, item_id ORDER BY day_num ROWS BETWEEN 90 PRECEDING AND 1 PRECEDING)
),
metrics AS (
    SELECT
        store_id,
        item_id,
        day_num,
        ROUND(CAST(obs_days AS DOUBLE) / NULLIF(nonzero_days, 0), 4) AS adi_90d,
        ROUND(POWER(COALESCE(std_pos_demand, 0) / NULLIF(mean_pos_demand, 0), 2), 4) AS cv2_90d
    FROM trailing_stats
)
SELECT
    store_id,
    item_id,
    day_num,
    COALESCE(adi_90d, 90.0) AS adi_90d,
    COALESCE(cv2_90d, 0.0) AS cv2_90d,
    CASE
        WHEN adi_90d IS NULL OR adi_90d >= 1.32 AND COALESCE(cv2_90d, 0) >= 0.49 THEN 'Lumpy'
        WHEN adi_90d >= 1.32 AND COALESCE(cv2_90d, 0) < 0.49 THEN 'Intermittent'
        WHEN adi_90d < 1.32 AND COALESCE(cv2_90d, 0) >= 0.49 THEN 'Erratic'
        ELSE 'Smooth'
    END AS demand_regime
FROM metrics
