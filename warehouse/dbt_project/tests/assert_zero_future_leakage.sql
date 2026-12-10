WITH ordered AS (
    SELECT
        store_id,
        item_id,
        day_num,
        units_sold,
        lag_1,
        rmean_7,
        ROW_NUMBER() OVER (PARTITION BY store_id, item_id ORDER BY day_num) AS rn,
        AVG(units_sold) OVER (
            PARTITION BY store_id, item_id ORDER BY day_num ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS check_rmean_7
    FROM {{ ref('mart_demand_features') }}
    WHERE store_id = 'CA_1' AND item_id = 'FOODS_3_090'
)
SELECT *
FROM ordered
WHERE (rn = 1 AND (lag_1 IS NOT NULL OR rmean_7 IS NOT NULL))
   OR (rn > 7 AND ABS(rmean_7 - ROUND(check_rmean_7, 4)) > 0.001)
