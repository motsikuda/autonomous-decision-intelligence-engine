WITH sales AS (
    SELECT * FROM {{ source('m5_raw', 'fact_sales_stream') }}
),
cal AS (
    SELECT
        day_num,
        CAST(date AS DATE) AS sales_date,
        wm_yr_wk,
        wday,
        month,
        year,
        COALESCE(event_name_1, 'None') AS event_name_1,
        COALESCE(event_type_1, 'None') AS event_type_1,
        CASE WHEN event_name_1 IS NOT NULL OR event_name_2 IS NOT NULL THEN 1 ELSE 0 END AS is_event_day,
        snap_CA,
        snap_TX,
        snap_WI
    FROM {{ source('m5_raw', 'dim_calendar') }}
),
prices AS (
    SELECT store_id, item_id, wm_yr_wk, sell_price
    FROM {{ source('m5_raw', 'dim_prices') }}
),
joined AS (
    SELECT
        s.item_id,
        s.dept_id,
        s.cat_id,
        s.store_id,
        s.state_id,
        s.day_num,
        c.sales_date,
        c.wm_yr_wk,
        c.wday,
        c.month,
        c.year,
        c.event_name_1,
        c.event_type_1,
        c.is_event_day,
        CASE s.state_id
            WHEN 'CA' THEN c.snap_CA
            WHEN 'TX' THEN c.snap_TX
            ELSE c.snap_WI
        END AS is_snap_day,
        p.sell_price,
        s.units_sold,
        ROUND(s.units_sold * p.sell_price, 4) AS gross_revenue
    FROM sales s
    INNER JOIN cal c ON s.day_num = c.day_num
    INNER JOIN prices p
        ON s.store_id = p.store_id
        AND s.item_id = p.item_id
        AND c.wm_yr_wk = p.wm_yr_wk
    WHERE p.sell_price IS NOT NULL
)
SELECT
    *,
    LAG(sell_price, 1) OVER (PARTITION BY store_id, item_id ORDER BY day_num) AS prev_sell_price,
    ROUND(
        (sell_price - LAG(sell_price, 1) OVER (PARTITION BY store_id, item_id ORDER BY day_num))
        / NULLIF(LAG(sell_price, 1) OVER (PARTITION BY store_id, item_id ORDER BY day_num), 0),
        4
    ) AS price_change_pct,
    ROUND(
        1.0 - (sell_price / NULLIF(MAX(sell_price) OVER (
            PARTITION BY store_id, item_id ORDER BY day_num ROWS BETWEEN 90 PRECEDING AND CURRENT ROW
        ), 0)),
        4
    ) AS promo_depth_90d
FROM joined
