WITH distinct_skus AS (
    SELECT DISTINCT
        store_id,
        item_id,
        dept_id,
        cat_id,
        AVG(sell_price) AS avg_sell_price
    FROM {{ ref('stg_sales_enriched') }}
    GROUP BY 1, 2, 3, 4
),
cost_params AS (
    SELECT
        store_id,
        item_id,
        dept_id,
        cat_id,
        ROUND(avg_sell_price, 4) AS avg_sell_price,
        CASE cat_id
            WHEN 'FOODS' THEN 0.28
            WHEN 'HOUSEHOLD' THEN 0.38
            ELSE 0.46
        END AS gross_margin_pct,
        CASE cat_id
            WHEN 'FOODS' THEN 0.12
            WHEN 'HOUSEHOLD' THEN 0.025
            ELSE 0.030
        END AS daily_holding_spoilage_rate
    FROM distinct_skus
)
SELECT
    store_id,
    item_id,
    dept_id,
    cat_id,
    avg_sell_price,
    ROUND(avg_sell_price * (1.0 - gross_margin_pct), 4) AS unit_cost,
    ROUND(avg_sell_price * gross_margin_pct, 4) AS stockout_penalty_cu,
    ROUND((avg_sell_price * (1.0 - gross_margin_pct)) * daily_holding_spoilage_rate, 4) AS holding_cost_ch,
    ROUND(
        (avg_sell_price * gross_margin_pct)
        / NULLIF((avg_sell_price * gross_margin_pct) + ((avg_sell_price * (1.0 - gross_margin_pct)) * daily_holding_spoilage_rate), 0),
        4
    ) AS newsvendor_critical_fractile
FROM cost_params
