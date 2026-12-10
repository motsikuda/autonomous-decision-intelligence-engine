SELECT
    s.item_id,
    s.dept_id,
    s.cat_id,
    s.store_id,
    s.state_id,
    s.day_num,
    s.sales_date,
    s.wm_yr_wk,
    s.wday,
    s.month,
    s.year,
    s.event_name_1,
    s.event_type_1,
    s.is_event_day,
    s.is_snap_day,
    sp.days_since_snap,
    sp.days_until_snap,
    s.sell_price,
    s.prev_sell_price,
    COALESCE(s.price_change_pct, 0.0) AS price_change_pct,
    COALESCE(s.promo_depth_90d, 0.0) AS promo_depth_90d,
    r.adi_90d,
    r.cv2_90d,
    r.demand_regime,
    e.unit_cost,
    e.stockout_penalty_cu,
    e.holding_cost_ch,
    e.newsvendor_critical_fractile,
    s.units_sold,
    CASE WHEN s.units_sold > 0 THEN 1 ELSE 0 END AS is_nonzero_demand,
    LAG(s.units_sold, 1) OVER w_sku AS lag_1,
    LAG(s.units_sold, 7) OVER w_sku AS lag_7,
    LAG(s.units_sold, 14) OVER w_sku AS lag_14,
    LAG(s.units_sold, 28) OVER w_sku AS lag_28,
    ROUND(AVG(s.units_sold) OVER (PARTITION BY s.store_id, s.item_id ORDER BY s.day_num ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING), 4) AS rmean_7,
    ROUND(AVG(s.units_sold) OVER (PARTITION BY s.store_id, s.item_id ORDER BY s.day_num ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING), 4) AS rmean_28,
    ROUND(COALESCE(STDDEV_SAMP(s.units_sold) OVER (PARTITION BY s.store_id, s.item_id ORDER BY s.day_num ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING), 0.0), 4) AS rstd_28,
    ROUND(AVG(CASE WHEN s.units_sold > 0 THEN 1.0 ELSE 0.0 END) OVER (PARTITION BY s.store_id, s.item_id ORDER BY s.day_num ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING), 4) AS nonzero_rate_28
FROM {{ ref('stg_sales_enriched') }} s
INNER JOIN {{ ref('int_snap_proximity') }} sp
    ON s.day_num = sp.day_num AND s.state_id = sp.state_id
INNER JOIN {{ ref('int_sku_regimes') }} r
    ON s.store_id = r.store_id AND s.item_id = r.item_id AND s.day_num = r.day_num
INNER JOIN {{ ref('mart_unit_economics') }} e
    ON s.store_id = e.store_id AND s.item_id = e.item_id
WINDOW w_sku AS (PARTITION BY s.store_id, s.item_id ORDER BY s.day_num)
