WITH unpivoted AS (
    SELECT day_num, 'CA' AS state_id, snap_CA AS is_snap FROM {{ source('m5_raw', 'dim_calendar') }}
    UNION ALL
    SELECT day_num, 'TX' AS state_id, snap_TX AS is_snap FROM {{ source('m5_raw', 'dim_calendar') }}
    UNION ALL
    SELECT day_num, 'WI' AS state_id, snap_WI AS is_snap FROM {{ source('m5_raw', 'dim_calendar') }}
),
markers AS (
    SELECT
        day_num,
        state_id,
        is_snap,
        LAST_VALUE(CASE WHEN is_snap = 1 THEN day_num END IGNORE NULLS) OVER (
            PARTITION BY state_id ORDER BY day_num ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS last_snap_day,
        FIRST_VALUE(CASE WHEN is_snap = 1 THEN day_num END IGNORE NULLS) OVER (
            PARTITION BY state_id ORDER BY day_num ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING
        ) AS next_snap_day
    FROM unpivoted
)
SELECT
    day_num,
    state_id,
    COALESCE(day_num - last_snap_day, 30) AS days_since_snap,
    COALESCE(next_snap_day - day_num, 30) AS days_until_snap
FROM markers
