from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import LinearDML

CONFOUNDER_COLS = [
    "rmean_7",
    "rmean_28",
    "rstd_28",
    "nonzero_rate_28",
    "is_snap_day",
    "days_since_snap",
    "days_until_snap",
    "is_event_day",
    "wday",
    "month",
]


def estimate_causal_elasticity(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
    sample_rows: int = 200000,
    max_train_day: int = 1913,
) -> pd.DataFrame:
    con = duckdb.connect(str(db_path))
    try:
        half = sample_rows // 2
        query = f"""
            WITH price_shocks AS (
                SELECT cat_id, dept_id, demand_regime, sell_price, prev_sell_price, units_sold,
                {", ".join(CONFOUNDER_COLS)}
                FROM main_gold.mart_demand_features
                WHERE day_num <= {max_train_day} AND prev_sell_price > 0 AND rmean_28 IS NOT NULL
                AND ABS(price_change_pct) > 0.005
                USING SAMPLE {half} ROWS (reservoir, 42)
            ),
            baseline_days AS (
                SELECT cat_id, dept_id, demand_regime, sell_price, prev_sell_price, units_sold,
                {", ".join(CONFOUNDER_COLS)}
                FROM main_gold.mart_demand_features
                WHERE day_num <= {max_train_day} AND prev_sell_price > 0 AND rmean_28 IS NOT NULL
                AND ABS(price_change_pct) <= 0.005
                USING SAMPLE {half} ROWS (reservoir, 42)
            )
            SELECT * FROM price_shocks UNION ALL SELECT * FROM baseline_days
        """
        df = con.execute(query).df()
        y = np.log1p(df["units_sold"].to_numpy(dtype=float))
        t = np.log(
            df["sell_price"].to_numpy(dtype=float) / df["prev_sell_price"].to_numpy(dtype=float)
        )
        w = df[CONFOUNDER_COLS].fillna(0.0).to_numpy(dtype=float)

        x_raw = pd.get_dummies(df[["cat_id", "demand_regime"]], drop_first=True, dtype=float)
        x_cols = list(x_raw.columns)
        x = x_raw.to_numpy(dtype=float)

        dml = LinearDML(
            model_y=lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
            ),
            model_t=lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
            ),
            cv=3,
            random_state=42,
        )
        dml.fit(Y=y, T=t, X=x, W=w)

        segments = (
            df[["cat_id", "demand_regime"]]
            .drop_duplicates()
            .sort_values(["cat_id", "demand_regime"])
            .reset_index(drop=True)
        )
        seg_x = (
            pd.get_dummies(segments, drop_first=True, dtype=float)
            .reindex(columns=x_cols, fill_value=0.0)
            .to_numpy(dtype=float)
        )
        cate = dml.effect(seg_x)
        ci_low, ci_high = dml.effect_interval(seg_x, alpha=0.05)

        segments["price_elasticity"] = np.round(cate, 4)
        segments["ci_95_low"] = np.round(ci_low, 4)
        segments["ci_95_high"] = np.round(ci_high, 4)
        segments["is_statistically_significant"] = (
            segments["ci_95_low"] * segments["ci_95_high"]
        ) > 0
        segments["sample_size"] = len(df)

        con.execute(
            "CREATE OR REPLACE TABLE main_gold.mart_causal_elasticity AS SELECT * FROM segments"
        )
        return segments
    finally:
        con.close()


if __name__ == "__main__":
    res = estimate_causal_elasticity()
    print(res.to_string(index=False))
