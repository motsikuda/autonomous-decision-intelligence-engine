from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from mapie.regression import ConformalizedQuantileRegressor

NUM_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rmean_7",
    "rmean_28",
    "rstd_28",
    "nonzero_rate_28",
    "sell_price",
    "price_change_pct",
    "promo_depth_90d",
    "is_snap_day",
    "days_since_snap",
    "days_until_snap",
    "is_event_day",
    "wday",
    "month",
    "adi_90d",
    "cv2_90d",
]
CAT_FEATURES = ["cat_id", "dept_id", "demand_regime"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[ALL_FEATURES].copy()
    for col in NUM_FEATURES:
        out[col] = out[col].fillna(0.0).astype(float)
    for col in CAT_FEATURES:
        out[col] = out[col].astype("category")
    return out


def newsvendor_cost(
    y_true: np.ndarray, order_qty: np.ndarray, cu: np.ndarray, ch: np.ndarray
) -> np.ndarray:
    shortage = np.maximum(0.0, y_true - order_qty)
    overage = np.maximum(0.0, order_qty - y_true)
    return shortage * cu + overage * ch


def train_and_evaluate_conformal(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
    train_sample: int = 300000,
    cal_sample: int = 100000,
    eval_stores: tuple[str, ...] = ("CA_1", "TX_1", "WI_1"),
) -> pd.DataFrame:
    con = duckdb.connect(str(db_path))
    try:
        cols = (
            "item_id, store_id, state_id, day_num, units_sold, "
            "stockout_penalty_cu, holding_cost_ch, newsvendor_critical_fractile, "
            + ", ".join(ALL_FEATURES)
        )
        q_tr = (
            f"SELECT {cols} FROM main_gold.mart_demand_features "
            "WHERE day_num BETWEEN 1500 AND 1885 AND rmean_28 IS NOT NULL "
            f"USING SAMPLE {train_sample} ROWS (reservoir, 42)"
        )
        q_cal = (
            f"SELECT {cols} FROM main_gold.mart_demand_features "
            "WHERE day_num BETWEEN 1886 AND 1913 AND rmean_28 IS NOT NULL "
            f"USING SAMPLE {cal_sample} ROWS (reservoir, 42)"
        )
        stores_sql = ", ".join(f"'{s}'" for s in eval_stores)
        q_ev = (
            f"SELECT {cols} FROM main_gold.mart_demand_features "
            f"WHERE day_num BETWEEN 1914 AND 1941 AND store_id IN ({stores_sql})"
        )
        train_df = con.execute(q_tr).df()
        cal_df = con.execute(q_cal).df()
        eval_df = con.execute(q_ev).df()
        x_tr, y_tr = _prepare_features(train_df), train_df["units_sold"].to_numpy(float)
        x_cal, y_cal = _prepare_features(cal_df), cal_df["units_sold"].to_numpy(float)
        x_ev, y_ev = _prepare_features(eval_df), eval_df["units_sold"].to_numpy(float)
        clf = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
        )
        clf.fit(x_tr, (y_tr > 0).astype(int))
        p_nonzero = clf.predict_proba(x_ev)[:, 1]
        q_models = [
            lgb.LGBMRegressor(
                objective="quantile",
                alpha=a,
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                verbose=-1,
            ).fit(x_tr, y_tr)
            for a in (0.1, 0.5, 0.9)
        ]
        p10, p50, p90 = np.zeros(len(eval_df)), np.zeros(len(eval_df)), np.zeros(len(eval_df))
        for grp in (["Smooth", "Erratic"], ["Intermittent", "Lumpy"]):
            mc = cal_df["demand_regime"].isin(grp).to_numpy()
            me = eval_df["demand_regime"].isin(grp).to_numpy()
            cqr = ConformalizedQuantileRegressor(
                estimator=q_models, confidence_level=0.80, prefit=True
            )
            cqr.conformalize(x_cal.loc[mc], y_cal[mc])
            ym, yp = cqr.predict_interval(x_ev.loc[me])
            p10[me], p50[me] = np.maximum(0.0, yp[:, 0, 0]), np.maximum(0.0, ym)
            p90[me] = np.maximum(p50[me], yp[:, 1, 0])
        tau = eval_df["newsvendor_critical_fractile"].to_numpy(float)
        w_hi = np.clip((tau - 0.5) / 0.4, 0.0, 1.0)
        raw_q = (1.0 - w_hi) * p50 + w_hi * p90
        sparse = eval_df["demand_regime"].isin(["Intermittent", "Lumpy"]).to_numpy()
        sparse_q = np.where(p_nonzero < (1.0 - tau) * 2.5, 0.0, np.round(p_nonzero * raw_q))
        q_star = np.where(sparse, sparse_q, np.round(raw_q, 2))
        cu = eval_df["stockout_penalty_cu"].to_numpy(float)
        ch = eval_df["holding_cost_ch"].to_numpy(float)
        c_pt = newsvendor_cost(y_ev, np.round(p50, 2), cu, ch)
        c_cqr = newsvendor_cost(y_ev, q_star, cu, ch)
        keep = [
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "day_num",
            "demand_regime",
            "sell_price",
            "units_sold",
            "stockout_penalty_cu",
            "holding_cost_ch",
            "newsvendor_critical_fractile",
        ]
        out = eval_df[keep].copy()
        out["prob_nonzero"] = np.round(p_nonzero, 4)
        out["pred_p10"] = np.round(p10, 2)
        out["pred_p50"] = np.round(p50, 2)
        out["pred_p90"] = np.round(p90, 2)
        out["optimal_order_qty"] = q_star
        out["cost_point_policy"] = np.round(c_pt, 4)
        out["cost_conformal_policy"] = np.round(c_cqr, 4)
        out["financial_savings"] = np.round(c_pt - c_cqr, 4)
        con.execute("CREATE OR REPLACE TABLE main_gold.mart_forecasts AS SELECT * FROM out")
        in_pi = (out["units_sold"] >= out["pred_p10"]) & (out["units_sold"] <= out["pred_p90"])
        out["covered_80"] = in_pi.astype(float)
        metrics = out.groupby(["cat_id", "demand_regime"], as_index=False).agg(
            rows=("units_sold", "count"),
            coverage_80=("covered_80", "mean"),
            total_point_cost=("cost_point_policy", "sum"),
            total_conformal_cost=("cost_conformal_policy", "sum"),
            net_savings=("financial_savings", "sum"),
        )
        con.execute("CREATE OR REPLACE TABLE main_gold.mart_model_metrics AS SELECT * FROM metrics")
        return metrics
    finally:
        con.close()


if __name__ == "__main__":
    print(train_and_evaluate_conformal().to_string(index=False))
