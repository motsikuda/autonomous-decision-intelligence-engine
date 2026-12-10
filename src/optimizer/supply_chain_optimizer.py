from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linprog

MARKDOWN_GRID = (0.0, 0.05, 0.10, 0.15, 0.20)


def solve_store_day_lp(
    df_day: pd.DataFrame,
    budget_ratio: float = 0.85,
    capacity_ratio: float = 0.85,
) -> tuple[np.ndarray, float, float]:
    n = len(df_day)
    if n == 0:
        return np.array([]), 0.0, 0.0

    p_nz = df_day["prob_nonzero"].to_numpy(dtype=float)
    p50 = df_day["pred_p50"].to_numpy(dtype=float)
    p90 = np.maximum(p50, df_day["pred_p90"].to_numpy(dtype=float))
    cu = df_day["stockout_penalty_cu"].to_numpy(dtype=float)
    ch = df_day["holding_cost_ch"].to_numpy(dtype=float)
    cost = np.maximum(0.01, df_day["sell_price"].to_numpy(dtype=float) - cu)

    u1 = p50
    u2 = np.maximum(0.0, p90 - p50)

    val1 = p_nz * cu - (1.0 - p_nz) * ch
    val2 = (0.35 * p_nz) * cu - (1.0 - 0.35 * p_nz) * ch

    c = -np.concatenate([val1, val2])
    bounds = [(0.0, float(b)) for b in u1] + [(0.0, float(b)) for b in u2]

    unconstrained_q = np.where(val1 > 0, u1, 0.0) + np.where(val2 > 0, u2, 0.0)
    total_cost_cap = max(10.0, float(np.sum(unconstrained_q * cost)) * budget_ratio)
    total_unit_cap = max(10.0, float(np.sum(unconstrained_q)) * capacity_ratio)

    a_ub = np.vstack(
        [
            np.concatenate([cost, cost]),
            np.ones(2 * n),
        ]
    )
    b_ub = np.array([total_cost_cap, total_unit_cap])

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return np.round(unconstrained_q, 2), 0.0, 0.0

    q_opt = res.x[:n] + res.x[n:]
    shadow_budget = float(-res.ineqlin.marginals[0])
    shadow_shelf = float(-res.ineqlin.marginals[1])
    return np.round(q_opt, 2), round(shadow_budget, 4), round(shadow_shelf, 4)


def recommend_markdowns(df: pd.DataFrame) -> pd.DataFrame:
    price = df["sell_price"].to_numpy(dtype=float)
    cu = df["stockout_penalty_cu"].to_numpy(dtype=float)
    ch = df["holding_cost_ch"].to_numpy(dtype=float)
    unit_cost = np.maximum(0.01, price - cu)
    base_q = df["constrained_order_qty"].to_numpy(dtype=float)
    overstock = np.maximum(0.0, base_q - df["pred_p50"].to_numpy(dtype=float))
    elast = df["price_elasticity"].fillna(0.0).to_numpy(dtype=float)
    base_profit = base_q * (price - unit_cost) - overstock * ch
    best_disc = np.zeros(len(df), dtype=float)
    best_profit = base_profit.copy()
    for disc in MARKDOWN_GRID[1:]:
        new_price = price * (1.0 - disc)
        new_margin = new_price - unit_cost
        lift = np.clip((1.0 - disc) ** np.minimum(elast, 0.0), 1.0, 2.5)
        rem_overstock = np.maximum(0.0, overstock - base_q * (lift - 1.0))
        cand_profit = np.where(
            new_margin > 0.05, base_q * lift * new_margin - rem_overstock * ch, -1e9
        )
        improve = cand_profit > best_profit
        best_disc = np.where(improve, disc, best_disc)
        best_profit = np.where(improve, cand_profit, best_profit)
    out = df.copy()
    out["recommended_markdown_pct"] = np.round(best_disc * 100.0, 1)
    out["recommended_price"] = np.round(price * (1.0 - best_disc), 2)
    out["expected_profit_lift"] = np.round(best_profit - base_profit, 4)
    return out


def run_prescriptive_optimizer(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
    budget_ratio: float = 0.85,
    capacity_ratio: float = 0.85,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(str(db_path))
    try:
        q = """SELECT f.*, COALESCE(e.price_elasticity, 0.0) AS price_elasticity
            FROM main_gold.mart_forecasts f
            LEFT JOIN main_gold.mart_causal_elasticity e
              ON f.cat_id = e.cat_id AND f.demand_regime = e.demand_regime"""
        df = con.execute(q).df()
        parts, shadows = [], []
        for (store_id, day_num), grp in df.groupby(["store_id", "day_num"], sort=True):
            q_opt, sb, ss = solve_store_day_lp(grp, budget_ratio, capacity_ratio)
            g2 = grp.copy()
            g2["constrained_order_qty"] = q_opt
            parts.append(g2)
            shadows.append(
                {
                    "store_id": store_id,
                    "day_num": int(day_num),
                    "budget_shadow_price": sb,
                    "shelf_shadow_price": ss,
                    "allocated_units": float(np.sum(q_opt)),
                }
            )
        combined = recommend_markdowns(pd.concat(parts, ignore_index=True))
        shadow_df = pd.DataFrame(shadows)
        con.execute(
            "CREATE OR REPLACE TABLE main_gold.mart_prescriptive_decisions AS "
            "SELECT * FROM combined"
        )
        con.execute(
            "CREATE OR REPLACE TABLE main_gold.mart_shadow_prices AS SELECT * FROM shadow_df"
        )
        return combined, shadow_df
    finally:
        con.close()


if __name__ == "__main__":
    dec, sh = run_prescriptive_optimizer()
    print("SHADOW_PRICES_HEAD:")
    print(sh.head(10).to_string(index=False))
    print("\nDECISION_SUMMARY:")
    print(
        dec.groupby(["cat_id", "demand_regime"], as_index=False)[
            ["optimal_order_qty", "constrained_order_qty", "expected_profit_lift"]
        ]
        .sum()
        .to_string(index=False)
    )
