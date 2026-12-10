from pathlib import Path

import duckdb
import pandas as pd

from optimizer.supply_chain_optimizer import (
    recommend_markdowns,
    run_prescriptive_optimizer,
    solve_store_day_lp,
)


def test_lp_respects_budget_and_capacity() -> None:
    df = pd.DataFrame(
        {
            "item_id": ["A", "B", "C"],
            "prob_nonzero": [0.95, 0.85, 0.70],
            "pred_p50": [10.0, 10.0, 10.0],
            "pred_p90": [15.0, 15.0, 15.0],
            "stockout_penalty_cu": [3.0, 2.0, 1.0],
            "holding_cost_ch": [0.1, 0.1, 0.1],
            "sell_price": [10.0, 8.0, 5.0],
        }
    )
    q_opt, sb, ss = solve_store_day_lp(df, budget_ratio=0.60, capacity_ratio=0.60)
    assert len(q_opt) == 3
    assert q_opt[0] >= q_opt[2]
    assert sb >= 0.0
    assert ss >= 0.0


def test_markdown_and_end_to_end_optimizer(tmp_path: Path) -> None:
    db_path = tmp_path / "opt.duckdb"
    f_df = pd.DataFrame(
        {
            "item_id": ["I1", "I2"],
            "dept_id": ["FOODS_1", "HOUSEHOLD_1"],
            "cat_id": ["FOODS", "HOUSEHOLD"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
            "day_num": [1914, 1914],
            "demand_regime": ["Smooth", "Intermittent"],
            "sell_price": [5.0, 10.0],
            "units_sold": [8, 1],
            "stockout_penalty_cu": [1.4, 3.8],
            "holding_cost_ch": [0.4, 0.1],
            "newsvendor_critical_fractile": [0.78, 0.97],
            "prob_nonzero": [0.95, 0.60],
            "pred_p10": [5.0, 0.0],
            "pred_p50": [8.0, 1.0],
            "pred_p90": [12.0, 3.0],
            "optimal_order_qty": [10.0, 2.0],
        }
    )
    e_df = pd.DataFrame(
        {
            "cat_id": ["FOODS", "HOUSEHOLD"],
            "demand_regime": ["Smooth", "Intermittent"],
            "price_elasticity": [-1.2, -3.2],
        }
    )
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA main_gold;")
    con.register("fv", f_df)
    con.register("ev", e_df)
    con.execute("CREATE TABLE main_gold.mart_forecasts AS SELECT * FROM fv")
    con.execute("CREATE TABLE main_gold.mart_causal_elasticity AS SELECT * FROM ev")
    con.close()

    dec, sh = run_prescriptive_optimizer(db_path=db_path)
    assert len(dec) == 2
    assert len(sh) == 1
    assert (dec["expected_profit_lift"] > 0).any()
    md = recommend_markdowns(dec)
    assert "recommended_markdown_pct" in md.columns
