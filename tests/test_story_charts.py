import pandas as pd
import plotly.graph_objects as go

from ui.story_charts import (
    build_capital_sankey,
    build_causal_profit_curve,
    build_conformal_fan,
    build_elasticity_forest,
    build_governance_psi,
    build_policy_waterfall,
    build_risk_bubble,
)


def test_all_story_charts_render() -> None:
    alloc_df = pd.DataFrame(
        {
            "item_id": ["SKU_1", "SKU_1", "SKU_2"],
            "cat_id": ["FOODS", "FOODS", "HOBBIES"],
            "demand_regime": ["Smooth", "Smooth", "Lumpy"],
            "day_num": [1, 2, 1],
            "pred_p10": [8.0, 9.0, 0.0],
            "pred_p90": [14.0, 15.0, 6.0],
            "units_sold": [11.0, 16.0, 4.0],
            "optimal_order_qty": [12.0, 12.0, 5.0],
            "lp_allocated_qty": [10.0, 12.0, 3.0],
            "stockout_penalty_cu": [4.5, 4.5, 7.0],
            "sell_price": [6.0, 6.0, 10.0],
        }
    )
    elast_df = pd.DataFrame({"cat_id": ["FOODS", "HOBBIES"], "elasticity": [-1.8, -2.4]})
    drift_df = pd.DataFrame(
        {"feature_name": ["price_lag_7", "roll_mean_28"], "psi_score": [0.04, 0.14]}
    )
    figs = [
        build_capital_sankey(alloc_df),
        build_policy_waterfall(1000.0, 880.0, 820.0, 850.0, "\u00a3"),
        build_conformal_fan(alloc_df[alloc_df["item_id"] == "SKU_1"], "SKU_1", "Smooth"),
        build_risk_bubble(alloc_df),
        build_causal_profit_curve(alloc_df, -2.0, 0.10, 1.0, "\u00a3"),
        build_elasticity_forest(elast_df),
        build_governance_psi(drift_df),
    ]
    assert all(isinstance(fig, go.Figure) and len(fig.data) >= 1 for fig in figs)
