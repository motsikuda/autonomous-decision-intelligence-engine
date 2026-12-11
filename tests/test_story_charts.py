import pandas as pd
import plotly.graph_objects as go

from nlp.executive_briefing import (
    ExecutiveBriefingPayload,
    answer_stakeholder_question,
    build_conjunctive_narrative,
    generate_grounded_llm_briefing,
    summarize_cross_cuts,
    verify_numeric_grounding,
)
from ui.story_charts import (
    build_capital_sankey,
    build_causal_profit_curve,
    build_conformal_fan,
    build_elasticity_forest,
    build_governance_psi,
    build_policy_waterfall,
    build_risk_bubble,
)


def test_all_story_charts_and_crosscut_nlp() -> None:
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
    cuts = summarize_cross_cuts(alloc_df)
    assert "HOBBIES / Lumpy" in cuts["top_rationed"]
    assert "FOODS / Smooth" in cuts["protected"]
    payload = ExecutiveBriefingPayload(
        horizon_days=2,
        total_decisions=3,
        total_allocated_units=25.0,
        avg_budget_shadow_price=0.05,
        avg_shelf_shadow_price=0.01,
        min_conformal_coverage=0.80,
        mean_conformal_coverage=0.90,
        smooth_segment_savings=120.0,
        max_psi_score=0.06,
        system_health_status="GREEN",
        recommended_ops_action="NO_ACTION",
    )
    assert "HOBBIES / Lumpy" in answer_stakeholder_question("Who was rationed?", alloc_df, payload)
    assert "Working Capital" in answer_stakeholder_question("Why bottleneck?", alloc_df, payload)
    assert "GREEN" in answer_stakeholder_question("Is drift safe?", alloc_df, payload)

    assert "patient care continuity" in answer_stakeholder_question(
        "Who?", alloc_df, payload, domain_lens="NHS Clinical"
    )
    assert "AOG avoidance" in answer_stakeholder_question(
        "Who?", alloc_df, payload, domain_lens="Aviation MRO"
    )

    assert "LP Dual Sensitivity" in answer_stakeholder_question(
        "What if budget increases?", alloc_df, payload
    )

    narr = build_conjunctive_narrative(alloc_df, payload)
    assert set(narr.keys()) == {"situation", "mechanism", "action"}
    grounded, tag = generate_grounded_llm_briefing(payload, narr)
    assert verify_numeric_grounding(grounded, grounded)
    assert not verify_numeric_grounding("Value jumped 99999 units", grounded)
