from pathlib import Path

import duckdb
from pydantic import BaseModel, Field


class ExecutiveBriefingPayload(BaseModel):
    horizon_days: int = Field(ge=1)
    total_decisions: int = Field(ge=1)
    total_allocated_units: float
    avg_budget_shadow_price: float
    avg_shelf_shadow_price: float
    min_conformal_coverage: float
    mean_conformal_coverage: float
    smooth_segment_savings: float
    max_psi_score: float
    system_health_status: str
    recommended_ops_action: str


def extract_executive_state(
    db_path: Path = Path("warehouse/decision_engine.duckdb"),
) -> ExecutiveBriefingPayload:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        sh = con.execute(
            "SELECT COUNT(DISTINCT day_num), SUM(allocated_units), "
            "AVG(budget_shadow_price), AVG(shelf_shadow_price) "
            "FROM main_gold.mart_shadow_prices"
        ).fetchone()
        mm = con.execute(
            "SELECT SUM(rows), MIN(coverage_80), AVG(coverage_80), "
            "SUM(CASE WHEN demand_regime = 'Smooth' THEN net_savings ELSE 0.0 END) "
            "FROM main_gold.mart_model_metrics"
        ).fetchone()
        dr = con.execute(
            "SELECT MAX(psi_score), MAX(health_status), MAX(recommended_action) "
            "FROM main_gold.mart_drift_telemetry"
        ).fetchone()
        return ExecutiveBriefingPayload(
            horizon_days=int(sh[0] or 0),
            total_decisions=int(mm[0] or 0),
            total_allocated_units=round(float(sh[1] or 0.0), 2),
            avg_budget_shadow_price=round(float(sh[2] or 0.0), 4),
            avg_shelf_shadow_price=round(float(sh[3] or 0.0), 4),
            min_conformal_coverage=round(float(mm[1] or 0.0), 4),
            mean_conformal_coverage=round(float(mm[2] or 0.0), 4),
            smooth_segment_savings=round(float(mm[3] or 0.0), 2),
            max_psi_score=round(float(dr[0] or 0.0), 4),
            system_health_status=str(dr[1] or "GREEN"),
            recommended_ops_action=str(dr[2] or "NO_ACTION"),
        )
    finally:
        con.close()


def render_executive_briefing(payload: ExecutiveBriefingPayload) -> str:
    return (
        f"### Autonomous Decision Intelligence Briefing ({payload.horizon_days}-Day Horizon)\n"
        f"- **Scale and Allocation:** Evaluated **{payload.total_decisions:,}** SKU-day decisions, "
        f"allocating **{payload.total_allocated_units:,.2f}** constrained replenishment units.\n"
        f"- **Capital and Shelf Shadow Prices:** Each additional $1.00 of working capital yields "
        f"**${payload.avg_budget_shadow_price:.4f}** in expected margin; each shelf slot yields "
        f"**${payload.avg_shelf_shadow_price:.4f}**.\n"
        f"- **Conformal Uncertainty and Regret:** Mondrian CQR achieved "
        f"**{payload.mean_conformal_coverage * 100:.1f}%** mean coverage "
        f"(min **{payload.min_conformal_coverage * 100:.1f}%** vs 80% target), generating "
        f"**${payload.smooth_segment_savings:,.2f}** net savings in high-velocity Smooth SKUs.\n"
        f"- **Autonomous Drift Telemetry:** Max feature PSI is **{payload.max_psi_score:.4f}** "
        f"(**{payload.system_health_status}**); "
        f"system directive: **{payload.recommended_ops_action}**."
    )


if __name__ == "__main__":
    state = extract_executive_state()
    print(state.model_dump_json(indent=2))
    print()
    print(render_executive_briefing(state))


def summarize_cross_cuts(alloc_df) -> dict[str, str]:
    """Identify who was rationed vs protected across Category x Regime cross-cuts."""
    df = alloc_df.copy()
    df["unmet"] = (df["optimal_order_qty"] - df["lp_allocated_qty"]).clip(lower=0.0)
    grp = df.groupby(["cat_id", "demand_regime"], as_index=False).agg(
        opt=("optimal_order_qty", "sum"), alloc=("lp_allocated_qty", "sum"), unmet=("unmet", "sum")
    )
    grp["fill_rate"] = grp["alloc"] / grp["opt"].clip(lower=1e-6)
    w = grp.sort_values(["unmet", "fill_rate"], ascending=[False, True]).iloc[0]
    b = grp.sort_values(["fill_rate", "alloc"], ascending=[False, False]).iloc[0]
    top_rat = (
        f"{w['cat_id']} / {w['demand_regime']} "
        f"({w['fill_rate'] * 100:.1f}% fill, {w['unmet']:,.0f} units rationed)"
    )
    top_pro = f"{b['cat_id']} / {b['demand_regime']} ({b['fill_rate'] * 100:.1f}% fill)"
    return {"top_rationed": top_rat, "protected": top_pro}


def answer_stakeholder_question(
    question: str, alloc_df, payload: ExecutiveBriefingPayload, sym: str = "\u00a3"
) -> str:
    """Deterministic, zero-hallucination NLU/NLG response grounded in live LP and telemetry."""
    q = question.lower()
    cuts = summarize_cross_cuts(alloc_df)
    if any(k in q for k in ("who", "ration", "cut", "protect", "segment", "regime")):
        return (
            f"**Cross-Cut Attribution:** Highest rationing hit **{cuts['top_rationed']}**, "
            f"while the LP solver protected **{cuts['protected']}**."
        )
    if any(k in q for k in ("why", "bottleneck", "constraint", "capital", "shelf", "budget")):
        dom = (
            "Working Capital"
            if payload.avg_budget_shadow_price >= payload.avg_shelf_shadow_price
            else "Physical Shelf Capacity"
        )
        return (
            f"**Binding Constraint ({dom}):** Capital dual is "
            f"**{sym}{payload.avg_budget_shadow_price:.4f}/{sym}1** vs. Shelf dual "
            f"**{sym}{payload.avg_shelf_shadow_price:.4f}/unit**."
        )
    if any(k in q for k in ("drift", "safe", "health", "psi", "coverage", "risk")):
        return (
            f"**Governance and Risk:** Max PSI is **{payload.max_psi_score:.4f}** "
            f"(**{payload.system_health_status}**) with "
            f"**{payload.mean_conformal_coverage * 100:.1f}%** mean conformal coverage."
        )
    return (
        f"**Executive Synthesis:** **{cuts['protected']}** is protected while "
        f"**{cuts['top_rationed']}** absorbs constraint rationing under "
        f"**{payload.system_health_status}** drift health."
    )
