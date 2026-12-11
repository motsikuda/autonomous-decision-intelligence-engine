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
    df["fulfilled"] = df[["lp_allocated_qty", "optimal_order_qty"]].min(axis=1)
    df["unmet"] = (df["optimal_order_qty"] - df["lp_allocated_qty"]).clip(lower=0.0)
    grp = df.groupby(["cat_id", "demand_regime"], as_index=False).agg(
        opt=("optimal_order_qty", "sum"),
        alloc=("lp_allocated_qty", "sum"),
        fulfilled=("fulfilled", "sum"),
        unmet=("unmet", "sum"),
    )
    grp["fill_rate"] = grp["fulfilled"] / grp["opt"].clip(lower=1e-6)
    grp["alloc_ratio"] = grp["alloc"] / grp["opt"].clip(lower=1e-6)
    w = grp.sort_values(["unmet", "fill_rate"], ascending=[False, True]).iloc[0]
    b = grp.sort_values(["fill_rate", "alloc_ratio"], ascending=[False, False]).iloc[0]
    top_rat = (
        f"{w['cat_id']} / {w['demand_regime']} "
        f"({w['fill_rate'] * 100:.1f}% fill, {w['unmet']:,.0f} units rationed)"
    )
    buf_pct = max(0.0, (float(b["alloc_ratio"]) - 1.0) * 100.0)
    buf_txt = f" + {buf_pct:.1f}% P90 safety buffer" if buf_pct > 0.5 else ""
    top_pro = f"{b['cat_id']} / {b['demand_regime']} ({b['fill_rate'] * 100:.1f}% fill{buf_txt})"
    return {"top_rationed": top_rat, "protected": top_pro}


DOMAIN_LEXICON: dict[str, dict[str, str]] = {
    "Retail": {"cap": "Working Capital", "space": "Shelf Space", "val": "gross margin"},
    "NHS": {
        "cap": "Clinical Pharmacy Budget",
        "space": "Cold-Chain Storage",
        "val": "patient care continuity",
    },
    "Aviation": {
        "cap": "Spares Capital",
        "space": "Hangar/Depot Capacity",
        "val": "AOG avoidance value",
    },
    "Grid": {
        "cap": "Balancing Reserve Budget",
        "space": "Grid Capacity",
        "val": "blackout avoidance value",
    },
}


def _resolve_lexicon(domain_lens: str) -> dict[str, str]:
    for key, lex in DOMAIN_LEXICON.items():
        if key.lower() in domain_lens.lower():
            return lex
    return DOMAIN_LEXICON["Retail"]


def answer_stakeholder_question(
    question: str,
    alloc_df,
    payload: ExecutiveBriefingPayload,
    sym: str = "\u00a3",
    domain_lens: str = "Retail",
) -> str:
    """Deterministic NLU/NLG response with cross-cut attribution and LP dual sensitivity."""
    q = question.lower()
    cuts = summarize_cross_cuts(alloc_df)
    lex = _resolve_lexicon(domain_lens)
    if any(k in q for k in ("what if", "increase", "extra", "more budget", "marginal")):
        gain = payload.avg_budget_shadow_price * 10000.0
        return (
            f"**LP Dual Sensitivity ({lex['cap']}):** At shadow price "
            f"**{sym}{payload.avg_budget_shadow_price:.4f}/{sym}1**, adding **{sym}10,000** "
            f"unlocks ~**{sym}{gain:,.2f}** in {lex['val']} while the constraint binds."
        )
    if any(k in q for k in ("who", "ration", "cut", "protect", "segment", "regime")):
        return (
            f"**Cross-Cut Attribution:** Highest rationing hit **{cuts['top_rationed']}**, "
            f"while the solver protected **{cuts['protected']}** to maximize {lex['val']}."
        )
    if any(k in q for k in ("why", "bottleneck", "constraint", "capital", "shelf", "budget")):
        dom = (
            lex["cap"]
            if payload.avg_budget_shadow_price >= payload.avg_shelf_shadow_price
            else lex["space"]
        )
        return (
            f"**Binding Constraint ({dom}):** {lex['cap']} dual is "
            f"**{sym}{payload.avg_budget_shadow_price:.4f}/{sym}1** vs. {lex['space']} dual "
            f"**{sym}{payload.avg_shelf_shadow_price:.4f}/unit**."
        )
    if any(k in q for k in ("drift", "safe", "health", "psi", "coverage", "risk")):
        return (
            f"**Governance and Risk:** Max PSI is **{payload.max_psi_score:.4f}** "
            f"(**{payload.system_health_status}**) with "
            f"**{payload.mean_conformal_coverage * 100:.1f}%** reliability."
        )
    return (
        f"**Executive Synthesis:** **{cuts['protected']}** is protected while "
        f"**{cuts['top_rationed']}** absorbs rationing to protect {lex['val']} "
        f"(**{payload.system_health_status}** drift health)."
    )


def build_conjunctive_narrative(
    alloc_df,
    payload: ExecutiveBriefingPayload,
    sym: str = "\u00a3",
    domain_lens: str = "Retail",
) -> dict[str, str]:
    """Generate a conjunctive Situation - - brief from live solver state."""
    lex = _resolve_lexicon(domain_lens)
    df = alloc_df.copy()
    df["fulfilled"] = df[["lp_allocated_qty", "optimal_order_qty"]].min(axis=1)
    df["unmet"] = (df["optimal_order_qty"] - df["lp_allocated_qty"]).clip(lower=0.0)
    df["margin_density"] = df["stockout_penalty_cu"] / df["sell_price"].clip(lower=0.01)
    grp = df.groupby(["cat_id", "demand_regime"], as_index=False).agg(
        opt=("optimal_order_qty", "sum"),
        alloc=("lp_allocated_qty", "sum"),
        fulfilled=("fulfilled", "sum"),
        unmet=("unmet", "sum"),
        md=("margin_density", "mean"),
    )
    grp["fill_rate"] = grp["fulfilled"] / grp["opt"].clip(lower=1e-6)
    tot_fill = float(df["fulfilled"].sum()) / max(1e-6, float(df["optimal_order_qty"].sum()))
    w = grp.sort_values(["unmet", "fill_rate"], ascending=[False, True]).iloc[0]
    b = grp.sort_values(["md", "fill_rate"], ascending=[False, False]).iloc[0]
    dom = (
        lex["cap"]
        if payload.avg_budget_shadow_price >= payload.avg_shelf_shadow_price
        else lex["space"]
    )
    situation = (
        f"Portfolio service stands at **{tot_fill * 100:.1f}%** across **{len(grp)}** "
        f"Category x Regime cross-cuts ({df['unmet'].sum():,.0f} total units rationed)."
    )
    mechanism = (
        f"**{dom}** is the binding bottleneck ({lex['cap']} dual "
        f"**{sym}{payload.avg_budget_shadow_price:.4f}/{sym}1**). The LP prioritized "
        f"**{b['cat_id']} / {b['demand_regime']}** (margin density **{b['md']:.2f}x**) "
        f"while rationing **{w['cat_id']} / {w['demand_regime']}** "
        f"(**{w['fill_rate'] * 100:.1f}%** fill)."
    )
    if payload.avg_budget_shadow_price >= payload.avg_shelf_shadow_price:
        g_val = payload.avg_budget_shadow_price * 10000.0
        act_s = f"Relaxing **{dom}** by **{sym}10,000** unlocks ~**{sym}{g_val:,.2f}**"
    else:
        g_val = payload.avg_shelf_shadow_price * 1000.0
        act_s = f"Expanding **{dom}** by **1,000 units** unlocks ~**{sym}{g_val:,.2f}**"
    cov_pct = payload.mean_conformal_coverage * 100.0
    action = (
        f"{act_s} in {lex['val']} at **{cov_pct:.1f}%** "
        f"conformal reliability (**{payload.system_health_status}** drift)."
    )
    return {"situation": situation, "mechanism": mechanism, "action": action}


def verify_numeric_grounding(candidate_text: str, reference_text: str) -> bool:
    """Reject any LLM output containing numbers not present in verified solver context."""
    import re

    ref_nums = {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", reference_text)}
    cand_nums = [
        n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", candidate_text)
    ]
    return all(num in ref_nums for num in cand_nums)


def generate_grounded_llm_briefing(
    payload: ExecutiveBriefingPayload, narrative: dict[str, str]
) -> tuple[str, str]:
    """Optionally polish narrative via Gemini/OpenAI API with strict numeric verification."""
    import json
    import os
    import urllib.request

    grounded = f"{narrative['situation']} {narrative['mechanism']} {narrative['action']}"
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return grounded, "Deterministic Solver NLG (100% Grounded)"
    prompt = (
        "Rewrite this decision brief in 3 crisp executive sentences using ONLY the exact "
        "numbers provided. Do not invent or round any number:\n" + grounded
    )
    url = f"https://googleapis.comgemini-2.0-flash:generateContent?key={api_key}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        if text and verify_numeric_grounding(text, grounded):
            return text, "Neuro-Symbolic Grounded Gemini (Numeric Verifier Passed)"
    except Exception:
        pass
    return grounded, "Deterministic Solver NLG (Fallback Verified)"
