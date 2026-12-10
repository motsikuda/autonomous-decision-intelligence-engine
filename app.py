import sys
from pathlib import Path

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nlp.executive_briefing import ExecutiveBriefingPayload, render_executive_briefing
from optimizer.supply_chain_optimizer import solve_store_day_lp

DB_PATH = Path("warehouse/decision_engine.duckdb")
GBP = "\u00a3"

DOMAIN_LENSES = {
    "Grocery and Perishable Retail (Ocado / Sainsbury's)": {"sym": GBP, "cu": 1.0, "ch": 1.0},
    "NHS Clinical Pharmacy and MedTech Supply": {"sym": GBP, "cu": 3.5, "ch": 1.2},
    "Aviation and Defence Spare-Parts MRO (Rolls-Royce)": {"sym": GBP, "cu": 5.0, "ch": 0.5},
    "Grid and Energy Balancing Reserve": {"sym": GBP, "cu": 2.5, "ch": 0.8},
}

st.set_page_config(
    page_title="Autonomous Decision Intelligence Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=300)
def load_gold_tables() -> dict[str, pd.DataFrame]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        return {
            "forecasts": con.execute("SELECT * FROM main_gold.mart_forecasts").df(),
            "metrics": con.execute("SELECT * FROM main_gold.mart_model_metrics").df(),
            "elasticity": con.execute("SELECT * FROM main_gold.mart_causal_elasticity").df(),
            "drift": con.execute("SELECT * FROM main_gold.mart_drift_telemetry").df(),
        }
    finally:
        con.close()


st.title("Autonomous Decision Intelligence Engine")
st.caption(
    "Lakehouse (DuckDB + dbt) - Causal ML (EconML) - "
    "Mondrian Conformal (MAPIE) - Constrained OR (SciPy HiGHS)"
)

if not DB_PATH.exists():
    st.error(
        "Warehouse not found at warehouse/decision_engine.duckdb. Run `python src/run_pipeline.py`."
    )
    st.stop()

data = load_gold_tables()

with st.sidebar:
    st.header("1. Cross-Industry Domain Lens")
    lens_name = st.selectbox("Operating Domain", list(DOMAIN_LENSES.keys()))
    lens = DOMAIN_LENSES[lens_name]
    st.header("2. Operational Constraints")
    sel_store = st.selectbox("Target Node / Store", sorted(data["forecasts"]["store_id"].unique()))
    sel_cat = st.selectbox(
        "Portfolio Segment", ["ALL"] + sorted(data["forecasts"]["cat_id"].unique())
    )
    budget_ratio = st.slider("Working Capital Budget Cap (%)", 40, 100, 85, 5) / 100.0
    cap_ratio = st.slider("Physical Shelf / Reserve Cap (%)", 40, 100, 85, 5) / 100.0
    demand_shock = st.slider("Exogenous Demand Surge (%)", -20, 40, 0, 5) / 100.0

f_sim = data["forecasts"][data["forecasts"]["store_id"] == sel_store].copy()
if sel_cat != "ALL":
    f_sim = f_sim[f_sim["cat_id"] == sel_cat]
f_sim["stockout_penalty_cu"] = f_sim["stockout_penalty_cu"] * lens["cu"]
f_sim["holding_cost_ch"] = f_sim["holding_cost_ch"] * lens["ch"]
for qcol in ("pred_p10", "pred_p50", "pred_p90", "optimal_order_qty"):
    f_sim[qcol] = f_sim[qcol] * (1.0 + demand_shock)

sim_rows, alloc_parts = [], []
for d_num, grp in f_sim.groupby("day_num", sort=True):
    q_lp, sb, ss = solve_store_day_lp(grp, budget_ratio=budget_ratio, capacity_ratio=cap_ratio)
    g2 = grp.copy()
    g2["lp_allocated_qty"] = q_lp
    alloc_parts.append(g2)
    sim_rows.append(
        {
            "day_num": int(d_num),
            "budget_shadow": sb,
            "shelf_shadow": ss,
            "allocated_units": float(np.sum(q_lp)),
        }
    )
sim_df = pd.DataFrame(sim_rows)
alloc_df = pd.concat(alloc_parts, ignore_index=True)

sym = lens["sym"]
max_psi = float(data["drift"]["psi_score"].max())
health = str(data["drift"]["health_status"].max())
min_cov = float(data["metrics"]["coverage_80"].min())
mean_cov = float(data["metrics"]["coverage_80"].mean())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Simulated Decisions", f"{len(alloc_df):,}")
c2.metric("Mean Conformal Coverage", f"{mean_cov * 100:.1f}%")
c3.metric("Capital Shadow Price", f"{sym}{sim_df['budget_shadow'].mean():.4f} / {sym}1")
c4.metric("Shelf Shadow Price", f"{sym}{sim_df['shelf_shadow'].mean():.4f} / unit")
c5.metric("Autonomous Health", f"{health} (PSI {max_psi:.3f})")

tab_cfo, tab_sc, tab_price, tab_gov = st.tabs(
    [
        "1. CFO Capital Frontier",
        "2. Conformal Uncertainty X-Ray",
        "3. Causal Counterfactual Lab",
        "4. Governance and Live Briefing",
    ]
)

with tab_cfo:
    st.subheader(f"Working Capital Efficient Frontier - {lens_name}")
    d0 = f_sim[f_sim["day_num"] == f_sim["day_num"].max()]
    fr = []
    for br in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        qf, sbf, _ = solve_store_day_lp(d0, budget_ratio=br, capacity_ratio=cap_ratio)
        fr.append({"budget_pct": int(br * 100), "shadow_price": sbf, "units": float(np.sum(qf))})
    fr_df = pd.DataFrame(fr)
    ch_f = (
        alt.Chart(fr_df)
        .mark_line(point=True, color="#0f766e")
        .encode(
            x="budget_pct:O", y="shadow_price:Q", tooltip=["budget_pct", "shadow_price", "units"]
        )
        .properties(height=250, title="Marginal Return on Working Capital Across Liquidity Caps")
    )
    st.altair_chart(ch_f, width="stretch")
    top_q = (
        alloc_df.groupby(["item_id", "cat_id", "demand_regime"], as_index=False)[
            ["lp_allocated_qty", "stockout_penalty_cu"]
        ]
        .sum()
        .sort_values("lp_allocated_qty", ascending=False)
        .head(15)
    )
    st.dataframe(top_q, width="stretch", hide_index=True)

with tab_sc:
    st.subheader("Mondrian Conformal Interval and Newsvendor Order Trajectory")
    sel_reg = st.selectbox("Syntetos-Boylan Regime", sorted(f_sim["demand_regime"].unique()))
    r_sub = f_sim[f_sim["demand_regime"] == sel_reg]
    sel_sku = st.selectbox("Target SKU", sorted(r_sub["item_id"].unique()))
    s_df = r_sub[r_sub["item_id"] == sel_sku].sort_values("day_num")
    b_ch = (
        alt.Chart(s_df)
        .mark_area(opacity=0.25, color="#16a34a")
        .encode(x="day_num:O", y="pred_p10:Q", y2="pred_p90:Q")
    )
    a_ch = (
        alt.Chart(s_df)
        .mark_line(point=True, color="#0f172a")
        .encode(
            x="day_num:O",
            y="units_sold:Q",
            tooltip=[
                "day_num",
                "units_sold",
                "pred_p10",
                "pred_p50",
                "pred_p90",
                "optimal_order_qty",
            ],
        )
    )
    o_ch = (
        alt.Chart(s_df)
        .mark_line(strokeDash=[5, 4], color="#dc2626")
        .encode(x="day_num:O", y="optimal_order_qty:Q")
    )
    st.altair_chart(
        (b_ch + a_ch + o_ch).properties(
            height=280,
            title=f"{sel_sku} ({sel_reg}): 80% Conformal Band, Actual Demand, and Order Q*",
        ),
        width="stretch",
    )

with tab_price:
    st.subheader("Causal Double-ML and Structural Markdown Simulator")
    struct_e = st.slider("Structural Price Elasticity Override", -3.5, -0.5, -2.2, 0.1)
    disc_pct = st.slider("Candidate Markdown Depth (%)", 0, 25, 10, 5) / 100.0
    p_arr = alloc_df["sell_price"].to_numpy(float)
    u_cost = np.maximum(0.01, p_arr - alloc_df["stockout_penalty_cu"].to_numpy(float) / lens["cu"])
    q_base = alloc_df["lp_allocated_qty"].to_numpy(float)
    lift = (1.0 - disc_pct) ** struct_e
    d_profit = q_base * lift * (p_arr * (1.0 - disc_pct) - u_cost) - q_base * (p_arr - u_cost)
    st.metric("Simulated Portfolio Profit Delta", f"{sym}{float(np.sum(d_profit)):,.2f}")
    st.dataframe(data["elasticity"], width="stretch", hide_index=True)

with tab_gov:
    st.subheader("Scenario-Reactive Grounded Briefing and Drift Telemetry")
    live_p = ExecutiveBriefingPayload(
        horizon_days=int(sim_df["day_num"].nunique()),
        total_decisions=len(alloc_df),
        total_allocated_units=round(float(sim_df["allocated_units"].sum()), 2),
        avg_budget_shadow_price=round(float(sim_df["budget_shadow"].mean()), 4),
        avg_shelf_shadow_price=round(float(sim_df["shelf_shadow"].mean()), 4),
        min_conformal_coverage=round(min_cov, 4),
        mean_conformal_coverage=round(mean_cov, 4),
        smooth_segment_savings=round(
            float(
                data["metrics"]
                .loc[data["metrics"]["demand_regime"] == "Smooth", "net_savings"]
                .sum()
            ),
            2,
        ),
        max_psi_score=round(max_psi, 4),
        system_health_status=health,
        recommended_ops_action=str(data["drift"]["recommended_action"].max()),
    )
    st.markdown(render_executive_briefing(live_p))
    st.dataframe(data["drift"], width="stretch", hide_index=True)
    with st.expander("Inspect Live Pydantic Contract JSON"):
        st.json(live_p.model_dump())
