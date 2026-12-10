import sys
from pathlib import Path

import altair as alt
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nlp.executive_briefing import extract_executive_state, render_executive_briefing
from optimizer.supply_chain_optimizer import recommend_markdowns, solve_store_day_lp

DB_PATH = Path("warehouse/decision_engine.duckdb")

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
            "shadows": con.execute("SELECT * FROM main_gold.mart_shadow_prices").df(),
            "drift": con.execute("SELECT * FROM main_gold.mart_drift_telemetry").df(),
        }
    finally:
        con.close()


st.title("Autonomous Retail and Supply-Chain Decision Intelligence Engine")
st.caption(
    "Medallion Lakehouse (DuckDB + dbt) - Causal ML (EconML) - "
    "Mondrian Conformal (MAPIE) - Constrained OR (SciPy HiGHS)"
)

if not DB_PATH.exists():
    st.error(
        "Warehouse not found at warehouse/decision_engine.duckdb. Run `python src/run_pipeline.py`."
    )
    st.stop()

data = load_gold_tables()
payload = extract_executive_state(DB_PATH)

with st.sidebar:
    st.header("Decision Control Parameters")
    sel_store = st.selectbox("Target Store", sorted(data["forecasts"]["store_id"].unique()))
    sel_cat = st.selectbox(
        "Category Filter", ["ALL"] + sorted(data["forecasts"]["cat_id"].unique())
    )
    budget_ratio = st.slider("Working Capital Budget Cap (%)", 40, 100, 85, 5) / 100.0
    cap_ratio = st.slider("Warehouse Shelf Capacity Cap (%)", 40, 100, 85, 5) / 100.0
    sim_markdown = st.slider("Counterfactual Markdown Shock (%)", 0, 25, 10, 5) / 100.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Out-of-Time Decisions", f"{payload.total_decisions:,}")
c2.metric("Mean Conformal Coverage", f"{payload.mean_conformal_coverage * 100:.1f}%")
c3.metric("Avg Capital Shadow Price", f"${payload.avg_budget_shadow_price:.4f}")
c4.metric("Max Feature PSI", f"{payload.max_psi_score:.4f}")
c5.metric("Autonomous Health", payload.system_health_status)

tab_cfo, tab_sc, tab_price, tab_gov = st.tabs(
    [
        "1. CFO Capital and Shadow Prices",
        "2. Supply Chain Conformal X-Ray",
        "3. Causal Markdown Lab",
        "4. Governance and Grounded Briefing",
    ]
)

f_sub = data["forecasts"][data["forecasts"]["store_id"] == sel_store].copy()
if sel_cat != "ALL":
    f_sub = f_sub[f_sub["cat_id"] == sel_cat]

with tab_cfo:
    st.subheader(f"Live HiGHS Linear Program: {sel_store} ({sel_cat})")
    sim_rows = []
    for d_num, grp in f_sub.groupby("day_num", sort=True):
        q_lp, sb, ss = solve_store_day_lp(grp, budget_ratio=budget_ratio, capacity_ratio=cap_ratio)
        sim_rows.append(
            {
                "day_num": int(d_num),
                "budget_shadow_price": sb,
                "shelf_shadow_price": ss,
                "constrained_units": float(np.sum(q_lp)),
                "unconstrained_units": float(grp["optimal_order_qty"].sum()),
            }
        )
    sim_df = pd.DataFrame(sim_rows)
    m1, m2, m3 = st.columns(3)
    m1.metric("Simulated Budget Shadow Price", f"${sim_df['budget_shadow_price'].mean():.4f} / $1")
    m2.metric("Simulated Shelf Shadow Price", f"${sim_df['shelf_shadow_price'].mean():.4f} / unit")
    m3.metric("Constrained Units Allocated", f"{sim_df['constrained_units'].sum():,.0f}")
    ch_shadow = (
        alt.Chart(sim_df)
        .mark_line(point=True, color="#1f77b4")
        .encode(
            x="day_num:O",
            y="budget_shadow_price:Q",
            tooltip=["day_num", "budget_shadow_price", "shelf_shadow_price", "constrained_units"],
        )
        .properties(
            height=280, title="Daily Marginal Return on Working Capital ($ Profit per $1 Budget)"
        )
    )
    st.altair_chart(ch_shadow, use_container_width=True)

with tab_sc:
    st.subheader("SKU-Level Mondrian Conformal Interval and Newsvendor Order Trajectory")
    regimes = sorted(f_sub["demand_regime"].unique())
    sel_reg = st.selectbox("Syntetos-Boylan Demand Regime", regimes)
    reg_sub = f_sub[f_sub["demand_regime"] == sel_reg]
    skus = sorted(reg_sub["item_id"].unique())
    sel_sku = st.selectbox("Inspect SKU", skus)
    sku_df = reg_sub[reg_sub["item_id"] == sel_sku].sort_values("day_num")
    band = (
        alt.Chart(sku_df)
        .mark_area(opacity=0.25, color="#2ca02c")
        .encode(x="day_num:O", y="pred_p10:Q", y2="pred_p90:Q")
    )
    actual = (
        alt.Chart(sku_df)
        .mark_line(point=True, color="#111111")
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
                "prob_nonzero",
            ],
        )
    )
    order_ln = (
        alt.Chart(sku_df)
        .mark_line(strokeDash=[5, 4], color="#d62728")
        .encode(x="day_num:O", y="optimal_order_qty:Q")
    )
    st.altair_chart(
        (band + actual + order_ln).properties(
            height=300,
            title=f"{sel_sku} ({sel_reg}): 80% Conformal Band, Actual Sales, and Order Q*",
        ),
        use_container_width=True,
    )

with tab_price:
    st.subheader("Causal Double-ML Elasticity and Counterfactual Markdown Simulator")
    st.dataframe(data["elasticity"], use_container_width=True, hide_index=True)
    merged_p = f_sub.merge(
        data["elasticity"][["cat_id", "demand_regime", "price_elasticity"]],
        on=["cat_id", "demand_regime"],
        how="left",
    )
    merged_p["constrained_order_qty"] = merged_p["optimal_order_qty"]
    md_res = recommend_markdowns(merged_p)
    st.metric(
        "SKUs Benefiting from Optimal Markdown", int((md_res["recommended_markdown_pct"] > 0).sum())
    )

with tab_gov:
    st.subheader("Autonomous Drift Telemetry and Grounded Executive Briefing")
    st.markdown(render_executive_briefing(payload))
    st.dataframe(data["drift"], use_container_width=True, hide_index=True)
    st.dataframe(data["metrics"], use_container_width=True, hide_index=True)
    with st.expander("Inspect Immutable Pydantic JSON Contract"):
        st.json(payload.model_dump())
