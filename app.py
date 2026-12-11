import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nlp.executive_briefing import (
    ExecutiveBriefingPayload,
    answer_stakeholder_question,
    build_conjunctive_narrative,
    generate_grounded_llm_briefing,
    render_executive_briefing,
)
from optimizer.supply_chain_optimizer import solve_store_day_lp
from ui.story_charts import (
    build_capital_sankey,
    build_causal_profit_curve,
    build_conformal_fan,
    build_elasticity_forest,
    build_governance_psi,
    build_policy_waterfall,
    build_risk_bubble,
)

FULL_DB = Path("warehouse/decision_engine.duckdb")
DEMO_DB = Path("data/demo_gold.duckdb")
DB_PATH = FULL_DB if FULL_DB.exists() else DEMO_DB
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
    "Lakehouse (DuckDB + dbt) - Causal ML (EconML) -"
    " Mondrian Conformal (MAPIE) - Constrained OR (SciPy HiGHS) "
    " - Architected by Kudakwashe Antony Motsi"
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
    st.header("2. Policy and Operational Levers")
    sel_store = st.selectbox("Target Node / Store", sorted(data["forecasts"]["store_id"].unique()))
    sel_cat = st.selectbox(
        "Portfolio Segment", ["ALL"] + sorted(data["forecasts"]["cat_id"].unique())
    )
    budget_ratio = st.slider("Working Capital Budget Cap (%)", 40, 100, 85, 5) / 100.0
    cap_ratio = st.slider("Physical Shelf / Reserve Cap (%)", 40, 100, 85, 5) / 100.0
    demand_shock = st.slider("Exogenous Demand Surge (%)", -20, 40, 0, 5) / 100.0

CAT_LABELS = {
    "Grocery and Perishable Retail (Ocado / Sainsbury's)": {
        "FOODS": "FOODS",
        "HOUSEHOLD": "HOUSEHOLD",
        "HOBBIES": "HOBBIES",
    },
    "NHS Clinical Pharmacy and MedTech Supply": {
        "FOODS": "Acute and Trauma Meds",
        "HOUSEHOLD": "Cold-Chain Biologics",
        "HOBBIES": "Ward Consumables",
    },
    "Aviation and Defence Spare-Parts MRO (Rolls-Royce)": {
        "FOODS": "Turbine and Avionics",
        "HOUSEHOLD": "Airframe Structural",
        "HOBBIES": "Cabin and Ground Spares",
    },
    "Grid and Energy Balancing Reserve": {
        "FOODS": "Fast Frequency Reserve",
        "HOUSEHOLD": "Peak Thermal Dispatch",
        "HOBBIES": "Battery Storage Reserve",
    },
}

f_base = data["forecasts"][data["forecasts"]["store_id"] == sel_store].copy()
SKU_PREFIX = {
    "Grocery and Perishable Retail (Ocado / Sainsbury's)": {
        "FOODS": "FOODS",
        "HOUSEHOLD": "HOUSEHOLD",
        "HOBBIES": "HOBBIES",
    },
    "NHS Clinical Pharmacy and MedTech Supply": {
        "FOODS": "NHS-ACUTE",
        "HOUSEHOLD": "NHS-COLD",
        "HOBBIES": "NHS-WARD",
    },
    "Aviation and Defence Spare-Parts MRO (Rolls-Royce)": {
        "FOODS": "RR-TURB",
        "HOUSEHOLD": "RR-FRAME",
        "HOBBIES": "RR-GND",
    },
    "Grid and Energy Balancing Reserve": {
        "FOODS": "GRID-FFR",
        "HOUSEHOLD": "GRID-THERM",
        "HOBBIES": "GRID-BATT",
    },
}
for raw_c, pfx in SKU_PREFIX[lens_name].items():
    f_base["item_id"] = f_base["item_id"].str.replace(f"{raw_c}_", f"{pfx}_", regex=True)
f_base["cat_id"] = f_base["cat_id"].map(CAT_LABELS[lens_name]).fillna(f_base["cat_id"])
if sel_cat != "ALL":
    f_base = f_base[f_base["cat_id"] == sel_cat]
f_base["stockout_penalty_cu"] = f_base["stockout_penalty_cu"] * lens["cu"]
f_base["holding_cost_ch"] = f_base["holding_cost_ch"] * lens["ch"]

f_sim = f_base.copy()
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

d_last_b = f_base[f_base["day_num"] == f_base["day_num"].max()]
d_last_s = f_sim[f_sim["day_num"] == f_sim["day_num"].max()]
n_days = max(1, int(sim_df["day_num"].nunique()))


def _ev(df_day: pd.DataFrame, q_arr: np.ndarray) -> float:
    return float(np.sum(q_arr * df_day["stockout_penalty_cu"].to_numpy(float))) * n_days


q_un, _, _ = solve_store_day_lp(d_last_b, budget_ratio=1.0, capacity_ratio=1.0)
q_bd, _, _ = solve_store_day_lp(d_last_b, budget_ratio=budget_ratio, capacity_ratio=1.0)
q_cp, _, _ = solve_store_day_lp(d_last_b, budget_ratio=budget_ratio, capacity_ratio=cap_ratio)
q_ac, _, _ = solve_store_day_lp(d_last_s, budget_ratio=budget_ratio, capacity_ratio=cap_ratio)
base_val, bud_val, cap_val, active_val = (
    _ev(d_last_b, q_un),
    _ev(d_last_b, q_bd),
    _ev(d_last_b, q_cp),
    _ev(d_last_s, q_ac),
)

sym = lens["sym"]
max_psi = float(data["drift"]["psi_score"].max())
health = str(data["drift"]["health_status"].max())
min_cov = float(data["metrics"]["coverage_80"].min())
mean_cov = float(data["metrics"]["coverage_80"].mean())

live_p = ExecutiveBriefingPayload(
    horizon_days=n_days,
    total_decisions=len(alloc_df),
    total_allocated_units=round(float(sim_df["allocated_units"].sum()), 2),
    avg_budget_shadow_price=round(float(sim_df["budget_shadow"].mean()), 4),
    avg_shelf_shadow_price=round(float(sim_df["shelf_shadow"].mean()), 4),
    min_conformal_coverage=round(min_cov, 4),
    mean_conformal_coverage=round(mean_cov, 4),
    smooth_segment_savings=round(
        float(
            data["metrics"].loc[data["metrics"]["demand_regime"] == "Smooth", "net_savings"].sum()
        ),
        2,
    ),
    max_psi_score=round(max_psi, 4),
    system_health_status=health,
    recommended_ops_action=str(data["drift"]["recommended_action"].max()),
)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Decisions", f"{len(alloc_df):,}", help="Total store-day SKU replenishment decisions solved."
)
c2.metric(
    "Conformal SLA",
    f"{mean_cov * 100:.1f}%",
    help="Forecast Reliability Guarantee: share of actual demand inside the 80% risk band.",
)
c3.metric(
    "Capital Shadow",
    f"{sym}{sim_df['budget_shadow'].mean():.4f}/{sym}1",
    help="Return on Next 1.00 of Budget: extra value gained per unit of liquidity added.",
)
c4.metric(
    "Shelf Shadow",
    f"{sym}{sim_df['shelf_shadow'].mean():.4f}/u",
    help="Bottleneck Storage Value: extra value unlocked by adding 1 unit of physical space.",
)
c5.metric(
    "Drift Health",
    f"{health} ({max_psi:.3f})",
    help="Model Safety Check: confirms live data matches training baseline (PSI < 0.10).",
)

tab_cfo, tab_sc, tab_price, tab_gov = st.tabs(
    [
        "1. CFO and Policy Story",
        "2. Risk and Conformal X-Ray",
        "3. Causal Elasticity Lab",
        "4. Governance and Briefing",
    ]
)

with tab_cfo:
    st.subheader(f"Capital Allocation Flow and Value Bridge - {lens_name}")
    col_l, col_r = st.columns([1.2, 1.0])
    col_l.plotly_chart(build_capital_sankey(alloc_df), width="stretch")
    col_r.plotly_chart(
        build_policy_waterfall(base_val, bud_val, cap_val, active_val, sym), width="stretch"
    )
    narr = build_conjunctive_narrative(alloc_df, live_p, sym, domain_lens=lens_name)
    n1_c, n2_c, n3_c = st.columns(3)
    n1_c.info(f"**1. Situation (What and Who)**\n\n{narr['situation']}")
    n2_c.warning(f"**2. Mechanism (Why)**\n\n{narr['mechanism']}")
    n3_c.success(f"**3. Action (What Next)**\n\n{narr['action']}")
with tab_sc:
    st.subheader("Mondrian Conformal Fan and Portfolio Risk-Return Matrix")
    c_a, c_b = st.columns(2)
    sel_reg = c_a.selectbox("Syntetos-Boylan Regime", sorted(alloc_df["demand_regime"].unique()))
    r_sub = alloc_df[alloc_df["demand_regime"] == sel_reg]
    sel_sku = c_b.selectbox("Target SKU", sorted(r_sub["item_id"].unique()))
    g1, g2 = st.columns(2)
    g1.plotly_chart(
        build_conformal_fan(r_sub[r_sub["item_id"] == sel_sku], sel_sku, sel_reg), width="stretch"
    )
    g2.plotly_chart(build_risk_bubble(alloc_df), width="stretch")

with tab_price:
    st.subheader("Causal Double-ML Profit Response and Category Elasticity")
    s1_c, s2_c = st.columns(2)
    struct_e = s1_c.slider("Structural Price Elasticity Override", -3.5, -0.5, -2.2, 0.1)
    disc_pct = s2_c.slider("Candidate Markdown Depth (%)", 0, 25, 10, 5) / 100.0
    p1, p2 = st.columns(2)
    p1.plotly_chart(
        build_causal_profit_curve(alloc_df, struct_e, disc_pct, lens["cu"], sym), width="stretch"
    )
    e_df = data["elasticity"].copy()
e_df["cat_id"] = e_df["cat_id"].map(CAT_LABELS[lens_name]).fillna(e_df["cat_id"])
p2.plotly_chart(build_elasticity_forest(e_df), width="stretch")

with tab_gov:
    st.subheader("Autonomous Drift Telemetry and Grounded Executive Briefing")
    gv1, gv2 = st.columns([1.0, 1.2])
    gv1.plotly_chart(build_governance_psi(data["drift"]), width="stretch")
    brief_txt, engine_tag = generate_grounded_llm_briefing(live_p, narr)
    gv2.caption(f"Explainability Engine: {engine_tag}")
    gv2.markdown(render_executive_briefing(live_p))
    q_in = gv2.text_input(
        "Ask the Engine (Who was rationed? Why did value shift? Is drift safe?)",
        "Who was rationed and why?",
    )
    gv2.success(answer_stakeholder_question(q_in, alloc_df, live_p, sym, domain_lens=lens_name))
