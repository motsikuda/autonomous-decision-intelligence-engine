"""Plotly storytelling visualizers linking data, causality, risk, and OR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def build_capital_sankey(alloc_df: pd.DataFrame) -> go.Figure:
    """Trace capital and unit allocation from Category - - vs Rationed."""
    df = alloc_df.copy()
    df["fulfilled"] = np.minimum(df["lp_allocated_qty"], df["optimal_order_qty"])
    df["rationed"] = np.maximum(0.0, df["optimal_order_qty"] - df["lp_allocated_qty"])
    cats = sorted(df["cat_id"].unique().tolist())
    pref = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
    regs = [r for r in pref if r in set(df["demand_regime"])]
    outcomes = ["Fulfilled Order Q*", "Rationed / Stockout Risk"]
    labels = cats + regs + outcomes
    idx = {name: i for i, name in enumerate(labels)}
    src, tgt, val, col = [], [], [], []
    for (c, r), g in df.groupby(["cat_id", "demand_regime"]):
        tot = float(g["optimal_order_qty"].sum())
        if tot > 0:
            src.append(idx[c])
            tgt.append(idx[r])
            val.append(round(tot, 1))
            col.append("rgba(14,116,144,0.32)")
    for r, g in df.groupby("demand_regime"):
        f_v, r_v = float(g["fulfilled"].sum()), float(g["rationed"].sum())
        if f_v > 0:
            src.append(idx[r])
            tgt.append(idx[outcomes[0]])
            val.append(round(f_v, 1))
            col.append("rgba(22,163,74,0.38)")
        if r_v > 0:
            src.append(idx[r])
            tgt.append(idx[outcomes[1]])
            val.append(round(r_v, 1))
            col.append("rgba(220,38,38,0.38)")
    fig = go.Figure(
        go.Sankey(
            node=dict(pad=16, thickness=18, label=labels, color="#0f172a"),
            link=dict(source=src, target=tgt, value=val, color=col),
        )
    )
    fig.update_layout(
        title="Capital and Inventory Allocation Flow (Who Gets Funded vs. Rationed)",
        height=330,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def build_policy_waterfall(
    base_val: float, bud_val: float, cap_val: float, active_val: float, sym: str
) -> go.Figure:
    """Decompose why portfolio economic value shifted from baseline to active policy."""
    d_bud = 0.0 if abs(bud_val - base_val) < 1.0 else bud_val - base_val
    d_cap = 0.0 if abs(cap_val - bud_val) < 1.0 else cap_val - bud_val
    d_shk = 0.0 if abs(active_val - cap_val) < 1.0 else active_val - cap_val
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "total"],
            x=["Unconstrained", "Budget Cap", "Shelf Cap", "Demand Surge", "Active LP Value"],
            y=[base_val, d_bud, d_cap, d_shk, active_val],
            texttemplate="%{y:,.0f}",
            connector={"line": {"color": "#64748b"}},
        )
    )
    deltas = {"Budget Cap": d_bud, "Shelf Cap": d_cap, "Demand Surge": d_shk}
    dom_k = max(deltas, key=lambda k: abs(deltas[k]))
    if abs(deltas[dom_k]) >= 1.0:
        y_pos = (
            bud_val if dom_k == "Budget Cap" else (cap_val if dom_k == "Shelf Cap" else active_val)
        )
        fig.add_annotation(
            x=dom_k,
            y=y_pos,
            text=f"Primary Driver: {dom_k} ({sym}{deltas[dom_k]:,.0f})",
            showarrow=True,
            arrowhead=2,
            ay=-34,
            bgcolor="rgba(15,23,42,0.88)",
            font=dict(color="#f8fafc", size=11),
        )
    deltas = {"Budget Cap": d_bud, "Shelf Cap": d_cap, "Demand Surge": d_shk}
    dom_k = max(deltas, key=lambda k: abs(deltas[k]))
    if abs(deltas[dom_k]) >= 1.0:
        y_pos = (
            bud_val if dom_k == "Budget Cap" else (cap_val if dom_k == "Shelf Cap" else active_val)
        )
        fig.add_annotation(
            x=dom_k,
            y=y_pos,
            text=f"Primary Driver: {dom_k} ({sym}{deltas[dom_k]:,.0f})",
            showarrow=True,
            arrowhead=2,
            ay=-34,
            bgcolor="rgba(15,23,42,0.88)",
            font=dict(color="#f8fafc", size=11),
        )
    fig.update_layout(
        title=f"Counterfactual Value Bridge ({sym}) - Why Economic Value Shifted",
        height=330,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def build_conformal_fan(sku_df: pd.DataFrame, sku_id: str, regime: str) -> go.Figure:
    """Plot 80% Mondrian conformal ribbon, actual demand, LP order Q*, and stockout events."""
    d = sku_df.sort_values("day_num")
    so = d[d["units_sold"] > d["lp_allocated_qty"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=d["day_num"], y=d["pred_p90"], mode="lines", line=dict(width=0), showlegend=False
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["day_num"],
            y=d["pred_p10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(22,163,74,0.22)",
            name="80% Conformal Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["day_num"],
            y=d["units_sold"],
            mode="lines+markers",
            name="Actual Demand",
            line=dict(color="#0f172a", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["day_num"],
            y=d["lp_allocated_qty"],
            mode="lines",
            name="LP Order Q*",
            line=dict(color="#2563eb", dash="dash", width=2),
        )
    )
    if not so.empty:
        fig.add_trace(
            go.Scatter(
                x=so["day_num"],
                y=so["units_sold"],
                mode="markers",
                name="Stockout Event",
                marker=dict(color="#dc2626", size=10, symbol="x"),
            )
        )
    fig.update_layout(
        title=f"{sku_id} ({regime}): Conformal Risk Band, Order Policy Q*, and Stockout Events",
        hovermode="x unified",
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def build_risk_bubble(alloc_df: pd.DataFrame) -> go.Figure:
    """Plot SKU Risk-Return Matrix: Conformal Width vs Stockout Penalty sized by LP Units."""
    g = alloc_df.groupby(["item_id", "cat_id", "demand_regime"], as_index=False).agg(
        p90=("pred_p90", "mean"),
        p10=("pred_p10", "mean"),
        cu=("stockout_penalty_cu", "mean"),
        qty=("lp_allocated_qty", "sum"),
    )
    g["uncertainty_width"] = np.maximum(0.05, g["p90"] - g["p10"])
    g = g.sort_values("qty", ascending=False).head(150)
    fig = go.Figure()
    for reg, sub in g.groupby("demand_regime"):
        fig.add_trace(
            go.Scatter(
                x=sub["uncertainty_width"],
                y=sub["cu"],
                mode="markers",
                name=str(reg),
                text=sub["item_id"],
                marker=dict(size=np.clip(np.sqrt(sub["qty"]) * 1.4, 7, 34), opacity=0.75),
            )
        )
    fig.update_layout(
        title="SKU Risk-Return Matrix (Who Drives Risk vs. Capital Allocation)",
        xaxis_title="Mean 80% Conformal Interval Width (Units)",
        yaxis_title="Stockout Underage Penalty (cu)",
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def build_causal_profit_curve(
    alloc_df: pd.DataFrame, struct_e: float, active_disc: float, cu_mult: float, sym: str
) -> go.Figure:
    """Plot concave markdown profit response curve with break-even rule and active slider marker."""
    p_arr = alloc_df["sell_price"].to_numpy(float)
    u_cost = np.maximum(0.01, p_arr - alloc_df["stockout_penalty_cu"].to_numpy(float) / cu_mult)
    q_base = alloc_df["lp_allocated_qty"].to_numpy(float)
    base_prof = float(np.sum(q_base * (p_arr - u_cost)))
    discs = np.linspace(0.0, 0.25, 26)
    deltas = [
        float(np.sum(q_base * ((1.0 - d) ** struct_e) * (p_arr * (1.0 - d) - u_cost))) - base_prof
        for d in discs
    ]
    act_d = (
        float(
            np.sum(
                q_base * ((1.0 - active_disc) ** struct_e) * (p_arr * (1.0 - active_disc) - u_cost)
            )
        )
        - base_prof
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=discs * 100.0,
            y=deltas,
            mode="lines",
            name="Net Profit Delta",
            line=dict(color="#0f766e", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[active_disc * 100.0],
            y=[act_d],
            mode="markers",
            name="Selected Markdown",
            marker=dict(color="#dc2626", size=12),
        )
    )
    best_i = int(np.argmax(deltas))
    fig.add_annotation(
        x=float(discs[best_i] * 100.0),
        y=float(deltas[best_i]),
        text=f"Causal Optimum: {discs[best_i] * 100:.0f}% ({sym}{deltas[best_i]:,.0f})",
        showarrow=True,
        arrowhead=2,
        ay=-32,
        bgcolor="rgba(15,118,110,0.92)",
        font=dict(color="#ffffff", size=11),
    )
    best_i = int(np.argmax(deltas))
    fig.add_annotation(
        x=float(discs[best_i] * 100.0),
        y=float(deltas[best_i]),
        text=f"Causal Optimum: {discs[best_i] * 100:.0f}% ({sym}{deltas[best_i]:,.0f})",
        showarrow=True,
        arrowhead=2,
        ay=-32,
        bgcolor="rgba(15,118,110,0.92)",
        font=dict(color="#ffffff", size=11),
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748b")
    fig.update_layout(
        title=f"Causal Markdown Profit-Response Curve ({sym})",
        xaxis_title="Candidate Markdown Depth (%)",
        yaxis_title=f"Portfolio Profit Delta ({sym})",
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def build_elasticity_forest(elast_df: pd.DataFrame) -> go.Figure:
    """Plot EconML causal price elasticity estimates across product categories."""
    e_col = next(
        (c for c in elast_df.columns if "elasticity" in c or "ate" in c), elast_df.columns[-1]
    )
    c_col = "cat_id" if "cat_id" in elast_df.columns else elast_df.columns[0]
    df = elast_df.sort_values(e_col)
    fig = go.Figure(
        go.Bar(
            x=df[e_col],
            y=df[c_col],
            orientation="h",
            marker_color="#1d4ed8",
            text=df[e_col].round(3),
            textposition="auto",
        )
    )
    fig.add_vline(
        x=-1.0, line_dash="dash", line_color="#dc2626", annotation_text="Unit Elastic (-1.0)"
    )
    fig.update_layout(
        title="EconML Structural Price Elasticity by Category",
        xaxis_title="Causal Price Elasticity",
        yaxis_title="Category",
        height=320,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig


def build_governance_psi(drift_df: pd.DataFrame) -> go.Figure:
    """Plot feature PSI drift scores against Amber (0.10) and Red (0.25) governance thresholds."""
    f_col = "feature_name" if "feature_name" in drift_df.columns else drift_df.columns[0]
    df = drift_df.sort_values("psi_score", ascending=True)
    colors = [
        "#16a34a" if v < 0.1 else ("#d97706" if v < 0.25 else "#dc2626") for v in df["psi_score"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df["psi_score"],
            y=df[f_col],
            orientation="h",
            marker_color=colors,
            text=df["psi_score"].round(4),
            textposition="auto",
        )
    )
    fig.add_vline(x=0.10, line_dash="dash", line_color="#d97706", annotation_text="Amber (0.10)")
    fig.add_vline(x=0.25, line_dash="dash", line_color="#dc2626", annotation_text="Retrain (0.25)")
    fig.update_layout(
        title="Autonomous Drift Governance (PSI vs. SLA Thresholds)",
        xaxis_title="Population Stability Index (PSI)",
        yaxis_title="Monitored Feature",
        height=300,
        margin=dict(l=10, r=10, t=42, b=10),
    )
    return fig
