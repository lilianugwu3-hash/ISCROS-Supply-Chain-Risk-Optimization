"""
US16_T4 — Optimization Results Dashboard

Purpose:
    Display baseline vs risk-aware optimization comparison with
    executive-friendly KPIs, charts, and solution preview.
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Optimization Results",
    page_icon="🚚",
    layout="wide",
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("Optimization Results")

st.markdown(
    """
    Compare baseline cost-only optimization with the risk-aware MILP solution.
    """
)


# ============================================================
# FILE PATHS
# ============================================================

BASELINE_PATH = Path("outputs/optimization_results/baseline_solution.csv")
RISK_PATH = Path("outputs/optimization_results/risk_aware_solution.csv")
COMPARISON_PATH = Path("outputs/optimization_results/baseline_vs_risk_comparison.csv")


# ============================================================
# LOAD DATA
# ============================================================

if not BASELINE_PATH.exists() or not RISK_PATH.exists():
    st.warning("Optimization outputs not found. Run the ISCROS pipeline first.")
    st.stop()

baseline = pd.read_csv(BASELINE_PATH)
risk = pd.read_csv(RISK_PATH)

comparison = (
    pd.read_csv(COMPARISON_PATH)
    if COMPARISON_PATH.exists()
    else pd.DataFrame()
)


# ============================================================
# KPI CALCULATIONS
# ============================================================

baseline_cost = baseline["total_cost"].sum()
risk_cost = risk["total_cost"].sum()
cost_difference = risk_cost - baseline_cost

baseline_transit = (
    baseline["transit_days"].mean()
    if "transit_days" in baseline.columns
    else None
)

risk_transit = (
    risk["transit_days"].mean()
    if "transit_days" in risk.columns
    else None
)

baseline_risk = (
    baseline["route_risk_score"].mean()
    if "route_risk_score" in baseline.columns
    else None
)

risk_score = (
    risk["route_risk_score"].mean()
    if "route_risk_score" in risk.columns
    else None
)


# ============================================================
# EXECUTIVE KPIs
# ============================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Baseline Cost",
    f"${baseline_cost / 1_000_000:.2f}M",
)

col2.metric(
    "Risk-Aware Cost",
    f"${risk_cost / 1_000_000:.2f}M",
    delta=f"${cost_difference:,.2f}",
    delta_color="inverse",
)

if risk_transit is not None and baseline_transit is not None:
    col3.metric(
        "Transit Time",
        f"{risk_transit:.2f} days",
        delta=f"{risk_transit - baseline_transit:.2f}",
        delta_color="inverse",
    )
else:
    col3.metric(
        "Transit Time",
        "N/A",
    )

if risk_score is not None and baseline_risk is not None:
    col4.metric(
        "Route Risk",
        f"{risk_score:.4f}",
        delta=f"{risk_score - baseline_risk:.4f}",
        delta_color="inverse",
    )
else:
    col4.metric(
        "Route Risk",
        "N/A",
    )


st.divider()


# ============================================================
# COMPARISON TABLE
# ============================================================

st.subheader("Baseline vs Risk-Aware Comparison")

if not comparison.empty:
    st.dataframe(
        comparison,
        use_container_width=True,
    )
else:
    st.info("Comparison summary not available.")


# ============================================================
# TOTAL LOGISTICS COST COMPARISON
# ============================================================

plot_df = pd.DataFrame(
    [
        {
            "Model": "Baseline",
            "Total Logistics Cost": baseline_cost,
        },
        {
            "Model": "Risk-Aware",
            "Total Logistics Cost": risk_cost,
        },
    ]
)

fig = px.bar(
    plot_df,
    x="Model",
    y="Total Logistics Cost",
    text="Total Logistics Cost",
    color="Model",
    title="Total Logistics Cost Comparison",
    color_discrete_map={
        "Baseline": "#636EFA",
        "Risk-Aware": "#00CC96",
    },
)

fig.update_traces(
    texttemplate="$%{text:,.0f}",
    textposition="outside",
)

fig.update_layout(
    height=450,
    xaxis_tickangle=0,
    margin=dict(
        l=80,
        r=120,
        t=80,
        b=100,
    ),
    showlegend=False,
)

st.plotly_chart(
    fig,
    use_container_width=True,
)


# ============================================================
# AVERAGE TRANSIT DAYS COMPARISON
# ============================================================

if baseline_transit is not None and risk_transit is not None:

    transit_df = pd.DataFrame(
        [
            {
                "Model": "Baseline",
                "Average Transit Days": baseline_transit,
            },
            {
                "Model": "Risk-Aware",
                "Average Transit Days": risk_transit,
            },
        ]
    )

    fig = px.bar(
        transit_df,
        x="Model",
        y="Average Transit Days",
        text="Average Transit Days",
        color="Model",
        title="Average Transit Days Comparison",
        color_discrete_map={
            "Baseline": "#636EFA",
            "Risk-Aware": "#00CC96",
        },
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside",
    )

    fig.update_layout(
        height=450,
        xaxis_tickangle=0,
        margin=dict(
            l=80,
            r=120,
            t=80,
            b=100,
        ),
        showlegend=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# SELECTED ROUTE RISK DISTRIBUTION
# ============================================================

if "route_risk_score" in risk.columns:

    st.subheader("Selected Route Risk Distribution")

    fig = px.histogram(
        risk,
        x="route_risk_score",
        nbins=30,
        title="Risk-Aware Route Risk Distribution",
    )

    fig.update_layout(
        height=450,
        margin=dict(
            l=80,
            r=120,
            t=80,
            b=100,
        ),
        xaxis_title="Route Risk Score",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# SOLUTION PREVIEW
# ============================================================

st.subheader("Risk-Aware Solution Preview")

preview_columns = [
    "order_id",
    "product_id",
    "candidate_plant",
    "candidate_origin_port",
    "destination_port",
    "service_level",
    "mode_dsc",
    "transit_days",
    "route_risk_score",
    "total_cost",
]

available_preview_columns = [
    col for col in preview_columns
    if col in risk.columns
]

st.dataframe(
    risk[available_preview_columns].head(100),
    use_container_width=True,
)


# ============================================================
# BUSINESS INSIGHT
# ============================================================

st.success(
    """
    The risk-aware model reduces operational risk and transit exposure
    while maintaining near-equivalent logistics cost.
    """
)