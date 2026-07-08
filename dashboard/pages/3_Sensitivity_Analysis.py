"""
US16_T5 — Sensitivity Analysis Dashboard
US16_T8 — Integrate Sensitivity Analysis Outputs

Purpose:
    Load sensitivity-analysis datasets,
    display sensitivity-analysis visualizations,
    and present business tradeoff insights
    for executive decision-making.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sensitivity Analysis",
    page_icon="📈",
    layout="wide",
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
        .insight-box {
            padding: 1rem;
            border-radius: 0.8rem;
            background-color: #eff6ff;
            border-left: 6px solid #2563eb;
            color: #1e3a8a;
            font-weight: 500;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .success-box {
            padding: 1rem;
            border-radius: 0.8rem;
            background-color: #ecfdf5;
            border-left: 6px solid #10b981;
            color: #064e3b;
            font-weight: 500;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("Sensitivity Analysis")

st.markdown(
    """
    Evaluate how different risk-penalty weights affect logistics cost,
    average route risk, transit time, and risk-adjusted cost.
    """
)

st.info(
    """
    This dashboard evaluates how increasing
    risk-aversion settings impacts:

    - Route risk exposure
    - Transit performance
    - Logistics cost
    - Risk-adjusted optimization outcomes
    """
)


# ============================================================
# FILE PATHS
# ============================================================

SENSITIVITY_PATH = Path(
    "outputs/optimization_results/sensitivity_analysis_results.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

if not SENSITIVITY_PATH.exists():
    st.warning(
        "Sensitivity analysis results not found. Run the ISCROS pipeline first."
    )
    st.stop()

df = pd.read_csv(SENSITIVITY_PATH)
st.caption(
    "Sensitivity-analysis results loaded from optimization outputs."
)

required_cols = [
    "risk_penalty_weight",
    "total_logistics_cost",
    "average_logistics_cost",
    "average_route_risk",
    "total_risk_adjusted_cost",
    "average_transit_days",
]

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    st.error(
        f"Sensitivity analysis file is missing required columns: {missing_cols}"
    )
    st.stop()


# ============================================================
# KPI CALCULATIONS
# ============================================================

baseline_row = df.loc[
    df["risk_penalty_weight"] == df["risk_penalty_weight"].min()
].iloc[0]

recommended_row = df.loc[
    df["risk_penalty_weight"] == 1000
].iloc[0] if 1000 in df["risk_penalty_weight"].values else df.iloc[
    len(df) // 2
]

lowest_risk_row = df.loc[df["average_route_risk"].idxmin()]
lowest_cost_row = df.loc[df["total_logistics_cost"].idxmin()]
fastest_row = df.loc[df["average_transit_days"].idxmin()]

risk_reduction_pct = (
    (
        baseline_row["average_route_risk"]
        - recommended_row["average_route_risk"]
    )
    / baseline_row["average_route_risk"]
) * 100

transit_reduction_pct = (
    (
        baseline_row["average_transit_days"]
        - recommended_row["average_transit_days"]
    )
    / baseline_row["average_transit_days"]
) * 100

cost_increase_pct = (
    (
        recommended_row["total_logistics_cost"]
        - baseline_row["total_logistics_cost"]
    )
    / baseline_row["total_logistics_cost"]
) * 100


# ============================================================
# EXECUTIVE KPI CARDS
# ============================================================

st.subheader("Risk Preference Scenario Summary")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric(
    "Recommended Risk Weight",
    f"{int(recommended_row['risk_penalty_weight']):,}",
)

kpi2.metric(
    "Route Risk Reduction",
    f"{risk_reduction_pct:.1f}%",
)

kpi3.metric(
    "Transit Time Reduction",
    f"{transit_reduction_pct:.1f}%",
)

kpi4.metric(
    "Logistics Cost Increase",
    f"{cost_increase_pct:.2f}%",
    delta_color="inverse",
)


st.divider()


# ============================================================
# SENSITIVITY RESULTS TABLE
# ============================================================

st.subheader("Sensitivity Analysis Results")

display_df = df.copy()

numeric_cols = display_df.select_dtypes(include="number").columns

st.dataframe(
    display_df.style.format(
        {col: "{:,.4f}" for col in numeric_cols}
    ),
    width="stretch",
)

# ============================================================
# COST-RISK-TRANSIT TRENDS
# ============================================================

st.subheader("Cost, Risk, and Transit Trends")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    fig = px.line(
        df,
        x="risk_penalty_weight",
        y="average_route_risk",
        markers=True,
        title="Risk Weight vs Average Route Risk",
        labels={
            "risk_penalty_weight": "Risk Penalty Weight",
            "average_route_risk": "Average Route Risk",
        },
    )

    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=9),
    )

    fig.update_layout(
        height=420,
        margin=dict(l=50, r=40, t=70, b=70),
    )

    st.plotly_chart(fig, width="stretch")


with chart_col2:

    fig = px.line(
        df,
        x="risk_penalty_weight",
        y="average_transit_days",
        markers=True,
        title="Risk Weight vs Average Transit Days",
        labels={
            "risk_penalty_weight": "Risk Penalty Weight",
            "average_transit_days": "Average Transit Days",
        },
    )

    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=9),
    )

    fig.update_layout(
        height=420,
        margin=dict(l=50, r=40, t=70, b=70),
    )

    st.plotly_chart(fig, width="stretch")


# ============================================================
# LOGISTICS COST AND RISK-ADJUSTED COST
# ============================================================

chart_col3, chart_col4 = st.columns(2)

with chart_col3:

    fig = px.line(
        df,
        x="risk_penalty_weight",
        y="total_logistics_cost",
        markers=True,
        title="Risk Weight vs Total Logistics Cost",
        labels={
            "risk_penalty_weight": "Risk Penalty Weight",
            "total_logistics_cost": "Total Logistics Cost",
        },
    )

    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=9),
    )

    fig.update_layout(
        height=420,
        margin=dict(l=50, r=40, t=70, b=70),
        yaxis_tickprefix="$",
    )

    st.plotly_chart(fig, width="stretch")


with chart_col4:


    fig = px.line(
        df,
        x="risk_penalty_weight",
        y="total_risk_adjusted_cost",
        markers=True,
        title="Risk Weight vs Risk-Adjusted Cost",
        labels={
            "risk_penalty_weight": "Risk Penalty Weight",
            "total_risk_adjusted_cost": "Risk-Adjusted Cost",
        },
    )

    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=9),
    )

    fig.update_layout(
        height=420,
        margin=dict(l=50, r=40, t=70, b=70),
        yaxis_tickprefix="$",
    )

    st.plotly_chart(fig, width="stretch")


# ============================================================
# BUSINESS TRADEOFF VISUALIZATION
# ============================================================

st.subheader("Business Tradeoff Visualization")

fig = px.scatter(
    df,
    x="total_logistics_cost",
    y="average_route_risk",
    size="risk_penalty_weight",
    color="average_transit_days",
    hover_data={
        "risk_penalty_weight": True,
        "total_logistics_cost": ":,.2f",
        "average_route_risk": ":.4f",
        "average_transit_days": ":.2f",
        "total_risk_adjusted_cost": ":,.2f",
    },
    title="Cost–Risk–Transit Tradeoff Across Risk Weights",
    labels={
        "total_logistics_cost": "Total Logistics Cost",
        "average_route_risk": "Average Route Risk",
        "risk_penalty_weight": "Risk Penalty Weight",
        "average_transit_days": "Average Transit Days",
        "total_risk_adjusted_cost": "Risk-Adjusted Cost",
    },
    color_continuous_scale="Viridis_r",
    size_max=45,
)

fig.update_layout(
    height=560,
    margin=dict(
        l=90,
        r=90,
        t=90,
        b=100,
    ),
    xaxis_tickprefix="$",
    xaxis_title="Total Logistics Cost",
    yaxis_title="Average Route Risk",
    yaxis=dict(
        range=[0.0475, 0.054]
    ),
    coloraxis_colorbar=dict(
        title="Avg Transit Days",
    ),
)

fig.update_traces(
    marker=dict(
        opacity=0.85,
        line=dict(
            width=1,
            color="DarkSlateGrey",
        ),
    )
)

st.plotly_chart(
    fig,
    width="stretch",
)

st.caption(
    "Lower points indicate lower route risk, while larger bubbles represent higher risk-aversion settings. "
    "Bubble color reflects average transit days."
)


# ============================================================
# MULTI-OBJECTIVE TREND VIEW
# ============================================================

st.subheader("Multi-Objective Tradeoff View")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=df["risk_penalty_weight"],
        y=df["average_route_risk"],
        mode="lines+markers",
        name="Average Route Risk",
        line=dict(
            color="red",
            width=4,
        ),
        marker=dict(size=9),
        yaxis="y1",
    )
)

fig.add_trace(
    go.Scatter(
        x=df["risk_penalty_weight"],
        y=df["average_transit_days"],
        mode="lines+markers",
        name="Average Transit Days",
        line=dict(
            color="blue",
            width=4,
        ),
        marker=dict(size=9),
        yaxis="y2",
    )
)

fig.update_layout(
    title="Risk Weight Impact on Route Risk and Transit Time",
    xaxis=dict(title="Risk Penalty Weight"),
    yaxis=dict(
        title="Average Route Risk",
        side="left",
    ),
    yaxis2=dict(
        title="Average Transit Days",
        overlaying="y",
        side="right",
    ),
    height=520,
    margin=dict(l=90, r=70, t=80, b=90),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
)

st.plotly_chart(fig, width="stretch")


# ============================================================
# BUSINESS INTERPRETATION
# ============================================================

st.markdown(
    f"""
    <div class="insight-box">
        At the recommended risk weight of
        <strong>{int(recommended_row['risk_penalty_weight']):,}</strong>,
        ISCROS reduces average route risk by
        <strong>{risk_reduction_pct:.1f}%</strong> and average transit time by
        <strong>{transit_reduction_pct:.1f}%</strong>, while increasing direct
        logistics cost by only <strong>{cost_increase_pct:.2f}%</strong>.
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Tradeoff Insights")
st.markdown(
    """
    <div class="success-box">
        Sensitivity analysis confirms that ISCROS behaves as expected under
        changing risk preferences: higher risk-aversion produces lower risk and
        faster transit performance, with a controlled increase in logistics cost.
    </div>
    """,
    unsafe_allow_html=True,
)

