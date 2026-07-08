"""
US16_T3 — Risk Analytics Dashboard

Purpose:
    Display delay-risk distributions, risk segmentation,
    and average risk by distance band.
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Risk Analytics",
    page_icon="⚠️",
    layout="wide",
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("Risk Analytics")

st.markdown(
    "Analyze predicted delivery-risk patterns across orders, distance bands, and risk levels."
)


# ============================================================
# FILE PATHS
# ============================================================

RISK_DATA_PATH = Path("outputs/risk_mapping/final_risk_mapping_dataset.csv")
AGG_RISK_PATH = Path("outputs/risk_mapping/aggregated_route_risk.csv")


# ============================================================
# LOAD DATA
# ============================================================

if not RISK_DATA_PATH.exists():
    st.warning("Risk mapping dataset not found. Run the ISCROS pipeline first.")
    st.stop()

risk_df = pd.read_csv(RISK_DATA_PATH)


# ============================================================
# RISK LEVEL STANDARDIZATION
# ============================================================

if "risk_level" in risk_df.columns:

    risk_df["risk_level"] = (
        risk_df["risk_level"]
        .fillna("No Risk")
        .astype(str)
        .str.strip()
    )

else:

    risk_df["risk_level"] = "No Risk"


# ============================================================
# RISK COLOR MAP
# ============================================================

risk_color_map = {
    "No Risk": "green",
    "Low Risk": "lightgreen",
    "Medium Risk": "gold",
    "High Risk": "red",
}


# ============================================================
# RISK LEVEL ORDER
# ============================================================

risk_level_order = [
    "No Risk",
    "Low Risk",
    "Medium Risk",
    "High Risk",
]

# ============================================================
# KPI CARDS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Orders",
    f"{len(risk_df):,}",
)

if "delay_risk_probability" in risk_df.columns:
    col2.metric(
        "Average Delay Risk",
        f"{risk_df['delay_risk_probability'].mean():.4f}",
    )

    col3.metric(
        "Max Delay Risk",
        f"{risk_df['delay_risk_probability'].max():.4f}",
    )
else:
    col2.metric("Average Delay Risk", "N/A")
    col3.metric("Max Delay Risk", "N/A")

high_risk_count = risk_df[
    risk_df["risk_level"] == "High Risk"
].shape[0]

col4.metric(
    "High-Risk Orders",
    f"{high_risk_count:,}",
)


st.divider()


# ============================================================
# DELAY RISK DISTRIBUTION
# ============================================================

st.subheader("Delay Risk Distribution")

if "delay_risk_probability" in risk_df.columns:
    fig = px.histogram(
        risk_df,
        x="delay_risk_probability",
        nbins=40,
        title="Distribution of Predicted Delay Risk",
        labels={
            "delay_risk_probability": "Delay Risk Probability",
        },
    )

    fig.update_layout(
        height=430,
        margin=dict(l=60, r=40, t=80, b=80),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )
else:
    st.info("Delay risk probability column is not available.")


# ============================================================
# RISK SEGMENTATION
# ============================================================

st.subheader("Risk Segmentation")

if "risk_level" in risk_df.columns:

    risk_counts = (
        risk_df["risk_level"]
        .value_counts()
        .reset_index()
    )

    risk_counts.columns = [
        "Risk Level",
        "Order Count",
    ]

    color_map = {
        "Low Risk": "green",
        "Medium Risk": "gold",
        "High Risk": "red",
    }

    fig = px.bar(
        risk_counts,
        x="Risk Level",
        y="Order Count",
        color="Risk Level",
        text="Order Count",
        title="Order Count by Risk Level",
        color_discrete_map=color_map,
    )

    fig.update_traces(
    textposition="outside",
    marker_line_width=1.5,
    marker_line_color="black",
    )

    fig.update_layout(
    height=500,
    showlegend=False,
    bargap=0.25,
    margin=dict(
        l=70,
        r=40,
        t=80,
        b=80,
    ),
)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# AVERAGE RISK BY DISTANCE BAND
# ============================================================

st.subheader("Average Risk by Distance Band")

if AGG_RISK_PATH.exists():

    aggregated = pd.read_csv(AGG_RISK_PATH)

    risk_col = (
        "route_risk_score"
        if "route_risk_score" in aggregated.columns
        else "average_delay_risk"
    )

    distance_order = [
        "0-100 km",
        "101-300 km",
        "301-600 km",
        "601-1000 km",
        "1001-2000 km",
        "2000+ km",
    ]

    aggregated["distance_band"] = pd.Categorical(
        aggregated["distance_band"],
        categories=distance_order,
        ordered=True,
    )

    aggregated = aggregated.sort_values(
        "distance_band"
    )

    fig = px.bar(
        aggregated,
        x="distance_band",
        y=risk_col,
        text=risk_col,
        title="Average Delay Risk by Distance Band",
        labels={
            risk_col: "Average Delay Risk",
            "distance_band": "Distance Band",
        },
        color=risk_col,
        color_continuous_scale="Reds",
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside",
    )

    fig.update_layout(
        height=520,
        xaxis_tickangle=-30,
        margin=dict(
            l=80,
            r=120,
            t=80,
            b=140,
        ),
        coloraxis_showscale=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# RISK DATA PREVIEW
# ============================================================

st.subheader("Risk Data Preview")

preview_cols = [
    "order_id",
    "order_status",
    "distance_km",
    "delivery_time_days",
    "freight_value",
    "delay_risk_probability",
    "risk_level",
    "distance_band",
]

available_preview_cols = [
    col for col in preview_cols
    if col in risk_df.columns
]

st.dataframe(
    risk_df[available_preview_cols].head(100),
    use_container_width=True,
)


# ============================================================
# INTERPRETATION
# ============================================================

st.info(
    "Longer distance bands generally show higher delivery-risk exposure, "
    "which supports the use of predictive risk scores in logistics optimization."
)