"""
US16_T6 — Explainable AI Dashboard

Purpose:
    Display SHAP feature importance outputs
    and explain ML prediction drivers.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide",
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("Explainable AI")

st.markdown(
    """
    This page explains the machine learning model predictions
    using SHAP (SHapley Additive exPlanations).

    SHAP helps identify which features contribute most
    to delivery-delay risk predictions.
    """
)


# ============================================================
# FILE PATHS
# ============================================================

SHAP_IMAGE_PATH = Path(
    "outputs/shap/shap_summary_plot.png"
)

SHAP_IMPORTANCE_PATH = Path(
    "outputs/shap/shap_feature_importance.csv"
)


# ============================================================
# CHECK FILES
# ============================================================

if not SHAP_IMAGE_PATH.exists():
    st.warning(
        "SHAP summary plot not found. "
        "Run explain_predictions.py first."
    )
    st.stop()

if not SHAP_IMPORTANCE_PATH.exists():
    st.warning(
        "SHAP feature importance file not found."
    )
    st.stop()


# ============================================================
# LOAD FEATURE IMPORTANCE
# ============================================================

importance_df = pd.read_csv(
    SHAP_IMPORTANCE_PATH
)

importance_df = importance_df.sort_values(
    by="mean_absolute_shap_value",
    ascending=False,
)

importance_df["mean_absolute_shap_value"] = (
    importance_df["mean_absolute_shap_value"].round(3)
)

# ============================================================
# KPI METRICS
# ============================================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Features",
    len(importance_df),
)

col2.metric(
    "Top Feature",
    importance_df.iloc[0]["feature"],
)

col3.metric(
    "Top SHAP Value",
    f"{importance_df.iloc[0]['mean_absolute_shap_value']:.4f}",
)


st.divider()


# ============================================================
# SHAP SUMMARY PLOT
# ============================================================

st.subheader("SHAP Summary Plot")

st.image(
    str(SHAP_IMAGE_PATH),
    caption="SHAP Summary Plot",
)

st.caption(
    """
    SHAP values explain how each feature influences
    delivery-risk predictions.

    • Positive SHAP values increase predicted delay risk  
    • Negative SHAP values reduce predicted delay risk  

    Features with larger SHAP magnitudes have stronger
    influence on model decisions.
    """
)

# ============================================================
# FEATURE IMPORTANCE BAR CHART
# ============================================================
top_feature = importance_df.iloc[0]["feature"]

top_value = importance_df.iloc[0][
    "mean_absolute_shap_value"
]
st.metric(
    label="Primary Delay Driver",
    value=top_feature,
    delta=f"SHAP Impact: {top_value:.3f}",
)
st.subheader("Feature Importance Ranking")

fig = px.bar(
    importance_df,
    x="mean_absolute_shap_value",
    y="feature",
    orientation="h",
    text="mean_absolute_shap_value",
    title="SHAP Feature Importance",
    color="mean_absolute_shap_value",
    color_continuous_scale="Viridis",
)

fig.update_layout(
    height=500,
    yaxis=dict(
        categoryorder="total ascending"
    ),
)

st.plotly_chart(
    fig,
    width="stretch",
)


# ============================================================
# FEATURE IMPORTANCE TABLE
# ============================================================

st.subheader("Feature Importance Table")

st.dataframe(
    importance_df,
    width="stretch",
)


# ============================================================
# INTERPRETATION
# ============================================================

st.subheader("Prediction Drivers")

top_feature = importance_df.iloc[0]["feature"]

st.info(
    f"""
    The most influential feature in predicting delivery delay risk
    is '{top_feature}'.

    Higher SHAP values indicate stronger influence on the model’s
    prediction outcomes.

    SHAP analysis improves transparency and supports explainable
    decision-making within the ISCROS system.
    """
)


# ============================================================
# EXECUTIVE INSIGHT
# ============================================================

st.success(
    """
    Explainable AI enables logistics managers to understand
    why specific orders are predicted as high-risk.

    This improves model transparency, trust, and operational
    decision-making within the ISCROS system.
    """
)