"""
US16_T2 — Executive Overview Page

Purpose:
    Display executive-level ISCROS KPIs, optimization summary,
    operational improvement metrics, and decision-support insights.
"""

from pathlib import Path
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ISCROS Dashboard",
    page_icon="📦",
    layout="wide",
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("ISCROS Modules")

st.sidebar.info(
    """
    **Dashboard Pages**
    
    - Risk Analytics
    - Optimization Results
    - Sensitivity Analysis
    - Explainable AI
    """
)


# ============================================================
# PAGE TITLE
# ============================================================

st.title("ISCROS — Intelligent Supply Chain Risk & Optimization System")

st.markdown(
    """
    This dashboard presents ISCROS outputs, including ML delay-risk prediction,
    baseline optimization, risk-aware optimization, sensitivity analysis,
    and explainable AI.
    """
)


# ============================================================
# LOAD DATA
# ============================================================

RISK_AWARE_PATH = Path("outputs/optimization_results/risk_aware_solution.csv")
BASELINE_PATH = Path("outputs/optimization_results/baseline_solution.csv")
COMPARISON_PATH = Path("outputs/optimization_results/baseline_vs_risk_comparison.csv")

if not RISK_AWARE_PATH.exists() or not BASELINE_PATH.exists():
    st.warning("Optimization outputs not found. Please run the ISCROS pipeline first.")
    st.stop()

risk_aware = pd.read_csv(RISK_AWARE_PATH)
baseline = pd.read_csv(BASELINE_PATH)

comparison = (
    pd.read_csv(COMPARISON_PATH)
    if COMPARISON_PATH.exists()
    else pd.DataFrame()
)


# ============================================================
# CALCULATE KPI VALUES
# ============================================================

orders_optimized = risk_aware["order_id"].nunique()

baseline_cost = baseline["total_cost"].sum()
risk_aware_cost = risk_aware["total_cost"].sum()
cost_delta = risk_aware_cost - baseline_cost

baseline_transit = (
    baseline["transit_days"].mean()
    if "transit_days" in baseline.columns
    else None
)

risk_aware_transit = (
    risk_aware["transit_days"].mean()
    if "transit_days" in risk_aware.columns
    else None
)

transit_delta = (
    risk_aware_transit - baseline_transit
    if baseline_transit is not None and risk_aware_transit is not None
    else None
)

baseline_risk = (
    baseline["route_risk_score"].mean()
    if "route_risk_score" in baseline.columns
    else None
)

risk_aware_risk = (
    risk_aware["route_risk_score"].mean()
    if "route_risk_score" in risk_aware.columns
    else None
)

risk_delta = (
    risk_aware_risk - baseline_risk
    if baseline_risk is not None and risk_aware_risk is not None
    else None
)

risk_reduction = (
    baseline_risk - risk_aware_risk
    if baseline_risk is not None and risk_aware_risk is not None
    else None
)


# ============================================================
# EXECUTIVE KPIs
# ============================================================

st.subheader("Executive Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Orders Optimized",
    f"{orders_optimized:,}",
)

col2.metric(
    "Risk-Aware Logistics Cost",
    f"${risk_aware_cost / 1_000_000:.2f}M",
    delta=f"${cost_delta:,.2f}",
    delta_color="inverse",
)

col3.metric(
    "Average Route Risk",
    f"{risk_aware_risk:.4f}" if risk_aware_risk is not None else "N/A",
    delta=f"{risk_delta:.4f}" if risk_delta is not None else None,
    delta_color="inverse",
)

col4.metric(
    "Average Transit Days",
    f"{risk_aware_transit:.2f}" if risk_aware_transit is not None else "N/A",
    delta=f"{transit_delta:.2f}" if transit_delta is not None else None,
    delta_color="inverse",
)


# ============================================================
# OPERATIONAL IMPROVEMENT KPIs
# ============================================================

st.subheader("Operational Improvement")

imp1, imp2, imp3 = st.columns(3)

if risk_reduction is not None:
    imp1.metric(
        "Route Risk Reduction",
        f"{risk_reduction:.4f}",
    )
else:
    imp1.metric(
        "Route Risk Reduction",
        "N/A",
    )

if transit_delta is not None:
    imp2.metric(
        "Transit Time Improvement",
        f"{abs(transit_delta):.2f} days",
    )
else:
    imp2.metric(
        "Transit Time Improvement",
        "N/A",
    )

if not comparison.empty and "total_risk_adjusted_cost" in comparison.columns:
    try:
        difference_row = comparison[
            comparison["model"].str.contains("Difference", case=False, na=False)
        ]

        if not difference_row.empty:
            risk_adjusted_saving = difference_row[
                "total_risk_adjusted_cost"
            ].iloc[0]

            imp3.metric(
                "Risk-Adjusted Cost Impact",
                f"${risk_adjusted_saving:,.2f}",
                delta="Lower is better" if risk_adjusted_saving < 0 else "Higher",
                delta_color="inverse",
            )
        else:
            imp3.metric("Risk-Adjusted Cost Impact", "N/A")

    except Exception:
        imp3.metric("Risk-Adjusted Cost Impact", "N/A")
else:
    imp3.metric("Risk-Adjusted Cost Impact", "N/A")


# ============================================================
# COMPARISON SUMMARY
# ============================================================

st.subheader("Baseline vs Risk-Aware Summary")

if not comparison.empty:
    st.dataframe(
        comparison,
        use_container_width=True,
    )
else:
    st.info("Comparison summary not available yet.")


# ============================================================
# DECISION-SUPPORT INSIGHT
# ============================================================

st.subheader("Decision-Support Insight")

st.markdown(
    """
    The risk-aware optimization model is designed to balance logistics cost and
    operational delay risk. It may select slightly more expensive routes where
    those routes reduce expected delay exposure and improve service reliability.
    """
)


# ============================================================
# EXECUTIVE RECOMMENDATION
# ============================================================

st.subheader("Executive Recommendation")

st.success(
    """
    ISCROS demonstrates that integrating predictive delay-risk analytics into
    logistics optimization can reduce operational risk and delivery duration
    while maintaining near-equivalent logistics cost.
    """
)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "ISCROS Capstone Project | Master of Data Analytics | 2026"
)


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        import sys

        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
        raise SystemExit(stcli.main())