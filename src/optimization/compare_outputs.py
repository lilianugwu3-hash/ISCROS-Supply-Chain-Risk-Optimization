"""
US13_T4 — Compare Outputs

Compare baseline optimization output with risk-aware optimization output.

This version calculates risk-adjusted cost for BOTH:
    1. Baseline cost-only MILP
    2. Risk-aware MILP
"""

from pathlib import Path
import pandas as pd


BASELINE_PATH = Path("outputs/optimization_results/baseline_solution.csv")
RISK_PATH = Path("outputs/optimization_results/risk_aware_solution.csv")
RISK_MAPPING_PATH = Path("outputs/risk_mapping/aggregated_route_risk.csv")
OUTPUT_PATH = Path("outputs/optimization_results/baseline_vs_risk_comparison.csv")

RISK_PENALTY_WEIGHT = 1000


if not BASELINE_PATH.exists():
    raise FileNotFoundError(f"Baseline solution not found: {BASELINE_PATH}")

if not RISK_PATH.exists():
    raise FileNotFoundError(f"Risk-aware solution not found: {RISK_PATH}")

if not RISK_MAPPING_PATH.exists():
    raise FileNotFoundError(f"Risk mapping file not found: {RISK_MAPPING_PATH}")


baseline = pd.read_csv(BASELINE_PATH)
risk = pd.read_csv(RISK_PATH)
risk_mapping = pd.read_csv(RISK_MAPPING_PATH)


# ============================================================
# PREPARE RISK MAPPING
# ============================================================

if "route_risk_score" not in risk_mapping.columns:
    if "average_delay_risk" in risk_mapping.columns:
        risk_mapping = risk_mapping.rename(
            columns={"average_delay_risk": "route_risk_score"}
        )
    else:
        raise ValueError(
            "Risk mapping file must contain 'route_risk_score' "
            "or 'average_delay_risk'."
        )

if "distance_band" not in risk_mapping.columns:
    raise ValueError("Risk mapping file must contain 'distance_band'.")


# ============================================================
# ASSIGN RISK TO BASELINE SOLUTION
# ============================================================

def assign_risk_to_solution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add route risk score, risk penalty, and risk-adjusted cost
    to an optimization solution file.
    """

    df = df.copy()

    if "route_risk_score" in df.columns:
        df["risk_penalty"] = RISK_PENALTY_WEIGHT * df["route_risk_score"]
        df["risk_adjusted_cost"] = df["total_cost"] + df["risk_penalty"]
        return df

    if "distance_band" not in df.columns:
        if "transit_days" not in df.columns:
            raise ValueError(
                "Solution file must contain either 'distance_band' or 'transit_days' "
                "to assign route risk."
            )

        df["distance_band"] = pd.cut(
            df["transit_days"],
            bins=[0, 1, 2, 4, 7, 14, float("inf")],
            labels=[
                "0-100 km",
                "101-300 km",
                "301-600 km",
                "601-1000 km",
                "1001-2000 km",
                "2000+ km",
            ],
            include_lowest=True,
        ).astype(str)

    risk_mapping["distance_band"] = risk_mapping["distance_band"].astype(str)
    df["distance_band"] = df["distance_band"].astype(str)

    df = df.merge(
        risk_mapping[["distance_band", "route_risk_score"]],
        on="distance_band",
        how="left",
    )

    df["route_risk_score"] = df["route_risk_score"].fillna(
        risk_mapping["route_risk_score"].mean()
    )

    df["risk_penalty"] = RISK_PENALTY_WEIGHT * df["route_risk_score"]
    df["risk_adjusted_cost"] = df["total_cost"] + df["risk_penalty"]

    return df


baseline = assign_risk_to_solution(baseline)
risk = assign_risk_to_solution(risk)


# ============================================================
# SUMMARIZE SOLUTIONS
# ============================================================

def summarize_solution(df: pd.DataFrame, model_name: str) -> dict:
    """Create summary metrics for one optimization output."""

    return {
        "model": model_name,
        "orders_assigned": df["order_id"].nunique()
        if "order_id" in df.columns
        else len(df),
        "total_logistics_cost": df["total_cost"].sum(),
        "average_logistics_cost": df["total_cost"].mean(),
        "average_transit_days": df["transit_days"].mean()
        if "transit_days" in df.columns
        else None,
        "average_route_risk": df["route_risk_score"].mean(),
        "total_risk_penalty": df["risk_penalty"].sum(),
        "total_risk_adjusted_cost": df["risk_adjusted_cost"].sum(),
    }


comparison = pd.DataFrame(
    [
        summarize_solution(baseline, "Baseline Cost-Only MILP"),
        summarize_solution(risk, "Risk-Aware MILP"),
    ]
)


# ============================================================
# ADD DIFFERENCE ROW
# ============================================================

baseline_row = comparison.iloc[0]
risk_row = comparison.iloc[1]

difference = {
    "model": "Difference: Risk-Aware - Baseline",
    "orders_assigned": risk_row["orders_assigned"] - baseline_row["orders_assigned"],
    "total_logistics_cost": risk_row["total_logistics_cost"]
    - baseline_row["total_logistics_cost"],
    "average_logistics_cost": risk_row["average_logistics_cost"]
    - baseline_row["average_logistics_cost"],
    "average_transit_days": risk_row["average_transit_days"]
    - baseline_row["average_transit_days"],
    "average_route_risk": risk_row["average_route_risk"]
    - baseline_row["average_route_risk"],
    "total_risk_penalty": risk_row["total_risk_penalty"]
    - baseline_row["total_risk_penalty"],
    "total_risk_adjusted_cost": risk_row["total_risk_adjusted_cost"]
    - baseline_row["total_risk_adjusted_cost"],
}

comparison = pd.concat(
    [comparison, pd.DataFrame([difference])],
    ignore_index=True,
)


# ============================================================
# EXPORT COMPARISON
# ============================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUTPUT_PATH, index=False)


print("\nBaseline vs Risk-Aware Comparison")
print("-" * 40)
print(comparison)

print(f"\nComparison exported to: {OUTPUT_PATH}")


"""
US14 — Model Comparison

Tasks:
    US14_T1: Load Optimization Outputs
    US14_T2: Calculate Comparison Metrics
    US14_T3: Export Comparison Results
    US14_T4: Validate Comparison Outputs
    US14_T5: Include Sensitivity Analysis + Baseline Risk Metrics
    US14_T6: Validate Final Comparison Dataset
"""

from pathlib import Path
import pandas as pd


# ============================================================
# FILE PATHS
# ============================================================

BASELINE_PATH = Path("outputs/optimization_results/baseline_solution.csv")
RISK_AWARE_PATH = Path("outputs/optimization_results/risk_aware_solution.csv")
SENSITIVITY_PATH = Path("outputs/optimization_results/sensitivity_analysis_results.csv")
RISK_MAPPING_PATH = Path("outputs/risk_mapping/aggregated_route_risk.csv")

OUTPUT_DIR = Path("outputs/optimization_results")
COMPARISON_OUTPUT = OUTPUT_DIR / "baseline_vs_risk_comparison.csv"
FINAL_SUMMARY_OUTPUT = OUTPUT_DIR / "final_model_comparison_summary.csv"

RISK_PENALTY_WEIGHT = 1000


# ============================================================
# US14_T1 — LOAD OPTIMIZATION OUTPUTS
# ============================================================

def load_csv(path: Path, name: str) -> pd.DataFrame:
    """Load a CSV file and raise a clear error if missing."""
    if not path.exists():
        raise FileNotFoundError(f"{name} file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"{name} file is empty: {path}")

    return df


baseline = load_csv(BASELINE_PATH, "Baseline solution")
risk_aware = load_csv(RISK_AWARE_PATH, "Risk-aware solution")
risk_mapping = load_csv(RISK_MAPPING_PATH, "Risk mapping")

sensitivity = (
    pd.read_csv(SENSITIVITY_PATH)
    if SENSITIVITY_PATH.exists()
    else pd.DataFrame()
)


# ============================================================
# US14_T1 — VALIDATE REQUIRED COLUMNS
# ============================================================

def validate_required_columns(
    df: pd.DataFrame,
    required_cols: list[str],
    dataset_name: str,
) -> None:
    """Validate that required columns exist."""
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )


validate_required_columns(
    baseline,
    ["order_id", "total_cost"],
    "Baseline solution",
)

validate_required_columns(
    risk_aware,
    ["order_id", "total_cost"],
    "Risk-aware solution",
)

validate_required_columns(
    risk_mapping,
    ["distance_band"],
    "Risk mapping",
)


# ============================================================
# US14_T5 — PREPARE RISK MAPPING
# ============================================================

if "route_risk_score" not in risk_mapping.columns:
    if "average_delay_risk" in risk_mapping.columns:
        risk_mapping = risk_mapping.rename(
            columns={"average_delay_risk": "route_risk_score"}
        )
    else:
        raise ValueError(
            "Risk mapping must contain either 'route_risk_score' "
            "or 'average_delay_risk'."
        )

risk_mapping["distance_band"] = risk_mapping["distance_band"].astype(str)


# ============================================================
# US14_T5 — ADD RISK METRICS TO BASELINE OUTPUT
# ============================================================

def add_risk_metrics_to_solution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add risk score, risk penalty, and risk-adjusted cost.

    This ensures both baseline and risk-aware models are compared
    using the same risk-adjusted evaluation logic.
    """
    df = df.copy()

    if "route_risk_score" not in df.columns:
        if "distance_band" not in df.columns:
            if "transit_days" not in df.columns:
                raise ValueError(
                    "Solution must contain either 'distance_band' or "
                    "'transit_days' to assign risk scores."
                )

            df["distance_band"] = pd.cut(
                df["transit_days"],
                bins=[0, 1, 2, 4, 7, 14, float("inf")],
                labels=[
                    "0-100 km",
                    "101-300 km",
                    "301-600 km",
                    "601-1000 km",
                    "1001-2000 km",
                    "2000+ km",
                ],
                include_lowest=True,
            ).astype(str)

        df["distance_band"] = df["distance_band"].astype(str)

        df = df.merge(
            risk_mapping[["distance_band", "route_risk_score"]],
            on="distance_band",
            how="left",
        )

    df["route_risk_score"] = df["route_risk_score"].fillna(
        risk_mapping["route_risk_score"].mean()
    )

    df["risk_penalty"] = RISK_PENALTY_WEIGHT * df["route_risk_score"]
    df["risk_adjusted_cost"] = df["total_cost"] + df["risk_penalty"]

    return df


baseline = add_risk_metrics_to_solution(baseline)
risk_aware = add_risk_metrics_to_solution(risk_aware)

# ============================================================
# SAVE ENRICHED SOLUTION FILES
# ============================================================

baseline.to_csv(
    BASELINE_PATH,
    index=False,
)

risk_aware.to_csv(
    RISK_AWARE_PATH,
    index=False,
)

# ============================================================
# US14_T2 — CALCULATE COMPARISON METRICS
# ============================================================

def summarize_solution(df: pd.DataFrame, model_name: str) -> dict:
    """Calculate cost, transit, and risk metrics for one solution."""
    return {
        "model": model_name,
        "orders_assigned": int(df["order_id"].nunique()),
        "total_logistics_cost": float(df["total_cost"].sum()),
        "average_logistics_cost": float(df["total_cost"].mean()),
        "average_transit_days": float(df["transit_days"].mean())
        if "transit_days" in df.columns
        else None,
        "average_route_risk": float(df["route_risk_score"].mean()),
        "total_risk_penalty": float(df["risk_penalty"].sum()),
        "total_risk_adjusted_cost": float(df["risk_adjusted_cost"].sum()),
    }


comparison = pd.DataFrame(
    [
        summarize_solution(baseline, "Baseline Cost-Only MILP"),
        summarize_solution(risk_aware, "Risk-Aware MILP"),
    ]
)


# ============================================================
# US14_T2 — ADD DIFFERENCE ROW
# ============================================================

baseline_row = comparison.iloc[0]
risk_row = comparison.iloc[1]

difference = {
    "model": "Difference: Risk-Aware - Baseline",
    "orders_assigned": int(
        risk_row["orders_assigned"] - baseline_row["orders_assigned"]
    ),
    "total_logistics_cost": float(
        risk_row["total_logistics_cost"]
        - baseline_row["total_logistics_cost"]
    ),
    "average_logistics_cost": float(
        risk_row["average_logistics_cost"]
        - baseline_row["average_logistics_cost"]
    ),
    "average_transit_days": float(
        risk_row["average_transit_days"]
        - baseline_row["average_transit_days"]
    )
    if pd.notna(risk_row["average_transit_days"])
    and pd.notna(baseline_row["average_transit_days"])
    else None,
    "average_route_risk": float(
        risk_row["average_route_risk"]
        - baseline_row["average_route_risk"]
    ),
    "total_risk_penalty": float(
        risk_row["total_risk_penalty"]
        - baseline_row["total_risk_penalty"]
    ),
    "total_risk_adjusted_cost": float(
        risk_row["total_risk_adjusted_cost"]
        - baseline_row["total_risk_adjusted_cost"]
    ),
}

comparison = pd.concat(
    [comparison, pd.DataFrame([difference])],
    ignore_index=True,
)


# ============================================================
# US14_T5 — INCLUDE SENSITIVITY ANALYSIS OUTPUT
# ============================================================

if not sensitivity.empty:
    sensitivity_summary = pd.DataFrame(
        [
            {
                "model": "Sensitivity Analysis Summary",
                "orders_assigned": int(sensitivity["orders_assigned"].max())
                if "orders_assigned" in sensitivity.columns
                else None,
                "total_logistics_cost": float(
                    sensitivity["total_logistics_cost"].mean()
                )
                if "total_logistics_cost" in sensitivity.columns
                else None,
                "average_logistics_cost": float(
                    sensitivity["average_logistics_cost"].mean()
                )
                if "average_logistics_cost" in sensitivity.columns
                else None,
                "average_transit_days": float(
                    sensitivity["average_transit_days"].mean()
                )
                if "average_transit_days" in sensitivity.columns
                else None,
                "average_route_risk": float(
                    sensitivity["average_route_risk"].mean()
                )
                if "average_route_risk" in sensitivity.columns
                else None,
                "total_risk_penalty": float(
                    sensitivity["total_risk_penalty"].mean()
                )
                if "total_risk_penalty" in sensitivity.columns
                else None,
                "total_risk_adjusted_cost": float(
                    sensitivity["total_risk_adjusted_cost"].mean()
                )
                if "total_risk_adjusted_cost" in sensitivity.columns
                else None,
            }
        ]
    )

    final_summary = pd.concat(
        [comparison, sensitivity_summary],
        ignore_index=True,
    )
else:
    final_summary = comparison.copy()


# ============================================================
# US14_T4 / US14_T6 — VALIDATE COMPARISON OUTPUTS
# ============================================================

def validate_final_outputs(df: pd.DataFrame) -> None:
    """Validate final comparison dataset before export."""
    required_cols = [
        "model",
        "orders_assigned",
        "total_logistics_cost",
        "average_logistics_cost",
        "average_route_risk",
        "total_risk_penalty",
        "total_risk_adjusted_cost",
    ]

    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Final comparison output missing columns: {missing}")

    if df.empty:
        raise ValueError("Final comparison output is empty.")

    if df["model"].isnull().any():
        raise ValueError("Final comparison contains missing model labels.")


validate_final_outputs(comparison)
validate_final_outputs(final_summary)

# ============================================================
# US14_T3 — EXPORT COMPARISON RESULTS
# ============================================================

def main() -> None:
    """Export the comparison datasets and print terminal summaries."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(COMPARISON_OUTPUT, index=False)
    final_summary.to_csv(FINAL_SUMMARY_OUTPUT, index=False)

    print("\nUS14 Model Comparison Completed Successfully")
    print("-" * 50)

    print("\nBaseline vs Risk-Aware Comparison:")
    print(comparison)

    if not sensitivity.empty:
        print("\nSensitivity Analysis Output Included:")
        print(sensitivity)

    print(f"\nComparison exported to: {COMPARISON_OUTPUT}")
    print(f"Final summary exported to: {FINAL_SUMMARY_OUTPUT}")


if __name__ == "__main__":
    main()


"""
US15 — Hypothesis Testing (H3 & H4)

Purpose:
    Perform statistical validation of the ISCROS optimization framework
    using hypothesis testing and sensitivity-analysis outputs.

This module performs:

US15_T1 — Prepare Hypothesis Testing Dataset
    - Load optimization outputs
    - Load sensitivity-analysis results
    - Prepare statistical evaluation tables

US15_T2 — Test H3 (Delivery Performance Improvement)
    - Compare route risk
    - Compare transit time
    - Perform statistical testing

US15_T3 — Test H4 (Cost-Risk Tradeoff)
    - Compare logistics cost between baseline and risk-aware models
    - Compare risk-adjusted cost between models
    - Evaluate cost-risk tradeoffs across sensitivity-analysis runs
    - Perform statistical significance testing

US15_T4 — Interpretation
    - Interpret p-values
    - Determine hypothesis outcomes
    - Prepare analytical findings

Outputs:
    outputs/hypothesis_testing/h3_test_results.csv
    outputs/hypothesis_testing/h4_test_results.csv
    outputs/hypothesis_testing/hypothesis_interpretation.md
"""
# ============================================================
# US15 — HYPOTHESIS TESTING
# ============================================================

from scipy.stats import (
    ttest_rel,
    wilcoxon,
    spearmanr,
    pearsonr,
)

# ============================================================
# FILE PATHS
# ============================================================

HYPOTHESIS_OUTPUT_DIR = Path("outputs/hypothesis_testing")

HYPOTHESIS_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

H3_OUTPUT = (
    HYPOTHESIS_OUTPUT_DIR / "h3_test_results.csv"
)

H4_OUTPUT = (
    HYPOTHESIS_OUTPUT_DIR / "h4_test_results.csv"
)

INTERPRETATION_OUTPUT = (
    HYPOTHESIS_OUTPUT_DIR / "hypothesis_interpretation.md"
)

SENSITIVITY_PATH = Path(
    "outputs/optimization_results/sensitivity_analysis_results.csv"
)

# ============================================================
# US15_T1 — PREPARE HYPOTHESIS TESTING DATASET
# ============================================================

print("\nPreparing hypothesis-testing datasets...")

if not SENSITIVITY_PATH.exists():
    raise FileNotFoundError(
        f"Sensitivity-analysis file not found: {SENSITIVITY_PATH}"
    )

sensitivity_df = pd.read_csv(SENSITIVITY_PATH)

print("Sensitivity-analysis results loaded successfully.")


# ============================================================
# US15_T2 — TEST H3
# DELIVERY PERFORMANCE IMPROVEMENT
# ============================================================

print("\nRunning H3 statistical tests...")

h3_results = []


def run_h3_test(
    metric_name,
    baseline_series,
    risk_series,
):

    clean_df = pd.DataFrame({
        "baseline": baseline_series,
        "risk": risk_series,
    }).dropna()

    t_stat, t_p = ttest_rel(
        clean_df["baseline"],
        clean_df["risk"],
    )

    try:
        w_stat, w_p = wilcoxon(
            clean_df["baseline"],
            clean_df["risk"],
        )
    except ValueError:
        w_stat, w_p = None, None

    baseline_mean = clean_df["baseline"].mean()
    risk_mean = clean_df["risk"].mean()

    difference = risk_mean - baseline_mean

    decision = (
        "Supported"
        if difference < 0 and t_p < 0.05
        else "Not Supported"
    )

    h3_results.append({
        "hypothesis": "H3",
        "metric": metric_name,
        "baseline_mean": baseline_mean,
        "risk_aware_mean": risk_mean,
        "mean_difference": difference,
        "paired_t_statistic": t_stat,
        "paired_t_p_value": t_p,
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_value": w_p,
        "decision": decision,
    })


# ============================================================
# TEST TRANSIT TIME
# ============================================================

run_h3_test(
    metric_name="Transit Time",
    baseline_series=baseline["transit_days"],
    risk_series=risk["transit_days"],
)

# ============================================================
# TEST ROUTE RISK
# ============================================================

run_h3_test(
    metric_name="Route Risk",
    baseline_series=baseline["route_risk_score"],
    risk_series=risk["route_risk_score"],
)

h3_results_df = pd.DataFrame(h3_results)

h3_results_df.to_csv(
    H3_OUTPUT,
    index=False,
)

print("\nH3 Results")
print("-" * 50)
print(h3_results_df)

print(f"\nH3 results exported to: {H3_OUTPUT}")


# ============================================================
# US15_T3 — TEST H4
# COST-RISK TRADEOFF
# ============================================================

print("\nRunning H4 statistical tests...")

metrics = [
    "average_route_risk",
    "average_logistics_cost",
    "average_transit_days",
    "total_risk_adjusted_cost",
]

h4_results = []

for metric in metrics:

    pearson_corr, pearson_p = pearsonr(
        sensitivity_df["risk_penalty_weight"],
        sensitivity_df[metric],
    )

    spearman_corr, spearman_p = spearmanr(
        sensitivity_df["risk_penalty_weight"],
        sensitivity_df[metric],
    )

    decision = (
        "Significant"
        if spearman_p < 0.05
        else "Not Significant"
    )

    h4_results.append({
        "hypothesis": "H4",
        "metric": metric,
        "pearson_correlation": pearson_corr,
        "pearson_p_value": pearson_p,
        "spearman_correlation": spearman_corr,
        "spearman_p_value": spearman_p,
        "decision": decision,
    })

h4_results_df = pd.DataFrame(h4_results)

h4_results_df.to_csv(
    H4_OUTPUT,
    index=False,
)

print("\nH4 Results")
print("-" * 50)
print(h4_results_df)

print(f"\nH4 results exported to: {H4_OUTPUT}")


# ============================================================
# US15_T4 — INTERPRETATION
# ============================================================

print("\nUS15_T4 interpretation is documented in:")
print("src/modeling/hypothesis_testingplan&_interpretation.md")

print("\nUS15 Hypothesis Testing Completed Successfully")
print("-" * 60)
