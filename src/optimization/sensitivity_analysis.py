"""
Sensitivity Analysis for ISCROS Risk-Aware Optimization

Purpose:
    Evaluate how different risk-penalty weights affect:
    - logistics cost,
    - route risk,
    - risk-adjusted cost,
    - and transit time.

Output:
    outputs/optimization_results/sensitivity_analysis_results.csv
"""

from pathlib import Path
import pandas as pd

from risk_adjusted_model import RiskAdjustedMILPModel


# ============================================================
# RISK PENALTY WEIGHTS
# ============================================================

RISK_WEIGHTS = [0, 100, 500, 1000, 2500, 5000]

results = []


# ============================================================
# RUN SENSITIVITY ANALYSIS
# ============================================================

for weight in RISK_WEIGHTS:

    print(f"\nRunning optimization with risk weight: {weight}")

    optimizer = RiskAdjustedMILPModel(
        risk_penalty_weight=weight,
        solver_time_limit=300,
    )

    optimizer.load_data()
    optimizer.build_candidate_routes()
    optimizer.build_model()

    summary = optimizer.solve()

    # ============================================================
    # HANDLE FAILED OPTIMIZATION RUNS
    # ============================================================

    if summary["status"] not in {"Optimal", "Feasible"}:
        print(f"Optimization failed for risk weight: {weight}")
        continue

    solution = optimizer.solution.copy()

    # ============================================================
    # STORE RESULTS
    # ============================================================

    result = {
        "risk_penalty_weight": weight,
        "status": summary["status"],
        "orders_assigned": summary["orders_assigned"],
        "total_logistics_cost": solution["total_cost"].sum(),
        "average_logistics_cost": solution["total_cost"].mean(),
        "average_route_risk": solution["route_risk_score"].mean(),
        "total_risk_penalty": solution["risk_penalty"].sum(),
        "total_risk_adjusted_cost": solution["risk_adjusted_cost"].sum(),
        "average_transit_days": solution["transit_days"].mean(),
    }

    results.append(result)

    print("\nRun summary:")
    print(result)


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="risk_penalty_weight"
).reset_index(drop=True)


# ============================================================
# EXPORT RESULTS
# ============================================================

OUTPUT_PATH = Path(
    "outputs/optimization_results/sensitivity_analysis_results.csv"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(OUTPUT_PATH, index=False)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\nSensitivity Analysis Completed Successfully")
print("-" * 50)

print(results_df)

print(f"\nResults exported to: {OUTPUT_PATH}")