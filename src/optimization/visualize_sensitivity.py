"""
Visualize ISCROS Sensitivity Analysis Results.

Input:
    outputs/optimization_results/sensitivity_analysis_results.csv

Outputs:
    outputs/optimization_results/sensitivity_figures/risk_weight_vs_average_route_risk.png
    outputs/optimization_results/sensitivity_figures/risk_weight_vs_logistics_cost.png
    outputs/optimization_results/sensitivity_figures/risk_weight_vs_transit_days.png
    outputs/optimization_results/sensitivity_figures/risk_weight_tradeoff_summary.png
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# FILE PATHS
# ============================================================

INPUT_PATH = Path("outputs/optimization_results/sensitivity_analysis_results.csv")
OUTPUT_DIR = Path("outputs/optimization_results/sensitivity_figures")


# ============================================================
# LOAD SENSITIVITY RESULTS
# ============================================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Sensitivity analysis results not found: {INPUT_PATH}. "
        "Run sensitivity_analysis.py first."
    )

df = pd.read_csv(INPUT_PATH)

required_cols = [
    "risk_penalty_weight",
    "total_logistics_cost",
    "average_route_risk",
    "total_risk_adjusted_cost",
    "average_transit_days",
]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CHART 1: RISK WEIGHT VS AVERAGE ROUTE RISK
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(
    df["risk_penalty_weight"],
    df["average_route_risk"],
    marker="o",
    label="Average Route Risk",
)
plt.xlabel("Risk Penalty Weight")
plt.ylabel("Average Route Risk")
plt.title("Sensitivity Analysis: Risk Weight vs Average Route Risk")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "risk_weight_vs_average_route_risk.png")
plt.close()


# ============================================================
# CHART 2: RISK WEIGHT VS TOTAL LOGISTICS COST
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(
    df["risk_penalty_weight"],
    df["total_logistics_cost"],
    marker="o",
    label="Total Logistics Cost",
)
plt.xlabel("Risk Penalty Weight")
plt.ylabel("Total Logistics Cost")
plt.title("Sensitivity Analysis: Risk Weight vs Total Logistics Cost")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "risk_weight_vs_logistics_cost.png")
plt.close()


# ============================================================
# CHART 3: RISK WEIGHT VS AVERAGE TRANSIT DAYS
# ============================================================

plt.figure(figsize=(8, 5))
plt.plot(
    df["risk_penalty_weight"],
    df["average_transit_days"],
    marker="o",
    label="Average Transit Days",
)
plt.xlabel("Risk Penalty Weight")
plt.ylabel("Average Transit Days")
plt.title("Sensitivity Analysis: Risk Weight vs Average Transit Days")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "risk_weight_vs_transit_days.png")
plt.close()


# ============================================================
# CHART 4: TRADEOFF SUMMARY
# ============================================================

fig, ax1 = plt.subplots(figsize=(9, 5))

ax1.plot(
    df["risk_penalty_weight"],
    df["average_route_risk"],
    marker="o",
    label="Average Route Risk",
)
ax1.set_xlabel("Risk Penalty Weight")
ax1.set_ylabel("Average Route Risk")
ax1.grid(True)

ax2 = ax1.twinx()
ax2.plot(
    df["risk_penalty_weight"],
    df["total_logistics_cost"],
    marker="s",
    linestyle="--",
    label="Total Logistics Cost",
)
ax2.set_ylabel("Total Logistics Cost")

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="best")

plt.title("Sensitivity Analysis: Cost–Risk Tradeoff")
fig.tight_layout()
plt.savefig(OUTPUT_DIR / "risk_weight_tradeoff_summary.png")
plt.close()


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\nSensitivity visualizations created successfully.")
print(f"Figures saved to: {OUTPUT_DIR}")

print("\nGenerated files:")
print("- risk_weight_vs_average_route_risk.png")
print("- risk_weight_vs_logistics_cost.png")
print("- risk_weight_vs_transit_days.png")
print("- risk_weight_tradeoff_summary.png")