"""
US19 — Pipeline Automation and Explainability
"""

from pathlib import Path
import subprocess
import sys


# ============================================================
# US19_T1 — BUILD MASTER PIPELINE RUNNER
# ============================================================

PIPELINE_STEPS = [
    ("Generate ML risk predictions", "src/modeling/generate_predictions.py"),
    ("Aggregate route risk", "src/optimization/aggregate_risk.py"),
    ("Map risk to route segments", "src/optimization/map_risk_to_routes.py"),
    ("Create final risk mapping dataset", "src/optimization/create_risk_mapping_dataset.py"),
    ("Run baseline MILP", "src/optimization/solver.py"),
    ("Run risk-aware MILP", "src/optimization/risk_solver.py"),
    ("Compare model outputs", "src/optimization/compare_outputs.py"),
    ("Run sensitivity analysis", "src/optimization/sensitivity_analysis.py"),
    ("Visualize sensitivity analysis", "src/optimization/visualize_sensitivity.py"),
    ("Generate SHAP explainability", "src/modeling/explain_predictions.py"),
]


EXPECTED_OUTPUTS = [
    "outputs/risk_mapping/order_risk_predictions.csv",
    "outputs/risk_mapping/aggregated_route_risk.csv",
    "outputs/risk_mapping/order_risk_mapped_routes.csv",
    "outputs/risk_mapping/final_risk_mapping_dataset.csv",
    "outputs/optimization_results/baseline_solution.csv",
    "outputs/optimization_results/risk_aware_solution.csv",
    "outputs/optimization_results/baseline_vs_risk_comparison.csv",
    "outputs/optimization_results/sensitivity_analysis_results.csv",
    "outputs/optimization_results/sensitivity_figures/risk_weight_vs_average_route_risk.png",
    "outputs/shap/shap_summary_plot.png",
]


def run_step(step_name: str, script_path: str) -> None:
    """Run one pipeline step."""

    script = Path(script_path)

    if not script.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    print("\n" + "=" * 70)
    print(f"Running: {step_name}")
    print("=" * 70)

    result = subprocess.run(
        [sys.executable, script_path],
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Pipeline failed at step: {step_name}")
    

# ============================================================
# US19_T2 — VALIDATE PIPELINE EXECUTION
# ============================================================

def validate_outputs() -> None:
    """Validate expected pipeline outputs."""

    print("\n" + "=" * 70)
    print("Validating pipeline outputs")
    print("=" * 70)

    missing_outputs = []

    for output in EXPECTED_OUTPUTS:

        path = Path(output)

        if path.exists():
            print(f"Found: {output}")
        else:
            print(f"Missing: {output}")
            missing_outputs.append(output)

    if missing_outputs:
        raise FileNotFoundError(
            "Pipeline completed, but missing outputs: "
            f"{missing_outputs}"
        )

    print("\nAll expected outputs generated successfully.")


def main() -> None:
    """Run the complete ISCROS pipeline."""

    print("\nStarting ISCROS End-to-End Pipeline")

    for step_name, script_path in PIPELINE_STEPS:
        run_step(step_name, script_path)

    validate_outputs()

    print("\nISCROS pipeline completed successfully.")


if __name__ == "__main__":
    main()