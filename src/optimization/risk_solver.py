"""
US13_T3 — Run Risk-Aware Model
"""

import argparse
import json
from pathlib import Path

from risk_adjusted_model import RiskAdjustedMILPModel


def main():
    parser = argparse.ArgumentParser(
        description="Run ISCROS risk-aware MILP optimization."
    )

    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument(
        "--risk-path",
        default="outputs/risk_mapping/aggregated_route_risk.csv",
    )
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--risk-weight", type=float, default=1000)

    parser.add_argument(
        "--output",
        default="outputs/optimization_results/risk_aware_solution.csv",
    )

    parser.add_argument(
        "--summary-output",
        default="outputs/optimization_results/risk_aware_summary.json",
    )

    args = parser.parse_args()

    sample_limit = None if args.sample_limit == 0 else args.sample_limit

    optimizer = RiskAdjustedMILPModel(
        data_dir=args.data_dir,
        risk_path=args.risk_path,
        sample_limit=sample_limit,
        solver_time_limit=args.time_limit,
        risk_penalty_weight=args.risk_weight,
    )

    optimizer.load_data()
    optimizer.build_candidate_routes()
    optimizer.build_model()

    summary = optimizer.solve()

    print("\nRisk-Aware MILP Summary")
    print("-" * 35)

    for key, value in summary.items():
        print(f"{key}: {value}")

    if summary["status"] in {"Optimal", "Feasible"}:
        validation = optimizer.validate_feasibility()

        print("\nFeasibility Validation")
        print("-" * 35)

        for key, value in validation.items():
            print(f"{key}: {value}")

        output_path = optimizer.export_solution(args.output)

        final_summary = {
            "solver_summary": summary,
            "feasibility_validation": validation,
            "risk_penalty_weight": args.risk_weight,
            "solution_output": str(output_path),
        }

        print(f"\nRisk-aware solution exported to: {output_path}")

    else:
        final_summary = {
            "solver_summary": summary,
            "feasibility_validation": None,
            "risk_penalty_weight": args.risk_weight,
            "solution_output": None,
        }

        print("\nNo feasible risk-aware solution exported.")

    summary_output = Path(args.summary_output)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    with summary_output.open("w", encoding="utf-8") as file:
        json.dump(final_summary, file, indent=4)

    print(f"Summary exported to: {summary_output}")


if __name__ == "__main__":
    main()