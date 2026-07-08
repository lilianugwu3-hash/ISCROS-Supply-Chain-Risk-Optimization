"""
Command-line runner for the ISCROS baseline MILP model.

Sprint 4 Tasks Covered:
    US10_T4: Run Optimization
    US11_T3: Validate Feasibility
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from milp_model import BaselineMILPModel


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ISCROS baseline MILP optimization."
    )

    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing cleaned Brunel CSV files.",
    )

    parser.add_argument(
        "--sample-limit",
        type=int,
        default=0,
        help="Optional order sample size. Use 0 for full dataset.",
    )

    parser.add_argument(
        "--time-limit",
        type=int,
        default=300,
        help="Solver time limit in seconds.",
    )

    parser.add_argument(
        "--output",
        default="outputs/optimization_results/baseline_solution.csv",
        help="Path where selected assignments will be saved.",
    )

    parser.add_argument(
        "--summary-output",
        default="outputs/optimization_results/baseline_summary.json",
        help="Path where solver summary metrics will be saved.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    sample_limit = None if args.sample_limit == 0 else args.sample_limit

    optimizer = BaselineMILPModel(
        data_dir=Path(args.data_dir),
        sample_limit=sample_limit,
        solver_time_limit=args.time_limit,
    )

    try:
        optimizer.load_data()

        print("\nData loaded successfully.")
        print(f"Orders loaded: {len(optimizer.data.orders)}")

        optimizer.build_candidate_routes()

        print(f"Candidate routes generated: {len(optimizer.candidates)}")

        optimizer.build_model()
        summary = optimizer.solve()

        print("\nBaseline MILP Summary")
        print("-" * 30)
        for key, value in summary.items():
            print(f"{key}: {value}")

        if summary["status"] in {"Optimal", "Feasible"}:
            validation = optimizer.validate_feasibility()

            print("\nFeasibility Validation")
            print("-" * 30)
            for key, value in validation.items():
                print(f"{key}: {value}")

            output_path = optimizer.export_solution(args.output)
            print(f"\nSolution exported to: {output_path}")

            final_summary = {
                "solver_summary": summary,
                "feasibility_validation": validation,
                "solution_output": str(output_path),
            }

        else:
            print("\nNo feasible solution was exported.")
            final_summary = {
                "solver_summary": summary,
                "feasibility_validation": None,
                "solution_output": None,
            }

        summary_output = Path(args.summary_output)
        summary_output.parent.mkdir(parents=True, exist_ok=True)

        with summary_output.open("w", encoding="utf-8") as file:
            json.dump(final_summary, file, indent=4)

        print(f"Summary exported to: {summary_output}")

    except Exception as exc:
        print("\nOptimization failed.")
        print(f"Error: {exc}")
        print(
            "\nLikely cause: no matching candidate routes were created. "
            "Check whether order service levels match freight-rate service codes. "
            "For this dataset, CRF orders may need to be excluded because freight rates "
            "mainly support DTD and DTP."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()