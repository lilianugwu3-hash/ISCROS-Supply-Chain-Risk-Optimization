"""
Preprocessing Pipeline for ISCROS Capstone Project

Runs the preprocessing workflow and generates EDA outputs.
"""

import subprocess
import sys


def run_step(script_path, description):
    print("\n" + "=" * 60)
    print(description)
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script_path],
        check=False
    )

    if result.returncode != 0:
        raise RuntimeError(f"Failed step: {description}")

    print(f"Completed: {description}")


def main():
    run_step(
        "src/preprocessing/data_loader.py",
        "Step 1: Load and verify datasets"
    )

    run_step(
        "src/preprocessing/data_cleaning.py",
        "Step 2: Clean datasets"
    )

    run_step(
        "src/preprocessing/eda_analysis.py",
        "Step 3: Generate EDA visualizations"
    )

    print("\nFull preprocessing pipeline completed successfully.")


if __name__ == "__main__":
    main()