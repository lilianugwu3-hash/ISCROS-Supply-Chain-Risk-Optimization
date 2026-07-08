"""
US12_T2 — Aggregate Risk

Aggregate order-level delay-risk probabilities into distance-based logistics risk segments.

Input:
    outputs/risk_mapping/order_risk_predictions.csv

Output:
    outputs/risk_mapping/aggregated_route_risk.csv
"""

from pathlib import Path
import pandas as pd


INPUT_PATH = Path("outputs/risk_mapping/order_risk_predictions.csv")
OUTPUT_DIR = Path("outputs/risk_mapping")
OUTPUT_PATH = OUTPUT_DIR / "aggregated_route_risk.csv"

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Prediction file not found at: {INPUT_PATH}. Run generate_predictions.py first."
    )

df = pd.read_csv(INPUT_PATH)

print("Prediction data loaded successfully.")
print(f"Rows loaded: {len(df)}")
print("Available columns:")
print(df.columns.tolist())

required_cols = ["delay_risk_probability", "distance_km"]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Create route proxy using distance bands
df["distance_band"] = pd.cut(
    df["distance_km"],
    bins=[0, 100, 300, 600, 1000, 2000, float("inf")],
    labels=[
        "0-100 km",
        "101-300 km",
        "301-600 km",
        "601-1000 km",
        "1001-2000 km",
        "2000+ km",
    ],
    include_lowest=True,
)

route_risk = (
    df.groupby("distance_band", observed=True)
    .agg(
        average_delay_risk=("delay_risk_probability", "mean"),
        max_delay_risk=("delay_risk_probability", "max"),
        min_delay_risk=("delay_risk_probability", "min"),
        total_orders=("delay_risk_probability", "count"),
        average_distance_km=("distance_km", "mean"),
        average_freight_value=("freight_value", "mean"),
    )
    .reset_index()
)

route_risk = route_risk.sort_values(
    by="average_delay_risk",
    ascending=False,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

route_risk.to_csv(OUTPUT_PATH, index=False)

print("\nRisk aggregation completed successfully.")
print(f"Risk groups generated: {len(route_risk)}")
print("\nAggregated risk:")
print(route_risk)

print(f"\nAggregated risk exported to: {OUTPUT_PATH}")