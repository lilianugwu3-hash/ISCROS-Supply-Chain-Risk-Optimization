"""
US12_T3 — Map to Routes

Task:
    Align orders to network nodes.

Input:
    outputs/risk_mapping/order_risk_predictions.csv

Output:
    outputs/risk_mapping/order_risk_mapped_routes.csv
"""

from pathlib import Path
import pandas as pd


INPUT_PATH = Path("outputs/risk_mapping/order_risk_predictions.csv")
OUTPUT_DIR = Path("outputs/risk_mapping")
OUTPUT_PATH = OUTPUT_DIR / "order_risk_mapped_routes.csv"


if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {INPUT_PATH}. Run generate_predictions.py first."
    )

df = pd.read_csv(INPUT_PATH)

print("Prediction data loaded successfully.")
print(f"Rows loaded: {len(df)}")


required_cols = ["order_id", "customer_id", "distance_km", "delay_risk_probability"]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")


# Create route/network proxy using available Olist columns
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

df["network_node"] = df["distance_band"].astype(str)

df["risk_level"] = pd.cut(
    df["delay_risk_probability"],
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"],
    include_lowest=True,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print("\nOrders mapped to route/network risk segments successfully.")
print(df[["order_id", "distance_km", "network_node", "delay_risk_probability", "risk_level"]].head())

print(f"\nMapped route dataset exported to: {OUTPUT_PATH}")
