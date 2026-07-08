"""
US12_T4 — Create Dataset

Task:
    Save risk mapping dataset.

Input:
    outputs/risk_mapping/order_risk_mapped_routes.csv

Output:
    outputs/risk_mapping/final_risk_mapping_dataset.csv
"""

from pathlib import Path
import pandas as pd


INPUT_PATH = Path("outputs/risk_mapping/order_risk_mapped_routes.csv")
OUTPUT_DIR = Path("outputs/risk_mapping")
OUTPUT_PATH = OUTPUT_DIR / "final_risk_mapping_dataset.csv"


if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Mapped route file not found: {INPUT_PATH}. Run map_risk_to_routes.py first."
    )

df = pd.read_csv(INPUT_PATH)

print("Mapped risk data loaded successfully.")
print(f"Rows loaded: {len(df)}")


selected_columns = [
    "order_id",
    "customer_id",
    "order_status",
    "purchase_month",
    "purchase_day",
    "purchase_hour",
    "delivery_time_days",
    "freight_value",
    "freight_value_normalized",
    "distance_km",
    "network_node",
    "distance_band",
    "delay_risk_probability",
    "risk_level",
]

available_columns = [col for col in selected_columns if col in df.columns]

risk_mapping_dataset = df[available_columns].copy()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

risk_mapping_dataset.to_csv(OUTPUT_PATH, index=False)

print("\nFinal risk mapping dataset created successfully.")
print(f"Rows saved: {len(risk_mapping_dataset)}")
print(f"Columns saved: {list(risk_mapping_dataset.columns)}")

print(f"\nFinal risk mapping dataset exported to: {OUTPUT_PATH}")