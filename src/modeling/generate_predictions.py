"""
US12_T1 — Generate Predictions

Purpose:
    Generate delivery delay-risk probabilities using the trained XGBoost model.

Inputs:
    - data/processed/modeling_dataset.csv
    - outputs/xgboost.pkl
    - outputs/scaler.pkl

Output:
    - outputs/risk_mapping/order_risk_predictions.csv
"""

from pathlib import Path
import pandas as pd
import joblib


# ============================================================
# FILE PATHS
# ============================================================

DATA_PATH = Path("data/processed/modeling_dataset.csv")
MODEL_PATH = Path("outputs/xgboost.pkl")
SCALER_PATH = Path("outputs/scaler.pkl")
OUTPUT_DIR = Path("outputs/risk_mapping")
OUTPUT_PATH = OUTPUT_DIR / "order_risk_predictions.csv"


# ============================================================
# LOAD MODELING DATASET
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Modeling dataset not found at: {DATA_PATH}\n"
        "Please run the feature engineering/modeling dataset creation step first."
    )

df = pd.read_csv(DATA_PATH)

print("Data loaded successfully.")
print(f"Rows loaded: {len(df)}")
print(f"Columns available: {list(df.columns)}")


# ============================================================
# LOAD TRAINED MODEL AND SCALER
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"XGBoost model not found at: {MODEL_PATH}\n"
        "Please run the model training script first."
    )

if not SCALER_PATH.exists():
    raise FileNotFoundError(
        f"Scaler not found at: {SCALER_PATH}\n"
        "Please run the model training script first."
    )

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("\nModel and scaler loaded successfully.")


# ============================================================
# SELECT FEATURES USED DURING TRAINING
# ============================================================

features = [
    "freight_value",
    "freight_value_normalized",
    "distance_km",
    "delivery_time_days",
    "purchase_month",
    "purchase_day",
    "purchase_hour",
]

missing_features = [col for col in features if col not in df.columns]

if missing_features:
    raise ValueError(
        f"Missing required feature columns: {missing_features}\n"
        "Ensure modeling_dataset.csv contains the same features used during training."
    )

X = df[features]


# ============================================================
# CLEAN INVALID VALUES
# ============================================================

print("\nChecking prediction input data quality...")
print(f"NaN values before cleaning: {X.isnull().sum().sum()}")

valid_rows = ~(X.isnull().any(axis=1))

df = df[valid_rows].copy()
X = X[valid_rows]

print(f"Rows remaining after cleaning: {len(df)}")


# ============================================================
# APPLY TRAINING SCALER
# ============================================================

X_scaled = scaler.transform(X)

print("Features scaled successfully.")


# ============================================================
# GENERATE DELAY RISK PROBABILITIES
# ============================================================

df["delay_risk_probability"] = model.predict_proba(X_scaled)[:, 1]

print("\nPredictions generated successfully.")
print(df["delay_risk_probability"].describe())


# ============================================================
# EXPORT RESULTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print(f"\nPredictions exported to: {OUTPUT_PATH}")