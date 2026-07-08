"""
US19 — Pipeline Automation and Explainability
US19_T3 — Generate SHAP Analysis
US19_T4 — EXPORT EXPLAINABILITY OUTPUTS

"""

from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


# ============================================================
# US19_T3 — GENERATE SHAP ANALYSIS
# ============================================================

DATA_PATH = Path("data/processed/modeling_dataset.csv")
MODEL_PATH = Path("outputs/xgboost.pkl")
SCALER_PATH = Path("outputs/scaler.pkl")

OUTPUT_DIR = Path("outputs/shap")

SHAP_PLOT_PATH = OUTPUT_DIR / "shap_summary_plot.png"
SHAP_IMPORTANCE_PATH = OUTPUT_DIR / "shap_feature_importance.csv"


FEATURES = [
    "freight_value",
    "freight_value_normalized",
    "distance_km",
    "delivery_time_days",
    "purchase_month",
    "purchase_day",
    "purchase_hour",
]


if not DATA_PATH.exists():
    raise FileNotFoundError(f"Modeling dataset not found: {DATA_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")


df = pd.read_csv(DATA_PATH)

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing required feature columns: {missing_features}"
    )

X = df[FEATURES].dropna()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("Modeling data, model, and scaler loaded successfully.")
print(f"Rows used for SHAP: {len(X)}")


X_scaled = scaler.transform(X)


explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_scaled)

# ============================================================
# US19_T4 — EXPORT EXPLAINABILITY OUTPUTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

shap.summary_plot(
    shap_values,
    X,
    show=False,
)

plt.tight_layout()

plt.savefig(
    SHAP_PLOT_PATH,
    bbox_inches="tight",
)

plt.close()


shap_importance = pd.DataFrame(
    {
        "feature": FEATURES,
        "mean_absolute_shap_value": (
            abs(shap_values).mean(axis=0)
        ),
    }
).sort_values(
    by="mean_absolute_shap_value",
    ascending=False,
)

shap_importance.to_csv(
    SHAP_IMPORTANCE_PATH,
    index=False,
)

print("\nSHAP explainability completed successfully.")

print(f"SHAP plot exported to: {SHAP_PLOT_PATH}")

print(
    f"SHAP feature importance exported to: "
    f"{SHAP_IMPORTANCE_PATH}"
)
