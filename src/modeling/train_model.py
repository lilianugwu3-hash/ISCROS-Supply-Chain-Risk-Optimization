"""
US7 — Train Logistic Regression for Hypothesis H1 Testing

Description:
    - Loads modeling dataset from SQLite
    - Selects predictors for H1
    - Cleans invalid values
    - Splits dataset into train/test sets
    - Trains logistic regression using statsmodels
    - Saves model summary for Task #65 and #66
"""

import sqlite3
import pandas as pd
import statsmodels.api as sm
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pickle, os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_auc_score, 
    classification_report, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score
from xgboost import XGBClassifier


# ---------------------------------------------------------
# 1. Load modeling dataset from SQLite or CSV fallback
# ---------------------------------------------------------
DB_PATH = "data/processed/iscros_cleaned.db"
CSV_PATH = "data/processed/modeling_dataset.csv"


def load_modeling_dataset():
    """Load the modeling dataset from SQLite or fallback to the CSV file."""
    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        try:
            table_check = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='modeling_dataset';",
                conn
            )
            if not table_check.empty:
                df_local = pd.read_sql_query("SELECT * FROM modeling_dataset", conn)
                print("Loaded modeling dataset from SQLite:", df_local.shape)
                return df_local
            print("SQLite database found but table 'modeling_dataset' does not exist.")
        except Exception as e:
            print("Warning: failed to read modeling_dataset from SQLite:", e)
        finally:
            conn.close()

    if os.path.exists(CSV_PATH):
        df_local = pd.read_csv(CSV_PATH)
        print("Loaded modeling dataset from CSV:", df_local.shape)
        return df_local

    raise FileNotFoundError(
        "Could not load modeling dataset. "
        "Expected SQLite table modeling_dataset or CSV at data/processed/modeling_dataset.csv."
    )


df = load_modeling_dataset()

# ---------------------------------------------------------
# 2. Select variables for H1
# ---------------------------------------------------------
required_columns = [
    "distance_km",
    "freight_value_normalized",
    "is_delayed"
]

missing_cols = [
    col for col in required_columns
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"Missing required columns in dataset: {missing_cols}"
    )


# Predictors for H1:
# delivery distance and freight cost-In the trained logistic model, these two predictors are used together to estimate whether an order is delayed.
X = df[[
    "distance_km",
    "freight_value_normalized"
]]

y = df["is_delayed"]

# ---------------------------------------------------------
# 2.5. Data cleaning
# ---------------------------------------------------------
print(f"\nOriginal dataset shape: {df.shape}")

print(
    f"NaN values in features: "
    f"{X.isnull().sum().sum()}"
)

print(
    f"Infinite values in features: "
    f"{X.isin([float('inf'), float('-inf')]).sum().sum()}"
)

print(
    f"NaN values in target: "
    f"{y.isnull().sum()}"
)

# Remove invalid rows
valid_rows = ~(
    X.isnull().any(axis=1)
    | y.isnull()
    | X.isin([float('inf'), float('-inf')]).any(axis=1)
)

X = X[valid_rows]
y = y[valid_rows]

print(f"\nAfter cleaning dataset shape: {X.shape}")

print(
    f"Removed {df.shape[0] - X.shape[0]} "
    f"rows with invalid values"
)

# ---------------------------------------------------------
# 3. Train/Test Split (NEW)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain/Test Split Complete")

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")

# Add intercept AFTER split
X_train = sm.add_constant(X_train)
X_test = sm.add_constant(X_test)

# ---------------------------------------------------------
# 4. US7_T1 —Train Logistic Regression Model
# ---------------------------------------------------------
print("\nTraining logistic regression model...")

model = sm.Logit(
    y_train,
    X_train
).fit()

print("\nModel training complete.")

print(model.summary())

# ---------------------------------------------------------
# 5.US7_T2 - Analyze model coefficients programmatically
# ---------------------------------------------------------
coef_df = pd.DataFrame({
    'coef': model.params,
    'std_err': model.bse,
    'z_value': model.tvalues,
    'p_value': model.pvalues,
    'odds_ratio': np.exp(model.params)
})
coef_df[['ci_lower', 'ci_upper']] = model.conf_int()
coef_df = coef_df[['coef', 'std_err', 'z_value', 'p_value', 'ci_lower', 'ci_upper', 'odds_ratio']]

print("\nCoefficient analysis:")
print(coef_df.to_string())

# ---------------------------------------------------------
# 5.1 US7_T3-P-value Analysis & Significance Testing
# ---------------------------------------------------------
print("\n" + "="*70)
print("P-VALUE ANALYSIS FOR H1 HYPOTHESIS TESTING")
print("="*70)

significance_level = 0.05
print(f"\nSignificance level (alpha): {significance_level}")

for idx, row in coef_df.iterrows():
    if idx == 'const':
        continue
    
    p_val = row['p_value']
    is_significant = "YES" if p_val < significance_level else "NO"
    interpretation = "Statistically significant" if p_val < significance_level else "Not significant"
    
    print(f"\n{idx}:")
    print(f"  Coefficient:        {row['coef']:.6f}")
    print(f"  P-value:            {p_val:.2e}")
    print(f"  Significant (α={significance_level})?  {is_significant}")
    print(f"  Interpretation:     {interpretation}")
    print(f"  Odds Ratio:         {row['odds_ratio']:.4f}")

# H1 Decision Rule: Both distance and freight_cost must have p < 0.05
predictors = ['distance_km', 'freight_value_normalized']
all_significant = all(coef_df.loc[pred, 'p_value'] < significance_level for pred in predictors if pred in coef_df.index)

print("\n" + "-"*70)
print("H1 HYPOTHESIS DECISION")
print("-"*70)
print(f"H1 Statement: Distance and freight cost have significant positive")
print(f"              relationship with delivery delay probability.")
print(f"\nDecision Rule: All predictors must have p-value < {significance_level}")
print(f"Result: {'H1 SUPPORTED ✓' if all_significant else 'H1 NOT SUPPORTED ✗'}")
print("-"*70)

# ---------------------------------------------------------
# 5.2 Test Set Evaluation
# ---------------------------------------------------------
print("\n" + "="*70)
print("TEST SET EVALUATION METRICS")
print("="*70)

# Generate predictions on test set
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob >= 0.5).astype(int)

# Compute evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_prob)
cm = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

# Display confusion matrix
print("\nConfusion Matrix:")
print(f"{'':20} Predicted Negative  Predicted Positive")
print(f"{'Actual Negative':20} {cm[0, 0]:^19} {cm[0, 1]:^19}")
print(f"{'Actual Positive':20} {cm[1, 0]:^19} {cm[1, 1]:^19}")

# Display accuracy and ROC AUC
print(f"\nAccuracy: {accuracy:.4f}")
print(f"ROC AUC:  {roc_auc:.4f}")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Sensitivity and Specificity
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

print(f"\nSensitivity (True Positive Rate):  {sensitivity:.4f}")
print(f"Specificity (True Negative Rate):  {specificity:.4f}")

# ---------------------------------------------------------
# 6. Save model summary and coefficient analysis
# ---------------------------------------------------------
OUTPUT_DIR = "outputs"
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(
    FIGURES_DIR,
    exist_ok=True
)

summary_path = f"{OUTPUT_DIR}/model_summary.txt"
cm_path = f"{FIGURES_DIR}/confusion_matrix.png"

with open(summary_path, "w", encoding="utf-8") as f:
    f.write(model.summary().as_text())

# Save confusion matrix as figure
cm_df = pd.DataFrame(
    cm,
    index=['Actual Negative', 'Actual Positive'],
    columns=['Predicted Negative', 'Predicted Positive']
)

plt.figure(figsize=(8, 6))
sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix - H1 Logistic Regression Model')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
plt.close()

print("\nModel summary saved to:", summary_path)
print("Confusion matrix figure saved to:", cm_path)



# =============================================================
# US8 — ML MODEL DEVELOPMENT | H2 HYPOTHESIS TESTING
# Charmiben Prajapati
# Reference: TG-68, TG-69, TG-70, TG-71, TG-72
#
# H2: Machine learning models, particularly gradient boosting,
#     can accurately predict delivery delay risk using
#     order-level features.
#
# Predictors used for H2 (broader than H1):
#   - freight_value            : actual shipping cost per item
#                                (raw cost signal)
#   - freight_value_normalized : min-max scaled freight cost
#                                (normalised for model input)
#   - distance_km              : haversine distance between
#                                seller and customer in km
#                                (geographic delivery effort)
#   - delivery_time_days       : days from purchase to delivery
#                                (actual logistics performance)
#   - purchase_month           : month of purchase
#                                (seasonality effect)
#   - purchase_day             : day of purchase
#                                (intra-month pattern)
#   - purchase_hour            : hour of purchase
#                                (time-of-day behaviour)
#
# These 7 features capture order-level cost, geography,
# time and logistics — all expected to influence delay
# probability under H2, unlike H1 which uses only 2.
#
# Target: is_delayed (1 = late, 0 = on time)
# =============================================================

# Constants
RANDOM_STATE = 42
OUTPUT_PATH  = "outputs/figures"
MODEL_PATH   = "outputs"


# ---------------------------------------------------------
# US8_T1 — Prepare Data
# ---------------------------------------------------------
def prepare_data(df):
    """
    US8_TG_69 — Encode categorical variables and normalize features.
    Selects 7 order-level predictors for H2 testing.
    """

    # H2 uses 7 order-level features vs H1's 2 predictors
    feature_cols = [
        'freight_value',           # raw shipping cost
        'freight_value_normalized',# scaled freight cost
        'distance_km',             # km between seller/customer
        'delivery_time_days',      # days from purchase to delivery
        'purchase_month',          # month (seasonality)
        'purchase_day',            # day of month
        'purchase_hour',           # hour of day
    ]

    target_col = 'is_delayed'

    required_columns = feature_cols + [target_col]

    missing_cols = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print(f"\nOriginal dataset shape: {df.shape}")

    df = df[required_columns]

    print(f"NaN values: {df.isnull().sum().sum()}")
    print(f"Infinite values: {df.isin([float('inf'), float('-inf')]).sum().sum()}")

    # remove invalid rows
    valid_rows = ~(
        df.isnull().any(axis=1)
        | df.isin([float('inf'), float('-inf')]).any(axis=1)
    )

    df = df[valid_rows]

    print(f"\nAfter cleaning dataset shape: {df.shape}")

    X = df[feature_cols]
    y = df[target_col].astype(int)

    print(f"Delay rate: {y.mean():.2%}")

    # normalize features using standard scaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    print("Features normalized using StandardScaler")

    return X_scaled, y, scaler


# ---------------------------------------------------------
# Split Dataset
# ---------------------------------------------------------
def split_data(X, y):
    """80/20 split with stratification to preserve delay rate."""

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTrain/Test Split Complete")
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size:     {X_test.shape}")
    print(f"Train delay rate:  {y_train.mean():.2%}")
    print(f"Test delay rate:   {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------
# Cross Validation helper
# ---------------------------------------------------------
def run_cross_validation(model, X_train, y_train, model_name, cv=5):
    """Run cross validation and report mean +/- std."""

    scores = cross_val_score(
        model, X_train, y_train,
        cv=cv, scoring='roc_auc', n_jobs=-1
    )

    print(f"\n{model_name} Cross Validation ({cv}-fold)")
    print("=" * 45)
    print(f"ROC-AUC per fold: {np.round(scores, 4)}")
    print(f"Mean ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    return scores


# ---------------------------------------------------------
# US8_T2 — Train Baseline Logistic Regression
# ---------------------------------------------------------
def train_logistic_regression(X_train, y_train):
    """US8_TG_71 — Train baseline logistic regression for H2."""

    lr = LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000
    )

    run_cross_validation(lr, X_train, y_train, 'Logistic Regression')

    lr.fit(X_train, y_train)

    print("\nLogistic Regression trained successfully")

    return lr


# ---------------------------------------------------------
# US8_T3 — Train XGBoost
# US8_T4 — Tune Hyperparameters
# ---------------------------------------------------------
def train_xgboost(X_train, y_train):
    """
    US8_TG_72 — Fit XGBoost model.
    US8_TG_73 — Tune hyperparameters via GridSearchCV.
    """

    base_xgb = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        verbosity=0
    )

    run_cross_validation(base_xgb, X_train, y_train, 'XGBoost Base')

    # US8_TG_73 — grid search for best hyperparameters
    param_grid = {
        'n_estimators':  [100, 200],
        'max_depth':     [3, 5],
        'learning_rate': [0.05, 0.1],
    }

    grid_search = GridSearchCV(
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            verbosity=0
        ),
        param_grid=param_grid,
        cv=3,
        scoring='roc_auc',
        n_jobs=-1
    )

    print("\nRunning GridSearchCV for XGBoost...")
    grid_search.fit(X_train, y_train)

    best_xgb = grid_search.best_estimator_

    print(f"\nBest XGBoost Parameters: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

    return best_xgb


# ---------------------------------------------------------
# Evaluate Model
# ---------------------------------------------------------
def evaluate_model(model, X_test, y_test, model_name):
    """Compute accuracy, precision, recall, F1, ROC-AUC."""

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)

    print(f"\n{model_name} TEST RESULTS")
    print("=" * 45)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print()
    print(classification_report(
        y_test, y_pred,
        target_names=['On Time', 'Delayed'],
        zero_division=0
    ))

    return {
        'model': model_name,
        'accuracy': acc, 'precision': prec,
        'recall': rec, 'f1': f1, 'auc': auc
    }


# ---------------------------------------------------------
# Tuning Parameters 
# ---------------------------------------------------------
def evaluate_improvements(lr_results, xgb_results):
    """US8_TG_75 — Compare baseline vs tuned XGBoost."""

    print("\nMODEL IMPROVEMENT COMPARISON")
    print("=" * 55)
    print(f"{'Metric':<12} {'Logistic Reg':>15} {'XGBoost':>12} {'Improvement':>14}")
    print("-" * 55)

    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    for m in metrics:
        lr_val  = lr_results[m]
        xgb_val = xgb_results[m]
        diff    = xgb_val - lr_val
        sign    = '+' if diff >= 0 else ''
        print(f"{m:<12} {lr_val:>15.4f} {xgb_val:>12.4f} {sign}{diff:>13.4f}")

    print()
    best = 'XGBoost' if xgb_results['auc'] > lr_results['auc'] else 'Logistic Regression'
    print(f"Best model by ROC-AUC: {best}")


# ---------------------------------------------------------
# Save Confusion Matrix
# ---------------------------------------------------------
def save_confusion_matrix(model, X_test, y_test, model_name):
    """Generate and save confusion matrix image."""

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['On Time', 'Delayed'])
    ax.set_yticklabels(['On Time', 'Delayed'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {model_name}')

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha='center', va='center',
                color='black', fontsize=14, fontweight='bold'
            )

    filename = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    filepath = os.path.join(OUTPUT_PATH, filename)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()

    print(f"Saved confusion matrix: {filename}")


# ---------------------------------------------------------
# # US8_T5 — Save Model
# ---------------------------------------------------------
def save_model(model, model_name):
    """US8_TG_76 — Save trained model as pickle file."""

    os.makedirs(MODEL_PATH, exist_ok=True)

    filename = f"{model_name.lower().replace(' ', '_')}.pkl"
    filepath = os.path.join(MODEL_PATH, filename)

    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

    print(f"Saved model: {filename}")


# ---------------------------------------------------------
# Save Final Results
# ---------------------------------------------------------
def save_results(results_list):
    """Save model comparison results to CSV."""

    os.makedirs(MODEL_PATH, exist_ok=True)

    results_df   = pd.DataFrame(results_list)
    results_path = os.path.join(MODEL_PATH, 'model_results.csv')

    results_df.to_csv(results_path, index=False)

    print("\nSaved model_results.csv")
    print(results_df.to_string(index=False))


# =============================================================
# MAIN EXECUTION — US8
# =============================================================
if __name__ == '__main__':

    print("=" * 50)
    print("Loading modeling dataset...")
    print("=" * 50)
    df = load_modeling_dataset()

    # =========================================================
    # # US8_T1 — Prepare Data
    # =========================================================
    print()
    print("=" * 50)
    print("US8_TG_69 — Preparing Data...")
    print("=" * 50)

    X, y, scaler = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print()
    print("US8_TG_69 completed successfully.")

    # =========================================================
    # US8_T2 — Train Baseline Logistic Regression
    # =========================================================
    print()
    print("=" * 50)
    print("US8_TG_71 — Training Baseline Logistic Regression...")
    print("=" * 50)

    lr_model  = train_logistic_regression(X_train, y_train)
    lr_results = evaluate_model(lr_model, X_test, y_test, 'Logistic Regression')
    save_confusion_matrix(lr_model, X_test, y_test, 'Logistic Regression')
    save_model(lr_model, 'logistic_regression')

    print()
    print("US8_TG_71 completed successfully.")

    # =========================================================
    # US8_T3 — Train XGBoost
    # US8_T4 — Tune Hyperparameters
    # =========================================================
    print()
    print("=" * 50)
    print("US8_TG_72 — Training XGBoost...")
    print("US8_TG_73 — Tuning Hyperparameters...")
    print("=" * 50)

    xgb_model  = train_xgboost(X_train, y_train)
    xgb_results = evaluate_model(xgb_model, X_test, y_test, 'XGBoost')
    save_confusion_matrix(xgb_model, X_test, y_test, 'XGBoost')
    save_model(xgb_model, 'xgboost')
    save_model(scaler, 'scaler')

    evaluate_improvements(lr_results, xgb_results)

    print()
    print("US8_TG_72 and US8_TG_73 completed successfully.")

    # =========================================================
    # US8_T5 — Save Model
    # =========================================================
    print()
    print("=" * 50)
    print("US8_TG_74 — Saving Results...")
    print("=" * 50)

    save_results([lr_results, xgb_results])

    # =========================================================
    #  US8_T5 - Save test set for US9
    # =========================================================
    print()
    print("=" * 50)
    print("Saving test set for US9...")
    print("=" * 50)
    test_set_path = os.path.join(MODEL_PATH, 'test_set.pkl')
    with open(test_set_path, 'wb') as f:
        pickle.dump({'X_test': X_test, 'y_test': y_test}, f)
    print(f"Saved test set → {test_set_path}")
    print("=" * 50)

    print()
    print("All US8 ML model training completed successfully.")