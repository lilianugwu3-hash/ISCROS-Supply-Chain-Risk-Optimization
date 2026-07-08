# evaluate_model.py
# US9 — Model Evaluation | ISCROS Capstone Project
# Reference: TG-73, TG-74, TG-75, TG-76
#
# PURPOSE (distinct from US8/train_model.py):
#   US8 trains and saves models + the test set.
#   US9 loads those saved artifacts and evaluates them —
#   it does NOT re-train, re-split, or re-scale anything.
#
# Inputs  (produced by US8/train_model.py):
#   outputs/logistic_regression.pkl
#   outputs/xgboost.pkl
#   outputs/scaler.pkl
#   outputs/test_set.pkl
#
# Outputs:
#   outputs/figures/roc_curve_comparison.png
#   outputs/figures/confusion_matrix_logistic_regression.png
#   outputs/figures/confusion_matrix_xgboost.png
#   outputs/evaluation_results.csv

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve, auc
)

# ── paths ──────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, '../../outputs')
FIGURES_PATH = os.path.join(MODEL_PATH, 'figures')


# ══════════════════════════════════════════════════════════════════════
# HELPER — load any pickle artifact saved by US8
# ══════════════════════════════════════════════════════════════════════
def load_artifact(filename: str):
    """Load a pickle file from outputs/. Raise clearly if missing."""
    filepath = os.path.join(MODEL_PATH, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Required artifact not found: {filepath}\n"
            "Run train_model.py (US8) first."
        )
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    print(f"Loaded: {filename}")
    return obj


# ══════════════════════════════════════════════════════════════════════
# US9_T1 — Load saved test set from US8
# ══════════════════════════════════════════════════════════════════════
def load_test_set():
    """
    US9_TG_73 — Load the exact test set that US8 held out during training.
    No re-splitting, no re-scaling — we use what US8 saved.
    """
    data   = load_artifact('test_set.pkl')
    X_test = data['X_test']
    y_test = data['y_test']

    print(f"\nTest set shape  : {X_test.shape}")
    print(f"Delay rate      : {y_test.mean():.2%}")
    return X_test, y_test


# ══════════════════════════════════════════════════════════════════════
# US9_T1 — Compute Metrics
# ══════════════════════════════════════════════════════════════════════
def compute_metrics(model, X_test, y_test, model_name: str) -> dict:
    """
    US9_TG_73 — Compute accuracy, precision, recall, F1, ROC-AUC
    and print a full classification report for both models.
    """
    y_pred    = model.predict(X_test)
    y_prob    = model.predict_proba(X_test)[:, 1]

    acc       = accuracy_score(y_test, y_pred)
    prec      = precision_score(y_test, y_pred, zero_division=0)
    rec       = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    auc_score = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*55}")
    print(f"US9_TG_73 | {model_name} — METRICS")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc_score:.4f}")
    print()
    print(classification_report(
        y_test, y_pred,
        target_names=['On Time', 'Delayed'],
        zero_division=0
    ))

    return {
        'model'    : model_name,
        'accuracy' : acc,
        'precision': prec,
        'recall'   : rec,
        'f1'       : f1,
        'auc'      : auc_score,
    }


# ══════════════════════════════════════════════════════════════════════
# US9_T2 — Plot ROC Curve
# ══════════════════════════════════════════════════════════════════════
def plot_roc_curve(models_dict: dict, X_test, y_test):
    """
    US9_TG_74 — Generate a single ROC curve plot comparing both models,
    calculate and annotate AUC scores, save to outputs/figures/.
    """
    os.makedirs(FIGURES_PATH, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, model in models_dict.items():
        y_prob        = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _   = roc_curve(y_test, y_prob)
        auc_score     = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2,
                label=f"{model_name} (AUC = {auc_score:.4f})")
        print(f"US9_TG_74 | {model_name} AUC: {auc_score:.4f}")

    # random-classifier baseline
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Baseline')

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('US9_TG_74 | ROC Curve — Model Comparison', fontsize=14)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)

    filepath = os.path.join(FIGURES_PATH, 'roc_curve_comparison.png')
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    print("Saved: roc_curve_comparison.png")


# ══════════════════════════════════════════════════════════════════════
# US9_T3 — Confusion Matrix
# ══════════════════════════════════════════════════════════════════════
def plot_confusion_matrix(model, X_test, y_test, model_name: str):
    """
    US9_TG_75 — Generate confusion matrix, interpret TP/TN/FP/FN errors,
    print false positive and false negative rates,
    save image to outputs/figures/.
    """
    os.makedirs(FIGURES_PATH, exist_ok=True)

    y_pred         = model.predict(X_test)
    cm             = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n{'='*55}")
    print(f"US9_TG_75 | {model_name} — CONFUSION MATRIX")
    print(f"{'='*55}")
    print(f"  True Negatives  (correct on-time)            : {tn}")
    print(f"  False Positives (predicted late, was on-time): {fp}")
    print(f"  False Negatives (predicted on-time, was late): {fn}")
    print(f"  True Positives  (correct delayed)            : {tp}")
    print()
    print(f"  False Positive Rate : {fp / (fp + tn):.4f}")
    print(f"  False Negative Rate : {fn / (fn + tp):.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['On Time', 'Delayed'], fontsize=11)
    ax.set_yticklabels(['On Time', 'Delayed'], fontsize=11)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'US9_TG_75 | Confusion Matrix — {model_name}', fontsize=13)

    labels = [['TN', 'FP'], ['FN', 'TP']]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}",
                    ha='center', va='center',
                    color='black', fontsize=13, fontweight='bold')

    safe_name = model_name.lower().replace(' ', '_')
    filepath  = os.path.join(FIGURES_PATH, f'confusion_matrix_{safe_name}.png')
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Saved: confusion_matrix_{safe_name}.png")


# ══════════════════════════════════════════════════════════════════════
# US9_T4 — Compare Models & Select Best
# ══════════════════════════════════════════════════════════════════════
def compare_models(lr_results: dict, xgb_results: dict) -> str:
    """
    US9_TG_76 — Compare Logistic Regression (baseline) vs XGBoost across
    all metrics, select the best model by ROC-AUC, save results CSV.
    """
    print(f"\n{'='*60}")
    print("US9_TG_76 | MODEL COMPARISON — BASELINE vs XGBOOST")
    print(f"{'='*60}")
    print(f"{'Metric':<12} {'Logistic Reg':>15} {'XGBoost':>12} {'Improvement':>14}")
    print("-" * 60)

    for m in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
        lr_val  = lr_results[m]
        xgb_val = xgb_results[m]
        diff    = xgb_val - lr_val
        sign    = '+' if diff >= 0 else ''
        print(f"{m:<12} {lr_val:>15.4f} {xgb_val:>12.4f} {sign}{diff:>13.4f}")

    best     = 'XGBoost' if xgb_results['auc'] > lr_results['auc'] else 'Logistic Regression'
    best_auc = max(xgb_results['auc'], lr_results['auc'])

    print()
    print(f"  Best model : {best}")
    print(f"  Best AUC   : {best_auc:.4f}")

    # ── US9_TG_76 — save comparison CSV ───────────────────────────
    os.makedirs(MODEL_PATH, exist_ok=True)
    results_df   = pd.DataFrame([lr_results, xgb_results])
    results_path = os.path.join(MODEL_PATH, 'evaluation_results.csv')
    results_df.to_csv(results_path, index=False)
    print("\nSaved: evaluation_results.csv")
    print(results_df.to_string(index=False))

    return best


# ══════════════════════════════════════════════════════════════════════
# MAIN EXECUTION — US9
# ══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':

    # =========================================================
    # US9_T1 — Load saved test set (produced by US8)
    # =========================================================
    print("=" * 55)
    print("US9_TG_73 — Loading saved test set from US8 outputs...")
    print("=" * 55)
    X_test, y_test = load_test_set()

    print()
    print("US9_TG_73 — Loading trained models from US8 outputs...")
    print("=" * 55)
    lr_model  = load_artifact('logistic_regression.pkl')
    xgb_model = load_artifact('xgboost.pkl')

    print()
    print("US9_TG_73 completed successfully.")

    # =========================================================
    # US9_T1 — Compute Metrics
    # =========================================================
    print()
    print("=" * 55)
    print("US9_TG_73 — Computing Metrics...")
    print("=" * 55)

    lr_results  = compute_metrics(lr_model,  X_test, y_test, 'Logistic Regression')
    xgb_results = compute_metrics(xgb_model, X_test, y_test, 'XGBoost')

    print()
    print("US9_TG_73 completed successfully.")

    # =========================================================
    # US9_T2 — Plot ROC Curve
    # =========================================================
    print()
    print("=" * 55)
    print("US9_TG_74 — Plotting ROC Curve...")
    print("=" * 55)

    plot_roc_curve(
        {'Logistic Regression': lr_model, 'XGBoost': xgb_model},
        X_test, y_test
    )

    print()
    print("US9_TG_74 completed successfully.")

    # =========================================================
    # US9_T3 — Confusion Matrix
    # =========================================================
    print()
    print("=" * 55)
    print("US9_TG_75 — Generating Confusion Matrices...")
    print("=" * 55)

    plot_confusion_matrix(lr_model,  X_test, y_test, 'Logistic Regression')
    plot_confusion_matrix(xgb_model, X_test, y_test, 'XGBoost')

    print()
    print("US9_TG_75 completed successfully.")

    # =========================================================
    # US9_T4 — Compare Models & Select Best
    # =========================================================
    print()
    print("=" * 55)
    print("US9_TG_76 — Comparing Models...")
    print("=" * 55)

    best_model = compare_models(lr_results, xgb_results)

    print()
    print("US9_TG_76 completed successfully.")

    print()
    print("=" * 55)
    print("All US9 model evaluation completed successfully.")
    print(f"Selected best model: {best_model}")
    print("=" * 55)