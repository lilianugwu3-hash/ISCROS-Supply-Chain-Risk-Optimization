# ISCROS-Capstone-Project
ISCROS is a dual-dataset predictive–prescriptive analytics system that integrates machine learning and optimization to predict delivery delays and enable risk-aware supply chain decision-making using Olist and Brunel datasets.

## Team Project

This repository contains a graduate capstone project completed collaboratively by a team of four as part of the Master's in Data Analytics program.

## My Contributions

My primary contributions to this project included:

- Development and evaluation of machine learning models (Logistic Regression and XGBoost).
- Model performance evaluation and result interpretation.
- Support for integrating predictive analytics with the supply chain optimization framework.

> **Note:** This repository is intended to showcase my individual contributions to the overall team project.

## PIPELINE WORKFLOW DOCUMENTATION
# ============================================================
# PIPELINE WORKFLOW DOCUMENTATION
# ============================================================


### Pipeline Steps

The ISCROS master pipeline automates the full analytics workflow:

1. Generate ML delay-risk predictions
2. Aggregate logistics risk scores
3. Map risk scores to logistics routes
4. Create final risk-mapping dataset
5. Run baseline MILP optimization
6. Run risk-aware MILP optimization
7. Compare optimization outputs
8. Perform sensitivity analysis
9. Generate SHAP explainability outputs
10. Run hypothesis testing
11. Launch Streamlit dashboard

Run the full pipeline:

```bash
python src/optimization/run_iscros_pipeline.py
```

---

## SHAP Explainability Workflow

ISCROS uses SHAP (SHapley Additive Explanations) to interpret the XGBoost delay-risk prediction model.

The explainability workflow:

* loads the trained XGBoost model,
* computes SHAP values,
* evaluates feature impact on delay-risk prediction,
* generates explainability visualizations,
* exports SHAP importance metrics.

Run SHAP analysis:

```bash
python src/modeling/explain_predictions.py
```

---

## Explainability Outputs

Generated outputs include:

| Output                        | Description                                  |
| ----------------------------- | -------------------------------------------- |
| `shap_summary_plot.png`       | Global SHAP feature importance visualization |
| `shap_feature_importance.csv` | Numerical SHAP importance rankings           |

Output directory:

```text
outputs/shap/
```

---

## Optimization Outputs

ISCROS generates both baseline and risk-aware optimization outputs.

| Output                             | Description                          |
| ---------------------------------- | ------------------------------------ |
| `baseline_solution.csv`            | Cost-only MILP optimization results  |
| `risk_aware_solution.csv`          | Risk-aware MILP optimization results |
| `baseline_vs_risk_comparison.csv`  | Baseline vs risk-aware comparison    |
| `sensitivity_analysis_results.csv` | Sensitivity analysis results         |

Output directory:

```text
outputs/optimization_results/
```

---

## Hypothesis Testing Outputs

ISCROS validates H3 and H4 statistically using optimization and sensitivity-analysis results.

| Output                         | Description                             |
| ------------------------------ | --------------------------------------- |
| `h3_test_results.csv`          | H3 statistical test results             |
| `h4_test_results.csv`          | H4 statistical test results             |
| `hypothesis_interpretation.md` | Statistical interpretation and findings |

Output directory:

```text
outputs/hypothesis_testing/
```


# ============================================================
# STREAMLIT DASHBOARD
# ============================================================
Run the dashboard with:

```bash
streamlit run dashboard/app.py
```
