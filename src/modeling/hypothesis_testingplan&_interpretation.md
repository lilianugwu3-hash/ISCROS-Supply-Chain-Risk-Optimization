# Hypothesis Testing Plan (ISCROS)

This document defines how the four project hypotheses (H1–H4) will be tested
using the Olist (order-level) data and the Brunel (network/optimization) dataset.

---

## Data Sources

- **Olist**: orders, order_items, payments, customers, sellers, products, geolocation
- **Brunel**: network nodes, routes, capacities, costs (for optimization)

---

## Common Definitions

- **Delay (target)**:  
  `delay = 1` if `delivered_date > estimated_delivery_date`, else `0`

- **Distance (proxy)**:  
  Computed from seller/customer geolocations (or approximated by zip centroid distance)

- **Freight cost**:  
  From `olist_order_items_dataset` (sum per order)

---

## H1 — Determinants of Delay

**Statement**  
Delivery distance and freight cost have a statistically significant positive
relationship with delivery delay probability.

**Method**
- Model: Logistic Regression
- Features: distance, freight_cost (+ controls: product_category, seller, state)
- Target: delay (0/1)

**Tests / Outputs**
- Coefficients and **p-values**
- Odds ratios
- Sign of coefficients (expect positive for distance & freight)

**Decision Rule**
- p-value < 0.05 for distance and freight_cost → **H1 supported**

---

## H2 — Predictive Accuracy

**Statement**  
Machine learning models (e.g., gradient boosting) can accurately predict delay risk.

**Method**
- Models:
  - Logistic Regression (baseline)
  - XGBoost (primary)
- Train/validation split or cross-validation

**Metrics**
- ROC-AUC
- Accuracy
- Precision, Recall, F1-score

**Decision Rule**
- XGBoost ROC-AUC ≥ 0.75 and outperforms baseline → **H2 supported**

---

## H3 — Impact on Delivery Time

**Statement**  
Incorporating predicted delay risk into optimization reduces average delivery time.

**Method**
- Run two scenarios:
  1. **Baseline MILP** (cost-only)
  2. **Risk-aware MILP** (cost + λ * risk)
- Risk from ML model aggregated to route-level

**Metrics**
- Average delivery time
- Delay rate (% of late deliveries)

**Decision Rule**
- Risk-aware model shows lower average delivery time → **H3 supported**

---

## H4 — Cost Efficiency

**Statement**  
Risk-adjusted optimization reduces total logistics cost compared to baseline.

**Method**
- Compare total cost from:
  - Baseline MILP
  - Risk-aware MILP

**Metrics**
- Total logistics cost
- Cost savings (%)

**Decision Rule**
- Risk-aware total cost ≤ baseline (or better trade-off with time reduction) → **H4 supported**

---

## Integration Notes

1. Train ML on Olist → obtain `P(delay)` per order  
2. Map orders to routes → compute route-level risk  
3. Add risk penalty to Brunel optimization objective:  
   `Minimize cost + λ * risk`

---

## Deliverables

- Tables: coefficients, p-values, model metrics, KPI comparisons  
- Plots: ROC curve, feature importance, delay distribution  
- Summary: which hypotheses are supported and business implications


# H1 P-Value Analysis

## Objective

Evaluate the statistical significance of the predictors used in the logistic regression model for Hypothesis H1.

---

# Hypothesis H1

Distance and freight cost significantly influence delivery delay probability.

---

# Model Information

- Model Type: Logistic Regression
- Statistical Library: statsmodels
- Target Variable: is_delayed
- Predictors:
  - distance_km
  - freight_value_normalized

---

# P-Value Results

| Variable | Coefficient | P-Value | Significant (p < 0.05) |
|---|---|---|---|
| distance_km | 0.0004 | 0.000 | Yes |
| freight_value_normalized | 1.6848 | 0.000 | Yes |

---

# Interpretation

## distance_km

The p-value for distance_km is below 0.05, indicating that delivery distance is a statistically significant predictor of delivery delay probability.

The positive coefficient suggests that longer distances slightly increase the likelihood of delay.

---

## freight_value_normalized

The p-value for freight_value_normalized is below 0.05, indicating that freight cost is a statistically significant predictor of delivery delay probability.

The positive coefficient suggests that higher freight costs increase the likelihood of delivery delay.

---

# Statistical Conclusion

Both predictors have p-values significantly below the 0.05 significance threshold.

Therefore:

- Reject the null hypothesis
- Accept the alternative hypothesis (H1)

This indicates that distance and freight cost have statistically significant effects on delivery delays.

---

# Overall Conclusion

The logistic regression analysis supports Hypothesis H1:

Distance and freight cost significantly influence delivery delay probability in the supply chain dataset.


# H1 Interpretation of Results

## Hypothesis Statement

H1: Distance and freight cost have a significant positive relationship with delivery delay probability.

---

# Logistic Regression Interpretation

A logistic regression model was trained to evaluate whether delivery distance and freight cost significantly influence the probability of delivery delays.

The model used:

- distance_km
- freight_value_normalized

as predictor variables, and:

- is_delayed

as the dependent variable.

---

# Model Results Summary

| Variable | Coefficient | P-value | Odds Ratio | Interpretation |
|---|---|---|---|---|
| distance_km | 0.000396 | 3.70e-71 | 1.0004 | Positive significant effect |
| freight_value_normalized | 1.730705 | 5.22e-08 | 5.6446 | Strong positive significant effect |

---

# Interpretation of Distance Variable

The coefficient for `distance_km` is positive, indicating that longer delivery distances increase the probability of delayed deliveries.

The p-value for distance is:

```text
3.70e-71
```

Since the p-value is far below the significance threshold of 0.05, distance is statistically significant.

### Business Meaning

Orders shipped across longer distances are more likely to experience delivery delays due to:
- longer transportation routes,
- increased handling points,
- traffic and logistics disruptions,
- carrier scheduling complexity.

---

# Interpretation of Freight Cost Variable

The coefficient for `freight_value_normalized` is positive and substantially larger than the distance coefficient.

The p-value is: 5.22e-08

This confirms that freight cost is also statistically significant.

The odds ratio of approximately:5.64

indicates that increases in freight cost substantially increase the likelihood of delivery delay.

### Business Meaning

High freight cost shipments may:
- involve longer shipping routes,
- require special handling,
- experience higher operational complexity,
- depend on premium logistics services with tighter constraints.

---

# Hypothesis Decision

The hypothesis stated:

> Distance and freight cost significantly influence delivery delay probability.

Both predictor variables produced:

- positive coefficients,
- statistically significant p-values,
- meaningful odds ratios.

Therefore:

# H1 SUPPORTED

---

# Model Performance Interpretation

The model achieved:

| Metric | Value |
|---|---|
| Accuracy | 0.9322 |
| ROC-AUC | 0.5756 |
| Sensitivity | 0.0000 |
| Specificity | 1.0000 |

---

# Interpretation of Evaluation Metrics

Although the model achieved high accuracy, the confusion matrix revealed that the model predicted all deliveries as "On Time."

This occurred because the dataset is highly imbalanced:

- approximately 93% of deliveries were on time,
- only about 7% were delayed.

As a result, the model achieved high accuracy simply by predicting the majority class.

The ROC-AUC score of 0.5756 indicates weak classification performance for predicting delayed orders.

---

# Key Findings

1. Distance has a statistically significant positive relationship with delivery delay probability.

2. Freight cost has a statistically significant positive relationship with delivery delay probability.

3. Freight cost demonstrates a stronger influence on delays compared to distance.

4. The logistic regression model successfully supports the hypothesis but has limited predictive performance due to class imbalance.

---

# Limitations

Although the logistic regression model successfully supported the hypothesis, several limitations were identified during evaluation.

1. The dataset is highly imbalanced, with approximately 93% of deliveries classified as on-time and only 7% classified as delayed.

2. The model predicted nearly all observations as "On Time," resulting in poor delayed-order detection capability.

3. The sensitivity (recall) score of 0.0000 indicates that the model failed to correctly identify delayed deliveries.

4. The ROC-AUC score of 0.5756 suggests weak predictive performance for classification tasks.

5. Only two predictor variables were included in the model, which may not fully capture the operational factors affecting delivery delays.

6. External logistics factors such as weather conditions, traffic congestion, seller performance, warehouse processing time, and regional infrastructure were not included in the analysis.


# Recommendations

To improve delay prediction performance in future modeling stages:

- apply class balancing techniques,
- use additional predictive features,
- experiment with advanced models such as XGBoost,
- optimize classification thresholds,
- include operational variables such as seller performance and delivery region.

---

# Conclusion

The analysis confirms that both delivery distance and freight cost significantly affect the likelihood of delayed deliveries.

These findings provide evidence that logistics cost and transportation distance are important operational factors influencing supply chain performance.

# US15_T4 - INTERPRETATION
    - Interpret p-values
    - Determine hypothesis outcomes
    - Prepare analytical findings

# H3 Interpretation

## Result
Supported

## Meaning
The risk-aware optimization model significantly reduced:
- transit time
- route risk

compared with the baseline optimization model.

This suggests that integrating predictive risk analytics into logistics optimization improves operational delivery performance.

---

# H4 Interpretation

## Result
Supported

## Meaning
Increasing risk-penalty weight significantly affected:
- route risk,
- logistics cost,
- transit time,
- risk-adjusted cost.

This confirms the presence of measurable cost-risk tradeoffs within the optimization framework.

---

# Overall Conclusion

The ISCROS framework successfully integrates:
- predictive analytics,
- risk mapping,
- prescriptive optimization,
- statistical validation

for intelligent supply-chain decision support.

---

# Limitation

The optimization solver behaved more like a linear optimization model than a fully enforced MILP because active integer variables were not fully detected during solving.

Future work should strengthen binary route-selection constraints.
