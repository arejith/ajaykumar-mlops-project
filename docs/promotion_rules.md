# Model Promotion Policy

## Promotion Rule

A challenger model is eligible for automatic promotion when its ROC-AUC exceeds that of the current champion by at least 0.02 on the same temporally held-out evaluation dataset.

If this condition is not satisfied, the current champion is retained.

## Threshold Selection and Rationale

The minimum absolute ROC-AUC gain of 0.02 was selected through an AI-assisted subject matter assessment considering the following factors.

### Statistical uncertainty

Small observed improvements may result from sampling variability, sensor noise, training randomness, label uncertainty and correlated observations rather than genuine improvements in predictive capability.

The minimum improvement margin provides a buffer against marginal performance fluctuations. However, it does not independently establish statistical significance.

### Business and economic considerations

Unplanned vehicle repairs can result in maintenance expenditure, vehicle downtime and operational disruption.

Although incremental model improvements may provide economic value, frequent deployment of marginally improved models introduces additional validation, monitoring and maintenance costs.

### Opportunity cost

Engineering resources spent evaluating and deploying negligible improvements could instead be invested in developing substantially better models, improving data quality, engineering more informative features and reducing missed repair-risk predictions.

### Operational stability

A predefined improvement margin discourages unnecessary model replacement and supports consistent, reproducible and auditable deployment decisions.

### Safety and ethical considerations

Replacing an established model solely on the basis of negligible improvements may introduce unnecessary uncertainty into maintenance decisions.

An improvement in ROC-AUC does not necessarily guarantee fewer false negatives, improved vehicle safety, reduced maintenance expenditure or equitable performance across vehicle groups.

Consequently, recall, false negatives, subgroup performance and probability prediction quality should inform deployment suitability.

## Statistical Evaluation

Both models are evaluated using the same temporally held-out records.

A paired Brier score comparison with a 95% confidence interval is reported as complementary statistical evidence regarding probability prediction performance.

## Limitations

The 0.02 threshold represents a provisional engineering decision rather than a statistically derived optimum or universally accepted industry standard.

Further analysis of AUC sampling variability, intervention costs, maintenance outcomes and operational risks would be required to establish an empirically optimized threshold.

No absolute ROC-AUC floor is imposed because an appropriate domain-specific minimum has not been established.

The system supports maintenance decisions and does not replace routine vehicle inspections or professional safety assessments.

## Policy Revision

This revised policy was proposed after the original production simulation. Original simulation results and configuration history must be preserved separately.

## References

1. MLflow — Model Validation and MetricThreshold API.
https://www.mlflow.org/docs/latest/api_reference/python_api/mlflow.models.html

2. Google — Rules of Machine Learning.
https://developers.google.com/machine-learning/guides/rules-of-ml

3. NIST — AI Risk Management Framework.
https://www.nist.gov/itl/ai-risk-management-framework

4. Scikit-learn — Cost-sensitive decision threshold tuning.
https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html

5. Historical Fleet Maintenance Dataset, January–June 2025.

6. MLOps course materials — Model Evaluation, Promotion and Monitoring.