# Monitoring and observability

Detects distribution shifts in accepted monthly production data.

## Modules

| Module | Responsibility |
|---|---|
| [`drift.py`](drift.py) | Calculates numerical PSI and KS statistics, categorical chi-square tests and changes in missing-value rates. |
| [`monitoring.py`](monitoring.py) | Extracts maximum numerical PSI, records monthly history and logs drift reports to MLflow. |
| [`alerts.py`](alerts.py) | Applies configured consecutive-window warning and action thresholds. |

## Workflow notes

The demo uses warning PSI 0.10, action PSI 0.25 and two consecutive monthly windows. No persistent drift leads to WAIT; persistent warning leads to INVESTIGATE; persistent action can trigger retraining when labelled data is available. Repeated scheduler executions are not new monthly windows. PSI measures distribution shift, not predictive accuracy.

[Source overview](../README.md) · [Project README](../../README.md)
