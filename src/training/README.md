# Model training

Fits candidate models and tracks training experiments.

## Modules

| Module | Responsibility |
|---|---|
| [`train.py`](train.py) | Validates binary training targets, fits the preprocessing/classifier pipeline and applies reproducibility settings. |
| [`experiment_tracking.py`](experiment_tracking.py) | Tracks model runs, parameters, metrics, dataset lineage and artifacts in MLflow. |
| [`retrain.py`](retrain.py) | Trains a production candidate, compares it with the champion and applies the promotion decision. |

## Workflow notes

The initial baseline is logistic regression and the challenger is random forest. Fit preprocessing exclusively on training records. Retraining uses cumulative accepted data and a temporally separated evaluation set.

[Source overview](../README.md) · [Project README](../../README.md)
