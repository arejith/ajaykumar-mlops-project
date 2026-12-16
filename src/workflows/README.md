# Workflow orchestration

Connects ingestion, preparation, training, monitoring, registry and serving operations.

## Modules

| Module | Responsibility |
|---|---|
| [`orchestration.py`](orchestration.py) | Coordinates historical training and production processing. |
| [`pipeline.py`](pipeline.py) | Builds the fitted scikit-learn pipeline: numerical median imputation and scaling, categorical one-hot encoding, then classification. |
| [`prefect_pipeline.py`](prefect_pipeline.py) | Provides Prefect tasks and flows for initial training, a single production run and scheduled processing. |
| [`production_pipeline.py`](production_pipeline.py) | Applies monitoring decisions, conditional retraining and champion selection. |
| [`serve_pipeline.py`](serve_pipeline.py) | Supports prediction workflow using the serving model. |

## Workflow notes

From the repository root, initialize historical training with `python -m src.workflows.prefect_pipeline --initial-training`, run production once with `python -m src.workflows.prefect_pipeline`, or start the scheduler with `python -m src.workflows.prefect_pipeline --schedule` after starting the local Prefect server and configuring the environment. The demo cron is `* * * * *`. Avoid concurrent manual and scheduled production runs.

[Source overview](../README.md) · [Project README](../../README.md)
