# Source code overview

The source packages implement the fleet predictive maintenance MLOps lifecycle.

| Package | Purpose |
|---|---|
| [core](core/README.md) | Shared configuration, file handling and dataset integrity checks. |
| [data_ingestion](data_ingestion/README.md) | Loads historical data and manages incoming monthly telemetry and repair batches. |
| [data_preparation](data_preparation/README.md) | Cleans raw records, constructs model inputs and generates supervised targets. |
| [data_validation](data_validation/README.md) | Enforces data quality contracts before records enter the modelling workflow. |
| [evaluation](evaluation/README.md) | Measures predictive performance and supports evidence-based model selection. |
| [observability](observability/README.md) | Detects distribution shifts in accepted monthly production data. |
| [registry](registry/README.md) | Maintains model lineage, promotion decisions and versioned production datasets. |
| [release](release/README.md) | Supports controlled model deployment and repeatable execution. |
| [training](training/README.md) | Fits candidate models and tracks training experiments. |
| [workflows](workflows/README.md) | Connects ingestion, preparation, training, monitoring, registry and serving operations. |

## Execution flow

Ingestion → cleaning and validation → feature and label preparation → training and evaluation → registry and serving. During production, accepted batches are monitored for drift and may trigger versioned retraining and candidate comparison.

[Project README](../README.md)
