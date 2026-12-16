# Data ingestion

Loads historical data and manages incoming monthly telemetry and repair batches.

## Modules

| Module | Responsibility |
|---|---|
| [`ingestion.py`](ingestion.py) | Loads historical CSV datasets with logging and ingestion safeguards. |
| [`batch_discovery.py`](batch_discovery.py) | Discovers complete monthly telemetry/repair pairs in `data/incoming/`. |
| [`batch_manifest.py`](batch_manifest.py) | Tracks batch hashes, acceptance status and processing decisions; avoids reprocessing unchanged inputs. |
| [`batch_processing.py`](batch_processing.py) | Validates incoming batches and manages accepted and rejected archives. |
| [`accepted_dataset.py`](accepted_dataset.py) | Assembles historical and accepted production data through a specified month. |

## Workflow notes

Rejected batches require correction before acceptance. Apply documented patches to incoming copies, not original course files. See [patches](../../patches/).

[Source overview](../README.md) · [Project README](../../README.md)
