# Model and dataset registry

Maintains model lineage, promotion decisions and versioned production datasets.

## Modules

| Module | Responsibility |
|---|---|
| [`model_io.py`](model_io.py) | Saves and loads trusted serialized model artifacts. |
| [`model_registry.py`](model_registry.py) | Manages MLflow model versions, champion alias and serving exports. |
| [`production_versioning.py`](production_versioning.py) | Creates DVC-tracked production training/evaluation snapshots and metadata. |
| [`promotion.py`](promotion.py) | Encapsulates model promotion policy. |

## Workflow notes

Preserve dataset hashes, model run IDs and version information. Retraining does not automatically replace the champion. Only trusted model artifacts should be loaded.

[Source overview](../README.md) · [Project README](../../README.md)
