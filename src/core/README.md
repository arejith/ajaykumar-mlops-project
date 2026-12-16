# Core utilities

Shared configuration, file handling and dataset integrity checks.

## Modules

| Module | Responsibility |
|---|---|
| [`config.py`](config.py) | Loads project settings from `configs/config.yaml`, including paths, seeds, model parameters and monitoring thresholds. |
| [`file_utils.py`](file_utils.py) | Provides shared file-handling utilities. |
| [`get_data_hash.py`](get_data_hash.py) | Retrieves the historical DVC dataset hash and verifies dataset integrity. |

## Workflow notes

Keep configuration centralized. Verify historical data integrity before training; do not update a DVC pointer merely to hide a mismatch.

[Source overview](../README.md) · [Project README](../../README.md)
