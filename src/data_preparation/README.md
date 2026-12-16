# Data preparation

Cleans raw records, constructs model inputs and generates supervised targets.

## Modules

| Module | Responsibility |
|---|---|
| [`preprocessing.py`](preprocessing.py) | Standardizes columns, vehicle identifiers, categories, dates and numerical types; removes exact duplicates and driver PII. |
| [`feature_engineering.py`](feature_engineering.py) | Combines monthly data, merges vehicle metadata with telemetry, generates repair targets, selects features and splits records chronologically. |
| [`dataset.py`](dataset.py) | Coordinates historical and shared feature preparation for training and evaluation. |

## Workflow notes

The target is 1 when an unplanned repair occurs strictly after the telemetry date and within 14 days; otherwise it is 0 if the full observation window is available. Incomplete windows receive an unknown label and are excluded from supervised splits. Training and evaluation boundaries must not be crossed by label windows.

[Source overview](../README.md) · [Project README](../../README.md)
