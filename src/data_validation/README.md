# Data validation

Enforces data quality contracts before records enter the modelling workflow.

## Modules

| Module | Responsibility |
|---|---|
| [`checks.py`](checks.py) | Checks schemas, required values, numerical ranges, categorical values, data types, duplicates and vehicle referential integrity. |

## Workflow notes

Required validation failures stop acceptance; allowed missing measurements can be logged and handled later by the fitted model pipeline. See [numerical validation rules](../../docs/numerical_validation.md).

[Source overview](../README.md) · [Project README](../../README.md)
