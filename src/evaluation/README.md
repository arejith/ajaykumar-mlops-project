# Model evaluation

Measures predictive performance and supports evidence-based model selection.

## Modules

| Module | Responsibility |
|---|---|
| [`evaluate.py`](evaluate.py) | Computes classification and probability-based evaluation metrics. |
| [`compare.py`](compare.py) | Provides paired comparison calculations, including Brier-score differences. |
| [`model_comparison.py`](model_comparison.py) | Compares champion and challenger using a common evaluation dataset and the configured promotion policy. |
| [`final_evaluation.py`](final_evaluation.py) | Evaluates the selected historical model on the reserved test partition. |

## Workflow notes

Compare models on identical evaluation records. ROC-AUC gain governs promotion under the documented policy; paired Brier evidence supplements the decision. See [promotion rules](../../docs/promotion_rules.md).

[Source overview](../README.md) · [Project README](../../README.md)
