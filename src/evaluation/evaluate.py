import numpy as np
import pandas as pd
import logging

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

from src.data_validation.checks import check_dataframe
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.core.config import TARGET_COLUMN,CLASSIFICATION_THRESHOLD

logger = logging.getLogger(__name__)

def evaluate_model(
    model: Pipeline,
    evaluation_df: pd.DataFrame,
    threshold: float = CLASSIFICATION_THRESHOLD
) -> dict:

    # Validate evaluation dataframe
    check_dataframe(evaluation_df)

    if evaluation_df.empty:
        raise ValueError("Evaluation dataset is empty")

    required_columns = (
        set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    )

    missing_columns = (
        required_columns - set(evaluation_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing evaluation columns: {missing_columns}"
        )

    # Validate threshold
    if not 0 <= threshold <= 1:
        raise ValueError(
            "Classification threshold must be between 0 and 1"
        )

    # Separate features and target
    X_eval = evaluation_df[list(FEATURE_COLUMNS)]

    y_eval = evaluation_df[TARGET_COLUMN]

    # Validate target
    if y_eval.isna().any():
        raise ValueError("Evaluation target contains missing values")

    if not y_eval.isin([0, 1]).all():
        raise ValueError("Evaluation target must be binary")

    if y_eval.nunique() != 2:
        raise ValueError(
            "Evaluation requires both target classes"
        )

    y_eval = y_eval.astype(int)

    # Generate positive class probabilities
    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(X_eval)[:, positive_index]

    # Generate predicted classes
    predictions = (probabilities >= threshold).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_eval,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Calculate evaluation metrics
    metrics = {
        "accuracy": float(
            accuracy_score(y_eval, predictions)
        ),
        "precision": float(
            precision_score(
                y_eval,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_eval,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_eval,
                predictions,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_eval, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y_eval,
                probabilities
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_eval,
                probabilities
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "threshold": float(threshold),
        "sample_count": len(y_eval)
    }

    logger.info(
        f"Model evaluation completed | "
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )

    return metrics

def main():

    from src.data_preparation.dataset import prepare_dataset
    from src.registry.model_io import load_model

    logging.basicConfig(level=logging.INFO)

    # Prepare validation dataset
    _, validation_df, _ = prepare_dataset()

    # Load the previously trained baseline
    model = load_model()

    # Evaluate the saved model
    metrics = evaluate_model(
        model,
        validation_df
    )

    print("\n========== Baseline Evaluation ==========")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.6f}")

        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
