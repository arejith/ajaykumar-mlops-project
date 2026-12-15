
import numpy as np
import pandas as pd
import pytest

from unittest.mock import Mock

from src.evaluation.evaluate import evaluate_model

from src.data_preparation.feature_engineering import (
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS
)

from src.core.config import (
    TARGET_COLUMN,
    RANDOM_STATE,
    CLASSIFICATION_THRESHOLD
)


# =====================================================
# FIXTURES
# =====================================================

@pytest.fixture
def evaluation_df():

    rng = np.random.default_rng(RANDOM_STATE)

    n_samples = 4

    data = {
        column: rng.uniform(1, 100, n_samples)
        for column in NUMERICAL_FEATURES
    }

    data["vehicle_type"] = [
        "pickup", "van", "pickup", "van"
    ]

    data["make"] = [
        "Toyota", "Ford", "Toyota", "Ford"
    ]

    data["depot"] = [
        "East", "West", "East", "West"
    ]

    data["fuel_type"] = [
        "gasoline", "diesel", "gasoline", "diesel"
    ]

    data[TARGET_COLUMN] = [0, 0, 1, 1]

    return pd.DataFrame(data)


@pytest.fixture
def model():

    mock_model = Mock()

    mock_model.classes_ = np.array([0, 1])

    mock_model.predict_proba.return_value = np.array([
        [0.9, 0.1],
        [0.4, 0.6],
        [0.6, 0.4],
        [0.1, 0.9]
    ])

    return mock_model


# =====================================================
# OUTPUT STRUCTURE TESTS
# =====================================================

def test_evaluate_returns_dictionary(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    assert isinstance(metrics, dict)


def test_all_metrics_present(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    expected_keys = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "threshold",
        "sample_count"
    }

    assert set(metrics.keys()) == expected_keys


def test_sample_count(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    assert metrics["sample_count"] == len(evaluation_df)


def test_default_threshold(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    assert metrics["threshold"] == CLASSIFICATION_THRESHOLD


# =====================================================
# METRIC CORRECTNESS TESTS
# =====================================================

def test_accuracy(model, evaluation_df):

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["accuracy"] == pytest.approx(0.5)


def test_precision(model, evaluation_df):

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["precision"] == pytest.approx(0.5)


def test_recall(model, evaluation_df):

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["recall"] == pytest.approx(0.5)


def test_f1_score(model, evaluation_df):

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["f1"] == pytest.approx(0.5)


def test_roc_auc(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    assert metrics["roc_auc"] == pytest.approx(0.75)


def test_average_precision(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    assert metrics["average_precision"] == pytest.approx(
        5 / 6
    )


def test_brier_score(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    assert metrics["brier_score"] == pytest.approx(0.185)


def test_confusion_matrix(model, evaluation_df):

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["true_negatives"] == 1

    assert metrics["false_positives"] == 1

    assert metrics["false_negatives"] == 1

    assert metrics["true_positives"] == 1


def test_confusion_matrix_total(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    total = (
        metrics["true_negatives"]
        + metrics["false_positives"]
        + metrics["false_negatives"]
        + metrics["true_positives"]
    )

    assert total == len(evaluation_df)


def test_metric_ranges(model, evaluation_df):

    metrics = evaluate_model(model, evaluation_df)

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score"
    ]

    for name in metric_names:

        assert np.isfinite(metrics[name])

        assert 0 <= metrics[name] <= 1


# =====================================================
# CLASSIFICATION THRESHOLD TESTS
# =====================================================

def test_low_threshold(model, evaluation_df):

    metrics = evaluate_model(
        model,
        evaluation_df,
        threshold=0.3
    )

    assert metrics["true_positives"] == 2

    assert metrics["false_negatives"] == 0

    assert metrics["false_positives"] == 1

    assert metrics["true_negatives"] == 1

    assert metrics["recall"] == pytest.approx(1.0)

    assert metrics["precision"] == pytest.approx(2 / 3)


def test_high_threshold(model, evaluation_df):

    metrics = evaluate_model(
        model,
        evaluation_df,
        threshold=0.8
    )

    assert metrics["true_positives"] == 1

    assert metrics["false_negatives"] == 1

    assert metrics["false_positives"] == 0

    assert metrics["true_negatives"] == 2

    assert metrics["precision"] == pytest.approx(1.0)

    assert metrics["recall"] == pytest.approx(0.5)


def test_threshold_boundary_zero(model, evaluation_df):

    metrics = evaluate_model(
        model,
        evaluation_df,
        threshold=0.0
    )

    assert metrics["true_positives"] == 2

    assert metrics["false_positives"] == 2

    assert metrics["false_negatives"] == 0

    assert metrics["true_negatives"] == 0


def test_threshold_boundary_one(model, evaluation_df):

    metrics = evaluate_model(
        model,
        evaluation_df,
        threshold=1.0
    )

    assert metrics["true_positives"] == 0

    assert metrics["false_positives"] == 0

    assert metrics["false_negatives"] == 2

    assert metrics["true_negatives"] == 2

    assert metrics["precision"] == 0

    assert metrics["recall"] == 0

    assert metrics["f1"] == 0


def test_probability_equal_to_threshold(model, evaluation_df):

    metrics = evaluate_model(
        model,
        evaluation_df,
        threshold=0.6
    )

    assert metrics["false_positives"] == 1

    assert metrics["true_positives"] == 1


def test_threshold_independent_metrics(model, evaluation_df):

    metrics_low = evaluate_model(
        model,
        evaluation_df,
        threshold=0.3
    )

    metrics_high = evaluate_model(
        model,
        evaluation_df,
        threshold=0.8
    )

    for name in [
        "roc_auc",
        "average_precision",
        "brier_score"
    ]:

        assert metrics_low[name] == pytest.approx(
            metrics_high[name]
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, np.inf, -np.inf]
)
def test_invalid_threshold(
    model,
    evaluation_df,
    threshold
):

    with pytest.raises(
        ValueError,
        match="threshold"
    ):

        evaluate_model(
            model,
            evaluation_df,
            threshold=threshold
        )


# =====================================================
# INPUT VALIDATION TESTS
# =====================================================

def test_non_dataframe(model):

    with pytest.raises(TypeError):

        evaluate_model(model, [1, 2, 3])


def test_empty_dataframe(model, evaluation_df):

    empty_df = evaluation_df.iloc[:0]

    with pytest.raises(ValueError, match="empty"):

        evaluate_model(model, empty_df)


def test_missing_feature(model, evaluation_df):

    invalid_df = evaluation_df.drop(
        columns=[FEATURE_COLUMNS[0]]
    )

    with pytest.raises(ValueError, match="columns"):

        evaluate_model(model, invalid_df)


def test_missing_target_column(model, evaluation_df):

    invalid_df = evaluation_df.drop(
        columns=[TARGET_COLUMN]
    )

    with pytest.raises(ValueError, match="columns"):

        evaluate_model(model, invalid_df)


def test_missing_target_value(model, evaluation_df):

    evaluation_df[TARGET_COLUMN] = (
        evaluation_df[TARGET_COLUMN].astype(float)
    )

    evaluation_df.loc[0, TARGET_COLUMN] = np.nan

    with pytest.raises(ValueError, match="missing"):

        evaluate_model(model, evaluation_df)


def test_non_binary_target(model, evaluation_df):

    evaluation_df.loc[0, TARGET_COLUMN] = 2

    with pytest.raises(ValueError, match="binary"):

        evaluate_model(model, evaluation_df)


@pytest.mark.parametrize("target_class", [0, 1])
def test_single_target_class(
    model,
    evaluation_df,
    target_class
):

    evaluation_df[TARGET_COLUMN] = target_class

    with pytest.raises(ValueError, match="both target classes"):

        evaluate_model(model, evaluation_df)


# =====================================================
# SPECIAL MODEL BEHAVIOR TESTS
# =====================================================

def test_perfect_model(model, evaluation_df):

    model.predict_proba.return_value = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0]
    ])

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["precision"] == 1.0

    assert metrics["recall"] == 1.0

    assert metrics["f1"] == 1.0

    assert metrics["roc_auc"] == 1.0

    assert metrics["average_precision"] == 1.0

    assert metrics["brier_score"] == 0.0


def test_completely_incorrect_model(model, evaluation_df):

    model.predict_proba.return_value = np.array([
        [0.0, 1.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 0.0]
    ])

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["accuracy"] == 0.0

    assert metrics["precision"] == 0.0

    assert metrics["recall"] == 0.0

    assert metrics["f1"] == 0.0

    assert metrics["roc_auc"] == 0.0

    assert metrics["brier_score"] == 1.0


def test_constant_probability_model(model, evaluation_df):

    model.predict_proba.return_value = np.array([
        [0.8, 0.2],
        [0.8, 0.2],
        [0.8, 0.2],
        [0.8, 0.2]
    ])

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["roc_auc"] == pytest.approx(0.5)

    assert metrics["average_precision"] == pytest.approx(0.5)

    assert metrics["recall"] == 0.0

    assert metrics["true_positives"] == 0

    assert metrics["false_negatives"] == 2


def test_reversed_class_order(model, evaluation_df):

    model.classes_ = np.array([1, 0])

    model.predict_proba.return_value = (
        model.predict_proba.return_value[:, ::-1]
    )

    metrics = evaluate_model(
        model, evaluation_df, threshold=0.5
    )

    assert metrics["roc_auc"] == pytest.approx(0.75)

    assert metrics["brier_score"] == pytest.approx(0.185)

    assert metrics["accuracy"] == pytest.approx(0.5)


# =====================================================
# DATA LEAKAGE AND SIDE EFFECT TESTS
# =====================================================

def test_evaluation_does_not_train_model(
    model,
    evaluation_df
):

    evaluate_model(model, evaluation_df)

    model.fit.assert_not_called()

    model.fit_transform.assert_not_called()


def test_only_feature_columns_used(model, evaluation_df):

    evaluation_df["vehicle_id"] = ["V1", "V2", "V3", "V4"]

    evaluation_df["date"] = pd.date_range(
        "2025-05-01",
        periods=4
    )

    evaluate_model(model, evaluation_df)

    model.predict_proba.assert_called_once()

    X_received = model.predict_proba.call_args.args[0]

    assert list(X_received.columns) == list(FEATURE_COLUMNS)

    assert TARGET_COLUMN not in X_received.columns

    assert "vehicle_id" not in X_received.columns

    assert "date" not in X_received.columns


def test_input_dataframe_not_modified(
    model,
    evaluation_df
):

    original_df = evaluation_df.copy(deep=True)

    evaluate_model(model, evaluation_df)

    pd.testing.assert_frame_equal(
        evaluation_df,
        original_df
    )


def test_evaluation_reproducibility(
    model,
    evaluation_df
):

    metrics_1 = evaluate_model(model, evaluation_df)

    metrics_2 = evaluate_model(model, evaluation_df)

    assert metrics_1 == metrics_2
