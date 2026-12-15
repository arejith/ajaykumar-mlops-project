from unittest.mock import Mock
from types import SimpleNamespace

import pandas as pd
import pytest

import src.training.retrain as retrain

from src.core.config import TARGET_COLUMN, N_ESTIMATORS, MAX_DEPTH
from src.data_preparation.feature_engineering import FEATURE_COLUMNS


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def datasets():

    train_df = pd.DataFrame({
        column: [1, 2, 3, 4]
        for column in FEATURE_COLUMNS
    })

    train_df["date"] = pd.date_range(
        "2025-01-01", periods=4
    )

    train_df["vehicle_id"] = ["A", "A", "B", "B"]

    train_df[TARGET_COLUMN] = [0, 1, 0, 1]

    evaluation_df = train_df.copy()

    evaluation_df["date"] = pd.date_range(
        "2025-03-01", periods=4
    )

    return train_df, evaluation_df


@pytest.fixture
def mocked_retraining(monkeypatch):

    mocks = {
        "get_champion": Mock(
            return_value=SimpleNamespace(
                version="3",
                run_id="champion_run"
            )
        ),

        "run_experiment": Mock(
            return_value="candidate_run"
        ),

        "compare_models": Mock(
            return_value=True
        ),

        "register_model": Mock(
            return_value="4"
        ),

        "set_champion": Mock(),

        "export_champion": Mock()
    }

    for name, mock in mocks.items():

        monkeypatch.setattr(
            retrain,
            name,
            mock
        )

    deploy = Mock(
    return_value={
            "status": "SKIPPED",
            "reason": "Automatic deployment disabled"
        }
    )

    monkeypatch.setattr(
        retrain,
        "deploy_champion",
        deploy
    )

    return mocks


# ==========================================
# PROMOTION TESTS
# ==========================================

def test_candidate_promoted(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    result = retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["promoted"] is True

    assert result["decision"] == "PROMOTE"

    assert result["champion_version"] == "4"

    assert result["previous_champion_version"] == "3"

    mocked_retraining[
        "register_model"
    ].assert_called_once_with("candidate_run")

    mocked_retraining[
        "set_champion"
    ].assert_called_once_with("4")

    mocked_retraining[
        "export_champion"
    ].assert_called_once()


def test_champion_retained(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "compare_models"
    ].return_value = False

    result = retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["promoted"] is False

    assert result["decision"] == "KEEP CHAMPION"

    assert result["champion_version"] == "3"

    mocked_retraining[
        "register_model"
    ].assert_not_called()

    mocked_retraining[
        "set_champion"
    ].assert_not_called()

    mocked_retraining[
        "export_champion"
    ].assert_called_once()


# ==========================================
# EXPERIMENT TRACKING TESTS
# ==========================================

def test_run_experiment_called(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    experiment_mock = mocked_retraining[
        "run_experiment"
    ]

    experiment_mock.assert_called_once()

    arguments = experiment_mock.call_args.kwargs

    assert arguments["run_name"] == "production_retraining"

    assert arguments["train_df"] is train_df

    assert arguments["validation_df"] is evaluation_df

    assert arguments["data_hash"] == "production_hash.dir"


def test_candidate_classifier_configuration(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    classifier = mocked_retraining[
        "run_experiment"
    ].call_args.kwargs["classifier"]

    assert classifier.__class__.__name__ == "RandomForestClassifier"

    assert classifier.n_estimators == N_ESTIMATORS

    assert classifier.max_depth == MAX_DEPTH


# ==========================================
# MODEL COMPARISON TESTS
# ==========================================

def test_compare_models_called(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    comparison_mock = mocked_retraining[
        "compare_models"
    ]

    comparison_mock.assert_called_once()

    arguments = comparison_mock.call_args.kwargs

    assert arguments["champion_run_id"] == "champion_run"

    assert arguments["challenger_run_id"] == "candidate_run"

    assert arguments["validation_df"] is evaluation_df

    assert arguments["data_hash"] == "production_hash.dir"


def test_same_evaluation_dataset(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    experiment_validation = mocked_retraining[
        "run_experiment"
    ].call_args.kwargs["validation_df"]

    comparison_validation = mocked_retraining[
        "compare_models"
    ].call_args.kwargs["validation_df"]

    assert experiment_validation is comparison_validation

    assert comparison_validation is evaluation_df


# ==========================================
# DATASET VALIDATION TESTS
# ==========================================

def test_empty_training_dataset(
    datasets,
    mocked_retraining
):

    _, evaluation_df = datasets

    with pytest.raises(
        ValueError,
        match="Empty retraining dataset"
    ):

        retrain.retrain_candidate(
            pd.DataFrame(),
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


def test_empty_evaluation_dataset(
    datasets,
    mocked_retraining
):

    train_df, _ = datasets

    with pytest.raises(
        ValueError,
        match="Empty retraining dataset"
    ):

        retrain.retrain_candidate(
            train_df,
            pd.DataFrame(),
            "production_hash.dir"
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


@pytest.mark.parametrize("data_hash", [None, "", "   ", 123])
def test_invalid_dataset_hash(
    datasets,
    mocked_retraining,
    data_hash
):

    train_df, evaluation_df = datasets

    with pytest.raises(
        ValueError,
        match="Dataset version hash is required"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            data_hash
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


def test_temporal_leakage(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    evaluation_df["date"] = train_df["date"]

    with pytest.raises(
        ValueError,
        match="Temporal leakage"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


def test_prediction_window_overlap(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    evaluation_df["date"] = pd.date_range(
        "2025-01-10", periods=4
    )

    with pytest.raises(
        ValueError,
        match="Temporal leakage"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


@pytest.mark.parametrize("dataset_index", [0, 1])
def test_missing_observation_dates(
    datasets,
    mocked_retraining,
    dataset_index
):

    train_df, evaluation_df = datasets

    datasets[dataset_index].loc[0, "date"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Missing observation dates"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


# ==========================================
# FAILURE HANDLING TESTS
# ==========================================

def test_missing_champion(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "get_champion"
    ].return_value = None

    with pytest.raises(
        RuntimeError,
        match="No registered champion"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "run_experiment"
    ].assert_not_called()


def test_experiment_failure(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "run_experiment"
    ].side_effect = RuntimeError("Training failed")

    with pytest.raises(
        RuntimeError,
        match="Training failed"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "compare_models"
    ].assert_not_called()

    mocked_retraining[
        "register_model"
    ].assert_not_called()

    mocked_retraining[
        "set_champion"
    ].assert_not_called()

    mocked_retraining[
        "export_champion"
    ].assert_not_called()


def test_comparison_failure(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "compare_models"
    ].side_effect = RuntimeError("Comparison failed")

    with pytest.raises(
        RuntimeError,
        match="Comparison failed"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "register_model"
    ].assert_not_called()

    mocked_retraining[
        "set_champion"
    ].assert_not_called()

    mocked_retraining[
        "export_champion"
    ].assert_not_called()


def test_registration_failure(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "register_model"
    ].side_effect = RuntimeError("Registration failed")

    with pytest.raises(
        RuntimeError,
        match="Registration failed"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "set_champion"
    ].assert_not_called()

    mocked_retraining[
        "export_champion"
    ].assert_not_called()


def test_champion_update_failure(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "set_champion"
    ].side_effect = RuntimeError("Alias update failed")

    with pytest.raises(
        RuntimeError,
        match="Alias update failed"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )

    mocked_retraining[
        "export_champion"
    ].assert_not_called()


def test_export_failure(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "export_champion"
    ].side_effect = RuntimeError("Export failed")

    with pytest.raises(
        RuntimeError,
        match="Export failed"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df,
            "production_hash.dir"
        )


# ==========================================
# RETURN VALUE TESTS
# ==========================================

def test_retraining_result(datasets, mocked_retraining):

    train_df, evaluation_df = datasets

    result = retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result == {
        "candidate_run_id": "candidate_run",
        "previous_champion_version": "3",
        "champion_version": "4",
        "data_hash": "production_hash.dir",
        "promoted": True,
        "decision": "PROMOTE",
        "deployment": {
            "status": "SKIPPED",
            "reason": "Automatic deployment disabled"
        }
    }


# ==========================================
# EXECUTION ORDER TEST
# ==========================================

def test_retraining_execution_order(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    execution_order = []

    return_values = {
        "get_champion": SimpleNamespace(
            version="3",
            run_id="champion_run"
        ),
        "run_experiment": "candidate_run",
        "compare_models": True,
        "register_model": "4",
        "set_champion": None,
        "export_champion": None
    }

    def record_execution(name):

        def execute(*args, **kwargs):

            execution_order.append(name)

            return return_values[name]

        return execute

    for name, mock in mocked_retraining.items():

        mock.side_effect = record_execution(name)

    retrain.retrain_candidate(
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert execution_order == [
        "get_champion",
        "run_experiment",
        "compare_models",
        "register_model",
        "set_champion",
        "export_champion"
    ]