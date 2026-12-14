from unittest.mock import Mock, MagicMock
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.retrain as retrain

from src.feature_engineering import FEATURE_COLUMNS
from src.config import TARGET_COLUMN


# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture
def datasets():

    train_df = pd.DataFrame({
        col: [1, 2, 3, 4]
        for col in FEATURE_COLUMNS
    })

    train_df["date"] = pd.date_range(
        "2025-01-01", periods=4
    )

    train_df["vehicle_id"] = ["V1", "V2", "V1", "V2"]
    train_df[TARGET_COLUMN] = [0, 1, 0, 1]

    evaluation_df = train_df.copy()

    evaluation_df["date"] = pd.date_range(
        "2025-03-01", periods=4
    )

    return train_df, evaluation_df


@pytest.fixture
def mocked_retraining(monkeypatch):

    champion = Mock()
    candidate = Mock()

    champion.classes_ = np.array([0, 1])
    candidate.classes_ = np.array([0, 1])

    champion.predict_proba.return_value = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
        [0.6, 0.4],
        [0.3, 0.7]
    ])

    candidate.predict_proba.return_value = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.1, 0.9]
    ])

    candidate.named_steps = {
        "classifier": Mock()
    }

    candidate.named_steps[
        "classifier"
    ].get_params.return_value = {
        "n_estimators": 100
    }

    mocks = {
        "get_champion": Mock(
            return_value=SimpleNamespace(
                version="3",
                run_id="champion_run"
            )
        ),
        "train_model": Mock(
            return_value=candidate
        ),
        "evaluate_model": Mock(
            side_effect=[
                {"roc_auc": 0.70},
                {"roc_auc": 0.75}
            ]
        ),
        "paired_diff": Mock(
            return_value=(-0.03, -0.05, -0.01)
        ),
        "should_promote": Mock(
            return_value=True
        ),
        "save_model": Mock(),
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

    mlflow_mock = MagicMock()

    mlflow_mock.sklearn.load_model.return_value = (
        champion
    )

    mlflow_mock.start_run.return_value\
        .__enter__.return_value.info.run_id = (
            "candidate_run"
        )

    monkeypatch.setattr(
        retrain,
        "mlflow",
        mlflow_mock
    )

    mocks["mlflow"] = mlflow_mock
    mocks["champion"] = champion
    mocks["candidate"] = candidate

    return mocks


# ==================================================
# PROMOTION TESTS
# ==================================================

def test_candidate_promoted(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets
    mocks = mocked_retraining

    result = retrain.retrain_candidate(
        train_df,
        evaluation_df
    )

    assert result["promoted"] is True
    assert result["decision"] == "PROMOTE"
    assert result["champion_version"] == "4"
    assert result["previous_champion_version"] == "3"

    mocks["register_model"].assert_called_once_with(
        "candidate_run"
    )

    mocks["set_champion"].assert_called_once_with("4")
    mocks["export_champion"].assert_called_once()


def test_champion_retained(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets
    mocks = mocked_retraining

    mocks["should_promote"].return_value = False

    result = retrain.retrain_candidate(
        train_df,
        evaluation_df
    )

    assert result["promoted"] is False
    assert result["decision"] == "KEEP CHAMPION"
    assert result["champion_version"] == "3"

    mocks["register_model"].assert_not_called()
    mocks["set_champion"].assert_not_called()

    mocks["export_champion"].assert_called_once()


def test_auc_gain(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    result = retrain.retrain_candidate(
        train_df,
        evaluation_df
    )

    assert result["champion_auc"] == pytest.approx(0.70)
    assert result["candidate_auc"] == pytest.approx(0.75)
    assert result["auc_gain"] == pytest.approx(0.05)


def test_promotion_rule_called(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    retrain.retrain_candidate(
        train_df,
        evaluation_df
    )

    mocked_retraining[
        "should_promote"
    ].assert_called_once_with(
        champion_auc=0.70,
        challenger_auc=0.75
    )


# ==================================================
# DATA VALIDATION TESTS
# ==================================================

def test_empty_training_data(
    datasets,
    mocked_retraining
):

    _, evaluation_df = datasets

    with pytest.raises(ValueError):

        retrain.retrain_candidate(
            pd.DataFrame(),
            evaluation_df
        )

    mocked_retraining[
        "train_model"
    ].assert_not_called()


def test_empty_evaluation_data(
    datasets,
    mocked_retraining
):

    train_df, _ = datasets

    with pytest.raises(ValueError):

        retrain.retrain_candidate(
            train_df,
            pd.DataFrame()
        )


def test_temporal_leakage(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    evaluation_df["date"] = train_df["date"]

    with pytest.raises(
        ValueError,
        match="Temporal leakage"
    ):

        retrain.retrain_candidate(
            train_df,
            evaluation_df
        )

    mocked_retraining[
        "train_model"
    ].assert_not_called()


def test_missing_dates(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    train_df.loc[0, "date"] = pd.NaT

    with pytest.raises(ValueError):

        retrain.retrain_candidate(
            train_df,
            evaluation_df
        )


# ==================================================
# FAILURE HANDLING TESTS
# ==================================================

def test_missing_champion(
    datasets,
    mocked_retraining
):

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
            evaluation_df
        )

    mocked_retraining[
        "train_model"
    ].assert_not_called()


def test_training_failure(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "train_model"
    ].side_effect = RuntimeError(
        "Training failed"
    )

    with pytest.raises(RuntimeError):

        retrain.retrain_candidate(
            train_df,
            evaluation_df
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


def test_evaluation_failure(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "evaluate_model"
    ].side_effect = RuntimeError(
        "Evaluation failed"
    )

    with pytest.raises(RuntimeError):

        retrain.retrain_candidate(
            train_df,
            evaluation_df
        )

    mocked_retraining[
        "set_champion"
    ].assert_not_called()


def test_registration_failure(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "register_model"
    ].side_effect = RuntimeError(
        "Registration failed"
    )

    with pytest.raises(RuntimeError):

        retrain.retrain_candidate(
            train_df,
            evaluation_df
        )

    mocked_retraining[
        "set_champion"
    ].assert_not_called()

    mocked_retraining[
        "export_champion"
    ].assert_not_called()


# ==================================================
# MLFLOW AND COMPARISON TESTS
# ==================================================

def test_same_evaluation_dataset(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets
    mocks = mocked_retraining

    retrain.retrain_candidate(
        train_df,
        evaluation_df
    )

    calls = mocks["evaluate_model"].call_args_list

    assert len(calls) == 2

    assert calls[0].args[0] is mocks["champion"]
    assert calls[1].args[0] is mocks["candidate"]

    assert calls[0].args[1] is evaluation_df
    assert calls[1].args[1] is evaluation_df


def test_candidate_artifact_logged(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    retrain.retrain_candidate(
        train_df,
        evaluation_df
    )

    mocked_retraining[
        "save_model"
    ].assert_called_once()

    mocked_retraining[
        "mlflow"
    ].log_artifact.assert_called_once()


def test_mlflow_failure(
    datasets,
    mocked_retraining
):

    train_df, evaluation_df = datasets

    mocked_retraining[
        "mlflow"
    ].log_metrics.side_effect = RuntimeError(
        "MLflow logging failed"
    )

    with pytest.raises(RuntimeError):

        retrain.retrain_candidate(
            train_df,
            evaluation_df
        )

    mocked_retraining[
        "register_model"
    ].assert_not_called()

    mocked_retraining[
        "set_champion"
    ].assert_not_called()