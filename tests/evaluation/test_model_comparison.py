
from unittest.mock import Mock, MagicMock, call

import numpy as np
import pandas as pd
import pytest

import src.evaluation.model_comparison as comparison

from src.core.config import TARGET_COLUMN, MIN_AUC_GAIN
from src.data_preparation.feature_engineering import FEATURE_COLUMNS


# ==========================================
# FIXTURE
# ==========================================

@pytest.fixture
def setup_comparison(monkeypatch):

    # Prepare validation dataset

    data = {
        column: [1, 2, 3, 4]
        for column in FEATURE_COLUMNS
    }

    data[TARGET_COLUMN] = [0, 1, 0, 1]
    data["vehicle_id"] = ["A", "A", "B", "B"]

    validation_df = pd.DataFrame(data)

    # Mock dataset integrity and preparation

    monkeypatch.setattr(
        comparison,
        "verify_data_integrity",
        Mock(return_value=True)
    )

    monkeypatch.setattr(
        comparison,
        "get_data_hash",
        Mock(return_value="test_hash.dir")
    )

    monkeypatch.setattr(
        comparison,
        "prepare_dataset",
        Mock(return_value=(None, validation_df, None))
    )

    # Mock MLflow training runs

    champion_run = Mock()
    champion_run.data.params = {
        "data_hash": "test_hash.dir"
    }

    challenger_run = Mock()
    challenger_run.data.params = {
        "data_hash": "test_hash.dir"
    }

    monkeypatch.setattr(
        comparison.mlflow,
        "get_run",
        Mock(side_effect=[champion_run, challenger_run])
    )

    # Mock artifact retrieval

    monkeypatch.setattr(
        comparison.mlflow.artifacts,
        "download_artifacts",
        Mock(side_effect=[
            "champion.joblib",
            "challenger.joblib"
        ])
    )

    # Mock loaded models

    champion = Mock()
    challenger = Mock()

    champion_p = np.array([0.4, 0.6, 0.4, 0.6])
    challenger_p = np.array([0.2, 0.8, 0.2, 0.8])

    champion.predict_proba.return_value = np.column_stack(
        [1 - champion_p, champion_p]
    )

    challenger.predict_proba.return_value = np.column_stack(
        [1 - challenger_p, challenger_p]
    )

    monkeypatch.setattr(
        comparison,
        "load_model",
        Mock(side_effect=[champion, challenger])
    )

    # Mock individual evaluation results

    monkeypatch.setattr(
        comparison,
        "evaluate_model",
        Mock(side_effect=[
            {
                "roc_auc": 0.60,
                "brier_score": 0.16
            },
            {
                "roc_auc": 0.70,
                "brier_score": 0.04
            }
        ])
    )

    # Mock MLflow comparison logging

    monkeypatch.setattr(
        comparison.mlflow,
        "start_run",
        MagicMock()
    )

    monkeypatch.setattr(
        comparison.mlflow,
        "log_params",
        Mock()
    )

    monkeypatch.setattr(
        comparison.mlflow,
        "log_metrics",
        Mock()
    )

    monkeypatch.setattr(
        comparison.mlflow,
        "log_param",
        Mock()
    )

    return {
        "champion_run": champion_run,
        "challenger_run": challenger_run,
        "champion": champion,
        "challenger": challenger,
        "validation_df": validation_df
    }


# ==========================================
# DATASET INTEGRITY TESTS
# ==========================================

def test_dataset_integrity_failure(setup_comparison):

    comparison.verify_data_integrity.return_value = False

    with pytest.raises(
        RuntimeError,
        match="Dataset integrity verification failed"
    ):
        comparison.compare_models("champion", "challenger")

    comparison.load_model.assert_not_called()


def test_champion_dataset_hash_mismatch(setup_comparison):

    setup_comparison["champion_run"].data.params[
        "data_hash"
    ] = "incorrect_hash.dir"

    with pytest.raises(
        RuntimeError,
        match="Dataset version mismatch"
    ):
        comparison.compare_models("champion", "challenger")

    comparison.load_model.assert_not_called()


def test_challenger_dataset_hash_mismatch(setup_comparison):

    setup_comparison["challenger_run"].data.params[
        "data_hash"
    ] = "incorrect_hash.dir"

    with pytest.raises(
        RuntimeError,
        match="Dataset version mismatch"
    ):
        comparison.compare_models("champion", "challenger")

    comparison.load_model.assert_not_called()


# ==========================================
# MODEL RETRIEVAL TESTS
# ==========================================

def test_model_artifacts_retrieved(setup_comparison):

    comparison.compare_models("champion", "challenger")

    comparison.mlflow.artifacts.download_artifacts.assert_has_calls([
        call(
            run_id="champion",
            artifact_path="model.joblib"
        ),
        call(
            run_id="challenger",
            artifact_path="model.joblib"
        )
    ])


def test_both_models_loaded(setup_comparison):

    comparison.compare_models("champion", "challenger")

    comparison.load_model.assert_has_calls([
        call("champion.joblib"),
        call("challenger.joblib")
    ])


# ==========================================
# VALIDATION DATA TESTS
# ==========================================

def test_same_validation_dataset(setup_comparison):

    comparison.compare_models("champion", "challenger")

    expected = setup_comparison["validation_df"]

    calls = comparison.evaluate_model.call_args_list

    assert len(calls) == 2

    pd.testing.assert_frame_equal(
        calls[0].args[1],
        expected
    )

    pd.testing.assert_frame_equal(
        calls[1].args[1],
        expected
    )


def test_same_prediction_features(setup_comparison):

    comparison.compare_models("champion", "challenger")

    champion = setup_comparison["champion"]
    challenger = setup_comparison["challenger"]

    champion_X = champion.predict_proba.call_args.args[0]
    challenger_X = challenger.predict_proba.call_args.args[0]

    pd.testing.assert_frame_equal(
        champion_X,
        challenger_X
    )

    assert list(champion_X.columns) == list(FEATURE_COLUMNS)


# ==========================================
# PROMOTION DECISION TESTS
# ==========================================

def test_challenger_promoted(setup_comparison):

    comparison.compare_models("champion", "challenger")

    comparison.mlflow.log_param.assert_any_call(
        "promotion_decision",
        "PROMOTE"
    )


def test_champion_retained(setup_comparison):

    comparison.evaluate_model.side_effect = [
        {
            "roc_auc": 0.60,
            "brier_score": 0.16
        },
        {
            "roc_auc": 0.605,
            "brier_score": 0.04
        }
    ]

    comparison.compare_models("champion", "challenger")

    comparison.mlflow.log_param.assert_any_call(
        "promotion_decision",
        "KEEP CHAMPION"
    )


# ==========================================
# MLFLOW LOGGING TESTS
# ==========================================

def test_comparison_parameters_logged(setup_comparison):

    comparison.compare_models("champion", "challenger")

    comparison.mlflow.log_params.assert_called_once_with({
    "champion_run_id": "champion",
    "challenger_run_id": "challenger",
    "data_hash": "test_hash.dir",
    "champion_data_hash": "test_hash.dir",
    "challenger_data_hash": "test_hash.dir",
    "comparison_type": "historical",
    "validation_samples": 4,
    "min_auc_gain": 0.02
    })


def test_comparison_metrics_logged(setup_comparison):

    comparison.compare_models("champion", "challenger")

    metrics = comparison.mlflow.log_metrics.call_args.args[0]

    assert metrics["champion_auc"] == pytest.approx(0.60)

    assert metrics["challenger_auc"] == pytest.approx(0.70)

    assert metrics["auc_gain"] == pytest.approx(0.10)

    assert metrics["champion_brier"] == pytest.approx(0.16)

    assert metrics["challenger_brier"] == pytest.approx(0.04)


def test_paired_brier_results_logged(setup_comparison):

    comparison.compare_models("champion", "challenger")

    metrics = comparison.mlflow.log_metrics.call_args.args[0]

    assert metrics["paired_brier_diff"] == pytest.approx(-0.12)

    assert metrics["brier_lower_ci"] == pytest.approx(-0.12)

    assert metrics["brier_upper_ci"] == pytest.approx(-0.12)


def test_comparison_run_name(setup_comparison):

    comparison.compare_models("champion", "challenger")

    comparison.mlflow.start_run.assert_called_once_with(
        run_name="champion_challenger_comparison"
    )

# ==========================================
# PRODUCTION COMPARISON TESTS
# ==========================================

def test_production_different_dataset_hashes(setup_comparison):

    setup_comparison["challenger_run"].data.params[
        "data_hash"
    ] = "production_hash.dir"

    promote = comparison.compare_models(
        champion_run_id="champion",
        challenger_run_id="challenger",
        validation_df=setup_comparison["validation_df"],
        data_hash="production_hash.dir"
    )

    assert promote is True


def test_production_challenger_hash_mismatch(setup_comparison):

    with pytest.raises(
        RuntimeError,
        match="Challenger dataset version mismatch"
    ):

        comparison.compare_models(
            champion_run_id="champion",
            challenger_run_id="challenger",
            validation_df=setup_comparison["validation_df"],
            data_hash="incorrect_hash.dir"
        )

    comparison.load_model.assert_not_called()


@pytest.mark.parametrize("data_hash", [None, "", "   "])
def test_production_missing_hash(
    setup_comparison,
    data_hash
):

    with pytest.raises(
        ValueError,
        match="Dataset version hash is required"
    ):

        comparison.compare_models(
            champion_run_id="champion",
            challenger_run_id="challenger",
            validation_df=setup_comparison["validation_df"],
            data_hash=data_hash
        )

    comparison.load_model.assert_not_called()


def test_production_empty_validation_dataset(setup_comparison):

    with pytest.raises(
        ValueError,
        match="Validation dataset is empty"
    ):

        comparison.compare_models(
            champion_run_id="champion",
            challenger_run_id="challenger",
            validation_df=pd.DataFrame(),
            data_hash="test_hash.dir"
        )

    comparison.load_model.assert_not_called()


def test_production_same_evaluation_dataset(setup_comparison):

    validation_df = setup_comparison["validation_df"].copy()

    comparison.compare_models(
        champion_run_id="champion",
        challenger_run_id="challenger",
        validation_df=validation_df,
        data_hash="test_hash.dir"
    )

    calls = comparison.evaluate_model.call_args_list

    assert len(calls) == 2

    assert calls[0].args[0] is setup_comparison["champion"]

    assert calls[1].args[0] is setup_comparison["challenger"]

    assert calls[0].args[1] is validation_df

    assert calls[1].args[1] is validation_df


def test_production_skips_historical_preparation(setup_comparison):

    comparison.compare_models(
        champion_run_id="champion",
        challenger_run_id="challenger",
        validation_df=setup_comparison["validation_df"],
        data_hash="test_hash.dir"
    )

    comparison.prepare_dataset.assert_not_called()

    comparison.verify_data_integrity.assert_not_called()

    comparison.get_data_hash.assert_not_called()


def test_production_parameters_logged(setup_comparison):

    setup_comparison["challenger_run"].data.params[
        "data_hash"
    ] = "production_hash.dir"

    comparison.compare_models(
        champion_run_id="champion",
        challenger_run_id="challenger",
        validation_df=setup_comparison["validation_df"],
        data_hash="production_hash.dir"
    )

    comparison.mlflow.log_params.assert_called_once_with({
        "champion_run_id": "champion",
        "challenger_run_id": "challenger",
        "data_hash": "production_hash.dir",
        "champion_data_hash": "test_hash.dir",
        "challenger_data_hash": "production_hash.dir",
        "comparison_type": "production",
        "validation_samples": 4,
        "min_auc_gain": MIN_AUC_GAIN
    })


def test_production_champion_retained(setup_comparison):

    setup_comparison["challenger_run"].data.params[
        "data_hash"
    ] = "production_hash.dir"

    comparison.evaluate_model.side_effect = [
        {
            "roc_auc": 0.60,
            "brier_score": 0.16
        },
        {
            "roc_auc": 0.58,
            "brier_score": 0.18
        }
    ]

    promote = comparison.compare_models(
        champion_run_id="champion",
        challenger_run_id="challenger",
        validation_df=setup_comparison["validation_df"],
        data_hash="production_hash.dir"
    )

    assert promote is False

    comparison.mlflow.log_param.assert_any_call(
        "promotion_decision",
        "KEEP CHAMPION"
    )