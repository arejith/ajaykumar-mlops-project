
from pathlib import Path
from unittest.mock import Mock

import mlflow
import numpy as np
import pandas as pd
import pytest

import src.experiment_tracking as tracking

from src.model_io import load_model
from src.train import train_model
from src.evaluate import evaluate_model
from src.config import TARGET_COLUMN
from src.feature_engineering import (
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def experiment(tmp_path, monkeypatch):

    previous_uri = mlflow.get_tracking_uri()

    monkeypatch.setattr(
        tracking,
        "TRACKING_URI",
        f"sqlite:///{tmp_path / 'mlflow.db'}"
    )

    monkeypatch.setattr(
        tracking,
        "EXPERIMENT_NAME",
        "test_experiment"
    )

    monkeypatch.setattr(
        tracking,
        "ARTIFACT_DIRECTORY",
        tmp_path / "artifacts"
    )

    tracking.initialize_experiment()

    yield mlflow.get_experiment_by_name(
        "test_experiment"
    )

    mlflow.set_tracking_uri(previous_uri)


@pytest.fixture
def dataset():

    rng = np.random.default_rng(42)

    data = {
        column: rng.uniform(1, 100, size=40)
        for column in NUMERICAL_FEATURES
    }

    categories = {
        "vehicle_type": "pickup",
        "make": "Toyota",
        "depot": "East",
        "fuel_type": "gasoline"
    }

    for column in CATEGORICAL_FEATURES:
        data[column] = [categories[column]] * 40

    data[TARGET_COLUMN] = [0, 1] * 20

    df = pd.DataFrame(data)

    train_df = df.iloc[:30].copy()
    validation_df = df.iloc[30:].copy()

    return train_df, validation_df


@pytest.fixture
def completed_run(experiment, dataset, monkeypatch):

    train_df, validation_df = dataset

    monkeypatch.setattr(
        tracking,
        "verify_data_integrity",
        lambda: True
    )

    monkeypatch.setattr(
        tracking,
        "get_data_hash",
        lambda: "test_dataset_hash.dir"
    )

    monkeypatch.setattr(
        tracking,
        "prepare_dataset",
        lambda: (train_df, validation_df, None)
    )

    tracking.run_experiment("test_baseline")

    client = mlflow.MlflowClient()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    assert len(runs) == 1

    return runs[0]


# ==========================================
# EXPERIMENT INITIALIZATION TESTS
# ==========================================

def test_initialize_experiment(experiment):

    assert experiment is not None

    assert experiment.name == "test_experiment"


def test_artifact_directory_created(experiment):

    assert Path(
        tracking.ARTIFACT_DIRECTORY
    ).is_dir()


def test_initialize_experiment_no_duplicates(experiment):

    tracking.initialize_experiment()

    existing = mlflow.get_experiment_by_name(
        "test_experiment"
    )

    assert (
        existing.experiment_id
        == experiment.experiment_id
    )


# ==========================================
# DATA INTEGRITY TESTS
# ==========================================

def test_dataset_integrity_failure(
    experiment,
    monkeypatch
):

    monkeypatch.setattr(
        tracking,
        "verify_data_integrity",
        lambda: False
    )

    with pytest.raises(
        RuntimeError,
        match="Dataset integrity verification failed"
    ):
        tracking.run_experiment("failed_run")


def test_integrity_failure_prevents_training(
    experiment,
    monkeypatch
):

    monkeypatch.setattr(
        tracking,
        "verify_data_integrity",
        lambda: False
    )

    train_mock = Mock()

    monkeypatch.setattr(
        tracking,
        "train_model",
        train_mock
    )

    with pytest.raises(RuntimeError):
        tracking.run_experiment("failed_run")

    train_mock.assert_not_called()


def test_failed_run_status(experiment, monkeypatch):

    monkeypatch.setattr(
        tracking,
        "verify_data_integrity",
        lambda: False
    )

    with pytest.raises(RuntimeError):
        tracking.run_experiment("failed_run")

    client = mlflow.MlflowClient()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    assert len(runs) == 1

    assert runs[0].info.status == "FAILED"


# ==========================================
# RUN TESTS
# ==========================================

def test_run_completed(completed_run):

    assert completed_run.info.status == "FINISHED"


def test_run_name(completed_run):

    assert (
        completed_run.data.tags["mlflow.runName"]
        == "test_baseline"
    )


def test_run_belongs_to_correct_experiment(
    experiment,
    completed_run
):

    assert (
        completed_run.info.experiment_id
        == experiment.experiment_id
    )


# ==========================================
# PARAMETER LOGGING TESTS
# ==========================================

def test_dataset_hash_logged(completed_run):

    assert (
        completed_run.data.params["data_hash"]
        == "test_dataset_hash.dir"
    )


def test_training_sample_count(completed_run):

    assert int(
        completed_run.data.params["training_samples"]
    ) == 30


def test_validation_sample_count(completed_run):

    assert int(
        completed_run.data.params["validation_samples"]
    ) == 10


def test_classifier_name_logged(completed_run):

    assert (
        completed_run.data.params["classifier"]
        == "LogisticRegression"
    )


def test_classifier_hyperparameters_logged(
    completed_run,
    dataset
):

    train_df, _ = dataset

    model = train_model(train_df)

    expected_params = (
        model.named_steps["classifier"].get_params()
    )

    for name, value in expected_params.items():

        assert name in completed_run.data.params

        assert (
            completed_run.data.params[name]
            == str(value)
        )


# ==========================================
# METRIC LOGGING TESTS
# ==========================================

def test_all_metrics_logged(
    completed_run,
    dataset
):

    train_df, validation_df = dataset

    model = train_model(train_df)

    expected_metrics = evaluate_model(
        model,
        validation_df
    )

    for name in expected_metrics:

        assert name in completed_run.data.metrics


def test_logged_metric_values(
    completed_run,
    dataset
):

    train_df, validation_df = dataset

    model = train_model(train_df)

    expected_metrics = evaluate_model(
        model,
        validation_df
    )

    for name, value in expected_metrics.items():

        assert (
            completed_run.data.metrics[name]
            == pytest.approx(value)
        )


def test_confusion_matrix_counts(
    completed_run,
    dataset
):

    _, validation_df = dataset

    metrics = completed_run.data.metrics

    total = (
        metrics["true_negatives"]
        + metrics["false_positives"]
        + metrics["false_negatives"]
        + metrics["true_positives"]
    )

    assert total == len(validation_df)


# ==========================================
# MODEL ARTIFACT TESTS
# ==========================================

def test_model_artifact_exists(completed_run):

    client = mlflow.MlflowClient()

    artifacts = client.list_artifacts(
        completed_run.info.run_id
    )

    artifact_names = [
        artifact.path for artifact in artifacts
    ]

    assert "model.joblib" in artifact_names


def test_model_artifact_download(completed_run):

    model_path = mlflow.artifacts.download_artifacts(
        run_id=completed_run.info.run_id,
        artifact_path="model.joblib"
    )

    assert Path(model_path).is_file()

    assert Path(model_path).stat().st_size > 0


def test_saved_model_can_be_loaded(completed_run):

    model_path = mlflow.artifacts.download_artifacts(
        run_id=completed_run.info.run_id,
        artifact_path="model.joblib"
    )

    model = load_model(model_path)

    assert "preprocessor" in model.named_steps

    assert "classifier" in model.named_steps


def test_saved_model_predictions(
    completed_run,
    dataset
):

    train_df, validation_df = dataset

    original_model = train_model(train_df)

    model_path = mlflow.artifacts.download_artifacts(
        run_id=completed_run.info.run_id,
        artifact_path="model.joblib"
    )

    loaded_model = load_model(model_path)

    X_validation = validation_df[
        list(FEATURE_COLUMNS)
    ]

    expected = original_model.predict_proba(
        X_validation
    )

    actual = loaded_model.predict_proba(
        X_validation
    )

    assert np.allclose(expected, actual)


# ==========================================
# CONFUSION MATRIX ARTIFACT TESTS
# ==========================================

def test_confusion_matrix_artifact_exists(
    completed_run
):

    client = mlflow.MlflowClient()

    artifacts = client.list_artifacts(
        completed_run.info.run_id
    )

    artifact_names = [
        artifact.path for artifact in artifacts
    ]

    assert "confusion_matrix.png" in artifact_names


def test_confusion_matrix_artifact_download(
    completed_run
):

    figure_path = mlflow.artifacts.download_artifacts(
        run_id=completed_run.info.run_id,
        artifact_path="confusion_matrix.png"
    )

    assert Path(figure_path).is_file()

    assert Path(figure_path).stat().st_size > 0


# ==========================================
# MULTIPLE RUN TESTS
# ==========================================

def test_multiple_runs_same_experiment(
    completed_run,
    experiment
):

    tracking.run_experiment("second_baseline")

    client = mlflow.MlflowClient()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    assert len(runs) == 2

    for run in runs:

        assert (
            run.info.experiment_id
            == experiment.experiment_id
        )

        assert run.info.status == "FINISHED"


def test_multiple_runs_unique_ids(
    completed_run,
    experiment
):

    tracking.run_experiment("second_baseline")

    client = mlflow.MlflowClient()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    run_ids = {
        run.info.run_id for run in runs
    }

    assert len(run_ids) == 2


def test_multiple_runs_separate_artifacts(
    completed_run,
    experiment
):

    tracking.run_experiment("second_baseline")

    client = mlflow.MlflowClient()

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    artifact_uris = {
        run.info.artifact_uri for run in runs
    }

    assert len(artifact_uris) == 2

# ==========================================
# PRODUCTION EXPERIMENT TESTS
# ==========================================

@pytest.fixture
def production_run(experiment, dataset, monkeypatch):

    train_df, validation_df = dataset

    # Historical functions must not be called
    historical_functions = {}

    for function_name in [
        "verify_data_integrity",
        "get_data_hash",
        "prepare_dataset"
    ]:

        function_mock = Mock(
            side_effect=AssertionError(
                f"{function_name} should not be called"
            )
        )

        monkeypatch.setattr(
            tracking,
            function_name,
            function_mock
        )

        historical_functions[function_name] = function_mock

    # Track calls while preserving real functionality
    train_mock = Mock(wraps=tracking.train_model)

    evaluate_mock = Mock(wraps=tracking.evaluate_model)

    monkeypatch.setattr(
        tracking,
        "train_model",
        train_mock
    )

    monkeypatch.setattr(
        tracking,
        "evaluate_model",
        evaluate_mock
    )

    run_id = tracking.run_experiment(
        run_name="production_candidate",
        train_df=train_df,
        validation_df=validation_df,
        data_hash="production_hash.dir"
    )

    client = mlflow.MlflowClient()

    return {
        "run": client.get_run(run_id),
        "run_id": run_id,
        "train_df": train_df,
        "validation_df": validation_df,
        "train_mock": train_mock,
        "evaluate_mock": evaluate_mock,
        "historical_functions": historical_functions
    }


def test_production_run_completed(production_run):

    assert (
        production_run["run"].info.status
        == "FINISHED"
    )


def test_production_run_id_returned(production_run):

    assert isinstance(
        production_run["run_id"],
        str
    )

    assert (
        production_run["run_id"]
        == production_run["run"].info.run_id
    )


def test_production_hash_logged(production_run):

    assert (
        production_run["run"].data.params["data_hash"]
        == "production_hash.dir"
    )


def test_production_training_dataset_used(production_run):

    train_mock = production_run["train_mock"]

    train_mock.assert_called_once()

    actual_train_df = train_mock.call_args.kwargs[
        "train_df"
    ]

    assert actual_train_df is production_run["train_df"]


def test_production_validation_dataset_used(production_run):

    evaluate_mock = production_run["evaluate_mock"]

    evaluate_mock.assert_called_once()

    actual_validation_df = (
        evaluate_mock.call_args.args[1]
    )

    assert (
        actual_validation_df
        is production_run["validation_df"]
    )


def test_production_skips_historical_functions(production_run):

    for function_mock in production_run[
        "historical_functions"
    ].values():

        function_mock.assert_not_called()


def test_production_sample_counts(production_run):

    params = production_run["run"].data.params

    assert int(params["training_samples"]) == len(
        production_run["train_df"]
    )

    assert int(params["validation_samples"]) == len(
        production_run["validation_df"]
    )


def test_production_model_artifact(production_run):

    model_path = mlflow.artifacts.download_artifacts(
        run_id=production_run["run_id"],
        artifact_path="model.joblib"
    )

    assert Path(model_path).is_file()

    model = load_model(model_path)

    X = production_run["validation_df"][
        list(FEATURE_COLUMNS)
    ]

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)

    assert np.isfinite(probabilities).all()


def test_production_missing_training_dataset(
    experiment,
    dataset,
    monkeypatch
):

    _, validation_df = dataset

    train_mock = Mock()

    monkeypatch.setattr(
        tracking,
        "train_model",
        train_mock
    )

    with pytest.raises(
        ValueError,
        match="Both training and validation datasets"
    ):

        tracking.run_experiment(
            run_name="invalid_production_run",
            validation_df=validation_df,
            data_hash="production_hash.dir"
        )

    train_mock.assert_not_called()


def test_production_missing_validation_dataset(
    experiment,
    dataset,
    monkeypatch
):

    train_df, _ = dataset

    train_mock = Mock()

    monkeypatch.setattr(
        tracking,
        "train_model",
        train_mock
    )

    with pytest.raises(
        ValueError,
        match="Both training and validation datasets"
    ):

        tracking.run_experiment(
            run_name="invalid_production_run",
            train_df=train_df,
            data_hash="production_hash.dir"
        )

    train_mock.assert_not_called()


@pytest.mark.parametrize("data_hash", [None, "", "   "])
def test_production_missing_dataset_hash(
    experiment,
    dataset,
    monkeypatch,
    data_hash
):

    train_df, validation_df = dataset

    train_mock = Mock()

    monkeypatch.setattr(
        tracking,
        "train_model",
        train_mock
    )

    with pytest.raises(
        ValueError,
        match="Dataset version hash is required"
    ):

        tracking.run_experiment(
            run_name="invalid_production_run",
            train_df=train_df,
            validation_df=validation_df,
            data_hash=data_hash
        )

    train_mock.assert_not_called()