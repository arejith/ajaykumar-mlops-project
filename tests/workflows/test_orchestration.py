from unittest.mock import Mock
from types import SimpleNamespace

import pytest

import src.workflows.orchestration as orchestration


# ============================================================
# FIXTURE
# ============================================================

@pytest.fixture
def mocked_pipeline(monkeypatch):

    mocks = {
        "initialize_experiment": Mock(),

        "get_champion": Mock(return_value=None),

        "run_experiment": Mock(
            side_effect=["baseline_run", "challenger_run"]
        ),

        "compare_models": Mock(return_value=True),

        "register_model": Mock(
            side_effect=["1", "2"]
        ),

        "set_champion": Mock(),

        "export_champion": Mock(),

        "final_evaluation": Mock(),

        "deploy_champion": Mock(
            return_value={
                "status": "SKIPPED",
                "reason": "Automatic deployment disabled"
            }
        )
    }

    for name, mock in mocks.items():

        monkeypatch.setattr(
            orchestration,
            name,
            mock
        )

    return mocks


# ============================================================
# INITIAL TRAINING
# ============================================================

def test_initial_pipeline_no_champion(mocked_pipeline):

    mocks = mocked_pipeline

    version = orchestration.initial_training_pipeline()

    assert version == "2"

    mocks["initialize_experiment"].assert_called_once()

    mocks["get_champion"].assert_called_once()

    assert mocks["run_experiment"].call_count == 2

    mocks["compare_models"].assert_called_once_with(
        champion_run_id="baseline_run",
        challenger_run_id="challenger_run"
    )

    mocks["set_champion"].assert_called_once_with("2")

    mocks["export_champion"].assert_called_once()

    mocks["final_evaluation"].assert_called_once_with(
        model_run_id="challenger_run"
    )

    mocks["deploy_champion"].assert_called_once()


def test_initial_challenger_rejected(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["compare_models"].return_value = False

    version = orchestration.initial_training_pipeline()

    assert version == "1"

    assert mocks["register_model"].call_count == 1

    mocks["set_champion"].assert_called_once_with("1")

    mocks["final_evaluation"].assert_called_once_with(
        model_run_id="baseline_run"
    )

    mocks["export_champion"].assert_called_once()

    # First registered champion must be deployed,
    # even when the challenger is rejected.
    mocks["deploy_champion"].assert_called_once()


# ============================================================
# EXISTING CHAMPION
# ============================================================

def test_existing_champion_promoted(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["get_champion"].return_value = SimpleNamespace(
        version="3",
        run_id="champion_run"
    )

    mocks["run_experiment"].side_effect = [
        "challenger_run"
    ]

    mocks["register_model"].side_effect = ["4"]

    mocks["compare_models"].return_value = True

    version = orchestration.initial_training_pipeline()

    assert version == "4"

    mocks["run_experiment"].assert_called_once()

    mocks["compare_models"].assert_called_once_with(
        champion_run_id="champion_run",
        challenger_run_id="challenger_run"
    )

    mocks["register_model"].assert_called_once_with(
        "challenger_run"
    )

    mocks["set_champion"].assert_called_once_with("4")

    mocks["export_champion"].assert_called_once()

    mocks["deploy_champion"].assert_called_once()


def test_existing_champion_retained(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["get_champion"].return_value = SimpleNamespace(
        version="3",
        run_id="champion_run"
    )

    mocks["run_experiment"].side_effect = [
        "challenger_run"
    ]

    mocks["compare_models"].return_value = False

    version = orchestration.initial_training_pipeline()

    assert version == "3"

    mocks["run_experiment"].assert_called_once()

    mocks["register_model"].assert_not_called()

    mocks["set_champion"].assert_not_called()

    mocks["final_evaluation"].assert_called_once_with(
        model_run_id="champion_run"
    )

    mocks["export_champion"].assert_called_once()

    # No new champion means no new deployment.
    mocks["deploy_champion"].assert_not_called()


# ============================================================
# PIPELINE FAILURE HANDLING
# ============================================================

def test_training_failure(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["get_champion"].return_value = SimpleNamespace(
        version="3",
        run_id="champion_run"
    )

    mocks["run_experiment"].side_effect = RuntimeError(
        "Training failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Training failed"
    ):

        orchestration.initial_training_pipeline()

    mocks["compare_models"].assert_not_called()

    mocks["register_model"].assert_not_called()

    mocks["set_champion"].assert_not_called()

    mocks["export_champion"].assert_not_called()

    mocks["deploy_champion"].assert_not_called()


def test_comparison_failure(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["get_champion"].return_value = SimpleNamespace(
        version="3",
        run_id="champion_run"
    )

    mocks["run_experiment"].side_effect = [
        "challenger_run"
    ]

    mocks["compare_models"].side_effect = RuntimeError(
        "Comparison failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Comparison failed"
    ):

        orchestration.initial_training_pipeline()

    mocks["register_model"].assert_not_called()

    mocks["set_champion"].assert_not_called()

    mocks["export_champion"].assert_not_called()

    mocks["deploy_champion"].assert_not_called()


def test_final_evaluation_failure(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["final_evaluation"].side_effect = RuntimeError(
        "Evaluation failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Evaluation failed"
    ):

        orchestration.initial_training_pipeline()

    mocks["set_champion"].assert_not_called()

    mocks["export_champion"].assert_not_called()

    mocks["deploy_champion"].assert_not_called()


def test_initialization_failure(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["initialize_experiment"].side_effect = RuntimeError(
        "MLflow initialization failed"
    )

    with pytest.raises(
        RuntimeError,
        match="MLflow initialization failed"
    ):

        orchestration.initial_training_pipeline()

    mocks["get_champion"].assert_not_called()

    mocks["run_experiment"].assert_not_called()

    mocks["compare_models"].assert_not_called()

    mocks["set_champion"].assert_not_called()

    mocks["export_champion"].assert_not_called()

    mocks["deploy_champion"].assert_not_called()


# ============================================================
# DEPLOYMENT FAILURE HANDLING
# ============================================================

def test_export_failure_prevents_deployment(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["export_champion"].side_effect = RuntimeError(
        "Model export failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Model export failed"
    ):

        orchestration.initial_training_pipeline()

    mocks["export_champion"].assert_called_once()

    mocks["deploy_champion"].assert_not_called()


def test_deployment_failure_preserves_champion(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["deploy_champion"].return_value = {
        "status": "FAILED",
        "stage": "GHCR_PUSH",
        "error_type": "RuntimeError"
    }

    version = orchestration.initial_training_pipeline()

    assert version == "2"

    mocks["set_champion"].assert_called_once_with("2")

    mocks["export_champion"].assert_called_once()

    mocks["deploy_champion"].assert_called_once()