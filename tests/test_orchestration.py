from unittest.mock import Mock
from types import SimpleNamespace

import pytest

import src.orchestration as orchestration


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
        "final_evaluation": Mock()
    }

    for name, mock in mocks.items():

        monkeypatch.setattr(
            orchestration,
            name,
            mock
        )

    return mocks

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


def test_training_failure(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["get_champion"].return_value = SimpleNamespace(
        version="3",
        run_id="champion_run"
    )

    mocks["run_experiment"].side_effect = RuntimeError(
        "Training failed"
    )

    with pytest.raises(RuntimeError, match="Training failed"):

        orchestration.initial_training_pipeline()

    mocks["compare_models"].assert_not_called()
    mocks["register_model"].assert_not_called()
    mocks["set_champion"].assert_not_called()
    mocks["export_champion"].assert_not_called()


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

    with pytest.raises(RuntimeError, match="Comparison failed"):

        orchestration.initial_training_pipeline()

    mocks["register_model"].assert_not_called()
    mocks["set_champion"].assert_not_called()
    mocks["export_champion"].assert_not_called()

def test_final_evaluation_failure(mocked_pipeline):

    mocks = mocked_pipeline

    mocks["final_evaluation"].side_effect = RuntimeError(
        "Evaluation failed"
    )

    with pytest.raises(RuntimeError, match="Evaluation failed"):

        orchestration.initial_training_pipeline()

    mocks["set_champion"].assert_not_called()
    mocks["export_champion"].assert_not_called()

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
