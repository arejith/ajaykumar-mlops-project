from unittest.mock import Mock
from types import SimpleNamespace

import pandas as pd
import pytest

import src.production_pipeline as production


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def datasets():

    reference_df = pd.DataFrame({
        "temperature": [20, 25, 30, 35]
    })

    current_df = pd.DataFrame({
        "temperature": [40, 45, 50, 55]
    })

    train_df = reference_df.copy()

    evaluation_df = current_df.copy()

    return reference_df, current_df, train_df, evaluation_df


@pytest.fixture
def mocked_pipeline(monkeypatch):

    mocks = {
        "initialize_experiment": Mock(),

        "get_champion": Mock(
            return_value=SimpleNamespace(
                version="3",
                run_id="champion_run"
            )
        ),

        "monitor": Mock(
            return_value=(
                pd.DataFrame(),
                0.05,
                "ok"
            )
        ),

        "retrain_candidate": Mock(
            return_value={
                "candidate_run_id": "candidate_run",
                "previous_champion_version": "3",
                "champion_version": "4",
                "data_hash": "production_hash.dir",
                "promoted": True,
                "decision": "PROMOTE"
            }
        )
    }

    for name, mock in mocks.items():

        monkeypatch.setattr(
            production,
            name,
            mock
        )

    return mocks


# ==========================================
# INITIALIZATION TESTS
# ==========================================

def test_initialize_experiment(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    production.production_pipeline(
        reference_df,
        current_df,
        "2025-07"
    )

    mocked_pipeline[
        "initialize_experiment"
    ].assert_called_once()


def test_missing_champion(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    mocked_pipeline["get_champion"].return_value = None

    with pytest.raises(
        RuntimeError,
        match="No registered champion available"
    ):

        production.production_pipeline(
            reference_df,
            current_df,
            "2025-07"
        )

    mocked_pipeline["monitor"].assert_not_called()

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# MONITORING TESTS
# ==========================================

def test_monitoring_arguments(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    production.production_pipeline(
        reference_df,
        current_df,
        "2025-07"
    )

    monitoring_mock = mocked_pipeline["monitor"]

    monitoring_mock.assert_called_once()

    arguments = monitoring_mock.call_args.kwargs

    assert arguments["ref"] is reference_df

    assert arguments["cur"] is current_df

    assert arguments["window_id"] == "2025-07"


def test_monitoring_result(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-07"
    )

    assert result["window_id"] == "2025-07"

    assert result["max_psi"] == pytest.approx(0.05)

    assert result["alert_decision"] == "ok"


# ==========================================
# WAIT DECISION TESTS
# ==========================================

def test_no_persistent_drift(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-07",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["action"] == "WAIT"

    assert result["retrained"] is False

    assert result["promoted"] is False

    assert result["champion_version"] == "3"

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# INVESTIGATION DECISION TESTS
# ==========================================

def test_moderate_drift(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.15,
        "WARN: investigate"
    )

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-08",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["action"] == "INVESTIGATE"

    assert result["retrained"] is False

    assert result["promoted"] is False

    assert result["champion_version"] == "3"

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# RETRAINING DATA AVAILABILITY TESTS
# ==========================================

@pytest.mark.parametrize(
    "missing_dataset",
    [
        "training",
        "evaluation",
        "both",
        "empty_training",
        "empty_evaluation"
    ]
)
def test_retraining_data_unavailable(
    datasets,
    mocked_pipeline,
    missing_dataset
):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    if missing_dataset == "training":
        train_df = None

    elif missing_dataset == "evaluation":
        evaluation_df = None

    elif missing_dataset == "both":
        train_df = None
        evaluation_df = None

    elif missing_dataset == "empty_training":
        train_df = pd.DataFrame()

    elif missing_dataset == "empty_evaluation":
        evaluation_df = pd.DataFrame()

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["action"] == "WAIT"

    assert result["retrained"] is False

    assert result["champion_version"] == "3"

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# RETRAINING DECISION TESTS
# ==========================================

def test_candidate_promoted(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["action"] == "RETRAIN"

    assert result["retrained"] is True

    assert result["promoted"] is True

    assert result["champion_version"] == "4"

    assert result["reason"] == "PROMOTE"


def test_champion_retained(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_pipeline["retrain_candidate"].return_value = {
        "candidate_run_id": "candidate_run",
        "previous_champion_version": "3",
        "champion_version": "3",
        "data_hash": "production_hash.dir",
        "promoted": False,
        "decision": "KEEP CHAMPION"
    }

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["action"] == "RETRAIN"

    assert result["retrained"] is True

    assert result["promoted"] is False

    assert result["champion_version"] == "3"

    assert result["reason"] == "KEEP CHAMPION"


def test_retraining_arguments(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    production.production_pipeline(
        reference_df,
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    retraining_mock = mocked_pipeline["retrain_candidate"]

    retraining_mock.assert_called_once()

    arguments = retraining_mock.call_args.kwargs

    assert arguments["train_df"] is train_df

    assert arguments["evaluation_df"] is evaluation_df

    assert arguments["data_hash"] == "production_hash.dir"


def test_retraining_result_preserved(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    result = production.production_pipeline(
        reference_df,
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert result["retraining_result"] == (
        mocked_pipeline["retrain_candidate"].return_value
    )


# ==========================================
# FAILURE HANDLING TESTS
# ==========================================

def test_initialization_failure(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    mocked_pipeline[
        "initialize_experiment"
    ].side_effect = RuntimeError("Initialization failed")

    with pytest.raises(
        RuntimeError,
        match="Initialization failed"
    ):

        production.production_pipeline(
            reference_df,
            current_df,
            "2025-07"
        )

    mocked_pipeline["get_champion"].assert_not_called()

    mocked_pipeline["monitor"].assert_not_called()


def test_monitoring_failure(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    mocked_pipeline["monitor"].side_effect = RuntimeError(
        "Monitoring failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Monitoring failed"
    ):

        production.production_pipeline(
            reference_df,
            current_df,
            "2025-07"
        )

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


def test_retraining_failure(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_pipeline[
        "retrain_candidate"
    ].side_effect = RuntimeError("Retraining failed")

    with pytest.raises(
        RuntimeError,
        match="Retraining failed"
    ):

        production.production_pipeline(
            reference_df,
            current_df,
            "2025-09",
            train_df,
            evaluation_df,
            "production_hash.dir"
        )


def test_unknown_alert_decision(datasets, mocked_pipeline):

    reference_df, current_df, _, _ = datasets

    mocked_pipeline["monitor"].return_value = (
        pd.DataFrame(),
        0.35,
        "UNKNOWN"
    )

    with pytest.raises(
        ValueError,
        match="Unknown monitoring decision"
    ):

        production.production_pipeline(
            reference_df,
            current_df,
            "2025-07"
        )

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# EXECUTION ORDER TEST
# ==========================================

def test_execution_order(datasets, mocked_pipeline):

    reference_df, current_df, train_df, evaluation_df = datasets

    execution_order = []

    return_values = {
        "initialize_experiment": None,

        "get_champion": SimpleNamespace(
            version="3",
            run_id="champion_run"
        ),

        "monitor": (
            pd.DataFrame(),
            0.35,
            "ACT: retrain candidate"
        ),

        "retrain_candidate": {
            "champion_version": "4",
            "promoted": True,
            "decision": "PROMOTE"
        }
    }

    def record_execution(name):

        def execute(*args, **kwargs):

            execution_order.append(name)

            return return_values[name]

        return execute

    for name, mock in mocked_pipeline.items():

        mock.side_effect = record_execution(name)

    production.production_pipeline(
        reference_df,
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert execution_order == [
        "initialize_experiment",
        "get_champion",
        "monitor",
        "retrain_candidate"
    ]