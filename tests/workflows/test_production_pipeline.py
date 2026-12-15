from unittest.mock import Mock
from types import SimpleNamespace

import pandas as pd
import pytest

import src.workflows.production_pipeline as production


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
                run_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            )
        ),

        "monitor_champion": Mock(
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

    _, current_df, _, _ = datasets

    production.production_pipeline(
        current_df,
        "2025-07"
    )

    mocked_pipeline[
        "initialize_experiment"
    ].assert_called_once()


def test_missing_champion(datasets, mocked_pipeline):

    _, current_df, _, _ = datasets

    mocked_pipeline["get_champion"].return_value = None

    with pytest.raises(
        RuntimeError,
        match="No registered champion available"
    ):

        production.production_pipeline(
            current_df,
            "2025-07"
        )

    mocked_pipeline["monitor_champion"].assert_not_called()

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# MONITORING TESTS
# ==========================================

def test_monitoring_arguments(datasets, mocked_pipeline):

    _, current_df, _, _ = datasets

    production.production_pipeline(
        current_df,
        "2025-07"
    )

    monitoring_mock = mocked_pipeline["monitor_champion"]

    monitoring_mock.assert_called_once()

    arguments = monitoring_mock.call_args.kwargs

    assert arguments["champion_run_id"] == "a" * 32

    assert arguments["current_df"] is current_df

    assert arguments["window_id"] == "2025-07"


def test_monitoring_result(datasets, mocked_pipeline):

    _, current_df, _, _ = datasets

    result = production.production_pipeline(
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

    _, current_df, train_df, evaluation_df = datasets

    result = production.production_pipeline(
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

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.15,
        "WARN: investigate"
    )

    result = production.production_pipeline(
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

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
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

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    result = production.production_pipeline(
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

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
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

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    production.production_pipeline(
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

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    result = production.production_pipeline(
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

    _, current_df, _, _ = datasets

    mocked_pipeline[
        "initialize_experiment"
    ].side_effect = RuntimeError("Initialization failed")

    with pytest.raises(
        RuntimeError,
        match="Initialization failed"
    ):

        production.production_pipeline(
            current_df,
            "2025-07"
        )

    mocked_pipeline["get_champion"].assert_not_called()

    mocked_pipeline["monitor_champion"].assert_not_called()


def test_monitoring_failure(datasets, mocked_pipeline):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].side_effect = RuntimeError(
        "Monitoring failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Monitoring failed"
    ):

        production.production_pipeline(
            current_df,
            "2025-07"
        )

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


def test_retraining_failure(datasets, mocked_pipeline):

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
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
            current_df,
            "2025-09",
            train_df,
            evaluation_df,
            "production_hash.dir"
        )


def test_unknown_alert_decision(datasets, mocked_pipeline):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "UNKNOWN"
    )

    with pytest.raises(
        ValueError,
        match="Unknown monitoring decision"
    ):

        production.production_pipeline(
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

    _, current_df, train_df, evaluation_df = datasets

    execution_order = []

    return_values = {
        "initialize_experiment": None,

        "get_champion": SimpleNamespace(
            version="3",
            run_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ),

        "monitor_champion": (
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
        current_df,
        "2025-09",
        train_df,
        evaluation_df,
        "production_hash.dir"
    )

    assert execution_order == [
        "initialize_experiment",
        "get_champion",
        "monitor_champion",
        "retrain_candidate"
    ]

# ==========================================
# AUTOMATIC CHAMPION SELECTION TESTS
# ==========================================

def test_monitored_champion_identity(datasets, mocked_pipeline):
    _, current_df, _, _ = datasets

    result = production.production_pipeline(current_df, "2025-07")

    assert result["monitored_champion_run_id"] == "a" * 32
    assert result["monitored_champion_version"] == "3"
    assert result["champion_version"] == "3"


def test_pipeline_uses_latest_champion_on_each_call(datasets, mocked_pipeline):
    _, current_df, _, _ = datasets
    mocked_pipeline["get_champion"].side_effect = [
        SimpleNamespace(version="3", run_id="a" * 32),
        SimpleNamespace(version="4", run_id="b" * 32),
    ]

    first = production.production_pipeline(current_df, "2025-07")
    second = production.production_pipeline(current_df, "2025-08")

    calls = mocked_pipeline["monitor_champion"].call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["champion_run_id"] == "a" * 32
    assert calls[1].kwargs["champion_run_id"] == "b" * 32
    assert first["monitored_champion_version"] == "3"
    assert second["monitored_champion_version"] == "4"
    assert mocked_pipeline["get_champion"].call_count == 2


def test_promotion_preserves_monitored_champion_identity(datasets, mocked_pipeline):
    _, current_df, train_df, evaluation_df = datasets
    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(), 0.35, "ACT: retrain candidate"
    )

    result = production.production_pipeline(
        current_df, "2025-09", train_df, evaluation_df, "production_hash.dir"
    )

    assert result["monitored_champion_run_id"] == "a" * 32
    assert result["monitored_champion_version"] == "3"
    assert result["champion_version"] == "4"
    assert result["promoted"] is True


def test_retention_preserves_monitored_champion_identity(datasets, mocked_pipeline):
    _, current_df, train_df, evaluation_df = datasets
    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(), 0.35, "ACT: retrain candidate"
    )
    mocked_pipeline["retrain_candidate"].return_value.update(
        champion_version="3", promoted=False, decision="KEEP CHAMPION"
    )

    result = production.production_pipeline(
        current_df, "2025-09", train_df, evaluation_df, "production_hash.dir"
    )

    assert result["monitored_champion_run_id"] == "a" * 32
    assert result["monitored_champion_version"] == result["champion_version"] == "3"
    assert result["promoted"] is False


def test_missing_champion_reference_prevents_retraining(datasets, mocked_pipeline):
    _, current_df, train_df, evaluation_df = datasets
    mocked_pipeline["monitor_champion"].side_effect = FileNotFoundError(
        "Reference artifact missing"
    )

    with pytest.raises(FileNotFoundError, match="Reference artifact missing"):
        production.production_pipeline(
            current_df, "2025-09", train_df, evaluation_df, "production_hash.dir"
        )

    mocked_pipeline["retrain_candidate"].assert_not_called()


def test_pipeline_retrieves_champion_once(datasets, mocked_pipeline):
    _, current_df, _, _ = datasets

    production.production_pipeline(current_df, "2025-07")

    mocked_pipeline["get_champion"].assert_called_once_with()
    mocked_pipeline["monitor_champion"].assert_called_once()


# ==========================================
# AUTOMATIC CONDITIONAL RETRAINING TESTS
# ==========================================

@pytest.fixture
def mocked_auto_retraining(
    monkeypatch,
    datasets
):

    _, _, train_df, evaluation_df = datasets

    integrity_mock = Mock(
        return_value=True
    )

    preparation_mock = Mock(
        return_value=(
            train_df,
            evaluation_df
        )
    )

    versioning_mock = Mock(
        return_value={
            "snapshot_id": "synthetic_snapshot",
            "data_hash": "production_hash.dir"
        }
    )

    monkeypatch.setattr(
        production,
        "verify_data_integrity",
        integrity_mock
    )

    monkeypatch.setattr(
        production,
        "prepare_production_dataset",
        preparation_mock
    )

    monkeypatch.setattr(
        production,
        "version_production_dataset",
        versioning_mock
    )

    return {
        "integrity": integrity_mock,
        "preparation": preparation_mock,
        "versioning": versioning_mock
    }


# ==========================================
# NO AUTOMATIC RETRAINING FOR WAIT OR WARN
# ==========================================

@pytest.mark.parametrize(
    "alert_decision,expected_action",
    [
        ("ok", "WAIT"),
        ("WARN: investigate", "INVESTIGATE")
    ]
)
def test_auto_retraining_skipped(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining,
    alert_decision,
    expected_action
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.15,
        alert_decision
    )

    result = production.production_pipeline(
        current_df=current_df,
        window_id="2025-07",
        auto_retrain=True
    )

    assert result["action"] == expected_action

    assert result["retrained"] is False

    assert result["dataset_version"] is None

    for mock in mocked_auto_retraining.values():

        mock.assert_not_called()

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# SUCCESSFUL AUTOMATIC RETRAINING
# ==========================================

def test_auto_retraining_success(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, train_df, evaluation_df = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    result = production.production_pipeline(
        current_df=current_df,
        window_id="2025-09",
        auto_retrain=True
    )

    assert result["action"] == "RETRAIN"

    assert result["retrained"] is True

    assert result["promoted"] is True

    assert result["champion_version"] == "4"

    assert result["dataset_version"] == (
        mocked_auto_retraining[
            "versioning"
        ].return_value
    )

    assert mocked_auto_retraining[
        "integrity"
    ].call_count == 2

    mocked_auto_retraining[
        "preparation"
    ].assert_called_once_with(
        through_period="2025-09"
    )

    versioning_arguments = mocked_auto_retraining[
        "versioning"
    ].call_args.kwargs

    assert versioning_arguments["train_df"] is train_df

    assert versioning_arguments[
        "evaluation_df"
    ] is evaluation_df

    assert versioning_arguments[
        "through_period"
    ] == "2025-09"

    retraining_arguments = mocked_pipeline[
        "retrain_candidate"
    ].call_args.kwargs

    assert retraining_arguments["train_df"] is train_df

    assert retraining_arguments[
        "evaluation_df"
    ] is evaluation_df

    assert retraining_arguments[
        "data_hash"
    ] == "production_hash.dir"


# ==========================================
# EXECUTION ORDER
# ==========================================

def test_auto_retraining_execution_order(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    execution = Mock()

    execution.attach_mock(
        mocked_pipeline["monitor_champion"],
        "monitor"
    )

    execution.attach_mock(
        mocked_auto_retraining["integrity"],
        "integrity"
    )

    execution.attach_mock(
        mocked_auto_retraining["preparation"],
        "prepare"
    )

    execution.attach_mock(
        mocked_auto_retraining["versioning"],
        "version"
    )

    execution.attach_mock(
        mocked_pipeline["retrain_candidate"],
        "retrain"
    )

    production.production_pipeline(
        current_df=current_df,
        window_id="2025-09",
        auto_retrain=True
    )

    assert [
        call[0]
        for call in execution.mock_calls
    ] == [
        "monitor",
        "integrity",
        "prepare",
        "integrity",
        "version",
        "retrain"
    ]


# ==========================================
# HISTORICAL INTEGRITY FAILURE
# ==========================================

def test_auto_retraining_historical_integrity_failure(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_auto_retraining[
        "integrity"
    ].return_value = False

    with pytest.raises(
        RuntimeError,
        match="Historical dataset integrity"
    ):

        production.production_pipeline(
            current_df=current_df,
            window_id="2025-09",
            auto_retrain=True
        )

    mocked_auto_retraining[
        "preparation"
    ].assert_not_called()

    mocked_auto_retraining[
        "versioning"
    ].assert_not_called()

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


def test_auto_retraining_history_changed_during_preparation(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_auto_retraining[
        "integrity"
    ].side_effect = [True, False]

    with pytest.raises(
        RuntimeError,
        match="Historical dataset changed"
    ):

        production.production_pipeline(
            current_df=current_df,
            window_id="2025-09",
            auto_retrain=True
        )

    mocked_auto_retraining[
        "versioning"
    ].assert_not_called()

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# DATASET PREPARATION FAILURE
# ==========================================

def test_auto_retraining_preparation_failure(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_auto_retraining[
        "preparation"
    ].side_effect = ValueError(
        "Missing accepted production months"
    )

    with pytest.raises(
        ValueError,
        match="Missing accepted production months"
    ):

        production.production_pipeline(
            current_df=current_df,
            window_id="2025-09",
            auto_retrain=True
        )

    mocked_auto_retraining[
        "versioning"
    ].assert_not_called()

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# DVC VERSIONING FAILURE
# ==========================================

def test_auto_retraining_versioning_failure(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_auto_retraining[
        "versioning"
    ].side_effect = RuntimeError(
        "Production dataset integrity failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Production dataset integrity"
    ):

        production.production_pipeline(
            current_df=current_df,
            window_id="2025-09",
            auto_retrain=True
        )

    mocked_pipeline[
        "retrain_candidate"
    ].assert_not_called()


# ==========================================
# CANDIDATE REJECTED
# ==========================================

def test_auto_retraining_candidate_rejected(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, _, _ = datasets

    mocked_pipeline["monitor_champion"].return_value = (
        pd.DataFrame(),
        0.35,
        "ACT: retrain candidate"
    )

    mocked_pipeline[
        "retrain_candidate"
    ].return_value.update(
        promoted=False,
        champion_version="3",
        decision="KEEP CHAMPION"
    )

    result = production.production_pipeline(
        current_df=current_df,
        window_id="2025-09",
        auto_retrain=True
    )

    assert result["retrained"] is True

    assert result["promoted"] is False

    assert result["champion_version"] == "3"

    assert result["reason"] == "KEEP CHAMPION"

    assert result["dataset_version"] is not None

    mocked_auto_retraining[
        "versioning"
    ].assert_called_once()


# ==========================================
# INVALID CONFIGURATION
# ==========================================

def test_auto_retraining_conflicting_arguments(
    datasets,
    mocked_pipeline,
    mocked_auto_retraining
):

    _, current_df, train_df, _ = datasets

    with pytest.raises(
        ValueError,
        match="Automatic retraining cannot be combined"
    ):

        production.production_pipeline(
            current_df=current_df,
            window_id="2025-09",
            train_df=train_df,
            auto_retrain=True
        )

    mocked_pipeline[
        "initialize_experiment"
    ].assert_not_called()
