from unittest.mock import Mock

import pandas as pd
import pytest

import src.observability.monitoring as monitoring
from pathlib import Path
from unittest.mock import Mock, MagicMock

import pandas as pd
import pytest

import src.observability.monitoring as monitoring_module

from src.observability.monitoring import (
    get_champion_history_path,
    monitor_champion
)


# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture
def mocked_monitoring(monkeypatch):

    report = pd.DataFrame({
        "feature": ["max_engine_temp_c"],
        "psi": [0.30],
        "missing_rate_change": [0.0]
    })

    drift_mock = Mock(return_value=report)
    logging_mock = Mock()

    monkeypatch.setattr(
        monitoring,
        "drift_report",
        drift_mock
    )

    monkeypatch.setattr(
        monitoring,
        "log_monitoring",
        logging_mock
    )

    return drift_mock, logging_mock


# ==================================================
# HISTORY MANAGEMENT TESTS
# ==================================================

def test_empty_history(tmp_path):

    path = tmp_path / "history.json"

    assert monitoring.load_history(path) == {}


def test_history_persistence(tmp_path):

    path = tmp_path / "history.json"

    history = {
        "2025-01": 0.15,
        "2025-02": 0.30
    }

    monitoring.save_history(history, path)

    assert monitoring.load_history(path) == history


def test_history_overwrite(tmp_path):

    path = tmp_path / "history.json"

    monitoring.save_history(
        {"2025-01": 0.30},
        path
    )

    monitoring.save_history(
        {"2025-01": 0.15},
        path
    )

    assert monitoring.load_history(path) == {
        "2025-01": 0.15
    }


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        '{"2025-01": -0.30}',
        '{"2025-01": true}',
        '{"2025-01": "invalid"}',
        '{"2025-01": NaN}'
    ]
)
def test_invalid_history(tmp_path, content):

    path = tmp_path / "history.json"

    path.write_text(content)

    with pytest.raises(ValueError):

        monitoring.load_history(path)


# ==================================================
# CONSECUTIVE WINDOW TESTS
# ==================================================

def test_consecutive_history():

    history = {
        "2025-01": 0.10,
        "2025-02": 0.30,
        "2025-03": 0.35
    }

    assert monitoring.consecutive_history(
        history,
        "2025-03"
    ) == [0.10, 0.30, 0.35]


def test_missing_month():

    history = {
        "2025-01": 0.30,
        "2025-03": 0.35
    }

    assert monitoring.consecutive_history(
        history,
        "2025-03"
    ) == [0.35]


def test_consecutive_year_boundary():

    history = {
        "2025-12": 0.30,
        "2026-01": 0.35
    }

    assert monitoring.consecutive_history(
        history,
        "2026-01"
    ) == [0.30, 0.35]


def test_empty_consecutive_history():

    assert monitoring.consecutive_history(
        {},
        "2025-01"
    ) == []


# ==================================================
# MONITORING DECISION TESTS
# ==================================================

def test_first_monitoring_window(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    _, score, decision = monitoring.monitor(
        pd.DataFrame(),
        pd.DataFrame(),
        "2025-01",
        path
    )

    assert score == pytest.approx(0.30)
    assert decision == "ok"

    assert monitoring.load_history(path) == {
        "2025-01": 0.30
    }


def test_persistent_drift(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    monitoring.save_history(
        {"2025-01": 0.30},
        path
    )

    _, _, decision = monitoring.monitor(
        pd.DataFrame(),
        pd.DataFrame(),
        "2025-02",
        path
    )

    assert decision == "ACT: retrain candidate"


def test_moderate_drift(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    monitoring.save_history(
        {"2025-01": 0.15},
        path
    )

    _, _, decision = monitoring.monitor(
        pd.DataFrame(),
        pd.DataFrame(),
        "2025-02",
        path
    )

    assert decision == "WARN: investigate"


# ==================================================
# DUPLICATE AND OUT-OF-ORDER WINDOW TESTS
# ==================================================

def test_duplicate_window(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    for _ in range(2):

        _, _, decision = monitoring.monitor(
            pd.DataFrame(),
            pd.DataFrame(),
            "2025-01",
            path
        )

    assert decision == "ok"

    assert len(
        monitoring.load_history(path)
    ) == 1


def test_missing_monitoring_window(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    monitoring.save_history(
        {"2025-01": 0.30},
        path
    )

    _, _, decision = monitoring.monitor(
        pd.DataFrame(),
        pd.DataFrame(),
        "2025-03",
        path
    )

    assert decision == "ok"


def test_out_of_order_window(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    monitoring.save_history(
        {"2025-03": 0.30},
        path
    )

    with pytest.raises(ValueError):

        monitoring.monitor(
            pd.DataFrame(),
            pd.DataFrame(),
            "2025-02",
            path
        )


# ==================================================
# MLFLOW AND FAILURE HANDLING TESTS
# ==================================================

def test_mlflow_logging(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    _, logging_mock = mocked_monitoring

    report, score, decision = monitoring.monitor(
        pd.DataFrame(),
        pd.DataFrame(),
        "2025-01",
        path
    )

    logging_mock.assert_called_once_with(
        report,
        "2025-01",
        score,
        decision
    )


def test_drift_failure(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    drift_mock, logging_mock = mocked_monitoring

    drift_mock.side_effect = ValueError(
        "Invalid monitoring data"
    )

    with pytest.raises(ValueError):

        monitoring.monitor(
            pd.DataFrame(),
            pd.DataFrame(),
            "2025-01",
            path
        )

    assert not path.exists()

    logging_mock.assert_not_called()


def test_mlflow_failure(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    _, logging_mock = mocked_monitoring

    logging_mock.side_effect = RuntimeError(
        "MLflow unavailable"
    )

    with pytest.raises(RuntimeError):

        monitoring.monitor(
            pd.DataFrame(),
            pd.DataFrame(),
            "2025-01",
            path
        )

    assert not path.exists()


def test_missing_psi_values(
    tmp_path,
    mocked_monitoring
):

    path = tmp_path / "history.json"

    drift_mock, _ = mocked_monitoring

    drift_mock.return_value = pd.DataFrame({
        "feature": ["fuel_type"],
        "psi": [float("nan")]
    })

    with pytest.raises(ValueError):

        monitoring.monitor(
            pd.DataFrame(),
            pd.DataFrame(),
            "2025-01",
            path
        )

    assert not path.exists()

# ==========================================
# CHAMPION-SPECIFIC MONITORING TESTS
# ==========================================

CHAMPION_A_ID = "a" * 32
CHAMPION_B_ID = "b" * 32


def test_champion_history_path(tmp_path):

    base_path = tmp_path / "psi_history.json"

    result = get_champion_history_path(
        CHAMPION_A_ID,
        base_path
    )

    assert result == (
        tmp_path
        / CHAMPION_A_ID
        / "psi_history.json"
    )


def test_different_champions_have_different_paths(
    tmp_path
):

    base_path = tmp_path / "psi_history.json"

    first = get_champion_history_path(
        CHAMPION_A_ID,
        base_path
    )

    second = get_champion_history_path(
        CHAMPION_B_ID,
        base_path
    )

    assert first != second


def test_champion_history_path_preserves_filename(
    tmp_path
):

    base_path = tmp_path / "custom_history.json"

    result = get_champion_history_path(
        CHAMPION_A_ID,
        base_path
    )

    assert result.name == "custom_history.json"


@pytest.mark.parametrize(
    "run_id",
    [
        None,
        "",
        " ",
        123,
        "../invalid",
        "a" * 31,
        "a" * 33,
        "z" * 32
    ]
)
def test_champion_history_invalid_run_id(
    run_id,
    tmp_path
):

    with pytest.raises(
        ValueError,
        match="Invalid champion run ID"
    ):

        get_champion_history_path(
            run_id,
            tmp_path / "psi_history.json"
        )

@pytest.fixture
def champion_monitoring_environment(
    monkeypatch,
    tmp_path
):

    reference_df = pd.DataFrame({
        "max_engine_temp_c": [
            80.0, 85.0, 90.0
        ]
    })

    current_df = pd.DataFrame({
        "max_engine_temp_c": [
            100.0, 105.0, 110.0
        ]
    })

    report = pd.DataFrame({

        "feature": [
            "max_engine_temp_c"
        ],

        "type": ["numeric"],

        "psi": [0.35],

        "ks_stat": [1.0],

        "p_value": [0.01],

        "ref_missing_rate": [0.0],

        "cur_missing_rate": [0.0],

        "missing_rate_change": [0.0]
    })

    reference_mock = Mock(
        return_value=reference_df
    )

    drift_mock = Mock(
        return_value=report
    )

    logging_mock = Mock()

    monkeypatch.setattr(
        monitoring_module,
        "load_reference_features",
        reference_mock
    )

    monkeypatch.setattr(
        monitoring_module,
        "drift_report",
        drift_mock
    )

    monkeypatch.setattr(
        monitoring_module,
        "log_monitoring",
        logging_mock
    )

    return {

        "reference_df": reference_df,

        "current_df": current_df,

        "report": report,

        "reference_mock": reference_mock,

        "drift_mock": drift_mock,

        "logging_mock": logging_mock,

        "history_path": (
            tmp_path / "psi_history.json"
        )
    }


def test_monitor_champion_loads_correct_reference(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    env["reference_mock"].assert_called_once_with(
        CHAMPION_A_ID
    )


def test_monitor_champion_uses_reference_and_current(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    env["drift_mock"].assert_called_once()

    reference, current = (
        env["drift_mock"].call_args.args
    )

    pd.testing.assert_frame_equal(
        reference,
        env["reference_df"]
    )

    pd.testing.assert_frame_equal(
        current,
        env["current_df"]
    )


def test_monitor_champion_returns_results(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    report, score, decision = monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    pd.testing.assert_frame_equal(
        report,
        env["report"]
    )

    assert score == pytest.approx(0.35)

    assert decision == "ok"


def test_monitor_champion_missing_reference(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    env["reference_mock"].side_effect = (
        FileNotFoundError(
            "Reference artifact missing"
        )
    )

    with pytest.raises(
        FileNotFoundError,
        match="Reference artifact missing"
    ):

        monitor_champion(
            CHAMPION_A_ID,
            env["current_df"],
            "2025-07",
            env["history_path"]
        )

    env["drift_mock"].assert_not_called()

    assert not get_champion_history_path(
        CHAMPION_A_ID,
        env["history_path"]
    ).exists()


def test_monitor_champion_invalid_id_skips_loading(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    with pytest.raises(ValueError):

        monitor_champion(
            "../invalid",
            env["current_df"],
            "2025-07",
            env["history_path"]
        )

    env["reference_mock"].assert_not_called()

    env["drift_mock"].assert_not_called()

def test_monitor_champion_persists_history(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    path = get_champion_history_path(
        CHAMPION_A_ID,
        env["history_path"]
    )

    assert path.exists()

    history = monitoring_module.load_history(
        path
    )

    assert history == {"2025-07": 0.35}


def test_monitor_champion_same_window_not_duplicated(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    for _ in range(2):

        _, _, decision = monitor_champion(
            CHAMPION_A_ID,
            env["current_df"],
            "2025-07",
            env["history_path"]
        )

    path = get_champion_history_path(
        CHAMPION_A_ID,
        env["history_path"]
    )

    history = monitoring_module.load_history(
        path
    )

    assert len(history) == 1

    assert decision == "ok"


def test_monitor_champion_consecutive_drift(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    _, _, first_decision = monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    _, _, second_decision = monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-08",
        env["history_path"]
    )

    assert first_decision == "ok"

    assert second_decision == (
        "ACT: retrain candidate"
    )


def test_monitor_champion_history_isolation(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    _, _, decision = monitor_champion(
        CHAMPION_B_ID,
        env["current_df"],
        "2025-08",
        env["history_path"]
    )

    first_path = get_champion_history_path(
        CHAMPION_A_ID,
        env["history_path"]
    )

    second_path = get_champion_history_path(
        CHAMPION_B_ID,
        env["history_path"]
    )

    first_history = monitoring_module.load_history(
        first_path
    )

    second_history = monitoring_module.load_history(
        second_path
    )

    assert first_history == {
        "2025-07": 0.35
    }

    assert second_history == {
        "2025-08": 0.35
    }

    assert decision == "ok"


def test_monitor_champion_missing_month_resets_sequence(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    _, _, decision = monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-09",
        env["history_path"]
    )

    assert decision == "ok"


def test_monitor_champion_rejects_older_window(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-08",
        env["history_path"]
    )

    with pytest.raises(
        ValueError,
        match="Cannot process an older monitoring window"
    ):

        monitor_champion(
            CHAMPION_A_ID,
            env["current_df"],
            "2025-07",
            env["history_path"]
        )


def test_champion_monitoring_preserves_legacy_history(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitoring_module.save_history(
        {"2025-06": 0.15},
        env["history_path"]
    )

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    assert monitoring_module.load_history(
        env["history_path"]
    ) == {"2025-06": 0.15}


def test_monitor_champion_passes_run_id_to_logging(
    champion_monitoring_environment
):

    env = champion_monitoring_environment

    monitor_champion(
        CHAMPION_A_ID,
        env["current_df"],
        "2025-07",
        env["history_path"]
    )

    env["logging_mock"].assert_called_once()

    kwargs = env["logging_mock"].call_args.kwargs

    assert kwargs["champion_run_id"] == (
        CHAMPION_A_ID
    )


def test_log_monitoring_records_champion_run_id(
    monkeypatch
):

    mlflow_mock = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "mlflow",
        mlflow_mock
    )

    report = pd.DataFrame({

        "feature": [
            "max_engine_temp_c"
        ],

        "psi": [0.35],

        "missing_rate_change": [0.0]
    })

    monitoring_module.log_monitoring(
        report=report,
        window_id="2025-07",
        max_psi=0.35,
        decision="ok",
        champion_run_id=CHAMPION_A_ID
    )

    mlflow_mock.log_param.assert_any_call(
        "champion_run_id",
        CHAMPION_A_ID
    )


def test_log_monitoring_without_champion_is_compatible(
    monkeypatch
):

    mlflow_mock = MagicMock()

    monkeypatch.setattr(
        monitoring_module,
        "mlflow",
        mlflow_mock
    )

    report = pd.DataFrame({

        "feature": [
            "max_engine_temp_c"
        ],

        "psi": [0.10],

        "missing_rate_change": [0.0]
    })

    monitoring_module.log_monitoring(
        report=report,
        window_id="2025-07",
        max_psi=0.10,
        decision="ok"
    )

    mlflow_mock.log_param.assert_not_called()

    mlflow_mock.log_metric.assert_any_call(
        "max_psi",
        0.10
    )