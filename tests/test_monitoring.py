from unittest.mock import Mock

import pandas as pd
import pytest

import src.monitoring as monitoring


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