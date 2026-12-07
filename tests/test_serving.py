
import pytest

import numpy as np

from unittest.mock import Mock

from fastapi.testclient import TestClient

import serve.app as serving

from src.feature_engineering import FEATURE_COLUMNS
from src.config import CLASSIFICATION_THRESHOLD


# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def valid_payload():

    return {
        "odometer_km": 85000.0,
        "km_today": 120.0,
        "engine_hours_today": 5.0,
        "idle_min": 20.0,
        "avg_speed_kmh": 45.0,
        "harsh_brake_count": 2,
        "harsh_accel_count": 1,
        "max_engine_temp_c": 95.0,
        "min_oil_pressure_kpa": 180.0,
        "min_battery_v": 12.5,
        "min_tire_pressure_kpa": 220.0,
        "fuel_l_per_100km": 10.0,
        "active_fault_codes": 0,
        "cargo_load_pct": 60.0,
        "ambient_temp_c": 25.0,
        "model_year": 2020,
        "vehicle_type": "van",
        "make": "Toyota",
        "depot": "East",
        "fuel_type": "diesel"
    }


@pytest.fixture
def mock_model():

    model = Mock()

    model.classes_ = np.array([0, 1])

    model.predict_proba.return_value = np.array([
        [0.7, 0.3]
    ])

    return model


@pytest.fixture
def client(monkeypatch, tmp_path, mock_model):

    monkeypatch.setenv("API_KEY", "test-api-key")

    monkeypatch.setattr(
        serving,
        "MODEL_DIR",
        tmp_path
    )

    (tmp_path / "VERSION").write_text("3")

    monkeypatch.setattr(
        serving,
        "load_model",
        Mock(return_value=mock_model)
    )

    with TestClient(serving.app) as test_client:

        yield test_client


@pytest.fixture
def headers():

    return {
        "X-API-Key": "test-api-key"
    }


# ============================================================
# HEALTH AND STARTUP
# ============================================================


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "model_version": "3"
    }


def test_model_loaded_once(
    client,
    valid_payload,
    headers
):

    for _ in range(3):

        response = client.post(
            "/predict",
            json=valid_payload,
            headers=headers
        )

        assert response.status_code == 200

    serving.load_model.assert_called_once()


# ============================================================
# PREDICTION TESTS
# ============================================================


def test_valid_prediction(
    client,
    valid_payload,
    headers
):

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200

    result = response.json()

    assert result["repair_probability"] == pytest.approx(0.3)

    assert result["prediction"] == int(
        0.3 >= CLASSIFICATION_THRESHOLD
    )

    assert result["model_version"] == "3"

    assert result["request_id"]


def test_positive_prediction(
    client,
    valid_payload,
    headers,
    mock_model
):

    mock_model.predict_proba.return_value = np.array([
        [0.2, 0.8]
    ])

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200

    assert response.json()["prediction"] == 1


def test_probability_threshold_boundary(
    client,
    valid_payload,
    headers,
    mock_model
):

    threshold = CLASSIFICATION_THRESHOLD

    mock_model.predict_proba.return_value = np.array([
        [1 - threshold, threshold]
    ])

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200

    assert response.json()["prediction"] == 1


def test_feature_order(
    client,
    valid_payload,
    headers,
    mock_model
):

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200

    model_input = (
        mock_model.predict_proba.call_args.args[0]
    )

    assert list(model_input.columns) == list(
        FEATURE_COLUMNS
    )

    assert model_input.shape == (1, 20)


# ============================================================
# AUTHENTICATION TESTS
# ============================================================


def test_missing_api_key(
    client,
    valid_payload,
    mock_model
):

    response = client.post(
        "/predict",
        json=valid_payload
    )

    assert response.status_code == 401

    mock_model.predict_proba.assert_not_called()


def test_incorrect_api_key(
    client,
    valid_payload,
    mock_model
):

    response = client.post(
        "/predict",
        json=valid_payload,
        headers={"X-API-Key": "incorrect"}
    )

    assert response.status_code == 401

    mock_model.predict_proba.assert_not_called()


def test_missing_server_api_key(
    client,
    valid_payload,
    headers,
    monkeypatch
):

    monkeypatch.delenv(
        "API_KEY",
        raising=False
    )

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 401


# ============================================================
# INPUT VALIDATION TESTS
# ============================================================


@pytest.mark.parametrize(
    "column,value",
    [
        ("vehicle_type", "invalid"),
        ("make", "invalid"),
        ("depot", "invalid"),
        ("fuel_type", "invalid"),
        ("odometer_km", "not_numeric"),
        ("harsh_brake_count", 2.5)
    ]
)
def test_invalid_input(
    client,
    valid_payload,
    headers,
    mock_model,
    column,
    value
):

    valid_payload[column] = value

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422

    mock_model.predict_proba.assert_not_called()


def test_missing_feature(
    client,
    valid_payload,
    headers
):

    del valid_payload["odometer_km"]

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422


def test_unexpected_feature(
    client,
    valid_payload,
    headers
):

    valid_payload["unknown_feature"] = 100

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "column",
    [
        "driver_id",
        "driver_name"
    ]
)
def test_reject_pii(
    client,
    valid_payload,
    headers,
    column
):

    valid_payload[column] = "test-value"

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "column",
    [
        "max_engine_temp_c",
        "min_oil_pressure_kpa",
        "min_battery_v",
        "min_tire_pressure_kpa",
        "fuel_l_per_100km"
    ]
)
def test_nullable_sensor_features(
    client,
    valid_payload,
    headers,
    column
):

    valid_payload[column] = None

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200


def test_required_feature_cannot_be_null(
    client,
    valid_payload,
    headers
):

    valid_payload["odometer_km"] = None

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422


def test_unique_request_ids(
    client,
    valid_payload,
    headers
):

    first = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    second = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["request_id"]
        != second.json()["request_id"]
    )
