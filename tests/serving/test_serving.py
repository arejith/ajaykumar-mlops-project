import pytest
import numpy as np
import pandas as pd
import json
import hashlib

from unittest.mock import Mock
from datetime import datetime, timezone

from fastapi.testclient import TestClient

import serve.app as serving

from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.core.config import CLASSIFICATION_THRESHOLD
from src.data_validation.checks import TELEMETRY_RANGES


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
def model_artifacts(monkeypatch, tmp_path, mock_model):

    monkeypatch.setenv("API_KEY", "test-api-key")

    monkeypatch.setattr(
        serving,
        "MODEL_DIR",
        tmp_path
    )

    # Create temporary model artifact
    model_path = tmp_path / "model.joblib"

    model_path.write_bytes(
        b"test-model-artifact"
    )

    # Create model version file
    (tmp_path / "VERSION").write_text("3")

    # Calculate valid checksum
    artifact_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    # Create metadata
    metadata = {
        "model_name": "fleet_predictive_maintainance",
        "model_version": "3",
        "model_alias": "champion",
        "run_id": "test-run-id",
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "artifact_sha256": artifact_hash,
        "exported_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        serving,
        "load_model",
        Mock(return_value=mock_model)
    )

    return tmp_path


@pytest.fixture
def client(model_artifacts):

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


def test_missing_metadata_file(model_artifacts):

    (model_artifacts / "metadata.json").unlink()

    with pytest.raises(FileNotFoundError):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


def test_missing_model_artifact(model_artifacts):

    (model_artifacts / "model.joblib").unlink()

    with pytest.raises(FileNotFoundError):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


def test_missing_version_file(model_artifacts):

    (model_artifacts / "VERSION").unlink()

    with pytest.raises(FileNotFoundError):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


def test_invalid_metadata_json(model_artifacts):

    (model_artifacts / "metadata.json").write_text(
        "invalid-json"
    )

    with pytest.raises(json.JSONDecodeError):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


def test_model_checksum_mismatch(model_artifacts):

    model_path = model_artifacts / "model.joblib"

    model_path.write_bytes(
        b"corrupted-model-artifact"
    )

    with pytest.raises(
        RuntimeError,
        match="Model artifact checksum mismatch"
    ):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


def test_model_version_mismatch(model_artifacts):

    (model_artifacts / "VERSION").write_text("99")

    with pytest.raises(
        RuntimeError,
        match="Model version does not match metadata"
    ):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1]
)
def test_invalid_classification_threshold(
    model_artifacts,
    threshold
):

    metadata_path = model_artifacts / "metadata.json"

    metadata = json.loads(
        metadata_path.read_text()
    )

    metadata["classification_threshold"] = threshold

    metadata_path.write_text(
        json.dumps(metadata)
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid classification threshold"
    ):

        with TestClient(serving.app):
            pass

    serving.load_model.assert_not_called()


def test_missing_positive_class(
    model_artifacts,
    mock_model
):

    mock_model.classes_ = np.array([0])

    with pytest.raises(
        RuntimeError,
        match="Model does not contain positive target class"
    ):

        with TestClient(serving.app):
            pass


def test_state_cleared_after_shutdown(model_artifacts):

    with TestClient(serving.app):

        assert serving.STATE["version"] == "3"

    assert serving.STATE == {}


# ============================================================
# MODEL INFORMATION TESTS
# ============================================================


def test_model_info(client, headers):

    response = client.get(
        "/model-info",
        headers=headers
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == (
        "fleet_predictive_maintainance"
    )

    assert result["model_version"] == "3"

    assert result["model_alias_at_export"] == "champion"

    assert result["run_id"] == "test-run-id"

    assert result["classification_threshold"] == (
        CLASSIFICATION_THRESHOLD
    )

    assert result["prediction_horizon_days"] == 14

    assert result["artifact_integrity_verified"] is True

    assert len(result["artifact_sha256"]) == 64

    assert result["exported_at"]


def test_model_info_checksum(
    client,
    headers,
    model_artifacts
):

    response = client.get(
        "/model-info",
        headers=headers
    )

    assert response.status_code == 200

    expected_hash = hashlib.sha256(
        (model_artifacts / "model.joblib").read_bytes()
    ).hexdigest()

    assert (
        response.json()["artifact_sha256"]
        == expected_hash
    )


def test_model_info_missing_api_key(client):

    response = client.get("/model-info")

    assert response.status_code == 401


def test_model_info_incorrect_api_key(client):

    response = client.get(
        "/model-info",
        headers={
            "X-API-Key": "incorrect"
        }
    )

    assert response.status_code == 401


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


def test_prediction_metadata(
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

    assert result["model_name"] == (
        "fleet_predictive_maintainance"
    )

    assert result["model_version"] == "3"

    assert result["model_alias_at_export"] == "champion"

    assert result["run_id"] == "test-run-id"

    assert result["prediction_horizon_days"] == 14

    assert result["classification_threshold"] == (
        CLASSIFICATION_THRESHOLD
    )


def test_inference_duration(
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

    inference_ms = response.json()["inference_ms"]

    assert isinstance(inference_ms, (int, float))

    assert np.isfinite(inference_ms)

    assert inference_ms >= 0


def test_positive_class_order(
    model_artifacts,
    mock_model,
    valid_payload,
    headers
):

    mock_model.classes_ = np.array([1, 0])

    mock_model.predict_proba.return_value = np.array([
        [0.8, 0.2]
    ])

    with TestClient(serving.app) as client:

        response = client.post(
            "/predict",
            json=valid_payload,
            headers=headers
        )

    assert response.status_code == 200

    assert response.json()["repair_probability"] == (
        pytest.approx(0.8)
    )


def test_exported_threshold_used(
    model_artifacts,
    valid_payload,
    headers
):

    metadata_path = model_artifacts / "metadata.json"

    metadata = json.loads(
        metadata_path.read_text()
    )

    metadata["classification_threshold"] = 0.2

    metadata_path.write_text(
        json.dumps(metadata)
    )

    with TestClient(serving.app) as client:

        response = client.post(
            "/predict",
            json=valid_payload,
            headers=headers
        )

    assert response.status_code == 200

    result = response.json()

    assert result["classification_threshold"] == 0.2

    assert result["repair_probability"] == pytest.approx(0.3)

    assert result["prediction"] == 1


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
    mock_model,
    column
):

    valid_payload[column] = None

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200

    model_input = (
        mock_model.predict_proba.call_args.args[0]
    )

    assert pd.isna(
        model_input.iloc[0][column]
    )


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


# ============================================================
# NUMERICAL RANGE VALIDATION
# ============================================================


API_NUMERICAL_RANGES = [
    (column, minimum, maximum)
    for column, (minimum, maximum)
    in TELEMETRY_RANGES.items()
    if column in serving.VehicleTelemetry.model_fields
]


@pytest.mark.parametrize(
    "column,minimum,maximum",
    API_NUMERICAL_RANGES
)
@pytest.mark.parametrize(
    "boundary",
    ["lower", "upper"]
)
def test_numerical_range_violation(
    client,
    valid_payload,
    headers,
    mock_model,
    column,
    minimum,
    maximum,
    boundary
):

    if boundary == "lower":

        valid_payload[column] = minimum - 1

    else:

        valid_payload[column] = maximum + 1

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422

    errors = response.json()["detail"]

    assert any(
        error["loc"][-1] == column
        for error in errors
    )

    mock_model.predict_proba.assert_not_called()


@pytest.mark.parametrize(
    "column,minimum,maximum",
    API_NUMERICAL_RANGES
)
@pytest.mark.parametrize(
    "boundary",
    ["lower", "upper"]
)
def test_numerical_boundary_accepted(
    client,
    valid_payload,
    headers,
    column,
    minimum,
    maximum,
    boundary
):

    if boundary == "lower":

        valid_payload[column] = minimum

    else:

        valid_payload[column] = maximum

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200


def test_negative_ambient_temperature(
    client,
    valid_payload,
    headers
):

    valid_payload["ambient_temp_c"] = -20

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 200


def test_invalid_optional_sensor_reading(
    client,
    valid_payload,
    headers,
    mock_model
):

    valid_payload["max_engine_temp_c"] = -999

    response = client.post(
        "/predict",
        json=valid_payload,
        headers=headers
    )

    assert response.status_code == 422

    mock_model.predict_proba.assert_not_called()

# ============================================================
# DASHBOARD TESTS
# ============================================================

def test_dashboard_available(client):

    response = client.get("/")

    assert response.status_code == 200

    assert "text/html" in response.headers["content-type"]


def test_dashboard_api_integration(client):

    response = client.get("/")

    assert response.status_code == 200

    content = response.text

    assert "/predict" in content
    assert "/health" in content
    assert "/model-info" in content


def test_dashboard_without_api_key(client, monkeypatch):

    monkeypatch.delenv("API_KEY", raising=False)

    response = client.get("/")

    assert response.status_code == 200    