
import os
import json
import hashlib
import requests

from dotenv import load_dotenv

from src.core.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY
)

from src.data_preparation.dataset import prepare_dataset
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.registry.model_io import load_model


def main():

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.environ["API_KEY"]

    base_url = "http://127.0.0.1:8000"

    url = f"{base_url}/predict"

    headers = {"X-API-Key": api_key}

    serving_dir = PROJECT_ROOT / SERVING_MODEL_DIRECTORY

    # Load serving metadata
    with open(
        serving_dir / "metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    version = (
        serving_dir / "VERSION"
    ).read_text().strip()

    threshold = float(metadata["classification_threshold"])

    model_path = serving_dir / "model.joblib"

    # Test 1: Artifact integrity
    artifact_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    assert artifact_hash == metadata["artifact_sha256"]

    print("Model artifact integrity: PASSED")

    # Test 2: Health endpoint
    response = requests.get(
        f"{base_url}/health",
        timeout=10
    )

    assert response.status_code == 200, response.text

    print("Health endpoint: PASSED")

    # Test 3: Model information
    response = requests.get(
        f"{base_url}/model-info",
        headers=headers,
        timeout=10
    )

    assert response.status_code == 200, response.text

    model_info = response.json()

    assert str(model_info["model_version"]) == version

    for field in (
        "run_id",
        "data_hash",
        "artifact_sha256",
        "classification_threshold"
    ):

        assert field in model_info, f"Missing API field: {field}"
        assert field in metadata, f"Missing metadata field: {field}"

        assert model_info[field] == metadata[field], (
            f"Model lineage mismatch: {field}"
        )

    print("Model information and lineage: PASSED")

    print(json.dumps(model_info, indent=4))

    # Load actual validation data
    _, validation_df, _ = prepare_dataset()

    if validation_df.empty:
        raise ValueError("Validation dataset is empty")

    X = validation_df[
        list(FEATURE_COLUMNS)
    ].iloc[[0]]

    payload = json.loads(
        X.to_json(
            orient="records",
            double_precision=15
        )
    )[0]

    # Test 4: Valid request
    response = requests.post(
        url,
        json=payload,
        headers=headers,
        timeout=10
    )

    assert response.status_code == 200, response.text

    result = response.json()

    print("Valid request: PASSED")
    print(json.dumps(result, indent=4))

    # Test 5: Missing API key
    response = requests.post(
        url,
        json=payload,
        timeout=10
    )

    assert response.status_code == 401

    print("Missing API key: PASSED")

    # Test 6: Incorrect API key
    response = requests.post(
        url,
        json=payload,
        headers={"X-API-Key": "incorrect"},
        timeout=10
    )

    assert response.status_code == 401

    print("Incorrect API key: PASSED")

    # Test 7: Invalid categorical value
    invalid_payload = {
        **payload,
        "vehicle_type": "invalid"
    }

    response = requests.post(
        url,
        json=invalid_payload,
        headers=headers,
        timeout=10
    )

    assert response.status_code == 422

    print("Invalid category: PASSED")

    # Test 8: Missing required feature
    invalid_payload = payload.copy()

    del invalid_payload["odometer_km"]

    response = requests.post(
        url,
        json=invalid_payload,
        headers=headers,
        timeout=10
    )

    assert response.status_code == 422

    print("Missing feature: PASSED")

    # Test 9: Offline and API prediction equivalence
    model = load_model(model_path)

    positive_index = list(model.classes_).index(1)

    offline_probability = float(
        model.predict_proba(X)[0, positive_index]
    )

    api_probability = result["repair_probability"]

    absolute_difference = abs(
        offline_probability - api_probability
    )

    assert absolute_difference < 1e-6

    assert result["prediction"] == int(
        offline_probability >= threshold
    )

    assert str(result["model_version"]) == version

    print("Prediction equivalence: PASSED")

    # Verification summary
    print("\n========== Serving Verification ==========")

    print("Model version:", version)
    print("MLflow run ID:", metadata["run_id"])
    print("Dataset hash:", metadata["data_hash"])
    print("Artifact SHA-256:", artifact_hash)
    print("Classification threshold:", threshold)

    print("Offline probability:", offline_probability)
    print("API probability:", api_probability)
    print("Absolute difference:", absolute_difference)

    print("\nAll 9 serving checks passed.")


if __name__ == "__main__":
    main()
