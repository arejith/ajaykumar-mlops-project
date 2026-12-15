import os
import json
import requests

from dotenv import load_dotenv

from src.core.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY,
    CLASSIFICATION_THRESHOLD
)

from src.data_preparation.dataset import prepare_dataset
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.registry.model_io import load_model


def main():

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.environ["API_KEY"]

    url = "http://127.0.0.1:8000/predict"

    headers = {"X-API-Key": api_key}

    # Load actual validation data
    _, validation_df, _ = prepare_dataset()

    X = validation_df[list(FEATURE_COLUMNS)].iloc[[0]]

    payload = json.loads(
        X.to_json(orient="records", double_precision=15)
    )[0]

    # Test 1: Valid request
    response = requests.post(
        url,
        json=payload,
        headers=headers,
        timeout=10
    )

    assert response.status_code == 200, response.text

    result = response.json()

    print("Valid request: PASSED")
    print(result)

    # Test 2: Missing API key
    response = requests.post(
        url,
        json=payload,
        timeout=10
    )

    assert response.status_code == 401

    print("Missing API key: PASSED")

    # Test 3: Incorrect API key
    response = requests.post(
        url,
        json=payload,
        headers={"X-API-Key": "incorrect"},
        timeout=10
    )

    assert response.status_code == 401

    print("Incorrect API key: PASSED")

    # Test 4: Invalid categorical value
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

    # Test 5: Missing required feature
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

    # Test 6: Offline and API prediction equivalence
    serving_dir = PROJECT_ROOT / SERVING_MODEL_DIRECTORY

    model = load_model(
        serving_dir / "model.joblib"
    )

    positive_index = list(model.classes_).index(1)

    offline_probability = float(
        model.predict_proba(X)[0, positive_index]
    )

    api_probability = result["repair_probability"]

    assert abs(
        offline_probability - api_probability
    ) < 1e-6

    assert result["prediction"] == int(
        offline_probability >= CLASSIFICATION_THRESHOLD
    )

    assert result["model_version"] == (
        serving_dir / "VERSION"
    ).read_text().strip()

    print("Offline probability:", offline_probability)
    print("API probability:", api_probability)

    print("Prediction equivalence: PASSED")

    print("\nAll serving checks passed.")


if __name__ == "__main__":
    main()