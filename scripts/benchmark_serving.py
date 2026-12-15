import os
import json
import time

from fastapi.testclient import TestClient
from dotenv import load_dotenv

from serve.app import app

from src.core.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY
)

from src.data_preparation.dataset import prepare_dataset
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.registry.model_io import load_model


def ms_per_call(fn, repeats=1):

    t0 = time.perf_counter()

    for _ in range(repeats):
        fn()

    return ((time.perf_counter() - t0) / repeats) * 1000


def main():

    load_dotenv(PROJECT_ROOT / ".env")

    headers = {
        "X-API-Key": os.environ["API_KEY"]
    }

    # Load champion model
    model = load_model(
        PROJECT_ROOT
        / SERVING_MODEL_DIRECTORY
        / "model.joblib"
    )

    # Prepare validation records
    _, validation_df, _ = prepare_dataset()

    X = validation_df[list(FEATURE_COLUMNS)].head(100)

    rows = [
        X.iloc[i:i + 1]
        for i in range(len(X))
    ]

    payloads = json.loads(
        X.to_json(
            orient="records",
            double_precision=15
        )
    )

    # Model warm-up
    model.predict_proba(rows[0])

    # Batch inference
    batch_ms = ms_per_call(
        lambda: model.predict_proba(X)
    )

    # Individual inference
    single_ms = ms_per_call(
        lambda: [
            model.predict_proba(row)
            for row in rows
        ]
    ) / len(rows)

    # API inference
    with TestClient(app) as client:

        # API warm-up
        response = client.post(
            "/predict",
            json=payloads[0],
            headers=headers
        )

        response.raise_for_status()

        api_ms = ms_per_call(
            lambda: [
                client.post(
                    "/predict",
                    json=payload,
                    headers=headers
                ).raise_for_status()
                for payload in payloads
            ]
        ) / len(payloads)

    print("\n========== Timing Comparison ==========")

    print(f"Number of records: {len(X)}")

    print(f"Batch total: {batch_ms:.4f} ms")

    print(
        f"Batch per row: "
        f"{batch_ms / len(X):.4f} ms"
    )

    print(f"Individual inference: {single_ms:.4f} ms per row")

    print(f"API inference: {api_ms:.4f} ms per request")

    print(
        f"API/Batch ratio: "
        f"{api_ms / (batch_ms / len(X)):.2f}x"
    )


if __name__ == "__main__":
    main()