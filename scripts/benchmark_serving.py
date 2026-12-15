
import os
import json
import time
import statistics

from fastapi.testclient import TestClient
from dotenv import load_dotenv

from src.core.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY
)

from src.data_preparation.dataset import prepare_dataset
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.registry.model_io import load_model


load_dotenv(PROJECT_ROOT / ".env")

from serve.app import app


N_RECORDS = 100
REPEATS = 5


def ms_per_call(fn, repeats=1):

    t0 = time.perf_counter()

    for _ in range(repeats):
        fn()

    return ((time.perf_counter() - t0) / repeats) * 1000


def percentile(values, p):

    values = sorted(values)

    index = (len(values) - 1) * p / 100

    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    return (
        values[lower]
        + (values[upper] - values[lower])
        * (index - lower)
    )


def main():

    headers = {
        "X-API-Key": os.environ["API_KEY"]
    }

    serving_directory = (
        PROJECT_ROOT / SERVING_MODEL_DIRECTORY
    )

    # Load exported champion
    model = load_model(
        serving_directory / "model.joblib"
    )

    with open(
        serving_directory / "metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    # Prepare historical validation records
    _, validation_df, _ = prepare_dataset()

    X = validation_df[
        list(FEATURE_COLUMNS)
    ].head(N_RECORDS)

    if X.empty:
        raise ValueError(
            "No validation records available"
        )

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
        lambda: model.predict_proba(X),
        repeats=REPEATS
    )

    batch_per_row = batch_ms / len(X)

    # Individual inference
    single_ms = ms_per_call(
        lambda: [
            model.predict_proba(row)
            for row in rows
        ],
        repeats=REPEATS
    ) / len(rows)

    # API inference
    api_latencies = []

    with TestClient(app) as client:

        # Inspect currently loaded serving model
        response = client.get(
            "/model-info",
            headers=headers
        )

        response.raise_for_status()

        print("\n========== Model Information ==========")

        print(
            json.dumps(
                response.json(),
                indent=4
            )
        )

        # API warm-up
        response = client.post(
            "/predict",
            json=payloads[0],
            headers=headers
        )

        response.raise_for_status()

        start = time.perf_counter()

        for _ in range(REPEATS):

            for payload in payloads:

                t0 = time.perf_counter()

                response = client.post(
                    "/predict",
                    json=payload,
                    headers=headers
                )

                response.raise_for_status()

                api_latencies.append(
                    (time.perf_counter() - t0) * 1000
                )

        total_api_seconds = (
            time.perf_counter() - start
        )

    api_ms = statistics.mean(api_latencies)

    api_median = statistics.median(api_latencies)

    api_p95 = percentile(api_latencies, 95)

    api_p99 = percentile(api_latencies, 99)

    throughput = (
        len(api_latencies) / total_api_seconds
    )

    # Results
    print("\n========== Timing Comparison ==========")

    print(f"Number of records: {len(X)}")
    print(f"Repetitions: {REPEATS}")
    print(f"Total API requests: {len(api_latencies)}")

    print(f"Batch total: {batch_ms:.4f} ms")

    print(
        f"Batch per row: "
        f"{batch_per_row:.4f} ms"
    )

    print(
        f"Individual inference: "
        f"{single_ms:.4f} ms per row"
    )

    print(
        f"API mean latency: "
        f"{api_ms:.4f} ms"
    )

    print(
        f"API median latency: "
        f"{api_median:.4f} ms"
    )

    print(
        f"API P95 latency: "
        f"{api_p95:.4f} ms"
    )

    print(
        f"API P99 latency: "
        f"{api_p99:.4f} ms"
    )

    print(
        f"API throughput: "
        f"{throughput:.2f} requests/sec"
    )

    print(
        f"API/Batch ratio: "
        f"{api_ms / batch_per_row:.2f}x"
    )

    print("\n========== Benchmark Lineage ==========")

    print(json.dumps(metadata, indent=4))


if __name__ == "__main__":
    main()
