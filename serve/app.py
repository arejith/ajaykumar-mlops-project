import os
import logging
import uuid
import secrets
import json
import hashlib

from time import perf_counter
from dotenv import load_dotenv

import pandas as pd

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator
)

from src.core.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY
)

from src.data_validation.checks import TELEMETRY_RANGES
from src.registry.model_io import load_model
from src.data_preparation.feature_engineering import FEATURE_COLUMNS


logger = logging.getLogger(__name__)

MODEL_DIR = PROJECT_ROOT / SERVING_MODEL_DIRECTORY

load_dotenv(PROJECT_ROOT / ".env")

STATE = {}


# ============================================================
# INPUT SCHEMA
# ============================================================

class VehicleTelemetry(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    odometer_km: float
    km_today: float
    engine_hours_today: float
    idle_min: float
    avg_speed_kmh: float

    harsh_brake_count: int
    harsh_accel_count: int

    max_engine_temp_c: float | None
    min_oil_pressure_kpa: float | None
    min_battery_v: float | None
    min_tire_pressure_kpa: float | None
    fuel_l_per_100km: float | None

    active_fault_codes: int
    cargo_load_pct: float
    ambient_temp_c: float
    model_year: int

    vehicle_type: Literal[
        "pickup", "box_truck", "van"
    ]

    make: Literal[
        "Toyota", "Isuzu", "Ford", "Freightliner",
        "Mercedes", "Chevrolet", "Ram", "Hino"
    ]

    depot: Literal[
        "East", "West", "South", "North"
    ]

    fuel_type: Literal[
        "gasoline", "diesel", "hybrid"
    ]

    # Numerical range validation
    @field_validator("*")
    @classmethod
    def validate_numerical_ranges(cls, value, info):

        column = info.field_name

        if value is None:
            return value

        if column in TELEMETRY_RANGES:

            minimum, maximum = TELEMETRY_RANGES[column]

            if not minimum <= value <= maximum:

                raise ValueError(
                    f"{column} must be between "
                    f"{minimum} and {maximum}"
                )

        return value


# ============================================================
# APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app):

    model_path = MODEL_DIR / "model.joblib"

    version_path = MODEL_DIR / "VERSION"

    metadata_path = MODEL_DIR / "metadata.json"

    # Load model version
    version = version_path.read_text().strip()

    # Load model metadata
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    # Verify model version consistency
    if version != metadata["model_version"]:

        logger.error(
            "Model version does not match metadata"
        )

        raise RuntimeError(
            "Model version does not match metadata"
        )

    # Calculate artifact checksum
    with model_path.open("rb") as file:

        actual_hash = hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()

    # Verify artifact integrity
    if actual_hash != metadata["artifact_sha256"]:

        logger.error(
            "Model artifact checksum mismatch"
        )

        raise RuntimeError(
            "Model artifact checksum mismatch"
        )

    # Verify classification threshold
    threshold = float(
        metadata["classification_threshold"]
    )

    if not 0 <= threshold <= 1:

        logger.error(
            "Invalid classification threshold"
        )

        raise RuntimeError(
            "Invalid classification threshold"
        )

    # Load verified model
    model = load_model(model_path)

    # Verify positive target class
    if 1 not in model.classes_:

        raise RuntimeError(
            "Model does not contain positive target class"
        )

    # Store model and metadata in memory
    STATE["model"] = model

    STATE["version"] = version

    STATE["metadata"] = metadata

    STATE["threshold"] = threshold

    STATE["positive_index"] = list(
        model.classes_
    ).index(1)

    logger.info(
        "Model artifact checksum verified successfully"
    )

    logger.info(
        "Loaded model | Name: %s | Version: %s | Run ID: %s",
        metadata["model_name"],
        version,
        metadata["run_id"]
    )

    try:

        yield

    finally:

        STATE.clear()

        logger.info(
            "Serving application shutdown completed"
        )


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Fleet Predictive Maintenance API",
    description=(
        "Predicts the probability of an unplanned "
        "vehicle repair within the next 14 days "
        "using an exported registered MLflow model."
    ),
    lifespan=lifespan
)

@app.get("/", include_in_schema=False)
def dashboard():

    return FileResponse(
        PROJECT_ROOT / "serve" / "dashboard.html",
        media_type="text/html"
    )

# ============================================================
# AUTHENTICATION
# ============================================================

def check_key(x_api_key: str | None) -> None:

    expected = os.environ.get("API_KEY")

    if (
        not expected
        or not x_api_key
        or not secrets.compare_digest(x_api_key, expected)
    ):

        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_version": STATE["version"]
    }


# ============================================================
# MODEL INFORMATION ENDPOINT
# ============================================================

@app.get("/model-info")
def model_info(
    x_api_key: str | None = Header(default=None)
):

    check_key(x_api_key)

    metadata = STATE["metadata"]

    return {
        "model_name": metadata["model_name"],
        "model_version": STATE["version"],
        "model_alias_at_export": metadata["model_alias"],
        "run_id": metadata["run_id"],
        "classification_threshold": STATE["threshold"],
        "artifact_sha256": metadata["artifact_sha256"],
        "artifact_integrity_verified": True,
        "exported_at": metadata["exported_at"],
        "prediction_horizon_days": 14,
        "data_hash": metadata.get("data_hash"),
        "training_git_commit": metadata.get("training_git_commit"),
    }


# ============================================================
# PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict(
    item: VehicleTelemetry,
    x_api_key: str | None = Header(default=None)
):

    # Verify API key
    check_key(x_api_key)

    start_time = perf_counter()

    # Convert validated input to DataFrame
    row = pd.DataFrame(
        [item.model_dump()],
        columns=list(FEATURE_COLUMNS)
    ).fillna(float("nan"))

    # Retrieve loaded model
    model = STATE["model"]

    positive_index = STATE["positive_index"]

    # Generate repair probability
    probability = float(
        model.predict_proba(row)[0, positive_index]
    )

    # Generate classification
    prediction = int(
        probability >= STATE["threshold"]
    )

    # Generate unique request identifier
    request_id = uuid.uuid4().hex

    # Calculate inference duration
    inference_ms = (
        perf_counter() - start_time
    ) * 1000

    metadata = STATE["metadata"]

    # Log prediction metadata without raw input values
    logger.info(
        "request_id=%s model_version=%s "
        "run_id=%s inference_ms=%.4f",
        request_id,
        STATE["version"],
        metadata["run_id"],
        inference_ms
    )

    # Return prediction and model traceability
    return {
        "repair_probability": probability,
        "prediction": prediction,
        "prediction_horizon_days": 14,
        "model_name": metadata["model_name"],
        "model_version": STATE["version"],
        "model_alias_at_export": metadata["model_alias"],
        "run_id": metadata["run_id"],
        "classification_threshold": STATE["threshold"],
        "inference_ms": round(inference_ms, 4),
        "request_id": request_id,
        "data_hash": metadata.get("data_hash"),
        "training_git_commit": metadata.get("training_git_commit"),
    }