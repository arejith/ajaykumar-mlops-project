import os
import logging
import uuid
import secrets
from dotenv import load_dotenv

import pandas as pd

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict

from src.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY,
    CLASSIFICATION_THRESHOLD
)

from src.model_io import load_model
from src.feature_engineering import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

MODEL_DIR = PROJECT_ROOT / SERVING_MODEL_DIRECTORY
load_dotenv(PROJECT_ROOT / ".env")
STATE = {}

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


@asynccontextmanager
async def lifespan(app):

    STATE["model"] = load_model(
        MODEL_DIR / "model.joblib"
    )

    STATE["version"] = (
        MODEL_DIR / "VERSION"
    ).read_text().strip()

    logger.info(
        f"Loaded model version: {STATE['version']}"
    )

    try:
        yield

    finally:
        STATE.clear()

app = FastAPI(
    title="Fleet Predictive Maintenance API",
    lifespan=lifespan
)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_version": STATE["version"]
    }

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

@app.post("/predict")
def predict(
    item: VehicleTelemetry,
    x_api_key: str | None = Header(default=None)
):

    check_key(x_api_key)

    row = pd.DataFrame(
        [item.model_dump()],
        columns=list(FEATURE_COLUMNS)
    ).fillna(float("nan"))

    model = STATE["model"]

    positive_index = list(model.classes_).index(1)

    probability = float(
        model.predict_proba(row)[0, positive_index]
    )

    prediction = int(
        probability >= CLASSIFICATION_THRESHOLD
    )

    request_id = uuid.uuid4().hex

    logger.info(
        "request_id=%s model_version=%s",
        request_id,
        STATE["version"]
    )

    return {
        "repair_probability": probability,
        "prediction": prediction,
        "model_version": STATE["version"],
        "request_id": request_id
    }