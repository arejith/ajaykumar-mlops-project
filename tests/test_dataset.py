
import pytest
import pandas as pd

import src.dataset as dataset_module

from src.dataset import prepare_dataset

from src.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
    PREDICTION_WINDOW
)


# ==================================================
# SYNTHETIC HISTORICAL DATA
# ==================================================

@pytest.fixture
def synthetic_history():

    vehicles = pd.DataFrame({
        "vehicle_id": ["V001", "V002"],
        "vehicle_type": ["van", "pickup"],
        "make": ["Toyota", "Ford"],
        "model_year": [2018, 2020],
        "depot": ["East", "West"],
        "fuel_type": ["diesel", "gasoline"]
    })

    dates = pd.to_datetime([
        "2025-01-01",
        "2025-01-15",
        "2025-02-01",
        "2025-03-01",
        "2025-04-16",
        "2025-04-17",
        "2025-05-01",
        "2025-05-17",
        "2025-05-18",
        "2025-06-01",
        "2025-06-16",
        "2025-06-17",
        "2025-06-30"
    ])

    rows = []

    for date in dates:

        for vehicle_id in ["V001", "V002"]:

            rows.append({
                "date": date,
                "vehicle_id": vehicle_id,
                "driver_id": "D001",
                "driver_name": "Synthetic Driver",
                "odometer_km": 50000.0,
                "km_today": 100.0,
                "engine_hours_today": 5.0,
                "idle_min": 20.0,
                "avg_speed_kmh": 40.0,
                "harsh_brake_count": 2,
                "harsh_accel_count": 1,
                "max_engine_temp_c": 90.0,
                "min_oil_pressure_kpa": 200.0,
                "min_battery_v": 12.5,
                "min_tire_pressure_kpa": 220.0,
                "fuel_l_per_100km": 10.0,
                "active_fault_codes": 0,
                "cargo_load_pct": 50.0,
                "ambient_temp_c": 20.0,
                "last_service_date": pd.Timestamp(
                    "2024-12-01"
                ),
                "last_service_odometer_km": 45000.0
            })

    telemetry = pd.DataFrame(rows)

    repairs = pd.DataFrame({

        "repair_id": [
            "R001",
            "R002",
            "R003",
            "R004"
        ],

        "vehicle_id": [
            "V001",
            "V001",
            "V002",
            "V002"
        ],

        "repair_date": pd.to_datetime([
            "2025-01-10",
            "2025-05-10",
            "2025-06-10",
            "2025-03-10"
        ]),

        "repair_type": [
            "battery",
            "brakes",
            "cooling",
            "scheduled_service"
        ],

        "planned": ["N", "N", "N", "Y"],

        "cost_usd": [
            300.0, 500.0, 700.0, 200.0
        ],

        "downtime_days": [
            1, 2, 3, 1
        ]
    })

    telemetry_dict = {}

    repairs_dict = {}

    # Reproduce the structure returned by load_history()
    for month in range(1, 7):

        month_id = f"2025-{month:02d}"

        telemetry_dict[month_id] = telemetry[
            telemetry["date"].dt.month == month
        ].copy().reset_index(drop=True)

        repairs_dict[month_id] = repairs[
            repairs["repair_date"].dt.month == month
        ].copy().reset_index(drop=True)

    return vehicles, telemetry_dict, repairs_dict


@pytest.fixture
def mocked_history(
    monkeypatch,
    synthetic_history
):

    def fake_load_history(
        year=2025,
        months=6
    ):

        vehicles, telemetry, repairs = synthetic_history

        return (
            vehicles.copy(deep=True),

            {
                month: df.copy(deep=True)
                for month, df in telemetry.items()
            },

            {
                month: df.copy(deep=True)
                for month, df in repairs.items()
            }
        )

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fake_load_history
    )


@pytest.fixture
def prepared_datasets(mocked_history):

    return prepare_dataset()


# ==================================================
# DATASET PREPARATION
# ==================================================

def test_prepare_dataset_returns_three_splits(
    prepared_datasets
):

    assert isinstance(prepared_datasets, tuple)

    assert len(prepared_datasets) == 3

    for df in prepared_datasets:

        assert isinstance(df, pd.DataFrame)

        assert not df.empty


def test_prepared_dataset_shapes(
    prepared_datasets
):

    train, validation, test = prepared_datasets

    assert train.shape == (10, 23)

    assert validation.shape == (4, 23)

    assert test.shape == (4, 23)


def test_prepared_dataset_columns(
    prepared_datasets
):

    expected_columns = list(
        METADATA_COLUMNS
        + FEATURE_COLUMNS
        + (TARGET_COLUMN,)
    )

    for df in prepared_datasets:

        assert df.columns.tolist() == expected_columns


def test_prepared_dataset_feature_count(
    prepared_datasets
):

    for df in prepared_datasets:

        X = df[list(FEATURE_COLUMNS)]

        assert X.shape[1] == 20


def test_prepared_dataset_binary_targets(
    prepared_datasets
):

    for df in prepared_datasets:

        assert df[TARGET_COLUMN].isin([0, 1]).all()


def test_prepared_dataset_no_unknown_targets(
    prepared_datasets
):

    for df in prepared_datasets:

        assert df[TARGET_COLUMN].notna().all()


# ==================================================
# TARGET CORRECTNESS
# ==================================================

def test_prepared_training_target(
    prepared_datasets
):

    train, _, _ = prepared_datasets

    record = train[
        (train["vehicle_id"] == "V001")
        & (train["date"] == pd.Timestamp("2025-01-01"))
    ]

    assert len(record) == 1

    assert record[TARGET_COLUMN].iloc[0] == 1


def test_prepared_validation_target(
    prepared_datasets
):

    _, validation, _ = prepared_datasets

    record = validation[
        (validation["vehicle_id"] == "V001")
        & (
            validation["date"]
            == pd.Timestamp("2025-05-01")
        )
    ]

    assert len(record) == 1

    assert record[TARGET_COLUMN].iloc[0] == 1


def test_prepared_testing_target(
    prepared_datasets
):

    _, _, test = prepared_datasets

    record = test[
        (test["vehicle_id"] == "V002")
        & (test["date"] == pd.Timestamp("2025-06-01"))
    ]

    assert len(record) == 1

    assert record[TARGET_COLUMN].iloc[0] == 1


def test_planned_repair_does_not_create_positive_target(
    prepared_datasets
):

    train, _, _ = prepared_datasets

    record = train[
        (train["vehicle_id"] == "V002")
        & (train["date"] == pd.Timestamp("2025-03-01"))
    ]

    assert len(record) == 1

    assert record[TARGET_COLUMN].iloc[0] == 0


# ==================================================
# CHRONOLOGICAL VALIDATION
# ==================================================

def test_prepared_dataset_date_boundaries(
    prepared_datasets
):

    train, validation, test = prepared_datasets

    assert train["date"].min() == pd.Timestamp(
        "2025-01-01"
    )

    assert train["date"].max() == pd.Timestamp(
        "2025-04-16"
    )

    assert validation["date"].min() == pd.Timestamp(
        "2025-05-01"
    )

    assert validation["date"].max() == pd.Timestamp(
        "2025-05-17"
    )

    assert test["date"].min() == pd.Timestamp(
        "2025-06-01"
    )

    assert test["date"].max() == pd.Timestamp(
        "2025-06-16"
    )


def test_prepared_dataset_temporal_leakage(
    prepared_datasets
):

    train, validation, test = prepared_datasets

    horizon = pd.Timedelta(
        days=PREDICTION_WINDOW
    )

    assert (
        train["date"].max() + horizon
        < validation["date"].min()
    )

    assert (
        validation["date"].max() + horizon
        < test["date"].min()
    )


def test_prepared_dataset_boundary_exclusion(
    prepared_datasets
):

    combined = pd.concat(prepared_datasets)

    excluded_dates = pd.to_datetime([
        "2025-04-17",
        "2025-05-18",
        "2025-06-17",
        "2025-06-30"
    ])

    assert not combined["date"].isin(
        excluded_dates
    ).any()


def test_prepared_dataset_unique_records(
    prepared_datasets
):

    combined = pd.concat(
        prepared_datasets,
        ignore_index=True
    )

    duplicates = combined.duplicated(
        subset=["vehicle_id", "date"]
    )

    assert not duplicates.any()


# ==================================================
# PRIVACY AND FEATURE VALIDATION
# ==================================================

def test_prepared_dataset_no_pii(
    prepared_datasets
):

    pii_columns = {
        "driver_id",
        "driver_name"
    }

    for df in prepared_datasets:

        assert pii_columns.isdisjoint(df.columns)


def test_prepared_dataset_no_repair_information(
    prepared_datasets
):

    prohibited_columns = {
        "repair_id",
        "repair_date",
        "repair_type",
        "planned",
        "cost_usd",
        "downtime_days"
    }

    for df in prepared_datasets:

        assert prohibited_columns.isdisjoint(
            df.columns
        )


def test_prepared_dataset_no_target_in_features(
    prepared_datasets
):

    for df in prepared_datasets:

        X = df[list(FEATURE_COLUMNS)]

        assert TARGET_COLUMN not in X.columns

        assert "vehicle_id" not in X.columns

        assert "date" not in X.columns


# ==================================================
# REPRODUCIBILITY
# ==================================================

def test_dataset_preparation_reproducibility(
    mocked_history
):

    first = prepare_dataset()

    second = prepare_dataset()

    for first_df, second_df in zip(first, second):

        pd.testing.assert_frame_equal(
            first_df,
            second_df
        )


def test_dataset_preparation_parameters(
    monkeypatch,
    synthetic_history
):

    received = {}

    def fake_load_history(year, months):

        received["year"] = year

        received["months"] = months

        return synthetic_history

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fake_load_history
    )

    prepare_dataset(
        year=2025,
        months=6
    )

    assert received["year"] == 2025

    assert received["months"] == 6


# ==================================================
# VALIDATION FAILURE PROPAGATION
# ==================================================

def test_dataset_preparation_missing_column(
    monkeypatch,
    synthetic_history
):

    vehicles, telemetry, repairs = synthetic_history

    invalid_vehicles = vehicles.drop(
        columns=["fuel_type"]
    )

    def fake_load_history(year, months):

        return (
            invalid_vehicles,
            telemetry,
            repairs
        )

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fake_load_history
    )

    with pytest.raises(ValueError):

        prepare_dataset()


def test_dataset_preparation_invalid_vehicle_reference(
    monkeypatch,
    synthetic_history
):

    vehicles, telemetry, repairs = synthetic_history

    telemetry["2025-01"].loc[
        0, "vehicle_id"
    ] = "V999"

    def fake_load_history(year, months):

        return vehicles, telemetry, repairs

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fake_load_history
    )

    with pytest.raises(ValueError):

        prepare_dataset()


def test_dataset_preparation_conflicting_records(
    monkeypatch,
    synthetic_history
):

    vehicles, telemetry, repairs = synthetic_history

    conflicting_record = (
        telemetry["2025-01"]
        .iloc[[0]]
        .copy()
    )

    conflicting_record["km_today"] = 999.0

    telemetry["2025-01"] = pd.concat(
        [
            telemetry["2025-01"],
            conflicting_record
        ],
        ignore_index=True
    )

    def fake_load_history(year, months):

        return vehicles, telemetry, repairs

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fake_load_history
    )

    with pytest.raises(ValueError):

        prepare_dataset()


def test_dataset_preparation_ingestion_failure(
    monkeypatch
):

    def fake_load_history(year, months):

        raise FileNotFoundError(
            "Historical dataset unavailable"
        )

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fake_load_history
    )

    with pytest.raises(FileNotFoundError):

        prepare_dataset()
