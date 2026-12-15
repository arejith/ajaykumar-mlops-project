from unittest.mock import Mock
import pytest
import pandas as pd

import src.data_preparation.dataset as dataset_module

from src.data_preparation.dataset import prepare_dataset

from src.data_preparation.feature_engineering import (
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

# ==================================================
# SHARED FEATURE PREPARATION TESTS
# ==================================================

@pytest.fixture
def prepared_features(synthetic_history):

    vehicles, telemetry, repairs = synthetic_history

    return dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry,
        repairs_dict=repairs,
        observation_end="2025-06-30"
    )


def test_prepare_features_returns_dataframe(prepared_features):

    assert isinstance(prepared_features, pd.DataFrame)

    assert not prepared_features.empty


def test_prepare_features_shape(prepared_features):

    assert prepared_features.shape == (26, 23)


def test_prepare_features_columns(prepared_features):

    expected_columns = list(
        METADATA_COLUMNS
        + FEATURE_COLUMNS
        + (TARGET_COLUMN,)
    )

    assert prepared_features.columns.tolist() == expected_columns


def test_prepare_features_preserves_all_observations(
    prepared_features,
    synthetic_history
):

    _, telemetry, _ = synthetic_history

    expected_count = sum(
        len(df) for df in telemetry.values()
    )

    assert len(prepared_features) == expected_count


def test_prepare_features_preserves_immature_targets(
    prepared_features
):

    observation_end = pd.Timestamp("2025-06-30")

    incomplete_window = (
        prepared_features["date"]
        + pd.Timedelta(days=PREDICTION_WINDOW)
        > observation_end
    )

    immature_records = prepared_features[
        incomplete_window
    ]

    assert len(immature_records) == 4

    assert immature_records[TARGET_COLUMN].isna().all()


def test_prepare_features_mature_targets(prepared_features):

    observation_end = pd.Timestamp("2025-06-30")

    complete_window = (
        prepared_features["date"]
        + pd.Timedelta(days=PREDICTION_WINDOW)
        <= observation_end
    )

    mature_records = prepared_features[
        complete_window
    ]

    assert len(mature_records) == 22

    assert mature_records[TARGET_COLUMN].notna().all()

    assert mature_records[TARGET_COLUMN].isin([0, 1]).all()


def test_prepare_features_preserves_split_boundary_records(
    prepared_features
):

    boundary_dates = pd.to_datetime([
        "2025-04-17",
        "2025-05-18"
    ])

    records = prepared_features[
        prepared_features["date"].isin(boundary_dates)
    ]

    assert len(records) == 4


def test_prepare_features_no_historical_ingestion(
    monkeypatch,
    synthetic_history
):

    def fail_load_history(*args, **kwargs):

        pytest.fail(
            "prepare_features must not load historical data"
        )

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        fail_load_history
    )

    vehicles, telemetry, repairs = synthetic_history

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry,
        repairs_dict=repairs,
        observation_end="2025-06-30"
    )

    assert not result.empty


def test_prepare_features_no_chronological_splitting(
    monkeypatch,
    synthetic_history
):

    def fail_split_dataset(*args, **kwargs):

        pytest.fail(
            "prepare_features must not split datasets"
        )

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        fail_split_dataset
    )

    vehicles, telemetry, repairs = synthetic_history

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry,
        repairs_dict=repairs,
        observation_end="2025-06-30"
    )

    assert len(result) == 26


# ==================================================
# SHARED FEATURE VALIDATION TESTS
# ==================================================

def test_prepare_features_invalid_vehicle_schema(
    synthetic_history
):

    vehicles, telemetry, repairs = synthetic_history

    vehicles = vehicles.drop(columns=["fuel_type"])

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=telemetry,
            repairs_dict=repairs,
            observation_end="2025-06-30"
        )


def test_prepare_features_invalid_vehicle_reference(
    synthetic_history
):

    vehicles, telemetry, repairs = synthetic_history

    telemetry["2025-01"].loc[
        0, "vehicle_id"
    ] = "V999"

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=telemetry,
            repairs_dict=repairs,
            observation_end="2025-06-30"
        )


def test_prepare_features_unexpected_column(
    synthetic_history
):

    vehicles, telemetry, repairs = synthetic_history

    telemetry["2025-01"]["unexpected_column"] = "unknown"

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=telemetry,
            repairs_dict=repairs,
            observation_end="2025-06-30"
        )


# ==================================================
# PRIVACY TESTS
# ==================================================

def test_prepare_features_no_pii(prepared_features):

    prohibited_columns = {
        "driver_id",
        "driver_name"
    }

    assert prohibited_columns.isdisjoint(
        prepared_features.columns
    )


def test_prepare_features_no_repair_information(
    prepared_features
):

    prohibited_columns = {
        "repair_id",
        "repair_date",
        "repair_type",
        "planned",
        "cost_usd",
        "downtime_days"
    }

    assert prohibited_columns.isdisjoint(
        prepared_features.columns
    )


# ==================================================
# HISTORICAL DELEGATION TEST
# ==================================================

def test_prepare_dataset_reuses_prepare_features(
    monkeypatch,
    mocked_history
):

    original_prepare_features = (
        dataset_module.prepare_features
    )

    received = {}

    def tracked_prepare_features(
        vehicles,
        telemetry_dict,
        repairs_dict,
        observation_end
    ):

        received["calls"] = received.get("calls", 0) + 1

        received["observation_end"] = observation_end

        return original_prepare_features(
            vehicles=vehicles,
            telemetry_dict=telemetry_dict,
            repairs_dict=repairs_dict,
            observation_end=observation_end
        )

    monkeypatch.setattr(
        dataset_module,
        "prepare_features",
        tracked_prepare_features
    )

    train, validation, test = prepare_dataset()

    assert received["calls"] == 1

    assert pd.Timestamp(
        received["observation_end"]
    ) == pd.Timestamp("2025-06-30")

    assert train.shape == (10, 23)

    assert validation.shape == (4, 23)

    assert test.shape == (4, 23)

# ==========================================
# UNLABELLED PRODUCTION DATASET TESTS
# ==========================================

def test_prepare_unlabelled_features(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    expected_rows = sum(
        len(df)
        for df in telemetry_dict.values()
    )

    assert result.shape == (
        expected_rows,
        22
    )

    assert TARGET_COLUMN not in result.columns


def test_unlabelled_features_column_order(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    expected = (
        ["vehicle_id", "date"]
        + list(FEATURE_COLUMNS)
    )

    assert list(result.columns) == expected


def test_prepare_single_month_features(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    month_id = next(iter(telemetry_dict))

    current_telemetry = telemetry_dict[month_id]

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict={
            month_id: current_telemetry
        },
        include_target=False
    )

    assert len(result) == len(current_telemetry)

    assert result.shape[1] == 22

    assert (
        result["date"].dt.to_period("M").astype(str)
        == month_id
    ).all()


def test_unlabelled_features_no_target_generation(
    synthetic_history,
    monkeypatch
):

    vehicles, telemetry_dict, _ = synthetic_history

    target_mock = Mock(
        side_effect=AssertionError(
            "Target generation should not be called"
        )
    )

    monkeypatch.setattr(
        dataset_module,
        "generate_target",
        target_mock
    )

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    assert not result.empty

    target_mock.assert_not_called()


def test_unlabelled_features_no_history_loading(
    synthetic_history,
    monkeypatch
):

    vehicles, telemetry_dict, _ = synthetic_history

    history_mock = Mock(
        side_effect=AssertionError(
            "Historical data should not be loaded"
        )
    )

    monkeypatch.setattr(
        dataset_module,
        "load_history",
        history_mock
    )

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    assert not result.empty

    history_mock.assert_not_called()


def test_unlabelled_features_no_dataset_splitting(
    synthetic_history,
    monkeypatch
):

    vehicles, telemetry_dict, _ = synthetic_history

    split_mock = Mock(
        side_effect=AssertionError(
            "Dataset splitting should not be called"
        )
    )

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        split_mock
    )

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    assert not result.empty

    split_mock.assert_not_called()


def test_unlabelled_features_no_repair_preprocessing(
    synthetic_history,
    monkeypatch
):

    vehicles, telemetry_dict, repairs_dict = (
        synthetic_history
    )

    preprocess_mock = Mock(
        wraps=dataset_module.preprocess_dataset
    )

    monkeypatch.setattr(
        dataset_module,
        "preprocess_dataset",
        preprocess_mock
    )

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        repairs_dict=repairs_dict,
        include_target=False
    )

    assert not result.empty

    processed_types = [
        call.args[1]
        for call in preprocess_mock.call_args_list
    ]

    assert "vehicles" in processed_types

    assert "telemetry" in processed_types

    assert "repairs" not in processed_types


def test_unlabelled_features_excludes_pii(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    result = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    assert "driver_id" not in result.columns

    assert "driver_name" not in result.columns


def test_unlabelled_features_match_labelled_features(
    synthetic_history
):

    vehicles, telemetry_dict, repairs_dict = (
        synthetic_history
    )

    labelled = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        repairs_dict=repairs_dict,
        observation_end="2025-06-30",
        include_target=True
    )

    unlabelled = dataset_module.prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        include_target=False
    )

    expected = labelled.drop(
        columns=[TARGET_COLUMN]
    )

    pd.testing.assert_frame_equal(
        unlabelled,
        expected
    )


def test_labelled_features_requires_repairs(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    with pytest.raises(
        ValueError,
        match="Repair data is required"
    ):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=telemetry_dict,
            observation_end="2025-06-30",
            include_target=True
        )


def test_labelled_features_requires_observation_end(
    synthetic_history
):

    vehicles, telemetry_dict, repairs_dict = (
        synthetic_history
    )

    with pytest.raises(
        ValueError,
        match="Observation end is required"
    ):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=telemetry_dict,
            repairs_dict=repairs_dict,
            include_target=True
        )


def test_unlabelled_features_invalid_schema(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    invalid_telemetry = {
        month_id: df.drop(
            columns=["km_today"]
        )
        for month_id, df in telemetry_dict.items()
    }

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=invalid_telemetry,
            include_target=False
        )


def test_unlabelled_features_invalid_vehicle_reference(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    invalid_telemetry = {
        month_id: df.assign(
            vehicle_id="UNKNOWN"
        )
        for month_id, df in telemetry_dict.items()
    }

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=invalid_telemetry,
            include_target=False
        )


def test_unlabelled_features_empty_telemetry(
    synthetic_history
):

    vehicles, telemetry_dict, _ = synthetic_history

    empty_telemetry = {
        month_id: df.iloc[0:0].copy()
        for month_id, df in telemetry_dict.items()
    }

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict=empty_telemetry,
            include_target=False
        )


def test_unlabelled_features_empty_month_dictionary(
    synthetic_history
):

    vehicles, _, _ = synthetic_history

    with pytest.raises(ValueError):

        dataset_module.prepare_features(
            vehicles=vehicles,
            telemetry_dict={},
            include_target=False
        )

# ==========================================
# PRODUCTION DATASET PREPARATION TESTS
# ==========================================

@pytest.fixture
def synthetic_production(synthetic_history):

    vehicles, historical_telemetry, historical_repairs = (
        synthetic_history
    )

    telemetry_dict = historical_telemetry.copy()

    repairs_dict = historical_repairs.copy()

    template = (
        historical_telemetry["2025-01"]
        .iloc[[0]]
        .copy()
    )

    production_rows = []

    for date in pd.to_datetime([
        "2025-07-01",
        "2025-07-05",
        "2025-07-10",
        "2025-07-17",
        "2025-07-18",
        "2025-07-31"
    ]):

        for vehicle_id in ["V001", "V002"]:

            row = template.copy()

            row["vehicle_id"] = vehicle_id

            row["date"] = date

            production_rows.append(row)

    telemetry_dict["2025-07"] = pd.concat(
        production_rows,
        ignore_index=True
    )

    repair = (
        historical_repairs["2025-01"]
        .iloc[[0]]
        .copy()
    )

    repair["repair_id"] = "R900"

    repair["vehicle_id"] = "V001"

    repair["repair_date"] = pd.Timestamp(
        "2025-07-12"
    )

    repair["planned"] = "N"

    repairs_dict["2025-07"] = repair.reset_index(
        drop=True
    )

    return vehicles, telemetry_dict, repairs_dict


@pytest.fixture
def mocked_production(
    monkeypatch,
    synthetic_production
):

    loader = Mock(
        return_value=synthetic_production
    )

    monkeypatch.setattr(
        dataset_module,
        "load_accepted_dataset",
        loader
    )

    return loader


@pytest.fixture
def prepared_production(mocked_production):

    return dataset_module.prepare_production_dataset(
        through_period="2025-07"
    )


# ==========================================
# BASIC DATASET PREPARATION
# ==========================================

def test_prepare_production_returns_two_datasets(
    prepared_production
):

    assert isinstance(
        prepared_production,
        tuple
    )

    assert len(prepared_production) == 2


def test_prepare_production_datasets_nonempty(
    prepared_production
):

    train_df, evaluation_df = prepared_production

    assert not train_df.empty

    assert not evaluation_df.empty


def test_prepare_production_feature_schema(
    prepared_production
):

    train_df, evaluation_df = prepared_production

    expected_columns = list(
        METADATA_COLUMNS
        + FEATURE_COLUMNS
        + (TARGET_COLUMN,)
    )

    assert list(train_df.columns) == expected_columns

    assert list(
        evaluation_df.columns
    ) == expected_columns


def test_prepare_production_no_pii(
    prepared_production
):

    prohibited_columns = {
        "driver_id",
        "driver_name"
    }

    for df in prepared_production:

        assert prohibited_columns.isdisjoint(
            df.columns
        )


# ==========================================
# TEMPORAL LEAKAGE PREVENTION
# ==========================================

def test_prepare_production_chronological_separation(
    prepared_production
):

    train_df, evaluation_df = prepared_production

    assert (
        train_df["date"].max()
        + pd.Timedelta(days=PREDICTION_WINDOW)
        < evaluation_df["date"].min()
    )


def test_prepare_production_training_cutoff(
    prepared_production
):

    train_df, _ = prepared_production

    assert train_df["date"].max() <= pd.Timestamp(
        "2025-06-16"
    )


def test_prepare_production_evaluation_start(
    prepared_production
):

    _, evaluation_df = prepared_production

    assert evaluation_df["date"].min() == pd.Timestamp(
        "2025-07-01"
    )


def test_prepare_production_last_mature_date(
    prepared_production
):

    _, evaluation_df = prepared_production

    assert evaluation_df["date"].max() == pd.Timestamp(
        "2025-07-17"
    )


def test_prepare_production_excludes_immature_records(
    prepared_production
):

    _, evaluation_df = prepared_production

    immature_dates = pd.to_datetime([
        "2025-07-18",
        "2025-07-31"
    ])

    assert not evaluation_df["date"].isin(
        immature_dates
    ).any()


def test_prepare_production_evaluation_month(
    prepared_production
):

    _, evaluation_df = prepared_production

    assert (
        evaluation_df["date"]
        .dt.to_period("M")
        .astype(str)
        == "2025-07"
    ).all()


# ==========================================
# TARGET VALIDATION
# ==========================================

def test_prepare_production_no_unknown_targets(
    prepared_production
):

    for df in prepared_production:

        assert df[TARGET_COLUMN].notna().all()


def test_prepare_production_binary_targets(
    prepared_production
):

    for df in prepared_production:

        assert df[TARGET_COLUMN].isin(
            [0, 1]
        ).all()


def test_prepare_production_both_target_classes(
    prepared_production
):

    for df in prepared_production:

        assert set(
            df[TARGET_COLUMN].unique()
        ) == {0, 1}


def test_prepare_production_positive_target(
    prepared_production
):

    _, evaluation_df = prepared_production

    record = evaluation_df[
        (
            evaluation_df["vehicle_id"]
            == "V001"
        )
        & (
            evaluation_df["date"]
            == pd.Timestamp("2025-07-01")
        )
    ]

    assert len(record) == 1

    assert record[TARGET_COLUMN].iloc[0] == 1


def test_prepare_production_negative_target(
    prepared_production
):

    _, evaluation_df = prepared_production

    record = evaluation_df[
        (
            evaluation_df["vehicle_id"]
            == "V002"
        )
        & (
            evaluation_df["date"]
            == pd.Timestamp("2025-07-01")
        )
    ]

    assert len(record) == 1

    assert record[TARGET_COLUMN].iloc[0] == 0


@pytest.mark.parametrize(
    "dataset_name",
    ["Training", "Evaluation"]
)
@pytest.mark.parametrize(
    "target_value",
    [0, 1]
)
def test_prepare_production_single_class_rejected(
    monkeypatch,
    mocked_production,
    dataset_name,
    target_value
):

    train_df = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-05-01",
            "2025-05-02"
        ]),
        TARGET_COLUMN: [0, 1]
    })

    evaluation_df = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-07-01",
            "2025-07-02"
        ]),
        TARGET_COLUMN: [0, 1]
    })

    if dataset_name == "Training":

        train_df[TARGET_COLUMN] = target_value

    else:

        evaluation_df[TARGET_COLUMN] = target_value

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        Mock(
            return_value=(
                train_df,
                evaluation_df
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            f"{dataset_name} dataset must contain "
            "both target classes"
        )
    ):

        dataset_module.prepare_production_dataset(
            through_period="2025-07"
        )


@pytest.mark.parametrize(
    "invalid_target,expected_error",
    [
        (pd.NA, "contains unknown targets"),
        (2, "contains invalid targets"),
        (-1, "contains invalid targets")
    ]
)
def test_prepare_production_invalid_targets(
    monkeypatch,
    mocked_production,
    invalid_target,
    expected_error
):

    train_df = pd.DataFrame({

        "date": pd.to_datetime([
            "2025-05-01",
            "2025-05-02",
            "2025-05-03"
        ]),

        TARGET_COLUMN: [
            0,
            1,
            invalid_target
        ]
    })

    evaluation_df = pd.DataFrame({

        "date": pd.to_datetime([
            "2025-07-01",
            "2025-07-02"
        ]),

        TARGET_COLUMN: [0, 1]
    })

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        Mock(
            return_value=(
                train_df,
                evaluation_df
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=expected_error
    ):

        dataset_module.prepare_production_dataset(
            through_period="2025-07"
        )


# ==========================================
# FUNCTION DELEGATION TESTS
# ==========================================

def test_prepare_production_loader_arguments(
    mocked_production,
    tmp_path
):

    history_dir = tmp_path / "history"

    accepted_dir = tmp_path / "accepted"

    manifest_path = tmp_path / "manifest.json"

    dataset_module.prepare_production_dataset(
        through_period="2025-07",
        history_year=2025,
        history_months=6,
        history_dir=history_dir,
        accepted_dir=accepted_dir,
        manifest_path=manifest_path
    )

    mocked_production.assert_called_once_with(
        through_period="2025-07",
        history_year=2025,
        history_months=6,
        history_dir=history_dir,
        accepted_dir=accepted_dir,
        manifest_path=manifest_path
    )


def test_prepare_production_reuses_prepare_features(
    monkeypatch,
    mocked_production,
    synthetic_production
):

    original = dataset_module.prepare_features

    tracked = Mock(
        wraps=original
    )

    monkeypatch.setattr(
        dataset_module,
        "prepare_features",
        tracked
    )

    dataset_module.prepare_production_dataset(
        through_period="2025-07"
    )

    tracked.assert_called_once()

    arguments = tracked.call_args.kwargs

    vehicles, telemetry, repairs = (
        synthetic_production
    )

    assert arguments["vehicles"] is vehicles

    assert arguments["telemetry_dict"] is telemetry

    assert arguments["repairs_dict"] is repairs

    assert arguments["observation_end"] == (
        "2025-07-31"
    )

    assert arguments["include_target"] is True


def test_prepare_production_reuses_split_dataset(
    monkeypatch,
    mocked_production
):

    original = dataset_module.split_dataset

    tracked = Mock(
        wraps=original
    )

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        tracked
    )

    dataset_module.prepare_production_dataset(
        through_period="2025-07"
    )

    tracked.assert_called_once()

    arguments = tracked.call_args.kwargs

    assert arguments["validation_start"] == (
        "2025-07-01"
    )

    assert arguments["test_start"] is None

    assert arguments["prediction_window"] == (
        PREDICTION_WINDOW
    )


# ==========================================
# OBSERVATION PERIOD TESTS
# ==========================================

@pytest.mark.parametrize(
    "period,expected_end,expected_start",
    [
        (
            "2025-07",
            "2025-07-31",
            "2025-07-01"
        ),
        (
            "2025-09",
            "2025-09-30",
            "2025-09-01"
        ),
        (
            "2026-02",
            "2026-02-28",
            "2026-02-01"
        ),
        (
            "2028-02",
            "2028-02-29",
            "2028-02-01"
        )
    ]
)
def test_prepare_production_calendar_boundaries(
    monkeypatch,
    mocked_production,
    period,
    expected_end,
    expected_start
):

    train_df = pd.DataFrame({

        "date": pd.to_datetime([
            "2025-05-01",
            "2025-05-02"
        ]),

        TARGET_COLUMN: [0, 1]
    })

    evaluation_df = pd.DataFrame({

        "date": pd.to_datetime([
            f"{period}-01",
            f"{period}-02"
        ]),

        TARGET_COLUMN: [0, 1]
    })

    feature_mock = Mock(
        return_value=pd.DataFrame()
    )

    split_mock = Mock(
        return_value=(
            train_df,
            evaluation_df
        )
    )

    monkeypatch.setattr(
        dataset_module,
        "prepare_features",
        feature_mock
    )

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        split_mock
    )

    dataset_module.prepare_production_dataset(
        through_period=period
    )

    assert (
        feature_mock.call_args.kwargs[
            "observation_end"
        ]
        == expected_end
    )

    assert (
        split_mock.call_args.kwargs[
            "validation_start"
        ]
        == expected_start
    )


# ==========================================
# INVALID PERIOD TESTS
# ==========================================

@pytest.mark.parametrize(
    "period",
    [
        "2025-01",
        "2025-05",
        "2025-06"
    ]
)
def test_prepare_production_rejects_historical_period(
    mocked_production,
    period
):

    with pytest.raises(
        ValueError,
        match="Production period must follow"
    ):

        dataset_module.prepare_production_dataset(
            through_period=period
        )

    mocked_production.assert_not_called()


@pytest.mark.parametrize(
    "period",
    [
        None,
        "",
        "2025-7",
        "2025-13",
        "../invalid"
    ]
)
def test_prepare_production_invalid_period(
    mocked_production,
    period
):

    with pytest.raises(ValueError):

        dataset_module.prepare_production_dataset(
            through_period=period
        )

    mocked_production.assert_not_called()


# ==========================================
# FAILURE PROPAGATION TESTS
# ==========================================

def test_prepare_production_missing_coverage(
    monkeypatch
):

    loader = Mock(
        side_effect=ValueError(
            "Missing accepted production months"
        )
    )

    feature_mock = Mock()

    monkeypatch.setattr(
        dataset_module,
        "load_accepted_dataset",
        loader
    )

    monkeypatch.setattr(
        dataset_module,
        "prepare_features",
        feature_mock
    )

    with pytest.raises(
        ValueError,
        match="Missing accepted production months"
    ):

        dataset_module.prepare_production_dataset(
            through_period="2025-07"
        )

    feature_mock.assert_not_called()


def test_prepare_production_archive_integrity_failure(
    monkeypatch
):

    loader = Mock(
        side_effect=RuntimeError(
            "Archived batch integrity check failed"
        )
    )

    monkeypatch.setattr(
        dataset_module,
        "load_accepted_dataset",
        loader
    )

    with pytest.raises(
        RuntimeError,
        match="Archived batch integrity check failed"
    ):

        dataset_module.prepare_production_dataset(
            through_period="2025-07"
        )


def test_prepare_production_feature_failure(
    monkeypatch,
    mocked_production
):

    feature_mock = Mock(
        side_effect=ValueError(
            "Feature validation failed"
        )
    )

    split_mock = Mock()

    monkeypatch.setattr(
        dataset_module,
        "prepare_features",
        feature_mock
    )

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        split_mock
    )

    with pytest.raises(
        ValueError,
        match="Feature validation failed"
    ):

        dataset_module.prepare_production_dataset(
            through_period="2025-07"
        )

    split_mock.assert_not_called()


def test_prepare_production_split_failure(
    monkeypatch,
    mocked_production
):

    monkeypatch.setattr(
        dataset_module,
        "split_dataset",
        Mock(
            side_effect=ValueError(
                "One or more dataset splits are empty"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match="One or more dataset splits are empty"
    ):

        dataset_module.prepare_production_dataset(
            through_period="2025-07"
        )


# ==========================================
# REPRODUCIBILITY TEST
# ==========================================

def test_prepare_production_reproducibility(
    mocked_production
):

    first = dataset_module.prepare_production_dataset(
        through_period="2025-07"
    )

    second = dataset_module.prepare_production_dataset(
        through_period="2025-07"
    )

    for first_df, second_df in zip(
        first,
        second
    ):

        pd.testing.assert_frame_equal(
            first_df,
            second_df
        )