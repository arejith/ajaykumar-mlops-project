import numpy as np
import pytest
import pandas as pd

from src.data_preparation.feature_engineering import (
    combine_monthly_datasets,
    merge_vehicle_telemetry,
    generate_target,
    select_features,
    split_dataset,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_COLUMN,
    PREDICTION_WINDOW
)


# ==================================================
# MONTHLY DATASET COMBINATION
# ==================================================

def test_combine_monthly_datasets():

    monthly_data = {
        "2025-01": pd.DataFrame({
            "vehicle_id": ["V001", "V002"]
        }),
        "2025-02": pd.DataFrame({
            "vehicle_id": ["V003"]
        })
    }

    result = combine_monthly_datasets(monthly_data)

    assert len(result) == 3

    assert result["vehicle_id"].tolist() == [
        "V001", "V002", "V003"
    ]

    assert result.index.tolist() == [0, 1, 2]


def test_combine_empty_dictionary():

    with pytest.raises(ValueError):
        combine_monthly_datasets({})


# ==================================================
# VEHICLE TELEMETRY MERGING
# ==================================================

def test_merge_vehicle_telemetry():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001", "V001", "V002"],
        "km_today": [100, 200, 300]
    })

    vehicles = pd.DataFrame({
        "vehicle_id": ["V001", "V002"],
        "vehicle_type": ["van", "pickup"]
    })

    result = merge_vehicle_telemetry(
        telemetry,
        vehicles
    )

    assert len(result) == len(telemetry)

    assert result["vehicle_type"].tolist() == [
        "van", "van", "pickup"
    ]

    assert result["km_today"].tolist() == [
        100, 200, 300
    ]


def test_merge_duplicate_vehicle_ids():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001"],
        "km_today": [100]
    })

    vehicles = pd.DataFrame({
        "vehicle_id": ["V001", "V001"],
        "vehicle_type": ["van", "pickup"]
    })

    with pytest.raises(pd.errors.MergeError):

        merge_vehicle_telemetry(
            telemetry,
            vehicles
        )


# ==================================================
# TARGET GENERATION
# ==================================================

@pytest.mark.parametrize(
    "repair_date, planned, expected",
    [
        ("2025-01-01", "N", 0),
        ("2025-01-02", "N", 1),
        ("2025-01-15", "N", 1),
        ("2025-01-16", "N", 0),
        ("2025-01-10", "Y", 0),
        ("2024-12-31", "N", 0)
    ]
)
def test_generate_target(
    repair_date,
    planned,
    expected
):

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001"],
        "date": pd.to_datetime(["2025-01-01"])
    })

    repairs = pd.DataFrame({
        "vehicle_id": ["V001"],
        "repair_date": pd.to_datetime([repair_date]),
        "planned": [planned]
    })

    result = generate_target(
        telemetry,
        repairs,
        observation_end="2025-01-31"
    )

    assert result[TARGET_COLUMN].iloc[0] == expected


def test_incomplete_prediction_window():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001", "V001"],
        "date": pd.to_datetime([
            "2025-06-16",
            "2025-06-17"
        ])
    })

    repairs = pd.DataFrame({
        "vehicle_id": ["V001"],
        "repair_date": pd.to_datetime([
            "2025-06-25"
        ]),
        "planned": ["N"]
    })

    result = generate_target(
        telemetry,
        repairs,
        observation_end="2025-06-30"
    )

    assert result[TARGET_COLUMN].iloc[0] == 1

    assert pd.isna(
        result[TARGET_COLUMN].iloc[1]
    )


def test_target_vehicle_isolation():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001", "V002"],
        "date": pd.to_datetime([
            "2025-01-01",
            "2025-01-01"
        ])
    })

    repairs = pd.DataFrame({
        "vehicle_id": ["V001"],
        "repair_date": pd.to_datetime([
            "2025-01-10"
        ]),
        "planned": ["N"]
    })

    result = generate_target(
        telemetry,
        repairs,
        observation_end="2025-01-31"
    )

    assert result[TARGET_COLUMN].tolist() == [1, 0]


def test_target_no_repairs():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001"],
        "date": pd.to_datetime(["2025-01-01"])
    })

    repairs = pd.DataFrame({
        "vehicle_id": pd.Series(dtype=str),
        "repair_date": pd.Series(dtype="datetime64[ns]"),
        "planned": pd.Series(dtype=str)
    })

    result = generate_target(
        telemetry,
        repairs,
        observation_end="2025-01-31"
    )

    assert result[TARGET_COLUMN].iloc[0] == 0


def test_target_multiple_repairs():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001"],
        "date": pd.to_datetime(["2025-01-01"])
    })

    repairs = pd.DataFrame({
        "vehicle_id": ["V001"] * 4,
        "repair_date": pd.to_datetime([
            "2025-01-25",
            "2025-01-10",
            "2025-01-01",
            "2025-01-05"
        ]),
        "planned": ["N", "N", "N", "Y"]
    })

    result = generate_target(
        telemetry,
        repairs,
        observation_end="2025-01-31"
    )

    assert result[TARGET_COLUMN].iloc[0] == 1


def test_target_preserves_original_dataframe():

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001"],
        "date": pd.to_datetime(["2025-01-01"])
    })

    repairs = pd.DataFrame({
        "vehicle_id": ["V001"],
        "repair_date": pd.to_datetime(["2025-01-10"]),
        "planned": ["N"]
    })

    original = telemetry.copy(deep=True)

    result = generate_target(
        telemetry,
        repairs,
        observation_end="2025-01-31"
    )

    pd.testing.assert_frame_equal(
        telemetry,
        original
    )

    assert len(result) == len(telemetry)

    assert TARGET_COLUMN not in telemetry.columns


# ==================================================
# FEATURE SELECTION
# ==================================================

@pytest.fixture
def labeled_dataset():

    data = {
        column: [1.0, 2.0]
        for column in NUMERICAL_FEATURES
    }

    data.update({
        "vehicle_type": ["van", "pickup"],
        "make": ["Toyota", "Ford"],
        "depot": ["East", "West"],
        "fuel_type": ["diesel", "gasoline"],

        "vehicle_id": ["V001", "V002"],

        "date": pd.to_datetime([
            "2025-01-01",
            "2025-01-02"
        ]),

        TARGET_COLUMN: [0, 1],

        # Sensitive and unwanted columns
        "driver_id": ["D001", "D002"],
        "driver_name": ["Driver A", "Driver B"],

        "last_service_date": pd.to_datetime([
            "2024-12-01",
            "2024-12-15"
        ]),

        "last_service_odometer_km": [
            10000, 20000
        ],

        # Future information
        "future_repair_cost": [500, 1000],
        "future_repair_date": pd.to_datetime([
            "2025-01-05",
            "2025-01-15"
        ])
    })

    return pd.DataFrame(data)


def test_select_features(labeled_dataset):

    result = select_features(labeled_dataset)

    expected_columns = (
        METADATA_COLUMNS
        + FEATURE_COLUMNS
        + (TARGET_COLUMN,)
    )

    assert result.columns.tolist() == list(
        expected_columns
    )

    assert result.shape == (2, 23)

    assert len(NUMERICAL_FEATURES) == 16

    assert len(CATEGORICAL_FEATURES) == 4

    assert len(FEATURE_COLUMNS) == 20


def test_feature_selection_prevents_leakage(
    labeled_dataset
):

    result = select_features(labeled_dataset)

    excluded_columns = {
        "driver_id",
        "driver_name",
        "future_repair_cost",
        "future_repair_date",
        "last_service_date",
        "last_service_odometer_km"
    }

    assert excluded_columns.isdisjoint(
        result.columns
    )

    assert TARGET_COLUMN not in FEATURE_COLUMNS

    assert "vehicle_id" not in FEATURE_COLUMNS

    assert "date" not in FEATURE_COLUMNS


def test_select_features_missing_column(
    labeled_dataset
):

    df = labeled_dataset.drop(
        columns=["odometer_km"]
    )

    with pytest.raises(ValueError):
        select_features(df)


def test_select_features_preserves_values(
    labeled_dataset
):

    result = select_features(labeled_dataset)

    expected = labeled_dataset[
        list(
            METADATA_COLUMNS
            + FEATURE_COLUMNS
            + (TARGET_COLUMN,)
        )
    ]

    pd.testing.assert_frame_equal(
        result,
        expected
    )


def test_future_information_does_not_change_features(
    labeled_dataset
):

    original_features = select_features(
        labeled_dataset
    )[list(FEATURE_COLUMNS)]

    modified = labeled_dataset.copy()

    modified["future_repair_cost"] = [
        999999, 888888
    ]

    modified["future_repair_date"] = pd.to_datetime([
        "2026-01-01",
        "2026-02-01"
    ])

    modified[TARGET_COLUMN] = [1, 0]

    modified_features = select_features(
        modified
    )[list(FEATURE_COLUMNS)]

    pd.testing.assert_frame_equal(
        original_features,
        modified_features
    )


# ==================================================
# CHRONOLOGICAL SPLITTING
# ==================================================

@pytest.fixture
def chronological_dataset():

    return pd.DataFrame({

        "vehicle_id": ["V001"] * 8,

        "date": pd.to_datetime([
            "2025-01-01",
            "2025-04-16",
            "2025-04-17",
            "2025-05-01",
            "2025-05-17",
            "2025-05-18",
            "2025-06-01",
            "2025-06-17"
        ]),

        TARGET_COLUMN: pd.array(
            [0, 1, 0, 1, 0, 1, 0, pd.NA],
            dtype="Int64"
        )
    })


def test_chronological_splitting(
    chronological_dataset
):

    train, validation, test = split_dataset(
        chronological_dataset
    )

    assert len(train) == 2

    assert len(validation) == 2

    assert len(test) == 1


def test_temporal_leakage_prevention(
    chronological_dataset
):

    train, validation, test = split_dataset(
        chronological_dataset
    )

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


def test_unknown_targets_excluded(
    chronological_dataset
):

    splits = split_dataset(
        chronological_dataset
    )

    for df in splits:

        assert df[TARGET_COLUMN].notna().all()


def test_invalid_split_dates(
    chronological_dataset
):

    with pytest.raises(ValueError):

        split_dataset(
            chronological_dataset,
            validation_start="2025-06-01",
            test_start="2025-05-01"
        )


def test_empty_dataset_split(
    chronological_dataset
):

    with pytest.raises(ValueError):

        split_dataset(
            chronological_dataset,
            validation_start="2026-05-01",
            test_start="2026-06-01"
        )


def test_invalid_prediction_window(
    chronological_dataset
):

    with pytest.raises(ValueError):

        split_dataset(
            chronological_dataset,
            prediction_window=0
        )


def test_boundary_records_excluded(
    chronological_dataset
):

    train, validation, test = split_dataset(
        chronological_dataset
    )

    combined = pd.concat([
        train,
        validation,
        test
    ])

    excluded_dates = pd.to_datetime([
        "2025-04-17",
        "2025-05-18",
        "2025-06-17"
    ])

    assert not combined["date"].isin(
        excluded_dates
    ).any()


def test_splits_do_not_overlap(
    chronological_dataset
):

    train, validation, test = split_dataset(
        chronological_dataset
    )

    train_indices = set(train.index)
    validation_indices = set(validation.index)
    test_indices = set(test.index)

    assert train_indices.isdisjoint(
        validation_indices
    )

    assert train_indices.isdisjoint(
        test_indices
    )

    assert validation_indices.isdisjoint(
        test_indices
    )

# ==========================================
# UNLABELLED FEATURE SELECTION TESTS
# ==========================================

@pytest.fixture
def unlabelled_features_df():

    data = {
        column: [1.0, 2.0, 3.0]
        for column in NUMERICAL_FEATURES
    }

    for column in CATEGORICAL_FEATURES:

        data[column] = ["category"] * 3

    data["vehicle_id"] = [
        "V001", "V002", "V003"
    ]

    data["date"] = pd.to_datetime([
        "2025-07-01",
        "2025-07-02",
        "2025-07-03"
    ])

    return pd.DataFrame(data)


def test_select_features_without_target(
    unlabelled_features_df
):

    result = select_features(
        unlabelled_features_df,
        include_target=False
    )

    assert result.shape == (3, 22)

    assert TARGET_COLUMN not in result.columns


def test_unlabelled_feature_column_order(
    unlabelled_features_df
):

    result = select_features(
        unlabelled_features_df,
        include_target=False
    )

    expected = (
        ["vehicle_id", "date"]
        + list(FEATURE_COLUMNS)
    )

    assert list(result.columns) == expected


def test_default_selection_requires_target(
    unlabelled_features_df
):

    with pytest.raises(ValueError):

        select_features(
            unlabelled_features_df
        )


def test_unlabelled_selection_removes_target(
    unlabelled_features_df
):

    unlabelled_features_df[TARGET_COLUMN] = [
        0, 1, 0
    ]

    result = select_features(
        unlabelled_features_df,
        include_target=False
    )

    assert TARGET_COLUMN not in result.columns


def test_unlabelled_selection_missing_feature(
    unlabelled_features_df
):

    invalid_df = unlabelled_features_df.drop(
        columns=[NUMERICAL_FEATURES[0]]
    )

    with pytest.raises(ValueError):

        select_features(
            invalid_df,
            include_target=False
        )


def test_unlabelled_selection_missing_metadata(
    unlabelled_features_df
):

    invalid_df = unlabelled_features_df.drop(
        columns=["vehicle_id"]
    )

    with pytest.raises(ValueError):

        select_features(
            invalid_df,
            include_target=False
        )


def test_unlabelled_selection_excludes_pii(
    unlabelled_features_df
):

    unlabelled_features_df["driver_id"] = "D001"

    unlabelled_features_df["driver_name"] = (
        "Synthetic Driver"
    )

    result = select_features(
        unlabelled_features_df,
        include_target=False
    )

    assert "driver_id" not in result.columns

    assert "driver_name" not in result.columns


def test_unlabelled_selection_preserves_missing_values(
    unlabelled_features_df
):

    column = NUMERICAL_FEATURES[0]

    unlabelled_features_df.loc[0, column] = np.nan

    result = select_features(
        unlabelled_features_df,
        include_target=False
    )

    assert result[column].isna().sum() == 1


def test_unlabelled_selection_does_not_modify_input(
    unlabelled_features_df
):

    original = unlabelled_features_df.copy(deep=True)

    result = select_features(
        unlabelled_features_df,
        include_target=False
    )

    result.loc[0, NUMERICAL_FEATURES[0]] = 999

    pd.testing.assert_frame_equal(
        unlabelled_features_df,
        original
    )
# ==========================================
# PRODUCTION TWO-WAY SPLITTING TESTS
# ==========================================

@pytest.fixture
def production_split_data():

    return pd.DataFrame({

        "vehicle_id": ["V001"] * 9,

        "date": pd.to_datetime([
            "2025-08-01",
            "2025-08-10",
            "2025-08-17",
            "2025-08-18",
            "2025-08-31",
            "2025-09-01",
            "2025-09-10",
            "2025-09-16",
            "2025-09-17"
        ]),

        TARGET_COLUMN: pd.array(
            [0, 1, 0, 1, 0, 1, 0, 1, pd.NA],
            dtype="Int64"
        )
    })


def test_production_split_returns_two_datasets(
    production_split_data
):

    result = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    assert isinstance(result, tuple)

    assert len(result) == 2


def test_production_split_training_records(
    production_split_data
):

    train_df, _ = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    assert len(train_df) == 3

    assert train_df["date"].max() == pd.Timestamp(
        "2025-08-17"
    )


def test_production_split_evaluation_records(
    production_split_data
):

    _, evaluation_df = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    assert len(evaluation_df) == 3

    assert evaluation_df["date"].min() == pd.Timestamp(
        "2025-09-01"
    )

    assert evaluation_df["date"].max() == pd.Timestamp(
        "2025-09-16"
    )


def test_production_split_no_target_leakage(
    production_split_data
):

    train_df, evaluation_df = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    assert (
        train_df["date"].max()
        + pd.Timedelta(days=PREDICTION_WINDOW)
        < evaluation_df["date"].min()
    )


def test_production_split_purges_boundary_records(
    production_split_data
):

    train_df, evaluation_df = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    combined = pd.concat([
        train_df,
        evaluation_df
    ])

    purged_dates = pd.to_datetime([
        "2025-08-18",
        "2025-08-31"
    ])

    assert not combined["date"].isin(
        purged_dates
    ).any()


def test_production_split_excludes_unknown_targets(
    production_split_data
):

    train_df, evaluation_df = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    combined = pd.concat([
        train_df,
        evaluation_df
    ])

    assert combined[TARGET_COLUMN].notna().all()

    assert pd.Timestamp(
        "2025-09-17"
    ) not in combined["date"].values


def test_production_split_preserves_input(
    production_split_data
):

    original = production_split_data.copy(
        deep=True
    )

    split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    pd.testing.assert_frame_equal(
        production_split_data,
        original
    )


def test_production_split_no_overlapping_records(
    production_split_data
):

    train_df, evaluation_df = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    assert set(
        train_df.index
    ).isdisjoint(
        evaluation_df.index
    )


@pytest.mark.parametrize(
    "validation_start",
    [
        "2025-08-01",
        "2025-10-01"
    ]
)
def test_production_split_empty_dataset(
    production_split_data,
    validation_start
):

    with pytest.raises(
        ValueError,
        match="One or more dataset splits are empty"
    ):

        split_dataset(
            production_split_data,
            validation_start=validation_start,
            test_start=None
        )


@pytest.mark.parametrize(
    "prediction_window",
    [0, -1, -14]
)
def test_production_split_invalid_prediction_window(
    production_split_data,
    prediction_window
):

    with pytest.raises(
        ValueError,
        match="Invalid prediction window"
    ):

        split_dataset(
            production_split_data,
            validation_start="2025-09-01",
            test_start=None,
            prediction_window=prediction_window
        )


def test_production_split_custom_prediction_window(
    production_split_data
):

    train_df, evaluation_df = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None,
        prediction_window=7
    )

    assert train_df["date"].max() == pd.Timestamp(
        "2025-08-18"
    )

    assert len(evaluation_df) == 3

    assert (
        train_df["date"].max()
        + pd.Timedelta(days=7)
        < evaluation_df["date"].min()
    )


@pytest.mark.parametrize(
    "validation_start",
    [
        None,
        "NaT",
        "invalid-date"
    ]
)
def test_production_split_invalid_date(
    production_split_data,
    validation_start
):

    with pytest.raises(ValueError):

        split_dataset(
            production_split_data,
            validation_start=validation_start,
            test_start=None
        )


def test_production_split_reproducibility(
    production_split_data
):

    first = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    second = split_dataset(
        production_split_data,
        validation_start="2025-09-01",
        test_start=None
    )

    for first_df, second_df in zip(
        first,
        second
    ):

        pd.testing.assert_frame_equal(
            first_df,
            second_df
        )