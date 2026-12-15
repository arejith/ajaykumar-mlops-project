import logging
import pandas as pd
import numpy as np
from src.data_validation.checks import check_dataframe
from src.core.config import TARGET_COLUMN,PREDICTION_WINDOW, VALIDATION_START, TEST_START

logger = logging.getLogger(__name__)

NUMERICAL_FEATURES = (
    "odometer_km",
    "km_today",
    "engine_hours_today",
    "idle_min",
    "avg_speed_kmh",
    "harsh_brake_count",
    "harsh_accel_count",
    "max_engine_temp_c",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km",
    "active_fault_codes",
    "cargo_load_pct",
    "ambient_temp_c",
    "model_year"
)

CATEGORICAL_FEATURES = (
    "vehicle_type",
    "make",
    "depot",
    "fuel_type"
)

METADATA_COLUMNS = (
    "vehicle_id",
    "date"
)

FEATURE_COLUMNS = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)

def combine_monthly_datasets(monthly_data: dict[str:pd.DataFrame]) -> pd.DataFrame:

    if not monthly_data:
        logger.error("No monthly data provided")
        raise ValueError("Expected a dict of 'key: Dataframe' ")

    for month_id, df in monthly_data.items():
        check_dataframe(df)

        logger.info(f"Monthly dataset: {month_id} | "
                    f"Records: {len(df)} rows")

    combined_df = pd.concat(monthly_data.values(),ignore_index=True)

    logger.info(f"Completed Monthly dataset combination | "
                f"Months : {len(monthly_data)} | "
                f"Combined rows : {len(combined_df)} rows")

    return combined_df

def merge_vehicle_telemetry(
        telemetry_df: pd.DataFrame,
        vehicle_df: pd.DataFrame) -> pd.DataFrame:

    check_dataframe(telemetry_df)
    check_dataframe(vehicle_df)

    original_count = len(telemetry_df)

    merged_df = pd.merge(
        telemetry_df,
        vehicle_df,
        on='vehicle_id',
        how = "left",
        validate="many_to_one"
    )

    logger.info (
        f"Vehicle Telemetry merge completed | "
        f"Original records: {original_count} | "
        f"Merged records: {len(merged_df)} | "
        f"Total_columns: {len(merged_df.columns)}"
    )

    return merged_df

def generate_target(
        telemetry_df: pd.DataFrame,
        repairs_df: pd.DataFrame,
        observation_end:str | pd.Timestamp,
        prediction_window : int = PREDICTION_WINDOW) -> pd.DataFrame:

    check_dataframe(telemetry_df)
    check_dataframe(repairs_df)

    df = telemetry_df.copy()

    observation_end = pd.Timestamp(observation_end)

    unplanned_repairs = repairs_df[repairs_df["planned"] == "N"]

    repair_dates_by_vehicle = {
        vehicle_id : group["repair_date"]
        .sort_values()
        .to_numpy(dtype="datetime64[ns]")

        for vehicle_id,group in unplanned_repairs.groupby("vehicle_id")
    }

    df[TARGET_COLUMN] = pd.Series(
        0,
        index=df.index,
        dtype = "Int64"
    )

    for vehicle_id, group in df.groupby("vehicle_id"):

        if vehicle_id not in  repair_dates_by_vehicle:
            continue

        repair_dates = repair_dates_by_vehicle[vehicle_id]

        telemetry_dates = group["date"].to_numpy(
            dtype="datetime64[ns]"
        )

        positions = np.searchsorted(
            repair_dates,
            telemetry_dates,
            side = "right"
        )

        valid_positions = positions < len(repair_dates)
        valid_indices = group.index[valid_positions]

        next_repair_dates = repair_dates[
            positions[valid_positions]
        ]

        days_until_repair = (
            next_repair_dates
            - telemetry_dates[valid_positions]
        ) / np.timedelta64(1, "D")

        df.loc[valid_indices, TARGET_COLUMN] = (
            days_until_repair <= prediction_window
        ).astype(int)

    # Exclude records without sufficient future observation
    incomplete_window = (
        df["date"] + pd.Timedelta(days=prediction_window)
        > observation_end
    )

    df.loc[incomplete_window, TARGET_COLUMN] = pd.NA

    logger.info(
        f"Target generation completed | "
        f"Positive records: {(df[TARGET_COLUMN] == 1).sum()} | "
        f"Negative records: {(df[TARGET_COLUMN] == 0).sum()} | "
        f"Unknown targets: {df[TARGET_COLUMN].isna().sum()}"
    )

    return df

def select_features(
    df: pd.DataFrame,
    include_target: bool = True
) -> pd.DataFrame:

    check_dataframe(df)

    required_columns = (
        METADATA_COLUMNS
        + FEATURE_COLUMNS
    )

    if include_target:

        required_columns += (TARGET_COLUMN,)

    missing_columns = (
        set(required_columns)
        - set(df.columns)
    )

    if missing_columns:

        logger.error(
            f"Missing required feature columns: "
            f"{missing_columns}"
        )

        raise ValueError(
            f"Missing required feature columns: "
            f"{missing_columns}"
        )

    selected_df = df[
        list(required_columns)
    ].copy()

    logger.info(
        f"Feature selection completed | "
        f"Numerical features: {len(NUMERICAL_FEATURES)} | "
        f"Categorical features: {len(CATEGORICAL_FEATURES)} | "
        f"Include target: {include_target} | "
        f"Dataset shape: {selected_df.shape}"
    )

    return selected_df

def split_dataset(
    df: pd.DataFrame,
    validation_start: str = VALIDATION_START,
    test_start: str | None = TEST_START,
    prediction_window: int = PREDICTION_WINDOW
) -> (
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
    | tuple[pd.DataFrame, pd.DataFrame]
):

    check_dataframe(df)

    validation_start = pd.Timestamp(validation_start)

    if pd.isna(validation_start):

        raise ValueError(
            "Invalid chronological split dates"
        )

    if test_start is not None:

        test_start = pd.Timestamp(test_start)

        if (
            pd.isna(test_start)
            or validation_start >= test_start
        ):

            raise ValueError(
                "Invalid chronological split dates"
            )

    if prediction_window <= 0:

        raise ValueError(
            "Invalid prediction window"
        )

    # Exclude unknown targets

    df = df.dropna(
        subset=[TARGET_COLUMN]
    )

    # Calculate prediction window ending dates

    window_end = (
        df["date"]
        + pd.Timedelta(
            days=prediction_window
        )
    )

    # Training dataset

    train_df = df[
        window_end < validation_start
    ].copy()

    # ==========================================
    # PRODUCTION TWO-WAY SPLITTING
    # ==========================================

    if test_start is None:

        evaluation_df = df[
            df["date"] >= validation_start
        ].copy()

        if train_df.empty or evaluation_df.empty:

            raise ValueError(
                "One or more dataset splits are empty"
            )

        excluded_count = (
            len(df)
            - len(train_df)
            - len(evaluation_df)
        )

        logger.info(
            f"Production chronological splitting completed | "
            f"Training records: {len(train_df)} | "
            f"Evaluation records: {len(evaluation_df)} | "
            f"Excluded boundary records: {excluded_count}"
        )

        return train_df, evaluation_df

    # ==========================================
    # HISTORICAL THREE-WAY SPLITTING
    # ==========================================

    validation_df = df[
        (df["date"] >= validation_start)
        & (window_end < test_start)
    ].copy()

    test_df = df[
        df["date"] >= test_start
    ].copy()

    if (
        train_df.empty
        or validation_df.empty
        or test_df.empty
    ):

        raise ValueError(
            "One or more dataset splits are empty"
        )

    excluded_count = (
        len(df)
        - len(train_df)
        - len(validation_df)
        - len(test_df)
    )

    logger.info(
        f"Chronological splitting completed | "
        f"Training records: {len(train_df)} | "
        f"Validation records: {len(validation_df)} | "
        f"Testing records: {len(test_df)} | "
        f"Excluded boundary records: {excluded_count}"
    )

    return train_df, validation_df, test_df