import logging
import pandas as pd

from src.ingestion import load_history
from src.preprocessing import preprocess_dataset
from src.checks import validate_dataset

from src.feature_engineering import (
    combine_monthly_datasets,
    merge_vehicle_telemetry,
    generate_target,
    select_features,
    split_dataset
)

from src.config import (
    HISTORY_YEAR,
    HISTORY_MONTHS,
    OBESERVATION_END,
    VALIDATION_START,
    TEST_START
)

logger = logging.getLogger(__name__)


# ==========================================
# SHARED FEATURE PREPARATION
# ==========================================

def prepare_features(
    vehicles: pd.DataFrame,
    telemetry_dict: dict[str, pd.DataFrame],
    repairs_dict: dict[str, pd.DataFrame] | None = None,
    observation_end: str | None = None,
    include_target: bool = True
) -> pd.DataFrame:

    logger.info(
        f"Starting feature preparation | "
        f"Include target: {include_target}"
    )

    # STEP 1: Validate preparation arguments

    if include_target:

        if repairs_dict is None:

            raise ValueError(
                "Repair data is required for "
                "target generation"
            )

        if observation_end is None:

            raise ValueError(
                "Observation end is required for "
                "target generation"
            )

    # STEP 2: Preprocess and validate vehicles

    clean_vehicles = preprocess_dataset(
        vehicles,
        "vehicles"
    )

    validate_dataset(
        clean_vehicles,
        "vehicles",
        strict=True
    )

    # STEP 3: Preprocess and validate telemetry

    clean_telemetry_dict = {}

    for month_id, df in telemetry_dict.items():

        clean_df = preprocess_dataset(
            df,
            "telemetry"
        )

        validate_dataset(
            clean_df,
            "telemetry",
            ref_df=clean_vehicles,
            strict=True
        )

        clean_telemetry_dict[month_id] = clean_df

    # STEP 4: Combine monthly telemetry

    combined_telemetry = combine_monthly_datasets(
        clean_telemetry_dict
    )

    validate_dataset(
        combined_telemetry,
        "telemetry",
        ref_df=clean_vehicles,
        strict=True
    )

    if combined_telemetry.empty:

        raise ValueError(
            "Telemetry dataset is empty"
        )

    # STEP 5: Merge vehicle and telemetry data

    merged_df = merge_vehicle_telemetry(
        combined_telemetry,
        clean_vehicles
    )

    # STEP 6: Generate targets only when required

    if include_target:

        clean_repairs_dict = {}

        for month_id, df in repairs_dict.items():

            clean_df = preprocess_dataset(
                df,
                "repairs"
            )

            validate_dataset(
                clean_df,
                "repairs",
                ref_df=clean_vehicles,
                strict=True
            )

            clean_repairs_dict[month_id] = clean_df

        combined_repairs = combine_monthly_datasets(
            clean_repairs_dict
        )

        validate_dataset(
            combined_repairs,
            "repairs",
            ref_df=clean_vehicles,
            strict=True
        )

        merged_df = generate_target(
            merged_df,
            combined_repairs,
            observation_end=observation_end
        )

    # STEP 7: Select required features

    selected_df = select_features(
        merged_df,
        include_target=include_target
    )

    logger.info(
        f"Feature preparation completed | "
        f"Records: {len(selected_df)} | "
        f"Columns: {len(selected_df.columns)} | "
        f"Include target: {include_target}"
    )

    return selected_df

# ==========================================
# HISTORICAL DATASET PREPARATION
# ==========================================

def prepare_dataset(
    year: int = HISTORY_YEAR,
    months: int = HISTORY_MONTHS,
    observation_end: str = OBESERVATION_END,
    validation_start: str = VALIDATION_START,
    test_start: str = TEST_START
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    logger.info("Starting historical dataset preparation")

    # STEP 1: Load historical datasets

    vehicles, telemetry_dict, repairs_dict = load_history(
        year=year,
        months=months
    )

    # STEP 2: Reuse shared feature preparation

    selected_df = prepare_features(
        vehicles=vehicles,
        telemetry_dict=telemetry_dict,
        repairs_dict=repairs_dict,
        observation_end=observation_end
    )

    # STEP 3: Chronological splitting

    train_df, validation_df, test_df = split_dataset(
        selected_df,
        validation_start=validation_start,
        test_start=test_start
    )

    logger.info(
        f"Dataset preparation completed | "
        f"Training: {len(train_df)} | "
        f"Validation: {len(validation_df)} | "
        f"Testing: {len(test_df)}"
    )

    return train_df, validation_df, test_df


# ==========================================
# MANUAL VERIFICATION
# ==========================================

if __name__ == "__main__":

    from src.feature_engineering import (
        TARGET_COLUMN,
        FEATURE_COLUMNS,
        PREDICTION_WINDOW
    )

    logging.basicConfig(level=logging.INFO)

    train_df, validation_df, test_df = prepare_dataset()

    print("\n========== Prepared Datasets ==========")

    datasets = {
        "Training": train_df,
        "Validation": validation_df,
        "Testing": test_df
    }

    for name, df in datasets.items():

        print(f"\n{name} dataset:")
        print("Shape:", df.shape)
        print("Start date:", df["date"].min())
        print("End date:", df["date"].max())

        print("\nTarget distribution:")
        print(df[TARGET_COLUMN].value_counts())

        assert not df.empty

        assert df[TARGET_COLUMN].notna().all()

        assert df[TARGET_COLUMN].isin([0, 1]).all()

        assert set(FEATURE_COLUMNS).issubset(df.columns)

    # Verify chronological separation

    assert (
        train_df["date"].max()
        + pd.Timedelta(days=PREDICTION_WINDOW)
        < validation_df["date"].min()
    )

    assert (
        validation_df["date"].max()
        + pd.Timedelta(days=PREDICTION_WINDOW)
        < test_df["date"].min()
    )

    # Verify expected historical dataset shapes

    assert train_df.shape == (15070, 23)

    assert validation_df.shape == (2388, 23)

    assert test_df.shape == (2206, 23)

    print("\nAll dataset preparation checks passed.")