import logging

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

import numpy as np
import pandas as pd

from src.feature_engineering import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

logger = logging.getLogger(__name__)


def build_preprocessing_pipeline() -> ColumnTransformer:

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                list(NUMERICAL_FEATURES)
            ),
            (
                "categorical",
                categorical_pipeline,
                list(CATEGORICAL_FEATURES)
            )
        ],
        remainder="drop"
    )

    logger.info(
        "Preprocessing pipeline created successfully"
    )

    return preprocessor

if __name__ == "__main__":

    from src.ingestion import load_history
    from src.preprocessing import preprocess_dataset
    from src.checks import validate_dataset

    from src.feature_engineering import (
        combine_monthly_datasets,
        merge_vehicle_telemetry,
        generate_target,
        select_features,
        split_dataset,
        FEATURE_COLUMNS,
        TARGET_COLUMN
    )

    logging.basicConfig(level=logging.INFO)

    # STEP 1: Load historical data
    vehicles, telemetry_dict, repairs_dict = load_history()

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

    # STEP 4: Preprocess and validate repairs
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

    # STEP 5: Combine monthly datasets
    combined_telemetry = combine_monthly_datasets(
        clean_telemetry_dict
    )

    combined_repairs = combine_monthly_datasets(
        clean_repairs_dict
    )

    # STEP 6: Cross-month validation
    validate_dataset(
        combined_telemetry,
        "telemetry",
        ref_df=clean_vehicles,
        strict=True
    )

    validate_dataset(
        combined_repairs,
        "repairs",
        ref_df=clean_vehicles,
        strict=True
    )

    # STEP 7: Merge datasets
    merged_df = merge_vehicle_telemetry(
        combined_telemetry,
        clean_vehicles
    )

    # STEP 8: Generate target
    labeled_df = generate_target(
        merged_df,
        combined_repairs,
        observation_end="2025-06-30"
    )

    # STEP 9: Select features
    selected_df = select_features(labeled_df)

    # STEP 10: Chronological splitting
    train_df, validation_df, test_df = split_dataset(
        selected_df
    )

    # STEP 11: Separate features and targets
    X_train = train_df[list(FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].astype(int)

    X_validation = validation_df[list(FEATURE_COLUMNS)]
    y_validation = validation_df[TARGET_COLUMN].astype(int)

    X_test = test_df[list(FEATURE_COLUMNS)]
    y_test = test_df[TARGET_COLUMN].astype(int)

    print("\n========== Original Dataset Shapes ==========")

    print("Training:", X_train.shape)
    print("Validation:", X_validation.shape)
    print("Testing:", X_test.shape)

    # STEP 12: Build preprocessing pipeline
    preprocessor = build_preprocessing_pipeline()

    # STEP 13: Fit exclusively on training data
    X_train_transformed = preprocessor.fit_transform(
        X_train
    )

    # Retrieve fitted preprocessing components
    numerical_pipeline = (
        preprocessor.named_transformers_["numerical"]
    )

    imputer = numerical_pipeline.named_steps["imputer"]

    scaler = numerical_pipeline.named_steps["scaler"]

    encoder = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    # Preserve fitted statistics
    original_medians = imputer.statistics_.copy()
    original_means = scaler.mean_.copy()
    original_variances = scaler.var_.copy()

    original_categories = [
        categories.copy()
        for categories in encoder.categories_
    ]

    # STEP 14: Transform validation and testing datasets
    X_validation_transformed = preprocessor.transform(
        X_validation
    )

    X_test_transformed = preprocessor.transform(
        X_test
    )

    print("\n========== Transformed Dataset Shapes ==========")

    print("Training:", X_train_transformed.shape)
    print("Validation:", X_validation_transformed.shape)
    print("Testing:", X_test_transformed.shape)

    # STEP 15: Inspect learned preprocessing values
    print("\n========== Learned Training Medians ==========")

    print(
        pd.Series(
            imputer.statistics_,
            index=NUMERICAL_FEATURES
        )
    )

    print("\n========== Learned Training Means ==========")

    print(
        pd.Series(
            scaler.mean_,
            index=NUMERICAL_FEATURES
        )
    )

    print("\n========== Learned Categories ==========")

    for column, categories in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_
    ):

        print(f"{column}: {categories}")

    print("\n========== Transformed Feature Names ==========")

    print(preprocessor.get_feature_names_out())

    print("\n========== Missing Values After Transformation ==========")

    print(
        "Training:",
        np.isnan(X_train_transformed).sum()
    )

    print(
        "Validation:",
        np.isnan(X_validation_transformed).sum()
    )

    print(
        "Testing:",
        np.isnan(X_test_transformed).sum()
    )

    # STEP 16: Integration assertions

    # Verify row preservation
    assert len(X_train_transformed) == len(y_train)

    assert len(X_validation_transformed) == len(y_validation)

    assert len(X_test_transformed) == len(y_test)

    # Verify consistent feature dimensions
    assert (
        X_train_transformed.shape[1]
        == X_validation_transformed.shape[1]
        == X_test_transformed.shape[1]
    )

    # Verify no NaN or infinity
    assert np.isfinite(X_train_transformed).all()

    assert np.isfinite(X_validation_transformed).all()

    assert np.isfinite(X_test_transformed).all()

    # Verify medians were learned from training data
    expected_medians = (
        X_train[list(NUMERICAL_FEATURES)]
        .median()
        .to_numpy(dtype=float)
    )

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians
    )

    # Verify numerical training features are centered
    np.testing.assert_allclose(
        X_train_transformed[
            :, :len(NUMERICAL_FEATURES)
        ].mean(axis=0),
        0,
        atol=1e-10
    )

    # Verify validation and testing did not modify
    # fitted preprocessing statistics
    np.testing.assert_array_equal(
        original_medians,
        imputer.statistics_
    )

    np.testing.assert_array_equal(
        original_means,
        scaler.mean_
    )

    np.testing.assert_array_equal(
        original_variances,
        scaler.var_
    )

    for original, current in zip(
        original_categories,
        encoder.categories_
    ):

        np.testing.assert_array_equal(
            original,
            current
        )

    print("\n========== Integration Test Results ==========")

    print("All historical preprocessing pipeline tests passed.")