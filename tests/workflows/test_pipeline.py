
import pytest
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from src.workflows.pipeline import build_preprocessing_pipeline

from src.data_preparation.feature_engineering import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COLUMN
)


# ==================================================
# SYNTHETIC DATA FIXTURES
# ==================================================

@pytest.fixture
def training_data():

    data = {
        column: [10.0, 20.0, 30.0, 40.0]
        for column in NUMERICAL_FEATURES
    }

    data["max_engine_temp_c"] = [
        80.0, 90.0, np.nan, 100.0
    ]

    data.update({
        "vehicle_type": [
            "van", "pickup", "box_truck", "van"
        ],
        "make": [
            "Toyota", "Ford", "Toyota", "Ford"
        ],
        "depot": [
            "East", "West", "North", "East"
        ],
        "fuel_type": [
            "diesel", "gasoline", "diesel", "hybrid"
        ]
    })

    return pd.DataFrame(data)


@pytest.fixture
def validation_data(training_data):

    data = training_data.iloc[:2].copy()

    # Unseen category
    data.loc[0, "make"] = "Unknown_make"

    # Missing numerical value
    data.loc[1, "max_engine_temp_c"] = np.nan

    # Significantly different numerical value
    data.loc[0, "odometer_km"] = 10000.0

    return data


@pytest.fixture
def fitted_preprocessor(training_data):

    preprocessor = build_preprocessing_pipeline()

    preprocessor.fit(training_data)

    return preprocessor


# ==================================================
# PIPELINE CONSTRUCTION
# ==================================================

def test_pipeline_initialization():

    preprocessor = build_preprocessing_pipeline()

    assert isinstance(
        preprocessor,
        ColumnTransformer
    )


def test_pipeline_components():

    preprocessor = build_preprocessing_pipeline()

    numerical_pipeline = (
        preprocessor.transformers[0][1]
    )

    categorical_pipeline = (
        preprocessor.transformers[1][1]
    )

    assert isinstance(numerical_pipeline, Pipeline)

    assert isinstance(categorical_pipeline, Pipeline)

    assert "imputer" in numerical_pipeline.named_steps

    assert "scaler" in numerical_pipeline.named_steps

    assert "encoder" in categorical_pipeline.named_steps


def test_unfitted_pipeline_cannot_transform(
    training_data
):

    preprocessor = build_preprocessing_pipeline()

    with pytest.raises(NotFittedError):

        preprocessor.transform(training_data)


def test_pipeline_instances_are_independent():

    first = build_preprocessing_pipeline()

    second = build_preprocessing_pipeline()

    assert first is not second


# ==================================================
# NUMERICAL PREPROCESSING
# ==================================================

def test_median_imputation(
    fitted_preprocessor
):

    imputer = (
        fitted_preprocessor
        .named_transformers_["numerical"]
        .named_steps["imputer"]
    )

    temperature_index = list(
        NUMERICAL_FEATURES
    ).index("max_engine_temp_c")

    assert (
        imputer.statistics_[temperature_index]
        == 90.0
    )


def test_imputation_learned_from_training_data(
    training_data,
    fitted_preprocessor
):

    imputer = (
        fitted_preprocessor
        .named_transformers_["numerical"]
        .named_steps["imputer"]
    )

    expected_medians = (
        training_data[list(NUMERICAL_FEATURES)]
        .median()
        .to_numpy(dtype=float)
    )

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians
    )


def test_missing_values_are_imputed(
    validation_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        validation_data
    )

    assert not np.isnan(transformed).any()


def test_numerical_scaling_mean(
    training_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        training_data
    )

    numerical_values = transformed[
        :, :len(NUMERICAL_FEATURES)
    ]

    np.testing.assert_allclose(
        numerical_values.mean(axis=0),
        0,
        atol=1e-10
    )


def test_numerical_scaling_standard_deviation(
    training_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        training_data
    )

    numerical_values = transformed[
        :, :len(NUMERICAL_FEATURES)
    ]

    np.testing.assert_allclose(
        numerical_values.std(axis=0),
        1,
        atol=1e-10
    )


# ==================================================
# CATEGORICAL PREPROCESSING
# ==================================================

def test_one_hot_encoding(
    training_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        training_data
    )

    categorical_values = transformed[
        :, len(NUMERICAL_FEATURES):
    ]

    assert np.isin(
        categorical_values,
        [0, 1]
    ).all()

    # One active category for each categorical feature
    np.testing.assert_array_equal(
        categorical_values.sum(axis=1),
        np.full(
            len(training_data),
            len(CATEGORICAL_FEATURES)
        )
    )


def test_known_categories_are_learned(
    fitted_preprocessor
):

    encoder = (
        fitted_preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    category_index = list(
        CATEGORICAL_FEATURES
    ).index("make")

    assert set(
        encoder.categories_[category_index]
    ) == {"Toyota", "Ford"}


def test_unknown_category_handling(
    validation_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        validation_data
    )

    transformed_df = pd.DataFrame(
        transformed,
        columns=(
            fitted_preprocessor.get_feature_names_out()
        )
    )

    make_columns = [
        column
        for column in transformed_df.columns
        if column.startswith("categorical__make_")
    ]

    assert len(make_columns) == 2

    assert (
        transformed_df.loc[0, make_columns] == 0
    ).all()


# ==================================================
# OUTPUT VALIDATION
# ==================================================

def test_transformed_training_shape(
    training_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        training_data
    )

    assert transformed.shape == (4, 27)


def test_transformed_validation_shape(
    validation_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        validation_data
    )

    assert transformed.shape == (2, 27)


def test_consistent_feature_dimensions(
    training_data,
    validation_data,
    fitted_preprocessor
):

    train_transformed = (
        fitted_preprocessor.transform(training_data)
    )

    validation_transformed = (
        fitted_preprocessor.transform(validation_data)
    )

    assert (
        train_transformed.shape[1]
        == validation_transformed.shape[1]
    )


def test_transformed_values_are_finite(
    training_data,
    validation_data,
    fitted_preprocessor
):

    train_transformed = (
        fitted_preprocessor.transform(training_data)
    )

    validation_transformed = (
        fitted_preprocessor.transform(validation_data)
    )

    assert np.isfinite(train_transformed).all()

    assert np.isfinite(validation_transformed).all()


def test_row_count_preserved(
    training_data,
    fitted_preprocessor
):

    transformed = fitted_preprocessor.transform(
        training_data
    )

    assert len(transformed) == len(training_data)


def test_missing_required_feature(
    validation_data,
    fitted_preprocessor
):

    incomplete_data = validation_data.drop(
        columns=["odometer_km"]
    )

    with pytest.raises(ValueError):

        fitted_preprocessor.transform(
            incomplete_data
        )


# ==================================================
# DATA LEAKAGE PREVENTION
# ==================================================

def test_validation_does_not_change_fitted_statistics(
    validation_data,
    fitted_preprocessor
):

    numerical_pipeline = (
        fitted_preprocessor
        .named_transformers_["numerical"]
    )

    imputer = numerical_pipeline.named_steps["imputer"]

    scaler = numerical_pipeline.named_steps["scaler"]

    encoder = (
        fitted_preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    original_medians = imputer.statistics_.copy()

    original_means = scaler.mean_.copy()

    original_variances = scaler.var_.copy()

    original_categories = [
        categories.copy()
        for categories in encoder.categories_
    ]

    fitted_preprocessor.transform(
        validation_data
    )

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


def test_extra_columns_are_excluded(
    training_data,
    fitted_preprocessor
):

    original = fitted_preprocessor.transform(
        training_data
    )

    modified = training_data.copy()

    modified["vehicle_id"] = ["V001"] * 4

    modified["driver_name"] = ["Driver A"] * 4

    modified["future_repair_cost"] = [
        1000, 2000, 3000, 4000
    ]

    modified[TARGET_COLUMN] = [0, 1, 0, 1]

    transformed = fitted_preprocessor.transform(
        modified
    )

    np.testing.assert_allclose(
        original,
        transformed
    )


def test_pipeline_does_not_modify_input(
    training_data,
    fitted_preprocessor
):

    original = training_data.copy(deep=True)

    fitted_preprocessor.transform(training_data)

    pd.testing.assert_frame_equal(
        training_data,
        original
    )


# ==================================================
# TRAINING AND SERVING CONSISTENCY
# ==================================================

def test_pipeline_deterministic_transformation(
    validation_data,
    fitted_preprocessor
):

    first = fitted_preprocessor.transform(
        validation_data
    )

    second = fitted_preprocessor.transform(
        validation_data
    )

    np.testing.assert_array_equal(
        first,
        second
    )


def test_single_record_serving(
    validation_data,
    fitted_preprocessor
):

    batch_result = fitted_preprocessor.transform(
        validation_data
    )

    single_result = fitted_preprocessor.transform(
        validation_data.iloc[[0]]
    )

    assert single_result.shape == (1, 27)

    np.testing.assert_allclose(
        single_result[0],
        batch_result[0]
    )


def test_feature_column_order_independence(
    validation_data,
    fitted_preprocessor
):

    original = fitted_preprocessor.transform(
        validation_data
    )

    reordered = validation_data[
        list(reversed(FEATURE_COLUMNS))
    ]

    transformed = fitted_preprocessor.transform(
        reordered
    )

    np.testing.assert_allclose(
        original,
        transformed
    )


def test_pipeline_serialization(
    validation_data,
    fitted_preprocessor,
    tmp_path
):

    artifact_path = tmp_path / "preprocessor.joblib"

    original = fitted_preprocessor.transform(
        validation_data
    )

    joblib.dump(
        fitted_preprocessor,
        artifact_path
    )

    assert artifact_path.exists()

    loaded_preprocessor = joblib.load(
        artifact_path
    )

    restored = loaded_preprocessor.transform(
        validation_data
    )

    np.testing.assert_allclose(
        original,
        restored
    )

    np.testing.assert_array_equal(
        fitted_preprocessor.get_feature_names_out(),
        loaded_preprocessor.get_feature_names_out()
    )
