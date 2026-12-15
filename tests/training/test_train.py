import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.training.train import train_model

from src.data_preparation.feature_engineering import (
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS
)

from src.core.config import (
    RANDOM_STATE,
    TARGET_COLUMN
)

@pytest.fixture
def train_df():

    rng = np.random.default_rng(RANDOM_STATE)

    n_samples = 100

    data = {
        column: rng.uniform(1, 100, n_samples)
        for column in NUMERICAL_FEATURES
    }

    data["vehicle_type"] = rng.choice(
        ["pickup", "van", "box_truck"],
        n_samples
    )

    data["make"] = rng.choice(
        ["Toyota", "Ford"],
        n_samples
    )

    data["depot"] = rng.choice(
        ["East", "West"],
        n_samples
    )

    data["fuel_type"] = rng.choice(
        ["gasoline", "diesel"],
        n_samples
    )

    data[TARGET_COLUMN] = np.tile(
        [0, 1],
        n_samples // 2
    )

    return pd.DataFrame(data)

def test_train_model_returns_pipeline(train_df):

    model = train_model(train_df)

    assert isinstance(model, Pipeline)

def test_model_is_fitted(train_df):

    model = train_model(train_df)

    check_is_fitted(
        model.named_steps["preprocessor"]
    )

    check_is_fitted(
        model.named_steps["classifier"]
    )


def test_prediction_shape(train_df):

    model = train_model(train_df)

    X = train_df[list(FEATURE_COLUMNS)].head(5)

    predictions = model.predict(X)

    assert predictions.shape == (5,)

    assert np.isin(predictions, [0, 1]).all()

def test_probability_shape(train_df):

    model = train_model(train_df)

    X = train_df[list(FEATURE_COLUMNS)].head(5)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (5, 2)

def test_probabilities_are_valid(train_df):

    model = train_model(train_df)

    X = train_df[list(FEATURE_COLUMNS)]

    probabilities = model.predict_proba(X)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0) &
        (probabilities <= 1)
    ).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0
    )

def test_non_dataframe():

    with pytest.raises(TypeError):

        train_model([1, 2, 3])

def test_empty_training_dataset(train_df):

    empty_df = train_df.iloc[:0]

    with pytest.raises(ValueError):

        train_model(empty_df)

def test_missing_feature(train_df):

    invalid_df = train_df.drop(
        columns=[FEATURE_COLUMNS[0]]
    )

    with pytest.raises(ValueError):

        train_model(invalid_df)

def test_missing_target_column(train_df):

    invalid_df = train_df.drop(
        columns=[TARGET_COLUMN]
    )

    with pytest.raises(ValueError):

        train_model(invalid_df)

def test_missing_target_value(train_df):

    train_df[TARGET_COLUMN] = (
        train_df[TARGET_COLUMN].astype(float)
    )

    train_df.loc[0, TARGET_COLUMN] = np.nan

    with pytest.raises(ValueError):

        train_model(train_df)

def test_non_binary_target(train_df):

    train_df.loc[0, TARGET_COLUMN] = 2

    with pytest.raises(ValueError):

        train_model(train_df)

def test_single_target_class(train_df):

    train_df[TARGET_COLUMN] = 0

    with pytest.raises(ValueError):

        train_model(train_df)

def test_training_reproducibility(train_df):

    model_1 = train_model(train_df)

    model_2 = train_model(train_df)

    X = train_df[list(FEATURE_COLUMNS)]

    probabilities_1 = model_1.predict_proba(X)

    probabilities_2 = model_2.predict_proba(X)

    np.testing.assert_allclose(
        probabilities_1,
        probabilities_2,
        rtol=1e-10,
        atol=1e-12
    )

    classifier_1 = model_1.named_steps["classifier"]

    classifier_2 = model_2.named_steps["classifier"]

    np.testing.assert_allclose(
        classifier_1.coef_,
        classifier_2.coef_,
        rtol=1e-10,
        atol=1e-12
    )

    np.testing.assert_allclose(
        classifier_1.intercept_,
        classifier_2.intercept_,
        rtol=1e-10,
        atol=1e-12
    )