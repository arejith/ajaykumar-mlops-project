
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from sklearn.linear_model import LogisticRegression

from src.registry.model_io import save_model, load_model

from src.workflows.pipeline import build_model_pipeline
from src.training.train import train_model

from src.data_preparation.feature_engineering import (
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS
)

from src.core.config import (
    RANDOM_STATE,
    TARGET_COLUMN
)


# =====================================================
# FIXTURES
# =====================================================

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


@pytest.fixture
def fitted_model(train_df):

    return train_model(train_df)


# =====================================================
# MODEL SAVING TESTS
# =====================================================

def test_save_model(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    saved_path = save_model(fitted_model, path)

    assert saved_path.exists()

    assert saved_path.is_file()


def test_save_returns_path(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    saved_path = save_model(fitted_model, path)

    assert isinstance(saved_path, Path)

    assert saved_path == path


def test_saved_artifact_not_empty(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    assert path.stat().st_size > 0


def test_create_nested_directory(fitted_model, tmp_path):

    path = (
        tmp_path
        / "models"
        / "versions"
        / "model.joblib"
    )

    save_model(fitted_model, path)

    assert path.parent.is_dir()

    assert path.is_file()


def test_save_with_string_path(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    saved_path = save_model(
        fitted_model,
        str(path)
    )

    assert isinstance(saved_path, Path)

    assert saved_path.exists()


def test_save_invalid_model(tmp_path):

    path = tmp_path / "model.joblib"

    with pytest.raises(TypeError):

        save_model("invalid model", path)

    assert not path.exists()


def test_save_unfitted_pipeline(tmp_path):

    model = build_model_pipeline()

    path = tmp_path / "model.joblib"

    with pytest.raises(NotFittedError):

        save_model(model, path)

    assert not path.exists()


# =====================================================
# MODEL LOADING TESTS
# =====================================================

def test_load_model(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    assert isinstance(loaded_model, Pipeline)


def test_loaded_model_is_fitted(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    check_is_fitted(
        loaded_model.named_steps["preprocessor"]
    )

    check_is_fitted(
        loaded_model.named_steps["classifier"]
    )


def test_load_with_string_path(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    loaded_model = load_model(str(path))

    assert isinstance(loaded_model, Pipeline)


def test_load_missing_file(tmp_path):

    path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):

        load_model(path)


def test_load_directory_instead_of_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_model(tmp_path)


def test_load_invalid_artifact_type(tmp_path):

    path = tmp_path / "invalid.joblib"

    joblib.dump(
        {"model": "invalid"},
        path
    )

    with pytest.raises(TypeError):

        load_model(path)


def test_load_classifier_without_pipeline(tmp_path):

    path = tmp_path / "classifier.joblib"

    classifier = LogisticRegression(
        random_state=RANDOM_STATE
    )

    joblib.dump(classifier, path)

    with pytest.raises(TypeError):

        load_model(path)


def test_load_unfitted_pipeline(tmp_path):

    path = tmp_path / "unfitted.joblib"

    model = build_model_pipeline()

    joblib.dump(model, path)

    with pytest.raises(NotFittedError):

        load_model(path)


# =====================================================
# SERIALIZATION EQUIVALENCE TESTS
# =====================================================

def test_same_predictions(
    fitted_model,
    train_df,
    tmp_path
):

    path = tmp_path / "model.joblib"

    X = train_df[list(FEATURE_COLUMNS)]

    expected = fitted_model.predict(X)

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    actual = loaded_model.predict(X)

    np.testing.assert_array_equal(
        expected,
        actual
    )


def test_same_probabilities(
    fitted_model,
    train_df,
    tmp_path
):

    path = tmp_path / "model.joblib"

    X = train_df[list(FEATURE_COLUMNS)]

    expected = fitted_model.predict_proba(X)

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    actual = loaded_model.predict_proba(X)

    np.testing.assert_allclose(
        expected,
        actual,
        rtol=1e-10,
        atol=1e-12
    )


def test_same_classifier_coefficients(
    fitted_model,
    tmp_path
):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    original = fitted_model.named_steps["classifier"]

    loaded = loaded_model.named_steps["classifier"]

    np.testing.assert_array_equal(
        original.coef_,
        loaded.coef_
    )

    np.testing.assert_array_equal(
        original.intercept_,
        loaded.intercept_
    )


def test_same_classifier_classes(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    np.testing.assert_array_equal(
        fitted_model.classes_,
        loaded_model.classes_
    )


def test_same_preprocessing_output(
    fitted_model,
    train_df,
    tmp_path
):

    path = tmp_path / "model.joblib"

    X = train_df[list(FEATURE_COLUMNS)]

    original_preprocessor = (
        fitted_model.named_steps["preprocessor"]
    )

    expected = original_preprocessor.transform(X)

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    loaded_preprocessor = (
        loaded_model.named_steps["preprocessor"]
    )

    actual = loaded_preprocessor.transform(X)

    np.testing.assert_allclose(
        expected,
        actual,
        rtol=1e-10,
        atol=1e-12
    )


def test_same_feature_names(fitted_model, tmp_path):

    path = tmp_path / "model.joblib"

    save_model(fitted_model, path)

    loaded_model = load_model(path)

    original_names = (
        fitted_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    loaded_names = (
        loaded_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    np.testing.assert_array_equal(
        original_names,
        loaded_names
    )
