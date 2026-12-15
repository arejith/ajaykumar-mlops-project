
import logging

import numpy as np
import pandas as pd

from src.data_preparation.dataset import prepare_dataset
from src.training.train import train_model
from src.evaluation.evaluate import evaluate_model
from src.data_preparation.feature_engineering import FEATURE_COLUMNS


def main():

    logging.basicConfig(level=logging.INFO)

    # STEP 1: Prepare historical datasets independently

    print("\n========== Dataset Reproducibility ==========")

    train_1, validation_1, _ = prepare_dataset()

    train_2, validation_2, _ = prepare_dataset()

    pd.testing.assert_frame_equal(
        train_1,
        train_2
    )

    pd.testing.assert_frame_equal(
        validation_1,
        validation_2
    )

    print("Dataset preparation reproducibility passed.")

    # STEP 2: Train two independent models

    print("\n========== Independent Training ==========")

    model_1 = train_model(train_1)

    model_2 = train_model(train_2)

    assert model_1 is not model_2

    # STEP 3: Compare classifier parameters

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

    print("Classifier coefficient comparison passed.")

    # STEP 4: Prepare validation features

    X_validation = validation_1[
        list(FEATURE_COLUMNS)
    ]

    # STEP 5: Compare preprocessing output

    preprocessor_1 = model_1.named_steps["preprocessor"]

    preprocessor_2 = model_2.named_steps["preprocessor"]

    transformed_1 = preprocessor_1.transform(
        X_validation
    )

    transformed_2 = preprocessor_2.transform(
        X_validation
    )

    np.testing.assert_allclose(
        transformed_1,
        transformed_2,
        rtol=1e-10,
        atol=1e-12
    )

    np.testing.assert_array_equal(
        preprocessor_1.get_feature_names_out(),
        preprocessor_2.get_feature_names_out()
    )

    print("Preprocessing comparison passed.")

    # STEP 6: Compare predictions

    predictions_1 = model_1.predict(
        X_validation
    )

    predictions_2 = model_2.predict(
        X_validation
    )

    np.testing.assert_array_equal(
        predictions_1,
        predictions_2
    )

    print("Prediction comparison passed.")

    # STEP 7: Compare predicted probabilities

    probabilities_1 = model_1.predict_proba(
        X_validation
    )

    probabilities_2 = model_2.predict_proba(
        X_validation
    )

    np.testing.assert_allclose(
        probabilities_1,
        probabilities_2,
        rtol=1e-10,
        atol=1e-12
    )

    print("Probability comparison passed.")

    # STEP 8: Compare evaluation metrics

    metrics_1 = evaluate_model(
        model_1,
        validation_1
    )

    metrics_2 = evaluate_model(
        model_2,
        validation_2
    )

    assert metrics_1.keys() == metrics_2.keys()

    print("\n========== Metric Comparison ==========")

    for name in metrics_1:

        np.testing.assert_allclose(
            metrics_1[name],
            metrics_2[name],
            rtol=1e-10,
            atol=1e-12
        )

        print(
            f"{name}: "
            f"{metrics_1[name]:.6f} | "
            f"{metrics_2[name]:.6f}"
        )

    # STEP 9: Report maximum numerical differences

    coefficient_difference = np.max(
        np.abs(
            classifier_1.coef_
            - classifier_2.coef_
        )
    )

    probability_difference = np.max(
        np.abs(
            probabilities_1
            - probabilities_2
        )
    )

    print("\n========== Reproducibility Summary ==========")

    print(
        "Maximum coefficient difference:",
        coefficient_difference
    )

    print(
        "Maximum probability difference:",
        probability_difference
    )

    print(
        "\nHistorical reproducibility verification passed."
    )


if __name__ == "__main__":

    main()
