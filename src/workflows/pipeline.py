import logging

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

import numpy as np
import pandas as pd

from src.data_preparation.feature_engineering import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

from src.core.config import RANDOM_STATE,N_JOBS,MAX_ITER,SOLVER,CLASS_WEIGHT,NUMERICAL_IMPUTATION,CATEGORICAL_UNKNOWN

logger = logging.getLogger(__name__)

def build_preprocessing_pipeline() -> ColumnTransformer:

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=NUMERICAL_IMPUTATION)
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
                    handle_unknown=CATEGORICAL_UNKNOWN,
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
        remainder="drop",
        n_jobs=N_JOBS
    )

    logger.info(
        "Preprocessing pipeline created successfully"
    )

    return preprocessor

def build_model_pipeline(
    classifier=None
) -> Pipeline:

    if classifier is None:

        classifier = LogisticRegression(
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            solver= SOLVER,
            class_weight= CLASS_WEIGHT
        )

    else:
        classifier = clone(classifier)
        params = classifier.get_params(deep = False)
        reproducibility_params = {}
        if "random_state" in params:
            reproducibility_params["random_state"] = RANDOM_STATE
        if "n_jobs" in params:
            reproducibility_params["n_jobs"] = N_JOBS
        classifier.set_params(**reproducibility_params)
    model_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessing_pipeline()
            ),
            (
                "classifier",
                classifier
            )
        ]
    )

    logger.info(
        f"Model pipeline created | "
        f"Classifier: {classifier.__class__.__name__}"
    )

    return model_pipeline

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    model_pipeline = build_model_pipeline()

    print("\n========== Model Pipeline ==========")

    print(model_pipeline)

    print("\nPipeline steps:")

    for name, step in model_pipeline.named_steps.items():

        print(f"{name}: {step.__class__.__name__}")

    assert isinstance(model_pipeline, Pipeline)

    assert isinstance(
        model_pipeline.named_steps["preprocessor"],
        ColumnTransformer
    )

    assert isinstance(
        model_pipeline.named_steps["classifier"],
        LogisticRegression
    )

    print("\nAll model pipeline initialization checks passed.")