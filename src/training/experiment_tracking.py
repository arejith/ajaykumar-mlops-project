import logging
from pathlib import Path
import mlflow
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import tempfile


from src.core.config import EXPERIMENT_NAME,TRACKING_URI,ARTIFACT_DIRECTORY
from src.core.config import N_ESTIMATORS,N_JOBS,RANDOM_STATE,MAX_DEPTH

from src.data_preparation.dataset import prepare_dataset
from src.training.train import train_model
from src.evaluation.evaluate import evaluate_model

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier

from src.registry.model_io import save_model, MODEL_DIR
from src.data_preparation.feature_engineering import FEATURE_COLUMNS

from src.core.get_data_hash import get_data_hash, verify_data_integrity

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def initialize_experiment() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    artifact_dir = PROJECT_ROOT / ARTIFACT_DIRECTORY
    artifact_dir.mkdir(parents=True, exist_ok= True)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(name=EXPERIMENT_NAME ,artifact_location=artifact_dir.as_uri() )

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    logger.info (f" Mlflow has been intialized : {experiment.name}")
    return None

def run_experiment(
    run_name: str = "logistic_regression_baseline",
    classifier=None,
    train_df: pd.DataFrame | None = None,
    validation_df: pd.DataFrame | None = None,
    data_hash: str | None = None
) -> str:

    with mlflow.start_run(run_name=run_name) as run:

        # Determine whether to use historical or provided data
        if train_df is None and validation_df is None:

            # Verify historical dataset integrity
            if not verify_data_integrity():
                raise RuntimeError(
                    "Dataset integrity verification failed"
                )

            data_hash = get_data_hash()

            # Prepare historical dataset
            train_df, validation_df, _ = prepare_dataset()

        elif train_df is None or validation_df is None:

            raise ValueError(
                "Both training and validation datasets "
                "must be provided"
            )

        elif data_hash is None or not data_hash.strip():

            raise ValueError(
                "Dataset version hash is required "
                "for externally provided datasets"
            )

        # Log dataset hash
        mlflow.log_param("data_hash", data_hash)

        # Log sample counts
        mlflow.log_params({
            "training_samples": len(train_df),
            "validation_samples": len(validation_df)
        })

        # Persist training features for drift monitoring
        reference_df = train_df[list(FEATURE_COLUMNS)]

        mlflow.log_text(
            reference_df.to_csv(index=False),
            "reference_features.csv"
        )

        logger.info(
            f"Training reference saved | "
            f"Records: {len(reference_df)} | "
            f"Features: {len(reference_df.columns)}"
        )

        # Train model
        model = train_model(
            train_df=train_df,
            classifier=classifier
        )

        # Log classifier and hyperparameters
        estimator = model.named_steps["classifier"]

        mlflow.log_param(
            "classifier",
            estimator.__class__.__name__
        )

        mlflow.log_params(estimator.get_params())

        # Evaluate model
        metrics = evaluate_model(model, validation_df)

        mlflow.log_metrics(metrics)

        # Save versioned model
        with tempfile.TemporaryDirectory() as temp_dir:

            model_path = save_model(
                model,
                path=Path(temp_dir) / "model.joblib"
            )

            mlflow.log_artifact(str(model_path))

        # Generate confusion matrix
        cm = np.array([
            [
                metrics["true_negatives"],
                metrics["false_positives"]
            ],
            [
                metrics["false_negatives"],
                metrics["true_positives"]
            ]
        ])

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[0, 1]
        )

        display.plot(cmap="Blues")

        mlflow.log_figure(
            display.figure_,
            "confusion_matrix.png"
        )

        plt.close(display.figure_)

        logger.info(f"Run completed: {run.info.run_id}")

        return run.info.run_id

def load_reference_features(
    run_id: str
) -> pd.DataFrame:

    if not isinstance(run_id, str) or not run_id.strip():

        raise ValueError("Invalid model run ID")

    reference_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="reference_features.csv"
    )

    reference_df = pd.read_csv(reference_path)

    if reference_df.empty:

        raise ValueError("Reference dataset is empty")

    if list(reference_df.columns) != list(FEATURE_COLUMNS):

        raise ValueError(
            "Reference dataset feature schema mismatch"
        )

    logger.info(
        f"Training reference loaded | "
        f"Run ID: {run_id} | "
        f"Records: {len(reference_df)} | "
        f"Features: {len(reference_df.columns)}"
    )

    return reference_df


def main():

    logging.basicConfig(level=logging.INFO)

    initialize_experiment()

    challenger = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
    )
    run_experiment(
        run_name="random_forest_challenger",
        classifier=challenger
    )

if __name__ == "__main__":
    main()
