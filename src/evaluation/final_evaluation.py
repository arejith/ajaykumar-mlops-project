import logging

import mlflow

from src.training.experiment_tracking import initialize_experiment
from src.data_preparation.dataset import prepare_dataset
from src.registry.model_io import load_model
from src.evaluation.evaluate import evaluate_model
from src.core.get_data_hash import get_data_hash, verify_data_integrity


logger = logging.getLogger(__name__)


def final_evaluation(model_run_id: str) -> None:

    if not verify_data_integrity():
        raise RuntimeError("Dataset integrity verification failed")

    data_hash = get_data_hash()

    model_run = mlflow.get_run(model_run_id)

    if model_run.data.params["data_hash"] != data_hash:
        raise RuntimeError("Dataset version mismatch")

    model_path = mlflow.artifacts.download_artifacts(
        run_id=model_run_id,
        artifact_path="model.joblib"
    )

    model = load_model(model_path)

    _, _, test_df = prepare_dataset()

    metrics = evaluate_model(model, test_df)

    with mlflow.start_run(run_name="final_test_evaluation"):

        mlflow.log_params({
            "model_run_id": model_run_id,
            "data_hash": data_hash,
            "test_samples": len(test_df)
        })

        mlflow.log_metrics(metrics)

    for name, value in metrics.items():
        logger.info(f"{name}: {value}")


def main():

    logging.basicConfig(level=logging.INFO)

    initialize_experiment()

    final_evaluation(
        model_run_id="aab8f4b8f5804e5381453f000230bffe"
    )


if __name__ == "__main__":
    main()