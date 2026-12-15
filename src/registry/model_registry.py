import logging
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.core.config import REGISTERED_MODEL_NAME, SERVING_MODEL_DIRECTORY
from src.training.experiment_tracking import initialize_experiment
from src.registry.model_io import load_model

from pathlib import Path
from src.registry.model_io import save_model
import json
import hashlib

from datetime import datetime, timezone

from src.core.config import CLASSIFICATION_THRESHOLD


PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)

from mlflow.exceptions import MlflowException


def get_champion():

    client = MlflowClient()

    try:

        champion = client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion"
        )

        logger.info(
            f"Existing champion found | "
            f"Version: {champion.version} | "
            f"Run ID: {champion.run_id}"
        )

        return champion

    except MlflowException as e:

        if e.error_code == "RESOURCE_DOES_NOT_EXIST":

            logger.info("No champion registered")

            return None

        raise

def register_model(run_id: str) -> str:
   

    client = MlflowClient()
    existing_versions = client.search_model_versions(
    filter_string=(
        f"name = '{REGISTERED_MODEL_NAME}' "
        f"and run_id = '{run_id}'"
    )
)

    if existing_versions:
        version = str(
            max(int(v.version) for v in existing_versions)
        )
        logger.info(
            f"Model already registered as version: {version}"
        )

        return version

    model_path = mlflow.artifacts.download_artifacts(
            run_id= run_id,
            artifact_path="model.joblib"
        )
    model = load_model(model_path)

    with mlflow.start_run(run_id= run_id):

        model_info = mlflow.sklearn.log_model(
            model,
            name = "model",
            registered_model_name= REGISTERED_MODEL_NAME,
            serialization_format="skops",
            skops_trusted_types=[
                    "sklearn.compose._column_transformer._RemainderColsList",
                     "numpy.dtype",
                     "sklearn.tree._tree.Tree"
                    ]
        )

    version = str(model_info.registered_model_version)
    logger.info(f"Registered model version: {version}")
    return version

def set_champion(version:str):
    client = MlflowClient()

    client.set_registered_model_alias(
        name = REGISTERED_MODEL_NAME,
        alias = "champion",
        version= version
    )

    logger.info(f"Champion model version : {version}")

def export_champion() -> None:

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        REGISTERED_MODEL_NAME,
        "champion"
    )

    version = str(champion.version)

    # Retrieve training run metadata
    run = client.get_run(champion.run_id)

    data_hash = run.data.params.get("data_hash")

    if not data_hash or not data_hash.strip():

        raise RuntimeError(
            f"Missing dataset hash for champion run: "
            f"{champion.run_id}"
        )

    # Retrieve training source commit, if available
    git_commit = run.data.tags.get(
        "mlflow.source.git.commit"
    )

    # Load registered model
    model = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}/{version}"
    )

    serving_dir = PROJECT_ROOT / SERVING_MODEL_DIRECTORY

    model_path = save_model(
        model,
        path=serving_dir / "model.joblib"
    )

    (serving_dir / "VERSION").write_text(version)

    # Calculate model artifact checksum
    with model_path.open("rb") as file:

        model_hash = hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()

    # Export registered model metadata
    metadata = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": version,
        "model_alias": "champion",
        "run_id": champion.run_id,
        "data_hash": data_hash,
        "training_git_commit": git_commit,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "artifact_sha256": model_hash,
        "exported_at": datetime.now(timezone.utc).isoformat()
    }

    metadata_path = serving_dir / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    logger.info(
        f"Exported champion version: {version} | "
        f"Run ID: {champion.run_id} | "
        f"Data hash: {data_hash}"
    )

    logger.info(
        f"Model metadata exported: {metadata_path}"
    )


def main():

    logging.basicConfig(level=logging.INFO)

    initialize_experiment()

    baseline_version = register_model(
        "c2c79e0bab1743f687dfef3f356cfdc8"
    )

    challenger_version = register_model(
        "aab8f4b8f5804e5381453f000230bffe"
    )

    set_champion(challenger_version)

    export_champion()

    logger.info(f"Baseline version: {baseline_version}")


if __name__ == "__main__":
    main()