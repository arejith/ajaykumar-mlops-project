import logging

import mlflow
import pandas as pd

from src.training.experiment_tracking import initialize_experiment
from src.core.get_data_hash import get_data_hash, verify_data_integrity
from src.data_preparation.dataset import prepare_dataset
from src.registry.model_io import load_model
from src.evaluation.evaluate import evaluate_model
from src.evaluation.compare import paired_diff
from src.registry.promotion import should_promote
from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.core.config import TARGET_COLUMN, MIN_AUC_GAIN


logger = logging.getLogger(__name__)


def compare_models(
    champion_run_id: str,
    challenger_run_id: str,
    validation_df: pd.DataFrame | None = None,
    data_hash: str | None = None
) -> bool:

    # Retrieve both MLflow runs
    champion_run = mlflow.get_run(
        champion_run_id
    )

    challenger_run = mlflow.get_run(
        challenger_run_id
    )

    champion_data_hash = champion_run.data.params[
        "data_hash"
    ]

    challenger_data_hash = challenger_run.data.params[
        "data_hash"
    ]

    # ==============================================
    # HISTORICAL COMPARISON
    # ==============================================

    if validation_df is None:

        if not verify_data_integrity():

            raise RuntimeError(
                "Dataset integrity verification failed"
            )

        data_hash = get_data_hash()

        # Both models must use the same historical data
        if (
            champion_data_hash != data_hash
            or challenger_data_hash != data_hash
        ):

            raise RuntimeError(
                "Dataset version mismatch"
            )

        _, validation_df, _ = prepare_dataset()

        comparison_type = "historical"

    # ==============================================
    # PRODUCTION COMPARISON
    # ==============================================

    else:

        if data_hash is None or not data_hash.strip():

            raise ValueError(
                "Dataset version hash is required "
                "for production comparison"
            )

        if validation_df.empty:

            raise ValueError(
                "Validation dataset is empty"
            )

        # Candidate must correspond to the supplied
        # production dataset version.
        if challenger_data_hash != data_hash:

            raise RuntimeError(
                "Challenger dataset version mismatch"
            )

        comparison_type = "production"

    # ==============================================
    # LOAD MODEL ARTIFACTS
    # ==============================================

    champion_path = mlflow.artifacts.download_artifacts(
        run_id=champion_run_id,
        artifact_path="model.joblib"
    )

    challenger_path = mlflow.artifacts.download_artifacts(
        run_id=challenger_run_id,
        artifact_path="model.joblib"
    )

    champion = load_model(champion_path)

    challenger = load_model(challenger_path)

    # ==============================================
    # PREPARE VALIDATION DATA
    # ==============================================

    X = validation_df[list(FEATURE_COLUMNS)]

    y = validation_df[TARGET_COLUMN].to_numpy()

    vehicle_ids = validation_df[
        "vehicle_id"
    ].to_numpy()

    # ==============================================
    # EVALUATE BOTH MODELS
    # ==============================================

    champion_metrics = evaluate_model(
        champion,
        validation_df
    )

    challenger_metrics = evaluate_model(
        challenger,
        validation_df
    )

    champion_auc = champion_metrics["roc_auc"]

    challenger_auc = challenger_metrics["roc_auc"]

    auc_gain = challenger_auc - champion_auc

    # ==============================================
    # PAIRED BRIER COMPARISON
    # ==============================================

    champion_p = champion.predict_proba(X)[:, 1]

    challenger_p = challenger.predict_proba(X)[:, 1]

    diff, lower_ci, upper_ci = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    # ==============================================
    # PROMOTION RULE
    # ==============================================

    promote = should_promote(
        champion_auc=champion_auc,
        challenger_auc=challenger_auc
    )

    decision = (
        "PROMOTE"
        if promote
        else "KEEP CHAMPION"
    )

    # ==============================================
    # MLFLOW TRACKING
    # ==============================================

    with mlflow.start_run(
        run_name="champion_challenger_comparison"
    ):

        mlflow.log_params({
            "challenger_run_id": challenger_run_id,
            "champion_run_id": champion_run_id,
            "data_hash": data_hash,

            "champion_data_hash": champion_data_hash,

            "challenger_data_hash": challenger_data_hash,

            "comparison_type": comparison_type,

            "validation_samples": len(validation_df),
            
            "min_auc_gain": MIN_AUC_GAIN
        })

        mlflow.log_metrics({
            "champion_auc": champion_auc,

            "challenger_auc": challenger_auc,

            "auc_gain": auc_gain,

            "champion_brier": champion_metrics[
                "brier_score"
            ],

            "challenger_brier": challenger_metrics[
                "brier_score"
            ],

            "paired_brier_diff": diff,

            "brier_lower_ci": lower_ci,

            "brier_upper_ci": upper_ci
        })

        mlflow.log_param(
            "promotion_decision",
            decision
        )

    # ==============================================
    # LOG RESULTS
    # ==============================================

    logger.info(
        f"Comparison type: {comparison_type}"
    )

    logger.info(
        f"Champion AUC: {champion_auc:.6f}"
    )

    logger.info(
        f"Challenger AUC: {challenger_auc:.6f}"
    )

    logger.info(
        f"AUC gain: {auc_gain:.6f}"
    )

    logger.info(
        f"Paired Brier difference: {diff:.6f}"
    )

    logger.info(
        f"95% confidence interval: "
        f"[{lower_ci:.6f}, {upper_ci:.6f}]"
    )

    logger.info(
        f"Promotion decision: {decision}"
    )

    return promote


def main():

    logging.basicConfig(level=logging.INFO)

    initialize_experiment()

    compare_models(
        champion_run_id="c2c79e0bab1743f687dfef3f356cfdc8",
        challenger_run_id="aab8f4b8f5804e5381453f000230bffe"
    )


if __name__ == "__main__":

    main()