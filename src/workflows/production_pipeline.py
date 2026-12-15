import logging

import pandas as pd

from src.training.experiment_tracking import initialize_experiment
from src.registry.model_registry import get_champion
from src.observability.monitoring import monitor_champion
from src.training.retrain import retrain_candidate
from src.data_preparation.dataset import prepare_production_dataset
from src.core.get_data_hash import verify_data_integrity
from src.registry.production_versioning import version_production_dataset


logger = logging.getLogger(__name__)


# ==========================================
# PREPARE RETRAINING DATA
# ==========================================

def prepare_retraining_data(
    window_id: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:

    logger.info(
        f"Preparing retraining datasets: {window_id}"
    )

    # Verify historical data

    if not verify_data_integrity():

        raise RuntimeError(
            "Historical dataset integrity verification failed"
        )

    # Prepare training and evaluation datasets

    train_df, evaluation_df = prepare_production_dataset(
        through_period=window_id
    )

    # Verify historical data again

    if not verify_data_integrity():

        raise RuntimeError(
            "Historical dataset changed during preparation"
        )

    # Version the retraining datasets

    version = version_production_dataset(
        train_df=train_df,
        evaluation_df=evaluation_df,
        through_period=window_id
    )

    logger.info(
        f"Production dataset hash: {version['data_hash']}"
    )

    return train_df, evaluation_df, version


# ==========================================
# PRODUCTION PIPELINE
# ==========================================

def production_pipeline(
    current_df: pd.DataFrame,
    window_id: str,
    train_df: pd.DataFrame | None = None,
    evaluation_df: pd.DataFrame | None = None,
    data_hash: str | None = None,
    auto_retrain: bool = False
) -> dict:

    # Validate configuration

    if auto_retrain and (
        train_df is not None
        or evaluation_df is not None
        or data_hash is not None
    ):

        raise ValueError(
            "Automatic retraining cannot be combined "
            "with externally supplied training datasets"
        )

    # Initialize MLflow

    initialize_experiment()

    # Retrieve champion

    champion = get_champion()

    if champion is None:

        raise RuntimeError(
            "No registered champion available"
        )

    champion_run_id = champion.run_id
    champion_version = str(champion.version)

    # Monitor champion

    _, max_psi, alert_decision = monitor_champion(
        champion_run_id=champion_run_id,
        current_df=current_df,
        window_id=window_id
    )

    result = {
        "window_id": window_id,
        "max_psi": max_psi,
        "alert_decision": alert_decision,
        "monitored_champion_run_id": champion_run_id,
        "monitored_champion_version": champion_version,
        "champion_version": champion_version,
        "retrained": False,
        "promoted": False,
        "retraining_result": None,
        "dataset_version": None
    }

    # No persistent drift

    if alert_decision == "ok":

        result["action"] = "WAIT"

        result["reason"] = (
            "No persistent drift detected"
        )

    # Moderate persistent drift

    elif alert_decision == "WARN: investigate":

        result["action"] = "INVESTIGATE"

        result["reason"] = (
            "Persistent moderate drift detected"
        )

    # Significant persistent drift

    elif alert_decision == "ACT: retrain candidate":

        if auto_retrain:

            train_df, evaluation_df, version = (
                prepare_retraining_data(
                    window_id=window_id
                )
            )

            data_hash = version["data_hash"]

            result["dataset_version"] = version

        if (
            train_df is None
            or evaluation_df is None
            or train_df.empty
            or evaluation_df.empty
        ):

            result["action"] = "WAIT"

            result["reason"] = (
                "Significant drift detected but "
                "labelled datasets are unavailable"
            )

        else:

            retraining_result = retrain_candidate(
                train_df=train_df,
                evaluation_df=evaluation_df,
                data_hash=data_hash
            )

            result["action"] = "RETRAIN"

            result["reason"] = (
                retraining_result["decision"]
            )

            result["retrained"] = True

            result["promoted"] = (
                retraining_result["promoted"]
            )

            result["champion_version"] = (
                retraining_result["champion_version"]
            )

            result["retraining_result"] = (
                retraining_result
            )

    else:

        raise ValueError(
            f"Unknown monitoring decision: {alert_decision}"
        )

    logger.info(
        f"Production pipeline completed | "
        f"Window: {window_id} | "
        f"Action: {result['action']} | "
        f"Champion: {result['champion_version']} | "
        f"Promoted: {result['promoted']}"
    )

    return result