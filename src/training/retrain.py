import logging

import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from src.core.config import (
    N_ESTIMATORS,
    MAX_DEPTH,
    PREDICTION_WINDOW
)

from src.training.experiment_tracking import run_experiment
from src.evaluation.model_comparison import compare_models
from src.release.deployment import deploy_champion

from src.registry.model_registry import (
    get_champion,
    register_model,
    set_champion,
    export_champion
)


logger = logging.getLogger(__name__)


def retrain_candidate(
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    data_hash: str
) -> dict:

    logger.info("Starting candidate retraining")

    # ==========================================
    # VALIDATE RETRAINING INPUTS
    # ==========================================

    if train_df.empty or evaluation_df.empty:
        raise ValueError("Empty retraining dataset")

    if not isinstance(data_hash, str) or not data_hash.strip():
        raise ValueError("Dataset version hash is required")

    train_dates = pd.to_datetime(train_df["date"])

    evaluation_dates = pd.to_datetime(
        evaluation_df["date"]
    )

    if train_dates.isna().any() or evaluation_dates.isna().any():
        raise ValueError("Missing observation dates")

    # Prevent temporal leakage
    if (
        train_dates.max()
        + pd.Timedelta(days=PREDICTION_WINDOW)
        >= evaluation_dates.min()
    ):
        raise ValueError(
            "Temporal leakage detected between "
            "training and evaluation datasets"
        )

    # ==========================================
    # RETRIEVE EXISTING CHAMPION
    # ==========================================

    champion = get_champion()

    if champion is None:
        raise RuntimeError(
            "No registered champion available"
        )

    champion_version = str(champion.version)

    champion_run_id = champion.run_id

    logger.info(
        f"Current champion version: {champion_version}"
    )

    # ==========================================
    # DEFINE CANDIDATE CLASSIFIER
    # ==========================================

    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH
    )

    # ==========================================
    # TRAIN AND TRACK CANDIDATE
    # ==========================================

    candidate_run_id = run_experiment(
        run_name="production_retraining",
        classifier=classifier,
        train_df=train_df,
        validation_df=evaluation_df,
        data_hash=data_hash
    )

    # ==========================================
    # COMPARE CHAMPION AND CANDIDATE
    # ==========================================

    promote = compare_models(
        champion_run_id=champion_run_id,
        challenger_run_id=candidate_run_id,
        validation_df=evaluation_df,
        data_hash=data_hash
    )

    # ==========================================
    # REGISTER AND PROMOTE
    # ==========================================

    selected_version = champion_version

    if promote:

        selected_version = register_model(
            candidate_run_id
        )

        set_champion(selected_version)

        decision = "PROMOTE"

        logger.info(
            f"Candidate promoted | "
            f"Version: {selected_version}"
        )

    else:

        decision = "KEEP CHAMPION"

        logger.info(
            f"Champion retained | "
            f"Version: {champion_version}"
        )

    # ==========================================
    # EXPORT CURRENT CHAMPION
    # ==========================================

    export_champion()
    deployment_result = {
    "status": "NOT_REQUIRED"
    }

    if promote:

        deployment_result = deploy_champion()
    # ==========================================
    # RETURN RETRAINING RESULTS
    # ==========================================

    result = {
    "candidate_run_id": candidate_run_id,
    "previous_champion_version": champion_version,
    "champion_version": selected_version,
    "data_hash": data_hash,
    "promoted": promote,
    "decision": decision,
    "deployment": deployment_result
    }

    logger.info(
        f"Retraining completed | "
        f"Decision: {decision} | "
        f"Champion version: {selected_version}"
    )

    return result