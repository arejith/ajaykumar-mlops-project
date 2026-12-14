import logging
import tempfile
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from src.config import (
    N_ESTIMATORS,
    MAX_DEPTH,
    TARGET_COLUMN,
    PREDICTION_WINDOW,
    REGISTERED_MODEL_NAME,
    MIN_AUC_GAIN
)

from src.feature_engineering import FEATURE_COLUMNS

from src.train import train_model
from src.evaluate import evaluate_model
from src.compare import paired_diff
from src.promotion import should_promote
from src.model_io import save_model

from src.model_registry import (
    get_champion,
    register_model,
    set_champion,
    export_champion
)

logger = logging.getLogger(__name__)


def retrain_candidate(
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame
) -> dict:

    logger.info("Starting candidate retraining")

    # ==============================================
    # STEP 1: VALIDATE DATASETS
    # ==============================================

    if train_df.empty or evaluation_df.empty:

        raise ValueError("Empty retraining dataset")

    train_dates = pd.to_datetime(
        train_df["date"]
    )

    evaluation_dates = pd.to_datetime(
        evaluation_df["date"]
    )

    if (
        train_dates.isna().any()
        or evaluation_dates.isna().any()
    ):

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

    # ==============================================
    # STEP 2: RETRIEVE CURRENT CHAMPION
    # ==============================================

    champion_info = get_champion()

    if champion_info is None:

        raise RuntimeError(
            "No registered champion available"
        )

    champion_version = str(
        champion_info.version
    )

    logger.info(
        f"Current champion version: "
        f"{champion_version}"
    )

    champion = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}/"
        f"{champion_version}"
    )

    # ==============================================
    # STEP 3: DEFINE CANDIDATE CLASSIFIER
    # ==============================================

    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH
    )

    # ==============================================
    # STEP 4: TRAIN CANDIDATE
    # ==============================================

    candidate = train_model(
        train_df=train_df,
        classifier=classifier
    )

    # ==============================================
    # STEP 5: EVALUATE BOTH MODELS
    # ==============================================

    champion_metrics = evaluate_model(
        champion,
        evaluation_df
    )

    candidate_metrics = evaluate_model(
        candidate,
        evaluation_df
    )

    champion_auc = champion_metrics["roc_auc"]

    candidate_auc = candidate_metrics["roc_auc"]

    auc_gain = candidate_auc - champion_auc

    # ==============================================
    # STEP 6: PAIRED STATISTICAL COMPARISON
    # ==============================================

    X_eval = evaluation_df[
        list(FEATURE_COLUMNS)
    ]

    y_eval = evaluation_df[
        TARGET_COLUMN
    ].to_numpy()

    vehicle_ids = evaluation_df[
        "vehicle_id"
    ].to_numpy()

    # Identify positive-class probability index
    champion_index = list(
        champion.classes_
    ).index(1)

    candidate_index = list(
        candidate.classes_
    ).index(1)

    champion_p = champion.predict_proba(
        X_eval
    )[:, champion_index]

    candidate_p = candidate.predict_proba(
        X_eval
    )[:, candidate_index]

    # Vehicle-clustered paired Brier comparison
    diff, lower_ci, upper_ci = paired_diff(
        champion_p,
        candidate_p,
        y_eval,
        vehicle_ids
    )

    # ==============================================
    # STEP 7: APPLY PROMOTION RULE
    # ==============================================

    promote = should_promote(
        champion_auc=champion_auc,
        challenger_auc=candidate_auc
    )

    decision = (
        "PROMOTE"
        if promote
        else "KEEP CHAMPION"
    )

    logger.info(
        f"Champion AUC: {champion_auc:.4f}"
    )

    logger.info(
        f"Candidate AUC: {candidate_auc:.4f}"
    )

    logger.info(
        f"AUC gain: {auc_gain:.4f}"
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

    # ==============================================
    # STEP 8: MLFLOW EXPERIMENT TRACKING
    # ==============================================

    with mlflow.start_run(
        run_name="production_retraining"
    ) as run:

        # Log retraining metadata
        mlflow.log_params({
            "champion_version": champion_version,
            "champion_run_id": champion_info.run_id,
            "training_samples": len(train_df),
            "evaluation_samples": len(evaluation_df),

            "training_start": str(
                train_dates.min()
            ),

            "training_end": str(
                train_dates.max()
            ),

            "evaluation_start": str(
                evaluation_dates.min()
            ),

            "evaluation_end": str(
                evaluation_dates.max()
            ),

            "min_auc_gain": MIN_AUC_GAIN,
            "promotion_decision": decision
        })

        # Log candidate hyperparameters
        mlflow.log_params(
            candidate.named_steps[
                "classifier"
            ].get_params()
        )

        # Log champion metrics
        mlflow.log_metrics({
            f"champion_{key}": value

            for key, value
            in champion_metrics.items()
        })

        # Log candidate metrics
        mlflow.log_metrics({
            f"candidate_{key}": value

            for key, value
            in candidate_metrics.items()
        })

        # Log comparison results
        mlflow.log_metrics({
            "auc_gain": auc_gain,
            "paired_brier_diff": diff,
            "brier_lower_ci": lower_ci,
            "brier_upper_ci": upper_ci
        })

        # Save candidate model artifact
        with tempfile.TemporaryDirectory() as directory:

            model_path = save_model(
                candidate,
                path=Path(directory) / "model.joblib"
            )

            mlflow.log_artifact(
                str(model_path)
            )

        candidate_run_id = run.info.run_id

    # ==============================================
    # STEP 9: REGISTER AND PROMOTE CANDIDATE
    # ==============================================

    selected_version = champion_version

    if promote:

        selected_version = register_model(
            candidate_run_id
        )

        set_champion(
            selected_version
        )

        logger.info(
            f"Candidate promoted | "
            f"Version: {selected_version}"
        )

    else:

        logger.info(
            f"Champion retained | "
            f"Version: {champion_version}"
        )

    # ==============================================
    # STEP 10: EXPORT CURRENT CHAMPION
    # ==============================================

    export_champion()

    logger.info(
        f"Retraining completed | "
        f"Champion AUC: {champion_auc:.4f} | "
        f"Candidate AUC: {candidate_auc:.4f} | "
        f"AUC gain: {auc_gain:.4f} | "
        f"Decision: {decision} | "
        f"Champion version: {selected_version}"
    )

    # ==============================================
    # STEP 11: RETURN RETRAINING RESULTS
    # ==============================================

    return {
        "candidate_run_id": candidate_run_id,
        "previous_champion_version": champion_version,
        "champion_version": selected_version,
        "champion_auc": champion_auc,
        "candidate_auc": candidate_auc,
        "auc_gain": auc_gain,
        "paired_brier_diff": diff,
        "brier_lower_ci": lower_ci,
        "brier_upper_ci": upper_ci,
        "promoted": promote,
        "decision": decision
    }