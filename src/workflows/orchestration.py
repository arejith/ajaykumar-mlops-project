import logging
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.core.config import (
    N_ESTIMATORS,
    MAX_DEPTH,
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY
)

from src.training.experiment_tracking import (
    initialize_experiment,
    run_experiment
)

from src.evaluation.model_comparison import compare_models

from src.registry.model_registry import (
    register_model,
    set_champion,
    export_champion,
    get_champion
)

from src.evaluation.final_evaluation import final_evaluation

from src.data_ingestion.ingestion import (
    HISTORY_DIR,
    read_with_retry
)

from src.data_ingestion.batch_discovery import discover_batches

from src.data_ingestion.batch_processing import process_batch

from src.data_ingestion.batch_manifest import (
    load_manifest,
    save_manifest,
    update_manifest
)

from src.data_ingestion.accepted_dataset import load_accepted_batch

from src.data_preparation.dataset import prepare_features

from src.workflows.production_pipeline import production_pipeline

from src.registry.model_io import load_model

from src.data_preparation.feature_engineering import FEATURE_COLUMNS
from src.release.deployment import deploy_champion 


logger = logging.getLogger(__name__)


PREDICTIONS_DIR = (
    PROJECT_ROOT / "artifacts" / "predictions"
)


# ==========================================
# INITIAL TRAINING PIPELINE
# ==========================================

def initial_training_pipeline() -> str:

    logger.info("Starting training pipeline")

    # STEP 1: Initialize MLflow

    initialize_experiment()

    # STEP 2: Retrieve existing champion

    champion = get_champion()

    # STEP 3: Initialize baseline only if required

    if champion is None:

        logger.info(
            "No existing champion. Training baseline."
        )

        champion_run_id = run_experiment(
            run_name="logistic_regression_baseline"
        )

        champion_version = register_model(
            champion_run_id
        )

    else:

        champion_run_id = champion.run_id

        champion_version = str(
            champion.version
        )

        logger.info(
            f"Using existing champion version: "
            f"{champion_version}"
        )

    # STEP 4: Define challenger

    challenger = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH
    )

    # STEP 5: Train challenger

    challenger_run_id = run_experiment(
        run_name="random_forest_challenger",
        classifier=challenger
    )

    # STEP 6: Compare against current champion

    promote = compare_models(
        champion_run_id=champion_run_id,
        challenger_run_id=challenger_run_id
    )

    # STEP 7: Apply promotion decision

    if promote:

        selected_run_id = challenger_run_id

        selected_version = register_model(
            challenger_run_id
        )

        logger.info(
            f"Challenger selected | "
            f"Version: {selected_version}"
        )

    else:

        selected_run_id = champion_run_id

        selected_version = champion_version

        logger.info(
            f"Existing champion retained | "
            f"Version: {selected_version}"
        )

    # STEP 8: Final evaluation

    final_evaluation(
        model_run_id=selected_run_id
    )

    # STEP 9: Update champion alias

    if promote or champion is None:

        set_champion(selected_version)

    # STEP 10: Export selected champion

    export_champion()

    logger.info(
        f"Training pipeline completed | "
        f"Champion version: {selected_version}"
    )

    # STEP 11: Deploy newly promoted champion

    if promote or champion is None:

        deployment_result = deploy_champion()

        logger.info(
            f"Deployment result: {deployment_result}"
        )
    
    return selected_version


# ==========================================
# BATCH PREDICTIONS
# ==========================================

def save_batch_predictions(
    current_df: pd.DataFrame,
    month_id: str,
    champion_version: str
) -> Path:

    serving_directory = (
        PROJECT_ROOT / SERVING_MODEL_DIRECTORY
    )

    # STEP 1: Verify exported model version

    exported_version = (
        serving_directory / "VERSION"
    ).read_text().strip()

    if exported_version != champion_version:

        raise RuntimeError(
            "Exported model version does not "
            "match the monitored champion"
        )

    # STEP 2: Load existing champion model

    model = load_model(
        serving_directory / "model.joblib"
    )

    # STEP 3: Select model features

    X = current_df[list(FEATURE_COLUMNS)]

    # STEP 4: Generate predictions

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    # STEP 5: Prepare prediction results

    results = current_df[
        ["vehicle_id", "date"]
    ].copy()

    results["predicted_class"] = predictions

    results["repair_probability"] = probabilities

    results["model_version"] = champion_version

    # STEP 6: Save predictions

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PREDICTIONS_DIR
        / f"predictions_{month_id}.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    logger.info(
        f"Batch predictions saved | "
        f"Month: {month_id} | "
        f"Model version: {champion_version} | "
        f"Predictions: {len(results)} | "
        f"Path: {output_path}"
    )

    return output_path


# ==========================================
# PRODUCTION ORCHESTRATION
# ==========================================

def run_production_pipeline() -> list[dict]:

    logger.info(
        "Starting production orchestration"
    )

    # ==========================================
    # STEP 1: DISCOVER INCOMING BATCHES
    # ==========================================

    discovered_batches = discover_batches()

    manifest = load_manifest()

    # Include accepted batches that have not
    # completed monitoring.

    pending_batches = [

        month_id

        for month_id, record in manifest.items()

        if record["status"] == "accepted"

        and record.get("action")
        == "PENDING_MONITORING"
    ]

    batches = sorted(
        set(discovered_batches)
        | set(pending_batches)
    )

    if not batches:

        logger.info(
            "No production batches available"
        )

        return []

    # ==========================================
    # STEP 2: LOAD VEHICLE REFERENCE DATA
    # ==========================================

    vehicles = read_with_retry(
        HISTORY_DIR / "vehicles.csv"
    )

    results = []

    # ==========================================
    # STEP 3: PROCESS BATCHES CHRONOLOGICALLY
    # ==========================================

    for month_id in batches:

        logger.info(
            f"Processing production month: {month_id}"
        )

        manifest = load_manifest()

        previous_record = manifest.get(month_id)

        # Resume an accepted batch if the previous
        # execution stopped before completion.

        if (
            previous_record is not None
            and previous_record["status"] == "accepted"
            and previous_record.get("action")
            == "PENDING_MONITORING"
        ):

            batch_hash = previous_record["batch_hash"]

        else:

            # Reuse existing validation,
            # archiving and duplicate detection.

            batch_result = process_batch(
                month_id=month_id,
                vehicles=vehicles
            )

            # Skip unchanged batches, invalid batches
            # and batches requiring manual review.

            if batch_result["action"] != (
                "PENDING_MONITORING"
            ):

                results.append(batch_result)

                continue

            batch_hash = batch_result["batch_hash"]

        # ==========================================
        # STEP 4: LOAD VERIFIED ACCEPTED DATA
        # ==========================================

        telemetry, _ = load_accepted_batch(
            month_id=month_id,
            batch_hash=batch_hash
        )

        # ==========================================
        # STEP 5: PREPARE UNLABELLED FEATURES
        # ==========================================

        current_df = prepare_features(
            vehicles=vehicles,
            telemetry_dict={
                month_id: telemetry
            },
            include_target=False
        )

        # ==========================================
        # STEP 6: MONITOR AND CONDITIONALLY RETRAIN
        # ==========================================

        result = production_pipeline(
            current_df=current_df,
            window_id=month_id,
            auto_retrain=True
        )

        result["batch_hash"] = batch_hash

        result["prediction_path"] = None

        # ==========================================
        # STEP 7: CONDITIONAL PREDICTION SAVING
        # ==========================================

        # Save predictions only when no significant
        # persistent drift alert has been triggered.

        if result["alert_decision"] in (
            "ok",
            "WARN: investigate"
        ):

            prediction_path = save_batch_predictions(
                current_df=current_df,
                month_id=month_id,
                champion_version=result[
                    "champion_version"
                ]
            )

            result["prediction_path"] = str(
                prediction_path
            )

        else:

            logger.warning(
                f"Predictions withheld | "
                f"Month: {month_id} | "
                f"Alert: {result['alert_decision']}"
            )

        # ==========================================
        # STEP 8: UPDATE BATCH MANIFEST
        # ==========================================

        manifest = load_manifest()

        updated_manifest = update_manifest(
            manifest=manifest,
            month_id=month_id,
            batch_hash=batch_hash,
            status="accepted",
            action=result["action"],
            reason=result["reason"],
            champion_version=result[
                "champion_version"
            ]
        )

        save_manifest(
            updated_manifest
        )

        results.append(result)

        logger.info(
            f"Production batch completed | "
            f"Month: {month_id} | "
            f"Action: {result['action']}"
        )

    logger.info(
        "Production orchestration completed"
    )

    return results


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )
    )

    initial_training_pipeline()