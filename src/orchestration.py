import logging

from sklearn.ensemble import RandomForestClassifier

from src.config import N_ESTIMATORS, MAX_DEPTH

from src.experiment_tracking import (
    initialize_experiment,
    run_experiment
)

from src.model_comparison import compare_models

from src.model_registry import (
    register_model,
    set_champion,
    export_champion,
    get_champion
)

from src.final_evaluation import final_evaluation


logger = logging.getLogger(__name__)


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

    return selected_version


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