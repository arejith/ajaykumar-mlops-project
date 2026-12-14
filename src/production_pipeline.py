import logging

import pandas as pd

from src.experiment_tracking import initialize_experiment
from src.model_registry import get_champion
from src.monitoring import monitor_champion
from src.retrain import retrain_candidate


logger = logging.getLogger(__name__)


def production_pipeline(
    current_df: pd.DataFrame,
    window_id: str,
    train_df: pd.DataFrame | None = None,
    evaluation_df: pd.DataFrame | None = None,
    data_hash: str | None = None
) -> dict:

    logger.info(
        f"Starting production pipeline | Window: {window_id}"
    )

    # ==========================================
    # INITIALIZE EXPERIMENT
    # ==========================================

    initialize_experiment()

    # ==========================================
    # RETRIEVE CURRENT CHAMPION
    # ==========================================

    champion = get_champion()

    if champion is None:

        raise RuntimeError(
            "No registered champion available"
        )

    champion_run_id = champion.run_id

    champion_version = str(champion.version)

    logger.info(
        f"Current champion | "
        f"Version: {champion_version} | "
        f"Run ID: {champion_run_id}"
    )

    # ==========================================
    # MONITOR CURRENT DATA
    # ==========================================

    _, max_psi, alert_decision = monitor_champion(
        champion_run_id=champion_run_id,
        current_df=current_df,
        window_id=window_id
    )

    # ==========================================
    # INITIALIZE OPERATIONAL RESULT
    # ==========================================

    result = {
        "window_id": window_id,
        "max_psi": max_psi,
        "alert_decision": alert_decision,
        "monitored_champion_run_id": champion_run_id,
        "monitored_champion_version": champion_version,
        "champion_version": champion_version,
        "retrained": False,
        "promoted": False,
        "retraining_result": None
    }

    # ==========================================
    # NO PERSISTENT DRIFT
    # ==========================================

    if alert_decision == "ok":

        result["action"] = "WAIT"

        result["reason"] = (
            "No persistent drift detected"
        )

    # ==========================================
    # MODERATE PERSISTENT DRIFT
    # ==========================================

    elif alert_decision == "WARN: investigate":

        result["action"] = "INVESTIGATE"

        result["reason"] = (
            "Persistent moderate drift detected"
        )

    # ==========================================
    # SIGNIFICANT PERSISTENT DRIFT
    # ==========================================

    elif alert_decision == "ACT: retrain candidate":

        # Check availability of prepared datasets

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

            # Reuse existing retraining function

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

    # ==========================================
    # INVALID MONITORING DECISION
    # ==========================================

    else:

        raise ValueError(
            f"Unknown monitoring decision: {alert_decision}"
        )

    # ==========================================
    # LOG OPERATIONAL DECISION
    # ==========================================

    logger.info(
        f"Production pipeline completed | "
        f"Window: {window_id} | "
        f"Maximum PSI: {max_psi:.4f} | "
        f"Action: {result['action']} | "
        f"Monitored champion: "
        f"{result['monitored_champion_version']} | "
        f"Current champion: "
        f"{result['champion_version']} | "
        f"Reason: {result['reason']}"
    )

    return result