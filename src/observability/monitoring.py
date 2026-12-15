import json
import logging
import math

from pathlib import Path
from tempfile import NamedTemporaryFile

import mlflow
import pandas as pd

from src.core.config import MONITORING_HISTORY_PATH
from src.observability.drift import drift_report
from src.observability.alerts import alert
import re

from src.training.experiment_tracking import load_reference_features

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HISTORY_PATH = PROJECT_ROOT / MONITORING_HISTORY_PATH
def get_champion_history_path(
    run_id: str,
    history_path: Path = HISTORY_PATH
) -> Path:

    if (
        not isinstance(run_id, str)
        or not re.fullmatch(r"[a-fA-F0-9]{32}", run_id)
    ):

        raise ValueError("Invalid champion run ID")

    history_path = Path(history_path)

    champion_history_path = (
        history_path.parent
        / run_id
        / history_path.name
    )

    return champion_history_path

def load_history(
    path: Path = HISTORY_PATH
) -> dict[str, float]:

    path = Path(path)

    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        history = json.load(file)

    if not isinstance(history, dict):
        raise ValueError("Invalid monitoring history")

    for window_id, value in history.items():

        period = pd.Period(window_id, freq="M")

        if str(period) != window_id:
            raise ValueError("Invalid monitoring window")

        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Invalid historical PSI")

    return history

def save_history(
    history: dict[str, float],
    path: Path = HISTORY_PATH
) -> None:

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False
    ) as file:

        json.dump(
            history,
            file,
            indent=4,
            sort_keys=True,
            allow_nan=False
        )

        temp_path = Path(file.name)

    temp_path.replace(path)

    logger.info(
        f"Monitoring history saved: {path}"
    )

def consecutive_history(
    history: dict[str, float],
    window_id: str
) -> list[float]:

    period = pd.Period(window_id, freq="M")

    values = []

    while str(period) in history:

        values.append(history[str(period)])

        period -= 1

    return values[::-1]


def log_monitoring(
    report: pd.DataFrame,
    window_id: str,
    max_psi: float,
    decision: str,
    champion_run_id: str | None = None
) -> None:

    with mlflow.start_run(
        run_name=f"monitoring_{window_id}"
    ):

        mlflow.log_params({
            "window_id": window_id,
            "monitoring_decision": decision
        })
        if champion_run_id is not None:

            mlflow.log_param(
                "champion_run_id",
                champion_run_id
            )

        mlflow.log_metric(
            "max_psi",
            max_psi
        )

        for _, row in report.iterrows():

            feature = row["feature"]

            if pd.notna(row["psi"]):

                mlflow.log_metric(
                    f"psi_{feature}",
                    float(row["psi"])
                )

            mlflow.log_metric(
                f"missing_rate_change_{feature}",
                float(row["missing_rate_change"])
            )

        mlflow.log_text(
            report.to_csv(index=False),
            "drift_report.csv"
        )

def monitor(
    ref: pd.DataFrame,
    cur: pd.DataFrame,
    window_id: str,
    history_path: Path = HISTORY_PATH,
    champion_run_id: str | None = None
) -> tuple[pd.DataFrame, float, str]:

    # Validate monitoring window
    period = pd.Period(window_id, freq="M")

    if str(period) != window_id:
        raise ValueError(
            "Expected window format YYYY-MM"
        )

    # Load previous monitoring history
    history = load_history(history_path)

    # Prevent out-of-order processing
    if history and window_id < max(history):

        raise ValueError(
            "Cannot process an older monitoring window"
        )

    # Calculate feature-level drift
    report = drift_report(ref, cur)

    # Extract numerical PSI values
    psi_values = report["psi"].dropna()

    if psi_values.empty:
        raise ValueError("No PSI values available")

    max_psi = float(psi_values.max())

    if not math.isfinite(max_psi) or max_psi < 0:
        raise ValueError("Invalid maximum PSI")

    # Update current monitoring window
    history[window_id] = max_psi

    # Extract consecutive monitoring history
    psi_history = consecutive_history(
        history,
        window_id
    )

    # Apply predefined alert policy
    decision = alert(psi_history)

    if champion_run_id is None:

        log_monitoring(report,window_id,max_psi,decision)

    else:

        log_monitoring(report,window_id,max_psi,decision,
            champion_run_id=champion_run_id
        )
    # Persist monitoring history
    save_history(
        history,
        history_path
    )

    logger.info(
        f"Monitoring completed | "
        f"Window: {window_id} | "
        f"Maximum PSI: {max_psi:.4f} | "
        f"Decision: {decision}"
    )

    return report, max_psi, decision

def monitor_champion(
    champion_run_id: str,
    current_df: pd.DataFrame,
    window_id: str,
    history_path: Path = HISTORY_PATH
) -> tuple[pd.DataFrame, float, str]:

    # STEP 1: Determine champion-specific history path

    champion_history_path = (
        get_champion_history_path(
            run_id=champion_run_id,
            history_path=history_path
        )
    )

    # STEP 2: Load champion training features

    reference_df = load_reference_features(
        champion_run_id
    )

    logger.info(
        f"Monitoring champion | "
        f"Run ID: {champion_run_id} | "
        f"Window: {window_id} | "
        f"Reference records: {len(reference_df)} | "
        f"Current records: {len(current_df)}"
    )

    # STEP 3: Reuse existing monitoring implementation

    report, max_psi, decision = monitor(
        ref=reference_df,
        cur=current_df,
        window_id=window_id,
        history_path=champion_history_path,
        champion_run_id=champion_run_id
    )

    return report, max_psi, decision

if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    from src.data_preparation.dataset import prepare_dataset
    from src.training.experiment_tracking import (
        initialize_experiment
    )

    logging.basicConfig(level=logging.INFO)

    initialize_experiment()

    train_df, _, _ = prepare_dataset()

    ref = train_df.copy()

    with TemporaryDirectory() as directory:

        test_path = (
            Path(directory) / "test_history.json"
        )

        # TEST 1: No drift
        cur = ref.copy()

        _, score, decision = monitor(
            ref, cur, "2025-01", test_path
        )

        assert decision == "ok"

        # TEST 2: First shifted window
        cur = ref.copy()
        cur["max_engine_temp_c"] += 20

        _, score, decision = monitor(
            ref, cur, "2025-02", test_path
        )

        assert score >= 0.25
        assert decision == "ok"

        # TEST 3: Repeat the same window
        _, score, decision = monitor(
            ref, cur, "2025-02", test_path
        )

        assert decision == "ok"
        assert len(load_history(test_path)) == 2

        # TEST 4: Consecutive significant drift
        cur = ref.copy()
        cur["max_engine_temp_c"] += 25

        _, score, decision = monitor(
            ref, cur, "2025-03", test_path
        )

        assert score >= 0.25
        assert decision == "ACT: retrain candidate"

        print("\nMonitoring history:")
        print(load_history(test_path))

        print("\nAll monitoring checks passed.")