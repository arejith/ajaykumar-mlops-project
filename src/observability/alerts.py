import logging
import math

from src.core.config import (
    PSI_WARNING_THRESHOLD,
    PSI_ACTION_THRESHOLD,
    CONSECUTIVE_WINDOWS
)

logger = logging.getLogger(__name__)


def alert(
    psi_history,
    warn: float = PSI_WARNING_THRESHOLD,
    act: float = PSI_ACTION_THRESHOLD,
    windows: int = CONSECUTIVE_WINDOWS
) -> str:

    # Validate alert configuration
    if not 0 <= warn < act:
        raise ValueError("Invalid PSI thresholds")

    if windows < 1:
        raise ValueError("Invalid monitoring window count")

    # Retrieve recent monitoring windows
    last = psi_history[-windows:]

    # Validate PSI values
    if any(not math.isfinite(v) or v < 0 for v in last):
        raise ValueError("Invalid PSI history")

    # Significant persistent drift
    if len(last) == windows and all(
        v >= act for v in last
    ):

        logger.warning(
            f"Action threshold exceeded | PSI: {last}"
        )

        return "ACT: retrain candidate"

    # Moderate persistent drift
    if len(last) == windows and all(
        v >= warn for v in last
    ):

        logger.warning(
            f"Warning threshold exceeded | PSI: {last}"
        )

        return "WARN: investigate"

    logger.info(
        f"No persistent drift detected | PSI: {last}"
    )

    return "ok"

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    assert alert([]) == "ok"

    assert alert([0.31]) == "ok"

    assert alert([0.03, 0.04]) == "ok"

    assert alert([0.04, 0.31]) == "ok"

    assert alert([0.12, 0.15]) == "WARN: investigate"

    assert alert([0.28, 0.31]) == "ACT: retrain candidate"

    assert alert([0.31, 0.04]) == "ok"

    assert alert([0.15, 0.31]) == "WARN: investigate"

    print("All alert checks passed.")