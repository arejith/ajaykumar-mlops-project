import logging

from pathlib import Path

import pandas as pd

from src.core.config import (
    HISTORY_YEAR,
    HISTORY_MONTHS
)

from src.data_ingestion.ingestion import (
    HISTORY_DIR,
    load_history,
    load_batch
)

from src.data_ingestion.batch_processing import ACCEPTED_DIR

from src.data_ingestion.batch_manifest import (
    MANIFEST_PATH,
    HASH_PATTERN,
    validate_month_id,
    calculate_batch_hash,
    load_manifest
)


logger = logging.getLogger(__name__)


# ==========================================
# ACCEPTED BATCH DISCOVERY
# ==========================================

def get_accepted_batches(
    through_period: str,
    manifest_path: Path = MANIFEST_PATH
) -> dict[str, str]:

    validate_month_id(through_period)

    manifest = load_manifest(manifest_path)

    accepted_batches = {

        month_id: record["batch_hash"]

        for month_id, record in sorted(
            manifest.items()
        )

        if (
            record["status"] == "accepted"
            and month_id <= through_period
        )
    }

    logger.info(
        f"Accepted batches identified | "
        f"Through period: {through_period} | "
        f"Accepted months: {len(accepted_batches)}"
    )

    return accepted_batches


# ==========================================
# VERIFIED ARCHIVE LOADING
# ==========================================

def load_accepted_batch(
    month_id: str,
    batch_hash: str,
    accepted_dir: Path = ACCEPTED_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:

    validate_month_id(month_id)

    if (
        not isinstance(batch_hash, str)
        or not HASH_PATTERN.fullmatch(batch_hash)
    ):

        raise ValueError("Invalid batch hash")

    archive_path = (
        Path(accepted_dir)
        / month_id
        / batch_hash
    )

    if not archive_path.is_dir():

        raise FileNotFoundError(
            f"Accepted batch archive not found: "
            f"{archive_path}"
        )

    # Verify archived data integrity

    archived_hash = calculate_batch_hash(
        month_id,
        archive_path
    )

    if archived_hash != batch_hash:

        raise RuntimeError(
            f"Archived batch integrity check failed: "
            f"{month_id}"
        )

    # Reuse existing ingestion function

    year, month = map(
        int,
        month_id.split("-")
    )

    telemetry, repairs = load_batch(
        year=year,
        month=month,
        dir_path=archive_path
    )

    # Detect changes during ingestion

    if calculate_batch_hash(
        month_id,
        archive_path
    ) != batch_hash:

        raise RuntimeError(
            f"Archived batch changed during loading: "
            f"{month_id}"
        )

    logger.info(
        f"Accepted batch loaded | "
        f"Month: {month_id} | "
        f"Telemetry rows: {len(telemetry)} | "
        f"Repair rows: {len(repairs)}"
    )

    return telemetry, repairs


# ==========================================
# REPAIR COVERAGE VALIDATION
# ==========================================

def validate_repair_coverage(
    repairs_dict: dict[str, pd.DataFrame],
    start_period: str,
    through_period: str
) -> None:

    validate_month_id(start_period)

    validate_month_id(through_period)

    if start_period > through_period:

        raise ValueError(
            "Invalid repair coverage period"
        )

    expected_months = {

        str(period)

        for period in pd.period_range(
            start=start_period,
            end=through_period,
            freq="M"
        )
    }

    available_months = set(
        repairs_dict.keys()
    )

    missing_months = (
        expected_months
        - available_months
    )

    if missing_months:

        raise ValueError(
            f"Missing repair coverage for months: "
            f"{sorted(missing_months)}"
        )

    for month_id in expected_months:

        if not isinstance(
            repairs_dict[month_id],
            pd.DataFrame
        ):

            raise ValueError(
                f"Invalid repair dataset: {month_id}"
            )

    logger.info(
        f"Repair coverage verified | "
        f"Start: {start_period} | "
        f"End: {through_period}"
    )


# ==========================================
# ACCUMULATED RETRAINING DATASET
# ==========================================

def load_accepted_dataset(
    through_period: str,
    history_year: int = HISTORY_YEAR,
    history_months: int = HISTORY_MONTHS,
    history_dir: Path = HISTORY_DIR,
    accepted_dir: Path = ACCEPTED_DIR,
    manifest_path: Path = MANIFEST_PATH
) -> tuple[
    pd.DataFrame,
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame]
]:

    validate_month_id(through_period)

    history_start = (
        f"{history_year:04d}-01"
    )

    history_end = (
        f"{history_year:04d}-{history_months:02d}"
    )

    validate_month_id(history_start)

    validate_month_id(history_end)

    if through_period < history_end:

        raise ValueError(
            "Requested period precedes "
            "historical dataset end"
        )

    logger.info(
        f"Loading accumulated training dataset | "
        f"Through period: {through_period}"
    )

    # STEP 1: Identify accepted batches

    accepted_batches = get_accepted_batches(
        through_period=through_period,
        manifest_path=manifest_path
    )

    # STEP 2: Prevent overlap with historical data

    overlapping_months = [

        month_id

        for month_id in accepted_batches

        if month_id <= history_end
    ]

    if overlapping_months:

        raise ValueError(
            f"Accepted batches overlap historical data: "
            f"{overlapping_months}"
        )

    # STEP 3: Check production month coverage
    # before loading historical datasets

    required_production_months = {

        str(period)

        for period in pd.period_range(
            start=(
                pd.Period(history_end, freq="M")
                + 1
            ),
            end=through_period,
            freq="M"
        )
    }

    missing_production_months = (
        required_production_months
        - set(accepted_batches)
    )

    if missing_production_months:

        raise ValueError(
            f"Missing accepted production months: "
            f"{sorted(missing_production_months)}"
        )

    # STEP 4: Load historical datasets

    vehicles, telemetry_dict, repairs_dict = (
        load_history(
            year=history_year,
            months=history_months,
            dir_path=Path(history_dir)
        )
    )

    telemetry_dict = telemetry_dict.copy()

    repairs_dict = repairs_dict.copy()

    # STEP 5: Load accepted production batches

    for month_id, batch_hash in (
        accepted_batches.items()
    ):

        telemetry, repairs = load_accepted_batch(
            month_id=month_id,
            batch_hash=batch_hash,
            accepted_dir=accepted_dir
        )

        telemetry_dict[month_id] = telemetry

        repairs_dict[month_id] = repairs

    # STEP 6: Verify complete repair coverage

    validate_repair_coverage(
        repairs_dict=repairs_dict,
        start_period=history_start,
        through_period=through_period
    )

    # STEP 7: Verify matching monthly datasets

    if set(telemetry_dict) != set(repairs_dict):

        raise ValueError(
            "Telemetry and repair months do not match"
        )

    # STEP 8: Log accumulated dataset information

    logger.info(
        f"Accumulated dataset loaded | "
        f"Vehicles: {len(vehicles)} | "
        f"Months: {len(telemetry_dict)} | "
        f"Telemetry records: "
        f"{sum(len(df) for df in telemetry_dict.values())} | "
        f"Repair records: "
        f"{sum(len(df) for df in repairs_dict.values())}"
    )

    return vehicles, telemetry_dict, repairs_dict