import logging
import shutil

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data_ingestion.ingestion import DATA_DIR, load_batch

from src.data_preparation.preprocessing import preprocess_dataset

from src.data_validation.checks import validate_dataset

from src.data_ingestion.batch_discovery import INCOMING_DIR

from src.data_ingestion.batch_manifest import (
    MANIFEST_PATH,
    validate_month_id,
    calculate_batch_hash,
    load_manifest,
    save_manifest,
    should_process_batch,
    update_manifest
)


logger = logging.getLogger(__name__)

ACCEPTED_DIR = DATA_DIR / "accepted"

QUARANTINE_DIR = DATA_DIR / "quarantine"


# ==========================================
# MONTHLY DATA VALIDATION
# ==========================================

def validate_batch_period(
    df: pd.DataFrame,
    date_column: str,
    month_id: str
) -> None:

    validate_month_id(month_id)

    if date_column not in df.columns:

        raise ValueError(
            f"Missing date column: {date_column}"
        )

    dates = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    if dates.isna().any():

        raise ValueError(
            f"Invalid dates in {date_column}"
        )

    expected_period = pd.Period(
        month_id,
        freq="M"
    )

    invalid_records = (
        dates.dt.to_period("M")
        != expected_period
    )

    if invalid_records.any():

        raise ValueError(
            f"Records outside expected batch period "
            f"{month_id} | "
            f"Affected records: {invalid_records.sum()}"
        )


# ==========================================
# BATCH ARCHIVING
# ==========================================

def archive_batch(
    month_id: str,
    batch_hash: str,
    source_dir: Path,
    destination_dir: Path
) -> Path:

    validate_month_id(month_id)

    source_dir = Path(source_dir)

    destination_dir = Path(destination_dir)

    if calculate_batch_hash(
        month_id,
        source_dir
    ) != batch_hash:

        raise RuntimeError(
            "Batch contents changed during processing"
        )

    month_directory = destination_dir / month_id

    month_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    archive_directory = (
        month_directory / batch_hash
    )

    # Reuse an existing identical archive

    if archive_directory.exists():

        if calculate_batch_hash(
            month_id,
            archive_directory
        ) != batch_hash:

            raise RuntimeError(
                "Archived batch integrity check failed"
            )

        return archive_directory

    # Stage both files before publishing the archive

    with TemporaryDirectory(
        dir=month_directory
    ) as temporary_directory:

        staged_directory = (
            Path(temporary_directory) / "batch"
        )

        staged_directory.mkdir()

        for dataset_type in (
            "telemetry",
            "repairs"
        ):

            filename = (
                f"{dataset_type}_{month_id}.csv"
            )

            shutil.copy2(
                source_dir / filename,
                staged_directory / filename
            )

        archived_hash = calculate_batch_hash(
            month_id,
            staged_directory
        )

        if archived_hash != batch_hash:

            raise RuntimeError(
                "Archived batch integrity check failed"
            )

        staged_directory.rename(
            archive_directory
        )

    logger.info(
        f"Batch archived | "
        f"Month: {month_id} | "
        f"Destination: {archive_directory}"
    )

    return archive_directory


# ==========================================
# BATCH PREPARATION AND VALIDATION
# ==========================================

def validate_incoming_batch(
    vehicles: pd.DataFrame,
    telemetry: pd.DataFrame,
    repairs: pd.DataFrame,
    month_id: str
) -> tuple[pd.DataFrame, pd.DataFrame]:

    clean_vehicles = preprocess_dataset(
        vehicles,
        "vehicles"
    )

    validate_dataset(
        clean_vehicles,
        "vehicles",
        strict=True
    )

    # Validate telemetry dataset

    try:

        clean_telemetry = preprocess_dataset(
            telemetry,
            "telemetry"
        )

        validate_dataset(
            clean_telemetry,
            "telemetry",
            ref_df=clean_vehicles,
            strict=True
        )

        if clean_telemetry.empty:

            raise ValueError(
                "Incoming telemetry dataset is empty"
            )

        validate_batch_period(
            clean_telemetry,
            "date",
            month_id
        )

    except ValueError as error:

        raise ValueError(
            f"telemetry_{month_id}.csv: {error}"
        ) from error

    # Validate repairs dataset

    try:

        clean_repairs = preprocess_dataset(
            repairs,
            "repairs"
        )

        validate_dataset(
            clean_repairs,
            "repairs",
            ref_df=clean_vehicles,
            strict=True
        )

        validate_batch_period(
            clean_repairs,
            "repair_date",
            month_id
        )

    except ValueError as error:

        raise ValueError(
            f"repairs_{month_id}.csv: {error}"
        ) from error

    return clean_telemetry, clean_repairs

# ==========================================
# PROCESS INDIVIDUAL BATCH
# ==========================================

def process_batch(
    month_id: str,
    vehicles: pd.DataFrame,
    incoming_dir: Path = INCOMING_DIR,
    accepted_dir: Path = ACCEPTED_DIR,
    quarantine_dir: Path = QUARANTINE_DIR,
    manifest_path: Path = MANIFEST_PATH
) -> dict:

    validate_month_id(month_id)

    incoming_dir = Path(incoming_dir)

    logger.info(
        f"Starting batch processing: {month_id}"
    )

    # STEP 1: Load existing processing history

    manifest = load_manifest(manifest_path)

    # STEP 2: Calculate incoming batch hash

    batch_hash = calculate_batch_hash(
        month_id,
        incoming_dir
    )

    # STEP 3: Determine processing decision

    decision = should_process_batch(
        manifest,
        month_id,
        batch_hash
    )

    result = {
        "month_id": month_id,
        "batch_hash": batch_hash,
        "decision": decision,
        "status": None,
        "action": None,
        "reason": None,
        "archive_path": None,
        "telemetry_rows": None,
        "repair_rows": None
    }

    # STEP 4: Skip previously processed batches

    if decision == "SKIP":

        result["status"] = (
            manifest[month_id]["status"]
        )

        result["action"] = "SKIP"

        result["reason"] = (
            "Batch contents already processed"
        )

        logger.info(
            f"Skipping unchanged batch: {month_id}"
        )

        return result

    # STEP 5: Prevent automatic revision
    # of previously accepted batches

    if decision == "REVIEW":

        result["status"] = "review"

        result["action"] = "REVIEW"

        result["reason"] = (
            "Previously accepted batch has changed"
        )

        logger.warning(
            f"Manual review required: {month_id}"
        )

        return result

    # STEP 6: Validate reference dataset separately

    clean_vehicles = preprocess_dataset(
        vehicles,
        "vehicles"
    )

    validate_dataset(
        clean_vehicles,
        "vehicles",
        strict=True
    )

    # STEP 7: Load and validate incoming batch

    year, month = map(
        int,
        month_id.split("-")
    )

    try:

        telemetry, repairs = load_batch(
            year=year,
            month=month,
            dir_path=incoming_dir
        )

        clean_telemetry, clean_repairs = (
            validate_incoming_batch(
                vehicles=vehicles,
                telemetry=telemetry,
                repairs=repairs,
                month_id=month_id
            )
        )

    except (
        ValueError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeError
    ) as error:

        # STEP 8A: Quarantine invalid batches

        logger.error(
            f"Batch validation failed | "
            f"Month: {month_id} | "
            f"Reason: {error}"
        )

        archive_path = archive_batch(
            month_id=month_id,
            batch_hash=batch_hash,
            source_dir=incoming_dir,
            destination_dir=quarantine_dir
        )

        updated_manifest = update_manifest(
            manifest=manifest,
            month_id=month_id,
            batch_hash=batch_hash,
            status="rejected",
            action="FIX_DATA",
            reason=str(error)
        )

        save_manifest(
            updated_manifest,
            manifest_path
        )

        result.update({
            "status": "rejected",
            "action": "FIX_DATA",
            "reason": str(error),
            "archive_path": str(archive_path)
        })

        return result

    # STEP 8B: Archive valid batches

    archive_path = archive_batch(
        month_id=month_id,
        batch_hash=batch_hash,
        source_dir=incoming_dir,
        destination_dir=accepted_dir
    )

    # STEP 9: Record successful data validation

    updated_manifest = update_manifest(
        manifest=manifest,
        month_id=month_id,
        batch_hash=batch_hash,
        status="accepted",
        action="PENDING_MONITORING",
        reason="Batch validation passed"
    )

    save_manifest(
        updated_manifest,
        manifest_path
    )

    result.update({
        "status": "accepted",
        "action": "PENDING_MONITORING",
        "reason": "Batch validation passed",
        "archive_path": str(archive_path),
        "telemetry_rows": len(clean_telemetry),
        "repair_rows": len(clean_repairs)
    })

    logger.info(
        f"Batch accepted | "
        f"Month: {month_id} | "
        f"Telemetry rows: {len(clean_telemetry)} | "
        f"Repair rows: {len(clean_repairs)}"
    )

    return result