import hashlib
import json
import logging
import os
import re

from pathlib import Path
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile

from src.data_ingestion.batch_discovery import INCOMING_DIR


logger = logging.getLogger(__name__)

MANIFEST_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "production"
    / "batch_manifest.json"
)

VALID_STATUSES = {
    "accepted",
    "rejected"
}

PERIOD_PATTERN = re.compile(
    r"[0-9]{4}-(?:0[1-9]|1[0-2])"
)

HASH_PATTERN = re.compile(r"[a-f0-9]{64}")


# ==========================================
# BATCH IDENTIFIER VALIDATION
# ==========================================

def validate_month_id(month_id: str) -> None:

    if (
        not isinstance(month_id, str)
        or not PERIOD_PATTERN.fullmatch(month_id)
        or month_id.startswith("0000")
    ):

        raise ValueError(
            "Expected month_id in YYYY-MM format"
        )


# ==========================================
# FILE HASHING
# ==========================================

def calculate_file_hash(file_path: Path) -> str:

    hasher = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


def calculate_batch_hash(
    month_id: str,
    incoming_dir: Path = INCOMING_DIR
) -> str:

    validate_month_id(month_id)

    incoming_dir = Path(incoming_dir)

    telemetry_path = (
        incoming_dir / f"telemetry_{month_id}.csv"
    )

    repairs_path = (
        incoming_dir / f"repairs_{month_id}.csv"
    )

    telemetry_hash = calculate_file_hash(
        telemetry_path
    )

    repairs_hash = calculate_file_hash(
        repairs_path
    )

    combined = (
        f"{month_id}:"
        f"{telemetry_hash}:"
        f"{repairs_hash}"
    )

    return hashlib.sha256(
        combined.encode("utf-8")
    ).hexdigest()


# ==========================================
# MANIFEST VALIDATION
# ==========================================

def validate_manifest(manifest: dict) -> None:

    if not isinstance(manifest, dict):

        raise ValueError(
            "Manifest must be a dictionary"
        )

    for month_id, record in manifest.items():

        validate_month_id(month_id)

        if not isinstance(record, dict):

            raise ValueError(
                f"Invalid manifest record: {month_id}"
            )

        if record.get("status") not in VALID_STATUSES:

            raise ValueError(
                f"Invalid batch status: {month_id}"
            )

        batch_hash = record.get("batch_hash")

        if (
            not isinstance(batch_hash, str)
            or not HASH_PATTERN.fullmatch(batch_hash)
        ):

            raise ValueError(
                f"Invalid batch hash: {month_id}"
            )


# ==========================================
# LOAD MANIFEST
# ==========================================

def load_manifest(
    path: Path = MANIFEST_PATH
) -> dict:

    path = Path(path)

    if not path.exists():

        logger.info(
            "No existing batch manifest found"
        )

        return {}

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    validate_manifest(manifest)

    logger.info(
        f"Manifest loaded | "
        f"Recorded batches: {len(manifest)}"
    )

    return manifest


# ==========================================
# SAVE MANIFEST
# ==========================================

def save_manifest(
    manifest: dict,
    path: Path = MANIFEST_PATH
) -> None:

    validate_manifest(manifest)

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = None

    try:

        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            suffix=".tmp"
        ) as file:

            temp_path = Path(file.name)

            json.dump(
                manifest,
                file,
                indent=4,
                sort_keys=True,
                allow_nan=False
            )

            file.flush()

            os.fsync(file.fileno())

        temp_path.replace(path)

    finally:

        if temp_path is not None:

            temp_path.unlink(missing_ok=True)

    logger.info(
        f"Batch manifest saved | "
        f"Recorded batches: {len(manifest)}"
    )


# ==========================================
# BATCH PROCESSING DECISION
# ==========================================

def should_process_batch(
    manifest: dict,
    month_id: str,
    batch_hash: str
) -> str:

    validate_manifest(manifest)

    validate_month_id(month_id)

    if (
        not isinstance(batch_hash, str)
        or not HASH_PATTERN.fullmatch(batch_hash)
    ):

        raise ValueError("Invalid batch hash")

    previous_record = manifest.get(month_id)

    # New batch
    if previous_record is None:

        return "PROCESS"

    # Previously processed and unchanged
    if previous_record["batch_hash"] == batch_hash:

        return "SKIP"

    # Corrected rejected batch
    if previous_record["status"] == "rejected":

        return "REPROCESS"

    # Previously accepted batch has changed
    return "REVIEW"


# ==========================================
# UPDATE MANIFEST
# ==========================================

def update_manifest(
    manifest: dict,
    month_id: str,
    batch_hash: str,
    status: str,
    action: str,
    reason: str,
    champion_version: str | None = None
) -> dict:

    validate_manifest(manifest)

    validate_month_id(month_id)

    updated_manifest = manifest.copy()

    updated_manifest[month_id] = {
        "batch_hash": batch_hash,
        "status": status,
        "action": action,
        "reason": reason,
        "champion_version": champion_version,
        "processed_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    validate_manifest(updated_manifest)

    return updated_manifest

# ==========================================
# MANUAL VERIFICATION
# ==========================================

if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    logging.basicConfig(level=logging.INFO)

    with TemporaryDirectory() as directory:

        incoming = Path(directory)

        manifest_path = (
            incoming / "batch_manifest.json"
        )

        month_id = "2025-07"

        telemetry_path = (
            incoming / f"telemetry_{month_id}.csv"
        )

        repairs_path = (
            incoming / f"repairs_{month_id}.csv"
        )

        telemetry_path.write_text(
            "synthetic telemetry"
        )

        repairs_path.write_text(
            "synthetic repairs"
        )

        # TEST 1: No existing manifest

        manifest = load_manifest(manifest_path)

        assert manifest == {}

        print("PASS: Empty manifest")

        # TEST 2: New batch

        batch_hash = calculate_batch_hash(
            month_id,
            incoming
        )

        assert should_process_batch(
            manifest,
            month_id,
            batch_hash
        ) == "PROCESS"

        print("PASS: New batch")

        # TEST 3: Accepted batch

        manifest = update_manifest(
            manifest=manifest,
            month_id=month_id,
            batch_hash=batch_hash,
            status="accepted",
            action="WAIT",
            reason="Synthetic test",
            champion_version="3"
        )

        assert should_process_batch(
            manifest,
            month_id,
            batch_hash
        ) == "SKIP"

        print("PASS: Accepted batch skipped")

        # TEST 4: Persistence

        save_manifest(
            manifest,
            manifest_path
        )

        restored_manifest = load_manifest(
            manifest_path
        )

        assert restored_manifest == manifest

        print("PASS: Manifest persistence")

        # TEST 5: Modified accepted batch

        telemetry_path.write_text(
            "modified synthetic telemetry"
        )

        new_hash = calculate_batch_hash(
            month_id,
            incoming
        )

        assert new_hash != batch_hash

        assert should_process_batch(
            manifest,
            month_id,
            new_hash
        ) == "REVIEW"

        print("PASS: Modified accepted batch")

        # TEST 6: Rejected batch

        manifest = update_manifest(
            manifest=manifest,
            month_id=month_id,
            batch_hash=batch_hash,
            status="rejected",
            action="FIX_DATA",
            reason="Synthetic validation failure"
        )

        assert should_process_batch(
            manifest,
            month_id,
            batch_hash
        ) == "SKIP"

        print("PASS: Unchanged rejected batch skipped")

        # TEST 7: Corrected rejected batch

        assert should_process_batch(
            manifest,
            month_id,
            new_hash
        ) == "REPROCESS"

        print("PASS: Corrected rejected batch")

        print("\nAll batch manifest checks passed.")