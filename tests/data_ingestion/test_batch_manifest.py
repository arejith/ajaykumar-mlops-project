import hashlib
import json

from datetime import datetime

import pytest

from src.data_ingestion.batch_manifest import (
    validate_month_id,
    calculate_file_hash,
    calculate_batch_hash,
    validate_manifest,
    load_manifest,
    save_manifest,
    should_process_batch,
    update_manifest
)


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def incoming_dir(tmp_path):

    directory = tmp_path / "incoming"

    directory.mkdir()

    return directory


@pytest.fixture
def synthetic_batch(incoming_dir):

    month_id = "2025-07"

    telemetry_path = (
        incoming_dir / f"telemetry_{month_id}.csv"
    )

    repairs_path = (
        incoming_dir / f"repairs_{month_id}.csv"
    )

    telemetry_path.write_text(
        "synthetic telemetry"
    )

    repairs_path.write_text(
        "synthetic repairs"
    )

    return month_id, telemetry_path, repairs_path


@pytest.fixture
def batch_hash(synthetic_batch, incoming_dir):

    month_id, _, _ = synthetic_batch

    return calculate_batch_hash(
        month_id,
        incoming_dir
    )


@pytest.fixture
def accepted_manifest(batch_hash):

    return update_manifest(
        manifest={},
        month_id="2025-07",
        batch_hash=batch_hash,
        status="accepted",
        action="WAIT",
        reason="No persistent drift",
        champion_version="3"
    )


@pytest.fixture
def rejected_manifest(batch_hash):

    return update_manifest(
        manifest={},
        month_id="2025-07",
        batch_hash=batch_hash,
        status="rejected",
        action="FIX_DATA",
        reason="Schema validation failed"
    )


# ==========================================
# MONTH IDENTIFIER VALIDATION
# ==========================================

@pytest.mark.parametrize(
    "month_id",
    [
        "2025-07",
        "2025-12",
        "2026-01"
    ]
)
def test_valid_month_id(month_id):

    validate_month_id(month_id)


@pytest.mark.parametrize(
    "month_id",
    [
        "2025-00",
        "2025-13",
        "2025-7",
        "0000-01",
        "invalid",
        "../2025-07",
        None
    ]
)
def test_invalid_month_id(month_id):

    with pytest.raises(ValueError):

        validate_month_id(month_id)


# ==========================================
# FILE HASH TESTS
# ==========================================

def test_file_hash_correctness(tmp_path):

    file_path = tmp_path / "sample.csv"

    content = b"synthetic data"

    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_file_hash(
        file_path
    ) == expected


def test_file_hash_deterministic(tmp_path):

    file_path = tmp_path / "sample.csv"

    file_path.write_text("synthetic data")

    assert (
        calculate_file_hash(file_path)
        == calculate_file_hash(file_path)
    )


def test_file_hash_changes(tmp_path):

    file_path = tmp_path / "sample.csv"

    file_path.write_text("original")

    original_hash = calculate_file_hash(file_path)

    file_path.write_text("modified")

    updated_hash = calculate_file_hash(file_path)

    assert original_hash != updated_hash


def test_missing_file_hash(tmp_path):

    with pytest.raises(FileNotFoundError):

        calculate_file_hash(
            tmp_path / "missing.csv"
        )


# ==========================================
# BATCH HASH TESTS
# ==========================================

def test_batch_hash_format(batch_hash):

    assert isinstance(batch_hash, str)

    assert len(batch_hash) == 64

    int(batch_hash, 16)


def test_batch_hash_deterministic(
    incoming_dir,
    synthetic_batch
):

    month_id, _, _ = synthetic_batch

    first = calculate_batch_hash(
        month_id,
        incoming_dir
    )

    second = calculate_batch_hash(
        month_id,
        incoming_dir
    )

    assert first == second


def test_batch_hash_changes_with_telemetry(
    incoming_dir,
    synthetic_batch,
    batch_hash
):

    month_id, telemetry_path, _ = synthetic_batch

    telemetry_path.write_text(
        "corrected telemetry"
    )

    new_hash = calculate_batch_hash(
        month_id,
        incoming_dir
    )

    assert new_hash != batch_hash


def test_batch_hash_changes_with_repairs(
    incoming_dir,
    synthetic_batch,
    batch_hash
):

    month_id, _, repairs_path = synthetic_batch

    repairs_path.write_text(
        "corrected repairs"
    )

    new_hash = calculate_batch_hash(
        month_id,
        incoming_dir
    )

    assert new_hash != batch_hash


def test_batch_hash_missing_file(
    incoming_dir,
    synthetic_batch
):

    month_id, _, repairs_path = synthetic_batch

    repairs_path.unlink()

    with pytest.raises(FileNotFoundError):

        calculate_batch_hash(
            month_id,
            incoming_dir
        )


def test_batch_hash_invalid_month(incoming_dir):

    with pytest.raises(ValueError):

        calculate_batch_hash(
            "2025-13",
            incoming_dir
        )


# ==========================================
# MANIFEST VALIDATION TESTS
# ==========================================

def test_valid_empty_manifest():

    validate_manifest({})


def test_valid_accepted_manifest(
    accepted_manifest
):

    validate_manifest(accepted_manifest)


def test_valid_rejected_manifest(
    rejected_manifest
):

    validate_manifest(rejected_manifest)


def test_invalid_manifest_type():

    with pytest.raises(ValueError):

        validate_manifest([])


def test_invalid_manifest_record():

    with pytest.raises(ValueError):

        validate_manifest({
            "2025-07": "accepted"
        })


def test_invalid_manifest_status(
    accepted_manifest
):

    accepted_manifest["2025-07"]["status"] = (
        "unknown"
    )

    with pytest.raises(ValueError):

        validate_manifest(accepted_manifest)


def test_invalid_manifest_hash(
    accepted_manifest
):

    accepted_manifest["2025-07"]["batch_hash"] = (
        "invalid"
    )

    with pytest.raises(ValueError):

        validate_manifest(accepted_manifest)


def test_invalid_manifest_month(
    accepted_manifest
):

    invalid_manifest = {
        "2025-13": accepted_manifest["2025-07"]
    }

    with pytest.raises(ValueError):

        validate_manifest(invalid_manifest)


# ==========================================
# MANIFEST PERSISTENCE TESTS
# ==========================================

def test_load_missing_manifest(tmp_path):

    manifest_path = (
        tmp_path / "manifest.json"
    )

    assert load_manifest(manifest_path) == {}


def test_save_manifest_creates_directory(
    tmp_path,
    accepted_manifest
):

    manifest_path = (
        tmp_path
        / "production"
        / "manifest.json"
    )

    save_manifest(
        accepted_manifest,
        manifest_path
    )

    assert manifest_path.is_file()


def test_manifest_round_trip(
    tmp_path,
    accepted_manifest
):

    manifest_path = (
        tmp_path / "manifest.json"
    )

    save_manifest(
        accepted_manifest,
        manifest_path
    )

    restored = load_manifest(manifest_path)

    assert restored == accepted_manifest


def test_corrupted_manifest(tmp_path):

    manifest_path = (
        tmp_path / "manifest.json"
    )

    manifest_path.write_text(
        "{invalid JSON"
    )

    with pytest.raises(json.JSONDecodeError):

        load_manifest(manifest_path)


def test_save_invalid_manifest(tmp_path):

    manifest_path = (
        tmp_path / "manifest.json"
    )

    with pytest.raises(ValueError):

        save_manifest(
            {"invalid": {}},
            manifest_path
        )

    assert not manifest_path.exists()


def test_manifest_save_no_temporary_files(
    tmp_path,
    accepted_manifest
):

    manifest_path = (
        tmp_path / "manifest.json"
    )

    save_manifest(
        accepted_manifest,
        manifest_path
    )

    assert manifest_path.is_file()

    assert list(tmp_path.glob("*.tmp")) == []


def test_failed_save_preserves_manifest(
    tmp_path,
    accepted_manifest
):

    manifest_path = (
        tmp_path / "manifest.json"
    )

    save_manifest(
        accepted_manifest,
        manifest_path
    )

    original_content = manifest_path.read_bytes()

    invalid_manifest = {
        "2025-07": {
            **accepted_manifest["2025-07"],
            "reason": object()
        }
    }

    with pytest.raises(TypeError):

        save_manifest(
            invalid_manifest,
            manifest_path
        )

    assert manifest_path.is_file()

    assert (
        manifest_path.read_bytes()
        == original_content
    )

    assert list(tmp_path.glob("*.tmp")) == []


# ==========================================
# PROCESSING DECISION TESTS
# ==========================================

def test_new_batch_process(batch_hash):

    assert should_process_batch(
        {},
        "2025-07",
        batch_hash
    ) == "PROCESS"


def test_accepted_unchanged_batch_skip(
    accepted_manifest,
    batch_hash
):

    assert should_process_batch(
        accepted_manifest,
        "2025-07",
        batch_hash
    ) == "SKIP"


def test_rejected_unchanged_batch_skip(
    rejected_manifest,
    batch_hash
):

    assert should_process_batch(
        rejected_manifest,
        "2025-07",
        batch_hash
    ) == "SKIP"


def test_rejected_corrected_batch_reprocess(
    rejected_manifest
):

    corrected_hash = hashlib.sha256(
        b"corrected batch"
    ).hexdigest()

    assert should_process_batch(
        rejected_manifest,
        "2025-07",
        corrected_hash
    ) == "REPROCESS"


def test_accepted_modified_batch_review(
    accepted_manifest
):

    modified_hash = hashlib.sha256(
        b"modified batch"
    ).hexdigest()

    assert should_process_batch(
        accepted_manifest,
        "2025-07",
        modified_hash
    ) == "REVIEW"


def test_new_month_with_existing_manifest(
    accepted_manifest,
    batch_hash
):

    assert should_process_batch(
        accepted_manifest,
        "2025-08",
        batch_hash
    ) == "PROCESS"


def test_future_year_processing(
    accepted_manifest,
    batch_hash
):

    assert should_process_batch(
        accepted_manifest,
        "2026-01",
        batch_hash
    ) == "PROCESS"


def test_processing_invalid_hash():

    with pytest.raises(ValueError):

        should_process_batch(
            {},
            "2025-07",
            "invalid"
        )


# ==========================================
# MANIFEST UPDATE TESTS
# ==========================================

def test_manifest_update_fields(
    accepted_manifest,
    batch_hash
):

    record = accepted_manifest["2025-07"]

    assert record["batch_hash"] == batch_hash

    assert record["status"] == "accepted"

    assert record["action"] == "WAIT"

    assert record["reason"] == "No persistent drift"

    assert record["champion_version"] == "3"

    assert "processed_at" in record


def test_manifest_timestamp(
    accepted_manifest
):

    timestamp = datetime.fromisoformat(
        accepted_manifest["2025-07"]["processed_at"]
    )

    assert timestamp.tzinfo is not None


def test_update_does_not_modify_original(
    batch_hash
):

    original = {}

    updated = update_manifest(
        manifest=original,
        month_id="2025-07",
        batch_hash=batch_hash,
        status="accepted",
        action="WAIT",
        reason="Test"
    )

    assert original == {}

    assert "2025-07" in updated


def test_update_preserves_previous_batches(
    accepted_manifest,
    batch_hash
):

    updated = update_manifest(
        manifest=accepted_manifest,
        month_id="2025-08",
        batch_hash=batch_hash,
        status="accepted",
        action="WAIT",
        reason="Test"
    )

    assert len(updated) == 2

    assert (
        updated["2025-07"]
        == accepted_manifest["2025-07"]
    )


def test_update_rejected_to_accepted(
    rejected_manifest
):

    corrected_hash = hashlib.sha256(
        b"corrected batch"
    ).hexdigest()

    updated = update_manifest(
        manifest=rejected_manifest,
        month_id="2025-07",
        batch_hash=corrected_hash,
        status="accepted",
        action="WAIT",
        reason="Validation passed",
        champion_version="3"
    )

    assert updated["2025-07"]["status"] == (
        "accepted"
    )

    assert updated["2025-07"]["batch_hash"] == (
        corrected_hash
    )

    assert rejected_manifest["2025-07"]["status"] == (
        "rejected"
    )


def test_update_invalid_status(batch_hash):

    with pytest.raises(ValueError):

        update_manifest(
            manifest={},
            month_id="2025-07",
            batch_hash=batch_hash,
            status="unknown",
            action="WAIT",
            reason="Test"
        )