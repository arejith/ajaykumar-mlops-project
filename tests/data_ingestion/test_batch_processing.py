import shutil

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

import src.data_ingestion.batch_processing as processing

from src.data_ingestion.batch_manifest import (
    calculate_batch_hash,
    load_manifest
)


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def directories(tmp_path):

    paths = {
        "incoming_dir": tmp_path / "incoming",
        "accepted_dir": tmp_path / "accepted",
        "quarantine_dir": tmp_path / "quarantine",
        "manifest_path": tmp_path / "manifest.json"
    }

    paths["incoming_dir"].mkdir()

    return paths


@pytest.fixture
def vehicles():

    return pd.DataFrame({
        "vehicle_id": ["V001"],
        "vehicle_type": ["van"],
        "make": ["Toyota"],
        "model_year": [2020],
        "depot": ["East"],
        "fuel_type": ["diesel"]
    })


@pytest.fixture
def telemetry():

    return pd.DataFrame({
        "date": ["2025-07-01"],
        "vehicle_id": ["V001"],
        "driver_id": ["D001"],
        "driver_name": ["Synthetic Driver"],
        "odometer_km": [50000.0],
        "km_today": [100.0],
        "engine_hours_today": [5.0],
        "idle_min": [20.0],
        "avg_speed_kmh": [40.0],
        "harsh_brake_count": [2],
        "harsh_accel_count": [1],
        "max_engine_temp_c": [90.0],
        "min_oil_pressure_kpa": [200.0],
        "min_battery_v": [12.5],
        "min_tire_pressure_kpa": [220.0],
        "fuel_l_per_100km": [10.0],
        "active_fault_codes": [0],
        "cargo_load_pct": [50.0],
        "ambient_temp_c": [20.0],
        "last_service_date": ["2025-06-01"],
        "last_service_odometer_km": [45000.0]
    })


@pytest.fixture
def repairs():

    return pd.DataFrame({
        "repair_id": ["R001"],
        "vehicle_id": ["V001"],
        "repair_date": ["2025-07-10"],
        "repair_type": ["battery"],
        "planned": ["N"],
        "cost_usd": [300.0],
        "downtime_days": [1]
    })


@pytest.fixture
def write_batch(directories):

    def _write_batch(
        telemetry,
        repairs,
        month_id="2025-07"
    ):

        incoming = directories["incoming_dir"]

        telemetry.to_csv(
            incoming / f"telemetry_{month_id}.csv",
            index=False
        )

        repairs.to_csv(
            incoming / f"repairs_{month_id}.csv",
            index=False
        )

    return _write_batch


@pytest.fixture
def valid_batch(
    telemetry,
    repairs,
    write_batch
):

    write_batch(telemetry, repairs)

    return "2025-07"


@pytest.fixture
def run_batch(vehicles, directories):

    def _run_batch(month_id="2025-07"):

        return processing.process_batch(
            month_id=month_id,
            vehicles=vehicles,
            **directories
        )

    return _run_batch


@pytest.fixture
def accepted_result(valid_batch, run_batch):

    return run_batch(valid_batch)


# ==========================================
# MONTHLY PERIOD VALIDATION
# ==========================================

def test_valid_batch_period(telemetry):

    processing.validate_batch_period(
        telemetry,
        "date",
        "2025-07"
    )


def test_invalid_batch_period(telemetry):

    with pytest.raises(
        ValueError,
        match="outside expected batch period"
    ):

        processing.validate_batch_period(
            telemetry,
            "date",
            "2025-08"
        )


def test_missing_date_column(telemetry):

    invalid = telemetry.drop(columns=["date"])

    with pytest.raises(
        ValueError,
        match="Missing date column"
    ):

        processing.validate_batch_period(
            invalid,
            "date",
            "2025-07"
        )


def test_invalid_date_values(telemetry):

    telemetry["date"] = "invalid"

    with pytest.raises(
        ValueError,
        match="Invalid dates"
    ):

        processing.validate_batch_period(
            telemetry,
            "date",
            "2025-07"
        )


def test_invalid_month_identifier(telemetry):

    with pytest.raises(ValueError):

        processing.validate_batch_period(
            telemetry,
            "date",
            "2025-13"
        )


def test_empty_repair_period(repairs):

    processing.validate_batch_period(
        repairs.iloc[0:0],
        "repair_date",
        "2025-07"
    )


def test_cross_year_batch_period(telemetry):

    telemetry["date"] = "2026-01-01"

    processing.validate_batch_period(
        telemetry,
        "date",
        "2026-01"
    )


# ==========================================
# BATCH VALIDATION INTEGRATION
# ==========================================

def test_validate_incoming_batch(
    vehicles,
    telemetry,
    repairs
):

    clean_telemetry, clean_repairs = (
        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )
    )

    assert len(clean_telemetry) == 1

    assert len(clean_repairs) == 1


def test_pii_removed_during_validation(
    vehicles,
    telemetry,
    repairs
):

    clean_telemetry, _ = (
        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )
    )

    assert "driver_id" not in clean_telemetry.columns

    assert "driver_name" not in clean_telemetry.columns


def test_invalid_telemetry_schema(
    vehicles,
    telemetry,
    repairs
):

    telemetry = telemetry.drop(
        columns=["km_today"]
    )

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )


def test_invalid_repair_schema(
    vehicles,
    telemetry,
    repairs
):

    repairs = repairs.drop(
        columns=["repair_id"]
    )

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )


def test_invalid_vehicle_reference(
    vehicles,
    telemetry,
    repairs
):

    telemetry["vehicle_id"] = "V999"

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )


def test_unexpected_telemetry_column(
    vehicles,
    telemetry,
    repairs
):

    telemetry["unexpected_column"] = "unknown"

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )


def test_wrong_telemetry_month(
    vehicles,
    telemetry,
    repairs
):

    telemetry["date"] = "2025-08-01"

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )


def test_wrong_repair_month(
    vehicles,
    telemetry,
    repairs
):

    repairs["repair_date"] = "2025-08-10"

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs,
            "2025-07"
        )


def test_empty_telemetry_rejected(
    vehicles,
    telemetry,
    repairs
):

    with pytest.raises(ValueError):

        processing.validate_incoming_batch(
            vehicles,
            telemetry.iloc[0:0],
            repairs,
            "2025-07"
        )


def test_empty_repairs_allowed(
    vehicles,
    telemetry,
    repairs
):

    clean_telemetry, clean_repairs = (
        processing.validate_incoming_batch(
            vehicles,
            telemetry,
            repairs.iloc[0:0],
            "2025-07"
        )
    )

    assert len(clean_telemetry) == 1

    assert clean_repairs.empty


# ==========================================
# ARCHIVE TESTS
# ==========================================

def test_archive_batch(
    valid_batch,
    directories
):

    batch_hash = calculate_batch_hash(
        valid_batch,
        directories["incoming_dir"]
    )

    archive = processing.archive_batch(
        month_id=valid_batch,
        batch_hash=batch_hash,
        source_dir=directories["incoming_dir"],
        destination_dir=directories["accepted_dir"]
    )

    assert archive.is_dir()

    assert (
        archive / "telemetry_2025-07.csv"
    ).is_file()

    assert (
        archive / "repairs_2025-07.csv"
    ).is_file()


def test_archive_preserves_original_files(
    valid_batch,
    directories
):

    incoming = directories["incoming_dir"]

    batch_hash = calculate_batch_hash(
        valid_batch,
        incoming
    )

    processing.archive_batch(
        valid_batch,
        batch_hash,
        incoming,
        directories["accepted_dir"]
    )

    assert (
        incoming / "telemetry_2025-07.csv"
    ).is_file()

    assert (
        incoming / "repairs_2025-07.csv"
    ).is_file()


def test_archive_hash_integrity(
    accepted_result
):

    archive = Path(
        accepted_result["archive_path"]
    )

    assert calculate_batch_hash(
        "2025-07",
        archive
    ) == accepted_result["batch_hash"]


def test_archive_reused(
    valid_batch,
    directories
):

    incoming = directories["incoming_dir"]

    destination = directories["accepted_dir"]

    batch_hash = calculate_batch_hash(
        valid_batch,
        incoming
    )

    first = processing.archive_batch(
        valid_batch,
        batch_hash,
        incoming,
        destination
    )

    second = processing.archive_batch(
        valid_batch,
        batch_hash,
        incoming,
        destination
    )

    assert first == second


def test_modified_source_rejected(
    valid_batch,
    directories
):

    incoming = directories["incoming_dir"]

    batch_hash = calculate_batch_hash(
        valid_batch,
        incoming
    )

    (
        incoming / "telemetry_2025-07.csv"
    ).write_text("modified")

    with pytest.raises(
        RuntimeError,
        match="contents changed"
    ):

        processing.archive_batch(
            valid_batch,
            batch_hash,
            incoming,
            directories["accepted_dir"]
        )


def test_corrupted_archive_rejected(
    accepted_result,
    directories
):

    archive = Path(
        accepted_result["archive_path"]
    )

    (
        archive / "telemetry_2025-07.csv"
    ).write_text("corrupted")

    with pytest.raises(
        RuntimeError,
        match="integrity check failed"
    ):

        processing.archive_batch(
            "2025-07",
            accepted_result["batch_hash"],
            directories["incoming_dir"],
            directories["accepted_dir"]
        )


def test_archive_failure_cleans_temporary_files(
    valid_batch,
    directories,
    monkeypatch
):

    batch_hash = calculate_batch_hash(
        valid_batch,
        directories["incoming_dir"]
    )

    def fail_copy(*args, **kwargs):

        raise OSError("Simulated copy failure")

    monkeypatch.setattr(
        shutil,
        "copy2",
        fail_copy
    )

    with pytest.raises(OSError):

        processing.archive_batch(
            valid_batch,
            batch_hash,
            directories["incoming_dir"],
            directories["accepted_dir"]
        )

    month_directory = (
        directories["accepted_dir"]
        / valid_batch
    )

    assert list(month_directory.iterdir()) == []


# ==========================================
# SUCCESSFUL BATCH PROCESSING
# ==========================================

def test_batch_accepted(accepted_result):

    assert accepted_result["decision"] == "PROCESS"

    assert accepted_result["status"] == "accepted"


def test_accepted_batch_pending_monitoring(
    accepted_result
):

    assert accepted_result["action"] == (
        "PENDING_MONITORING"
    )


def test_accepted_batch_row_counts(
    accepted_result
):

    assert accepted_result["telemetry_rows"] == 1

    assert accepted_result["repair_rows"] == 1


def test_accepted_manifest_persisted(
    accepted_result,
    directories
):

    manifest = load_manifest(
        directories["manifest_path"]
    )

    record = manifest["2025-07"]

    assert record["status"] == "accepted"

    assert record["action"] == "PENDING_MONITORING"

    assert record["batch_hash"] == (
        accepted_result["batch_hash"]
    )


def test_valid_batch_not_quarantined(
    accepted_result,
    directories
):

    assert not directories[
        "quarantine_dir"
    ].exists()


# ==========================================
# QUARANTINE TESTS
# ==========================================

def test_invalid_batch_quarantined(
    telemetry,
    repairs,
    write_batch,
    run_batch
):

    telemetry["vehicle_id"] = "V999"

    write_batch(telemetry, repairs)

    result = run_batch()

    assert result["status"] == "rejected"

    assert result["action"] == "FIX_DATA"

    assert Path(
        result["archive_path"]
    ).is_dir()


def test_rejected_manifest_persisted(
    telemetry,
    repairs,
    write_batch,
    run_batch,
    directories
):

    telemetry = telemetry.drop(
        columns=["km_today"]
    )

    write_batch(telemetry, repairs)

    run_batch()

    manifest = load_manifest(
        directories["manifest_path"]
    )

    assert manifest["2025-07"]["status"] == (
        "rejected"
    )

    assert manifest["2025-07"]["action"] == (
        "FIX_DATA"
    )


def test_rejected_batch_not_accepted(
    telemetry,
    repairs,
    write_batch,
    run_batch,
    directories
):

    telemetry["vehicle_id"] = "V999"

    write_batch(telemetry, repairs)

    run_batch()

    assert not directories[
        "accepted_dir"
    ].exists()


def test_empty_csv_quarantined(
    valid_batch,
    directories,
    run_batch
):

    (
        directories["incoming_dir"]
        / "telemetry_2025-07.csv"
    ).write_text("")

    result = run_batch()

    assert result["status"] == "rejected"

    assert result["action"] == "FIX_DATA"


# ==========================================
# DUPLICATE PROCESSING PREVENTION
# ==========================================

def test_accepted_batch_skipped(
    accepted_result,
    run_batch
):

    result = run_batch()

    assert result["decision"] == "SKIP"

    assert result["status"] == "accepted"

    assert result["action"] == "SKIP"


def test_skipped_batch_not_loaded(
    accepted_result,
    run_batch,
    monkeypatch
):

    load_mock = Mock()

    monkeypatch.setattr(
        processing,
        "load_batch",
        load_mock
    )

    result = run_batch()

    assert result["action"] == "SKIP"

    load_mock.assert_not_called()


def test_skipped_batch_not_validated(
    accepted_result,
    run_batch,
    monkeypatch
):

    validation_mock = Mock()

    monkeypatch.setattr(
        processing,
        "validate_incoming_batch",
        validation_mock
    )

    result = run_batch()

    assert result["action"] == "SKIP"

    validation_mock.assert_not_called()


def test_rejected_unchanged_batch_skipped(
    telemetry,
    repairs,
    write_batch,
    run_batch
):

    telemetry["vehicle_id"] = "V999"

    write_batch(telemetry, repairs)

    first = run_batch()

    second = run_batch()

    assert first["status"] == "rejected"

    assert second["action"] == "SKIP"

    assert second["status"] == "rejected"


# ==========================================
# CORRECTED BATCH PROCESSING
# ==========================================

def test_corrected_rejected_batch_reprocessed(
    telemetry,
    repairs,
    write_batch,
    run_batch
):

    invalid = telemetry.copy()

    invalid["vehicle_id"] = "V999"

    write_batch(invalid, repairs)

    first = run_batch()

    write_batch(telemetry, repairs)

    second = run_batch()

    assert first["status"] == "rejected"

    assert second["decision"] == "REPROCESS"

    assert second["status"] == "accepted"


def test_corrected_batch_preserves_quarantine(
    telemetry,
    repairs,
    write_batch,
    run_batch
):

    invalid = telemetry.copy()

    invalid["vehicle_id"] = "V999"

    write_batch(invalid, repairs)

    first = run_batch()

    rejected_archive = Path(
        first["archive_path"]
    )

    write_batch(telemetry, repairs)

    second = run_batch()

    assert second["status"] == "accepted"

    assert rejected_archive.is_dir()

    assert calculate_batch_hash(
        "2025-07",
        rejected_archive
    ) == first["batch_hash"]


def test_modified_accepted_batch_requires_review(
    accepted_result,
    telemetry,
    repairs,
    write_batch,
    run_batch
):

    telemetry["km_today"] = 200.0

    write_batch(telemetry, repairs)

    result = run_batch()

    assert result["decision"] == "REVIEW"

    assert result["action"] == "REVIEW"


def test_review_preserves_original_manifest(
    accepted_result,
    telemetry,
    repairs,
    write_batch,
    run_batch,
    directories
):

    original = load_manifest(
        directories["manifest_path"]
    )

    telemetry["km_today"] = 200.0

    write_batch(telemetry, repairs)

    run_batch()

    current = load_manifest(
        directories["manifest_path"]
    )

    assert original == current


# ==========================================
# OPERATIONAL FAILURE TESTS
# ==========================================

def test_missing_incoming_file(
    valid_batch,
    directories,
    run_batch
):

    (
        directories["incoming_dir"]
        / "repairs_2025-07.csv"
    ).unlink()

    with pytest.raises(FileNotFoundError):

        run_batch()

    assert not directories[
        "manifest_path"
    ].exists()


def test_ingestion_oserror_propagated(
    valid_batch,
    run_batch,
    directories,
    monkeypatch
):

    monkeypatch.setattr(
        processing,
        "load_batch",
        Mock(side_effect=OSError("Disk error"))
    )

    with pytest.raises(OSError):

        run_batch()

    assert not directories[
        "quarantine_dir"
    ].exists()

    assert not directories[
        "manifest_path"
    ].exists()


def test_invalid_reference_data_not_quarantined(
    valid_batch,
    vehicles,
    directories
):

    invalid_vehicles = vehicles.drop(
        columns=["fuel_type"]
    )

    with pytest.raises(ValueError):

        processing.process_batch(
            month_id=valid_batch,
            vehicles=invalid_vehicles,
            **directories
        )

    assert not directories[
        "quarantine_dir"
    ].exists()

    assert not directories[
        "manifest_path"
    ].exists()


def test_manifest_save_failure_propagated(
    valid_batch,
    run_batch,
    monkeypatch
):

    monkeypatch.setattr(
        processing,
        "save_manifest",
        Mock(side_effect=OSError("Disk error"))
    )

    with pytest.raises(OSError):

        run_batch()