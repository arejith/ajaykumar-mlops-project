import logging

import pytest

from src.data_ingestion.batch_discovery import discover_batches


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def incoming_dir(tmp_path):

    directory = tmp_path / "incoming"

    directory.mkdir()

    return directory


@pytest.fixture
def create_batch(incoming_dir):

    def _create_batch(month_id):

        (
            incoming_dir
            / f"telemetry_{month_id}.csv"
        ).touch()

        (
            incoming_dir
            / f"repairs_{month_id}.csv"
        ).touch()

    return _create_batch


# ==========================================
# DIRECTORY TESTS
# ==========================================

def test_empty_directory(incoming_dir):

    assert discover_batches(incoming_dir) == []


def test_missing_directory_created(tmp_path):

    directory = tmp_path / "incoming"

    assert not directory.exists()

    result = discover_batches(directory)

    assert directory.is_dir()

    assert result == []


def test_directory_with_csv_filename(incoming_dir):

    (
        incoming_dir / "telemetry_2025-07.csv"
    ).mkdir()

    (
        incoming_dir / "repairs_2025-07.csv"
    ).touch()

    assert discover_batches(incoming_dir) == []


# ==========================================
# COMPLETE BATCH DISCOVERY
# ==========================================

def test_single_complete_batch(
    incoming_dir,
    create_batch
):

    create_batch("2025-07")

    assert discover_batches(incoming_dir) == [
        "2025-07"
    ]


def test_multiple_complete_batches(
    incoming_dir,
    create_batch
):

    create_batch("2025-07")
    create_batch("2025-08")
    create_batch("2025-09")

    assert discover_batches(incoming_dir) == [
        "2025-07",
        "2025-08",
        "2025-09"
    ]


def test_batches_sorted_chronologically(
    incoming_dir,
    create_batch
):

    create_batch("2025-12")
    create_batch("2025-07")
    create_batch("2025-09")

    assert discover_batches(incoming_dir) == [
        "2025-07",
        "2025-09",
        "2025-12"
    ]


def test_cross_year_discovery(
    incoming_dir,
    create_batch
):

    create_batch("2026-02")
    create_batch("2025-12")
    create_batch("2026-01")

    assert discover_batches(incoming_dir) == [
        "2025-12",
        "2026-01",
        "2026-02"
    ]


def test_multiple_years(
    incoming_dir,
    create_batch
):

    create_batch("2027-01")
    create_batch("2025-07")
    create_batch("2026-06")

    assert discover_batches(incoming_dir) == [
        "2025-07",
        "2026-06",
        "2027-01"
    ]


# ==========================================
# INCOMPLETE BATCH TESTS
# ==========================================

def test_telemetry_only(incoming_dir):

    (
        incoming_dir / "telemetry_2025-07.csv"
    ).touch()

    assert discover_batches(incoming_dir) == []


def test_repairs_only(incoming_dir):

    (
        incoming_dir / "repairs_2025-07.csv"
    ).touch()

    assert discover_batches(incoming_dir) == []


def test_mismatched_months(incoming_dir):

    (
        incoming_dir / "telemetry_2025-07.csv"
    ).touch()

    (
        incoming_dir / "repairs_2025-08.csv"
    ).touch()

    assert discover_batches(incoming_dir) == []


def test_complete_and_incomplete_batches(
    incoming_dir,
    create_batch
):

    create_batch("2025-07")

    (
        incoming_dir / "telemetry_2025-08.csv"
    ).touch()

    assert discover_batches(incoming_dir) == [
        "2025-07"
    ]


def test_batch_completed_later(incoming_dir):

    (
        incoming_dir / "telemetry_2025-07.csv"
    ).touch()

    assert discover_batches(incoming_dir) == []

    (
        incoming_dir / "repairs_2025-07.csv"
    ).touch()

    assert discover_batches(incoming_dir) == [
        "2025-07"
    ]


# ==========================================
# INVALID FILENAME TESTS
# ==========================================

@pytest.mark.parametrize(
    "month_id",
    [
        "2025-00",
        "2025-13",
        "2025-99",
        "2025-7",
        "25-07",
        "abcd-07"
    ]
)
def test_invalid_periods(
    incoming_dir,
    create_batch,
    month_id
):

    create_batch(month_id)

    assert discover_batches(incoming_dir) == []


def test_unrelated_files_ignored(
    incoming_dir,
    create_batch
):

    create_batch("2025-07")

    (
        incoming_dir / "vehicles.csv"
    ).touch()

    (
        incoming_dir / "random.txt"
    ).touch()

    (
        incoming_dir / "README.md"
    ).touch()

    assert discover_batches(incoming_dir) == [
        "2025-07"
    ]


def test_incorrect_extension(incoming_dir):

    (
        incoming_dir / "telemetry_2025-07.json"
    ).touch()

    (
        incoming_dir / "repairs_2025-07.json"
    ).touch()

    assert discover_batches(incoming_dir) == []


def test_temporary_files_ignored(incoming_dir):

    (
        incoming_dir / "telemetry_2025-07.csv.tmp"
    ).touch()

    (
        incoming_dir / "repairs_2025-07.csv.tmp"
    ).touch()

    assert discover_batches(incoming_dir) == []


# ==========================================
# REPRODUCIBILITY AND LOGGING
# ==========================================

def test_repeated_discovery(
    incoming_dir,
    create_batch
):

    create_batch("2025-07")

    first = discover_batches(incoming_dir)

    second = discover_batches(incoming_dir)

    assert first == second


def test_incomplete_batch_warning(
    incoming_dir,
    caplog
):

    (
        incoming_dir / "telemetry_2025-07.csv"
    ).touch()

    with caplog.at_level(logging.WARNING):

        discover_batches(incoming_dir)

    assert "Incomplete batch: 2025-07" in caplog.text

    assert "repairs" in caplog.text


def test_discovery_completion_logged(
    incoming_dir,
    create_batch,
    caplog
):

    create_batch("2025-07")

    with caplog.at_level(logging.INFO):

        discover_batches(incoming_dir)

    assert "Complete batches: 1" in caplog.text