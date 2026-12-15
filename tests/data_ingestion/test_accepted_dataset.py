from unittest.mock import Mock

import pandas as pd
import pytest

import src.data_ingestion.accepted_dataset as accepted

from src.data_ingestion.batch_manifest import (
    calculate_batch_hash,
    save_manifest
)

from src.data_ingestion.batch_processing import archive_batch


# ==========================================
# SYNTHETIC DATA AND ARCHIVE FIXTURES
# ==========================================

@pytest.fixture
def environment(tmp_path):

    history_dir = tmp_path / "history"
    incoming_dir = tmp_path / "incoming"
    accepted_dir = tmp_path / "accepted"
    manifest_path = tmp_path / "batch_manifest.json"

    history_dir.mkdir()
    incoming_dir.mkdir()

    vehicles = pd.DataFrame({
        "vehicle_id": ["V001"]
    })

    vehicles.to_csv(
        history_dir / "vehicles.csv",
        index=False
    )

    def write_month(
        directory,
        month_id,
        empty_repairs=False
    ):

        telemetry = pd.DataFrame({
            "vehicle_id": ["V001"],
            "date": [f"{month_id}-01"],
            "km_today": [100.0]
        })

        repairs = pd.DataFrame({
            "vehicle_id": ["V001"],
            "repair_date": [f"{month_id}-10"],
            "planned": ["N"]
        })

        if empty_repairs:

            repairs = repairs.iloc[:0].copy()

        telemetry.to_csv(
            directory / f"telemetry_{month_id}.csv",
            index=False
        )

        repairs.to_csv(
            directory / f"repairs_{month_id}.csv",
            index=False
        )

        return telemetry, repairs

    # Create synthetic historical datasets

    for month in range(1, 7):

        write_month(
            history_dir,
            f"2025-{month:02d}"
        )

    manifest = {}

    def add_batch(
        month_id,
        status="accepted",
        empty_repairs=False
    ):

        write_month(
            incoming_dir,
            month_id,
            empty_repairs
        )

        batch_hash = calculate_batch_hash(
            month_id,
            incoming_dir
        )

        if status == "accepted":

            archive_batch(
                month_id=month_id,
                batch_hash=batch_hash,
                source_dir=incoming_dir,
                destination_dir=accepted_dir
            )

        manifest[month_id] = {
            "status": status,
            "batch_hash": batch_hash
        }

        save_manifest(
            manifest,
            manifest_path
        )

        return batch_hash

    def load(through_period):

        return accepted.load_accepted_dataset(
            through_period=through_period,
            history_year=2025,
            history_months=6,
            history_dir=history_dir,
            accepted_dir=accepted_dir,
            manifest_path=manifest_path
        )

    return {
        "history_dir": history_dir,
        "incoming_dir": incoming_dir,
        "accepted_dir": accepted_dir,
        "manifest_path": manifest_path,
        "add_batch": add_batch,
        "load": load
    }


# ==========================================
# ACCEPTED BATCH DISCOVERY
# ==========================================

def test_get_accepted_batches_missing_manifest(
    environment
):

    assert accepted.get_accepted_batches(
        "2025-07",
        environment["manifest_path"]
    ) == {}


def test_get_accepted_batches_sorted(
    environment
):

    august = environment["add_batch"]("2025-08")

    july = environment["add_batch"]("2025-07")

    result = accepted.get_accepted_batches(
        "2025-08",
        environment["manifest_path"]
    )

    assert list(result.items()) == [
        ("2025-07", july),
        ("2025-08", august)
    ]


def test_get_accepted_batches_excludes_rejected(
    environment
):

    july = environment["add_batch"]("2025-07")

    environment["add_batch"](
        "2025-08",
        status="rejected"
    )

    assert accepted.get_accepted_batches(
        "2025-08",
        environment["manifest_path"]
    ) == {
        "2025-07": july
    }


def test_get_accepted_batches_excludes_future(
    environment
):

    july = environment["add_batch"]("2025-07")

    environment["add_batch"]("2025-08")

    assert accepted.get_accepted_batches(
        "2025-07",
        environment["manifest_path"]
    ) == {
        "2025-07": july
    }


@pytest.mark.parametrize(
    "period",
    [
        None,
        "",
        "2025-7",
        "2025-13",
        "../2025-07",
        "0000-01"
    ]
)
def test_get_accepted_batches_invalid_period(
    environment,
    period
):

    with pytest.raises(ValueError):

        accepted.get_accepted_batches(
            period,
            environment["manifest_path"]
        )


# ==========================================
# VERIFIED ARCHIVE LOADING
# ==========================================

def test_load_accepted_batch(environment):

    batch_hash = environment["add_batch"]("2025-07")

    telemetry, repairs = accepted.load_accepted_batch(
        "2025-07",
        batch_hash,
        environment["accepted_dir"]
    )

    assert telemetry["date"].tolist() == [
        "2025-07-01"
    ]

    assert repairs["repair_date"].tolist() == [
        "2025-07-10"
    ]


def test_load_accepted_batch_does_not_require_incoming(
    environment
):

    batch_hash = environment["add_batch"]("2025-07")

    for path in environment["incoming_dir"].glob("*.csv"):

        path.unlink()

    telemetry, repairs = accepted.load_accepted_batch(
        "2025-07",
        batch_hash,
        environment["accepted_dir"]
    )

    assert len(telemetry) == 1

    assert len(repairs) == 1


def test_load_accepted_batch_empty_repairs(
    environment
):

    batch_hash = environment["add_batch"](
        "2025-07",
        empty_repairs=True
    )

    telemetry, repairs = accepted.load_accepted_batch(
        "2025-07",
        batch_hash,
        environment["accepted_dir"]
    )

    assert not telemetry.empty

    assert repairs.empty

    assert list(repairs.columns) == [
        "vehicle_id",
        "repair_date",
        "planned"
    ]


def test_load_accepted_batch_missing_archive(
    environment
):

    with pytest.raises(
        FileNotFoundError,
        match="Accepted batch archive not found"
    ):

        accepted.load_accepted_batch(
            "2025-07",
            "a" * 64,
            environment["accepted_dir"]
        )


@pytest.mark.parametrize(
    "batch_hash",
    [
        None,
        "",
        "a" * 63,
        "a" * 65,
        "z" * 64,
        "../invalid"
    ]
)
def test_load_accepted_batch_invalid_hash(
    environment,
    batch_hash
):

    with pytest.raises(
        ValueError,
        match="Invalid batch hash"
    ):

        accepted.load_accepted_batch(
            "2025-07",
            batch_hash,
            environment["accepted_dir"]
        )


def test_load_accepted_batch_invalid_month(
    environment
):

    with pytest.raises(ValueError):

        accepted.load_accepted_batch(
            "../invalid",
            "a" * 64,
            environment["accepted_dir"]
        )


@pytest.mark.parametrize(
    "dataset_type",
    ["telemetry", "repairs"]
)
def test_load_accepted_batch_corrupted_archive(
    environment,
    monkeypatch,
    dataset_type
):

    batch_hash = environment["add_batch"]("2025-07")

    path = (
        environment["accepted_dir"]
        / "2025-07"
        / batch_hash
        / f"{dataset_type}_2025-07.csv"
    )

    path.write_text(
        "corrupted contents\n",
        encoding="utf-8"
    )

    load_mock = Mock()

    monkeypatch.setattr(
        accepted,
        "load_batch",
        load_mock
    )

    with pytest.raises(
        RuntimeError,
        match="Archived batch integrity check failed"
    ):

        accepted.load_accepted_batch(
            "2025-07",
            batch_hash,
            environment["accepted_dir"]
        )

    load_mock.assert_not_called()


def test_load_accepted_batch_missing_file(
    environment
):

    batch_hash = environment["add_batch"]("2025-07")

    path = (
        environment["accepted_dir"]
        / "2025-07"
        / batch_hash
        / "repairs_2025-07.csv"
    )

    path.unlink()

    with pytest.raises(FileNotFoundError):

        accepted.load_accepted_batch(
            "2025-07",
            batch_hash,
            environment["accepted_dir"]
        )


def test_load_accepted_batch_changed_during_loading(
    environment,
    monkeypatch
):

    batch_hash = environment["add_batch"]("2025-07")

    original_loader = accepted.load_batch

    def changing_loader(*args, **kwargs):

        result = original_loader(
            *args,
            **kwargs
        )

        path = (
            kwargs["dir_path"]
            / "repairs_2025-07.csv"
        )

        with path.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write("\n")

        return result

    monkeypatch.setattr(
        accepted,
        "load_batch",
        changing_loader
    )

    with pytest.raises(
        RuntimeError,
        match="Archived batch changed during loading"
    ):

        accepted.load_accepted_batch(
            "2025-07",
            batch_hash,
            environment["accepted_dir"]
        )


# ==========================================
# REPAIR COVERAGE VALIDATION
# ==========================================

def test_validate_repair_coverage_complete():

    repairs = {

        month: pd.DataFrame({
            "repair_date": [f"{month}-01"]
        })

        for month in [
            "2025-07",
            "2025-08",
            "2025-09"
        ]
    }

    assert accepted.validate_repair_coverage(
        repairs,
        "2025-07",
        "2025-09"
    ) is None


def test_validate_repair_coverage_empty_month_valid():

    repairs = {
        "2025-07": pd.DataFrame(
            columns=["repair_date"]
        )
    }

    accepted.validate_repair_coverage(
        repairs,
        "2025-07",
        "2025-07"
    )


@pytest.mark.parametrize(
    "missing",
    [
        "2025-07",
        "2025-08",
        "2025-09"
    ]
)
def test_validate_repair_coverage_missing_month(
    missing
):

    repairs = {

        month: pd.DataFrame()

        for month in [
            "2025-07",
            "2025-08",
            "2025-09"
        ]

        if month != missing
    }

    with pytest.raises(
        ValueError,
        match=missing
    ):

        accepted.validate_repair_coverage(
            repairs,
            "2025-07",
            "2025-09"
        )


def test_validate_repair_coverage_invalid_dataset():

    with pytest.raises(
        ValueError,
        match="Invalid repair dataset"
    ):

        accepted.validate_repair_coverage(
            {"2025-07": None},
            "2025-07",
            "2025-07"
        )


def test_validate_repair_coverage_reversed_period():

    with pytest.raises(
        ValueError,
        match="Invalid repair coverage period"
    ):

        accepted.validate_repair_coverage(
            {},
            "2025-09",
            "2025-07"
        )


@pytest.mark.parametrize(
    "start,end",
    [
        ("2025-7", "2025-09"),
        ("2025-07", "2025-13")
    ]
)
def test_validate_repair_coverage_invalid_period(
    start,
    end
):

    with pytest.raises(ValueError):

        accepted.validate_repair_coverage(
            {},
            start,
            end
        )


def test_validate_repair_coverage_cross_year():

    repairs = {
        "2025-12": pd.DataFrame(),
        "2026-01": pd.DataFrame()
    }

    accepted.validate_repair_coverage(
        repairs,
        "2025-12",
        "2026-01"
    )


# ==========================================
# ACCUMULATED DATASET LOADING
# ==========================================

def test_load_accepted_dataset_history_only(
    environment
):

    vehicles, telemetry, repairs = (
        environment["load"]("2025-06")
    )

    expected = [
        f"2025-{month:02d}"
        for month in range(1, 7)
    ]

    assert vehicles["vehicle_id"].tolist() == [
        "V001"
    ]

    assert list(telemetry) == expected

    assert list(repairs) == expected


def test_load_accepted_dataset_combines_months(
    environment
):

    environment["add_batch"]("2025-08")

    environment["add_batch"]("2025-07")

    vehicles, telemetry, repairs = (
        environment["load"]("2025-08")
    )

    expected = [
        f"2025-{month:02d}"
        for month in range(1, 9)
    ]

    assert list(telemetry) == expected

    assert list(repairs) == expected

    assert len(vehicles) == 1

    assert sum(
        map(len, telemetry.values())
    ) == 8

    assert sum(
        map(len, repairs.values())
    ) == 8


def test_load_accepted_dataset_never_loads_future_archive(
    environment
):

    environment["add_batch"]("2025-07")

    future_hash = environment["add_batch"](
        "2025-08"
    )

    # Missing future data must not affect July.

    future_path = (
        environment["accepted_dir"]
        / "2025-08"
        / future_hash
        / "repairs_2025-08.csv"
    )

    future_path.unlink()

    _, telemetry, repairs = (
        environment["load"]("2025-07")
    )

    assert "2025-08" not in telemetry

    assert "2025-08" not in repairs


def test_load_accepted_dataset_rejected_month_blocks_retraining(
    environment,
    monkeypatch
):

    environment["add_batch"]("2025-07")

    environment["add_batch"](
        "2025-08",
        status="rejected"
    )

    environment["add_batch"]("2025-09")

    history_mock = Mock()

    monkeypatch.setattr(
        accepted,
        "load_history",
        history_mock
    )

    with pytest.raises(
        ValueError,
        match="Missing accepted production months.*2025-08"
    ):

        environment["load"]("2025-09")

    history_mock.assert_not_called()


def test_load_accepted_dataset_missing_month_blocks_retraining(
    environment
):

    environment["add_batch"]("2025-09")

    with pytest.raises(
        ValueError,
        match="Missing accepted production months"
    ) as error:

        environment["load"]("2025-09")

    assert "2025-07" in str(error.value)

    assert "2025-08" in str(error.value)


def test_load_accepted_dataset_missing_latest_month(
    environment
):

    environment["add_batch"]("2025-07")

    with pytest.raises(
        ValueError,
        match="Missing accepted production months.*2025-08"
    ):

        environment["load"]("2025-08")


def test_load_accepted_dataset_no_accepted_batches(
    environment
):

    with pytest.raises(
        ValueError,
        match="Missing accepted production months"
    ):

        environment["load"]("2025-07")


def test_load_accepted_dataset_overlapping_history(
    environment,
    monkeypatch
):

    environment["add_batch"]("2025-06")

    history_mock = Mock()

    monkeypatch.setattr(
        accepted,
        "load_history",
        history_mock
    )

    with pytest.raises(
        ValueError,
        match="Accepted batches overlap historical data"
    ):

        environment["load"]("2025-06")

    history_mock.assert_not_called()


def test_load_accepted_dataset_cutoff_before_history_end(
    environment
):

    with pytest.raises(
        ValueError,
        match="Requested period precedes historical dataset end"
    ):

        environment["load"]("2025-05")


def test_load_accepted_dataset_invalid_cutoff(
    environment
):

    with pytest.raises(ValueError):

        environment["load"]("2025-13")


def test_load_accepted_dataset_empty_repair_month(
    environment
):

    environment["add_batch"](
        "2025-07",
        empty_repairs=True
    )

    _, telemetry, repairs = (
        environment["load"]("2025-07")
    )

    assert not telemetry["2025-07"].empty

    assert repairs["2025-07"].empty


def test_load_accepted_dataset_corrupted_archive(
    environment
):

    batch_hash = environment["add_batch"]("2025-07")

    path = (
        environment["accepted_dir"]
        / "2025-07"
        / batch_hash
        / "telemetry_2025-07.csv"
    )

    path.write_text(
        "corrupted\n",
        encoding="utf-8"
    )

    with pytest.raises(
        RuntimeError,
        match="Archived batch integrity check failed"
    ):

        environment["load"]("2025-07")


def test_load_accepted_dataset_missing_historical_repair_month(
    environment,
    monkeypatch
):

    original_loader = accepted.load_history

    def incomplete_history(*args, **kwargs):

        vehicles, telemetry, repairs = (
            original_loader(*args, **kwargs)
        )

        del repairs["2025-03"]

        return vehicles, telemetry, repairs

    monkeypatch.setattr(
        accepted,
        "load_history",
        incomplete_history
    )

    with pytest.raises(
        ValueError,
        match="Missing repair coverage.*2025-03"
    ):

        environment["load"]("2025-06")


def test_load_accepted_dataset_mismatched_telemetry_months(
    environment,
    monkeypatch
):

    original_loader = accepted.load_history

    def incomplete_history(*args, **kwargs):

        vehicles, telemetry, repairs = (
            original_loader(*args, **kwargs)
        )

        del telemetry["2025-03"]

        return vehicles, telemetry, repairs

    monkeypatch.setattr(
        accepted,
        "load_history",
        incomplete_history
    )

    with pytest.raises(
        ValueError,
        match="Telemetry and repair months do not match"
    ):

        environment["load"]("2025-06")


def test_load_accepted_dataset_does_not_mutate_history_dicts(
    environment,
    monkeypatch
):

    environment["add_batch"]("2025-07")

    history = accepted.load_history(
        year=2025,
        months=6,
        dir_path=environment["history_dir"]
    )

    monkeypatch.setattr(
        accepted,
        "load_history",
        Mock(return_value=history)
    )

    _, telemetry, repairs = (
        environment["load"]("2025-07")
    )

    assert "2025-07" in telemetry

    assert "2025-07" in repairs

    assert "2025-07" not in history[1]

    assert "2025-07" not in history[2]