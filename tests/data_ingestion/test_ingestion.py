import pytest
import pandas as pd

from src.data_ingestion.ingestion import read_with_retry,load_batch,load_history, MAX_RETRIES, BASE_DELAY
from src.core.file_utils import check_file, check_directory

def test_read_csv(tmp_path):
    file_path = tmp_path / "test.csv"
    file_path.write_text(
        "vehicle_id,km_today\nV001,120\nV002,150\n"
    )

    df = read_with_retry(file_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2,2)
    assert df["km_today"].tolist() == [120,150]

def test_missing_file(tmp_path):

    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        check_file(file_path)


def test_missing_directory(tmp_path):

    dir_path = tmp_path / "missing_directory"

    with pytest.raises(FileNotFoundError):
        check_directory(dir_path)


def test_invalid_directory(tmp_path):

    file_path = tmp_path / "test.csv"

    file_path.touch()

    with pytest.raises(NotADirectoryError):
        check_directory(file_path)


def test_invalid_file_extension(tmp_path):

    file_path = tmp_path / "test.txt"

    file_path.touch()

    with pytest.raises(ValueError):
        check_file(file_path)

def test_retry_success(tmp_path, monkeypatch):

    file_path = tmp_path / "test.csv"

    file_path.write_text("vehicle_id,km_today\nV001,120\n")

    original_read_csv = pd.read_csv

    attempts = 0

    def mock_read_csv(*args, **kwargs):

        nonlocal attempts

        attempts += 1

        if attempts == 1:
            raise OSError("Simulated temporary read failure")

        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    monkeypatch.setattr("src.data_ingestion.ingestion.time.sleep", lambda _: None)

    df = read_with_retry(file_path)

    assert attempts == 2
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 2)

def test_retry_exhaustion(tmp_path, monkeypatch):

    file_path = tmp_path / "test.csv"

    file_path.write_text("vehicle_id,km_today\nV001,120\n")

    attempts = 0
    delays = []

    def mock_read_csv(*args, **kwargs):

        nonlocal attempts

        attempts += 1

        raise OSError("Simulated persistent read failure")

    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    monkeypatch.setattr("src.data_ingestion.ingestion.time.sleep", delays.append)

    with pytest.raises(OSError):
        read_with_retry(file_path)

    assert attempts == MAX_RETRIES

    assert delays == [
        BASE_DELAY * (2 ** i)
        for i in range(MAX_RETRIES - 1)
    ]

def test_load_history(tmp_path):

    year = 2025
    months = 2

    # Create vehicle dataset
    (tmp_path / "vehicles.csv").write_text(
        "vehicle_id,vehicle_type\nV001,Truck\n"
    )

    # Create monthly datasets
    for month in range(1, months + 1):

        month_id = f"{year}-{month:02d}"

        (tmp_path / f"telemetry_{month_id}.csv").write_text(
            "vehicle_id,km_today\nV001,120\n"
        )

        (tmp_path / f"repairs_{month_id}.csv").write_text(
            "vehicle_id,cost_usd\nV001,500\n"
        )

    vehicles, telemetry_dict, repairs_dict = load_history(
        year=year,
        months=months,
        dir_path=tmp_path
    )

    # Check returned data types
    assert isinstance(vehicles, pd.DataFrame)
    assert isinstance(telemetry_dict, dict)
    assert isinstance(repairs_dict, dict)

    # Check number of months
    assert len(telemetry_dict) == months
    assert len(repairs_dict) == months

    # Check dictionary keys
    assert set(telemetry_dict.keys()) == {"2025-01", "2025-02"}
    assert set(repairs_dict.keys()) == {"2025-01", "2025-02"}

    # Check actual data
    assert vehicles["vehicle_id"].tolist() == ["V001"]
    assert telemetry_dict["2025-01"]["km_today"].tolist() == [120]
    assert repairs_dict["2025-01"]["cost_usd"].tolist() == [500]
@pytest.mark.parametrize("months", [0, -1, 13])

def test_invalid_history_months(tmp_path, months):

    with pytest.raises(ValueError):
        load_history(
            months=months,
            dir_path=tmp_path
        )

def test_load_batch(tmp_path):

    year = 2025
    month = 7

    month_id = f"{year}-{month:02d}"

    # Create temporary telemetry file
    (tmp_path / f"telemetry_{month_id}.csv").write_text(
        "vehicle_id,km_today\nV001,120\nV002,150\n"
    )

    # Create temporary repairs file
    (tmp_path / f"repairs_{month_id}.csv").write_text(
        "vehicle_id,cost_usd\nV001,500\n"
    )

    telemetry, repairs = load_batch(
        year=year,
        month=month,
        dir_path=tmp_path
    )

    # Verify data types
    assert isinstance(telemetry, pd.DataFrame)
    assert isinstance(repairs, pd.DataFrame)

    # Verify shapes
    assert telemetry.shape == (2, 2)
    assert repairs.shape == (1, 2)

    # Verify contents
    assert telemetry["km_today"].tolist() == [120, 150]
    assert repairs["cost_usd"].tolist() == [500]

def test_incomplete_batch(tmp_path):

    (tmp_path / "telemetry_2025-07.csv").write_text(
        "vehicle_id,km_today\nV001,120\n"
    )

    with pytest.raises(FileNotFoundError):
        load_batch(
            year=2025,
            month=7,
            dir_path=tmp_path
        )

@pytest.mark.parametrize("month", [0, -1, 13])
def test_invalid_batch_month(tmp_path, month):

    with pytest.raises(ValueError):
        load_batch(
            year=2025,
            month=month,
            dir_path=tmp_path
        )