
import json
import subprocess
import importlib

import pytest
import yaml

from src.core.get_data_hash import (
    get_data_hash,
    verify_data_integrity
)

hash_module = importlib.import_module(
    "src.core.get_data_hash"
)


# =====================================================
# FIXTURES
# =====================================================

@pytest.fixture
def dvc_file(tmp_path):

    path = tmp_path / "history.dvc"

    metadata = {
        "outs": [
            {
                "md5": "a0f38db89485cb053cba1abd66548ab8.dir",
                "size": 3233988,
                "nfiles": 13,
                "hash": "md5",
                "path": "history"
            }
        ]
    }

    path.write_text(
        yaml.safe_dump(metadata),
        encoding="utf-8"
    )

    return path


# =====================================================
# HASH EXTRACTION TESTS
# =====================================================

def test_get_data_hash(dvc_file):

    result = get_data_hash(dvc_file)

    assert result == (
        "a0f38db89485cb053cba1abd66548ab8.dir"
    )


def test_hash_is_string(dvc_file):

    result = get_data_hash(dvc_file)

    assert isinstance(result, str)


def test_directory_suffix_preserved(dvc_file):

    result = get_data_hash(dvc_file)

    assert result.endswith(".dir")


def test_string_path(dvc_file):

    assert get_data_hash(str(dvc_file)) == (
        get_data_hash(dvc_file)
    )


def test_missing_pointer(tmp_path):

    path = tmp_path / "missing.dvc"

    with pytest.raises(FileNotFoundError):

        get_data_hash(path)


def test_directory_instead_of_pointer(tmp_path):

    with pytest.raises(FileNotFoundError):

        get_data_hash(tmp_path)


def test_empty_pointer(tmp_path):

    path = tmp_path / "empty.dvc"

    path.touch()

    with pytest.raises(ValueError):

        get_data_hash(path)


@pytest.mark.parametrize(
    "metadata",
    [
        [],
        "invalid",
        {},
        {"outs": []},
        {"outs": "invalid"},
        {"outs": ["invalid"]},
        {"outs": [{}]},
        {"outs": [{"md5": ""}]},
        {"outs": [{"md5": "   "}]},
        {"outs": [{"md5": 123}]},
        {"outs": [{"md5": None}]},
        {
            "outs": [
                {"md5": "hash1"},
                {"md5": "hash2"}
            ]
        }
    ]
)
def test_invalid_metadata(tmp_path, metadata):

    path = tmp_path / "invalid.dvc"

    path.write_text(
        yaml.safe_dump(metadata),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        get_data_hash(path)


def test_invalid_yaml(tmp_path):

    path = tmp_path / "invalid.dvc"

    path.write_text(
        "outs: [",
        encoding="utf-8"
    )

    with pytest.raises(yaml.YAMLError):

        get_data_hash(path)


# =====================================================
# DATA INTEGRITY UNIT TESTS
# =====================================================

def test_unchanged_dataset(dvc_file, monkeypatch):

    def mock_run(*args, **kwargs):

        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="{}",
            stderr=""
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    assert verify_data_integrity(dvc_file) is True


def test_modified_dataset(dvc_file, monkeypatch):

    status = {
        "data/history.dvc": [
            {
                "changed outs": {
                    "data/history": "modified"
                }
            }
        ]
    }

    def mock_run(*args, **kwargs):

        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(status),
            stderr=""
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    assert verify_data_integrity(dvc_file) is False


def test_deleted_dataset(dvc_file, monkeypatch):

    status = {
        "data/history.dvc": [
            {
                "changed outs": {
                    "data/history": "deleted"
                }
            }
        ]
    }

    def mock_run(*args, **kwargs):

        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(status),
            stderr=""
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    assert verify_data_integrity(dvc_file) is False


def test_integrity_missing_pointer(tmp_path):

    path = tmp_path / "missing.dvc"

    with pytest.raises(FileNotFoundError):

        verify_data_integrity(path)


def test_invalid_json_response(
    dvc_file,
    monkeypatch
):

    def mock_run(*args, **kwargs):

        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="invalid json",
            stderr=""
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    with pytest.raises(json.JSONDecodeError):

        verify_data_integrity(dvc_file)


def test_unexpected_status_type(
    dvc_file,
    monkeypatch
):

    def mock_run(*args, **kwargs):

        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="[]",
            stderr=""
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    with pytest.raises(ValueError):

        verify_data_integrity(dvc_file)


def test_dvc_command_failure(
    dvc_file,
    monkeypatch
):

    def mock_run(*args, **kwargs):

        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=args[0]
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    with pytest.raises(subprocess.CalledProcessError):

        verify_data_integrity(dvc_file)


def test_dvc_not_installed(
    dvc_file,
    monkeypatch
):

    def mock_run(*args, **kwargs):

        raise FileNotFoundError("dvc")

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    with pytest.raises(FileNotFoundError):

        verify_data_integrity(dvc_file)


# =====================================================
# SUBPROCESS CONFIGURATION TEST
# =====================================================

def test_correct_dvc_command(
    dvc_file,
    monkeypatch
):

    captured = {}

    def mock_run(command, **kwargs):

        captured["command"] = command
        captured["kwargs"] = kwargs

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="{}",
            stderr=""
        )

    monkeypatch.setattr(
        hash_module.subprocess,
        "run",
        mock_run
    )

    verify_data_integrity(dvc_file)

    assert captured["command"] == [
        "dvc",
        "status",
        str(dvc_file.resolve()),
        "--json"
    ]

    assert captured["kwargs"]["check"] is True

    assert captured["kwargs"]["capture_output"] is True

    assert captured["kwargs"]["text"] is True

    assert captured["kwargs"]["cwd"] == (
        hash_module.PROJECT_ROOT
    )


# =====================================================
# REAL DVC INTEGRATION TEST
# =====================================================

def test_real_dataset_integrity(
    tmp_path,
    monkeypatch
):

    # Initialize an isolated DVC repository
    subprocess.run(
        ["dvc", "init", "--no-scm"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True
    )

    history_dir = tmp_path / "history"

    history_dir.mkdir()

    csv_file = history_dir / "vehicles.csv"

    csv_file.write_text(
        "vehicle_id,model_year\nV001,2020\n",
        encoding="utf-8"
    )

    # Track synthetic dataset
    subprocess.run(
        ["dvc", "add", "history"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True
    )

    pointer = tmp_path / "history.dvc"

    monkeypatch.setattr(
        hash_module,
        "PROJECT_ROOT",
        tmp_path
    )

    original_hash = get_data_hash(pointer)

    # Verify unchanged data
    assert verify_data_integrity(pointer) is True

    # Modify synthetic data
    csv_file.write_text(
        "vehicle_id,model_year\nV001,2021\n",
        encoding="utf-8"
    )

    # Verify modification is detected
    assert verify_data_integrity(pointer) is False

    # Pointer still contains the original hash
    assert get_data_hash(pointer) == original_hash

    # Restore the original dataset
    subprocess.run(
        ["dvc", "checkout", "history.dvc", "--force"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True
    )

    # Verify restored data
    assert verify_data_integrity(pointer) is True

    assert csv_file.read_text(
        encoding="utf-8"
    ) == "vehicle_id,model_year\nV001,2020\n"
