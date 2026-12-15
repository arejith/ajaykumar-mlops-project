import shutil
import subprocess

from pathlib import Path

import pandas as pd
import pytest

import src.registry.production_versioning as versioning_module
import src.core.get_data_hash as hash_module

from src.registry.production_versioning import (
    version_production_dataset
)

from src.core.get_data_hash import (
    get_data_hash,
    verify_data_integrity
)

from src.data_preparation.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

from src.core.config import TARGET_COLUMN


# ==========================================
# ISOLATED DVC REPOSITORY
# ==========================================

@pytest.fixture
def isolated_dvc_repository(
    tmp_path,
    monkeypatch
):

    if shutil.which("dvc") is None:

        pytest.fail(
            "DVC must be installed for integration testing"
        )

    subprocess.run(
        [
            "dvc",
            "init",
            "--no-scm"
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True
    )

    monkeypatch.setattr(
        versioning_module,
        "PROJECT_ROOT",
        tmp_path
    )

    monkeypatch.setattr(
        hash_module,
        "PROJECT_ROOT",
        tmp_path
    )

    return tmp_path


# ==========================================
# SYNTHETIC DATASETS
# ==========================================

@pytest.fixture
def integration_datasets():

    def create_dataset(dates):

        rows = []

        for index, date in enumerate(dates):

            row = {
                "vehicle_id": f"V{index + 1:03d}",
                "date": pd.Timestamp(date)
            }

            for column in NUMERICAL_FEATURES:

                row[column] = 10.0

            for column in CATEGORICAL_FEATURES:

                row[column] = "synthetic"

            row[TARGET_COLUMN] = index % 2

            rows.append(row)

        return pd.DataFrame(
            rows,
            columns=list(
                METADATA_COLUMNS
                + FEATURE_COLUMNS
                + (TARGET_COLUMN,)
            )
        )

    train_df = create_dataset([
        "2025-06-01",
        "2025-06-05",
        "2025-06-10",
        "2025-06-16"
    ])

    evaluation_df = create_dataset([
        "2025-07-01",
        "2025-07-05",
        "2025-07-10",
        "2025-07-17"
    ])

    return train_df, evaluation_df


# ==========================================
# REAL DVC SNAPSHOT
# ==========================================

@pytest.fixture
def real_dvc_snapshot(
    isolated_dvc_repository,
    integration_datasets
):

    train_df, evaluation_df = integration_datasets

    return version_production_dataset(
        train_df=train_df,
        evaluation_df=evaluation_df,
        through_period="2025-07",
        production_dir=(
            isolated_dvc_repository
            / "data"
            / "production"
        )
    )


# ==========================================
# HELPER: SIMULATE DATASET CORRUPTION
# ==========================================

def corrupt_training_dataset(
    snapshot_directory: Path
):

    training_file = (
        snapshot_directory / "train.csv"
    )

    modified_df = pd.read_csv(
        training_file
    )

    modified_df.loc[
        0,
        NUMERICAL_FEATURES[0]
    ] = 999999.0

    temporary_file = (
        snapshot_directory / "modified.csv"
    )

    modified_df.to_csv(
        temporary_file,
        index=False
    )

    # Replace rather than modify a potentially
    # cache-linked file in place.

    temporary_file.replace(
        training_file
    )


# ==========================================
# TEST 1: DVC REGISTRATION
# ==========================================

def test_real_dvc_snapshot_registration(
    real_dvc_snapshot
):

    pointer = Path(
        real_dvc_snapshot["dvc_file_path"]
    )

    snapshot_directory = Path(
        real_dvc_snapshot["snapshot_directory"]
    )

    assert pointer.is_file()

    assert snapshot_directory.is_dir()

    assert (
        snapshot_directory / "train.csv"
    ).is_file()

    assert (
        snapshot_directory / "evaluation.csv"
    ).is_file()

    assert (
        snapshot_directory / "metadata.json"
    ).is_file()

    assert get_data_hash(pointer) == (
        real_dvc_snapshot["data_hash"]
    )

    assert verify_data_integrity(pointer)


# ==========================================
# TEST 2: CORRUPTION DETECTION
# ==========================================

def test_real_dvc_detects_modified_dataset(
    real_dvc_snapshot
):

    pointer = Path(
        real_dvc_snapshot["dvc_file_path"]
    )

    snapshot_directory = Path(
        real_dvc_snapshot["snapshot_directory"]
    )

    assert verify_data_integrity(pointer)

    corrupt_training_dataset(
        snapshot_directory
    )

    assert not verify_data_integrity(
        pointer
    )


# ==========================================
# TEST 3: DATASET ROLLBACK
# ==========================================

def test_real_dvc_dataset_rollback(
    isolated_dvc_repository,
    real_dvc_snapshot
):

    pointer = Path(
        real_dvc_snapshot["dvc_file_path"]
    )

    snapshot_directory = Path(
        real_dvc_snapshot["snapshot_directory"]
    )

    original_hash = get_data_hash(
        pointer
    )

    original_files = {

        filename: (
            snapshot_directory / filename
        ).read_bytes()

        for filename in [
            "train.csv",
            "evaluation.csv",
            "metadata.json"
        ]
    }

    assert verify_data_integrity(pointer)

    # Simulate corruption

    corrupt_training_dataset(
        snapshot_directory
    )

    assert not verify_data_integrity(
        pointer
    )

    # Restore original version

    subprocess.run(
        [
            "dvc",
            "checkout",
            "--force",
            str(pointer)
        ],
        cwd=isolated_dvc_repository,
        capture_output=True,
        text=True,
        check=True
    )

    # Verify restored integrity

    assert verify_data_integrity(
        pointer
    )

    assert get_data_hash(pointer) == (
        original_hash
    )

    # Verify exact original file contents

    for filename, original_bytes in (
        original_files.items()
    ):

        assert (
            snapshot_directory / filename
        ).read_bytes() == original_bytes


# ==========================================
# TEST 4: RESTORE DELETED DATASET
# ==========================================

def test_real_dvc_restore_deleted_dataset(
    isolated_dvc_repository,
    real_dvc_snapshot
):

    pointer = Path(
        real_dvc_snapshot["dvc_file_path"]
    )

    snapshot_directory = Path(
        real_dvc_snapshot["snapshot_directory"]
    )

    original_hash = get_data_hash(
        pointer
    )

    original_files = {

        filename: (
            snapshot_directory / filename
        ).read_bytes()

        for filename in [
            "train.csv",
            "evaluation.csv",
            "metadata.json"
        ]
    }

    # Simulate dataset loss

    shutil.rmtree(
        snapshot_directory
    )

    assert not snapshot_directory.exists()

    assert not verify_data_integrity(
        pointer
    )

    # Restore from DVC cache

    subprocess.run(
        [
            "dvc",
            "checkout",
            "--force",
            str(pointer)
        ],
        cwd=isolated_dvc_repository,
        capture_output=True,
        text=True,
        check=True
    )

    assert snapshot_directory.is_dir()

    assert verify_data_integrity(
        pointer
    )

    assert get_data_hash(pointer) == (
        original_hash
    )

    for filename, original_bytes in (
        original_files.items()
    ):

        assert (
            snapshot_directory / filename
        ).read_bytes() == original_bytes