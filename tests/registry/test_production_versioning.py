import json
import subprocess

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

import src.registry.production_versioning as versioning_module

from src.registry.production_versioning import (
    validate_snapshot_datasets,
    save_production_snapshot,
    register_production_snapshot,
    version_production_dataset
)

from src.data_preparation.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

from src.core.config import (
    TARGET_COLUMN,
    PREDICTION_WINDOW
)


# ==========================================
# SYNTHETIC DATASET FIXTURES
# ==========================================

@pytest.fixture
def snapshot_datasets():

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

        columns = list(
            METADATA_COLUMNS
            + FEATURE_COLUMNS
            + (TARGET_COLUMN,)
        )

        return pd.DataFrame(
            rows,
            columns=columns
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


@pytest.fixture
def production_directory(tmp_path):

    return tmp_path / "data" / "production"


@pytest.fixture
def saved_snapshot(
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    return save_production_snapshot(
        train_df=train_df,
        evaluation_df=evaluation_df,
        through_period="2025-07",
        production_dir=production_directory
    )


@pytest.fixture
def snapshot_metadata(saved_snapshot):

    with (
        saved_snapshot / "metadata.json"
    ).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


@pytest.fixture
def mocked_dvc(
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        versioning_module,
        "PROJECT_ROOT",
        tmp_path
    )

    def fake_subprocess_run(
        command,
        **kwargs
    ):

        snapshot_directory = Path(
            command[2]
        )

        pointer = (
            snapshot_directory.parent
            / f"{snapshot_directory.name}.dvc"
        )

        pointer.write_text(
            "outs:\n"
            "  - md5: synthetic_hash.dir\n"
            f"    path: {snapshot_directory.name}\n",
            encoding="utf-8"
        )

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="DVC snapshot registered",
            stderr=""
        )

    run_mock = Mock(
        side_effect=fake_subprocess_run
    )

    integrity_mock = Mock(
        return_value=True
    )

    hash_mock = Mock(
        return_value="synthetic_hash.dir"
    )

    monkeypatch.setattr(
        versioning_module.subprocess,
        "run",
        run_mock
    )

    monkeypatch.setattr(
        versioning_module,
        "verify_data_integrity",
        integrity_mock
    )

    monkeypatch.setattr(
        versioning_module,
        "get_data_hash",
        hash_mock
    )

    return {
        "run": run_mock,
        "integrity": integrity_mock,
        "hash": hash_mock
    }


# ==========================================
# SNAPSHOT DATASET VALIDATION
# ==========================================

def test_validate_snapshot_valid_datasets(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    validate_snapshot_datasets(
        train_df,
        evaluation_df
    )


@pytest.mark.parametrize(
    "dataset_name",
    ["Training", "Evaluation"]
)
def test_validate_snapshot_invalid_dataframe(
    snapshot_datasets,
    dataset_name
):

    train_df, evaluation_df = snapshot_datasets

    if dataset_name == "Training":

        train_df = None

    else:

        evaluation_df = None

    with pytest.raises(
        ValueError,
        match=f"{dataset_name} dataset must be a DataFrame"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


@pytest.mark.parametrize(
    "dataset_name",
    ["Training", "Evaluation"]
)
def test_validate_snapshot_empty_dataframe(
    snapshot_datasets,
    dataset_name
):

    train_df, evaluation_df = snapshot_datasets

    if dataset_name == "Training":

        train_df = train_df.iloc[0:0]

    else:

        evaluation_df = evaluation_df.iloc[0:0]

    with pytest.raises(
        ValueError,
        match=f"{dataset_name} dataset is empty"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_missing_feature(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    train_df = train_df.drop(
        columns=[FEATURE_COLUMNS[0]]
    )

    with pytest.raises(
        ValueError,
        match="missing columns"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_missing_target(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    evaluation_df = evaluation_df.drop(
        columns=[TARGET_COLUMN]
    )

    with pytest.raises(
        ValueError,
        match="missing columns"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


@pytest.mark.parametrize(
    "column",
    [
        "driver_id",
        "driver_name",
        "unexpected_column"
    ]
)
def test_validate_snapshot_unexpected_columns(
    snapshot_datasets,
    column
):

    train_df, evaluation_df = snapshot_datasets

    train_df[column] = "invalid"

    with pytest.raises(
        ValueError,
        match="unexpected columns"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_duplicate_columns(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    train_df = pd.concat(
        [
            train_df,
            train_df[[FEATURE_COLUMNS[0]]]
        ],
        axis=1
    )

    with pytest.raises(
        ValueError,
        match="duplicate columns"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_invalid_date_type(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    train_df["date"] = (
        train_df["date"].astype(str)
    )

    with pytest.raises(
        ValueError,
        match="invalid date type"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_missing_dates(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    train_df.loc[0, "date"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="missing dates"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_unknown_targets(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    train_df[TARGET_COLUMN] = (
        train_df[TARGET_COLUMN]
        .astype("Int64")
    )

    train_df.loc[0, TARGET_COLUMN] = pd.NA

    with pytest.raises(
        ValueError,
        match="unknown targets"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


@pytest.mark.parametrize(
    "invalid_target",
    [2, -1]
)
def test_validate_snapshot_invalid_targets(
    snapshot_datasets,
    invalid_target
):

    train_df, evaluation_df = snapshot_datasets

    train_df.loc[0, TARGET_COLUMN] = (
        invalid_target
    )

    with pytest.raises(
        ValueError,
        match="invalid targets"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


@pytest.mark.parametrize(
    "target_value",
    [0, 1]
)
def test_validate_snapshot_single_class(
    snapshot_datasets,
    target_value
):

    train_df, evaluation_df = snapshot_datasets

    evaluation_df[TARGET_COLUMN] = target_value

    with pytest.raises(
        ValueError,
        match="must contain both target classes"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


def test_validate_snapshot_duplicate_records(
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    train_df = pd.concat(
        [
            train_df,
            train_df.iloc[[0]]
        ],
        ignore_index=True
    )

    with pytest.raises(
        ValueError,
        match="duplicate records"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


@pytest.mark.parametrize(
    "training_date",
    [
        "2025-06-17",
        "2025-06-25",
        "2025-07-01"
    ]
)
def test_validate_snapshot_temporal_leakage(
    snapshot_datasets,
    training_date
):

    train_df, evaluation_df = snapshot_datasets

    train_df.loc[
        train_df.index[-1],
        "date"
    ] = pd.Timestamp(training_date)

    with pytest.raises(
        ValueError,
        match="Temporal leakage detected"
    ):

        validate_snapshot_datasets(
            train_df,
            evaluation_df
        )


# ==========================================
# SNAPSHOT CREATION TESTS
# ==========================================

def test_save_snapshot_returns_path(
    saved_snapshot
):

    assert isinstance(
        saved_snapshot,
        Path
    )

    assert saved_snapshot.is_dir()


def test_save_snapshot_creates_expected_files(
    saved_snapshot
):

    expected_files = {
        "train.csv",
        "evaluation.csv",
        "metadata.json"
    }

    actual_files = {
        path.name
        for path in saved_snapshot.iterdir()
    }

    assert actual_files == expected_files


def test_save_snapshot_month_directory(
    saved_snapshot,
    production_directory
):

    assert saved_snapshot.parent == (
        production_directory.resolve()
        / "2025-07"
    )


def test_save_snapshot_training_csv(
    saved_snapshot,
    snapshot_datasets
):

    train_df, _ = snapshot_datasets

    restored_df = pd.read_csv(
        saved_snapshot / "train.csv",
        parse_dates=["date"]
    )

    pd.testing.assert_frame_equal(
        restored_df,
        train_df.reset_index(drop=True),
        check_dtype=False
    )


def test_save_snapshot_evaluation_csv(
    saved_snapshot,
    snapshot_datasets
):

    _, evaluation_df = snapshot_datasets

    restored_df = pd.read_csv(
        saved_snapshot / "evaluation.csv",
        parse_dates=["date"]
    )

    pd.testing.assert_frame_equal(
        restored_df,
        evaluation_df.reset_index(drop=True),
        check_dtype=False
    )


def test_save_snapshot_metadata_identity(
    saved_snapshot,
    snapshot_metadata
):

    assert snapshot_metadata["snapshot_id"] == (
        saved_snapshot.name
    )

    assert snapshot_metadata["through_period"] == (
        "2025-07"
    )

    assert snapshot_metadata["created_at"]


def test_save_snapshot_metadata_sample_counts(
    snapshot_metadata
):

    assert snapshot_metadata[
        "training_samples"
    ] == 4

    assert snapshot_metadata[
        "evaluation_samples"
    ] == 4


def test_save_snapshot_metadata_observation_period(
    snapshot_metadata
):

    assert snapshot_metadata[
        "observation_end"
    ] == "2025-07-31"

    assert snapshot_metadata[
        "evaluation_start"
    ] == "2025-07-01"

    assert snapshot_metadata[
        "prediction_window"
    ] == PREDICTION_WINDOW


def test_save_snapshot_metadata_date_ranges(
    snapshot_metadata
):

    assert pd.Timestamp(
        snapshot_metadata["training_start"]
    ) == pd.Timestamp("2025-06-01")

    assert pd.Timestamp(
        snapshot_metadata["training_end"]
    ) == pd.Timestamp("2025-06-16")

    assert pd.Timestamp(
        snapshot_metadata["evaluation_first_date"]
    ) == pd.Timestamp("2025-07-01")

    assert pd.Timestamp(
        snapshot_metadata["evaluation_last_date"]
    ) == pd.Timestamp("2025-07-17")


def test_save_snapshot_metadata_target_distribution(
    snapshot_metadata
):

    assert snapshot_metadata[
        "training_target_distribution"
    ] == {
        "0": 2,
        "1": 2
    }

    assert snapshot_metadata[
        "evaluation_target_distribution"
    ] == {
        "0": 2,
        "1": 2
    }


def test_save_snapshot_metadata_feature_schema(
    snapshot_metadata
):

    assert snapshot_metadata[
        "feature_columns"
    ] == list(FEATURE_COLUMNS)

    assert snapshot_metadata[
        "target_column"
    ] == TARGET_COLUMN


def test_save_snapshot_metadata_dtypes(
    snapshot_metadata,
    snapshot_datasets
):

    train_df, evaluation_df = snapshot_datasets

    assert snapshot_metadata[
        "training_dtypes"
    ] == {
        column: str(dtype)

        for column, dtype in train_df.dtypes.items()
    }

    assert snapshot_metadata[
        "evaluation_dtypes"
    ] == {
        column: str(dtype)

        for column, dtype in evaluation_df.dtypes.items()
    }


def test_save_snapshot_unique_identifiers(
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    first = save_production_snapshot(
        train_df,
        evaluation_df,
        "2025-07",
        production_directory
    )

    second = save_production_snapshot(
        train_df,
        evaluation_df,
        "2025-07",
        production_directory
    )

    assert first != second

    assert first.is_dir()

    assert second.is_dir()


def test_save_snapshot_preserves_input(
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    original_train = train_df.copy(deep=True)

    original_evaluation = evaluation_df.copy(
        deep=True
    )

    save_production_snapshot(
        train_df,
        evaluation_df,
        "2025-07",
        production_directory
    )

    pd.testing.assert_frame_equal(
        train_df,
        original_train
    )

    pd.testing.assert_frame_equal(
        evaluation_df,
        original_evaluation
    )


def test_save_snapshot_invalid_period(
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    with pytest.raises(ValueError):

        save_production_snapshot(
            train_df,
            evaluation_df,
            "2025-13",
            production_directory
        )

    assert not production_directory.exists()


def test_save_snapshot_wrong_evaluation_month(
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    with pytest.raises(
        ValueError,
        match="Evaluation records must belong"
    ):

        save_production_snapshot(
            train_df,
            evaluation_df,
            "2025-08",
            production_directory
        )


def test_save_snapshot_immature_records(
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    evaluation_df.loc[
        evaluation_df.index[-1],
        "date"
    ] = pd.Timestamp("2025-07-18")

    with pytest.raises(
        ValueError,
        match="contains immature records"
    ):

        save_production_snapshot(
            train_df,
            evaluation_df,
            "2025-07",
            production_directory
        )


def test_save_snapshot_write_failure_cleanup(
    monkeypatch,
    snapshot_datasets,
    production_directory
):

    train_df, evaluation_df = snapshot_datasets

    def fail_csv_write(*args, **kwargs):

        raise OSError(
            "Synthetic disk write failure"
        )

    monkeypatch.setattr(
        pd.DataFrame,
        "to_csv",
        fail_csv_write
    )

    with pytest.raises(
        OSError,
        match="Synthetic disk write failure"
    ):

        save_production_snapshot(
            train_df,
            evaluation_df,
            "2025-07",
            production_directory
        )

    month_directory = (
        production_directory / "2025-07"
    )

    assert not list(
        month_directory.iterdir()
    )


# ==========================================
# DVC REGISTRATION TESTS
# ==========================================

def test_register_snapshot_returns_pointer_and_hash(
    saved_snapshot,
    mocked_dvc
):

    pointer, data_hash = (
        register_production_snapshot(
            saved_snapshot
        )
    )

    assert pointer.is_file()

    assert data_hash == "synthetic_hash.dir"


def test_register_snapshot_dvc_command(
    saved_snapshot,
    mocked_dvc,
    tmp_path
):

    register_production_snapshot(
        saved_snapshot
    )

    mocked_dvc["run"].assert_called_once_with(
        [
            "dvc",
            "add",
            str(saved_snapshot.resolve())
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True
    )


def test_register_snapshot_integrity_verification(
    saved_snapshot,
    mocked_dvc
):

    pointer, _ = register_production_snapshot(
        saved_snapshot
    )

    mocked_dvc[
        "integrity"
    ].assert_called_once_with(pointer)


def test_register_snapshot_hash_retrieval(
    saved_snapshot,
    mocked_dvc
):

    pointer, _ = register_production_snapshot(
        saved_snapshot
    )

    mocked_dvc[
        "hash"
    ].assert_called_once_with(pointer)


def test_register_snapshot_existing_pointer(
    saved_snapshot,
    mocked_dvc
):

    first = register_production_snapshot(
        saved_snapshot
    )

    mocked_dvc["run"].reset_mock()

    second = register_production_snapshot(
        saved_snapshot
    )

    assert first == second

    mocked_dvc["run"].assert_not_called()

    assert mocked_dvc[
        "integrity"
    ].call_count == 2


def test_register_snapshot_missing_directory(
    tmp_path,
    mocked_dvc
):

    missing_directory = (
        tmp_path / "missing"
    )

    with pytest.raises(
        FileNotFoundError,
        match="Snapshot directory not found"
    ):

        register_production_snapshot(
            missing_directory
        )

    mocked_dvc["run"].assert_not_called()


def test_register_snapshot_outside_project(
    saved_snapshot,
    monkeypatch,
    mocked_dvc,
    tmp_path
):

    monkeypatch.setattr(
        versioning_module,
        "PROJECT_ROOT",
        tmp_path / "different_project"
    )

    with pytest.raises(
        ValueError,
        match="inside the project directory"
    ):

        register_production_snapshot(
            saved_snapshot
        )

    mocked_dvc["run"].assert_not_called()


def test_register_snapshot_missing_file(
    saved_snapshot,
    mocked_dvc
):

    (
        saved_snapshot / "train.csv"
    ).unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Missing snapshot file"
    ):

        register_production_snapshot(
            saved_snapshot
        )

    mocked_dvc["run"].assert_not_called()


def test_register_snapshot_dvc_command_failure(
    saved_snapshot,
    mocked_dvc
):

    mocked_dvc["run"].side_effect = (
        subprocess.CalledProcessError(
            returncode=1,
            cmd=["dvc", "add"]
        )
    )

    with pytest.raises(
        subprocess.CalledProcessError
    ):

        register_production_snapshot(
            saved_snapshot
        )

    mocked_dvc[
        "integrity"
    ].assert_not_called()

    mocked_dvc[
        "hash"
    ].assert_not_called()


def test_register_snapshot_pointer_not_created(
    saved_snapshot,
    mocked_dvc
):

    mocked_dvc["run"].side_effect = None

    mocked_dvc["run"].return_value = (
        subprocess.CompletedProcess(
            args=["dvc", "add"],
            returncode=0,
            stdout="",
            stderr=""
        )
    )

    with pytest.raises(
        FileNotFoundError,
        match="DVC pointer was not created"
    ):

        register_production_snapshot(
            saved_snapshot
        )

    mocked_dvc[
        "integrity"
    ].assert_not_called()


def test_register_snapshot_integrity_failure(
    saved_snapshot,
    mocked_dvc
):

    mocked_dvc[
        "integrity"
    ].return_value = False

    with pytest.raises(
        RuntimeError,
        match="Production dataset integrity"
    ):

        register_production_snapshot(
            saved_snapshot
        )

    mocked_dvc[
        "hash"
    ].assert_not_called()


def test_register_snapshot_hash_failure(
    saved_snapshot,
    mocked_dvc
):

    mocked_dvc[
        "hash"
    ].side_effect = ValueError(
        "Missing or invalid data hash"
    )

    with pytest.raises(
        ValueError,
        match="Missing or invalid data hash"
    ):

        register_production_snapshot(
            saved_snapshot
        )


# ==========================================
# COMPLETE VERSIONING WORKFLOW
# ==========================================

def test_version_production_dataset_success(
    snapshot_datasets,
    production_directory,
    mocked_dvc
):

    train_df, evaluation_df = snapshot_datasets

    result = version_production_dataset(
        train_df=train_df,
        evaluation_df=evaluation_df,
        through_period="2025-07",
        production_dir=production_directory
    )

    assert result["through_period"] == (
        "2025-07"
    )

    assert result["data_hash"] == (
        "synthetic_hash.dir"
    )

    assert Path(
        result["snapshot_directory"]
    ).is_dir()

    assert Path(
        result["dvc_file_path"]
    ).is_file()

    assert result["training_samples"] == 4

    assert result["evaluation_samples"] == 4


def test_version_production_dataset_identity(
    snapshot_datasets,
    production_directory,
    mocked_dvc
):

    train_df, evaluation_df = snapshot_datasets

    result = version_production_dataset(
        train_df,
        evaluation_df,
        "2025-07",
        production_directory
    )

    snapshot_directory = Path(
        result["snapshot_directory"]
    )

    pointer = Path(
        result["dvc_file_path"]
    )

    assert result["snapshot_id"] == (
        snapshot_directory.name
    )

    assert pointer.name == (
        f"{result['snapshot_id']}.dvc"
    )


def test_version_production_dataset_save_failure(
    snapshot_datasets,
    monkeypatch
):

    train_df, evaluation_df = snapshot_datasets

    save_mock = Mock(
        side_effect=ValueError(
            "Snapshot validation failed"
        )
    )

    register_mock = Mock()

    monkeypatch.setattr(
        versioning_module,
        "save_production_snapshot",
        save_mock
    )

    monkeypatch.setattr(
        versioning_module,
        "register_production_snapshot",
        register_mock
    )

    with pytest.raises(
        ValueError,
        match="Snapshot validation failed"
    ):

        version_production_dataset(
            train_df,
            evaluation_df,
            "2025-07"
        )

    register_mock.assert_not_called()


def test_version_production_dataset_registration_failure(
    snapshot_datasets,
    production_directory,
    mocked_dvc
):

    train_df, evaluation_df = snapshot_datasets

    mocked_dvc[
        "integrity"
    ].return_value = False

    with pytest.raises(
        RuntimeError,
        match="Production dataset integrity"
    ):

        version_production_dataset(
            train_df,
            evaluation_df,
            "2025-07",
            production_directory
        )


def test_version_production_dataset_multiple_attempts(
    snapshot_datasets,
    production_directory,
    mocked_dvc
):

    train_df, evaluation_df = snapshot_datasets

    first = version_production_dataset(
        train_df,
        evaluation_df,
        "2025-07",
        production_directory
    )

    second = version_production_dataset(
        train_df,
        evaluation_df,
        "2025-07",
        production_directory
    )

    assert first["snapshot_id"] != (
        second["snapshot_id"]
    )

    assert first["snapshot_directory"] != (
        second["snapshot_directory"]
    )

    assert first["dvc_file_path"] != (
        second["dvc_file_path"]
    )

    assert Path(
        first["snapshot_directory"]
    ).is_dir()

    assert Path(
        second["snapshot_directory"]
    ).is_dir()

    assert mocked_dvc["run"].call_count == 2