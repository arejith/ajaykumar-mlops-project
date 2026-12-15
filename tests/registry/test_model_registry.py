import json
import hashlib
import pytest

from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace
from contextlib import nullcontext

import src.registry.model_registry as registry


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def mock_registry(monkeypatch):

    client = Mock()

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: client
    )

    return client


@pytest.fixture
def mock_export(monkeypatch, tmp_path, mock_registry):

    mock_registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(
            version="3",
            run_id="test-run-id"
        )
    )

    # Mock training run lineage
    mock_registry.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(
            params={
                "data_hash": "test-data-hash"
            },
            tags={
                "mlflow.source.git.commit": "test-git-commit"
            }
        )
    )

    monkeypatch.setattr(
        registry,
        "PROJECT_ROOT",
        tmp_path
    )

    model = Mock()

    load = Mock(return_value=model)

    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "load_model",
        load
    )

    def fake_save_model(model, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_bytes(b"test-model-artifact")

        return path

    save = Mock(side_effect=fake_save_model)

    monkeypatch.setattr(
        registry,
        "save_model",
        save
    )

    return SimpleNamespace(
        client=mock_registry,
        model=model,
        load=load,
        save=save
    )


# ============================================================
# MODEL REGISTRATION
# ============================================================

def test_register_model(monkeypatch, mock_registry):

    mock_registry.search_model_versions.return_value = []

    download = Mock(
        return_value="model.joblib"
    )

    monkeypatch.setattr(
        registry.mlflow.artifacts,
        "download_artifacts",
        download
    )

    model = Mock()

    load = Mock(return_value=model)

    monkeypatch.setattr(
        registry,
        "load_model",
        load
    )

    start_run = Mock(
        return_value=nullcontext()
    )

    monkeypatch.setattr(
        registry.mlflow,
        "start_run",
        start_run
    )

    log_model = Mock(
        return_value=SimpleNamespace(
            registered_model_version=1
        )
    )

    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "log_model",
        log_model
    )

    version = registry.register_model("test_run")

    assert version == "1"

    download.assert_called_once_with(
        run_id="test_run",
        artifact_path="model.joblib"
    )

    load.assert_called_once_with("model.joblib")

    start_run.assert_called_once_with(
        run_id="test_run"
    )

    log_model.assert_called_once()

    assert (
        log_model.call_args.kwargs["registered_model_name"]
        == registry.REGISTERED_MODEL_NAME
    )

    assert (
        log_model.call_args.kwargs["serialization_format"]
        == "skops"
    )


def test_register_existing_model(mock_registry):

    mock_registry.search_model_versions.return_value = [
        SimpleNamespace(version="2")
    ]

    version = registry.register_model("test_run")

    assert version == "2"


def test_register_latest_version(mock_registry):

    mock_registry.search_model_versions.return_value = [
        SimpleNamespace(version="1"),
        SimpleNamespace(version="3"),
        SimpleNamespace(version="2")
    ]

    version = registry.register_model("test_run")

    assert version == "3"


def test_prevent_duplicate_registration(
    monkeypatch,
    mock_registry
):

    mock_registry.search_model_versions.return_value = [
        SimpleNamespace(version="3")
    ]

    download = Mock()
    load = Mock()
    log_model = Mock()

    monkeypatch.setattr(
        registry.mlflow.artifacts,
        "download_artifacts",
        download
    )

    monkeypatch.setattr(
        registry,
        "load_model",
        load
    )

    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "log_model",
        log_model
    )

    version = registry.register_model("test_run")

    assert version == "3"

    download.assert_not_called()
    load.assert_not_called()
    log_model.assert_not_called()


# ============================================================
# CHAMPION MODEL
# ============================================================

def test_get_champion(mock_registry):

    champion = SimpleNamespace(
        version="3",
        run_id="test-run-id"
    )

    mock_registry.get_model_version_by_alias.return_value = (
        champion
    )

    result = registry.get_champion()

    assert result == champion

    mock_registry.get_model_version_by_alias.assert_called_once_with(
        registry.REGISTERED_MODEL_NAME,
        "champion"
    )


def test_get_champion_not_found(mock_registry):

    error = registry.MlflowException(
        "Champion not found"
    )

    error.error_code = "RESOURCE_DOES_NOT_EXIST"

    mock_registry.get_model_version_by_alias.side_effect = error

    assert registry.get_champion() is None


def test_set_champion(mock_registry):

    registry.set_champion("3")

    mock_registry.set_registered_model_alias.assert_called_once_with(
        name=registry.REGISTERED_MODEL_NAME,
        alias="champion",
        version="3"
    )


# ============================================================
# MODEL EXPORT
# ============================================================

def test_export_champion_version(mock_export):

    registry.export_champion()

    mock_export.client.get_model_version_by_alias.assert_called_once_with(
        registry.REGISTERED_MODEL_NAME,
        "champion"
    )

    mock_export.load.assert_called_once_with(
        f"models:/{registry.REGISTERED_MODEL_NAME}/3"
    )


def test_export_model_file(mock_export, tmp_path):

    registry.export_champion()

    model_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "model.joblib"
    )

    assert model_path.is_file()

    mock_export.save.assert_called_once_with(
        mock_export.model,
        path=model_path
    )


def test_export_version_file(mock_export, tmp_path):

    registry.export_champion()

    version_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "VERSION"
    )

    assert version_path.is_file()

    assert version_path.read_text().strip() == "3"


# ============================================================
# MODEL METADATA
# ============================================================

def test_export_metadata_file(mock_export, tmp_path):

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    assert metadata_path.is_file()


def test_export_metadata_contents(mock_export, tmp_path):

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    assert (
        metadata["model_name"]
        == registry.REGISTERED_MODEL_NAME
    )

    assert metadata["model_version"] == "3"

    assert metadata["model_alias"] == "champion"

    assert metadata["run_id"] == "test-run-id"

    assert (
        metadata["classification_threshold"]
        == registry.CLASSIFICATION_THRESHOLD
    )


def test_export_artifact_checksum(mock_export, tmp_path):

    registry.export_champion()

    serving_dir = (
        tmp_path / registry.SERVING_MODEL_DIRECTORY
    )

    metadata = json.loads(
        (serving_dir / "metadata.json").read_text()
    )

    with (serving_dir / "model.joblib").open("rb") as file:

        expected_checksum = hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()

    assert (
        metadata["artifact_sha256"]
        == expected_checksum
    )

    assert len(metadata["artifact_sha256"]) == 64


def test_export_timestamp(mock_export, tmp_path):

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    exported_at = datetime.fromisoformat(
        metadata["exported_at"]
    )

    assert exported_at.tzinfo is not None

    assert exported_at.utcoffset().total_seconds() == 0


def test_export_metadata_version_consistency(
    mock_export,
    tmp_path
):

    registry.export_champion()

    serving_dir = (
        tmp_path / registry.SERVING_MODEL_DIRECTORY
    )

    version = (
        serving_dir / "VERSION"
    ).read_text().strip()

    metadata = json.loads(
        (serving_dir / "metadata.json").read_text()
    )

    assert version == metadata["model_version"]


def test_export_does_not_change_champion(mock_export):

    registry.export_champion()

    mock_export.client.set_registered_model_alias.assert_not_called()


# ============================================================
# DATA AND CODE LINEAGE
# ============================================================

def test_export_data_hash(mock_export, tmp_path):

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    assert metadata["data_hash"] == "test-data-hash"


def test_export_training_git_commit(mock_export, tmp_path):

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    assert metadata["training_git_commit"] == (
        "test-git-commit"
    )


def test_export_uses_champion_run_lineage(mock_export):

    registry.export_champion()

    mock_export.client.get_run.assert_called_once_with(
        "test-run-id"
    )


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"data_hash": ""},
        {"data_hash": "   "},
        {"data_hash": None}
    ]
)
def test_export_missing_data_hash(mock_export, params):

    mock_export.client.get_run.return_value.data.params = (
        params
    )

    with pytest.raises(
        RuntimeError,
        match="Missing dataset hash"
    ):

        registry.export_champion()

    # Prevent artifact generation without data lineage
    mock_export.load.assert_not_called()

    mock_export.save.assert_not_called()


def test_export_missing_git_commit(mock_export, tmp_path):

    mock_export.client.get_run.return_value.data.tags = {}

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    assert metadata["training_git_commit"] is None


def test_export_preserves_champion_data_hash(
    mock_export,
    tmp_path
):

    mock_export.client.get_run.return_value.data.params = {
        "data_hash": "original-champion-dataset-hash"
    }

    registry.export_champion()

    metadata_path = (
        tmp_path
        / registry.SERVING_MODEL_DIRECTORY
        / "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    assert metadata["data_hash"] == (
        "original-champion-dataset-hash"
    )

    assert metadata["run_id"] == "test-run-id"