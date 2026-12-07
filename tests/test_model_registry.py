
import pytest

from unittest.mock import Mock
from types import SimpleNamespace
from contextlib import nullcontext

import src.model_registry as registry


# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def mock_registry(monkeypatch):

    client = Mock()

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        Mock(return_value=client)
    )

    return client


@pytest.fixture
def mock_export(monkeypatch, tmp_path, mock_registry):

    mock_registry.get_model_version_by_alias.return_value = (
        SimpleNamespace(version="3")
    )

    monkeypatch.setattr(
        registry,
        "PROJECT_ROOT",
        tmp_path
    )

    monkeypatch.setattr(
        registry,
        "SERVING_MODEL_DIRECTORY",
        "models/serving"
    )

    model = Mock()

    load = Mock(return_value=model)

    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "load_model",
        load
    )

    def fake_save(model, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_bytes(b"test model")

        return path

    save = Mock(side_effect=fake_save)

    monkeypatch.setattr(
        registry,
        "save_model",
        save
    )

    return {
        "directory": tmp_path / "models/serving",
        "model": model,
        "load": load,
        "save": save
    }


# ============================================================
# MODEL REGISTRATION TESTS
# ============================================================


def test_register_new_model(monkeypatch, mock_registry):

    mock_registry.search_model_versions.return_value = []

    download = Mock(return_value="model.joblib")

    model = Mock()

    load = Mock(return_value=model)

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

    start_run = Mock(return_value=nullcontext())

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

    assert log_model.call_args.args[0] is model

    assert (
        log_model.call_args.kwargs["registered_model_name"]
        == registry.REGISTERED_MODEL_NAME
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
# CHAMPION ASSIGNMENT TESTS
# ============================================================


def test_set_champion(mock_registry):

    registry.set_champion("3")

    mock_registry.set_registered_model_alias.assert_called_once_with(
        name=registry.REGISTERED_MODEL_NAME,
        alias="champion",
        version="3"
    )


def test_rollback(mock_registry):

    registry.set_champion("2")

    mock_registry.set_registered_model_alias.assert_called_once_with(
        name=registry.REGISTERED_MODEL_NAME,
        alias="champion",
        version="2"
    )


def test_roll_forward(mock_registry):

    registry.set_champion("2")

    registry.set_champion("3")

    assert (
        mock_registry.set_registered_model_alias.call_count
        == 2
    )

    mock_registry.set_registered_model_alias.assert_called_with(
        name=registry.REGISTERED_MODEL_NAME,
        alias="champion",
        version="3"
    )


# ============================================================
# CHAMPION EXPORT TESTS
# ============================================================


def test_export_champion_version(
    mock_registry,
    mock_export
):

    registry.export_champion()

    mock_registry.get_model_version_by_alias.assert_called_once_with(
        registry.REGISTERED_MODEL_NAME,
        "champion"
    )

    mock_export["load"].assert_called_once_with(
        f"models:/{registry.REGISTERED_MODEL_NAME}/3"
    )


def test_export_model_file(mock_export):

    registry.export_champion()

    expected_path = (
        mock_export["directory"] / "model.joblib"
    )

    mock_export["save"].assert_called_once_with(
        mock_export["model"],
        path=expected_path
    )

    assert expected_path.is_file()


def test_export_version_file(mock_export):

    registry.export_champion()

    version_file = (
        mock_export["directory"] / "VERSION"
    )

    assert version_file.is_file()

    assert version_file.read_text().strip() == "3"
