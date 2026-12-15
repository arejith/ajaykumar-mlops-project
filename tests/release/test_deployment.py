import json
import hashlib
import pytest

from unittest.mock import Mock

import src.release.deployment as deployment


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def serving_artifacts(monkeypatch, tmp_path):

    serving_dir = tmp_path / "serving"
    serving_dir.mkdir()

    model_path = serving_dir / "model.joblib"
    model_path.write_bytes(b"test-model-artifact")

    metadata = {
        "model_name": "fleet_predictive_maintainance",
        "model_version": "2",
        "model_alias": "champion",
        "run_id": "test-run-id",
        "data_hash": "test-data-hash",
        "training_git_commit": "test-training-commit",
        "classification_threshold": 0.5,
        "artifact_sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest(),
        "exported_at": "2026-12-14T12:00:00+00:00"
    }

    (serving_dir / "VERSION").write_text("2")

    (serving_dir / "metadata.json").write_text(
        json.dumps(metadata)
    )

    monkeypatch.setattr(
        deployment,
        "SERVING_DIR",
        serving_dir
    )

    return serving_dir, metadata


@pytest.fixture
def deployment_mocks(
    monkeypatch,
    tmp_path,
    serving_artifacts
):

    _, metadata = serving_artifacts

    monkeypatch.setattr(
        deployment,
        "DEPLOYMENT_HISTORY",
        tmp_path / "deployment_history.jsonl"
    )

    monkeypatch.setattr(
        deployment,
        "deployment_enabled",
        Mock(return_value=True)
    )

    monkeypatch.setenv(
        "GHCR_IMAGE",
        "ghcr.io/test/fleet-maintenance-api"
    )

    monkeypatch.setenv(
        "RENDER_DEPLOY_HOOK_URL",
        "https://example.com/deploy"
    )

    monkeypatch.setenv(
        "RENDER_SERVICE_URL",
        "https://example.com"
    )

    monkeypatch.setenv(
        "API_KEY",
        "test-api-key"
    )

    mocks = {
        "verify_clean_repository": Mock(),
        "get_git_commit": Mock(
            return_value="abcdef1234567890"
        ),
        "run_deployment_tests": Mock(),
        "build_docker_image": Mock(),
        "push_docker_image": Mock(
            return_value=(
                "ghcr.io/test/fleet-maintenance-api@sha256:"
                + "a" * 64
            )
        ),
        "trigger_render_deployment": Mock(),
        "verify_remote_deployment": Mock(
            return_value=metadata
        )
    }

    for name, mock in mocks.items():

        monkeypatch.setattr(
            deployment,
            name,
            mock
        )

    return mocks


# ============================================================
# DEPLOYMENT CONFIGURATION
# ============================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        ("true", True),
        ("TRUE", True),
        ("false", False),
        ("", False)
    ]
)
def test_deployment_enabled(
    monkeypatch,
    value,
    expected
):

    monkeypatch.setattr(
        deployment,
        "load_dotenv",
        Mock()
    )

    monkeypatch.setenv(
        "AUTO_DEPLOY_ENABLED",
        value
    )

    assert deployment.deployment_enabled() is expected


def test_missing_configuration(monkeypatch):

    monkeypatch.delenv(
        "GHCR_IMAGE",
        raising=False
    )

    with pytest.raises(
        RuntimeError,
        match="Missing deployment configuration"
    ):

        deployment.get_required_env("GHCR_IMAGE")


# ============================================================
# ARTIFACT VERIFICATION
# ============================================================

def test_valid_serving_artifacts(serving_artifacts):

    _, metadata = serving_artifacts

    result = deployment.verify_serving_artifacts()

    assert result == metadata


@pytest.mark.parametrize(
    "filename",
    [
        "model.joblib",
        "VERSION",
        "metadata.json"
    ]
)
def test_missing_artifact(serving_artifacts, filename):

    serving_dir, _ = serving_artifacts

    (serving_dir / filename).unlink()

    with pytest.raises(FileNotFoundError):

        deployment.verify_serving_artifacts()


def test_corrupted_model_artifact(serving_artifacts):

    serving_dir, _ = serving_artifacts

    (serving_dir / "model.joblib").write_bytes(
        b"corrupted-model"
    )

    with pytest.raises(
        RuntimeError,
        match="checksum mismatch"
    ):

        deployment.verify_serving_artifacts()


def test_model_version_mismatch(serving_artifacts):

    serving_dir, _ = serving_artifacts

    (serving_dir / "VERSION").write_text("99")

    with pytest.raises(
        RuntimeError,
        match="version mismatch"
    ):

        deployment.verify_serving_artifacts()


@pytest.mark.parametrize(
    "data_hash",
    [None, "", "   "]
)
def test_missing_data_hash(serving_artifacts, data_hash):

    serving_dir, metadata = serving_artifacts

    metadata["data_hash"] = data_hash

    (serving_dir / "metadata.json").write_text(
        json.dumps(metadata)
    )

    with pytest.raises(
        RuntimeError,
        match="Missing model dataset hash"
    ):

        deployment.verify_serving_artifacts()


def test_non_champion_artifact(serving_artifacts):

    serving_dir, metadata = serving_artifacts

    metadata["model_alias"] = "challenger"

    (serving_dir / "metadata.json").write_text(
        json.dumps(metadata)
    )

    with pytest.raises(
        RuntimeError,
        match="Expected an exported champion"
    ):

        deployment.verify_serving_artifacts()


# ============================================================
# DOCKER OPERATIONS
# ============================================================

def test_docker_build_labels(
    monkeypatch,
    serving_artifacts
):

    _, metadata = serving_artifacts

    command = Mock()

    monkeypatch.setattr(
        deployment,
        "run_command",
        command
    )

    deployment.build_docker_image(
        "ghcr.io/test/fleet:v1",
        metadata,
        "test-commit"
    )

    arguments = command.call_args.args[0]

    assert arguments[:2] == ["docker", "build"]

    assert (
        "mlops.data.hash=test-data-hash"
        in arguments
    )

    assert (
        "mlops.model.run_id=test-run-id"
        in arguments
    )

    assert (
        "org.opencontainers.image.revision=test-commit"
        in arguments
    )


def test_docker_push_digest(monkeypatch):

    digest = "sha256:" + "a" * 64

    monkeypatch.setattr(
        deployment,
        "run_command",
        Mock(
            return_value=f"v1: digest: {digest} size: 856"
        )
    )

    result = deployment.push_docker_image(
        "ghcr.io/test/fleet:v1"
    )

    assert result == (
        f"ghcr.io/test/fleet@{digest}"
    )


def test_missing_image_digest(monkeypatch):

    monkeypatch.setattr(
        deployment,
        "run_command",
        Mock(return_value="No digest available")
    )

    with pytest.raises(
        RuntimeError,
        match="Unable to determine"
    ):

        deployment.push_docker_image(
            "ghcr.io/test/fleet:v1"
        )


# ============================================================
# RENDER DEPLOYMENT
# ============================================================

def test_render_deploy_hook(monkeypatch):

    monkeypatch.setenv(
        "RENDER_DEPLOY_HOOK_URL",
        "https://example.com/deploy"
    )

    post = Mock(
        return_value=Mock(status_code=200)
    )

    monkeypatch.setattr(
        deployment.requests,
        "post",
        post
    )

    image = (
        "ghcr.io/test/fleet@sha256:"
        + "a" * 64
    )

    deployment.trigger_render_deployment(image)

    post.assert_called_once_with(
        "https://example.com/deploy",
        params={"imgURL": image},
        timeout=30,
        allow_redirects=False
    )


def test_render_rejected_deployment(monkeypatch):

    monkeypatch.setenv(
        "RENDER_DEPLOY_HOOK_URL",
        "https://example.com/deploy"
    )

    monkeypatch.setattr(
        deployment.requests,
        "post",
        Mock(
            return_value=Mock(status_code=403)
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Render deployment rejected"
    ):

        deployment.trigger_render_deployment(
            "test-image"
        )


# ============================================================
# REMOTE MODEL VERIFICATION
# ============================================================

def test_remote_model_verification(
    monkeypatch,
    serving_artifacts
):

    _, metadata = serving_artifacts

    monkeypatch.setenv(
        "RENDER_SERVICE_URL",
        "https://example.com"
    )

    monkeypatch.setenv(
        "API_KEY",
        "test-key"
    )

    remote_metadata = {
        **metadata,
        "artifact_integrity_verified": True
    }

    response = Mock(status_code=200)

    response.json.return_value = remote_metadata

    monkeypatch.setattr(
        deployment.requests,
        "get",
        Mock(return_value=response)
    )

    result = deployment.verify_remote_deployment(
        metadata
    )

    assert result["run_id"] == metadata["run_id"]

    assert result["data_hash"] == metadata["data_hash"]

    assert (
        result["artifact_sha256"]
        == metadata["artifact_sha256"]
    )


def test_remote_authentication_failure(
    monkeypatch,
    serving_artifacts
):

    _, metadata = serving_artifacts

    monkeypatch.setenv(
        "RENDER_SERVICE_URL",
        "https://example.com"
    )

    monkeypatch.setenv(
        "API_KEY",
        "incorrect-key"
    )

    monkeypatch.setattr(
        deployment.requests,
        "get",
        Mock(
            return_value=Mock(status_code=401)
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Remote API authentication failed"
    ):

        deployment.verify_remote_deployment(metadata)


@pytest.mark.parametrize(
    "field",
    [
        "model_version",
        "run_id",
        "data_hash",
        "artifact_sha256"
    ]
)
def test_remote_lineage_mismatch(
    monkeypatch,
    serving_artifacts,
    field
):

    _, metadata = serving_artifacts

    monkeypatch.setenv(
        "RENDER_SERVICE_URL",
        "https://example.com"
    )

    monkeypatch.setenv("API_KEY", "test-key")

    remote_metadata = {
        **metadata,
        "artifact_integrity_verified": True
    }

    remote_metadata[field] = "incorrect-value"

    response = Mock(status_code=200)

    response.json.return_value = remote_metadata

    monkeypatch.setattr(
        deployment.requests,
        "get",
        Mock(return_value=response)
    )

    monkeypatch.setattr(
        deployment.time,
        "monotonic",
        Mock(side_effect=[0, 0, 2])
    )

    monkeypatch.setattr(
        deployment.time,
        "sleep",
        Mock()
    )

    with pytest.raises(TimeoutError):

        deployment.verify_remote_deployment(
            metadata,
            timeout_seconds=1,
            poll_interval=0
        )


# ============================================================
# COMPLETE DEPLOYMENT PIPELINE
# ============================================================

def test_deployment_disabled(
    monkeypatch,
    deployment_mocks
):

    monkeypatch.setattr(
        deployment,
        "deployment_enabled",
        Mock(return_value=False)
    )

    result = deployment.deploy_champion()

    assert result["status"] == "SKIPPED"

    deployment_mocks[
        "build_docker_image"
    ].assert_not_called()

    deployment_mocks[
        "trigger_render_deployment"
    ].assert_not_called()


def test_successful_deployment(deployment_mocks):

    result = deployment.deploy_champion()

    assert result["status"] == "SUCCESS"

    assert result["stage"] == "COMPLETE"

    assert result["data_hash"] == "test-data-hash"

    assert result["run_id"] == "test-run-id"

    assert result["model_version"] == "2"

    for operation in [
        "run_deployment_tests",
        "build_docker_image",
        "push_docker_image",
        "trigger_render_deployment",
        "verify_remote_deployment"
    ]:

        deployment_mocks[
            operation
        ].assert_called_once()


@pytest.mark.parametrize(
    "operation,stage",
    [
        ("run_deployment_tests", "TESTING"),
        ("build_docker_image", "DOCKER_BUILD"),
        ("push_docker_image", "GHCR_PUSH"),
        (
            "trigger_render_deployment",
            "RENDER_DEPLOYMENT"
        ),
        (
            "verify_remote_deployment",
            "REMOTE_VERIFICATION"
        )
    ]
)
def test_deployment_failure(
    deployment_mocks,
    operation,
    stage
):

    deployment_mocks[operation].side_effect = (
        RuntimeError("Simulated failure")
    )

    result = deployment.deploy_champion()

    assert result["status"] == "FAILED"

    assert result["stage"] == stage

    assert result["error_type"] == "RuntimeError"


def test_failed_tests_prevent_deployment(deployment_mocks):

    deployment_mocks[
        "run_deployment_tests"
    ].side_effect = RuntimeError("Tests failed")

    result = deployment.deploy_champion()

    assert result["status"] == "FAILED"

    for operation in [
        "build_docker_image",
        "push_docker_image",
        "trigger_render_deployment"
    ]:

        deployment_mocks[
            operation
        ].assert_not_called()


def test_deployment_history(deployment_mocks):

    result = deployment.deploy_champion()

    history = deployment.DEPLOYMENT_HISTORY

    assert history.is_file()

    record = json.loads(
        history.read_text().strip()
    )

    assert record == result

    assert record["data_hash"] == "test-data-hash"

    assert "image_reference" in record

    assert "deployment_git_commit" in record


def test_unique_deployment_image_tags(deployment_mocks):

    first = deployment.deploy_champion()

    second = deployment.deploy_champion()

    assert first["image_tag"] != second["image_tag"]