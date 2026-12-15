import os
import re
import json
import time
import logging
import hashlib
import subprocess
import sys

from uuid import uuid4
from datetime import datetime, timezone

import requests

from dotenv import load_dotenv

from src.core.config import (
    PROJECT_ROOT,
    SERVING_MODEL_DIRECTORY
)


logger = logging.getLogger(__name__)

SERVING_DIR = PROJECT_ROOT / SERVING_MODEL_DIRECTORY

DEPLOYMENT_HISTORY = (
    PROJECT_ROOT / "artifacts" / "deployment_history.jsonl"
)


# ============================================================
# DEPLOYMENT CONFIGURATION
# ============================================================

def deployment_enabled() -> bool:

    load_dotenv(PROJECT_ROOT / ".env")

    return (
        os.getenv("AUTO_DEPLOY_ENABLED", "false")
        .strip()
        .lower()
        == "true"
    )


def get_required_env(name: str) -> str:

    value = os.getenv(name)

    if not value or not value.strip():

        raise RuntimeError(
            f"Missing deployment configuration: {name}"
        )

    return value.strip()


# ============================================================
# COMMAND EXECUTION
# ============================================================

def run_command(command: list[str], env=None) -> str:

    logger.info(
        "Executing command: %s",
        " ".join(command)
    )

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
        env=env
    )

    return result.stdout.strip()


# ============================================================
# MODEL ARTIFACT VALIDATION
# ============================================================

def verify_serving_artifacts() -> dict:

    metadata_path = SERVING_DIR / "metadata.json"

    version_path = SERVING_DIR / "VERSION"

    model_path = SERVING_DIR / "model.joblib"

    for path in [
        metadata_path,
        version_path,
        model_path
    ]:

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing serving artifact: {path}"
            )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    version = version_path.read_text().strip()

    if version != metadata["model_version"]:

        raise RuntimeError(
            "Serving model version mismatch"
        )

    if metadata["model_alias"] != "champion":

        raise RuntimeError(
            "Expected an exported champion model"
        )

    data_hash = metadata.get("data_hash")

    if not isinstance(data_hash, str) or not data_hash.strip():

        raise RuntimeError(
            "Missing model dataset hash"
        )

    with model_path.open("rb") as file:

        actual_hash = hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()

    if actual_hash != metadata["artifact_sha256"]:

        raise RuntimeError(
            "Serving artifact checksum mismatch"
        )

    logger.info(
        "Serving artifacts verified | "
        "Version: %s | Run ID: %s | Data hash: %s",
        version,
        metadata["run_id"],
        data_hash
    )

    return metadata


# ============================================================
# SOURCE CODE VERSION
# ============================================================

def get_git_commit() -> str:

    return run_command([
        "git",
        "rev-parse",
        "HEAD"
    ])


def verify_clean_repository() -> None:

    status = run_command([
        "git",
        "status",
        "--porcelain"
    ])

    if status:

        raise RuntimeError(
            "Repository contains uncommitted changes. "
            "Commit changes before deployment."
        )


# ============================================================
# AUTOMATED TESTING
# ============================================================

def run_deployment_tests() -> None:

    logger.info(
        "Running deployment regression tests"
    )

    test_env = os.environ.copy()

    test_env["AUTO_DEPLOY_ENABLED"] = "false"

    output = run_command(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q"
        ],
        env=test_env
    )

    logger.info(output)

    logger.info(
        "Deployment regression tests passed"
    )


# ============================================================
# DOCKER IMAGE BUILD
# ============================================================

def build_docker_image(
    image: str,
    metadata: dict,
    git_commit: str
) -> None:

    logger.info(
        "Building Docker image: %s",
        image
    )

    run_command([
        "docker",
        "build",
        "--label",
        f"org.opencontainers.image.revision={git_commit}",
        "--label",
        f"mlops.model.version={metadata['model_version']}",
        "--label",
        f"mlops.model.run_id={metadata['run_id']}",
        "--label",
        f"mlops.data.hash={metadata['data_hash']}",
        "--label",
        f"mlops.model.sha256={metadata['artifact_sha256']}",
        "-t",
        image,
        "."
    ])

    logger.info(
        "Docker image built successfully"
    )


# ============================================================
# GHCR IMAGE PUBLICATION
# ============================================================

def push_docker_image(image: str) -> str:

    logger.info(
        "Publishing Docker image: %s",
        image
    )

    output = run_command([
        "docker",
        "push",
        image
    ])

    matches = re.findall(
        r"digest:\s*(sha256:[a-f0-9]{64})",
        output
    )

    if not matches:

        raise RuntimeError(
            "Unable to determine published image digest"
        )

    digest = matches[-1]

    repository = image.rsplit(":", 1)[0]

    image_reference = (
        f"{repository}@{digest}"
    )

    logger.info(
        "Published image: %s",
        image_reference
    )

    return image_reference


# ============================================================
# RENDER DEPLOYMENT
# ============================================================

def trigger_render_deployment(
    image_reference: str
) -> None:

    hook_url = get_required_env(
        "RENDER_DEPLOY_HOOK_URL"
    )

    logger.info(
        "Triggering Render deployment | Image: %s",
        image_reference
    )

    try:

        response = requests.post(
            hook_url,
            params={
                "imgURL": image_reference
            },
            timeout=30,
            allow_redirects=False
        )

    except requests.RequestException:

        raise RuntimeError(
            "Render deployment request failed"
        ) from None

    if response.status_code not in (200, 202):

        raise RuntimeError(
            "Render deployment rejected | "
            f"HTTP status: {response.status_code}"
        )

    logger.info(
        "Render deployment request accepted"
    )


# ============================================================
# REMOTE DEPLOYMENT VERIFICATION
# ============================================================

def verify_remote_deployment(
    metadata: dict,
    timeout_seconds: int = 600,
    poll_interval: int = 15
) -> dict:

    service_url = get_required_env(
        "RENDER_SERVICE_URL"
    ).rstrip("/")

    api_key = get_required_env("API_KEY")

    headers = {
        "X-API-Key": api_key,
        "Cache-Control": "no-cache"
    }

    expected_fields = {
        "model_version": metadata["model_version"],
        "run_id": metadata["run_id"],
        "data_hash": metadata["data_hash"],
        "artifact_sha256": metadata["artifact_sha256"],
        "classification_threshold": (
            metadata["classification_threshold"]
        ),
        "exported_at": metadata["exported_at"]
    }

    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:

        try:

            response = requests.get(
                f"{service_url}/model-info",
                headers=headers,
                timeout=30,
                allow_redirects=False
            )

            if response.status_code in (401, 403):

                raise RuntimeError(
                    "Remote API authentication failed"
                )

            if response.status_code == 200:

                remote = response.json()

                matches = all(
                    remote.get(field) == expected
                    for field, expected
                    in expected_fields.items()
                )

                if (
                    matches
                    and remote.get(
                        "artifact_integrity_verified"
                    ) is True
                ):

                    logger.info(
                        "Remote model verified | "
                        "Version: %s | Run ID: %s",
                        remote["model_version"],
                        remote["run_id"]
                    )

                    return remote

                logger.info(
                    "Expected model not yet available"
                )

        except (
            requests.RequestException,
            ValueError
        ):

            logger.info(
                "Remote service temporarily unavailable"
            )

        time.sleep(poll_interval)

    raise TimeoutError(
        "Remote deployment verification timed out"
    )


# ============================================================
# DEPLOYMENT HISTORY
# ============================================================

def save_deployment_record(record: dict) -> None:

    DEPLOYMENT_HISTORY.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with DEPLOYMENT_HISTORY.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(record) + "\n"
        )


# ============================================================
# COMPLETE DEPLOYMENT PIPELINE
# ============================================================

def deploy_champion() -> dict:

    if not deployment_enabled():

        logger.info(
            "Automatic deployment is disabled"
        )

        return {
            "status": "SKIPPED",
            "reason": "Automatic deployment disabled"
        }

    record = {
        "deployment_id": uuid4().hex,
        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "STARTED"
    }

    try:

        record["stage"] = "CONFIGURATION"

        repository = get_required_env(
            "GHCR_IMAGE"
        )

        get_required_env(
            "RENDER_DEPLOY_HOOK_URL"
        )

        get_required_env(
            "RENDER_SERVICE_URL"
        )

        get_required_env("API_KEY")

        record["stage"] = "ARTIFACT_VALIDATION"

        metadata = verify_serving_artifacts()

        record["model_version"] = (
            metadata["model_version"]
        )

        record["run_id"] = metadata["run_id"]

        record["data_hash"] = metadata["data_hash"]

        record["training_git_commit"] = metadata.get(
            "training_git_commit"
        )

        record["artifact_sha256"] = (
            metadata["artifact_sha256"]
        )

        record["stage"] = "SOURCE_VERIFICATION"

        verify_clean_repository()

        git_commit = get_git_commit()

        record["deployment_git_commit"] = git_commit

        record["stage"] = "TESTING"

        run_deployment_tests()

        # Check artifacts again after testing
        if verify_serving_artifacts() != metadata:

            raise RuntimeError(
                "Serving artifacts changed during testing"
            )

        verify_clean_repository()

        if get_git_commit() != git_commit:

            raise RuntimeError(
                "Source commit changed during testing"
            )

        # Unique deployment release tag
        release = (
            f"release-{git_commit[:8]}-"
            f"{record['deployment_id'][:12]}"
        )

        image = f"{repository}:{release}"

        record["image_tag"] = image

        record["stage"] = "DOCKER_BUILD"

        build_docker_image(
            image,
            metadata,
            git_commit
        )

        record["stage"] = "GHCR_PUSH"

        image_reference = push_docker_image(
            image
        )

        record["image_reference"] = (
            image_reference
        )

        record["stage"] = "RENDER_DEPLOYMENT"

        trigger_render_deployment(
            image_reference
        )

        record["stage"] = "REMOTE_VERIFICATION"

        verify_remote_deployment(
            metadata
        )

        record["status"] = "SUCCESS"

        record["stage"] = "COMPLETE"

        logger.info(
            "Champion deployment completed successfully"
        )

    except Exception as error:

        record["status"] = "FAILED"

        # Avoid recording sensitive URLs or credentials
        record["error_type"] = type(error).__name__

        logger.error(
            "Deployment failed | Stage: %s | Error type: %s",
            record.get("stage"),
            record["error_type"]
        )

    finally:

        record["completed_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        save_deployment_record(record)

    return record


# ============================================================
# MANUAL DEPLOYMENT / RETRY
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    result = deploy_champion()

    print(
        json.dumps(result, indent=4)
    )

    if result["status"] == "FAILED":

        raise SystemExit(1)
