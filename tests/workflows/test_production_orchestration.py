from unittest.mock import Mock

import pandas as pd
import pytest

import src.workflows.orchestration as orchestration

from src.data_preparation.feature_engineering import FEATURE_COLUMNS


MONTH_ID = "2025-07"
BATCH_HASH = "a" * 64


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def mocked_workflow(monkeypatch, tmp_path):

    vehicles = pd.DataFrame({
        "vehicle_id": ["V001", "V002"]
    })

    telemetry = pd.DataFrame({
        "vehicle_id": ["V001", "V002"]
    })

    current_df = pd.DataFrame({
        "vehicle_id": ["V001", "V002"],
        "date": pd.to_datetime([
            "2025-07-01",
            "2025-07-02"
        ])
    })

    mocks = {

        "discover_batches": Mock(
            return_value=[MONTH_ID]
        ),

        "load_manifest": Mock(
            return_value={}
        ),

        "read_with_retry": Mock(
            return_value=vehicles
        ),

        "process_batch": Mock(
            return_value={
                "month_id": MONTH_ID,
                "batch_hash": BATCH_HASH,
                "status": "accepted",
                "action": "PENDING_MONITORING"
            }
        ),

        "load_accepted_batch": Mock(
            return_value=(
                telemetry,
                pd.DataFrame()
            )
        ),

        "prepare_features": Mock(
            return_value=current_df
        ),

        "production_pipeline": Mock(
            return_value={
                "window_id": MONTH_ID,
                "alert_decision": "ok",
                "action": "WAIT",
                "reason": "No persistent drift detected",
                "champion_version": "3",
                "retrained": False,
                "promoted": False
            }
        ),

        "save_batch_predictions": Mock(
            return_value=(
                tmp_path / "predictions_2025-07.csv"
            )
        ),

        "save_manifest": Mock()
    }

    for name, mock in mocks.items():

        monkeypatch.setattr(
            orchestration,
            name,
            mock
        )

    return mocks


# ==========================================
# TEST 1: NO NEW BATCHES
# ==========================================

def test_no_batches(mocked_workflow):

    mocked_workflow[
        "discover_batches"
    ].return_value = []

    result = orchestration.run_production_pipeline()

    assert result == []

    mocked_workflow[
        "read_with_retry"
    ].assert_not_called()

    mocked_workflow[
        "production_pipeline"
    ].assert_not_called()

    mocked_workflow[
        "save_batch_predictions"
    ].assert_not_called()


# ==========================================
# TEST 2: UNCHANGED BATCH
# ==========================================

def test_unchanged_batch(mocked_workflow):

    mocked_workflow["process_batch"].return_value = {
        "month_id": MONTH_ID,
        "batch_hash": BATCH_HASH,
        "status": "accepted",
        "action": "SKIP"
    }

    result = orchestration.run_production_pipeline()

    assert result[0]["action"] == "SKIP"

    mocked_workflow[
        "load_accepted_batch"
    ].assert_not_called()

    mocked_workflow[
        "production_pipeline"
    ].assert_not_called()

    mocked_workflow[
        "save_batch_predictions"
    ].assert_not_called()


# ==========================================
# TEST 3: REJECTED BATCH
# ==========================================

def test_rejected_batch(mocked_workflow):

    mocked_workflow["process_batch"].return_value = {
        "month_id": MONTH_ID,
        "batch_hash": BATCH_HASH,
        "status": "rejected",
        "action": "FIX_DATA"
    }

    result = orchestration.run_production_pipeline()

    assert result[0]["action"] == "FIX_DATA"

    mocked_workflow[
        "prepare_features"
    ].assert_not_called()

    mocked_workflow[
        "production_pipeline"
    ].assert_not_called()

    mocked_workflow[
        "save_batch_predictions"
    ].assert_not_called()


# ==========================================
# TEST 4 AND 5: SAVE PREDICTIONS FOR OK/WARN
# ==========================================

@pytest.mark.parametrize(
    "alert_decision,action",
    [
        ("ok", "WAIT"),
        ("WARN: investigate", "INVESTIGATE")
    ]
)
def test_predictions_saved(
    mocked_workflow,
    alert_decision,
    action
):

    mocked_workflow[
        "production_pipeline"
    ].return_value.update({
        "alert_decision": alert_decision,
        "action": action
    })

    results = orchestration.run_production_pipeline()

    result = results[0]

    assert result["action"] == action

    assert result["prediction_path"] is not None

    preparation_arguments = mocked_workflow[
        "prepare_features"
    ].call_args.kwargs

    assert preparation_arguments[
        "include_target"
    ] is False

    current_df = mocked_workflow[
        "prepare_features"
    ].return_value

    pipeline_arguments = mocked_workflow[
        "production_pipeline"
    ].call_args.kwargs

    assert pipeline_arguments[
        "auto_retrain"
    ] is True

    assert pipeline_arguments[
        "current_df"
    ] is current_df

    prediction_arguments = mocked_workflow[
        "save_batch_predictions"
    ].call_args.kwargs

    assert prediction_arguments[
        "current_df"
    ] is current_df

    assert prediction_arguments[
        "month_id"
    ] == MONTH_ID

    assert prediction_arguments[
        "champion_version"
    ] == "3"

    saved_manifest = mocked_workflow[
        "save_manifest"
    ].call_args.args[0]

    assert saved_manifest[
        MONTH_ID
    ]["action"] == action

    assert saved_manifest[
        MONTH_ID
    ]["champion_version"] == "3"


# ==========================================
# TEST 6: SIGNIFICANT DRIFT
# ==========================================

def test_significant_drift_withholds_predictions(
    mocked_workflow
):

    mocked_workflow[
        "production_pipeline"
    ].return_value.update({
        "alert_decision": "ACT: retrain candidate",
        "action": "RETRAIN",
        "reason": "PROMOTE",
        "champion_version": "4",
        "retrained": True,
        "promoted": True
    })

    results = orchestration.run_production_pipeline()

    result = results[0]

    assert result["action"] == "RETRAIN"

    assert result["retrained"] is True

    assert result["champion_version"] == "4"

    assert result["prediction_path"] is None

    mocked_workflow[
        "save_batch_predictions"
    ].assert_not_called()

    saved_manifest = mocked_workflow[
        "save_manifest"
    ].call_args.args[0]

    assert saved_manifest[
        MONTH_ID
    ]["action"] == "RETRAIN"

    assert saved_manifest[
        MONTH_ID
    ]["champion_version"] == "4"


# ==========================================
# TEST 7: RESUME PENDING BATCH
# ==========================================

def test_resume_pending_batch(mocked_workflow):

    mocked_workflow[
        "discover_batches"
    ].return_value = []

    mocked_workflow[
        "load_manifest"
    ].return_value = {
        MONTH_ID: {
            "batch_hash": BATCH_HASH,
            "status": "accepted",
            "action": "PENDING_MONITORING"
        }
    }

    result = orchestration.run_production_pipeline()

    assert result[0]["action"] == "WAIT"

    mocked_workflow[
        "process_batch"
    ].assert_not_called()

    mocked_workflow[
        "load_accepted_batch"
    ].assert_called_once_with(
        month_id=MONTH_ID,
        batch_hash=BATCH_HASH
    )

    mocked_workflow[
        "production_pipeline"
    ].assert_called_once()

    mocked_workflow[
        "save_manifest"
    ].assert_called_once()


# ==========================================
# TEST 8: ACTUAL PREDICTION CSV GENERATION
# ==========================================

def test_save_batch_predictions(
    monkeypatch,
    tmp_path
):

    serving_directory = tmp_path / "serving"

    serving_directory.mkdir()

    (serving_directory / "VERSION").write_text("3")

    predictions_directory = (
        tmp_path / "predictions"
    )

    monkeypatch.setattr(
        orchestration,
        "PROJECT_ROOT",
        tmp_path
    )

    monkeypatch.setattr(
        orchestration,
        "SERVING_MODEL_DIRECTORY",
        "serving"
    )

    monkeypatch.setattr(
        orchestration,
        "PREDICTIONS_DIR",
        predictions_directory
    )

    model = Mock()

    model.predict.return_value = [0, 1]

    import numpy as np

    model.predict_proba.return_value = np.array([
        [0.90, 0.10],
        [0.20, 0.80]
    ])

    load_model_mock = Mock(
        return_value=model
    )

    monkeypatch.setattr(
        orchestration,
        "load_model",
        load_model_mock
    )

    current_df = pd.DataFrame({
        "vehicle_id": ["V001", "V002"],
        "date": pd.to_datetime([
            "2025-07-01",
            "2025-07-02"
        ])
    })

    for column in FEATURE_COLUMNS:

        current_df[column] = 10

    output_path = orchestration.save_batch_predictions(
        current_df=current_df,
        month_id=MONTH_ID,
        champion_version="3"
    )

    assert output_path.is_file()

    results = pd.read_csv(output_path)

    assert len(results) == 2

    assert list(results.columns) == [
        "vehicle_id",
        "date",
        "predicted_class",
        "repair_probability",
        "model_version"
    ]

    assert results[
        "predicted_class"
    ].tolist() == [0, 1]

    assert results[
        "repair_probability"
    ].tolist() == pytest.approx([
        0.10,
        0.80
    ])

    assert results[
        "model_version"
    ].astype(str).tolist() == ["3", "3"]

    load_model_mock.assert_called_once_with(
        serving_directory / "model.joblib"
    )