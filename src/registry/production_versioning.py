import logging
import json
import subprocess

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from tempfile import TemporaryDirectory

import pandas as pd

from src.core.config import (
    PROJECT_ROOT,
    TARGET_COLUMN,
    PREDICTION_WINDOW
)

from src.data_ingestion.ingestion import DATA_DIR

from src.data_preparation.feature_engineering import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS
)

from src.data_ingestion.batch_manifest import validate_month_id

from src.core.get_data_hash import (
    get_data_hash,
    verify_data_integrity
)


logger = logging.getLogger(__name__)


PRODUCTION_DATA_DIR = DATA_DIR / "production"


# ==========================================
# SNAPSHOT VALIDATION
# ==========================================

def validate_snapshot_datasets(
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame
) -> None:

    required_columns = set(
        METADATA_COLUMNS
        + FEATURE_COLUMNS
        + (TARGET_COLUMN,)
    )

    for name, df in (
        ("Training", train_df),
        ("Evaluation", evaluation_df)
    ):

        if not isinstance(df, pd.DataFrame):

            raise ValueError(
                f"{name} dataset must be a DataFrame"
            )

        if df.empty:

            raise ValueError(
                f"{name} dataset is empty"
            )

        if df.columns.duplicated().any():

            raise ValueError(
                f"{name} dataset contains duplicate columns"
            )

        missing_columns = (
            required_columns - set(df.columns)
        )

        unexpected_columns = (
            set(df.columns) - required_columns
        )

        if missing_columns:

            raise ValueError(
                f"{name} dataset missing columns: "
                f"{sorted(missing_columns)}"
            )

        if unexpected_columns:

            raise ValueError(
                f"{name} dataset unexpected columns: "
                f"{sorted(unexpected_columns)}"
            )

        if not pd.api.types.is_datetime64_any_dtype(
            df["date"]
        ):

            raise ValueError(
                f"{name} dataset contains invalid date type"
            )

        if df["date"].isna().any():

            raise ValueError(
                f"{name} dataset contains missing dates"
            )

        if df[TARGET_COLUMN].isna().any():

            raise ValueError(
                f"{name} dataset contains unknown targets"
            )

        if not df[TARGET_COLUMN].isin([0, 1]).all():

            raise ValueError(
                f"{name} dataset contains invalid targets"
            )

        if df[TARGET_COLUMN].nunique() != 2:

            raise ValueError(
                f"{name} dataset must contain both "
                f"target classes"
            )

        if df.duplicated(
            subset=["vehicle_id", "date"]
        ).any():

            raise ValueError(
                f"{name} dataset contains duplicate records"
            )

    # Verify temporal separation

    if (
        train_df["date"].max()
        + pd.Timedelta(days=PREDICTION_WINDOW)
        >= evaluation_df["date"].min()
    ):

        raise ValueError(
            "Temporal leakage detected between "
            "training and evaluation datasets"
        )


# ==========================================
# SAVE PRODUCTION DATASET SNAPSHOT
# ==========================================

def save_production_snapshot(
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    through_period: str,
    production_dir: Path = PRODUCTION_DATA_DIR
) -> Path:

    validate_month_id(through_period)

    validate_snapshot_datasets(
        train_df,
        evaluation_df
    )

    period = pd.Period(
        through_period,
        freq="M"
    )

    observation_end = (
        period.end_time.normalize()
    )

    evaluation_start = period.start_time

    # Ensure evaluation belongs to the selected month

    if not (
        evaluation_df["date"]
        .dt.to_period("M")
        == period
    ).all():

        raise ValueError(
            "Evaluation records must belong to "
            "the production period"
        )

    # Verify target maturity

    for name, df in (
        ("Training", train_df),
        ("Evaluation", evaluation_df)
    ):

        immature_records = (
            df["date"]
            + pd.Timedelta(days=PREDICTION_WINDOW)
            > observation_end
        )

        if immature_records.any():

            raise ValueError(
                f"{name} dataset contains immature records"
            )

    production_dir = Path(
        production_dir
    ).resolve()

    month_directory = (
        production_dir / through_period
    )

    month_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot_id = uuid4().hex

    snapshot_directory = (
        month_directory / snapshot_id
    )

    if snapshot_directory.exists():

        raise FileExistsError(
            f"Snapshot already exists: "
            f"{snapshot_directory}"
        )

    metadata = {

        "snapshot_id": snapshot_id,

        "through_period": through_period,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "observation_end": (
            observation_end.strftime("%Y-%m-%d")
        ),

        "evaluation_start": (
            evaluation_start.strftime("%Y-%m-%d")
        ),

        "prediction_window": PREDICTION_WINDOW,

        "training_samples": len(train_df),

        "evaluation_samples": len(evaluation_df),

        "training_start": (
            train_df["date"].min().isoformat()
        ),

        "training_end": (
            train_df["date"].max().isoformat()
        ),

        "evaluation_first_date": (
            evaluation_df["date"].min().isoformat()
        ),

        "evaluation_last_date": (
            evaluation_df["date"].max().isoformat()
        ),

        "training_target_distribution": {

            str(key): int(value)

            for key, value in (
                train_df[TARGET_COLUMN]
                .value_counts()
                .items()
            )
        },

        "evaluation_target_distribution": {

            str(key): int(value)

            for key, value in (
                evaluation_df[TARGET_COLUMN]
                .value_counts()
                .items()
            )
        },

        "feature_columns": list(FEATURE_COLUMNS),

        "target_column": TARGET_COLUMN,

        "training_dtypes": {
            column: str(dtype)
            for column, dtype in train_df.dtypes.items()
        },

        "evaluation_dtypes": {
            column: str(dtype)
            for column, dtype in evaluation_df.dtypes.items()
        }
    }

    # Stage files before publishing the snapshot

    with TemporaryDirectory(
        dir=month_directory
    ) as temporary_directory:

        staged_directory = (
            Path(temporary_directory)
            / "snapshot"
        )

        staged_directory.mkdir()

        train_df.to_csv(
            staged_directory / "train.csv",
            index=False
        )

        evaluation_df.to_csv(
            staged_directory / "evaluation.csv",
            index=False
        )

        with (
            staged_directory / "metadata.json"
        ).open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                sort_keys=True,
                allow_nan=False
            )

        staged_directory.rename(
            snapshot_directory
        )

    logger.info(
        f"Production snapshot saved | "
        f"Period: {through_period} | "
        f"Snapshot: {snapshot_id} | "
        f"Training samples: {len(train_df)} | "
        f"Evaluation samples: {len(evaluation_df)}"
    )

    return snapshot_directory


# ==========================================
# REGISTER SNAPSHOT WITH DVC
# ==========================================

def register_production_snapshot(
    snapshot_directory: Path
) -> tuple[Path, str]:

    snapshot_directory = Path(
        snapshot_directory
    ).resolve()

    if not snapshot_directory.is_dir():

        raise FileNotFoundError(
            f"Snapshot directory not found: "
            f"{snapshot_directory}"
        )

    if not snapshot_directory.is_relative_to(
        PROJECT_ROOT.resolve()
    ):

        raise ValueError(
            "Snapshot must be located inside "
            "the project directory"
        )

    expected_files = {
        "train.csv",
        "evaluation.csv",
        "metadata.json"
    }

    for filename in expected_files:

        if not (
            snapshot_directory / filename
        ).is_file():

            raise FileNotFoundError(
                f"Missing snapshot file: {filename}"
            )

    dvc_file_path = (
        snapshot_directory.parent
        / f"{snapshot_directory.name}.dvc"
    )

    # Avoid overwriting an existing DVC version

    if not dvc_file_path.exists():

        logger.info(
            f"Registering production dataset with DVC: "
            f"{snapshot_directory}"
        )

        result = subprocess.run(
            [
                "dvc",
                "add",
                str(snapshot_directory)
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True
        )

        if result.stdout:

            logger.info(result.stdout.strip())

    else:

        logger.info(
            f"Existing DVC snapshot pointer found: "
            f"{dvc_file_path}"
        )

    if not dvc_file_path.is_file():

        raise FileNotFoundError(
            f"DVC pointer was not created: "
            f"{dvc_file_path}"
        )

    # Reuse existing integrity verification

    if not verify_data_integrity(
        dvc_file_path
    ):

        raise RuntimeError(
            "Production dataset integrity "
            "verification failed"
        )

    # Reuse existing DVC hash retrieval

    data_hash = get_data_hash(
        dvc_file_path
    )

    logger.info(
        f"Production snapshot registered | "
        f"Pointer: {dvc_file_path} | "
        f"Dataset hash: {data_hash}"
    )

    return dvc_file_path, data_hash


# ==========================================
# COMPLETE DATASET VERSIONING
# ==========================================

def version_production_dataset(
    train_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    through_period: str,
    production_dir: Path = PRODUCTION_DATA_DIR
) -> dict:

    snapshot_directory = save_production_snapshot(
        train_df=train_df,
        evaluation_df=evaluation_df,
        through_period=through_period,
        production_dir=production_dir
    )

    dvc_file_path, data_hash = (
        register_production_snapshot(
            snapshot_directory
        )
    )

    result = {

        "through_period": through_period,

        "snapshot_id": snapshot_directory.name,

        "snapshot_directory": str(
            snapshot_directory
        ),

        "dvc_file_path": str(dvc_file_path),

        "data_hash": data_hash,

        "training_samples": len(train_df),

        "evaluation_samples": len(evaluation_df)
    }

    logger.info(
        f"Production dataset versioning completed | "
        f"Period: {through_period} | "
        f"Dataset hash: {data_hash}"
    )

    return result