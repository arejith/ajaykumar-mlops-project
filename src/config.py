import logging
from pathlib import Path
import yaml


logger = logging.getLogger("__name__")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

def load_config(config_path:str|Path = CONFIG_PATH):

    if not config_path.is_file():
        raise FileNotFoundError(f"Config file does not exist at : {CONFIG_PATH}")

    with config_path.open("r",encoding="utf-8") as file:
        config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Cofig file is not a dict")
    
        logger.info(f" Configuration file loaded successfully")
        return config

CONFIG= load_config()

### Random State intialization
RANDOM_STATE = CONFIG["reproducibility"]["random_state"]
N_JOBS = CONFIG["reproducibility"]["n_jobs"]

### Historical Data initialization
HISTORY_YEAR = CONFIG["data"]["history_year"]
HISTORY_MONTHS = CONFIG["data"]["history_months"]
OBESERVATION_END = CONFIG["data"]["observation_end"]

## DATASET SPLITTING 
VALIDATION_START = CONFIG["split"]["validation_start"]
TEST_START = CONFIG["split"]["test_start"]

# Target configuration
PREDICTION_WINDOW = CONFIG["target"]["prediction_window"]
TARGET_COLUMN = CONFIG["target"]["column"]

# Model configuration
MAX_ITER = CONFIG["model"]["baseline"]["max_iter"]
SOLVER = CONFIG["model"]["baseline"]["solver"]
CLASS_WEIGHT = CONFIG["model"]["baseline"]["class_weight"]

CLASSIFICATION_THRESHOLD = CONFIG["model"][
    "classification_threshold"
]

# Preprocessing
NUMERICAL_IMPUTATION = CONFIG["preprocessing"]["numerical_imputation"]
CATEGORICAL_UNKNOWN = CONFIG["preprocessing"]["categorical_unknown"]

# model artificat
MODEL_DIRECTORY = CONFIG["artifacts"]["model_directory"]
# model baseline name
BASELINE_FILENAME = CONFIG["artifacts"]["baseline_file"]

# Historical Dvc file location
HISTORICAL_DVC_FILE = CONFIG["versioning"]["historical_dvc_file"]

# Experiment tracking configuration
EXPERIMENT_NAME = CONFIG["experiment_tracking"]["experiment_name"]
TRACKING_URI = CONFIG["experiment_tracking"]["tracking_uri"]
ARTIFACT_DIRECTORY = CONFIG["experiment_tracking"]["artifact_directory"]

# promotion rule
MIN_AUC_GAIN = CONFIG["promotion"]["min_auc_gain"]
### challenger config
N_ESTIMATORS = CONFIG["model"]["challenger"]["n_estimators"]
MAX_DEPTH = CONFIG["model"]["challenger"]["max_depth"]

### registered model name
REGISTERED_MODEL_NAME = CONFIG["experiment_tracking"]["registered_model_name"]

# model serving directry
SERVING_MODEL_DIRECTORY = CONFIG["serving"]["model_directory"]

# monitoring configuration
PSI_WARNING_THRESHOLD = CONFIG['monitoring']["psi_warning_threshold"]
PSI_ACTION_THRESHOLD = CONFIG["monitoring"]["psi_action_threshold"]
CONSECUTIVE_WINDOWS = CONFIG["monitoring"]["consecutive_windows"]
MONITORING_HISTORY_PATH = CONFIG["monitoring"]["history_path"]