from src.core.config import MODEL_DIRECTORY, BASELINE_FILENAME
import logging
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
logger = logging.getLogger(__name__)

# project
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / MODEL_DIRECTORY
BASELINE_PATH = MODEL_DIR / BASELINE_FILENAME

def save_model(model:Pipeline, path: str | Path = BASELINE_PATH)-> Path:

    
    if not isinstance(model, Pipeline):
        logger.error("Model must be an Sklearn pipeline")
        raise TypeError("Model must be an sklearn pipeline")

    check_is_fitted(model)
    path = Path(path)
    # create parent only if required
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,path)

    logger.info(f"Model saved successfully | Path: {path}")
    return path

def load_model(path:str| Path = BASELINE_PATH ) -> Pipeline :
    path = Path(path)

    if not path.is_file():
        logger.error(f"The path: {path} is not a model file")
        raise FileNotFoundError(f"Model artifact is not found at :{path}")

    model= joblib.load(path)
    if not isinstance(model, Pipeline):
        logger.error(f"The model is not an sklearn pipeline")
        raise TypeError(f"Loaded artifact must be an sklearn pipeline")

    check_is_fitted(model)

    logger.info(f"Model Loaded Successfully from path {path}")

    return model

    
