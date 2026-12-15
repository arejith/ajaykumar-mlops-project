import logging
from pathlib import Path
import yaml
from src.core.config import HISTORICAL_DVC_FILE
import subprocess
import json

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DVC_FILE_PATH = PROJECT_ROOT / HISTORICAL_DVC_FILE

def get_data_hash(dvc_file_path: str| Path = DVC_FILE_PATH) -> str:

    path = Path(dvc_file_path)
    if not path.is_file():
        logger.error(f"The DVC file path does not exist at:{path}")
        raise FileNotFoundError(f"DVC pointer file not found: {path}")

    with path.open("r",encoding="utf-8") as f:
        dvc_meta = yaml.safe_load(f)

    if not isinstance(dvc_meta,dict):
        logger.error("The DVC metadata is invalid")
        raise ValueError("DVC metadata invalid")
    outs = dvc_meta.get('outs')

    if not isinstance(outs, list) or len(outs) != 1:
        logger.error("DVC pointer must contain exactly one output")
        raise ValueError("DVC pointer must contain exactly one output")

    if not isinstance(outs[0], dict):
        logger.error("Invalid DVC output metadata")
        raise ValueError("Invalid DVC output metadata")

    # Extracting hash value 
    get_hash = outs[0].get("md5")
    if not isinstance(get_hash,str) or not get_hash.strip():
        logger.info (f"dataset hash : {get_hash}")
        raise ValueError("Missing or invalid data hash")

    logger.info(f"Dataset hash: {get_hash} ")    
    return get_hash

def verify_data_integrity(dvc_file_path:str | Path = DVC_FILE_PATH) -> bool:
    path = Path(dvc_file_path).resolve()

    if not path.is_file():
        logger.error(f"DVC pointer file not found at : {path} ")
        raise FileNotFoundError(f"DVC pointer not found: {path}")

    result = subprocess.run([
        "dvc", "status",
        str(path), "--json"
    ],
    cwd= PROJECT_ROOT,
    capture_output=True,
    text= True,
    check = True
    )

    status = json.loads(result.stdout)

    if not isinstance(status,dict):
         raise ValueError("Unexpected DVC status response")

    if status:
        logger.error(f"Dataset integrity check failed: {status}")
        return False

    logger.info("Dataset integrity verification passed")

    return True

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    if not verify_data_integrity():

        raise RuntimeError(
            "Historical dataset has changed"
        )

    print(get_data_hash())