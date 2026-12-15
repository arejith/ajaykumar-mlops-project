from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def check_directory(dir_path: Path):

    if not dir_path.exists():
        logger.error(f"The specified path does not exist :{dir_path}")
        raise FileNotFoundError(f"The specifed directory does not exist : {dir_path}")

    if not dir_path.is_dir():
        logger.error(f"The path is not a directory: {dir_path}")
        raise NotADirectoryError(f"Expected a directory path but recieved a : {dir_path}")

    logger.info(f"The directory checks have been passed")

def check_file(file_path: Path):
    # This line is not really need but keeping it if we uses this module outside
    #file_path = Path(file_path)

    if not file_path.exists():
        logger.error(f"The file not found: {file_path}")
        raise FileNotFoundError(f"The specified file does not exist: {file_path} ")

    if not file_path.is_file():
        logger.error(f"Invalid file path:{file_path} ")
        raise ValueError(f"Expected a file but recieved a non-file path: {file_path} ")

    if file_path.suffix.lower() != ".csv":
        logger.error(f"Unsupported file format: {file_path}")
        raise ValueError(f"Expected a .csv file but recieved a : {file_path}")

    logger.info("The file_check test passed successfully")
