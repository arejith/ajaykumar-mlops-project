# This files contains the modules needed for ingesting the data
from pathlib import Path
import os
import logging
import pandas as pd
import time
from src.core.file_utils import check_directory
from src.core.config import HISTORY_MONTHS, HISTORY_YEAR

# Setting up directory paths 
DATA_DIR =Path(__file__).resolve().parents[2] / "data"
HISTORY_DIR = DATA_DIR / "history"
BATCH_DIR = DATA_DIR / "batches"
# Constant Values
MAX_RETRIES = 4
BASE_DELAY = 2

logger = logging.getLogger(__name__)



def read_with_retry(file_path:Path) -> pd.DataFrame:

    #check_file(file_path)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Successfully loaded {file_path.name}"
                        f" {len(df)} rows and {len(df.columns)} columns")

            return df
        except (FileNotFoundError,IsADirectoryError) as e:
            logger.error(f"Invalid file path: {file_path}")
            raise

        except (pd.errors.ParserError,pd.errors.EmptyDataError,UnicodeError) as e:
            logger.error(f"Invalid file contents :{file_path}")
            raise

        except OSError as e:
            if attempt == MAX_RETRIES:
                logger.error(f"failed to read :{file_path} after {attempt}")
                raise

            delay = BASE_DELAY *(2 ** (attempt - 1 ))
            logger.warning(f"attempt : {attempt} / {MAX_RETRIES}"
                           f"file path : {file_path}"
                           f"retrying after : {delay}")
            time.sleep(delay)

def load_history (year:int = HISTORY_YEAR, 
                  months :int  = HISTORY_MONTHS,
                   dir_path: Path = HISTORY_DIR ):
    if not 1 <= months <= 12:
        logger.error(f"Invalid number of months: {months}")
        raise ValueError("The number of months must be between 1 and 12")
    
    check_directory(dir_path)
    #load vehicles
    vehicles = read_with_retry(dir_path / "vehicles.csv")

    repairs_dict  = {}
    telemetry_dict = {}

    for month in range(1 , months + 1):
        month_id = f"{year}-{month:02d}"

        telemetry= read_with_retry(dir_path / f"telemetry_{month_id}.csv")
        repairs = read_with_retry (dir_path / f"repairs_{month_id}.csv")

        #telemetry_list.append(telemetry)
        telemetry_dict[month_id] = telemetry
        repairs_dict [month_id] = repairs

    logger.info (f"Historical data loaded successfully from : {dir_path}"
                 f" for year: {year} and months loaded: {month:02d}")

    return vehicles,telemetry_dict,repairs_dict

def load_batch(year: int,month: int,dir_path: Path = BATCH_DIR):

    if not 1 <= month <= 12:
        logger.error(f"Invalid length of month:{month}")
        raise ValueError("Expected month value between 1 and 12")

    check_directory(dir_path)

    month_id = f"{year}-{month:02d}"
    telemetry = read_with_retry (dir_path / f"telemetry_{month_id}.csv")
    repairs = read_with_retry(dir_path / f"repairs_{month_id}.csv")
    logger.info(f"Successfully loaded batch from {dir_path} for month_id {month_id}")

    return telemetry, repairs


if __name__ == "__main__":
    logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
                )
    print("Data Directory: ", type(Path(DATA_DIR)))
    print("History Directory: ", HISTORY_DIR)
    print("Batch Directroy: ", BATCH_DIR)
    print("suffix",DATA_DIR.suffix)
    vehicles, telemetry_dict, repairs_dict = load_history()
    print("Vehicles:", vehicles.shape)
    print("Telemetry months:", list(telemetry_dict.keys()))
    print("Repair months:", list(repairs_dict.keys()))

    for month_id, df in telemetry_dict.items():
        print(f"Telemetry {month_id}: {df.shape}")

    for month_id, df in repairs_dict.items():
        print(f"Repairs {month_id}: {df.shape}")

    load_batch(2025, 7)