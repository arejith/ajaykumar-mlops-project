# This file contains code of preprocessing the raw data

import logging
import pandas as pd
import numpy as np
from src.data_validation.checks import (
    check_dataframe,
    VEHICLE_CATEGORIES,
    REPAIR_CATEGORIES,
    VEHICLE_DTYPES,
    TELEMETRY_DTYPES,
    REPAIR_DTYPES,
    TELEMETRY_RANGES,
    REPAIR_RANGES,
    OPTIONAL_MISSING_COLUMNS
)


# Date columns 
TELEMETRY_DATE_COLUMNS = (
    "date",
    "last_service_date"
)

REPAIR_DATE_COLUMNS = (
    "repair_date",
)

TELEMETRY_IMPUTATION_COLUMNS = (
    "max_engine_temp_c",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km"
)

TELEMETRY_PII_COLUMNS = (
    "driver_id",
    "driver_name"
)

PREPROCESSING_CONFIG = {

    "vehicles": {
        "categorical_values": VEHICLE_CATEGORIES,
        "date_columns": (),
        "data_types": VEHICLE_DTYPES,
        "pii_columns": (),
        "numerical_ranges": {}
    },

    "telemetry": {
        "categorical_values": {},
        "date_columns": TELEMETRY_DATE_COLUMNS,
        "data_types": TELEMETRY_DTYPES,
        "pii_columns": TELEMETRY_PII_COLUMNS,
        "numerical_ranges": TELEMETRY_RANGES
    },

    "repairs": {
        "categorical_values": REPAIR_CATEGORIES,
        "date_columns": REPAIR_DATE_COLUMNS,
        "data_types": REPAIR_DTYPES,
        "pii_columns": (),
        "numerical_ranges": REPAIR_RANGES
    }
}

logger = logging.getLogger(__name__)

def standardize_columns(df:pd.DataFrame) -> pd.DataFrame:
    check_dataframe(df)
    df = df.copy()

    original_columns = df.columns.tolist()

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[\s-]+", "_", regex=True)
        )

    if df.columns.duplicated().any():
        logger.error(f"Duplicate columns still there after standardization")
        raise ValueError(f"Duplicate columns detected after standardization")

    changed_count = sum (
        old != new
        for old, new in zip(df.columns.tolist(), original_columns)
    )

    logger.info(
        f"Column standardization completed |"
        f"Changed columns : {changed_count}"
    )
    return df

def normalize_vehicle_ids (df: pd.DataFrame) -> pd.DataFrame:
    
    check_dataframe(df)
    df = df.copy()

    if 'vehicle_id' not in df.columns:
        logger.error("vehicle_id is not present Dataframe")
        raise ValueError("Expected: vehicle_id | column not present")

    original_ids = df['vehicle_id']

    normalized_ids = (
        original_ids
        .astype("string")
        .str.strip()
        .str.upper()
        .str.replace("-","",regex= False)
    )

    changed_count = (
        original_ids != normalized_ids
    ).fillna(False).sum()

    df['vehicle_id'] = normalized_ids

    logger.info (f" vehicle_id normalization complete|"
                 f" {changed_count} counts replaced")

    return df

def remove_duplicates(df : pd.DataFrame) -> pd.DataFrame:

    duplicated_count = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)

    logger.info (f"{duplicated_count} number of duplicates dropped."
                 f" remaining rows : {len(df)}")
    return df

def normalize_categorical_values(df : pd.DataFrame,
                                 categorical_values : dict[str,set]) -> pd.DataFrame:

    check_dataframe(df)
    df = df.copy()

    for column, allowed_values in categorical_values.items():
        if column not in df.columns:
            logger.error(f"Categorical column: {column} not present in DataFrame")
            raise ValueError(f"Expected Categorical column : {column} ")

        original_values = df[column].astype("string")

        mapping = {value.lower() : value
                   for value in allowed_values
                   }

        normalized_values = (
            original_values
            .str.strip()
            .str.lower()
            .map(mapping)
            .fillna(original_values)
        )

        changed_count = (
            original_values != normalized_values
        ).fillna(False).sum() 

        df[column] = normalized_values

        logger.info(f"Categorical Normalization completed for {column}|"
                    f"Changed records: {changed_count}")

    return df

def standardize_dates(
        df:pd.DataFrame,
        date_columns : tuple[str,...]) -> pd.DataFrame:

    check_dataframe(df)
    df = df.copy()

    for column in date_columns:
        if column not in df.columns:
            logger.error(f"Missing date columns: {column}")
            raise ValueError(f"Missing column | Expected : {column}")

        original_dates = df[column]

        standardized_dates = pd.to_datetime(
            original_dates,
            format="mixed",
            errors="coerce"
        )

        invalid_mask = (
            original_dates.notna()
            & standardized_dates.isna()
        )

        invalid_count = invalid_mask.sum()

        if invalid_count > 0:
            logger.warning(
                f" Invalid dates detected in column {column}"
                f"| {invalid_count} records detected"
            )

        df[column] = standardized_dates

        logger.info( f"Date standardization completed for {column} | "
            f"Data type: {df[column].dtype} "
        )
    return df

def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    check_dataframe(df)
    #df.copy() explict copy is unecessary since drop duplicates return a new copy

    original_count = len(df)

    df = df.drop_duplicates(
        keep="first",
    ).reset_index(drop=True)

    removed_count = original_count - len(df)

    logger.info(
        f" Exact duplicate removal completed |"
        f" Removed: {removed_count} |"
        f" Remaining Records: {len(df)}"
    )

    return df

def standardize_numerical_values(df: pd.DataFrame,
                                 expected_dtype: dict[str,str],
                                 ) -> pd.DataFrame:

    check_dataframe(df)
    df = df.copy()

    for column,dtype in expected_dtype.items():
        if dtype not in ('numeric','integer'):
            continue
        if column not in df.columns:
            logger.error(f"Numerical Column: {column} not found")
            raise ValueError(f"Expected Numerical Column : {column}")

        original_values = df[column]

        standardized_values = pd.to_numeric(
            original_values,
            errors = "coerce"
        )

        invalid_mask = (
            original_values.notna()
            & standardized_values.isna()
        )

        invalid_count = invalid_mask.sum()

        if invalid_count > 0:
            logger.warning(
                f"Invalid numeric values in column {column} | "
                f" {invalid_count} records found"
            )
        df[column] = standardized_values

        logger.info(
            f"Numerical standarization complete for {column} | "
                f" data_type :{df[column].dtype}"
        )
    return df

def handle_out_of_range_values(
        df: pd.DataFrame,
        numerical_ranges: dict[str, tuple],
        optional_columns: set[str],
        dataset_type: str) -> pd.DataFrame:

    check_dataframe(df)
    df = df.copy()

    rows_to_remove = pd.Series(False, index=df.index)

    for column, (minimum, maximum) in numerical_ranges.items():

        if column not in df.columns:
            raise ValueError(f"Expected numerical column: {column}")

        invalid_mask = (
            df[column].notna()
            & ~df[column].between(minimum, maximum)
        )
        invalid_count = invalid_mask.sum()

        if invalid_count == 0:
            continue

        if column in optional_columns:
            df.loc[invalid_mask, column] = np.nan

            logger.warning(
                f"Out-of-range values in {column} | "
                f"Expected range: [{minimum}, {maximum}] | "
                f"Converted to missing: {invalid_count}"
            )

        elif dataset_type == "repairs":
            raise ValueError(
                f"Invalid mandatory repair values in {column} | "
                f"Expected range: [{minimum}, {maximum}] | "
                f"Affected records: {invalid_count}"
            )

        else:
            rows_to_remove |= invalid_mask

            logger.warning(
                f"Out-of-range mandatory values in {column} | "
                f"Expected range: [{minimum}, {maximum}] | "
                f"Affected records: {invalid_count}"
            )

    removed_count = rows_to_remove.sum()
    df = df.loc[~rows_to_remove].reset_index(drop=True)

    logger.info(
        f"Numerical cleaning completed | "
        f"Removed records: {removed_count} | "
        f"Remaining records: {len(df)}"
    )

    if removed_count > 0 and df.empty:
        raise ValueError("No valid records remain after numerical cleaning")

    return df


def fit_imputation_values (df: pd.DataFrame,
                           imputation_columns: tuple[str,...]
                           ) -> dict[str,float]:

    check_dataframe(df)
    imputation_values = {}

    for column in imputation_columns:
        if column not in df.columns:
            logger.error(
                f"Missing imputation column: {column}"
            )

            raise ValueError(
                f"Expected Imputation column: {column}"
            )

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Non-numerical imputation column: {column}"
            )

        median_value = df[column].median()

        if pd.isna(median_value) or median_value in (
            (float('-inf'), float('inf'))
            ):

            logger.error(f" Invalid median calcualated for column {column}")
            raise ValueError(f"Cannot caluculate valid median {column}")

        imputation_values[column] = float(median_value)

        logger.info(
            f" Imputation value calculated for {column} | "
            f" Median: {median_value}"
        )
     
    return imputation_values

def handle_missing_values(
        df: pd.DataFrame,
        imputation_values : dict[str,float]
        ) -> pd.DataFrame:

    check_dataframe(df)
    df = df.copy()

    for column, fill_value in imputation_values.items():
        if column not in df.columns:
            logger.error(f" Missing imputation column: {column}")
            raise ValueError(f"Expected imputation column: {column}")

        if pd.isna(fill_value) or fill_value in (float('-inf'),float('inf')):
            logger.error(f" Invalid fill value for {column}")
            raise ValueError(f" Invalid fill value detected for column: {column}")

        missing_count = df[column].isna().sum()
        df[column] = df[column].fillna(fill_value)

        logger.info(
            f"Missing value handling completed for {column} | "
            f"Replaced records: {missing_count} | "
            f"Imputation value: {fill_value}"
        )

    return df

def remove_pii(df: pd.DataFrame,
               pii_columns : tuple[str,...]) -> pd.DataFrame:

    check_dataframe(df)

    existing_columns = [
        column
        for column in pii_columns
        if column in df.columns
    ] 

    df = df.drop(columns = existing_columns)

    logger.info (
        f"PII removal completed | "
        f"Removed columns: {existing_columns} | "
        f"Remaining columns: {len(df.columns)}"
    )

    return df

def preprocess_dataset(df: pd.DataFrame,
                       dataset_type: str) -> pd.DataFrame:

    check_dataframe(df)

    if dataset_type not in PREPROCESSING_CONFIG:

        logger.error(
            f"Invalid dataset type: {dataset_type}"
        )

        raise ValueError(
            f"Invalid dataset type: {dataset_type}"
        )

    config = PREPROCESSING_CONFIG[dataset_type]

    original_count = len(df)

    logger.info(
        f"Starting preprocessing for {dataset_type}"
    )

    # Standardize column names
    df = standardize_columns(df)

    # Normalize vehicle IDs
    df = normalize_vehicle_ids(df)

    # Normalize categorical values
    if config["categorical_values"]:

        df = normalize_categorical_values(
            df,
            config["categorical_values"]
        )

    # Standardize date formats
    if config["date_columns"]:

        df = standardize_dates(
            df,
            config["date_columns"]
        )

    # Standardize numerical values
    df = standardize_numerical_values(
        df,
        config["data_types"]
    )

    # Remove exact duplicate records
    df = remove_exact_duplicates(df)

    # Handle out-of-range numerical values
    if config["numerical_ranges"]:

        df = handle_out_of_range_values(
            df,
            config["numerical_ranges"],
            OPTIONAL_MISSING_COLUMNS[dataset_type],
            dataset_type
        )

    # Remove personally identifiable information
    if config["pii_columns"]:

        df = remove_pii(
            df,
            config["pii_columns"]
        )

    logger.info(
        f"Preprocessing completed for {dataset_type} | "
        f"Original records: {original_count} | "
        f"Remaining records: {len(df)} | "
        f"Removed records: {original_count - len(df)}"
    )

    return df






if __name__ == "__main__":

    from src.data_ingestion.ingestion import load_history

    logging.basicConfig(level=logging.INFO)

    vehicles, telemetry_dict, repairs_dict = load_history()

    # Preprocess vehicles
    clean_vehicles = preprocess_dataset(
        vehicles,
        "vehicles"
    )

    # Preprocess telemetry
    clean_telemetry_dict = {}

    for month_id, df in telemetry_dict.items():

        logger.info(
            f"Preprocessing telemetry for {month_id}"
        )

        clean_telemetry_dict[month_id] = preprocess_dataset(
            df,
            "telemetry"
        )

    # Preprocess repairs
    clean_repairs_dict = {}

    for month_id, df in repairs_dict.items():

        logger.info(
            f"Preprocessing repairs for {month_id}"
        )

        clean_repairs_dict[month_id] = preprocess_dataset(
            df,
            "repairs"
        )

        from src.data_validation.checks import validate_dataset

    # Strict validation for vehicles
    validate_dataset(
        clean_vehicles,
        "vehicles",
        strict=True
    )

    # Strict validation for telemetry
    for month_id, df in clean_telemetry_dict.items():

        logger.info(
            f"Strict validation for telemetry {month_id}"
        )

        validate_dataset(
            df,
            "telemetry",
            ref_df=clean_vehicles,
            strict=True
        )

    # Strict validation for repairs
    for month_id, df in clean_repairs_dict.items():

        logger.info(
            f"Strict validation for repairs {month_id}"
        )

        validate_dataset(
            df,
            "repairs",
            ref_df=clean_vehicles,
            strict=True
        )

    logger.info(
        "All historical datasets passed strict validation"
    )