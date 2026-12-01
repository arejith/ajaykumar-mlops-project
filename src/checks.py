import logging
import pandas as pd
import great_expectations as gx

logger = logging.getLogger(__name__)

VEHICLE_COLUMNS = {"vehicle_id",
                   "vehicle_type",
                   "make",
                   "model_year",
                   "depot",
                   "fuel_type"
                   }

TELEMETRY_COLUMNS ={"date",
                    "vehicle_id",
                    "driver_id",
                    "driver_name",
                    "odometer_km",
                    "km_today",
                    "engine_hours_today",
                    "idle_min",
                    "avg_speed_kmh",
                    "harsh_brake_count",
                    "harsh_accel_count",
                    "max_engine_temp_c",
                    "min_oil_pressure_kpa",
                    "min_battery_v",
                    "min_tire_pressure_kpa",
                    "fuel_l_per_100km",
                    "active_fault_codes",
                    "cargo_load_pct",
                    "ambient_temp_c",
                    "last_service_date",
                    "last_service_odometer_km"
                    }

REPAIR_COLUMNS ={"repair_id",
                 "vehicle_id",
                 "repair_date",
                 "repair_type",
                 "planned",
                 "cost_usd",
                 "downtime_days"
                 }

TELEMETRY_RANGES = {"odometer_km" : (0,float('inf')),
                    "km_today": (0 , float('inf')),
                    "engine_hours_today" : (0 , 24),
                    "idle_min" : (0, float('inf')),
                    "avg_speed_kmh" : (0, float('inf')),
                    "harsh_brake_count" : (0, float('-inf')),
                    "harsh_accel_count" : (0, float('-inf')),
                    "max_engine_temp_c": (0, float('-inf')),
                    "min_oil_pressure_kpa": (0, float('-inf')),
                    "min_battery_v": (0, float('-inf')),
                    "min_tire_pressure_kpa": (0, float('-inf')),
                    "fuel_l_per_100km" : (0, float('-inf')),
                    "active_fault_codes": (0, float('-inf')),
                    "cargo_load_pct": (0, float('-inf')),
                    "ambient_temp_c": (0, float('-inf')),
                    "last_service_date": (0, float('-inf')),
                    "last_service_odometer_km" : (0, float('-inf'))
                    }

REPAIR_RANGES = {
    "cost_usd": (0, float("inf")),
    "downtime_days": (0, float("inf"))
}

VEHICLE_CATEGORIES = {
    "vehicle_type": {
        "pickup",
        "box_truck",
        "van"
    },

    "make": {
        "Toyota",
        "Isuzu",
        "Ford",
        "Freightliner",
        "Mercedes",
        "Chevrolet",
        "Ram",
        "Hino"
    },

    "depot": {
        "East",
        "West",
        "South",
        "North"
    },

    "fuel_type": {
        "gasoline",
        "diesel",
        "hybrid"
    }
}

REPAIR_CATEGORIES = {
    "repair_type": {
        "scheduled_service",
        "electrical",
        "brakes",
        "tires",
        "suspension",
        "transmission",
        "cooling",
        "battery"
    },

    "planned": {"Y", "N"}
}

VEHICLE_KEYS = ("vehicle_id",)
TELEMETRY_KEYS = ("vehicle_id","date")
REPAIR_KEYS = ("repair_id",)

VEHICLE_DTYPES = {
    "vehicle_id": "string",
    "vehicle_type": "string",
    "make": "string",
    "model_year": "integer",
    "depot": "string",
    "fuel_type": "string"
}

TELEMETRY_DTYPES = {
    "date": "date",
    "vehicle_id": "string",
    "driver_id": "string",
    "driver_name": "string",
    "odometer_km": "numeric",
    "km_today": "numeric",
    "engine_hours_today": "numeric",
    "idle_min": "numeric",
    "avg_speed_kmh": "numeric",
    "harsh_brake_count": "integer",
    "harsh_accel_count": "integer",
    "max_engine_temp_c": "numeric",
    "min_oil_pressure_kpa": "numeric",
    "min_battery_v": "numeric",
    "min_tire_pressure_kpa": "numeric",
    "fuel_l_per_100km": "numeric",
    "active_fault_codes": "integer",
    "cargo_load_pct": "numeric",
    "ambient_temp_c": "numeric",
    "last_service_date": "date",
    "last_service_odometer_km": "numeric"
}

REPAIR_DTYPES = {
    "repair_id": "string",
    "vehicle_id": "string",
    "repair_date": "date",
    "repair_type": "string",
    "planned": "string",
    "cost_usd": "numeric",
    "downtime_days": "numeric"
}

VALIDATION_CONFIG = {

    "vehicles": {
        "columns": VEHICLE_COLUMNS,
        "numerical_ranges": {},
        "categorical_values": VEHICLE_CATEGORIES,
        "data_types": VEHICLE_DTYPES,
        "keys": VEHICLE_KEYS
    },

    "telemetry": {
        "columns": TELEMETRY_COLUMNS,
        "numerical_ranges": TELEMETRY_RANGES,
        "categorical_values": {},
        "data_types": TELEMETRY_DTYPES,
        "keys": TELEMETRY_KEYS
    },

    "repairs": {
        "columns": REPAIR_COLUMNS,
        "numerical_ranges": REPAIR_RANGES,
        "categorical_values": REPAIR_CATEGORIES,
        "data_types": REPAIR_DTYPES,
        "keys": REPAIR_KEYS
    }
}
PII_COLUMNS = {
    "driver_id",
    "driver_name"
}

CLEAN_TELEMETRY_COLUMNS = (
    TELEMETRY_COLUMNS - PII_COLUMNS
)

CLEAN_TELEMETRY_DTYPES = {
    column: dtype
    for column, dtype in TELEMETRY_DTYPES.items()
    if column not in PII_COLUMNS
}

OPTIONAL_MISSING_COLUMNS = {
    "vehicles": set(),

    "telemetry": {
        "max_engine_temp_c",
        "min_oil_pressure_kpa",
        "min_battery_v",
        "min_tire_pressure_kpa",
        "fuel_l_per_100km",
        "last_service_date"
    },

    "repairs": {
        "cost_usd"
    }
}

STRICT_VALIDATION_CONFIG = {

    **VALIDATION_CONFIG,

    "telemetry": {
        **VALIDATION_CONFIG["telemetry"],

        "columns": CLEAN_TELEMETRY_COLUMNS,

        "data_types": CLEAN_TELEMETRY_DTYPES
    }
}

def check_dataframe(df: pd.DataFrame):
    found = []

    if not isinstance(df, pd.DataFrame):
        logger.error("Invalid input: Expected a pandas DataFrame")
        raise TypeError("Expected a pandas DataFrame")

    if len(df.columns) == 0:
        logger.error ("There are not columns present in DataFrame")
        raise ValueError("Expected atleast 1 column There are no columns in DataFrame")

    logger.info("DataFrame verification complete")

def check_schema(df: pd.DataFrame,expected_columns:set[str]) -> list [str] :

    check_dataframe(df)

    found = []

    actual_columns = set(df.columns)

    missing_columns = expected_columns - actual_columns
    unexpected_columns = actual_columns - expected_columns

    if missing_columns:
        found.append(f"Missing required columns:{sorted(missing_columns)}")

    if unexpected_columns:
        found.append(f"Unexpected column found: {sorted(unexpected_columns)}")

    duplicated_columns = df.columns[df.columns.duplicated()].tolist()

    if duplicated_columns:
        found.append(f"Duplicated columns detected : {duplicated_columns}")

    if found:
        for problem in found:
            logger.warning(problem)
    else:
        logger.info("schema validation completed without any problems")
    return found

def check_missing_values(df:pd.DataFrame,
                         optional_columns: set[str] | None = None) -> list[str]:
    
    check_dataframe(df)

    found = []

    if optional_columns is None:
        optional_columns = set()

    missing_count = df.isna().sum()

    for column,count in missing_count.items():

        if count > 0:
            percentage = ((count / len(df))* 100)
            message = (
                f"Missing values in {column}"
                f" {count} records ({percentage:.2f}%)"
            )

            if column in optional_columns:
                logger.warning(
                    f"Allowed missing values | {message}"
                )

            else:
                found.append(message) 

    if found:
        for problem in found:
            logger.warning(problem)
    else:
        logger.info("Mandatory missing-value validation passed")
    
    return found

def check_numerical_ranges (df:pd.DataFrame,
                           expected_range : dict[str,tuple]) -> list[str] :

    check_dataframe (df)

    found = []

    for column,(min_value, max_value) in expected_range.items():

        if column not in df.columns:
            found.append(f"The Numerical column {column} not found in DataFrame")
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            found.append(f" non-numerical value found for column: {column}")
            continue

        values = df[column].dropna()

        invalid_count = (
            ~values.between(min_value,max_value)
            | values.isin([float('inf'),float('-inf')])
        ).sum()

        if invalid_count > 0:
            found.append (f" Out of range values in columns {column}"
                          f" {invalid_count} records"
                          f" Expected range : [{min_value},{max_value}]")

    if found:
        for problem in found:
            logger.warning(problem)

    else:
        logger.info("Numerical range validation completed successfully")

    return found

def check_categorical_values(df: pd.DataFrame,
                             categorical_values : dict[str,set]) -> list [str] :
    
    check_dataframe(df)

    found = []

    for column, allowed_values in categorical_values.items():

        if column not in df.columns:
            found.append(f"The categorical column {column} not found in Dataframe")
            continue

        values = df[column].dropna()

        invalid_mask = ~values.isin(allowed_values)
        invalid_count = invalid_mask.sum()

        if invalid_count > 0 :
            invalid_categories = values[invalid_mask].unique().tolist()
            found.append(f"Invalid categorical values in {column}"
                         f" {invalid_count} records"
                         f"{invalid_categories}")

    if found:
        for problem in found:
            logger.warning(problem)

    else:
        logger.info(" The categorical validation completed successfully")

    return found

def check_duplicates(df:pd.DataFrame,
                    key_columns : tuple[str,...]) -> list[str]:

    check_dataframe(df)

    found = []

    exact_duplicate_count = df.duplicated().sum()

    if exact_duplicate_count > 0:
        found.append(f"Exact duplicate records detected | "
            f"Affected records: {exact_duplicate_count}"
        )

    missing_keys = set(key_columns) - set(df.columns)

    if missing_keys:
        found.append(f" Missing identifying key : {sorted(missing_keys)}")

    else:
        unique_df = df.drop_duplicates()

        conflicting_count = unique_df.duplicated(
            subset=key_columns,
            keep= False
        ).sum()

        if conflicting_count > 0:
            found.append(
                f"Conflicting records found |"
                f" identified {conflicting_count} |"
                f" columns identifier : {key_columns}"
            )

    if found:
        for  problem in found:
            logger.warning(problem)
    else:
        logger.info("Successfully ran check duplicates completely")

    return found

def check_data_types(df: pd.DataFrame, 
                     expected_dtypes: dict[str,str]) -> list[str]:
    check_dataframe(df)

    found = []

    for column, expected_dtype in expected_dtypes.items():
        if column not in df.columns:
            found.append(f" Required column not found {column}")
            continue

        values = df[column].dropna()

        if expected_dtype == "string":
           valid = all(isinstance(value, str)
                    for value in df[column].dropna()
                    )

        
        elif expected_dtype == "numeric":
            
            valid = (
                pd.api.types.is_numeric_dtype(values)
                and not pd.api.types.is_bool_dtype(values)
            )

        elif expected_dtype == "integer":
            valid = (
                pd.api.types.is_integer_dtype(values)
                or (
                    pd.api.types.is_float_dtype(values)
                    and (values % 1 == 0).all()
                )
            )
        elif expected_dtype == "date" :
            valid = pd.to_datetime(
                values,
                format="mixed",
                errors="coerce"
            ).notna().all()
        else:
            logger.error(f"Unsupported data type {expected_dtype} for"
                         f" column {column}")
            raise ValueError(
                f"Unsupported expected data type: {expected_dtype}"
            )

        if not valid:
            found.append(
                f"Data type validation failed for column: {column}"
                f"Expected {expected_dtype} | "
                f"Actual dtype {df[column].dtype}"
            )

    if found:
        for problem in found:
            logger.warning(problem)
    else:
        logger.info("Data type check completed successfully")
    return found

def check_referential_integrity(
        df: pd.DataFrame,
        ref_df : pd.DataFrame,
        key_column : str = "vehicle_id"
    ) -> list[str]:

    check_dataframe(df)
    check_dataframe(ref_df)
    found = []

    if key_column not in df.columns:
        found.append(f"{key_column} missing in dataset")

    if key_column not in ref_df.columns:
        found.append(f"{key_column} missing in reference dataset")

    if not found:
        values = df[key_column].dropna()
        ref_values = set(ref_df[key_column].dropna())

        invalid_mask = ~values.isin(ref_values)
        invalid_count = invalid_mask.sum()

        if invalid_count > 0:
            invalid_keys = values[invalid_mask].unique().tolist()
            
            found.append(f"Referential integrity violation in '{key_column}' | "
                f"Affected records: {invalid_count} | "
                f"Unknown keys: {invalid_keys}"
            )

    if found:
        for problem in found:
            logger.warning(problem)
    else:
        logger.info ("Referential Integrity validation ran successfully")

    return found


def validate_dataset(df: pd.DataFrame,dataset_type: str,
    ref_df: pd.DataFrame | None = None,strict: bool = False) -> list[str]:

    check_dataframe(df)

    if dataset_type not in VALIDATION_CONFIG:

        logger.error(
            f"Invalid dataset type: {dataset_type}"
        )

        raise ValueError(
            f"Invalid dataset type: {dataset_type}"
        )

    if strict:
        config = STRICT_VALIDATION_CONFIG[dataset_type]
    else:
        config = VALIDATION_CONFIG[dataset_type]

    found = []

    logger.info(
        f"Starting validation for {dataset_type} | "
        f"Strict mode: {strict}"
    )

    # Schema validation
    found.extend(
        check_schema(df, config["columns"])
    )

    if found:

        logger.warning(
            f"Schema discrepancies detected in {dataset_type}"
        )

        if strict:
            raise ValueError(
                f"Schema validation failed: {found}"
            )

        return found

    # Missing-value validation
    if strict:

        found.extend(
            check_missing_values(
                df,
                OPTIONAL_MISSING_COLUMNS[dataset_type]
            )
        )

    else:

        found.extend(
            check_missing_values(df)
        )

    # Numerical range validation
    # Strict enforcement pending professor approval
    if config["numerical_ranges"] and not strict:

        found.extend(
            check_numerical_ranges(
                df,
                config["numerical_ranges"]
            )
        )

    # Categorical validation
    if config["categorical_values"]:

        found.extend(
            check_categorical_values(
                df,
                config["categorical_values"]
            )
        )

    # Duplicate and conflicting-record validation
    found.extend(
        check_duplicates(df, config["keys"])
    )

    # Data type validation
    found.extend(
        check_data_types(df, config["data_types"])
    )

    # Referential integrity validation
    if ref_df is not None:

        found.extend(
            check_referential_integrity(df, ref_df)
        )

    elif strict and dataset_type in ("telemetry", "repairs"):

        found.append(
            f"Reference vehicle dataset required for {dataset_type}"
        )

    # Final validation decision
    if found:

        logger.warning(
            f"Validation completed for {dataset_type} | "
            f"Issues detected: {len(found)}"
        )

        if strict:

            logger.error(
                f"Strict validation failed for {dataset_type}"
            )

            raise ValueError(
                f"Strict validation failed for {dataset_type}: "
                f"{found}"
            )

    else:

        logger.info(
            f"Validation passed for {dataset_type}"
        )

    return found


