"""Synthetic unit and integration tests for src.data_preparation.preprocessing.
No CSV files or production numerical limits are used.
"""
import pandas as pd
import pytest
from src.data_preparation import preprocessing as prep
from src.data_validation import checks


# 1. Column names

def test_standardize_columns():
    df = pd.DataFrame({' Vehicle-ID ': ['V001'], 'KM Today': [100], 'Engine--Hours Today': [5]})
    original = df.copy(deep=True)
    result = prep.standardize_columns(df)
    assert list(result.columns) == ['vehicle_id', 'km_today', 'engine_hours_today']
    assert result.iloc[0].tolist() == ['V001', 100, 5]
    pd.testing.assert_frame_equal(df, original)


def test_standardize_columns_already_clean():
    df = pd.DataFrame({'vehicle_id': ['V001']})
    pd.testing.assert_frame_equal(prep.standardize_columns(df), df)


def test_standardize_columns_collision():
    df = pd.DataFrame([['V001', 'V002']], columns=['Vehicle-ID', 'vehicle_id'])
    with pytest.raises(ValueError):
        prep.standardize_columns(df)


# 2. Vehicle IDs

def test_normalize_vehicle_ids():
    df = pd.DataFrame({'vehicle_id': ['v120', 'V-037', ' V001 ', 'V002', None]})
    original = df.copy(deep=True)
    result = prep.normalize_vehicle_ids(df)
    assert result['vehicle_id'].iloc[:4].tolist() == ['V120', 'V037', 'V001', 'V002']
    assert pd.isna(result['vehicle_id'].iloc[4])
    pd.testing.assert_frame_equal(df, original)


def test_normalize_vehicle_ids_missing_column():
    with pytest.raises(ValueError):
        prep.normalize_vehicle_ids(pd.DataFrame({'other': [1]}))


def test_normalize_vehicle_ids_idempotent():
    df = prep.normalize_vehicle_ids(pd.DataFrame({'vehicle_id': ['v-001', None]}))
    pd.testing.assert_frame_equal(prep.normalize_vehicle_ids(df), df)


# 3. Categories

def test_normalize_categories():
    df = pd.DataFrame({'repair_type': ['COOLING', ' BRAKES ', 'battery', 'UNKNOWN', None],
                       'planned': ['y', 'n', 'Y', 'N', 'Y']})
    original = df.copy(deep=True)
    result = prep.normalize_categorical_values(df, checks.REPAIR_CATEGORIES)
    assert result['repair_type'].iloc[:4].tolist() == ['cooling', 'brakes', 'battery', 'UNKNOWN']
    assert pd.isna(result['repair_type'].iloc[4])
    assert result['planned'].tolist() == ['Y', 'N', 'Y', 'N', 'Y']
    assert len(result) == len(df)
    pd.testing.assert_frame_equal(df, original)


def test_normalize_categories_canonical_case():
    df = pd.DataFrame({'make': [' TOYOTA ', 'ford'], 'depot': ['north', 'WEST']})
    result = prep.normalize_categorical_values(df, {'make': {'Toyota', 'Ford'}, 'depot': {'North', 'West'}})
    assert result['make'].tolist() == ['Toyota', 'Ford']
    assert result['depot'].tolist() == ['North', 'West']


def test_normalize_categories_missing_column():
    with pytest.raises(ValueError):
        prep.normalize_categorical_values(pd.DataFrame({'other': [1]}), {'planned': {'Y', 'N'}})


# 4. Dates

def test_standardize_dates_mixed_formats():
    df = pd.DataFrame({'date': ['2025-01-15', '01/15/2025', '2025/01/15', 'January 15, 2025']})
    original = df.copy(deep=True)
    result = prep.standardize_dates(df, ('date',))
    assert pd.api.types.is_datetime64_any_dtype(result['date'])
    assert (result['date'] == pd.Timestamp('2025-01-15')).all()
    pd.testing.assert_frame_equal(df, original)


def test_standardize_dates_invalid_and_missing():
    df = pd.DataFrame({'date': ['2025-01-15', 'invalid_date', None]})
    result = prep.standardize_dates(df, ('date',))
    assert result['date'].isna().tolist() == [False, True, True]


def test_standardize_dates_multiple_columns():
    df = pd.DataFrame({'date': ['2025-01-15'], 'last_service_date': ['2025-01-01']})
    result = prep.standardize_dates(df, ('date', 'last_service_date'))
    assert (result['date'] - result['last_service_date']).dt.days.iloc[0] == 14


def test_standardize_dates_missing_column():
    with pytest.raises(ValueError):
        prep.standardize_dates(pd.DataFrame({'other': [1]}), ('date',))


# 5. Exact duplicates

def test_remove_exact_duplicates_preserves_conflicts():
    df = pd.DataFrame({'vehicle_id': ['V001', 'V002', 'V001', 'V001'],
                       'date': ['2025-01-01'] * 4, 'km_today': [100, 200, 100, 150]})
    original = df.copy(deep=True)
    result = prep.remove_exact_duplicates(df)
    assert result['km_today'].tolist() == [100, 200, 150]
    assert result.index.tolist() == [0, 1, 2]
    assert not result.duplicated().any()
    assert result.duplicated(subset=['vehicle_id', 'date'], keep=False).sum() == 2
    pd.testing.assert_frame_equal(df, original)


def test_remove_exact_duplicates_no_duplicates():
    df = pd.DataFrame({'value': [1, 2]})
    pd.testing.assert_frame_equal(prep.remove_exact_duplicates(df), df)


def test_remove_exact_duplicates_empty():
    df = pd.DataFrame({'value': pd.Series(dtype='float64')})
    pd.testing.assert_frame_equal(prep.remove_exact_duplicates(df), df)


# 6. Numerical conversion (not range enforcement)

def test_standardize_numerical_values():
    df = pd.DataFrame({'vehicle_id': ['V001', 'V002', 'V003', 'V004', 'V005'],
                       'km_today': [100, '200', 'unknown', -300, None],
                       'harsh_brake_count': ['1', 2, 'invalid', 4, 5]})
    original = df.copy(deep=True)
    result = prep.standardize_numerical_values(df, {'vehicle_id': 'string', 'km_today': 'numeric', 'harsh_brake_count': 'integer'})
    pd.testing.assert_series_equal(result['vehicle_id'], df['vehicle_id'])
    assert pd.api.types.is_numeric_dtype(result['km_today'])
    assert result['km_today'].iloc[[0, 1, 3]].tolist() == [100, 200, -300]
    assert result['km_today'].isna().tolist() == [False, False, True, False, True]
    assert pd.isna(result['harsh_brake_count'].iloc[2])
    pd.testing.assert_frame_equal(df, original)


def test_standardize_numerical_preserves_fraction_for_validation():
    df = pd.DataFrame({'count': ['1.5']})
    result = prep.standardize_numerical_values(df, {'count': 'integer'})
    assert result['count'].iloc[0] == 1.5
    assert checks.check_data_types(result, {'count': 'integer'})


def test_standardize_numerical_missing_column():
    with pytest.raises(ValueError):
        prep.standardize_numerical_values(pd.DataFrame({'other': [1]}), {'reading': 'numeric'})


def test_standardize_numerical_skips_non_numeric():
    df = pd.DataFrame({'date': ['2025-01-01'], 'vehicle_id': ['V001']})
    pd.testing.assert_frame_equal(prep.standardize_numerical_values(df, {'date': 'date', 'vehicle_id': 'string'}), df)


# 7. Fit imputation values

def test_fit_imputation_values():
    df = pd.DataFrame({'temp': [80, 90, None, 100], 'battery': [12.0, 12.4, None, 12.8]})
    original = df.copy(deep=True)
    result = prep.fit_imputation_values(df, ('temp', 'battery'))
    assert result == pytest.approx({'temp': 90.0, 'battery': 12.4})
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize('values', [[float('nan'), float('nan')], [float('inf'), float('inf')], [float('-inf'), float('-inf')], ['unknown', 'bad']])
def test_fit_imputation_invalid_values(values):
    with pytest.raises(ValueError):
        prep.fit_imputation_values(pd.DataFrame({'reading': values}), ('reading',))


def test_fit_imputation_missing_column():
    with pytest.raises(ValueError):
        prep.fit_imputation_values(pd.DataFrame({'other': [1]}), ('reading',))


# 8. Apply imputation

def test_handle_missing_values_uses_training_medians():
    train = pd.DataFrame({'temp': [80, 90, None, 100]})
    test = pd.DataFrame({'temp': [110, None, 120], 'optional': [None, None, None]})
    original = test.copy(deep=True)
    medians = prep.fit_imputation_values(train, ('temp',))
    assert prep.handle_missing_values(train, medians)['temp'].tolist() == [80, 90, 90, 100]
    result = prep.handle_missing_values(test, medians)
    assert result['temp'].tolist() == [110, 90, 120]
    assert result['optional'].isna().all()
    pd.testing.assert_frame_equal(test, original)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_handle_missing_values_invalid_fill(value):
    with pytest.raises(ValueError):
        prep.handle_missing_values(pd.DataFrame({'reading': [None]}), {'reading': value})


def test_handle_missing_values_missing_column():
    with pytest.raises(ValueError):
        prep.handle_missing_values(pd.DataFrame({'other': [1]}), {'reading': 10.0})


def test_handle_missing_values_no_missing():
    df = pd.DataFrame({'reading': [1.0, 2.0]})
    pd.testing.assert_frame_equal(prep.handle_missing_values(df, {'reading': 5.0}), df)


# 9. Privacy

def test_remove_pii():
    df = pd.DataFrame({'vehicle_id': ['V001'], 'driver_id': ['D001'], 'driver_name': ['Synthetic'], 'km_today': [100]})
    original = df.copy(deep=True)
    result = prep.remove_pii(df, ('driver_id', 'driver_name'))
    assert list(result.columns) == ['vehicle_id', 'km_today']
    assert len(result) == len(df)
    pd.testing.assert_frame_equal(df, original)


def test_remove_pii_already_removed():
    df = pd.DataFrame({'vehicle_id': ['V001']})
    pd.testing.assert_frame_equal(prep.remove_pii(df, ('driver_id', 'driver_name')), df)


def test_remove_pii_partially_present():
    df = pd.DataFrame({'vehicle_id': ['V001'], 'driver_name': ['Synthetic']})
    assert list(prep.remove_pii(df, ('driver_id', 'driver_name')).columns) == ['vehicle_id']


# 10. Full preprocessing integration, using actual schema configurations
@pytest.fixture
def vehicles():
    return pd.DataFrame({'vehicle_id': [' v-001 '], 'vehicle_type': ['Pickup'], 'make': ['toyota'], 'model_year': ['2020'], 'depot': ['east'], 'fuel_type': ['DIESEL']})


@pytest.fixture
def telemetry():
    row = {'date': '01/15/2025', 'vehicle_id': 'v-001', 'driver_id': 'D001', 'driver_name': 'Synthetic',
           'odometer_km': '1000', 'km_today': '100', 'engine_hours_today': 5, 'idle_min': 20,
           'avg_speed_kmh': 40, 'harsh_brake_count': '1', 'harsh_accel_count': 2,
           'max_engine_temp_c': None, 'min_oil_pressure_kpa': 200, 'min_battery_v': 12.5,
           'min_tire_pressure_kpa': 220, 'fuel_l_per_100km': 8, 'active_fault_codes': 0,
           'cargo_load_pct': 50, 'ambient_temp_c': -5, 'last_service_date': '2025-01-01',
           'last_service_odometer_km': 900}
    other = {**row, 'vehicle_id': 'V001', 'date': '2025-01-15'}
    return pd.DataFrame([row, other]).rename(columns={'vehicle_id': ' Vehicle-ID '})


@pytest.fixture
def repairs():
    return pd.DataFrame({'repair_id': ['R001'], 'vehicle_id': ['v001'], 'repair_date': ['01/20/2025'],
                         'repair_type': ['COOLING'], 'planned': ['n'], 'cost_usd': [float('nan')], 'downtime_days': ['2']})


def test_preprocess_vehicles(vehicles):
    original = vehicles.copy(deep=True)
    result = prep.preprocess_dataset(vehicles, 'vehicles')
    assert result['vehicle_id'].iloc[0] == 'V001'
    assert result['make'].iloc[0] == 'Toyota'
    assert result['model_year'].iloc[0] == 2020
    assert checks.validate_dataset(result, 'vehicles', strict=True) == []
    pd.testing.assert_frame_equal(vehicles, original)


def test_preprocess_telemetry(telemetry, vehicles):
    original = telemetry.copy(deep=True)
    result = prep.preprocess_dataset(telemetry, 'telemetry')
    ref_df = prep.preprocess_dataset(vehicles, 'vehicles')
    assert len(result) == 1
    assert set(result.columns) == checks.TELEMETRY_COLUMNS - {'driver_id', 'driver_name'}
    assert result['vehicle_id'].iloc[0] == 'V001'
    assert result['km_today'].iloc[0] == 100
    assert result['date'].iloc[0] == pd.Timestamp('2025-01-15')
    assert pd.isna(result['max_engine_temp_c'].iloc[0])  # imputation deferred
    assert checks.validate_dataset(result, 'telemetry', ref_df=ref_df, strict=True) == []
    pd.testing.assert_frame_equal(telemetry, original)


def test_preprocess_repairs(repairs, vehicles):
    original = repairs.copy(deep=True)
    result = prep.preprocess_dataset(repairs, 'repairs')
    ref_df = prep.preprocess_dataset(vehicles, 'vehicles')
    assert result['repair_type'].iloc[0] == 'cooling'
    assert result['planned'].iloc[0] == 'N'
    assert result['repair_date'].iloc[0] == pd.Timestamp('2025-01-20')
    assert pd.isna(result['cost_usd'].iloc[0])
    assert checks.validate_dataset(result, 'repairs', ref_df=ref_df, strict=True) == []
    pd.testing.assert_frame_equal(repairs, original)


def test_preprocess_conflict_rejected_by_gate(telemetry, vehicles):
    telemetry.loc[1, 'km_today'] = '150'
    result = prep.preprocess_dataset(telemetry, 'telemetry')
    assert len(result) == 2
    ref_df = prep.preprocess_dataset(vehicles, 'vehicles')
    with pytest.raises(ValueError, match='(?i)conflict'):
        checks.validate_dataset(result, 'telemetry', ref_df=ref_df, strict=True)


def test_preprocess_invalid_critical_date_rejected(telemetry, vehicles):
    telemetry['date'] = 'invalid_date'
    result = prep.preprocess_dataset(telemetry, 'telemetry')
    ref_df = prep.preprocess_dataset(vehicles, 'vehicles')
    with pytest.raises(ValueError, match='date'):
        checks.validate_dataset(result, 'telemetry', ref_df=ref_df, strict=True)


def test_preprocess_unknown_dataset():
    with pytest.raises(ValueError):
        prep.preprocess_dataset(pd.DataFrame({'vehicle_id': ['V001']}), 'unknown')


@pytest.mark.parametrize('function,args', [
    (prep.standardize_columns, ()), (prep.normalize_vehicle_ids, ()),
    (prep.normalize_categorical_values, ({},)), (prep.standardize_dates, ((),)),
    (prep.standardize_numerical_values, ({},)), (prep.remove_exact_duplicates, ()),
    (prep.fit_imputation_values, ((),)), (prep.handle_missing_values, ({},)),
    (prep.remove_pii, ((),)), (prep.preprocess_dataset, ('vehicles',)),
])
def test_preprocessing_rejects_non_dataframe(function, args):
    with pytest.raises(TypeError):
        function(None, *args)

from src.data_preparation.preprocessing import handle_out_of_range_values


def test_out_of_range_optional_value():

    df = pd.DataFrame({
        "max_engine_temp_c": [95, -999, 200]
    })

    result = handle_out_of_range_values(
        df,
        {"max_engine_temp_c": (-60, 300)},
        {"max_engine_temp_c"},
        "telemetry"
    )

    assert len(result) == 3
    assert pd.isna(result.loc[1, "max_engine_temp_c"])
    assert result.loc[0, "max_engine_temp_c"] == 95
    assert result.loc[2, "max_engine_temp_c"] == 200


def test_out_of_range_mandatory_value():

    df = pd.DataFrame({
        "km_today": [100, -50, 5000, 200]
    })

    result = handle_out_of_range_values(
        df,
        {"km_today": (0, 3000)},
        set(),
        "telemetry"
    )

    assert len(result) == 2
    assert result["km_today"].tolist() == [100, 200]


def test_numerical_boundary_values():

    df = pd.DataFrame({
        "harsh_brake_count": [0, 200, 201, -1]
    })

    result = handle_out_of_range_values(
        df,
        {"harsh_brake_count": (0, 200)},
        set(),
        "telemetry"
    )

    assert result["harsh_brake_count"].tolist() == [0, 200]


def test_negative_ambient_temperature_allowed():

    df = pd.DataFrame({
        "ambient_temp_c": [-40, -20, 0, 40]
    })

    result = handle_out_of_range_values(
        df,
        {"ambient_temp_c": (-100, 70)},
        set(),
        "telemetry"
    )

    pd.testing.assert_frame_equal(df, result)


def test_multiple_invalid_values_same_row():

    df = pd.DataFrame({
        "km_today": [-50, 100],
        "engine_hours_today": [30, 8]
    })

    result = handle_out_of_range_values(
        df,
        {
            "km_today": (0, 3000),
            "engine_hours_today": (0, 24)
        },
        set(),
        "telemetry"
    )

    assert len(result) == 1
    assert result.loc[0, "km_today"] == 100


def test_all_records_invalid():

    df = pd.DataFrame({
        "km_today": [-50, 5000]
    })

    with pytest.raises(ValueError):

        handle_out_of_range_values(
            df,
            {"km_today": (0, 3000)},
            set(),
            "telemetry"
        )


def test_invalid_mandatory_repair_value():

    df = pd.DataFrame({
        "downtime_days": [2, -5]
    })

    with pytest.raises(ValueError):

        handle_out_of_range_values(
            df,
            {"downtime_days": (0, 365)},
            set(),
            "repairs"
        )


def test_original_dataframe_unchanged():

    df = pd.DataFrame({
        "max_engine_temp_c": [95, -999]
    })

    original = df.copy(deep=True)

    handle_out_of_range_values(
        df,
        {"max_engine_temp_c": (-60, 300)},
        {"max_engine_temp_c"},
        "telemetry"
    )

    pd.testing.assert_frame_equal(df, original)


def test_infinite_values_removed():

    df = pd.DataFrame({
        "km_today": [100, float("inf"), float("-inf")]
    })

    result = handle_out_of_range_values(
        df,
        {"km_today": (0, 3000)},
        set(),
        "telemetry"
    )

    assert result["km_today"].tolist() == [100]
def test_numerical_cleaning_empty_repairs_allowed():

    df = pd.DataFrame({
        "cost_usd": pd.Series(dtype="float64"),
        "downtime_days": pd.Series(dtype="int64")
    })

    result = handle_out_of_range_values(
        df,
        {
            "cost_usd": (0, 100_000),
            "downtime_days": (0, 365)
        },
        {"cost_usd"},
        "repairs"
    )

    assert result.empty

    pd.testing.assert_frame_equal(df, result)