"""Unit tests for the raw-data validation functions in src.data_validation.checks.

All inputs are synthetic; no historical or incoming CSV files are read.
Numerical limits in these tests are illustrative, not production thresholds.
"""
import pandas as pd
import pytest

from src.data_validation import checks


# 1. DataFrame verification

def test_check_dataframe_valid():
    checks.check_dataframe(pd.DataFrame({"vehicle_id": ["V001"]}))


def test_check_dataframe_rejects_non_dataframe():
    with pytest.raises(TypeError):
        checks.check_dataframe(["V001"])


def test_check_dataframe_rejects_no_columns():
    with pytest.raises(ValueError):
        checks.check_dataframe(pd.DataFrame())


def test_check_dataframe_allows_header_only():
    checks.check_dataframe(pd.DataFrame(columns=["repair_id", "vehicle_id"]))


# 2. Schema validation

def test_check_schema_valid():
    df = pd.DataFrame({"vehicle_id": ["V001"], "km_today": [10]})
    assert checks.check_schema(df, {"vehicle_id", "km_today"}) == []


def test_check_schema_missing_column():
    df = pd.DataFrame({"vehicle_id": ["V001"]})
    issues = checks.check_schema(df, {"vehicle_id", "km_today"})
    assert issues
    assert any("km_today" in issue for issue in issues)


def test_check_schema_unexpected_column():
    df = pd.DataFrame({"vehicle_id": ["V001"], "extra": [1]})
    issues = checks.check_schema(df, {"vehicle_id"})
    assert issues
    assert any("extra" in issue for issue in issues)


def test_check_schema_duplicate_columns():
    df = pd.DataFrame([["V001", "V002"]], columns=["vehicle_id", "vehicle_id"])
    issues = checks.check_schema(df, {"vehicle_id"})
    assert issues
    assert any("duplicat" in issue.lower() for issue in issues)


# 3. Missing-value validation

def test_check_missing_values_valid():
    df = pd.DataFrame({"km_today": [10, 20]})
    assert checks.check_missing_values(df) == []


def test_check_missing_values_detected():
    df = pd.DataFrame({"km_today": [10, None], "vehicle_id": ["V001", "V002"]})
    issues = checks.check_missing_values(df)
    assert len(issues) == 1
    assert "km_today" in issues[0]


# 4. Numerical ranges (synthetic thresholds only)

def test_check_numerical_ranges_valid_including_boundaries():
    df = pd.DataFrame({"reading": [0, 5, 10]})
    assert checks.check_numerical_ranges(df, {"reading": (0, 10)}) == []


@pytest.mark.parametrize("bad_value", [-1, 11, float("inf"), float("-inf")])
def test_check_numerical_ranges_invalid(bad_value):
    df = pd.DataFrame({"reading": [5, bad_value]})
    issues = checks.check_numerical_ranges(df, {"reading": (0, 10)})
    assert issues
    assert any("reading" in issue for issue in issues)


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf")])
def test_check_numerical_ranges_rejects_infinite_measurements(bad_value):
    df = pd.DataFrame({"reading": [5, bad_value]})
    assert checks.check_numerical_ranges(
        df, {"reading": (float("-inf"), float("inf"))}
    )


def test_check_numerical_ranges_ignores_missing_values():
    df = pd.DataFrame({"reading": [5, None]})
    assert checks.check_numerical_ranges(df, {"reading": (0, 10)}) == []


def test_check_numerical_ranges_non_numeric_column():
    df = pd.DataFrame({"reading": ["invalid"]})
    assert checks.check_numerical_ranges(df, {"reading": (0, 10)})


def test_check_numerical_ranges_missing_column():
    df = pd.DataFrame({"other": [5]})
    assert checks.check_numerical_ranges(df, {"reading": (0, 10)})


# 5. Categorical validation

def test_check_categorical_values_valid():
    df = pd.DataFrame({"repair_type": ["brakes", "cooling"]})
    assert checks.check_categorical_values(df, {"repair_type": {"brakes", "cooling"}}) == []


def test_check_categorical_values_invalid():
    df = pd.DataFrame({"repair_type": ["brakes", "COOLING"]})
    issues = checks.check_categorical_values(df, {"repair_type": {"brakes", "cooling"}})
    assert issues
    assert any("repair_type" in issue for issue in issues)


def test_check_categorical_values_ignores_missing_values():
    df = pd.DataFrame({"repair_type": ["brakes", None]})
    assert checks.check_categorical_values(df, {"repair_type": {"brakes"}}) == []


# 6. Duplicate validation

def test_check_duplicates_valid_composite_key():
    df = pd.DataFrame({"vehicle_id": ["V001", "V001"], "date": ["2025-01-01", "2025-01-02"]})
    assert checks.check_duplicates(df, ("vehicle_id", "date")) == []


def test_check_duplicates_exact_duplicate():
    df = pd.DataFrame({"vehicle_id": ["V001", "V001"], "km_today": [10, 10]})
    issues = checks.check_duplicates(df, ("vehicle_id",))
    assert len(issues) == 1
    assert "duplicat" in issues[0].lower()


def test_check_duplicates_conflicting_key():
    df = pd.DataFrame({"vehicle_id": ["V001", "V001"], "km_today": [10, 20]})
    issues = checks.check_duplicates(df, ("vehicle_id",))
    assert issues
    assert any("conflict" in issue.lower() for issue in issues)


def test_check_duplicates_missing_key():
    df = pd.DataFrame({"km_today": [10, 20]})
    assert checks.check_duplicates(df, ("vehicle_id",))


# 7. Data type validation

@pytest.mark.parametrize("values, expected_type", [
    ([10, 20], "numeric"),
    ([1.5, 2.5], "numeric"),
    ([1, 2], "integer"),
    ([1.0, 2.0, None], "integer"),
    (["V001", "V002"], "string"),
    (["2025-01-01", "01/02/2025"], "date"),
])
def test_check_data_types_valid(values, expected_type):
    df = pd.DataFrame({"value": values})
    assert checks.check_data_types(df, {"value": expected_type}) == []


@pytest.mark.parametrize("values, expected_type", [
    (["abc"], "numeric"),
    ([True, False], "numeric"),
    ([1.5], "integer"),
    ([123], "string"),
    (["not-a-date"], "date"),
])
def test_check_data_types_invalid(values, expected_type):
    df = pd.DataFrame({"value": values})
    issues = checks.check_data_types(df, {"value": expected_type})
    assert issues
    assert any("value" in issue for issue in issues)


def test_check_data_types_unsupported_configuration():
    df = pd.DataFrame({"value": [1]})
    with pytest.raises(ValueError):
        checks.check_data_types(df, {"value": "unsupported"})


def test_check_data_types_missing_column():
    df = pd.DataFrame({"other": [1]})
    assert checks.check_data_types(df, {"value": "integer"})


# 8. Referential integrity

def test_check_referential_integrity_valid():
    vehicles = pd.DataFrame({"vehicle_id": ["V001", "V002"]})
    telemetry = pd.DataFrame({"vehicle_id": ["V001", "V001", "V002"]})
    assert checks.check_referential_integrity(telemetry, vehicles) == []


def test_check_referential_integrity_unknown_and_inconsistent_ids():
    vehicles = pd.DataFrame({"vehicle_id": ["V001", "V002"]})
    telemetry = pd.DataFrame({"vehicle_id": ["V001", "v002", "V-001", "V999", "V999"]})
    issues = checks.check_referential_integrity(telemetry, vehicles)
    assert issues
    for key in ("v002", "V-001", "V999"):
        assert any(key in issue for issue in issues)
    assert any("4" in issue for issue in issues)


def test_check_referential_integrity_missing_values_checked_separately():
    vehicles = pd.DataFrame({"vehicle_id": ["V001"]})
    telemetry = pd.DataFrame({"vehicle_id": ["V001", None]})
    assert checks.check_referential_integrity(telemetry, vehicles) == []
    assert checks.check_missing_values(telemetry)


@pytest.mark.parametrize("missing_from", ["data", "reference"])
def test_check_referential_integrity_missing_key(missing_from):
    data = pd.DataFrame({"vehicle_id": ["V001"]})
    reference = data.copy()
    if missing_from == "data":
        data = data.rename(columns={"vehicle_id": "other"})
    else:
        reference = reference.rename(columns={"vehicle_id": "other"})
    assert checks.check_referential_integrity(data, reference)


# 9. Central validation coordinator

@pytest.fixture
def synthetic_config(monkeypatch):
    """Temporarily replace telemetry rules; production ranges remain unchanged."""
    monkeypatch.setitem(checks.VALIDATION_CONFIG, "telemetry", {
        "columns": {"vehicle_id", "date", "reading"},
        "numerical_ranges": {"reading": (0, 10)},
        "categorical_values": {},
        "data_types": {"vehicle_id": "string", "date": "date", "reading": "numeric"},
        "keys": ("vehicle_id", "date"),
    })
    return pd.DataFrame({"vehicle_id": ["V001"], "date": ["2025-01-01"], "reading": [5]})


def test_validate_dataset_valid(synthetic_config):
    ref_df = pd.DataFrame({"vehicle_id": ["V001"]})
    assert checks.validate_dataset(synthetic_config, "telemetry", ref_df=ref_df) == []


def test_validate_dataset_collects_multiple_issues(synthetic_config):
    df = synthetic_config.copy()
    df.loc[0, "vehicle_id"] = "V999"
    df.loc[0, "reading"] = -1
    ref_df = pd.DataFrame({"vehicle_id": ["V001"]})
    issues = checks.validate_dataset(df, "telemetry", ref_df=ref_df)
    assert isinstance(issues, list)
    assert all(isinstance(issue, str) for issue in issues)
    assert any("reading" in issue for issue in issues)
    assert any("V999" in issue for issue in issues)


def test_validate_dataset_skips_later_checks_on_schema_error(synthetic_config, monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Missing-value check should not run after a schema error")

    monkeypatch.setattr(checks, "check_missing_values", unexpected_call)
    df = synthetic_config.drop(columns=["reading"])
    issues = checks.validate_dataset(df, "telemetry")
    assert issues
    assert any("reading" in issue for issue in issues)


def test_validate_dataset_unsupported_type(synthetic_config):
    with pytest.raises(ValueError):
        checks.validate_dataset(synthetic_config, "unknown_dataset")


def test_validate_dataset_does_not_modify_input(synthetic_config):
    df = synthetic_config.copy()
    original = df.copy(deep=True)
    ref_df = pd.DataFrame({"vehicle_id": ["V001"]})
    checks.validate_dataset(df, "telemetry", ref_df=ref_df)
    pd.testing.assert_frame_equal(df, original)
