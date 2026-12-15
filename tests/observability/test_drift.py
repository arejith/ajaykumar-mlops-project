import numpy as np
import pandas as pd
import pytest

from src.observability.drift import psi, drift_report


def test_psi_identical_distributions():

    ref = np.arange(100)
    cur = ref.copy()

    assert psi(ref, cur) == pytest.approx(0.0)


def test_psi_shifted_distribution():

    ref = np.arange(100)
    cur = ref + 100

    assert psi(ref, cur) > 0.25


def test_psi_missing_values():

    ref = [1, 2, 3, 4, np.nan]
    cur = [1, 2, 3, 4]

    assert psi(ref, cur) == pytest.approx(0.0)


def test_psi_empty_reference():

    with pytest.raises(ValueError):
        psi([], [1, 2, 3])


def test_psi_empty_current():

    with pytest.raises(ValueError):
        psi([1, 2, 3], [])


def test_psi_invalid_bins():

    with pytest.raises(ValueError):
        psi([1, 2, 3], [1, 2, 3], bins=1)


def test_psi_constant_distribution():

    ref = np.ones(100)
    cur = np.ones(100)

    assert psi(ref, cur) == pytest.approx(0.0)


def test_psi_constant_shifted_distribution():

    ref = np.ones(100)
    cur = np.ones(100) * 2

    assert psi(ref, cur) > 0.25


def test_psi_infinite_values():

    with pytest.raises(ValueError):
        psi([1, 2, np.inf], [1, 2, 3])


def test_psi_all_missing():

    with pytest.raises(ValueError):
        psi([np.nan, np.nan], [1, 2, 3])


def test_drift_report_identical_data():

    ref = pd.DataFrame({
        "temperature": [80, 85, 90, 95],
        "fuel_type": ["diesel", "gasoline"] * 2
    })

    report = drift_report(
        ref,
        ref.copy(),
        numeric=["temperature"],
        categorical=["fuel_type"]
    )

    assert len(report) == 2

    numeric_row = report.loc[
        report["feature"] == "temperature"
    ].iloc[0]

    assert numeric_row["psi"] == pytest.approx(0.0)
    assert numeric_row["ks_stat"] == pytest.approx(0.0)


def test_drift_report_missing_column():

    ref = pd.DataFrame({
        "temperature": [80, 85, 90]
    })

    cur = pd.DataFrame({
        "speed": [40, 50, 60]
    })

    with pytest.raises(ValueError):

        drift_report(
            ref,
            cur,
            numeric=["temperature"],
            categorical=[]
        )


def test_drift_report_missing_rate():

    ref = pd.DataFrame({
        "temperature": [80, 85, 90, 95]
    })

    cur = pd.DataFrame({
        "temperature": [80, 85, np.nan, np.nan]
    })

    report = drift_report(
        ref,
        cur,
        numeric=["temperature"],
        categorical=[]
    )

    assert report.iloc[0]["missing_rate_change"] == (
        pytest.approx(0.5)
    )


def test_drift_report_categorical_shift():

    ref = pd.DataFrame({
        "fuel_type": ["diesel"] * 100
    })

    cur = pd.DataFrame({
        "fuel_type": ["gasoline"] * 100
    })

    report = drift_report(
        ref,
        cur,
        numeric=[],
        categorical=["fuel_type"]
    )

    assert report.iloc[0]["p_value"] < 0.05