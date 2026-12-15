
import numpy as np
import pytest

from src.evaluation.compare import paired_diff


def test_identical_predictions():

    y = [0, 1, 0, 1]

    champion_p = [0.2, 0.8, 0.3, 0.7]
    challenger_p = champion_p

    vehicle_ids = ["A", "A", "B", "B"]

    mean, lower, upper = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    assert mean == pytest.approx(0)
    assert lower == pytest.approx(0)
    assert upper == pytest.approx(0)


def test_challenger_better():

    y = [0, 1, 0, 1]

    champion_p = [0.4, 0.6, 0.4, 0.6]
    challenger_p = [0.1, 0.9, 0.1, 0.9]

    vehicle_ids = ["A", "A", "B", "B"]

    mean, lower, upper = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    assert mean < 0
    assert upper < 0


def test_challenger_worse():

    y = [0, 1, 0, 1]

    champion_p = [0.1, 0.9, 0.1, 0.9]
    challenger_p = [0.4, 0.6, 0.4, 0.6]

    vehicle_ids = ["A", "A", "B", "B"]

    mean, lower, upper = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    assert mean > 0
    assert lower > 0


def test_mean_difference():

    y = np.array([0, 1, 0, 1])

    champion_p = np.array([0.3, 0.6, 0.4, 0.7])
    challenger_p = np.array([0.2, 0.8, 0.3, 0.9])

    vehicle_ids = ["A", "A", "B", "B"]

    expected = (
        np.mean((challenger_p - y) ** 2)
        - np.mean((champion_p - y) ** 2)
    )

    mean, _, _ = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    assert mean == pytest.approx(expected)


def test_confidence_interval_order():

    y = [0, 1, 0, 1]

    champion_p = [0.3, 0.6, 0.4, 0.7]
    challenger_p = [0.2, 0.8, 0.3, 0.9]

    vehicle_ids = ["A", "A", "B", "B"]

    mean, lower, upper = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    assert lower <= mean <= upper


def test_clustered_confidence_interval():

    y = [0, 0, 0, 0]

    champion_p = [0, 0, 0, 0]
    challenger_p = [0, 0, 1, 1]

    vehicle_ids = ["A", "A", "B", "B"]

    mean, lower, upper = paired_diff(
        champion_p,
        challenger_p,
        y,
        vehicle_ids
    )

    assert mean == pytest.approx(0.5)
    assert lower == pytest.approx(-0.48)
    assert upper == pytest.approx(1.48)


def test_single_vehicle():

    y = [0, 1]

    champion_p = [0.3, 0.6]
    challenger_p = [0.2, 0.8]

    vehicle_ids = ["A", "A"]

    with pytest.raises(
        ValueError,
        match="At least two vehicles are required"
    ):
        paired_diff(
            champion_p,
            challenger_p,
            y,
            vehicle_ids
        )
