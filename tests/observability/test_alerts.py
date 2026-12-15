import pytest

from src.observability.alerts import alert


@pytest.mark.parametrize(
    "history, expected",
    [
        ([], "ok"),

        ([0.31], "ok"),

        ([0.03, 0.04], "ok"),

        ([0.04, 0.31], "ok"),

        ([0.12, 0.15], "WARN: investigate"),

        ([0.28, 0.31], "ACT: retrain candidate"),

        ([0.31, 0.04], "ok"),

        ([0.15, 0.31], "WARN: investigate"),

        ([0.10, 0.10], "WARN: investigate"),

        ([0.25, 0.25], "ACT: retrain candidate"),

        ([0.09, 0.09], "ok"),

        ([0.30, 0.30, 0.01], "ok")
    ]
)
def test_alert_decisions(history, expected):

    assert alert(
        history,
        warn=0.10,
        act=0.25,
        windows=2
    ) == expected


@pytest.mark.parametrize(
    "warn, act",
    [
        (-0.1, 0.25),
        (0.25, 0.10),
        (0.25, 0.25)
    ]
)
def test_invalid_thresholds(warn, act):

    with pytest.raises(ValueError):
        alert([], warn=warn, act=act)


def test_invalid_window_count():

    with pytest.raises(ValueError):
        alert([], windows=0)


@pytest.mark.parametrize(
    "history",
    [
        [-0.1],
        [float("nan")],
        [float("inf")]
    ]
)
def test_invalid_psi_values(history):

    with pytest.raises(ValueError):
        alert(history)


def test_custom_window_count():

    history = [0.30, 0.31]

    assert alert(
        history,
        warn=0.10,
        act=0.25,
        windows=3
    ) == "ok"


def test_single_window_policy():

    assert alert(
        [0.30],
        warn=0.10,
        act=0.25,
        windows=1
    ) == "ACT: retrain candidate"