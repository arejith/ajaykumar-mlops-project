import pytest

from src.promotion import should_promote


@pytest.mark.parametrize(
    "champion_auc, challenger_auc, expected",
    [
        (0.70, 0.72, True),
        (0.70, 0.71, True),
        (0.70, 0.705, False),
        (0.70, 0.70, False),
        (0.70, 0.65, False),
        (0.80, 0.81, True),
        (0.80, 0.8099, False),
        (0.99, 1.00, True)
    ]
)
def test_should_promote(
    champion_auc,
    challenger_auc,
    expected
):

    assert should_promote(
        champion_auc,
        challenger_auc
    ) == expected


def test_custom_min_gain():

    assert should_promote(
        0.70, 0.75, min_gain=0.03
    )


def test_custom_min_gain_not_satisfied():

    assert not should_promote(
        0.70, 0.72, min_gain=0.03
    )