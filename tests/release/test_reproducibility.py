import random

import numpy as np
import pytest

from src.core.config import RANDOM_STATE, N_JOBS
from src.release.reproducibility import set_seed
from src.workflows.pipeline import build_model_pipeline


def test_python_random_reproducibility():

    set_seed(RANDOM_STATE)

    first = [random.random() for _ in range(10)]

    set_seed(RANDOM_STATE)

    second = [random.random() for _ in range(10)]

    assert first == second


def test_numpy_random_reproducibility():

    set_seed(RANDOM_STATE)

    first = np.random.rand(10)

    set_seed(RANDOM_STATE)

    second = np.random.rand(10)

    np.testing.assert_array_equal(first, second)


def test_different_seeds():

    set_seed(42)

    first = np.random.rand(10)

    set_seed(43)

    second = np.random.rand(10)

    assert not np.array_equal(first, second)


def test_default_seed():

    set_seed()

    first = np.random.rand(10)

    set_seed(RANDOM_STATE)

    second = np.random.rand(10)

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_invalid_seed(seed):

    with pytest.raises(ValueError):

        set_seed(seed)


@pytest.mark.parametrize("seed", ["42", 4.2, None, True])
def test_invalid_seed_type(seed):

    with pytest.raises(TypeError):

        set_seed(seed)


def test_model_random_state():

    model = build_model_pipeline()

    classifier = model.named_steps["classifier"]

    assert classifier.random_state == RANDOM_STATE


def test_preprocessor_parallel_configuration():

    model = build_model_pipeline()

    preprocessor = model.named_steps["preprocessor"]

    assert preprocessor.n_jobs == N_JOBS