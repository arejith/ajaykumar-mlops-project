import numpy as np
import random
import logging

from src.core.config import RANDOM_STATE

logger = logging.getLogger(__name__)
def set_seed(seed: int = RANDOM_STATE) -> None:
    if not isinstance(seed,int) or isinstance (seed,bool):
        logger.error(f"The seed: {seed} is not an integer")
        raise TypeError(f"Expected seed to be an integer but recieved :{seed}")

    if not 0 <= seed < 2**32:
        logger.error(f"seed outside valid range : {seed}")
        raise ValueError(f"Random seed {seed } is outside the valid range")

    random.seed(seed)
    np.random.seed(seed)

    logger.info(f"Random seeds initialized | seed = {seed} ")

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    print("\n========== Reproducibility Test ==========")

    set_seed()

    first_python = [
        random.random()
        for _ in range(5)
    ]

    first_numpy = np.random.rand(5)

    set_seed()

    second_python = [
        random.random()
        for _ in range(5)
    ]

    second_numpy = np.random.rand(5)

    print("\nPython random values:")

    print("First run:", first_python)
    print("Second run:", second_python)

    print("\nNumPy random values:")

    print("First run:", first_numpy)
    print("Second run:", second_numpy)

    assert first_python == second_python

    np.testing.assert_array_equal(
        first_numpy,
        second_numpy
    )

    print("\nAll reproducibility checks passed.")    