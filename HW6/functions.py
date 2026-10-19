import numpy as np
from numpy import ndarray
from collections.abc import Callable
from typing import Any

def exponential(n:int) -> ndarray:
    """Returns non-negative random numbers generated according to the exponential probability density function.
        Args:
            n (int): The desired number of random numbers.
        Returns:
            ndarray: A numpy array containing the generated random numbers.
    """
    rng = np.random.default_rng()
    nums = rng.uniform(size=n)
    # Using ``P_y(y) = e^{-y}``
    return -np.log(1 - nums)

def rand_one() -> int:
    """Returns +1 or -1 with equal probability.
        Returns:
            int: +1 or -1 with equal probability.
    """
    rng = np.random.default_rng()
    num = rng.uniform(size=1)
    return 1 if num > 0.5 else -1

def mcint(f:Callable[..., Any], x0:float, xf:float, N:int) -> float:
    """Performs the Monte Carlo Integration on a one-variable function.
        Args:
            f (function): the one-variable function to be integrated.
            x0 (float): the lower integrating limit.
            xf (float): the upper integrating limit.
            N (int): the number of points used in Monte Carlo.
        Returns:
            float: the integration result.
    """
    rng = np.random.default_rng()
    x = rng.uniform(x0, xf, size=N)
    y_min = min(0, np.min(f(x)))
    y_max = max(0, np.max(f(x)))
    y = rng.uniform(y_min, y_max, size=N)

    N_pos = 0
    N_neg = 0
    for i in range(N):
        if 0 <= y[i] and y[i] <= f(x[i]):
            N_pos += 1
        elif f(x[i]) <= y[i] and y[i] <= 0:
            N_neg += 1
    return (xf - x0) * (y_max - y_min) * (N_pos - N_neg) / N
