import numpy as np
import matplotlib.pyplot as plt
from numpy import ndarray
from collections.abc import Callable
from typing import Any


plt.rcParams['text.usetex'] = True

def uniform_hist(N:int, savepath:str) -> None:
    """Generates uniformly distributed random numbers and saves a histogram plot of them. Also logs the mean and variance.
        Args:
            N (int): number of random numbers desired.
            savepath(str): desired figure save path. Must end with .png.
        Returns:
            None
    """
    # Generate N random numbers
    rng = np.random.default_rng()
    nums = rng.uniform(size=N)

    # Calculate and log analytical mean and variance to console
    p = 1 / N
    print(f'N = {N}, Mean = {N * p}, Var = {N * p * (1 - p)}')

    # Plot the histogram and save
    plt.hist(nums, bins=100, color='mediumturquoise', label=rf'$N = {N}$')
    plt.title('Uniformly distributed random numbers')
    plt.ylabel(r'$\mathrm{Frequency}$')
    plt.xlabel(r'$n$')
    plt.legend()
    plt.savefig(savepath, dpi=300)
    plt.cla()

# def uniform_save(N:int, file:str) -> None:
#     rng = np.random.default_rng()
#     p = 1 / N
#     nums = rng.uniform(size=N)
#     print(f'N = {N}, Mean = {N * p}, Var = {N * p * (1 - p)}')

#     plt.hist(nums, bins=100, color='mediumturquoise', label=rf'$N = {N}$')
#     plt.title('Uniformly distributed random numbers')
#     plt.ylabel(r'$\mathrm{Frequency}$')
#     plt.xlabel(r'$n$')
#     plt.legend()
#     plt.savefig(f'./figures/{file}.png', dpi=300)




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

    # Generate random points with regard to x0, xf, ymin and ymax.
    rng = np.random.default_rng()
    x = rng.uniform(x0, xf, size=N)
    y_min = min(0, np.min(f(x)))
    y_max = max(0, np.max(f(x)))
    y = rng.uniform(y_min, y_max, size=N)

    # Monte Carlo Integration: increment counters according to the points' positions.
    N_pos = 0
    N_neg = 0
    for i in range(N):
        if 0 <= y[i] and y[i] <= f(x[i]):
            N_pos += 1
        elif f(x[i]) <= y[i] and y[i] <= 0:
            N_neg += 1
    return (xf - x0) * (y_max - y_min) * (N_pos - N_neg) / N

def random_walk(N:int) -> ndarray:
    """Generates the position of N random walks (+1 or -1 walk).
        Args:
            N (int): number of walk steps.
        Returns:
            ndarray: a NumPy array of positions at each time step.
    """
    # Pre-generate all moves
    rng = np.random.default_rng()
    moves = rng.integers(0, 2, size=N)
    moves = ((moves - 0.5) * 2).astype(int)

    pos = np.zeros(N + 1)
    # Update position of every time step
    for i in range(1, N + 1):
        pos[i] = pos[i - 1] + moves[i - 1]
    return pos

def random_walk_continuous(N:int) -> ndarray:
    """Generates the position of N random walks ([-1, 1] continuous).
        Args:
            N (int): number of walk steps.
        Returns:
            ndarray: a NumPy array of positions at each time step.
    """
    # Pre-generate all moves
    rng = np.random.default_rng()
    moves = rng.uniform(-1, 1, size=N)

    pos = np.zeros(N + 1)
    # Update position of every time step
    for i in range(1, N + 1):
        pos[i] = pos[i - 1] + moves[i - 1]
    return pos
