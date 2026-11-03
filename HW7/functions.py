import numpy as np
from numpy import ndarray

def we(y0: ndarray, yndt: ndarray, t0: float, tf: float, c: float, dx: float, dt: float, fixed_ends: float) -> tuple[ndarray, ndarray]:
    """Integrates the 1D traveling wave equation.
        Args:
            y0 (ndarray): row-vector of y positions [m] of the string at t = t0
            yndt (ndarray): row-vector of y positions [m] of the string at t = t0 - dt
            t0 (float): integration start time [s].
            tf (float): integration end time [s].
            c (float): wave speed [m/s].
            dx (float): distance step [m].
            dt (float): integrating time step [s].
            fixed_ends (float): 0, the string is freely moving at both ends. 1, the string is fixed at y = 0 at both ends.
        Returns:
            tuple: (t_ret, y_ret), where t_ret is the array containing all timestamps, and y_ret is a 2d ndarray where y_ret[i, j] is the position of the string at t = t_i, x = x_j.
    """

    if len(y0) != len(yndt) or len(y0) < 3:
        raise ValueError("Invalid input positions")

    # Compute total number of time and distance intervals
    N = round((tf - t0) / dt)
    K = len(y0) - 1

    r = c * dt / dx

    t_ret = np.linspace(t0, tf, N + 1)
    y_ret = np.zeros((N + 2, K + 1))
    y_ret[0] = yndt
    y_ret[1] = y0

    for j in range(2, N + 2):
        if fixed_ends != 0:
            y_ret[j, 0] = 0
            y_ret[j, K] = 0
        else:
            y_ret[j, 0] = (2 - r ** 2) * y_ret[j - 1, 0] - y_ret[j - 2, 0] + r ** 2 * y_ret[j - 1, 1]
            y_ret[j, K] = (2 - r ** 2) * y_ret[j - 1, K] - y_ret[j - 2, K] + r ** 2 * y_ret[j - 1, K - 1]
        for k in range(1, K):
            y_ret[j, k] = (2 * (1 - r ** 2) * y_ret[j - 1, k] - y_ret[j - 2, k] 
                           + r ** 2 * (y_ret[j - 1, k + 1] + y_ret[j - 1, k - 1]))

    return (t_ret, y_ret[1:, :])


