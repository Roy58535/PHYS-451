import numpy as np

def we(y0, yndt, t0, tf, c, dx, dt, fixed_ends):
    """Integrates the 1D traveling wave equation.
        Args:
            y0 (float)
    """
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
        for k in range(1, K + 1):
            y_ret[j, k] = (2 * (1 - r ** 2) * y_ret[j - 1, k] - y_ret[j - 2, k] 
                           + r ** 2 * (y_ret[j - 1, k + 1] + y_ret[j - 1, k + 1]))

    return (t_ret, y_ret)


