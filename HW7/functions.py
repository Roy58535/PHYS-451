import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# def we(y0:ndarray, yndt:ndarray, t0:float, tf:float, c:float, dx:float, dt:float, fixed_ends:float) -> tuple[ndarray, ndarray]:
#     """Integrates the 1D traveling wave equation.
#         Args:
#             y0 (ndarray): row-vector of y positions [m] of the string at t = t0
#             yndt (ndarray): row-vector of y positions [m] of the string at t = t0 - dt
#             t0 (float): integration start time [s].
#             tf (float): integration end time [s].
#             c (float): wave speed [m/s].
#             dx (float): distance step [m].
#             dt (float): integrating time step [s].
#             fixed_ends (float): 0, the string is freely moving at both ends. otherwise, the string is fixed at y = 0 at both ends.
#         Returns:
#             tuple: (t_ret, y_ret), where t_ret is the array containing all timestamps, and y_ret is a 2d ndarray where y_ret[i, j] is the position of the string at t = t_i, x = x_j.
#     """

#     if len(y0) != len(yndt) or len(y0) < 3:
#         raise ValueError("Invalid input positions")

#     # Compute total number of time and distance intervals
#     N = round((tf - t0) / dt)
#     K = len(y0) - 1

#     r = c * dt / dx

#     t_ret = np.linspace(t0, tf, N + 1)
#     y_ret = np.zeros((N + 2, K + 1))
#     y_ret[0] = yndt
#     y_ret[1] = y0

#     for j in range(2, N + 2):
#         # Compute endpoints first
#         if fixed_ends != 0:
#             y_ret[j, 0] = 0
#             y_ret[j, K] = 0
#         else:
#             y_ret[j, 0] = (2 - r ** 2) * y_ret[j - 1, 0] - y_ret[j - 2, 0] + r ** 2 * y_ret[j - 1, 1]
#             y_ret[j, K] = (2 - r ** 2) * y_ret[j - 1, K] - y_ret[j - 2, K] + r ** 2 * y_ret[j - 1, K - 1]
#         for k in range(1, K):
#             # Compute all inner points
#             y_ret[j, k] = (2 * (1 - r ** 2) * y_ret[j - 1, k] - y_ret[j - 2, k] 
#                            + r ** 2 * (y_ret[j - 1, k + 1] + y_ret[j - 1, k - 1]))

#     return (t_ret, y_ret[1:, :])

def we(y0:ndarray, yndt:ndarray, t0:float, tf:float, dx:float, dt:float, fixed_ends:float, c:float, c2:float=0, junction:float=0) -> tuple[ndarray, ndarray]:
    """Integrates the 1D traveling wave equation.
        Args:
            y0 (ndarray): row-vector of y positions [m] of the string at t = t0
            yndt (ndarray): row-vector of y positions [m] of the string at t = t0 - dt
            t0 (float): integration start time [s].
            tf (float): integration end time [s].
            dx (float): distance step [m].
            dt (float): integrating time step [s].
            fixed_ends (float): 0, the string is freely moving at both ends. otherwise, the string is fixed at y = 0 at both ends.
            c (float): wave speed [m/s].
            c2 (float): (optional) wave speed of the second string [m/s].
            junction (float): (optional) x-position of the junction between two strings.
        Returns:
            tuple: (t_ret, y_ret), where t_ret is the array containing all timestamps, and y_ret is a 2d ndarray where y_ret[i, j] is the position of the string at t = t_i, x = x_j.
    """

    if len(y0) != len(yndt) or len(y0) < 3:
        raise ValueError("Invalid input positions")
    if c2 != 0 and junction == 0:
        raise ValueError("Invalid junction position")

    # Compute total number of time and distance intervals
    N = round((tf - t0) / dt)
    K = len(y0) - 1

    r = c * dt / dx
    if c2 != 0:
        r2 = c2 * dt / dx
        c3 = np.sqrt(2 / (pow(c, -2) + pow(c2, -2)))
        r3 = c3 * dt / dx
        mid_idx = round(junction / dx)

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
        
        if c2 == 0:
            for k in range(1, K):
                y_ret[j, k] = (2 * (1 - r ** 2) * y_ret[j - 1, k] - y_ret[j - 2, k] 
                            + r ** 2 * (y_ret[j - 1, k + 1] + y_ret[j - 1, k - 1]))
        else:
            # Solve the string by sections
            for k in range(1, mid_idx):
                y_ret[j, k] = (2 * (1 - r ** 2) * y_ret[j - 1, k] - y_ret[j - 2, k] 
                               + r ** 2 * (y_ret[j - 1, k + 1] + y_ret[j - 1, k - 1]))
            y_ret[j, mid_idx] = (2 * (1 - r3 ** 2) * y_ret[j - 1, mid_idx] - y_ret[j - 2, mid_idx] 
                        + r3 ** 2 * (y_ret[j - 1, mid_idx + 1] + y_ret[j - 1, mid_idx - 1]))
            for k in range(mid_idx + 1, K):
                y_ret[j, k] = (2 * (1 - r2 ** 2) * y_ret[j - 1, k] - y_ret[j - 2, k] 
                                + r2 ** 2 * (y_ret[j - 1, k + 1] + y_ret[j - 1, k - 1]))

    return (t_ret, y_ret[1:, :])

def standing_wave(L:float, A:float, n:int, t0: float, tf: float, c: float, dx: float, dt: float) -> tuple[ndarray, ndarray, ndarray]:
    """Solve a standing_wave using the wave equation solver we().
        Args:
            L (float): string length [m].
            A (float): amplitude [m].
            n (int): order of the standing wave.
            t0 (float): integration start time [s].
            tf (float): integration end time [s].
            c (float): wave speed [m/s].
            dx (float): distance step [m].
            dt (float): integrating time step [s].
        Returns:
            tuple: (t, x, y) where t is an 1D ndarray that contains timestamps, x is an 1D ndarray that contains x positions, and y is a 2D ndarray where y[j, :] is the row-vector string at time j.
    """
    x_steps = round(L / dx)
    x = np.linspace(0, L, x_steps + 1)
    y0 = A * np.cos(n * np.pi * c / L * t0) * np.sin(n * np.pi * x / L)
    yndt = A * np.cos(n * np.pi * c / L * (t0 - dt)) * np.sin(n * np.pi * x / L)
    t, y = we(y0=y0, yndt=yndt, t0=t0, tf=tf, c=c, dx=dx, dt=dt, fixed_ends=1)
    return (t, x, y)

def sum_standing_wave(L:float, A0:float, n:tuple, a:float, t0: float, tf: float, c: float, dx: float, dt: float) -> tuple[ndarray, ndarray, ndarray]:
    """Solve a sum of standing_waves using the wave equation solver we().
        Args:
            L (float): string length [m].
            A0 (float): amplitude of the first standing wave (n0) [m].
            n (tuple): (n0, nf) where n0 is the lowest order and nf is the highest order. Both inclusive.
            a (float): the factor of the amplitude of the standing wave with respect to the previous one. e.g. n = (1, 3), a = 1/3 is equivalent to the first having A0 amplitude, the second having 1/3 A0 amplitude, the third having 1/9 A0 amplitude.
            t0 (float): integration start time [s].
            tf (float): integration end time [s].
            c (float): wave speed [m/s].
            dx (float): distance step [m].
            dt (float): integrating time step [s].
        Returns:
            tuple: (t, x, y) where t is an 1D ndarray that contains timestamps, x is an 1D ndarray that contains x positions, and y is a 2D ndarray where y[j, :] is the row-vector string at time j.
    """

    x_steps = round(L / dx)
    x = np.linspace(0, L, x_steps + 1)

    y0 = np.zeros(len(x))
    yndt = np.zeros(len(x))
    n0, nf = n
    for i in range(n0, nf + 1):
        y0 += A0 * pow(a, i - 1) * np.cos(i * np.pi * c / L * t0) * np.sin(i * np.pi * x / L)
        yndt += A0 * pow(a, i - 1) * np.cos(i * np.pi * c / L * (t0 - dt)) * np.sin(i * np.pi * x / L)
    t, y = we(y0=y0, yndt=yndt, t0=t0, tf=tf, c=c, dx=dx, dt=dt, fixed_ends=1)
    return (t, x, y)


def plot_intervals(t:ndarray, x:ndarray, y:ndarray, interval:int, save_path:str) -> None:
    """Draws and saves the snapshot figure of a string at time intervals.
        Args:
            t (ndarray): input timestamps [s].
            x (ndarray): x positions of string [m].
            y (ndarray): y positions at different timestamps, where y[j, :] is the row-vector position at time j [m].
            interval (int): the interval of indices of timestamps at which the snapshots are drawn.
            save_path (str): relative or absolute desired save path of the figure. Include file name and extension (preferably .png).
    """
    plt.figure()
    for j in range(0, len(t) + 1, interval):
        plt.plot(x, y[j, :], linewidth=1, label=f"step = {j}")
    plt.xlabel(r"$x\,[\mathrm{m}]$")
    plt.ylabel(r"$y\,[\mathrm{m}]$")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def animate(t:ndarray, x:ndarray, y:ndarray, xlim:tuple, ylim:tuple, save_path:str) -> None:
    """Animates and saves a string.
    Args:
        t (ndarray): input timestamps [s].
        x (ndarray): x positions of string [m].
        y (ndarray): y positions at different timestamps, where y[j, :] is the row-vector position at time j [m].
        xlim (tuple): the x-axis limit with which the animation is drawn on.
        ylim (tuple): the y-axis limit with which the animation is drawn on.
        save_path (str): relative or absolute desired save path of the figure. Include file name and extension. Must be .gif.
    """
    fig, ax = plt.subplots(layout="constrained")
    y_curr = ax.plot(x, y[0, :])[0]
    ax.set(xlim=xlim, ylim=ylim, xlabel=r"$x\,[\mathrm{m}]$", ylabel=r"$y\,[\mathrm{m}]$")
    plt.axhline(y=0, c='black')
    n_frames = len(t)

    def update(j):
        y_curr.set_ydata(y[j, :])
        plt.title(rf"$t={t[j]:g}$ [s]", loc='left')
        return y_curr

    ani = FuncAnimation(fig=fig, func=update, frames=n_frames, interval=30)
    ani.save(save_path, writer=PillowWriter(fps=30), dpi=200)
    plt.close()
