import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt

plt.rcParams["text.usetex"] = True

# def relax(V0:ndarray, deltaV:float) -> ndarray:
#     """Numerically calculates electric potential inside a rectangular box
#         Args:
#             V0 (ndarray): 2D NumPy array containing the initial guess of electric potential satisfyiing the boundary condition [V].
#             deltaV (float): the potential tolerance [V].
#         Returns:
#             ndarray: a 2D NumPy array containing the solved electric potential
#     """

#     prev = V0.copy()
#     ret = V0.copy()
    
#     while True:
#         ret[1:-1, 1:-1] = 0.25 * (prev[:-2, 1:-1] + prev[2:, 1:-1] + prev[1:-1, :-2] + prev[1:-1, 2:])
#         if np.all(np.abs(ret - prev) < deltaV):
#             return ret
#         prev, ret = ret, prev

def relax(V0:ndarray, boundary_points:ndarray, deltaV:float) -> ndarray:
    """Numerically calculates electric potential inside a rectangular box
        Args:
            V0 (ndarray): 2D NumPy array containing the initial guess of electric potential satisfyiing the boundary condition [V].
            deltaV (float): the potential tolerance [V].
        Returns:
            ndarray: a 2D NumPy array containing the solved electric potential
    """

    prev = V0.copy()
    ret = V0.copy()
    pts = np.nonzero(boundary_points)

    while True:
        ret[1:-1, 1:-1] = 0.25 * (prev[:-2, 1:-1] + prev[2:, 1:-1] + prev[1:-1, :-2] + prev[1:-1, 2:])
        ret[pts] = prev[pts]
        if np.all(np.abs(ret - prev) < deltaV):
            return ret
        prev, ret = ret, prev


def plot_potential_3d(x:ndarray, y:ndarray, z:ndarray, save_path:str) -> None:
    X, Y = np.meshgrid(x, y)
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surf = ax.plot_surface(X, Y, z, cmap="coolwarm", linewidth=0, antialiased=False) # type: ignore
    ax.set_xlabel(r"$x\,[\mathrm{m}]$")
    ax.set_ylabel(r"$y\,[\mathrm{m}]$")
    ax.set_zlabel(r"$V\,[\mathrm{V}]$") # type: ignore
    fig.colorbar(surf, shrink=0.5, aspect=5, pad=0.1)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close()