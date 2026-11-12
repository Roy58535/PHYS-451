import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.animation as animation
from scipy.constants import epsilon_0

plt.rcParams["text.usetex"] = True

def relax(V0:ndarray, deltaV:float) -> ndarray:
    """Numerically calculates electric potential inside a rectangular box.
        Args:
            V0 (ndarray): 2D NumPy array containing the initial guess of electric potential satisfying the boundary condition [V].
            deltaV (float): the potential tolerance [V].
        Returns:
            ndarray: a 2D NumPy array containing the solved electric potential
    """

    prev = V0.copy()
    ret = V0.copy()
    
    while True:
        ret[1:-1, 1:-1] = 0.25 * (prev[:-2, 1:-1] + prev[2:, 1:-1] + prev[1:-1, :-2] + prev[1:-1, 2:])
        if np.all(np.abs(ret - prev) < deltaV):
            return ret
        prev, ret = ret, prev

def relax2(V0:ndarray, boundary_points:ndarray, deltaV:float) -> ndarray:
    """Numerically calculates electric potential inside a rectangular box.
        Args:
            V0 (ndarray): 2D NumPy array containing the initial guess of electric potential satisfying the boundary condition [V].
            boundary_points (ndarray): 2D NumPy array specifying any boundary points. If boundary_points[i, j] is 1, (i, j) is a fixed boundary point.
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

def relax3(V0:ndarray, rho, deltaV:float, x:ndarray, y:ndarray, z:ndarray, boundary_points:ndarray | None=None) -> ndarray:
    """Numerically calculates electric potential inside a prism.
        Args:
            V0 (ndarray): 3D NumPy array containing the initial guess of electric potential satisfying the boundary condition [V].
            rho (function): a function returning rho as a 3D matrix.
            deltaV (float): the potential tolerance [V].
            x (ndarray): 1D NumPy array of actual x coordinates.
            y (ndarray): 1D NumPy array of actual y coordinates.
            z (ndarray): 1D NumPy array of actual z coordinates.
            boundary_points (ndarray, optional): 3D NumPy array specifying any boundary points. If boundary_points[i, j, k] is 1, (i, j, k) is a fixed boundary point.
        Returns:
            ndarray: a 3D NumPy array containing the solved electric potential
    """

    prev = V0.copy()
    ret = V0.copy()

    if boundary_points is not None:
        pts = np.nonzero(boundary_points)

    x_diff = np.diff(x)
    y_diff = np.diff(y)
    z_diff = np.diff(z)
    x_evenly_spaced = np.all(np.isclose(x_diff, x_diff[0]))
    y_evenly_spaced = np.all(np.isclose(y_diff, y_diff[0]))
    z_evenly_spaced = np.all(np.isclose(z_diff, z_diff[0]))
    if not x_evenly_spaced or not y_evenly_spaced or not z_evenly_spaced or x_diff[0] != y_diff[0] or y_diff[0] != z_diff[0]:
        raise ValueError("x, y, z must be coordinates of a evenly spaced 3D grid.")
    dL = x_diff[0]

    rho_matrix = rho(x, y, z)

    while True:
        ret[1:-1, 1:-1, 1:-1] = (1 / 6) * (prev[:-2, 1:-1, 1:-1] + prev[2:, 1:-1, 1:-1] 
                                           + prev[1:-1, :-2, 1:-1] + prev[1:-1, 2:, 1:-1]
                                           + prev[1:-1, 1:-1, :-2] + prev[1:-1, 1:-1, 2:]) + ((dL ** 2) * rho_matrix[1:-1, 1:-1, 1:-1] / (6 * epsilon_0))
        if boundary_points is not None:
            ret[pts] = prev[pts]
        if np.all(np.abs(ret - prev) < deltaV):
            return ret
        prev, ret = ret, prev

# def random_walk_potential(V0:ndarray, N:int) -> ndarray:
#     """Numerically calculates electric potential using random walks inside a rectangular box
#             Args:
#                 V0 (ndarray): 2D NumPy array containing the initial guess of electric potential satisfyiing the boundary condition [V].
#                 N (int): number of walkers per inner point.
#             Returns:
#                 ndarray: a 2D NumPy array containing the solved electric potential
#         """
    
#     ret = V0.copy()
#     rng = np.random.default_rng()
#     r_step = np.array([1, -1, 0, 0])
#     c_step = np.array([0, 0, 1, -1])
    
#     for r in range(1, len(V0) - 1):
#         for c in range(1, len(V0[0]) - 1):
#             v = 0
#             for i in range(N):
#                 curr_r = r
#                 curr_c = c
#                 while curr_r > 0 and curr_r < len(V0) - 1 and curr_c > 0 and curr_c < len(V0[0]) - 1:
#                     dir = rng.integers(4)
#                     curr_r += r_step[dir]
#                     curr_c += c_step[dir]
#                 v += V0[curr_r, curr_c]
#             ret[r, c] = v / N
#     return ret

def random_walk_potential(V0:ndarray, N:int) -> ndarray:
    """Numerically calculates electric potential using random walks inside a rectangular box
            Args:
                V0 (ndarray): 2D NumPy array containing the initial guess of electric potential satisfyiing the boundary condition [V].
                N (int): number of walkers per inner point.
            Returns:
                ndarray: a 2D NumPy array containing the solved electric potential
        """
    ret = V0.copy()
    rng = np.random.default_rng()
    R, C = V0.shape

    r_step = np.array([1, -1, 0, 0])
    c_step = np.array([0, 0, 1, -1])

    # Flatten the 2d space to 1d, and repeat by number of walkers.
    rgrid, cgrid = np.meshgrid(np.arange(1, R - 1), np.arange(1, C - 1), indexing="ij")
    r_pos = np.repeat(np.ravel(rgrid), N)
    c_pos = np.repeat(np.ravel(cgrid), N)

    # Keep indices of walkers still alive (inside the box)
    alive_walkers = np.arange(r_pos.size)
    while alive_walkers.size > 0:
        d = rng.integers(4, size=alive_walkers.size)
        # Random walk in 4 directions, applying to all walkers who are alive
        r_pos[alive_walkers] += r_step[d]
        c_pos[alive_walkers] += c_step[d]
        # Get a boolean array of indices still inside
        r = r_pos[alive_walkers]
        c = c_pos[alive_walkers]
        inside = (r > 0) & (r < R - 1) & (c > 0) & (c < C - 1)
        # Shrink the walkers
        alive_walkers = alive_walkers[inside]

    # Compute the sums at inner points by summing walkers per point
    sums = V0[r_pos, c_pos].reshape(-1, N).sum(axis=1)
    # Reshape and populate the return matrix
    ret[1:-1, 1:-1] = (sums / N).reshape(rgrid.shape)

    return ret

def plot_potential_3d(x:ndarray, y:ndarray, z:ndarray, save_path:str) -> None:
    X, Y = np.meshgrid(x, y)
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surf = ax.plot_surface(X, Y, z, cmap="coolwarm", linewidth=0, antialiased=False) # type: ignore
    ax.set_xlabel(r"$x\,[\mathrm{m}]$")
    ax.set_ylabel(r"$y\,[\mathrm{m}]$")
    ax.set_zlabel(r"$V\,[\mathrm{V}]$") # type: ignore
    cbar = fig.colorbar(surf, shrink=0.5, aspect=5, pad=0.1)
    cbar.set_label(r"$V\,[\mathrm{V}]$")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.show()
    plt.close()

def plot_potential_contour(x:ndarray, y:ndarray, z:ndarray, save_path:str) -> None:
    X, Y = np.meshgrid(x, y)
    fig, ax = plt.subplots()
    cont = ax.contourf(X, Y, z, cmap="coolwarm")
    ax.set_xlabel(r"$x\,[\mathrm{m}]$")
    ax.set_ylabel(r"$y\,[\mathrm{m}]$")
    cbar = fig.colorbar(cont, shrink=0.5, aspect=5, pad=0.1)
    cbar.set_label(r"$V\,[\mathrm{V}]$")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close()

def plot_field(x:ndarray, y:ndarray, z:ndarray, save_path:str) -> None:
    if len(x) > 50:
        x = x[::10]
        y = y[::10]
        z = z[::10, ::10]
    grad_y, grad_x = np.gradient(z)

    cmap = mcolors.LinearSegmentedColormap.from_list(
    "cividis_trim", plt.cm.cividis(np.linspace(0.2, 0.95, 256)))
    
    X, Y = np.meshgrid(x, y)
    fig, ax = plt.subplots()
    mag = np.hypot(grad_x, grad_y)
    field = ax.quiver(X, Y, -grad_x, -grad_y, mag, cmap=cmap, width=0.005, headwidth=2.3,
                      clim=(mag.min(), mag.max()))
    ax.set_xlabel(r"$x\,[\mathrm{m}]$")
    ax.set_ylabel(r"$y\,[\mathrm{m}]$")
    cbar = fig.colorbar(field, shrink=0.5, aspect=5, pad=0.1)
    cbar.set_label(r"$|E|\,[\mathrm{N/C}]$")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close()

def animate(V0:ndarray, rho, deltaV:float, x:ndarray, y:ndarray, z:ndarray, save_path:str, boundary_points:ndarray | None=None) -> None:
    v = relax3(V0, rho, deltaV, x, y, z)
    
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    X, Y = np.meshgrid(x, y)
    ax.set_zlim(-1, 1)
    ax.set_xlabel(r"$x\,[\mathrm{m}]$")
    ax.set_ylabel(r"$y\,[\mathrm{m}]$")
    ax.set_zlabel(r"$z\,[\mathrm{m}]$")

    surf = [ax.plot_surface(X, Y, v[0, :, :], cmap="coolwarm", vmin=-1, vmax=1, linewidth=0, antialiased=False)]

    def update(frame):
        surf[0].remove()
        surf[0] = ax.plot_surface(X, Y, v[frame, :, :], cmap="coolwarm", vmin=-1, vmax=1, linewidth=0, antialiased=False)
        return surf


    ani = animation.FuncAnimation(fig, update, frames=len(V0), interval=10, blit=False) 
    ani.save(save_path, writer="pillow", fps=30, dpi=300)

