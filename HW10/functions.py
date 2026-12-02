import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import k as kb

from numpy import ndarray

plt.rcParams["text.usetex"] = True

def metropolis(M:ndarray, T:float, Bext:float) -> None:
    """Performs a full sweep of the Metropolis algorithm on M
        Args:
            M (ndarray): input 2-D ising spin lattice [-1 or 1]
            T (float): temperature [J/kb]
            Bext (float): external magnetic field [J/mu]
    """
    rng = np.random.default_rng()
    rows, cols = M.shape

    for r in range(rows):
        for c in range(cols):
            neighbor_spins = (
                M[(r - 1) % rows, c]
                + M[(r + 1) % rows, c] 
                + M[r, (c - 1) % cols]
                + M[r, (c + 1) % cols]
            )
            eflip = 2 * M[r, c] * (neighbor_spins + Bext)
            
            p = rng.random()
            if eflip <= 0 or p < np.exp(-eflip / T):
                M[r, c] *= -1

def espin_per_spin(M:ndarray):
    return -np.mean(M * (np.roll(M, -1, axis=0) + np.roll(M, -1, axis=1)))

def correlation(M:ndarray, i:int):
    return 0.5 * np.mean(M * (np.roll(M, -i, axis=0) + np.roll(M, -i, axis=1)))

def plot_magnetization(t:ndarray, mag:ndarray, label:str, save_path:str) -> None:
    plt.figure()
    plt.plot(t, mag, color="mediumturquoise", label=label, linewidth=1)
    plt.xlabel(r"$t$")
    plt.ylabel(r"$M_{approx}=\langle s \rangle$")
    plt.legend(loc="upper right")
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_bifurcation(T:ndarray, mag_mean:list, save_path:str) -> None:
    plt.figure()
    plt.plot(T, mag_mean, color="mediumturquoise", linewidth=1)
    # plt.scatter(T, mag_mean, marker=".", color="mediumturquoise")
    plt.xlabel(r"$T\,[\mathrm{J/k_B}]$")
    plt.ylabel(r"$\langle |M| \rangle$")
    # plt.legend(loc="upper right")
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_espin(T:ndarray, espin_mean:list, save_path:str) -> None:
    plt.figure()
    plt.plot(T, espin_mean, color="mediumturquoise", linewidth=1)
    plt.xlabel(r"$T\,[\mathrm{J/k_B}]$")
    plt.ylabel(r"$\langle E_{spin} \rangle\,[\mathrm{J}]$")
    plt.savefig(save_path, dpi=300)
    plt.close()
