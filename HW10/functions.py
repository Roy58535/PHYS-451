import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import k as kb

from numpy import ndarray

plt.rcParams["text.usetex"] = True

def metropolis(M: ndarray, T:float, Bext:float) -> None:
    """Performs a full sweep of the Metropolis algorithm on M
        Args:
            M (ndarray): input 2-D ising spin lattice [-1 or 1]
            T (float): temperature [K]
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
            
            p = rng.uniform()
            if eflip <= 0 or p < np.exp(-eflip / kb / T):
                M[r, c] *= -1
    
