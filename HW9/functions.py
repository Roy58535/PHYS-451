import numpy as np
import matplotlib.pyplot as plt
from numpy import ndarray

plt.rcParams['text.usetex'] = True

def qm_shoot(V, x_arr:ndarray, E:float, symm:bool, dpsi:float) -> tuple[ndarray, float]:
    """Implements the shooting method to solve the 1D TISE for V
        Args:
            V (function): a function for the rescaled potential V(x).
            x_arr (ndarray): a 1D NumPy array of x-coordinates [m].
            E (float): initial guess for rescaled eigenenergy.
            symm (bool): symmetry of psi. True: psi is assumed to be symmetric. False: psi is assumed to be antisymmetric.
            dpsi (float): maximum tolerable value of rescaled psi(+-x_f)
        Returns:
            tuple: (psi, E_eigen), where psi is the solved rescaled wavefunction and E_eign is the associated rescaled eigenenergy.
    """
    psi = np.full(x_arr.size + 1, np.finfo(np.float64).max, dtype=np.float64)
    dx = x_arr[1] - x_arr[0]
    E_guess = E
    dE = abs(E) / 10
    sigma = 0
    prev_psif = 0

    if symm:
        psi[0] = 1
        psi[1] = 1
    else:
        psi[0] = -dx
        psi[1] = 0

    while True:
        for i in range(2, psi.size):
            psi[i] = 2 * psi[i - 1] - psi[i - 2] - 2 * (dx ** 2) * (E_guess - V(x_arr[i - 2])) * psi[i - 1]
        if abs(psi[psi.size - 1]) < dpsi:
            break
        if E_guess == E:
            sigma = 1
        elif (psi[psi.size - 1] < 0) != (prev_psif < 0):
            sigma = -sigma
            dE /= 2
        E_guess += sigma * dE
        prev_psif = psi[psi.size - 1]

    # Normalize and return
    psi_norm = psi[1:] / np.sqrt(np.trapezoid(np.abs(psi[1:]) ** 2, x_arr)) / 2
    
    return (psi_norm, E_guess)

def plot_psi(x:ndarray, psi:ndarray, save_path:str, label:str="") -> None:
    plt.figure()
    if label == "":
        plt.plot(x, psi, color='mediumturquoise', linewidth=1)
    else:
        plt.plot(x, psi, color='mediumturquoise', linewidth=1, label=label)
    plt.xlabel(r"$x\,[\mathrm{m}]$")
    plt.ylabel(r"$\psi$")
    if label != "":
        plt.legend()
    plt.savefig(save_path, dpi=300)
    plt.close()

