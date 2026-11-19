import numpy as np
import matplotlib.pyplot as plt
from numpy import ndarray

plt.rcParams['text.usetex'] = True

def qm_shoot(V, x_arr:ndarray, E:float, symm:bool, dpsi:float) -> tuple[ndarray, float]:
    """Implements the shooting method to solve the 1D TISE for V
        Args:
            V (function): a function for the rescaled potential V(x).
            x_arr (ndarray): a 1D NumPy array of x-coordinates, starting with 0m [m].
            E (float): initial guess for rescaled eigenenergy. Cannot be 0.
            symm (bool): symmetry of psi. True: psi is assumed to be symmetric. False: psi is assumed to be antisymmetric.
            dpsi (float): maximum tolerable value of rescaled psi(+-x_f)
        Returns:
            tuple: (psi, E_eigen), where psi is the solved rescaled wavefunction and E_eigen is the associated rescaled eigenenergy.
    """
    if E == 0:
        raise ValueError("Initial energy guess cannot be 0: dE is invalid")

    psi = np.full(x_arr.size + 1, np.finfo(np.float64).max, dtype=np.float64)
    dx = x_arr[1] - x_arr[0]

    E_guess = E
    dE = abs(E) / 10
    sigma = 0
    prev_psif = 0
    prev_e = -1

    # Initial conditions according to symmetry
    if symm:
        psi[0] = 1
        psi[1] = 1
    else:
        psi[0] = -dx
        psi[1] = 0

    while True:
        for i in range(2, psi.size):
            psi[i] = 2 * psi[i - 1] - psi[i - 2] - 2 * (dx ** 2) * (E_guess - V(x_arr[i - 2])) * psi[i - 1]
        # If tolerance is met, break loop
        if abs(psi[-1]) < dpsi:
            break
        # Adjust energy using sign switching and halving
        if E_guess == E:
            sigma = 1
        elif (psi[-1] < 0) != (prev_psif < 0):
            sigma = -sigma
            dE /= 2
        E_guess += sigma * dE
        prev_psif = psi[-1]
        # Detect failure to converge and quit immediately
        if E_guess == prev_e:
            print("Warning: Energy iterations quitted early. Absolute tolerance is not satisfied.")
            print(f"Last psi(xf): {psi[-1]}")
            break
        prev_e = E_guess

    # Normalize and return
    psi_norm = psi[1:] / np.sqrt(2 * np.trapezoid(np.abs(psi[1:]) ** 2, x_arr))
    
    return (psi_norm, E_guess)

def qm_match(V, x0:float, xm:float, xf:float, dx:float, E:float) -> tuple[ndarray, float]:
    """Implements the matching method to solve the 1D TISE for V
        Args:
            V (function): a function for the rescaled potential V(x).
            x0 (float): left integration limit [m].
            xm (float): matching point [m].
            xf (float): right integration limit [m].
            dx (float): step size in x [m].
            E (float): initial guess for rescaled eigenenergy. Cannot be 0.
        Returns:
            tuple: (psi, E_eigen), where psi is the solved rescaled wavefunction and E_eigen is the associated rescaled eigenenergy.
    """
    if E == 0:
        raise ValueError("Initial energy guess cannot be 0: dE is invalid")

    e_slope = 1e-6
    N = round((xf - x0) / dx)
    x = np.linspace(x0, xf, N + 1)
    # im: index of xm in x
    im = round((xm - x0) / dx)
    # Absolute tolerance
    tol = 1e-6
    # Store left and right psi separately, with left ending at midpoint and right starting at midpoint
    left_psi = np.zeros((im + 2))
    right_psi = np.zeros((x.size - im + 1))

    E_guess = E
    # Choose initial dE.
    dE = abs(E) / 10
    sigma = 0
    prev_diff = 0
    prev_e = -1

    left_psi[1] = 0
    left_psi[0] = -e_slope * dx
    # Choose positive slope
    right_psi[-2] = 0
    right_psi[-1] = e_slope * dx

    while True:
        for i in range(2, left_psi.size):
            left_psi[i] = 2 * left_psi[i - 1] - left_psi[i - 2] - 2 * (dx ** 2) * (E_guess - V(x[i - 2])) * left_psi[i - 1]
        for i in range(right_psi.size - 3, -1, -1):
            right_psi[i] = 2 * right_psi[i + 1] - right_psi[i + 2] - 2 * (dx ** 2) * (E_guess - V(x[i + im])) * right_psi[i + 1]

        # Scale at midpoint
        scale = left_psi[-1] / right_psi[0]
        left_d = np.gradient(left_psi[1:], x[:im + 1])[im]
        right_d = scale * np.gradient(right_psi[:-1], x[im:])[0]
        # Calculate relative difference scaled by the magnitudes of the slopes and compare with absolute tolerance
        rel_diff = (left_d - right_d) / np.max([abs(left_d), abs(right_d), np.finfo(float).tiny])
        if abs(rel_diff) < tol:
            break

        # Adjust energy using sign switching and halving
        if E_guess == E:
            sigma = 1
        elif (rel_diff < 0) != (prev_diff < 0):
            sigma = -sigma
            dE /= 2
        E_guess += sigma * dE
        prev_diff = rel_diff
        # Detect failure to converge and quit immediately
        if E_guess == prev_e:
            print("Warning: Energy iterations quitted early. Absolute tolerance is not satisfied.")
            print(f"Last match point difference: {rel_diff}")
            break
        prev_e = E_guess

    # Scale, concat and normalize
    scale = left_psi[-1] / right_psi[0]
    psi = np.concatenate((left_psi, scale * right_psi[1:]))
    psi_norm = psi[1:-1] / np.sqrt(np.trapezoid(np.abs(psi[1:-1]) ** 2, x))
    
    return (psi_norm, E_guess)

def plot_psi(x:ndarray, psi:ndarray, save_path:str, label:str="") -> None:
    plt.figure()
    if label == "":
        plt.plot(x, psi, color='mediumturquoise', linewidth=1)
    else:
        plt.plot(x, psi, color='mediumturquoise', linewidth=1, label=label)
    plt.xlabel(r"$x\,[\mathrm{m}]$")
    plt.ylabel(r"$\bar{\psi}_{norm}$")
    if label != "":
        plt.legend()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_psi_with_acc(x:ndarray, psi:ndarray, psi_acc:ndarray, save_path:str, label:str="") -> None:
    plt.figure()
    if label == "":
        plt.plot(x, psi, color='mediumturquoise', linewidth=1)
    else:
        plt.plot(x, psi, color='mediumturquoise', linewidth=1, label=label)
    plt.plot(x, psi_acc, color='hotpink', linestyle='--', linewidth=1, label="analytical")
    plt.xlabel(r"$x\,[\mathrm{m}]$")
    plt.ylabel(r"$\bar{\psi}_{norm}$")
    if label != "":
        plt.legend()
    plt.savefig(save_path, dpi=300)
    plt.close()

