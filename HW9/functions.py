from collections.abc import Callable
import numpy as np
from numpy import ndarray

def qm_shoot(V:Callable[[float]], x_arr:ndarray, E:float, symm:bool, dpsi:float) -> tuple[ndarray, float]:
    """Implements the shooting method to solve the 1D TISE for V
        Args:
            V (function): a function for the potential V(x).
            x_arr (ndarray): a 1D NumPy array of x-coordinates [m].
            E (float): initial guess for eigenenergy (J).
            symm (bool): symmetry of psi. True: psi is assumed to be symmetric. False: psi is assumed to be antisymmetric.
            dpsi (float): maximum tolerable value of psi(+-x_f)
        Returns:
            tuple: (psi, E_eigen), where psi is the solved wave function and E_eign is the associated eigenenergy.
    """
    

