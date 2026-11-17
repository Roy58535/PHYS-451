from functions import *
import matplotlib.pyplot as plt

def V_square(x:float) -> float:
    if abs(x) <= 1.0:
        return 0
    return 1000.0

x_arr = np.linspace(0, 1.5, 1001)
x_full = np.concatenate((-x_arr[1:][::-1], x_arr))

psi, e = qm_shoot(V_square, x_arr, 1, True, 0.0001)
psi_full = np.concatenate((psi[1:][::-1], psi))
print(f"n = 1, E = {e}")
plot_psi(x_full, psi_full, "./figures/p2_1.png", "n = 1")

psi, e = qm_shoot(V_square, x_arr, 1, False, 0.0001)
psi_full = np.concatenate((-psi[1:][::-1], psi))
print(f"n = 2, E = {e}")
plot_psi(x_full, psi_full, "./figures/p2_2.png", "n = 2")

psi, e = qm_shoot(V_square, x_arr, 1.2, True, 0.0001)
psi_full = np.concatenate((psi[1:][::-1], psi))
print(f"n = 3, E = {e}")
plot_psi(x_full, psi_full, "./figures/p2_3.png", "n = 3")

psi, e = qm_shoot(V_square, x_arr, 5, False, 0.0001)
psi_full = np.concatenate((-psi[1:][::-1], psi))
print(f"n = 4, E = {e}")
plot_psi(x_full, psi_full, "./figures/p2_4.png", "n = 4")

psi, e = qm_shoot(V_square, x_arr, 11, True, 0.0001)
psi_full = np.concatenate((psi[1:][::-1], psi))
print(f"n = 5, E = {e}")
plot_psi(x_full, psi_full, "./figures/p2_5.png", "n = 5")

psi, e = qm_shoot(V_square, x_arr, 20, False, 0.0001)
psi_full = np.concatenate((-psi[1:][::-1], psi))
print(f"n = 6, E = {e}")
plot_psi(x_full, psi_full, "./figures/p2_6.png", "n = 6")