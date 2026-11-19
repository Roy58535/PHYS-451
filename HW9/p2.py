from functions import *
import matplotlib.pyplot as plt

plt.rcParams["text.usetex"] = True

def V_square(x:float) -> float:
    if abs(x) <= 1.0:
        return 0
    return 1000.0

def psi_square(n, x):
    psi = x.copy()
    psi[(x > 1.0) | (x < -1.0)] = 0
    psi[(x <= 1.0) & (x >= -1.0)] = np.sin(n * np.pi * (x[(x <= 1.0) & (x >= -1.0)] + 1) / 2)
    return psi

x_arr = np.linspace(0, 1.5, 1001)
x_full = np.concatenate((-x_arr[1:][::-1], x_arr))

n = 1
psi, e = qm_shoot(V_square, x_arr, 1, True, 0.0001)
psi_full = np.concatenate((psi[1:][::-1], psi))
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
print(f"n = {n}, E = {e}")
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p2_{n}_acc.png", f"n = {n}")

n = 2
psi, e = qm_shoot(V_square, x_arr, 1, False, 0.0001)
psi_full = np.concatenate((-psi[1:][::-1], psi))
psi_acc = psi_square(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
print(f"n = {n}, E = {e}")
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p2_{n}_acc.png", f"n = {n}")

n = 3
psi, e = qm_shoot(V_square, x_arr, 1.2, True, 0.0001)
psi_full = np.concatenate((psi[1:][::-1], psi))
psi_acc = psi_square(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
print(f"n = {n}, E = {e}")
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p2_{n}_acc.png", f"n = {n}")

n = 4
psi, e = qm_shoot(V_square, x_arr, 5, False, 0.0001)
psi_full = np.concatenate((-psi[1:][::-1], psi))
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
print(f"n = {n}, E = {e}")
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p2_{n}_acc.png", f"n = {n}")

n = 5
psi, e = qm_shoot(V_square, x_arr, 11, True, 0.0001)
psi_full = np.concatenate((psi[1:][::-1], psi))
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
print(f"n = {n}, E = {e}")
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p2_{n}_acc.png", f"n = {n}")

n = 6
psi, e = qm_shoot(V_square, x_arr, 20, False, 0.0001)
psi_full = np.concatenate((-psi[1:][::-1], psi))
psi_acc = psi_square(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
print(f"n = {n}, E = {e}")
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p2_{n}_acc.png", f"n = {n}")
