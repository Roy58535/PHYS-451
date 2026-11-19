from functions import *
import matplotlib.pyplot as plt
from scipy.differentiate import derivative
from scipy.special import factorial, eval_hermite
from scipy.constants import hbar, m_e

omega_bar = 1
m = 1
dpsi = 0.001

def V_sho(x:float) -> float:
    return 0.5 * (omega_bar ** 2) * (x ** 2)

def f(x:float) -> float:
    return np.exp(-(x ** 2))

def H(n:int, z:float) -> float:
    if n == 0:
        d = f(z)
    else:
        d = derivative(f, z, order=n, tolerances={"atol": 1e-12, "rtol": 1e-10}).df
    return (-1) ** n * np.exp(z ** 2) * d

def psi_sho(n, x):
    return hbar ** 2 / m * (1 / (2 ** n * factorial(n))) ** 0.5 * (omega_bar / np.pi) ** 0.25 * np.exp(-V_sho(x) / omega_bar) * eval_hermite(n, omega_bar ** 0.5 * x)

x_arr = np.linspace(0, 8, 501)
x_full = np.concatenate((-x_arr[1:][::-1], x_arr))

plot_psi(x_full, psi_sho(1, x_full), "./figures/p3_test.png")

n = 0
psi, e = qm_shoot(V_sho, x_arr, 0.4, True, dpsi)
psi_full = np.concatenate((psi[1:][::-1], psi))
print(f"n = {n}, E = {e}")
psi_acc = psi_sho(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p3_{n}.png", f"n = {n}")

n = 1
psi, e = qm_shoot(V_sho, x_arr, 0.4, False, dpsi)
psi_full = np.concatenate((-psi[1:][::-1], psi))
print(f"n = {n}, E = {e}")
psi_acc = psi_sho(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p3_{n}.png", f"n = {n}")

n = 2
psi, e = qm_shoot(V_sho, x_arr, 0.6, True, dpsi)
psi_full = np.concatenate((psi[1:][::-1], psi))
print(f"n = {n}, E = {e}")
psi_acc = psi_sho(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p3_{n}.png", f"n = {n}")

n = 3
psi, e = qm_shoot(V_sho, x_arr, 1.6, False, dpsi)
psi_full = np.concatenate((-psi[1:][::-1], psi))
print(f"n = {n}, E = {e}")
psi_acc = psi_sho(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi_full, psi_acc_norm, f"./figures/p3_{n}.png", f"n = {n}")