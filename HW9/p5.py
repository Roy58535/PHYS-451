from functions import *
import matplotlib.pyplot as plt
from scipy.special import eval_hermite, factorial
from scipy.constants import hbar

omega_bar = 1
m = 1

def V_square(x:float) -> float:
    if abs(x) <= 1.0:
        return 0
    return 1e4

def V_sho(x:float) -> float:
    return 0.5 * (omega_bar ** 2) * (x ** 2)

def f(x:float) -> float:
    return np.exp(-(x ** 2))

def psi_sho(n, x):
    return hbar ** 2 / m * (1 / (2 ** n * factorial(n))) ** 0.5 * (omega_bar / np.pi) ** 0.25 * np.exp(-V_sho(x) / omega_bar) * eval_hermite(n, omega_bar ** 0.5 * x)

def psi_square(n, x):
    psi = x.copy()
    psi[(x > 1.0) | (x < -1.0)] = 0
    psi[(x <= 1.0) & (x >= -1.0)] = np.sin(n * np.pi * (x[(x <= 1.0) & (x >= -1.0)] + 1) / 2)
    return psi

x0 = -1.5
xf = 1.5
xm = 0.1

x_full = np.linspace(x0, xf, round((xf - x0) / 0.001) + 1)

n = 1
psi, e = qm_match(V_square, x0, xm, xf, 0.001, 1)
print(f"n = {n}, E = {e}")
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5a_{n}.png", f"n = {n}")

n = 2
psi, e = qm_match(V_square, x0, xm, xf, 0.001, 1.3)
print(f"n = {n}, E = {e}")
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5a_{n}.png", f"n = {n}")

n = 3
psi, e = qm_match(V_square, x0, xm, xf, 0.001, 7)
print(f"n = {n}, E = {e}")
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5a_{n}.png", f"n = {n}")

n = 4
psi, e = qm_match(V_square, x0, xm, xf, 0.001, 12)
print(f"n = {n}, E = {e}")
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5a_{n}.png", f"n = {n}")

n = 5
psi, e = qm_match(V_square, x0, xm, xf, 0.001, 24)
print(f"n = {n}, E = {e}")
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5a_{n}.png", f"n = {n}")

n = 6
psi, e = qm_match(V_square, x0, xm, xf, 0.001, 35)
print(f"n = {n}, E = {e}")
psi_acc = psi_square(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5a_{n}.png", f"n = {n}")



x0 = -8
xf = 8
xm = 1

n = 0
psi, e = qm_match(V_sho, x0, xm, xf, 0.01, 0.1)
print(f"n = {n}, E = {e}")
x_full = np.linspace(x0, xf, round((xf - x0) / 0.01) + 1)
psi_acc = psi_sho(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5b_{n}.png", f"n = {n}")

n = 1
psi, e = qm_match(V_sho, x0, xm, xf, 0.01, 1)
print(f"n = {n}, E = {e}")
x_full = np.linspace(x0, xf, round((xf - x0) / 0.01) + 1)
psi_acc = psi_sho(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5b_{n}.png", f"n = {n}")

n = 2
psi, e = qm_match(V_sho, x0, xm, xf, 0.01, 2)
print(f"n = {n}, E = {e}")
x_full = np.linspace(x0, xf, round((xf - x0) / 0.01) + 1)
psi_acc = psi_sho(n, x_full)
psi_acc_norm = psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5b_{n}.png", f"n = {n}")

n = 3
psi, e = qm_match(V_sho, x0, xm, xf, 0.01, 3.1)
print(f"n = {n}, E = {e}")
x_full = np.linspace(x0, xf, round((xf - x0) / 0.01) + 1)
psi_acc = psi_sho(n, x_full)
psi_acc_norm = -psi_acc / np.sqrt(np.trapezoid(np.abs(psi_acc) ** 2, x_full))
plot_psi_with_acc(x_full, psi, psi_acc_norm, f"./figures/p5b_{n}.png", f"n = {n}")
