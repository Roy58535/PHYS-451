from functions import *
import numpy as np


dL = 0.01
deltaV = 0.00001
r_d = 0.25
rho_0 = 0.25e-9

intervals = round(1 / dL)

x = np.linspace(0, 1, intervals + 1)
y = np.linspace(0, 1, intervals + 1)
z = np.linspace(0, 1, intervals + 1)

V0 = np.zeros((intervals + 1, intervals + 1, intervals + 1))
V0[0, :, :] = -1
V0[round(1 / dL), :, :] = 1
V0[:, 0, :] = np.linspace(-1, 1, intervals + 1).reshape(-1, 1)
V0[:, round(1 / dL), :] = np.linspace(-1, 1, intervals + 1).reshape(-1, 1)
V0[:, :, 0] = np.linspace(-1, 1, intervals + 1).reshape(-1, 1)
V0[:, :, round(1 / dL)] = np.linspace(-1, 1, intervals + 1).reshape(-1, 1)



def rho(x, y, z):
    X, Y, Z = np.meshgrid(x, y, z)
    return rho_0 * np.exp((-(((X - 0.5) ** 2 + (Y - 0.5) ** 2 + (Z - 0.5) ** 2) ** 0.5)) / r_d)

# v = relax3(V0, rho, deltaV, x, y, z)

# plot_potential_3d(x, y, v[50, :, :], "./figures/6bi_v.png")
# plot_potential_contour(x, y, v[50, :, :], "./figures/6bii_cont.png")
# plot_field(x, y, v[50, :, :], "./figures/6biii_field.png")

animate(V0, rho, deltaV, x, y, z, "./figures/6anim.gif")