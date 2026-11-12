from functions import *
import numpy as np
import matplotlib.pyplot as plt

dL = 0.01
deltaV = 0.001

x = np.linspace(0, 1, 101)
y = np.linspace(0, 1, 101)

V0 = np.zeros((101, 101))
V0[0, 0:51] = 1
V0[0, 51:101] = -1
V0[100, 0:51] = -1
V0[100, 51:101] = 1
V0[0:51, 0] = 1
V0[51:101, 0] = -1
V0[0:51, 100] = -1
V0[51:101, 100] = 1

v = relax(V0, deltaV)

plot_potential_3d(x, y, v, "./figures/1a_v.png")
plot_potential_contour(x, y, v, "./figures/1a_cont.png")
plot_field(x, y, v, "./figures/1a_field.png")

V0 = np.zeros((101, 101))
V0[0, :] = np.cos(np.pi * x)
V0[100, :] = np.sin(np.pi * x)
V0[:, 0] = np.cos(np.pi * y / 2)
V0[:, 100] = -1 * np.cos(np.pi * y / 2)

v = relax(V0, deltaV)

plot_potential_3d(x, y, v, "./figures/1b_v.png")
plot_field(x, y, v, "./figures/1b_field.png")

dL = 0.05
V0 = np.zeros((round(np.pi / 0.05) + 1, round(5 / 0.05) + 1))
V0[:, 0] = 1

v = relax(V0, 0.0001)
x = np.linspace(0, 5, round(5 / 0.05) + 1)
y = np.linspace(0, round(np.pi / 0.05) * 0.05, round(np.pi / 0.05) + 1)

plot_potential_3d(x, y, v, "./figures/1c_v.png")
plot_field(x, y, v, "./figures/1c_field.png")