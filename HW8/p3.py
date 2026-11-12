from functions import *
import numpy as np
import matplotlib.pyplot as plt

dL = 0.01
deltaV = 0.001

x = np.linspace(0, 1, 101)
y = np.linspace(0, 1, 101)

V0 = np.zeros((101, 101))
boundary_points = V0.copy()
V0[0, 0:51] = 1
V0[0, 51:101] = -1
V0[100, 0:51] = -1
V0[100, 51:101] = 1
V0[0:51, 0] = 1
V0[51:101, 0] = -1
V0[0:51, 100] = -1
V0[51:101, 100] = 1

V0[40, 30:70] = 2
V0[60, 30:70] = -2
boundary_points[40, 30:70] = 1
boundary_points[60, 30:70] = 1


v = relax2(V0, boundary_points, deltaV)

plot_potential_3d(x, y, v, "./figures/4a_v.png")

V0 = np.zeros((101, 101))
boundary_points = V0.copy()
V0[0, :] = np.cos(np.pi * x)
V0[100, :] = np.sin(np.pi * x)
V0[:, 0] = np.cos(np.pi * y / 2)
V0[:, 100] = -1 * np.cos(np.pi * y / 2)

V0[40, 30:70] = 2
V0[60, 30:70] = -2
boundary_points[40, 30:70] = 1
boundary_points[60, 30:70] = 1

v = relax2(V0, boundary_points, deltaV)

plot_potential_3d(x, y, v, "./figures/4b_v.png")