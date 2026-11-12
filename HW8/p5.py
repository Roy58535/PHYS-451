from functions import *
import numpy as np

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

v = random_walk_potential(V0, 500)

plot_potential_3d(x, y, v, "./figures/5b_v_alt.png")
plot_potential_contour(x, y, v, "./figures/5c_cont_alt.png")
plot_field(x, y, v, "./figures/5d_field_alt.png")