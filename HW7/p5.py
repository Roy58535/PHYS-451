from functions import *
import numpy as np

L = 1
c = 100
dt = 0.0001
dx = 0.01
A = 0.1
t0 = 0
tf = 200 * dt


for i in range(1, 4):
    t, x, y = standing_wave(L=L, A=A, n=i, t0=t0, tf=tf, c=c, dx=dx, dt=dt)
    plot_intervals(t, x, y, 20, f"./figures/5_n={i}.png")
    animate(t, x, y, (0, L), (-A, A), f"./figures/5_n={i}.gif")

n = np.linspace(1, 3, 3)
a = np.zeros(len(n))
a.fill(1 / 3)
t, x, y = sum_standing_wave(L=L, A0=10, n=(1, 3), a=1/3, t0=t0, tf=tf, c=c, dx=dx, dt=dt)
plot_intervals(t, x, y, 20, f"./figures/5_d.png")
animate(t, x, y, (0, L), (-15, 15), f"./figures/5_d.gif")

t, x, y = sum_standing_wave(L=L, A0=10, n=(1, 20), a=1/3, t0=t0, tf=tf, c=c, dx=dx, dt=dt)
plot_intervals(t, x, y, 20, f"./figures/5_e.png")
animate(t, x, y, (0, L), (-15, 15), f"./figures/5_e.gif")