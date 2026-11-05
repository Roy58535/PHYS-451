from functions import *
import numpy as np

L = 1
T = 100
c = 100
c2 = np.sqrt(T / 0.02)
dt = 0.0001
dx = 0.01
t0 = 0
tf = 200 * dt

x = np.linspace(0, 2, 201)
y0 = 0.1 * np.exp(-((x - L / 2) ** 2) / 0.01)
yndt = 0.1 * np.exp(-((x - c * dt - L / 2) ** 2) / 0.01)

t1, y1 = we(
    y0=y0,
    yndt=yndt,
    t0=t0,
    tf=tf,
    c=c,
    c2=c2,
    junction=L,
    dx=dx,
    dt=dt,
    fixed_ends=1
)

plot_intervals(t1, x, y1, 20, "./figures/6di_string.png")
animate(t1, x, y1, xlim=(0, 2 * L), ylim=(-0.11, 0.11), save_path="./figures/6dii_anim.gif")