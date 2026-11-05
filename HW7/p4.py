from functions import *
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

plt.rcParams['text.usetex'] = True

# Define c, dx, dt, x, and initial conditions y0 and yndt
c = 100
dx = 0.01
dt = 0.0001
x = np.linspace(0, 1, 101)
y0 = np.concatenate((-0.1 / 0.5 * x[:51], 0.1 / 0.5 * x[51:] - 0.2))
yndt = y0.copy()

# Solve for the string
t, y = we(
    y0=y0,
    yndt=yndt,
    t0=0,
    tf=200 * dt,
    c=c,
    dx=dx,
    dt=dt,
    fixed_ends=1
)

# Draw the string at 10 dt increments and save
plt.figure()
for i in range(0, 201, 10):
    plt.plot(x, y[i, :], linewidth=1, label=f"step = {i}")
plt.xlabel(r"$x\,[\mathrm{m}]$")
plt.ylabel(r"$y\,[\mathrm{m}]$")
plt.legend()
plt.tight_layout()
plt.savefig("./figures/4b_snapshots.png", dpi=300)

plt.close()

# Make animation
fig, ax = plt.subplots()
y_curr = ax.plot(x, y[0, :])[0]
ax.set(xlim=(0, 1), ylim=(-0.11, 0.11), xlabel=r"$x\,[\mathrm{m}]$", ylabel=r"$y\,[\mathrm{m}]$")
plt.axhline(y=0, c='black')
n_frames = len(t)

def update(j):
    y_curr.set_ydata(y[j, :])
    plt.title(rf"$t={t[j]:g}$ [s]", loc='left')
    return y_curr

ani = FuncAnimation(fig=fig, func=update, frames=n_frames, interval=30)
ani.save("./figures/4c_anim.gif", writer=PillowWriter(fps=30), dpi=200)
plt.close()