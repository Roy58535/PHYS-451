from functions import *
import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True

x = np.linspace(0, 1, 101)
y0 = 0.1 * np.exp(-((x - 0.5) ** 2) / 0.05)
yndt = y0.copy()

t1, y1 = we(
    y0=y0,
    yndt=yndt,
    t0=0,
    tf=0.01,
    c=100,
    dx=0.01,
    dt=0.0001,
    fixed_ends=1
)

plt.figure()
for i in range(0, 101, 10):
    plt.plot(x, y1[i, :], linewidth=1, label=f"step = {i}")

plt.xlabel(r"$x\,[\mathrm{m}]$")
plt.ylabel(r"$y\,[\mathrm{m}]$")
plt.legend(loc="upper right")
plt.tight_layout()

plt.savefig("./figures/2c_string.png", dpi=300)


t2, y2 = we(
    y0=y0,
    yndt=yndt,
    t0=0,
    tf=0.01,
    c=100,
    dx=0.01,
    dt=0.0002,
    fixed_ends=1
)

plt.figure()
for i in range(0, 7):
    plt.plot(x, y2[i, :], linewidth=1, label=f"step = {i}")

plt.xlabel(r"$x\,[\mathrm{m}]$")
plt.ylabel(r"$y\,[\mathrm{m}]$")
plt.legend(loc='upper right')
plt.tight_layout()

plt.savefig("./figures/2d_string.png", dpi=300)