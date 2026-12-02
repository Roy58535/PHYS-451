from functions import *

t = np.linspace(1, 1001, 1001)
mag = np.zeros(1001)
Bext = 0

def evolve(T):
    spins = np.full(shape=(10, 10), fill_value=1)
    mag[0] = np.mean(spins)

    for i in range(1, 1001):
        metropolis(spins, T, Bext)
        mag[i] = np.mean(spins)

    plot_magnetization(t, mag, rf"$T={T}\,[\mathrm{{K}}]$", f"./figures/2_t{T}.png")

# T = [1, 1.5, 2.0, 2.25, 2.5]
# for temp in T:
#     evolve(temp)

T = np.linspace(0.05, 5, 100)
mag_mean = 0
mag_mean_list = []
for i in range(100):
    spins = np.full(shape=(10, 10), fill_value=1)
    mag_mean = abs(np.mean(spins))

    for j in range(1, 1001):
        metropolis(spins, T[i], Bext)
        mag_mean += abs(np.mean(spins))
    mag_mean /= 1001
    mag_mean_list.append(mag_mean)

plot_bifurcation(T, mag_mean_list, "./figures/2b_bifurcation.png")

