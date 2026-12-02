from functions import *

# T = np.linspace(0.5, 5, 101)
# espin_mean = 0
# espin_mean_list = []
# for i in range(101):
#     spins = np.full(shape=(10, 10), fill_value=1)
#     espin_mean = espin_per_spin(spins)

#     for j in range(1, 1001):
#         metropolis(spins, T[i], 0)
#         espin_mean += espin_per_spin(spins)
#     espin_mean /= 1001
#     espin_mean_list.append(espin_mean)

# plot_espin(T, espin_mean_list, "./figures/3a_espin.png")

I = np.linspace(0, 9, 10)

spins = np.full(shape=(10, 10), fill_value=1)
corr = []
for i in range(10):
    corr.append(correlation(spins, i))

for j in range(1, 1001):
    metropolis(spins, 2, 0)
    for i in range(10):
        corr[i] += correlation(spins, i)

for i in range(10):
    corr[i] /= 1001

plt.figure()
plt.scatter(I, corr, color="mediumturquoise")
plt.xlabel(r"$i$")
plt.ylabel(r"$f(i)$")
plt.savefig("./figures/3b_fi.png", dpi=300)
plt.close()