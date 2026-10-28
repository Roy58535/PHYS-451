import functions as f
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True

N = 100
t = np.linspace(0, N / 2, N + 1)
pos_1 = f.random_walk(N)
pos_2 = f.random_walk(N)
pos_3 = f.random_walk(N)

plt.plot(t, pos_1, color='mediumturquoise', linewidth=1, label='Walk 1')
plt.plot(t, pos_2, color='hotpink', linewidth=1, label='Walk 2')
plt.plot(t, pos_3, color='coral', linewidth=1, label='Walk 3')
plt.xlabel(r'$t\,[\mathrm{s}]$')
plt.ylabel(r'$x\,[\mathrm{m}]$')
plt.title('Three random walks')
plt.legend(loc='upper right')

plt.tight_layout()
plt.savefig('./figures/6b_walk.png', dpi=300)

# Generate 1000 walks and store in list
walks = []
for i in range(1000):
    walks.append(f.random_walk(N))

pos = []
mean = []
var = []

# Iterate over each time step and compute mean and variance.
# N = 100
for i in range(N + 1):
    for j in range(1000):
        pos.append(walks[j][i])
    mean.append(np.mean(pos))
    var.append(np.var(pos))
    pos = []


fig, ax = plt.subplots(1, 2, figsize=(9, 4))

ax[0].plot(t, mean, color='mediumturquoise', linewidth=1, label='Mean')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'Mean Position$\,[\mathrm{m}]$')
ax[0].legend(loc='upper right')

ax[1].plot(t, var, color='hotpink', linewidth=1, label='Variance')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'Position Variance$\,[\mathrm{m^2}]$')
ax[1].legend(loc='upper right')

fig.suptitle("Mean and variance of random walk positions")
fig.tight_layout()
fig.savefig('./figures/6c_mv.png', dpi=300)
