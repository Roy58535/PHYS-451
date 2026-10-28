import functions as f
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True

N = 100
t = np.linspace(0, N / 2, N + 1)
pos_1 = f.random_walk_continuous(N)
pos_2 = f.random_walk_continuous(N)
pos_3 = f.random_walk_continuous(N)

plt.plot(t, pos_1, color='mediumturquoise', linewidth=1, label='Walk 1')
plt.plot(t, pos_2, color='hotpink', linewidth=1, label='Walk 2')
plt.plot(t, pos_3, color='coral', linewidth=1, label='Walk 3')
plt.xlabel(r'$t\,[\mathrm{s}]$')
plt.ylabel(r'$x\,[\mathrm{m}]$')
plt.title('Three random walks')
plt.legend(loc='upper right')

plt.tight_layout()
plt.savefig('./figures/7_walk.png', dpi=300)

walks = []
for i in range(1000):
    walks.append(f.random_walk_continuous(N))

pos = []
mean = []
var = []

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
fig.savefig('./figures/7_mv.png', dpi=300)


# Problem 8
t_10 = [0, 10, 20, 30, 40, 50]
points = []
for i in range(len(t_10)):
    points.append([])
    for j in range(1000):
        points[i].append(walks[j][t_10[i] * 2])

t_scat = []
for i in range(len(t_10)):
    t_scat.append(np.full(1000, t_10[i]))

plt.cla()
plt.figure()
for i in range(len(t_10)):
    plt.scatter(t_scat[i], points[i], color='mediumturquoise', marker='.', s=0.5)

plt.xlabel(r'$t\,[\mathrm{s}]$')
plt.ylabel('Position')
plt.title('1000 Random walks')

plt.tight_layout()
plt.savefig('./figures/8a_scatter.png', dpi=300)

fig, axes = plt.subplots(6, 1, figsize=(6, 9))
for i in range(len(t_10)):
    y, x, _ = axes[i].hist(points[i], color='mediumturquoise')
    axes[i].set_ylim(0, np.max(y) + np.max(y) * 0.1)
    axes[i].set_ylabel('Frequency')
    axes[i].set_xlabel(r'Position$\,[\mathrm{m}]$')

fig.align_xlabels()
fig.tight_layout()
fig.savefig('./figures/8b_hist.png', dpi=300)

plt.figure()
colors = ['black', 'mediumturquoise', 'coral', 'hotpink', 'gold', 'deepskyblue']
for i in range(len(t_10)):
    plt.hist(points[i], color=colors[i], histtype='step', label=f't = {t_10[i]} s')

plt.xlim(-20, 20)
plt.ylabel('Frequency')
plt.xlabel(r'Position$\,[\mathrm{m}]$')
plt.legend()
plt.title('Distribution of positions at different times')

plt.tight_layout()
plt.savefig('./figures/8c_hist.png', dpi=300)