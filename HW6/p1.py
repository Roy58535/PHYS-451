import numpy as np
import matplotlib.pyplot as plt
import functions as f

plt.rcParams['text.usetex'] = True

rng = np.random.default_rng()

N = 1000
p = 1 / 100
nums = rng.uniform(size=N)
# n = np.linspace(0, N, N + 1)
# print(np.sum(f.binomial_dist(n, N, 1 / 100)))
print(f'N = 1000, Mean = {N * p}, Var = {N * p * (1 - p)}')

plt.hist(nums, bins=100, color='mediumturquoise')
plt.ylabel(r'$\mathrm{Frequency}$')

plt.savefig('./figures/1a_hist.png', dpi=300)
plt.cla()


N = 10_000
nums = rng.uniform(size=N)
print(f'N = 10_000, Mean = {N * p}, Var = {N * p * (1 - p)}')

plt.hist(nums, bins=100, color='mediumturquoise')
plt.ylabel(r'$\mathrm{Frequency}$')

plt.savefig('./figures/1b_hist.png', dpi=300)
plt.cla()


N = 100_000
nums = rng.uniform(size=N)
print(f'N = 100_000, Mean = {N * p}, Var = {N * p * (1 - p)}')

plt.hist(nums, bins=100, color='mediumturquoise')
plt.ylabel(r'$\mathrm{Frequency}$')

plt.savefig('./figures/1c_hist.png', dpi=300)
plt.cla()