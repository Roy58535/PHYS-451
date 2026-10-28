import matplotlib.pyplot as plt
import functions as f

plt.rcParams['text.usetex'] = True

nums = f.exponential(100_000)

plt.hist(nums, bins=500, color='mediumturquoise')
plt.ylabel(r'$Frequency$')
plt.xlabel(r'$x$')
plt.title(r'$P_y(y) = e^{-y}$')

plt.savefig('./figures/2_hist.png', dpi=300)
plt.cla()