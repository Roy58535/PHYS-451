import functions as f
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

plt.rcParams['text.usetex'] = True

s_i = [f.AU, 0, 0, f.sp]
t_span = (0, 3 * f.yr)
t_eval = np.linspace(0, 3 * f.yr, 30001)

sol = solve_ivp(f.grav_s_e, t_span, s_i, t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].plot(sol.t, sol.y[0], color='mediumturquoise', linewidth=1)
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[0].set_title(r'$x(t)$')

ax[1].plot(sol.t, sol.y[2], color='hotpink', linewidth=1)
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$y\,[\mathrm{m}]$')
ax[1].set_title(r'$y(t)$')

fig.tight_layout()
fig.savefig('./figures/2e_xtyt.png', dpi=300)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[2], color='mediumturquoise', linewidth=1, label='Earth')
ax.scatter(0, 0, color='coral', marker='*')
ax.text(3e9, 1e9, f'Sun', fontsize=12, ha='left', va='bottom', color='coral')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title('Earth Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/2e_xy.png', dpi=300)