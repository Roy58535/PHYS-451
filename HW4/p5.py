import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i = [-np.pi / 2, 0]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 10001)

sol_1 = solve_ivp(f.ddp_var, t_span, s_i, args=(1.09,), t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots()

ax.plot(sol_1.t, sol_1.y[0], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.06$')
ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_title(r'$\gamma = 1.09$')
# ax[0].legend(loc='upper right')

fig.suptitle('Damped driven pendulum with gamma = 1.09')

fig.tight_layout()
fig.savefig('./figures/5b_ddp.png', dpi=300)

plt.show()

fig, ax = plt.subplots()

ax.plot(sol_1.y[0][7000:], sol_1.y[1][7000:], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.09$')
ax.set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax.set_title(r'$\gamma = 1.09$')
# ax[0].legend(loc='upper right')

fig.suptitle('Damped driven pendulum phase plot with gamma = 1.09')

fig.tight_layout()
fig.savefig('./figures/5c_ddp_phase.png', dpi=300)


t_span = (0, 500)
t_eval = np.linspace(0, 500, 50001)

sol_1 = solve_ivp(f.ddp_var, t_span, s_i, args=(1.09,), t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots()

ax.plot(sol_1.y[0][30000:], sol_1.y[1][30000:], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.09$')
ax.set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax.set_title(r'$\gamma = 1.09$')
# ax[0].legend(loc='upper right')

fig.suptitle('Damped driven pendulum phase plot with gamma = 1.09')

fig.tight_layout()
fig.savefig('./figures/5d_ddp_phase.png', dpi=300)