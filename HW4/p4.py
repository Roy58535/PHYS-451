import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i = [-np.pi / 2, 0]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 5001)

sol_1 = solve_ivp(f.ddp_var, t_span, s_i, args=(1.06,), t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_2 = solve_ivp(f.ddp_var, t_span, s_i, args=(1.078,), t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_3 = solve_ivp(f.ddp_var, t_span, s_i, args=(1.081,), t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(sol_1.t, sol_1.y[0], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.06$')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[0].set_title(r'$\gamma = 1.06$')
# ax[0].legend(loc='upper right')

ax[1].plot(sol_2.t, sol_2.y[0], color=f.colors[1], linewidth=1, label=r'$\gamma = 1.078$')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[1].set_title(r'$\gamma = 1.078$')
# ax[1].legend(loc='upper right')

ax[2].plot(sol_3.t, sol_3.y[0], color=f.colors[2], linewidth=1, label=r'$\gamma = 1.081$')
ax[2].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[2].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[2].set_title(r'$\gamma = 1.081$')
# ax[2].legend(loc='upper right')

fig.suptitle('Damped driven pendulum with different gammas')

fig.tight_layout()
fig.savefig('./figures/4a_ddp.png', dpi=300)

plt.show()

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(sol_1.y[0][2000:], sol_1.y[1][2000:], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.06$')
ax[0].set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax[0].set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax[0].set_title(r'$\gamma = 1.06$')
# ax[0].legend(loc='upper right')

ax[1].plot(sol_2.y[0][2000:], sol_2.y[1][2000:], color=f.colors[1], linewidth=1, label=r'$\gamma = 1.078$')
ax[1].set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax[1].set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax[1].set_title(r'$\gamma = 1.078$')
# ax[1].legend(loc='upper right')

ax[2].plot(sol_3.y[0][2000:], sol_3.y[1][2000:], color=f.colors[2], linewidth=1, label=r'$\gamma = 1.081$')
ax[2].set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax[2].set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax[2].set_title(r'$\gamma = 1.081$')
# ax[2].legend(loc='upper right')

fig.suptitle('Damped driven pendulum phase plot with different gammas')

fig.tight_layout()
fig.savefig('./figures/4c_ddp_phase.png', dpi=300)