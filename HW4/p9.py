import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i = [0, 0]

t_span_1 = (0, 50)
t_eval_1 = np.linspace(0, 50, 50001)

sol = solve_ivp(f.ddp_var, t_span_1, s_i, args=(1.4,), t_eval=t_eval_1, rtol=1e-10, atol=1e-14)

fig, ax = plt.subplots()

ax.plot(sol.t, sol.y[0], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.4$')
ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_title(r'$\gamma = 1.4$')
ax.legend(loc='upper right')

fig.tight_layout()
fig.savefig('./figures/9a_ddp.png', dpi=300)

fig, ax = plt.subplots()

ax.plot(sol.y[0][40000:], sol.y[1][40000:], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.09$')
ax.set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax.set_title(r'$\gamma = 1.4$')
# ax[0].legend(loc='upper right')

fig.suptitle('Damped driven pendulum phase plot with gamma = 1.4')

fig.tight_layout()
fig.savefig('./figures/9b_ddp_phase.png', dpi=300)

theta_corrected = 2 * np.arctan(np.tan(sol.y[0] / 2))

fig, ax = plt.subplots()

ax.plot(theta_corrected[40000:], sol.y[1][40000:], color=f.colors[0], linewidth=1, label=r'$\gamma = 1.09$')
ax.set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax.set_title(r'$\gamma = 1.4$')
# ax[0].legend(loc='upper right')

fig.suptitle('Damped driven pendulum phase plot with gamma = 1.4')

fig.tight_layout()
fig.savefig('./figures/9c_ddp_phase_corrected.png', dpi=300)
