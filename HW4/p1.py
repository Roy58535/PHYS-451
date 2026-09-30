import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i_1 = [np.radians(10), 0]
s_i_2 = [np.radians(70), 0]
s_i_3 = [np.radians(140), 0]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 1001)

sol_1 = solve_ivp(f.sp, t_span, s_i_1, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_2 = solve_ivp(f.sp, t_span, s_i_2, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_3 = solve_ivp(f.sp, t_span, s_i_3, t_eval=t_eval, rtol=1e-8, atol=1e-12)

sol_an_1 = np.radians(10) * np.cos(f.omega0_1 * t_eval)
sol_an_2 = np.radians(70) * np.cos(f.omega0_1 * t_eval)
sol_an_3 = np.radians(140) * np.cos(f.omega0_1 * t_eval)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(sol_1.t, sol_1.y[0], color=f.colors[0], linewidth=1, label=r'$\theta_0 = 10^\circ$')
ax[0].plot(sol_1.t, sol_an_1, color=f.colors[1], linewidth=1, label='Analytical')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[0].set_title(r'$\theta_0 = 10^\circ$')
ax[0].legend(loc='upper right')

ax[1].plot(sol_2.t, sol_2.y[0], color=f.colors[2], linewidth=1, label=r'$\theta_0 = 70^\circ$')
ax[1].plot(sol_2.t, sol_an_2, color=f.colors[3], linewidth=1, label='Analytical')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[1].set_title(r'$\theta_0 = 70^\circ$')
ax[1].legend(loc='upper right')

ax[2].plot(sol_3.t, sol_3.y[0], color=f.colors[4], linewidth=1, label=r'$\theta_0 = 140^\circ$')
ax[2].plot(sol_3.t, sol_an_3, color=f.colors[5], linewidth=1, label='Analytical')
ax[2].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[2].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[2].set_title(r'$\theta_0 = 140^\circ$')
ax[2].legend(loc='upper right')

fig.suptitle('Simple pendulum with different initial angles')

fig.tight_layout()
fig.savefig('./figures/1a_sp.png', dpi=300)

plt.cla()

sol_an_3_v = -np.radians(140) * f.omega0_1 * np.sin(f.omega0_1 * t_eval)

fig, ax = plt.subplots(figsize=(6, 6))

ax.plot(sol_3.y[0] / np.radians(140), sol_3.y[1] / f.omega0_1 / np.radians(140), color=f.colors[0], linewidth=1, label=r'$\theta_0 = 140^\circ$')
ax.plot(sol_an_3 / np.radians(140), sol_an_3_v / f.omega0_1 / np.radians(140), color=f.colors[1], linewidth=1, label='Analytical')
ax.set_xlabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_ylabel(r'$\omega\,[\mathrm{rad/s}]$')
ax.set_title(r'Phase plot of simple pendulum with $\theta_0 = 140^\circ$')
ax.legend(loc='upper right')

fig.tight_layout()
fig.savefig('./figures/1c_phase.png', dpi=300)