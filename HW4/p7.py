import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i_1 = [np.radians(90), 0]
s_i_2 = [np.radians(90.5), 0]

t_span_1 = (0, 20)
t_eval_1 = np.linspace(0, 20, 2001)
t_span_2 = (0, 20)
t_eval_2 = np.linspace(0, 20, 2001)
t_span_3 = (0, 50)
t_eval_3 = np.linspace(0, 50, 5001)

sol_a_1 = solve_ivp(f.ddp_var, t_span_1, s_i_1, args=(0.5,), t_eval=t_eval_1, rtol=1e-10, atol=1e-14)
sol_a_2 = solve_ivp(f.ddp_var, t_span_1, s_i_2, args=(0.5,), t_eval=t_eval_1, rtol=1e-10, atol=1e-14)
sol_b_1 = solve_ivp(f.ddp_var, t_span_2, s_i_1, args=(0.9,), t_eval=t_eval_2, rtol=1e-10, atol=1e-14)
sol_b_2 = solve_ivp(f.ddp_var, t_span_2, s_i_2, args=(0.9,), t_eval=t_eval_2, rtol=1e-10, atol=1e-14)
sol_c_1 = solve_ivp(f.ddp_var, t_span_3, s_i_1, args=(1.05,), t_eval=t_eval_3, rtol=1e-10, atol=1e-14)
sol_c_2 = solve_ivp(f.ddp_var, t_span_3, s_i_2, args=(1.05,), t_eval=t_eval_3, rtol=1e-10, atol=1e-14)

dt_a = np.log(np.abs(sol_a_2.y[0] - sol_a_1.y[0]))
dt_b = np.log(np.abs(sol_b_2.y[0] - sol_b_1.y[0]))
dt_c = np.log(np.abs(sol_c_2.y[0] - sol_c_1.y[0]))

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(t_eval_1, dt_a, color=f.colors[0], linewidth=1, label=r'$\gamma = 0.5$')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$\ln{|\Delta \theta|}$')
ax[0].set_title(r'$\gamma = 0.5$')
# ax[0].legend(loc='upper right')

ax[1].plot(t_eval_2, dt_b, color=f.colors[1], linewidth=1, label=r'$\gamma = 0.9$')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$\ln{|\Delta \theta|}$')
ax[1].set_title(r'$\gamma = 0.9$')
# ax[1].legend(loc='upper right')

ax[2].plot(t_eval_3, dt_c, color=f.colors[2], linewidth=1, label=r'$\gamma = 1.05$')
ax[2].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[2].set_ylabel(r'$\ln{|\Delta \theta|}$')
ax[2].set_title(r'$\gamma = 1.05$')
# ax[2].legend(loc='upper right')

fig.suptitle('Damped driven pendulum lyapunov constants')

fig.tight_layout()
# plt.show()
fig.savefig('./figures/7_ddp_lya.png', dpi=300)



fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(t_eval_1, sol_a_1.y[0], color=f.colors[0], linewidth=1, label=r'$\gamma = 0.5$')
ax[0].plot(t_eval_1, sol_a_2.y[0], color=f.colors[1], linewidth=1, label=r'$\gamma = 0.5 displaced$')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[0].set_title(r'$\gamma = 0.5$')
ax[0].legend(loc='upper right')

ax[1].plot(t_eval_2, sol_b_1.y[0], color=f.colors[2], linewidth=1, label=r'$\gamma = 0.9$')
ax[1].plot(t_eval_2, sol_b_2.y[0], color=f.colors[3], linewidth=1, label=r'$\gamma = 0.9 displaced$')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[1].set_title(r'$\gamma = 0.9$')
ax[1].legend(loc='upper right')

ax[2].plot(t_eval_3, sol_c_1.y[0], color=f.colors[4], linewidth=1, label=r'$\gamma = 1.05$')
ax[2].plot(t_eval_3, sol_c_2.y[0], color=f.colors[5], linewidth=1, label=r'$\gamma = 1.05 displaced$')
ax[2].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[2].set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax[2].set_title(r'$\gamma = 1.05$')
ax[2].legend(loc='upper right')

fig.suptitle('Damped driven pendulum lyapunov constants')

fig.tight_layout()
fig.savefig('./figures/7_ddp.png', dpi=300)