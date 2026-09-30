import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i_1 = [np.radians(10), 0]
s_i_2 = [np.radians(70), 0]
s_i_3 = [np.radians(140), 0]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 1001)

sol_1 = solve_ivp(f.dp, t_span, s_i_1, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_2 = solve_ivp(f.dp, t_span, s_i_2, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_3 = solve_ivp(f.dp, t_span, s_i_3, t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots()

ax.plot(sol_1.t, sol_1.y[0], color=f.colors[0], linewidth=1, label=r'$\theta_0 = 10^\circ$')
ax.plot(sol_2.t, sol_2.y[0], color=f.colors[1], linewidth=1, label=r'$\theta_0 = 70^\circ$')
ax.plot(sol_3.t, sol_3.y[0], color=f.colors[2], linewidth=1, label=r'$\theta_0 = 140^\circ$')
ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_title('Damped pendulum with different initial angles')
ax.legend(loc='upper right')

fig.tight_layout()
fig.savefig('./figures/2abc_dp.png', dpi=300)