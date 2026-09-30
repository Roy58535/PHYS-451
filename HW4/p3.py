import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import functions as f

plt.rcParams['text.usetex'] = True

s_i_1 = [np.radians(0), 0]
s_i_2 = [np.radians(90), 0]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 1001)

sol_1 = solve_ivp(f.ddp, t_span, s_i_1, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol_2 = solve_ivp(f.ddp, t_span, s_i_2, t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots()

ax.plot(sol_1.t, sol_1.y[0], color=f.colors[0], linewidth=1, label=r'$\theta_0 = 10^\circ$')
ax.plot(sol_2.t, sol_2.y[0], color=f.colors[1], linewidth=1, label=r'$\theta_0 = 90^\circ$')
ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_title('Damped Driven pendulum with different initial angles')
ax.legend(loc='upper right')

fig.tight_layout()
fig.savefig('./figures/3ab_ddp.png', dpi=300)