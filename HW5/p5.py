import functions as f
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

plt.rcParams['text.usetex'] = True

s_i = [-4.6e6, 0, 0, -12.25, f.r_me - 4.6e6, 0, 0, 1000]
t_span = (0, 30 * 24 * 3600)
t_eval = np.linspace(0, 30 * 24 * 3600, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_earth, f.m_moon],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[4], sol.y[5], color='hotpink', linewidth=1, label='Moon')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title('Earth Moon Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/5b_me_orbit.png', dpi=300)


s_i = [-4.6e6, 0, 0, 0, f.r_me - 4.6e6, 0, 0, 1000]
t_span = (0, 90 * 24 * 3600)
t_eval = np.linspace(0, 90 * 24 * 3600, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_earth, f.m_moon],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')
cm = [(sol.y[0] * f.m_earth + sol.y[4] * f.m_moon) / (f.m_earth + f.m_moon), (sol.y[1] * f.m_earth + sol.y[5] * f.m_moon) / (f.m_earth + f.m_moon)]


fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[4], sol.y[5], color='hotpink', linewidth=1, label='Moon')
ax.plot(cm[0], cm[1], color='coral', linewidth=1, label='CM')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title('Earth Moon Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/5c_me_cm.png', dpi=300)