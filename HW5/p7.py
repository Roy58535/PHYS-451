import functions as f
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

plt.rcParams['text.usetex'] = True

s_i = [-f.cm_sem, 0, 0, -0.098, f.AU - f.cm_sem, 0, 0, f.v_earth, f.pe_mars - f.cm_sem, 0, 0, f.vmax_mars]
t_span = (0, 10 * f.yr)
t_eval = np.linspace(0, 10 * f.yr, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_sun, f.m_earth, f.m_moon],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='coral', linewidth=1, label='Sun')
ax.plot(sol.y[4], sol.y[5], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[8], sol.y[9], color='hotpink', linewidth=1, label='Mars')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title('Sun Earth Mars Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/7a_sem_orbit.png', dpi=300)



s_i = [-1070993, 0, 0, -0.169, f.AU - 1070993, 0, 0, f.v_earth, f.pe_mars - 1070993, 0, 0, f.vmax_mars]
t_span = (0, 10 * f.yr)
t_eval = np.linspace(0, 10 * f.yr, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_sun, f.m_earth, f.m_earth],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='coral', linewidth=1, label='Sun')
ax.plot(sol.y[4], sol.y[5], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[8], sol.y[9], color='hotpink', linewidth=1, label=r'Mars ($1 M_E$)')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title(r'Sun Earth ($1 M_E$) Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/7b_sem_orbit.png', dpi=300)



s_i = [-197738764, 0, 0, -25.37, f.AU - 197738764, 0, 0, f.v_earth, f.pe_mars - 197738764, 0, 0, f.vmax_mars]
t_span = (0, 10 * f.yr)
t_eval = np.linspace(0, 10 * f.yr, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_sun, f.m_earth, 318 * f.m_earth],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='coral', linewidth=1, label='Sun')
ax.plot(sol.y[4], sol.y[5], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[8], sol.y[9], color='hotpink', linewidth=1, label=r'Mars ($318 M_E$)')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title(r'Sun Earth Mars Mars ($318 M_E$) Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/7c_sem_orbit.png', dpi=300)




s_i = [-2.455e9, 0, 0, -318, f.AU - 2.455e9, 0, 0, f.v_earth, f.pe_mars - 2.455e9, 0, 0, f.vmax_mars]
t_span = (0, 10 * f.yr)
t_eval = np.linspace(0, 10 * f.yr, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_sun, f.m_earth, 4000 * f.m_earth],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='coral', linewidth=1, label='Sun')
ax.plot(sol.y[4], sol.y[5], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[8], sol.y[9], color='hotpink', linewidth=1, label=r'Mars ($4000 M_E$)')

th = np.linspace(0, 2 * np.pi, 1000)
chz_inner = [0.95 * f.AU * np.cos(th), 0.95 * f.AU * np.sin(th)]
chz_outer = [1.37 * f.AU * np.cos(th), 1.37 * f.AU * np.sin(th)]
ax.plot(chz_inner[0], chz_inner[1], color='limegreen', linewidth=0.5, label=r'$R=0.95\,[\mathrm{AU}]$')
ax.plot(chz_outer[0], chz_outer[1], color='limegreen', linewidth=0.5, label=r'$R=1.37\,[\mathrm{AU}]$')
ax.fill(np.concatenate([chz_outer[0], chz_inner[0][::-1]]),
            np.concatenate([chz_outer[1], chz_inner[1][::-1]]),
            color='limegreen', alpha=0.3, linewidth=0)
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title(r'Sun Earth Mars ($4000 M_E$) Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/7d_sem_orbit.png', dpi=300)



s_i = [-1.444e10, 0, 0, -1988, f.AU - 1.444e10, 0, 0, f.v_earth, f.pe_mars - 1.444e10, 0, 0, f.vmax_mars]
t_span = (0, 6 * 30 * 24 * 3600)
t_eval = np.linspace(0, 6 * 30 * 24 * 3600, 10001)

sol = solve_ivp(f.grav_n_body, t_span, s_i, args=([f.m_sun, f.m_earth, 25000 * f.m_earth],), t_eval=t_eval, rtol=1e-8, atol=1e-12, method='RK45')

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(sol.y[0], sol.y[1], color='coral', linewidth=1, label='Sun')
ax.plot(sol.y[4], sol.y[5], color='mediumturquoise', linewidth=1, label='Earth')
ax.plot(sol.y[8], sol.y[9], color='hotpink', linewidth=1, label=r'Mars ($25000 M_E$)')
ax.set_xlabel(r'$x\,[\mathrm{n}]$')
ax.set_ylabel(r'$y\,[\mathrm{m}]$')
ax.set_title(r'Sun Earth Mars ($25000 M_E$) Orbit')
ax.grid(alpha=0.5)
ax.set_axisbelow(True)
ax.legend()

fig.tight_layout()
fig.savefig('./figures/7e_sem_orbit.png', dpi=300)