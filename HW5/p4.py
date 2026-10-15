import functions as f
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

plt.rcParams['text.usetex'] = True

s_i_0 = [f.AU, 0, 0, f.sp]
t_span_0 = (0, 3 * f.yr)
t_eval_0 = np.linspace(0, 3 * f.yr, 30001)
sol_0 = solve_ivp(f.grav_s_e, t_span_0, s_i_0, t_eval=t_eval_0, rtol=1e-8, atol=1e-12, method='RK45')

s_i_a = [f.AU, 0, 0, f.sp + 1000]
t_span_a = (0, 3 * f.yr)
t_eval_a = np.linspace(0, 3 * f.yr, 30001)
sol_a = solve_ivp(f.grav_s_e, t_span_a, s_i_a, t_eval=t_eval_a, rtol=1e-8, atol=1e-12, method='RK45')

s_i_b = [f.AU, 0, 0, f.sp + 3000]
t_span_b = (0, 3 * f.yr)
t_eval_b = np.linspace(0, 3 * f.yr, 30001)
sol_b = solve_ivp(f.grav_s_e, t_span_b, s_i_b, t_eval=t_eval_b, rtol=1e-8, atol=1e-12, method='RK45')

s_i_c = [f.AU, 0, 0, f.sp + 10000]
t_span_c = (0, 12 * f.yr)
t_eval_c = np.linspace(0, 12 * f.yr, 30001)
sol_c = solve_ivp(f.grav_s_e, t_span_c, s_i_c, t_eval=t_eval_c, rtol=1e-8, atol=1e-12, method='RK45')

s_i_d = [f.AU, 0, 0, f.sp + 15000]
t_span_d = (0, 3 * f.yr)
t_eval_d = np.linspace(0, 3 * f.yr, 3001)
sol_d = solve_ivp(f.grav_s_e, t_span_d, s_i_d, t_eval=t_eval_0, rtol=1e-8, atol=1e-12, method='RK45')

th = np.linspace(0, 2 * np.pi, 1000)
chz_inner = [0.95 * f.AU * np.cos(th), 0.95 * f.AU * np.sin(th)]
chz_outer = [1.37 * f.AU * np.cos(th), 1.37 * f.AU * np.sin(th)]

fig, ax = plt.subplots(2, 2, figsize=(12, 12),)

ax[0][0].plot(sol_a.y[0], sol_a.y[1], color='hotpink', linewidth=1, label=r'$\Delta v = 1000\,[\mathrm{m/s}]$')
ax[0][0].set_xlim(-2.5e11, 2.5e11)
ax[0][0].set_ylim(-2.5e11, 2.5e11)

ax[0][1].plot(sol_b.y[0], sol_b.y[1], color='hotpink', linewidth=1, label=r'$\Delta v = 3000\,[\mathrm{m/s}]$')
ax[0][1].set_xlim(-2.5e11, 2.5e11)
ax[0][1].set_ylim(-2.5e11, 2.5e11)

ax[1][0].plot(sol_c.y[0], sol_c.y[1], color='hotpink', linewidth=1, label=r'$\Delta v = 10000\,[\mathrm{m/s}]$')
ax[1][0].set_xlim(-13e11, 3e11)
ax[1][0].set_ylim(-8e11, 8e11)

ax[1][1].plot(sol_d.y[0], sol_d.y[1], color='hotpink', linewidth=1, label=r'$\Delta v = 15000\,[\mathrm{m/s}]$')
ax[1][1].set_xlim(-16.5e11, 3.5e11)
ax[1][1].set_ylim(-3.5e11, 16.5e11)

for axis in ax.flat:
    axis.plot(sol_0.y[0], sol_0.y[1], color='mediumturquoise', linewidth=1, label='original')
    axis.plot(chz_inner[0], chz_inner[1], color='limegreen', linewidth=0.5, label=r'$R=0.95\,[\mathrm{AU}]$')
    axis.plot(chz_outer[0], chz_outer[1], color='limegreen', linewidth=0.5, label=r'$R=1.37\,[\mathrm{AU}]$')
    axis.fill(np.concatenate([chz_outer[0], chz_inner[0][::-1]]),
                np.concatenate([chz_outer[1], chz_inner[1][::-1]]),
                color='limegreen', alpha=0.3, linewidth=0)
    axis.scatter(0, 0, color='coral', marker='*')
    axis.text(3e9, 1e9, f'Sun', fontsize=12, ha='left', va='bottom', color='coral')
    axis.set_xlabel(r'$x\,[\mathrm{s}]$')
    axis.set_ylabel(r'$y\,[\mathrm{m}]$')
    axis.set_aspect('equal', adjustable='box')
    axis.grid(alpha=0.5)
    axis.set_axisbelow(True)
    axis.legend(loc='upper right')

fig.suptitle('Earth Trajectory with CHZ')
fig.tight_layout()
fig.savefig('./figures/4_chz.png', dpi=300)