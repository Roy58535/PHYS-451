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

for i in range(1000, len(sol_a.t)):
    if np.abs(sol_a.y[0][i] - f.AU) < 50000:
        print(f'A Time: {sol_a.t[i] / 3600 / 24 / 365}')

for i in range(1000, len(sol_b.t)):
    if np.abs(sol_b.y[0][i] - f.AU) < 50000:
        print(f'B Time: {sol_b.t[i] / 3600 / 24 / 365}')

for i in range(1000, len(sol_c.t)):
    if np.abs(sol_c.y[0][i] - f.AU) < 100000:
        print(f'C Time: {sol_c.t[i] / 3600 / 24 / 365}')

fig, ax = plt.subplots(2, 2, figsize=(12, 12))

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
    axis.scatter(0, 0, color='coral', marker='*')
    axis.text(3e9, 1e9, f'Sun', fontsize=12, ha='left', va='bottom', color='coral')
    axis.set_xlabel(r'$x\,[\mathrm{s}]$')
    axis.set_ylabel(r'$y\,[\mathrm{m}]$')
    axis.set_aspect('equal', adjustable='box')
    axis.grid(alpha=0.5)
    axis.set_axisbelow(True)
    axis.legend()

fig.suptitle('Earth Trajectory')
fig.tight_layout()
fig.savefig('./figures/3abcd_e_traj.png', dpi=300)