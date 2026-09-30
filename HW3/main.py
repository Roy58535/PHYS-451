import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

plt.rcParams['text.usetex'] = True

m1 = 5 # Mass from Problem 1, [kg]
k1 = 10 # Spring constant from Problem 1, [Nm]
omega1 = (k1 / m1) ** 0.5 # Angular frequency of the SHO from Problem 1 [s^-1]
b2 = 1 # Linear damping force coefficient in Problem 2 [kgm/s]
b3 = 15 # Linear damping force coefficient in Problem 3 [kgm/s]
f0 = 10 # Driving force amplitude in Problem 4 [N]
omegad = 4 # Driving force angular frequency in Problem 4 [rad/s]

def sho(t:float, s:tuple) -> list:
    """Returns the time derivatives of the simple harmonic oscillator in Problem 1.
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[x, v]``, where ``x`` is position [m] and ``v`` is velocity [m/s].
        Returns:
            [float, float]: ``[dx/dt, dv/dt]`` where dx/dt is the velocity [m/s] and dv/dt is the acceleration [m/s^2].
    """

    x, v = s
    # dx/dt = v
    # dv/dt = -k/m * x
    # m1 = 5 # Mass from Problem 1, [kg]
    # k1 = 10 # Spring constant from Problem 1, [kg]
    return [v, -k1 / m1 * x]

def e_sho(x:float, v:float) -> float:
    """Calculates the total mechanical energy for the SHO in Problem 1.
        Args:
            x (float): current position [m].
            v (float): current velocity [m/s].
        Returns:
            float: total mechanical energy [J].
    """

    # m1 = 5 # Mass from Problem 1, [kg]
    # k1 = 10 # Spring constant from Problem 1, [kg]
    # E = 1/2 mv^2 + 1/2 kx^2
    return 0.5 * m1 * v ** 2 + 0.5 * k1 * x ** 2

def dho(t:float, s:tuple, b:float) -> list:
    """Returns the time derivatives of the damped harmonic oscillator given the linear drag coefficient.
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[x, v]``, where ``x`` is position [m] and ``v`` is velocity [m/s].
            b (float): linear drag coefficient [Nm^-1 s]
        Returns:
            [float, float]: ``[dx/dt, dv/dt]`` where dx/dt is the velocity [m/s] and dv/dt is the acceleration [m/s^2].
    """

    x, v = s
    # dx/dt = v
    # dv/dt = -kx/m - bv/m
    # m1 = 5 # Mass from Problem 1, [kg]
    # k1 = 10 # Spring constant from Problem 1, [kg]
    return [v, -k1 / m1 * x - b / m1 * v]

def ddho(t:float, s:tuple) -> list:
    """Returns the time derivatives of the driven damped harmonic oscillator in Problem 4.
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[x, v]``, where ``x`` is position [m] and ``v`` is velocity [m/s].
        Returns:
            [float, float]: ``[dx/dt, dv/dt]`` where dx/dt is the velocity [m/s] and dv/dt is the acceleration [m/s^2].
    """

    # Use the previous Problem 2 acceleration as a basis, add the driving force to it.
    # m1 = 5 # Mass from Problem 1, [kg]
    # b2 = 1 # Linear drag coefficient [N m^-1 s]
    dho_a = dho(t, s, b2)
    dho_a[1] += fext(t, 4) / m1
    return dho_a

def fext(t: float, omegad:float) -> float:
    """Returns the external force in Problem 4.
        Args:
            t (float): current time [s].
        Returns:
            float: ``[F_ext]``, the external force [N].
    """
    
    # f0 = 10 # Driving force amplitude in Problem 4 [N]
    # F_ext = F_0cos(omega_d * t)
    return f0 * np.cos(omegad * t)

def ddho_variable(t:float, s:tuple, omegad:float) -> list:
    """Returns the time derivatives of the driven damped harmonic oscillator in Problem 4.
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[x, v]``, where ``x`` is position [m] and ``v`` is velocity [m/s].
        Returns:
            [float, float]: ``[dx/dt, dv/dt]`` where dx/dt is the velocity [m/s] and dv/dt is the acceleration [m/s^2].
    """

    # Use the previous Problem 2 acceleration as a basis, add the driving force to it.
    # m1 = 5 # Mass from Problem 1, [kg]
    dho_a = dho(t, s, b2)
    dho_a[1] += fext(t, omegad) / m1
    return dho_a


# Problem 1 ---------------------------------#
s_i = [1, 0]
t_span = (0, 20)
t_eval = np.linspace(0, 20, 1001)
sol = solve_ivp(sho, t_span, s_i, t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))

ax[0].plot(sol.t, sol.y[0], color='hotpink', linewidth=1, label='position')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[0].set_title(r'Position $x(t)$')

ax[1].plot(sol.t, sol.y[1], color='mediumturquoise', linewidth=1, label='velocity')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax[1].set_title(r'Velocity $v(t)$')

fig.tight_layout()
fig.legend()
fig.savefig('./figures/1_sho.png', dpi=300)


fig, ax = plt.subplots()
e = e_sho(sol.y[0], sol.y[1])

ax.plot(sol.t, e, color='coral', linewidth=1, label='energy')
ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$E\,[\mathrm{J}]$')
ax.set_title(r'Total mechanical energy $E(t)$')

fig.tight_layout()
fig.legend()
fig.savefig('./figures/1_E.png', dpi=300)

x_norm = sol.y[0]
v_norm = sol.y[1] / omega1

fig, ax = plt.subplots(figsize=(5,5))

ax.plot(x_norm, v_norm, color='coral', linewidth=1)
ax.set_xlabel(r'$x\,[\mathrm{m}]$')
ax.set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax.set_title(r'Phase space plot $v$ vs $x$')

fig.tight_layout()
fig.savefig('./figures/1_phase.png', dpi=300)


# Problem 2 -----------------------------------------#

s_i = [1, 0]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 1001)
sol = solve_ivp(dho, t_span, s_i, t_eval=t_eval, args=(b2,), rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))

ax[0].plot(sol.t, sol.y[0], color='hotpink', linewidth=1, label='position')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[0].set_title(r'Position $x(t)$')

ax[1].plot(sol.t, sol.y[1], color='mediumturquoise', linewidth=1, label='velocity')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax[1].set_title(r'Velocity $v(t)$')

fig.tight_layout()
fig.legend()
fig.savefig('./figures/2_dho.png', dpi=300)

x_norm = sol.y[0]
v_norm = sol.y[1] / omega1

fig, ax = plt.subplots(figsize=(5,5))

ax.plot(x_norm, v_norm, color='coral', linewidth=1)
ax.set_xlabel(r'$x\,[\mathrm{m}]$')
ax.set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax.set_title(r'Phase space plot $v$ vs $x$')

fig.tight_layout()
fig.savefig('./figures/2_phase.png', dpi=300)

# Problem 3 -----------------------------------------#

s_i = [1, 0]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 1001)
sol = solve_ivp(dho, t_span, s_i, t_eval=t_eval, args=(b3,), rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))

ax[0].plot(sol.t, sol.y[0], color='hotpink', linewidth=1, label='position')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[0].set_title(r'Position $x(t)$')

ax[1].plot(sol.t, sol.y[1], color='mediumturquoise', linewidth=1, label='velocity')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax[1].set_title(r'Velocity $v(t)$')

fig.tight_layout()
fig.legend()
fig.savefig('./figures/3_dho.png', dpi=300)

x_norm = sol.y[0]
v_norm = sol.y[1] / omega1

fig, ax = plt.subplots(figsize=(5,5))

ax.plot(x_norm, v_norm, color='coral', linewidth=1)
ax.set_xlabel(r'$x\,[\mathrm{m}]$')
ax.set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax.set_title(r'Phase space plot $v$ vs $x$')

fig.tight_layout()
fig.savefig('./figures/3_phase.png', dpi=300)

# Problem 4 -----------------------------------------#

s_i1 = [1, 0]
s_i2 = [1, -2]
s_i3 = [-2, -2]
t_span = (0, 100)
t_eval = np.linspace(0, 100, 5001)

sol1 = solve_ivp(ddho, t_span, s_i1, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol2 = solve_ivp(ddho, t_span, s_i2, t_eval=t_eval, rtol=1e-8, atol=1e-12)
sol3 = solve_ivp(ddho, t_span, s_i3, t_eval=t_eval, rtol=1e-8, atol=1e-12)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(sol1.t, sol1.y[0], color='mediumturquoise', linewidth=1, label=r'$r_0 = 1\,\mathrm{m}, v_0 = 0\,\mathrm{m/s}$')
ax[0].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[0].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[0].set_title(r'Position $x(t)$ with initial condition 1')
ax[0].legend()

ax[1].plot(sol2.t, sol2.y[0], color='hotpink', linewidth=1, label=r'$r_0 = 1\,\mathrm{m}, v_0 = -2\,\mathrm{m/s}$')
ax[1].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[1].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[1].set_title(r'Position $x(t)$ with initial condition 2')
ax[1].legend()

ax[2].plot(sol3.t, sol3.y[0], color='coral', linewidth=1, label=r'$r_0 = -2\,\mathrm{m}, v_0 = -2\,\mathrm{m/s}$')
ax[2].set_xlabel(r'$t\,[\mathrm{s}]$')
ax[2].set_ylabel(r'$x\,[\mathrm{m}]$')
ax[2].set_title(r'Position $x(t)$ with initial condition 3')
ax[2].legend()

fig.tight_layout()
fig.savefig('./figures/4_ddho_1.png', dpi=300)


plt.close('all')
f = fext(sol1.t, omegad)
fig, ax = plt.subplots()

ax.plot(sol1.t, sol1.y[0], color='mediumturquoise', linewidth=1, label=r'$r_0 = 1\,\mathrm{m}, v_0 = 0\,\mathrm{m/s}$')
ax.plot(sol2.t, sol2.y[0], color='hotpink', linewidth=1, label=r'$r_0 = 1\,\mathrm{m}, v_0 = -2\,\mathrm{m/s}$')
ax.plot(sol3.t, sol3.y[0], color='coral', linewidth=1, label=r'$r_0 = -2\,\mathrm{m}, v_0 = -2\,\mathrm{m/s}$')
# ax.plot(sol3.t, f, color='navy', linestyle='--', linewidth=1, label=r'$F_{ext} = F_0 \cos{\omega_d t} \,[\mathrm{N}]$')
ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$x\,[\mathrm{m}]$')
ax.set_ylim(-2.5, 2.5)
ax.set_title(r'Position $x(t)$ of all with external force')
ax.legend()

axf = ax.twinx()
axf.plot(sol3.t, f, color='navy', linewidth=1, alpha=0.5, label=r'$F_{ext}\,[\mathrm{N}]$')
axf.set_ylabel(r'$F_{ext}(t)$')
axf.tick_params(axis='y', labelcolor='navy')
axf.set_ylim(-100, 100)

axf.legend(loc='lower right')

fig.tight_layout()
# plt.show(block=True)
fig.savefig('./figures/4_ddho_all.png', dpi=300)

ax.set_xlim(95, 100)
fig.savefig('./figures/4_ddho_all_zoom.png', dpi=300)

x1 = sol1.y[0]
v1 = sol1.y[1]

fig, ax = plt.subplots()

points = np.column_stack((x1, v1))
segments = [points[index:index + 2] for index in range(len(points) - 1)]
line = LineCollection(
    segments,
    cmap='plasma',
    norm=Normalize(sol1.t.min(), sol1.t.max()),
    linewidth=1.5,
)
line.set_array(sol1.t[:-1])
ax.add_collection(line)
ax.autoscale()
fig.colorbar(line, ax=ax, label=r'$t\,[\mathrm{s}]$')

ax.set_xlabel(r'$x\,[\mathrm{m}]$')
ax.set_ylabel(r'$v\,[\mathrm{m/s}]$')
ax.set_title(r'Phase space plot $v$ vs $x$')

fig.tight_layout()
fig.savefig('./figures/4_phase_4a.png', dpi=300)

# Problem 5 ------------------------ #
omegad_list = [0.5, 1, 1.5, 2, 2.5]
s_i = [0, 1]
t_span = (0, 100)
t_eval = np.linspace(0, 100, 5001)
colors = ['hotpink', 'mediumturquoise', 'coral', 'limegreen', 'royalblue']

sols = []
for w in omegad_list:
    sols.append(solve_ivp(ddho_variable, t_span, s_i, t_eval=t_eval, args=(w,), rtol=1e-9, atol=1e-12))

plt.close('all')
fig, ax = plt.subplots()

for i in range(len(sols)):
    ax.plot(sols[i].t, sols[i].y[0], color=colors[i], linewidth=1, label=r'$\omega_d =\,$' + f'{omegad_list[i]}')

ax.set_xlabel(r'$t\,[\mathrm{s}]$')
ax.set_ylabel(r'$x\,[\mathrm{m}]$')
ax.set_title(r'Position $x(t)$ of all omegas')
ax.legend()

fig.tight_layout()
plt.show()

fig.savefig('./figures/5_ddho_1.png', dpi=300)

def get_amplitude(func, omega_d:float, tf:float, N:int) -> float:
    """Returns the steady-state amplitude of a DDHO given the driving angular frequency.
        Args:
            func: a function that has 3 parameters: t, s, omegad, where t is time, s is the state vector, and omegad is the driving angular frequency. Returns the timederivatives [dx/dt, dv/dt].
            omega_d (float): angular frequency of the driving force
            tf (float): integrating time. No less than 100. [s]
            N (int): number of evaluation points, evenly spaced from 100s to tf
    """
    # If tf is less than 100s, return a sentinel
    if tf < 100:
        return -np.inf

    # Use initial state x0=1, v0=0
    s_i = [1, 0]

    # Solve using solve_ivp
    t_span = (0, tf)
    t_eval = np.linspace(100, tf, N)
    sol = solve_ivp(func, t_span, s_i, t_eval=t_eval, args=(omega_d,), rtol=1e-6, atol=1e-9)

    # Calculate the index at 100s, where the measurement of amplitudes start
    start_idx = 0
    peaks = []
    prev = sol.y[1][start_idx]

    # Measure amplitudes from 100s and beyond
    for i in range(start_idx + 1, N):
        # If the velocity has opposite signs with the previous velocity, there is a local minimum/maximum in position. Add the position's absolute value as an amplitude measurement.
        if (sol.y[1][i] < 0) != (prev < 0):
            peaks.append(np.abs(sol.y[0][i]))
        prev = sol.y[1][i]

    # Average out the amplitudes
    return float(np.average(np.array(peaks)))

amp = []
for w in omegad_list:
    amp.append(get_amplitude(ddho_variable, w, 150, 1000))

fig, ax = plt.subplots()

ax.plot(omegad_list, amp, color='mediumturquoise', linewidth=1)
ax.set_xlabel(r'$\omega_d\,[\mathrm{rad}]$')
ax.set_ylabel(r'$A\,[\mathrm{m}]$')
ax.set_title('Amplitude vs omega_d')

fig.savefig('./figures/5_amplitude.png', dpi=300)
plt.show()

omegad_list = np.linspace(0.1, 4, 40)
amplitudes = []
for w in omegad_list:
    amplitudes.append(get_amplitude(ddho_variable, w, 150, 1000))

fig, ax = plt.subplots()

ax.plot(omegad_list, amplitudes, color='mediumturquoise', linewidth=1)
ax.set_xlabel(r'$\omega_d\,[\mathrm{rad}]$')
ax.set_ylabel(r'$A\,[\mathrm{m}]$')
ax.set_title(r'Amplitude vs $\omega_d$')

fig.savefig('./figures/5_amplitude_2.png', dpi=300)

omegad_list = np.linspace(0.1, 4, 4000)
amplitudes = []
for w in omegad_list:
    amplitudes.append(get_amplitude(ddho_variable, w, 150, 1000))


fig, ax = plt.subplots()

ax.plot(omegad_list, amplitudes, color='mediumturquoise', linewidth=1)
prev = amplitudes[0]
for i in range(1, len(amplitudes)):
    if amplitudes[i] < prev:
        print(f'The peak is {omegad_list[i - 1]}')
        ax.axvline(omegad_list[i - 1], color='hotpink', linewidth=1, linestyle='--', label=r'$\omega_d =\,$' + f'{omegad_list[i - 1]:3f}')
        break
    prev = amplitudes[i]

ax.set_xlabel(r'$\omega_d\,[\mathrm{rad}]$')
ax.set_ylabel(r'$A,\,[\mathrm{m}]$')
ax.set_title(r'Amplitude vs $\omega_d$')
ax.legend()

fig.savefig('./figures/5_amplitude_3.png', dpi=300)

ax.set_xlim(1.3, 1.55)
ax.set_ylim(6, 7.5)
ax.axvline(np.sqrt(2), color='coral', linewidth=1, linestyle='--', label=r'$\omega=\,$' + str(1.4142))
ax.legend()

fig.savefig('./figures/5_amplitude_4.png', dpi=300)