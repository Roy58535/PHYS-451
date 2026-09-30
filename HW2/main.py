import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams['text.usetex'] = True

g = 9.81 # gravitational acceleration constant [m s^-2]
beta = 1.6 * 10 ** -4 # dry air STP [N s m^-2]
gamma = 0.25 # dry air STP [N s^2 m^-4]

d_oil = 1.5 * 10 ** -6 # diameter of the oil droplet [m]
b_oil = beta * d_oil # linear drag coefficient [N s m^-1]
m_oil = 4 / 3 * np.pi * (d_oil / 2) ** 3 * 840 # mass of the oil droplet [kg]

d_ball = 0.1 # diameter of cannon ball [m]
b_ball = gamma * d_ball ** 2 # quadratic drag coefficient[N s^2 m^-2]
m_ball = 10 # mass of cannon ball [kg]

def mp(accel, t0, tf, Dt, r0, v0):
    """Implements the midpoint method to numerically integrate the acceleration function to velocity and position functions.

    Args:
        accel: The acceleration function to integrate. Takes in 3 positional arguments v, x and t, where v and x are a 3-element numpy array
        t0: Start time [s]
        tf: End time [s]
        Dt: Time step [s]
        r0: Initial position. 3-element numpy array, each element representing r_x, r_y and r_z, all with unit [m]
        v0: Initial velocity. 3-element numpy array, each element representing v_x, v_y and v_Z, all with unit [m/s]
    
    Returns:
        A tuple (t_ret, r_ret, v_ret), where t_ret is a 1-D numpy array containing all timestamps, r_ret is a 2-D numpy array with each row being the position at t, v_ret is a 2-D numpy array with each row being the velocity at t.
    """

    t_ret = np.arange(t0, tf + Dt, step=Dt, dtype=np.float64) # Array of timestamps 

    # Remove the timestamp exceeding tf, taking float precision into account
    # t contains now precisely N + 1 data points
    if t_ret[-1] > tf + 1e-9:
        t_ret = t_ret[:-1]

    # Get total number of segments
    N = len(t_ret) - 1

    # Initialize r_ret
    r_ret = np.zeros((N + 1, 3), dtype=np.float64)
    r_ret[0] = r0

    # Initialize v_ret
    v_ret = np.zeros((N + 1, 3), dtype=np.float64)
    v_ret[0] = v0

    # Iterate over each t and apply the midpoint method
    for i in range(1, N + 1):
        # v(t + Δt) = v(t) + a(v(t), r(t), t) * Δt
        v_ret[i] = v_ret[i - 1] + accel(v_ret[i - 1], r_ret[i - 1], t_ret[i - 1]) * Dt
        # r(t + Δt) = r(t) + 1/2 * Dt * (v(t) + v(t + Δt))
        r_ret[i] = r_ret[i - 1] + 0.5 * Dt * (v_ret[i - 1] + v_ret[i])

    return (t_ret, r_ret, v_ret)

def grav(v, x, t):
    # g = 9.81 # gravitational acceleration constant [m s^-2]
    return np.array([0, 0, -g])

def lin_drag(v, x, t):
    # g = 9.81 # gravitational acceleration constant [m s^-2]
    # d_oil = 1.5 * 10 ** -6 # diameter of the oil droplet [m]
    # beta = 1.6 * 10 ** -4 # dry air STP [N s m^-2]
    # b_oil = beta * d_oil # linear drag coefficient [N s m^-1]
    # m_oil = 4 / 3 * np.pi * (d / 2) ** 3 * 840 # mass of the oil droplet [kg]
    return -b_oil / m_oil * v + np.array([0, 0, -g], dtype=np.float64)

def quad_drag(v, x, t):
    # g = 9.81 # gravitational acceleration constant [m s^-2]
    # gamma = 0.25 # dry air STP [N s^2 m^-4]
    # d_ball = 0.1 # diameter of cannon ball [m]
    # b_ball = gamma * d_ball ** 2 # quadratic drag coefficient [N s^2 m^-2]
    # m_ball = 10 # mass of cannon ball [kg]
    v_mag = np.linalg.norm(v)
    a_x = -b_ball / m_ball * v_mag * v[0]
    a_y = -b_ball / m_ball * v_mag * v[1]
    a_z = -b_ball / m_ball * v_mag * v[2] - g
    return np.array([a_x, a_y, a_z])

# Question 1 ---------------------------------------------------- #

# print(mp(a1, 0, 1.642, 0.01642, [0, 0, 5], [1, 2, 5]))
t, r, v = mp(grav, 0.0, 1.642, 0.01642, [0, 0, 5], [1, 2, 5])
v_a = np.column_stack((np.full(len(v), 1), np.full(len(v), 2), -g * t + 5))
r_a = np.column_stack((t, 2 * t, -0.5 * g * t ** 2 + 5 * t + 5))

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(t, r[:, 0], color='coral', label='midpoint')
ax[0].plot(t, r_a[:, 0], color='indianred', label='analytical', linestyle='--')
ax[0].set_title(r'$r_x(t)$')
ax[0].set_xlabel(r'$t$')
ax[0].set_ylabel(r'$r_x$')
ax[0].legend()

ax[1].plot(t, r[:, 1], color='mediumturquoise', label='midpoint')
ax[1].plot(t, r_a[:, 1], color='springgreen', label='analytical', linestyle='--')
ax[1].set_title(r'$r_y(t)$')
ax[1].set_xlabel(r'$t$')
ax[1].set_ylabel(r'$r_y$')
ax[1].legend()

ax[2].plot(t, r[:, 2], color='violet', label='midpoint')
ax[2].plot(t, r_a[:, 2], color='mediumpurple', label='analytical', linestyle='--')
ax[2].set_title(r'$r_z(t)$')
ax[2].set_xlabel(r'$t$')
ax[2].set_ylabel(r'$r_z$')
ax[2].legend()

fig.suptitle('r(t) in x, y and z, Free Fall')

plt.tight_layout()
plt.savefig('./figures/1_pos.png', dpi=300)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(t, v[:, 0], color='coral', label='midpoint')
ax[0].plot(t, v_a[:, 0], color='indianred', label='analytical', linestyle='--')
ax[0].set_title(r'$v_x(t)$')
ax[0].set_xlabel(r'$t$')
ax[0].set_ylabel(r'$v_x$')
ax[0].legend()

ax[1].plot(t, v[:, 1], color='mediumturquoise', label='midpoint')
ax[1].plot(t, v_a[:, 1], color='springgreen', label='analytical', linestyle='--')
ax[1].set_title(r'$v_y(t)$')
ax[1].set_xlabel(r'$t$')
ax[1].set_ylabel(r'$v_y$')
ax[1].legend()

ax[2].plot(t, v[:, 2], color='violet', label='midpoint')
ax[2].plot(t, v_a[:, 2], color='mediumpurple', label='analytical', linestyle='--')
ax[2].set_title(r'$v_z(t)$')
ax[2].set_xlabel(r'$t$')
ax[2].set_ylabel(r'$v_z$')
ax[2].legend()

fig.suptitle('v(t) in x, y and z, Free Fall')

plt.tight_layout()
plt.savefig('./figures/1_vel.png', dpi=300)


#-----------Question 2--------------#
plt.cla()

t, r, v = mp(lin_drag, 0.0, 0.00005, 0.000001, [0, 0, 10], [0, 0, 0])
v_a = np.column_stack((np.zeros(len(t)), np.zeros(len(t)), - m_oil * g / b_oil * (1 - np.exp(- b_oil / m_oil * t))))
r_a = np.column_stack((
    np.zeros(len(t)), 
    np.zeros(len(t)),
    10 - m_oil * g / b_oil * t + m_oil ** 2 * g / b_oil ** 2 * (1 - np.exp(-b_oil * t / m_oil))
))

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(t, r[:, 0], color='coral', label='midpoint')
ax[0].plot(t, r_a[:, 0], color='indianred', label='analytical', linestyle='--')
ax[0].set_title(r'$r_x(t)$')
ax[0].set_xlabel(r'$t$')
ax[0].set_ylabel(r'$r_x$')
ax[0].legend()

ax[1].plot(t, r[:, 1], color='mediumturquoise', label='midpoint')
ax[1].plot(t, r_a[:, 1], color='springgreen', label='analytical', linestyle='--')
ax[1].set_title(r'$r_y(t)$')
ax[1].set_xlabel(r'$t$')
ax[1].set_ylabel(r'$r_y$')
ax[1].legend()

ax[2].plot(t, r[:, 2], color='violet', label='midpoint')
ax[2].plot(t, r_a[:, 2], color='mediumpurple', label='analytical', linestyle='--')
ax[2].set_title(r'$r_z(t)$')
ax[2].set_xlabel(r'$t$')
ax[2].set_ylabel(r'$r_z$')
ax[2].legend()
fig.suptitle('r(t) in x, y and z, Free Fall Linear')

plt.tight_layout()
plt.savefig('./figures/2_pos.png', dpi=300)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))

ax[0].plot(t, v[:, 0], color='coral', label='midpoint')
ax[0].plot(t, v_a[:, 0], color='indianred', label='analytical', linestyle='--')
ax[0].set_title(r'$v_x(t)$')
ax[0].set_xlabel(r'$t$')
ax[0].set_ylabel(r'$v_x$')
ax[0].legend()

ax[1].plot(t, v[:, 1], color='mediumturquoise', label='midpoint')
ax[1].plot(t, v_a[:, 1], color='springgreen', label='analytical', linestyle='--')
ax[1].set_title(r'$v_y(t)$')
ax[1].set_xlabel(r'$t$')
ax[1].set_ylabel(r'$v_y$')
ax[1].legend()

ax[2].plot(t, v[:, 2], color='violet', label='midpoint')
ax[2].plot(t, v_a[:, 2], color='mediumpurple', label='analytical', linestyle='--')
ax[2].set_title(r'$v_z(t)$')
ax[2].set_xlabel(r'$t$')
ax[2].set_ylabel(r'$v_z$')
ax[2].legend()

fig.suptitle('v(t) in x, y and z, Free Fall Linear')

plt.tight_layout()
plt.savefig('./figures/2_vel.png', dpi=300)

# Question 3 --------------------------#
theta = np.linspace(0, np.pi / 2, 1000)
r_theta = []
for th in theta:
    v0 = 500 * np.array([np.cos(th), 0, np.sin(th)])
    t, r, v = mp(grav, 0, 300, 0.01, [0, 0, 0], v0)
    for i in range(1, len(t)):
        if r[i][2] <= 0.0:
            r_theta.append(r[i][0])
            break
r_theta_a = 500 ** 2 / g * np.sin(2 * theta)

fig, ax = plt.subplots()

ax.plot(theta, r_theta, color='mediumturquoise', label='numerical')
ax.plot(theta, r_theta_a, color='coral', label='analytical', linestyle='--')
ax.set_xlabel(r'$\theta$')
ax.set_ylabel(r'$R$')
ax.set_xticks(
    [0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2],
    [r'$0$', r'$\frac{\pi}{8}$', r'$\frac{\pi}{4}$', r'$\frac{3\pi}{8}$', r'$\frac{\pi}{2}$'],
)
ax.legend()

fig.suptitle(r'$R(\theta)$ of the cannon ball')

plt.tight_layout()
plt.savefig('./figures/3_range.png', dpi=300)

theta = np.linspace(0, np.pi / 2, 1000)
r_theta = []
for th in theta:
    v0 = 500 * np.array([np.cos(th), 0, np.sin(th)])
    t, r, v = mp(quad_drag, 0, 120, 0.01, [0, 0, 0], v0)
    for i in range(1, len(t)):
        if r[i][2] <= 0.0:
            r_theta.append(r[i][0])
            break

fig, ax = plt.subplots()

ax.plot(theta, r_theta, color='mediumturquoise', label='numerical')
ax.set_xlabel(r'$\theta$')
ax.set_ylabel(r'$R$')
ax.set_xticks(
    [0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2],
    [r'$0$', r'$\frac{\pi}{8}$', r'$\frac{\pi}{4}$', r'$\frac{3\pi}{8}$', r'$\frac{\pi}{2}$'],
)
ax.legend()

fig.suptitle(r'$R(\theta)$ of the cannon ball with quadratic drag')

plt.tight_layout()
plt.savefig('./figures/3_range_drag.png', dpi=300)
