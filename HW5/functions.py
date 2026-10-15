import numpy as np
from scipy.integrate import solve_ivp

# Problem 1
om_d = 2 * np.pi # Driving frequency [rad/s]
om_0 = 3 * np.pi # Intrinsic frequency [rad/s]
beta = 3 / 4 * np.pi # Linear drag coefficient [s^-1]

# Problem 2
G = 6.6743e-11 # Gravitational constant [m^3kg^-1s^-2]
m_sun = 2e30 # Sun mass [kg]
m_earth = 6e24 # Earth mass [kg]
AU = 150000e6 # Earth-Sun distance (or astronomical unit) [m]
yr = 31_556_952 # 1 year in seconds [s]
sp = 2 * np.pi * AU / yr # Linear speed of Earth orbit [m/s]

# Problem 5
m_moon = 7.35e22 # Moon mass [kg]
r_me = 3.8e8 # Earth-Moon distance [m]

# Problem 7
m_mars = 6.4e23 # Mars mass [kg]
pe_mars = 207e9 # Mars PE [m]
vmax_mars = 26.5e3 # Mars max linear velocity [m/s]
v_earth = 29866 # Earth linear velocity [m/s]
cm_sem = 516238 # Sun-Earth-Mars center of mass (from the Sun) [m]

def ddp(t:float, s:tuple, gamma:float, omega_0:float, beta:float, omega_d:float) -> list:
    """Returns the time derivatives of a damped driven pendulum
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[theta, omega]``, where ``theta`` is angle [rad] and ``omega`` is angular velocity [rad/s].
            gamma (float): the control parameter of driving force strength.
            omega_0 (float): the intrinsic frequency [rad/s].
            beta (float): linear drag coefficient [s^-1].
            omega_d (float): driving frequency [rad/s].
        Returns:
            [float, float]: ``[dtheta/dt, domega/dt]`` where dtheta/dt is the angular velocity [rad/s] and domega/dt is the acceleration [rad/s^2].
    """
    theta, omega = s
    lindrag = 2 * beta * omega
    fdrive = omega_0 ** 2 * gamma * np.cos(omega_d * t)
    return [omega, -omega_0 ** 2 * np.sin(theta) - lindrag + fdrive]


def period_sample(gamma: float, Nsample: int, tsample:float, omega_0:float, beta:float, omega_d:float, tf:float, ret_omega:bool) -> np.ndarray:
    """Returns angles or angular velocities sampled by fundamental periods
        Args:
            gamma (float): the control parameter of driving force strength.
            Nsample (int): number of sample points.
            tsample (float): the start time of sampling [s].
            omega_0 (float): the intrinsic frequency [rad/s].
            beta (float): linear drag coefficient [s^-1].
            omega_d (float): driving frequency [rad/s].
            tf (float): the ending time of integration [s].
            ret_omega (bool): samples angular velocity (True) or angles (False).
        Returns:
            A series of angles ``theta`` or angular velocities ``omega`` sampled with interval ``T``.
    """
    T = 2 * np.pi / omega_d
    
    s_i = [1e-6, 0]
    t_span = (0, tf)
    t_eval = tsample + T * np.arange(Nsample)
    t_eval = t_eval[t_eval <= tf]
    sol = solve_ivp(ddp, t_span, s_i, args=(gamma, omega_0, beta, omega_d), t_eval=t_eval, rtol=1e-8, atol=1e-12)
    
    if ret_omega:
        return sol.y[1]
    else:
        # Normalize the angle to the range ``[-pi, pi]``
        return (sol.y[0] + np.pi) % (2 * np.pi) - np.pi

def grav_s_e(t:float, s:tuple) -> list:
    """Returns the time derivatives of the Earth's movement under the Sun's gravity.
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[r, v]``, where ``r`` is position [m] and ``v`` is velocity [m/s].
        Returns:
            [float, float]: ``[dr/dt, dv/dt]`` where dr/dt is the velocity [m/s] and dv/dt is the acceleration [m/s^2].
    """
    rx, ry, vx, vy = s
    # G = 6.6743e-10 # Gravitational constant [m^3kg^-1s^-2]
    # m_sun = 2e30 # Sun mass [kg]
    # m_earth = 6e24 # Earth mass [kg]
    # AU = 150000e6 # Earth-Sun distance (or astronomical unit) [m]
    r = np.sqrt(rx ** 2 + ry ** 2)
    ax = -rx * G * m_sun / (r ** 3)
    ay = -ry * G * m_sun / (r ** 3)
    return [vx, vy, ax, ay]

def grav_n_body(t:float, s:tuple, masses:list) -> list:
    """Returns the time derivatives of n bodies moving under their mutual gravity.
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[rx1, ry1, vx1, vy1, rx2, ry2, vx2, vy2, ...]``, where ``rx`` and ``ry`` are position components of the bodies [m] and ``vx`` and ``vy`` are velocity components [m/s] of the bodies.
            masses (list): masses of the bodies [kg], in the same order as the state vector.
        Returns:
            list: ``[vx1, vy1, ax1, ay1, vx2, vy2, ax2, ay2, ...]`` where vx and vy are velocity components [m/s] and ax and ay are acceleration components [m/s^2].
    """

    # G = 6.6743e-10 # Gravitational constant [m^3kg^-1s^-2]
    
    ret = []
    n = len(masses)
    for j in range(n):
        # Extract current body's position components and initialize its total acceleration
        rx = s[4 * j]
        ry = s[4 * j + 1]
        ax = 0
        ay = 0
        for k in range(n):
            if k != j:
                # Skipping the body j itself, add acceleration contributions from all other bodies to get total acceleration.
                c = G * masses[k] / (((s[4 * k] - rx) ** 2 + (s[4 * k + 1] - ry) ** 2) ** 1.5)
                ax += c * (s[4 * k] - rx)
                ay += c * (s[4 * k + 1] - ry)
        # Append time derivatives to the return list, preserving order.
        ret.extend([s[4 * j + 2], s[4 * j + 3], ax, ay])
    return ret