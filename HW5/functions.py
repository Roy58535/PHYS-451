import numpy as np
from scipy.integrate import solve_ivp

# Problem 1
om_d = 2 * np.pi # Driving frequency, P1 [rad/s]
om_0 = 3 * np.pi # Intrinsic frequency, P1 [rad/s]
beta = 3 / 4 * np.pi # Linear drag coefficient, P1 [s^-1]

def ddp(t:float, s:tuple, gamma:float, omega_0:float, beta:float, omega_d:float) -> list:
    """Returns the time derivatives of a damped driven pendulum [dtheta/dt, domega/dt]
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
    T = 2 * np.pi / omega_d
    
    s_i = [1e-6, 0]
    t_span = (0, tf)
    t_eval = tsample + T * np.arange(Nsample)
    t_eval = t_eval[t_eval <= tf]
    sol = solve_ivp(ddp, t_span, s_i, args=(gamma, omega_0, beta, omega_d), t_eval=t_eval, rtol=1e-8, atol=1e-12)
    
    if ret_omega:
        return sol.y[1]
    else:
        return (sol.y[0] + np.pi) % (2 * np.pi) - np.pi