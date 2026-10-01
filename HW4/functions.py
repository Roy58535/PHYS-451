import numpy as np

# Problem 1 constants
g = 9.81 # Gravitational acceleration constant, [ms^-2]
L_1 = 2 # Simple undamped undriven pendulum length, P1 [m]
m_1 = 3 # Bob mass, P1 [kg]
omega0_1 = np.sqrt(g / L_1) # Angular frequency, P1 [rad/s]

# Problem 2 constants
m_2 = 5 # Bob mass, P2 [kg]
b_2 = 1 # Linear drag coefficient, P2 [kg/s]
L_2 = 4.9 # Pendulum length, P2 [m] 

# Problem 3 constants
F_0_3 = 20 # Driving force amplitude, P3 [N]
omega_d_3 = 1 # Driving force angular frequency, P3 [rad/s]

# Problem 4 constants
beta_4 = 3 * np.pi / 4 # Linear drag coefficient, defined as beta = b/2m, P4 [s^-1]
omega_0_4 = 3 * np.pi # Intrinsic angular frequency, P4 [rad/s]
omega_d_4 = 2 * np.pi # Driving angular frequency, P4 [rad/s]

colors = ['mediumturquoise', 'hotpink', 'coral', 'limegreen', 'gold', 'navy']

def sp(t:float, s:tuple) -> list:
    """Returns the time derivatives of a simple pendulum [dtheta/dt, domega/dt]
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[theta, omega]``, where ``theta`` is angle [rad] and ``omega`` is angular velocity [rad/s].
        Returns:
            [float, float]: ``[dtheta/dt, domega/dt]`` where dtheta/dt is the angular velocity [rad/s] and domega/dt is the acceleration [rad/s^2].
    """
    theta, omega = s
    # d^2theta/dt^2 = -g / L * sin(theta)
    # g = 9.81 # Gravitational acceleration constant, [ms^-2]
    # L_1 = 2 # Simple undamped undriven pendulum length, P1 [m]
    return [omega, -g / L_1 * np.sin(theta)]

def dp(t:float, s:tuple) -> list:
    """Returns the time derivatives of a linearly damped pendulum [dtheta/dt, domega/dt]
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[theta, omega]``, where ``theta`` is angle [rad] and ``omega`` is angular velocity [rad/s].
        Returns:
            [float, float]: ``[dtheta/dt, domega/dt]`` where dtheta/dt is the angular velocity [rad/s] and domega/dt is the acceleration [rad/s^2].
    """
    theta, omega = s
    # d^2theta/dt^2 = -g / L * sin(theta) - b / mL^2 * dtheta/dt
    # m_2 = 5 # Bob mass, P2 [kg]
    # b_2 = 1 # Linear drag coefficient, P2 [kg/s]
    # L_2 = 4.9 # Pendulum length, P2 [m] 
    return [omega, -g / L_2 * np.sin(theta) - b_2 / (m_2) * omega]

def ddp(t:float, s:tuple) -> list:
    """Returns the time derivatives of a damped driven pendulum [dtheta/dt, domega/dt]
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[theta, omega]``, where ``theta`` is angle [rad] and ``omega`` is angular velocity [rad/s].
        Returns:
            [float, float]: ``[dtheta/dt, domega/dt]`` where dtheta/dt is the angular velocity [rad/s] and domega/dt is the acceleration [rad/s^2].
    """
    theta, omega = s
    # d^2theta/dt^2 = -g / L * sin(theta) - b / mL^2 * dtheta/dt
    # m_2 = 5 # Bob mass, P2 [kg]
    # b_2 = 1 # Linear drag coefficient, P2 [Nms/rad]
    # L_2 = 4.9 # Pendulum length, P2 [m] 
    # F_0_3 = 20 # Driving force amplitude, P3 [N]
    # omega_d_3 = 1 # Driving force angular frequency, P3 [rad/s]
    lindrag = - b_2 / (m_2) * omega
    fdrive = F_0_3 / (m_2 * L_2 ** 2) * np.cos(omega_d_3 * t)
    return [omega, -g / L_2 * np.sin(theta) + lindrag + fdrive]

def ddp_var(t:float, s:tuple, gamma:float) -> list:
    """Returns the time derivatives of a damped driven pendulum with variable driving force strength [dtheta/dt, domega/dt]
        Args:
            t (float): current time [s].
            s (tuple): current state vector ``[theta, omega]``, where ``theta`` is angle [rad] and ``omega`` is angular velocity [rad/s].
            gamma (float): the control parameter of driving force strength.
        Returns:
            [float, float]: ``[dtheta/dt, domega/dt]`` where dtheta/dt is the angular velocity [rad/s] and domega/dt is the acceleration [rad/s^2].
    """
    # beta_4 = 3 * np.pi / 4 # Linear drag coefficient, defined as beta = b/2m, P4 [s^-1]
    # omega_0_4 = 3 * np.pi # Intrinsic angular frequency, P4 [rad/s]
    # omega_d_4 = 2 * np.pi # Driving angular frequency, P4 [rad/s]
    # fdrive = omega_0&^2 * gamma * cos(omega_d t)
    # fdrag = 2 * beta * omega
    theta, omega = s
    lindrag = 2 * beta_4 * omega
    fdrive = omega_0_4 ** 2 * gamma * np.cos(omega_d_4 * t)
    return [omega, -omega_0_4 ** 2 * np.sin(theta) - lindrag + fdrive]
