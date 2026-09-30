import numpy as np
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker

def euler1(func, t0, tf, Dt, x0):
    '''Implements the Euler Method for solving a first-order differential equation of the form dx/dt = f(t)

    Args:
        func: The function f(t)
        t0: Start time [s]
        tf: End time [s]
        Dt: Time step [s]
        x0: Initial value, x(t0)

    Returns:
        tuple: Returns a 2-element tuple (t, x). t is a numpy array consisting of all timestamps while x is the corresponding x value at t. 
    '''
    
    N = int((tf - t0) / Dt) # Number of steps, rounds down from float division
    t = np.arange(t0, tf + Dt, step=Dt, dtype=float) # Array of timestamps 

    # Remove the timestamp exceeding tf, taking float precision into account
    # t contains now precisely N + 1 data points
    if t[-1] > tf + 1e-9:
        t = t[:-1]

    # Initalize the array of x with N + 1 points
    x = np.zeros(N + 1)
    x[0] = x0

    # Iterate over x and apply Euler's Method
    for i in range(1, N + 1):
        # x(t + Δt) = x(t) + f(t)Δt
        x[i] = x[i - 1] + Dt * func(t[i - 1])

    return (t, x) # Return as a tuple

# def euler1(func, t0, tf, Dt, x0):
#     '''Implements the Generalized Euler Method for solving a first-order differential equation of the form dx/dt = f(x, t)

#     Args:
#         func: The function f(t)
#         t0: Start time [s]
#         tf: End time [s]
#         Dt: Time step [s]
#         x0: Initial value, x(t0)

#     Returns:
#         tuple: Returns a 2-element tuple (t, x). t is a numpy array consisting of all timestamps while x is the corresponding x value at t. 
#     '''

#     N = int((tf - t0) / Dt) # Number of steps, rounds down from float division
#     t = np.arange(t0, tf + Dt, step=Dt, dtype=float) # Array of timestamps 

#     # Remove the timestamp exceeding tf, taking float precision into account
#     # t contains now precisely N + 1 data points
#     if t[-1] > tf + 1e-9:
#         t = t[:-1]

#     # Initalize the array of x with N + 1 points
#     x = np.zeros(N + 1)
#     x[0] = x0

#     # Iterate over x and apply Generalized Euler Method
#     for i in range(1, N + 1):
#         # x(t + Δt) = x(t) + f(x(t), t)Δt
#         x[i] = x[i - 1] + Dt * func(x[i - 1], t[i - 1])

#     return (t, x) # Return as a tuple

def euler2(func, t0, tf, Dt, x0, v0):
    '''Implements the Second Order Euler Method for solving a second-order differential equation of the form d^2x/dt^2 = a(x, t)
    
        Args:
            func: The second order differential equation a(t)
            t0: Start time [s]
            tf: End time [s]
            Dt: Time step [s]
            x0: Initial value of x
            v0: Initial value of v
    
        Returns:
            tuple: Returns a 3-element tuple (t, x, v). t is a numpy array consisting of all time. x is the corresponding x value at t. v is the corresponding v value at t.
        '''
    
    N = int((tf - t0) / Dt) # Number of steps, rounds down from float division
    t = np.arange(t0, tf + Dt, step=Dt, dtype=float) # Array of timestamps 

    # Remove the timestamp exceeding tf, taking float precision into account
    # t contains now precisely N + 1 data points
    if t[-1] > tf + 1e-9:
        t = t[:-1]

    # Initalize the array of x with N + 1 points
    x = np.zeros(N + 1)
    x[0] = x0

    # Initalize the array of v with N + 1 points
    v = np.zeros(N + 1)
    v[0] = v0

    # Iterate over x and apply Second Order Euler's Method
    for i in range(1, N + 1):
        # v(t + Δt) = v(t) + a(x(t), t)Δt
        v[i] = v[i - 1] + func(x[i - 1], t[i - 1]) * Dt
        # x(t + Δt) = x(t) + v(t)Δt
        x[i] = x[i - 1] + v[i - 1] * Dt

    return (t, x, v) # Return as a tuple

def verlet(func, t0, tf, Dt, x0, v0):
    '''Implements the Verlet Method for solving a second-order differential equation of the form d^2x/dt^2 = func(x, t)
    
        Args:
            func: The second order differential equation f(t)
            t0: Start time [s]
            tf: End time [s]
            Dt: Time step [s]
            x0: Initial value of x
            v0: Initial value of v
    
        Returns:
            tuple: Returns a 3-element tuple (t, x, v). t is a numpy array consisting of all time. x is the corresponding x value at t. v is the corresponding v value at t.
        '''
    
    N = int((tf - t0) / Dt) # Number of steps, rounds down from float division
    t = np.arange(t0, tf + Dt, step=Dt, dtype=float) # Array of timestamps 

    # Remove the timestamp exceeding tf, taking float precision into account
    # t contains now precisely N + 1 data points
    if t[-1] > tf + 1e-9:
        t = t[:-1]

    # Initalize the array of x with N + 1 points
    x = np.zeros(N + 1)
    x[0] = x0

    # Initalize the array of v with N + 1 points
    v = np.zeros(N + 1)
    v[0] = v0

    # Iterate over x and v and apply the Verlet Method
    for i in range(1, N + 1):
        # x(t + Δt) = x(t) + v(t)Δt + 1/2 * a(x(t), t)Δt^2
        x[i] = x[i - 1] + v[i - 1] * Dt + 0.5 * func(x[i - 1], t[i - 1]) * (Dt ** 2)
        # v(t + Δt) = v(t) + 1/2 * (a(x(t), t) + a(x(t + Δt), t + Δt))Δt^2
        v[i] = v[i - 1] + 0.5 * (func(x[i - 1], t[i - 1]) + func(x[i], t[i])) * Dt

    return (t, x, v) # Return as a tuple

def f(t):
    return np.log(t)

def f2(x, t):
    return x

def f3(x, t):
    return x * t

def f4(x, t):
    return -x

def x(t):
    return t * np.log(t) - t + 1

def x2(t):
    return np.exp(t)

def x3(t):
    return np.exp(t ** 2 / 2)

def main():
    # # Question 1
    # t0 = 1
    # tf = 5

    # t1, x1 = euler1(f, t0, tf, 1, 0)
    # t2, x2 = euler1(f, t0, tf, 0.1, 0)
    # t3, x3 = euler1(f, t0, tf, 0.01, 0)
    # t_analytical = np.linspace(t0, tf, 100)
    # x_analytical = x(t_analytical)

    # print(f"x(5), analytical: {x_analytical[-1]}")
    # print(f"x(5) for step = 1: {x1[-1]} | Error = {x_analytical[-1] - x1[-1]}")
    # print(f"x(5) for step = 0.1: {x2[-1]} | Error = {x_analytical[-1] - x2[-1]}")
    # print(f"x(5) for step = 0.01: {x3[-1]} | Error = {x_analytical[-1] - x3[-1]}")

    # plt.figure()
    # plt.plot(t1, x1, linestyle='-', color='mediumseagreen', label='Step = 1', lw=1)
    # plt.plot(t2, x2, linestyle='-', color='mediumturquoise', label='Step = 0.1', lw=1)
    # plt.plot(t3, x3, linestyle='-', color='goldenrod', label='Step = 0.01', lw=1)
    # plt.plot(t_analytical, x_analytical, linestyle='-', color='hotpink', label='tln(t)- t + 1', lw=1)
    # plt.xlabel('t')
    # plt.ylabel('x')
    # plt.title('x(t), First Order Euler Method')

    # plt.legend()

    # plt.savefig('figs/euler1.png', dpi=300)
    # plt.xlim(4.8, 5.2)
    # plt.ylim(3.9, 4.1)
    # plt.savefig('figs/euler1_zoomed.png', dpi=300)

    # # Question 2
    # # (b)
    # t0, tf = 0, 2
    # t1, x1 = euler1(f2, t0, tf, 0.01, 1)
    # t_a = np.linspace(t0, tf, 100)
    # x_a = x2(t_a)

    # plt.figure()
    # plt.plot(t1, x1, linestyle='-', color='hotpink', lw=1, label='Step = 0.01')
    # plt.plot(t_a, x_a, linestyle='-', color='mediumturquoise', lw=1, label='e^t')
    # plt.xlabel('t')
    # plt.ylabel('x')
    # plt.title('x(t), Generalized First Order Euler Method')
    # plt.legend()

    # plt.savefig('figs/euler1(2).png', dpi=300)

    # # (c)
    # t0, tf = 0, 2
    # t1, x1 = euler1(f3, t0, tf, 0.01, 1)
    # t_a = np.linspace(t0, tf, 100)
    # x_a = x3(t_a)

    # plt.figure()
    # plt.plot(t1, x1, linestyle='-', color='hotpink', lw=1, label='Step = 0.01')
    # plt.plot(t_a, x_a, linestyle='-', color='mediumturquoise', lw=1, label='e^(t^2/2)')
    # plt.xlabel('t')
    # plt.ylabel('x')
    # plt.title('x(t)')
    # plt.legend()

    # plt.savefig('figs/euler1(3).png', dpi=300)

    # Question 4
    # (b)
    t1, x1, v1 = euler2(f4, 0, 50, 0.01, 0.5, 0)

    plt.figure()
    plt.plot(t1, x1, linestyle='-', color='hotpink', label='x')
    plt.plot(t1, v1, linestyle='-', color='mediumturquoise', label='v')
    plt.xlabel('t(s)')
    plt.ylabel('x(m), v(m/s)')
    plt.legend()
    plt.title('x(t) and v(t), Second Order Euler Method')
    plt.savefig('figs/euler2.png', dpi=300)

    # (c)
    e = (np.pow(x1, 2) + np.pow(v1, 2)) / 2
    plt.figure()
    plt.plot(t1, e, linestyle='-', color='gold')
    plt.ylabel('E(J)')
    plt.xlabel('t(s)')
    plt.title('E(t), Second Order Euler Method')

    plt.savefig('figs/E_t.png', dpi=300)

    # Question 5
    # (b)
    t2, x2, v2 = verlet(f4, 0, 50, 0.01, 0.5, 0)

    plt.figure()
    plt.plot(t2, x2, linestyle='-', color='hotpink', label='x')
    plt.plot(t2, v2, linestyle='-', color='mediumturquoise', label='v')
    plt.xlabel('t(s)')
    plt.ylabel('x(m), v(m/s)')
    plt.legend()
    plt.title('x(t) and v(t), Verlet Method')
    plt.savefig('figs/verlet.png', dpi=300)

    # (c)
    e2 = (np.pow(x2, 2) + np.pow(v2, 2)) / 2
    plt.figure()
    plt.plot(t2, e2, linestyle='-', color='gold')
    plt.ylabel('E(J)')
    plt.xlabel('t(s)')
    plt.title('E(t), Verlet Method')
    plt.gca().ticklabel_format(useOffset=False, style='plain')
    # plt.gca().yaxis.set_major_formatter(formatter=ticker.StrMethodFormatter('{x:.5f}'))
    plt.tight_layout()
    plt.savefig('figs/E_t_verlet.png', dpi=300)

if __name__ == '__main__':
    main()