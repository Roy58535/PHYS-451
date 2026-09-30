from numbers import Integral, Real
import numpy as np

def area_integrater(func, t0, tf, N, height='left'):
    Dt = (tf - t0) / N
    area = 0
    t = np.zeros(N + 1)
    for k in range(N + 1):
        t[k] = t0 + k * Dt
    for k in range(N):
        if height == 'left':
            area += Dt * func(t[k])
        elif height == 'right':
            area += Dt * func(t[k + 1])
        elif height == 'mid':
            area += Dt * ((func(t[k]) + func(t[k + 1])) / 2)
        else:
            raise ValueError("height must be 'left', 'right', or 'mid'")
    return area

def f(t):
    return np.log(t)

def main():
    print(area_integrater(f, 1, 4, 100, height='left'))
    print(area_integrater(f, 1, 4, 100, height='right'))
    print(area_integrater(f, 1, 4, 100, height='mid'))

if __name__ == '__main__':
    main()