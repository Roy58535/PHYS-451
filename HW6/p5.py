import functions as f
import numpy as np
import matplotlib.pyplot as plt

def sqr(x):
    return x ** 2

def exp(x):
    return np.exp(-x)

print(f'x^2, [0,5], N=100: {f.mcint(sqr, 0, 5, 100)}')
print(f'x^2, [0,5], N=1000: {f.mcint(sqr, 0, 5, 1000)}')
print(f'x^2, [0,5], N=10000: {f.mcint(sqr, 0, 5, 10000)}')

print(f'e^-x, [0,1], N=100: {f.mcint(exp, 0, 1, 100)}')
print(f'e^-x, [0,1], N=1000: {f.mcint(exp, 0, 1, 1000)}')
print(f'e^-x, [0,1], N=10000: {f.mcint(exp, 0, 1, 10000)}')