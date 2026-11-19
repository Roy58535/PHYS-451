import numpy as np
from scipy.differentiate import derivative

def f(x):
    return np.exp(- (x **2 ))

print(derivative(f, 0.70711, order=1))