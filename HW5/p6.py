import numpy as np
from numpy.polynomial import Polynomial
import functions as f
import matplotlib.pyplot as plt

t = np.array([1, 1.118, 1.436, 10.107]) * f.yr
t = np.pow(t, 2)

a = np.array([1.5, 
              (1.5 + 1.729) / 2,
              (2.312 + 1.5) / 2,
              (12.54 + 1.5) / 2
              ]) * 1e11
a = np.pow(a, 3)

line = Polynomial.fit(t, a, deg=1)
b, m = line.convert().coef

print(f"Intercept: {b:e}")
print(f"Slope: {m:e}")

plt.plot(t, a)
plt.show()