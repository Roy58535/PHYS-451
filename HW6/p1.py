import numpy as np
import matplotlib.pyplot as plt
import functions as f

plt.rcParams['text.usetex'] = True

f.uniform_hist(1000, './figures/1a_hist.png')
f.uniform_hist(10000, './figures/1b_hist.png')
f.uniform_hist(100000, './figures/1c_hist.png')