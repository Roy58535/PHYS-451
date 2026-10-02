import numpy as np
import functions as f
import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True

gamma_list = np.linspace(0.1, 5, 491)

fig, ax = plt.subplots(1, 1, figsize=(9, 6))

total = len(gamma_list)
next_progress = 10

for i, gamma in enumerate(gamma_list, start=1):
    theta = f.period_sample(
        gamma=gamma, 
        Nsample=200,
        tsample=20,
        omega_0=f.om_0,
        beta=f.beta,
        omega_d=f.om_d,
        tf=200,
        ret_omega=False
    )
    ax.scatter(np.full(len(theta), gamma), theta, color='black', marker='.', s=5)

    progress = i * 100 // total
    if progress >= next_progress:
        filled = progress // 2
        print(f"\r[{'#' * filled}{'-' * (50 - filled)}] {next_progress}%", end="", flush=True)
        next_progress += 10

print()

ax.set_xlabel(r'$\gamma$')
ax.set_ylabel(r'$\theta\,[\mathrm{rad}]$')
ax.set_title('Bifurcation Plot of a Damped Driven Pendulum')

fig.tight_layout()
fig.savefig('./figures/1b_bifurcation.png', dpi=300)
