import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

import functions as f


gamma = 1.4
initial_state = [0.0, 0.0]
t_start, t_end = 0.0, 50.0
frames_per_second = 30
playback_seconds = 50.0
pendulum_length = 1.0

# Evaluate the same DDP model and initial condition as p9.py.
solution = solve_ivp(
    f.ddp_var,
    (t_start, t_end),
    initial_state,
    args=(gamma,),
    method="DOP853",
    dense_output=True,
    rtol=1e-10,
    atol=1e-14,
)
if not solution.success:
    raise RuntimeError(solution.message)

frame_count = int(playback_seconds * frames_per_second)
times = np.linspace(t_start, t_end, frame_count)
states = solution.sol(times)
theta = states[0]
omega = states[1]

fig, (ax_pendulum, ax_angle, ax_phase) = plt.subplots(
    1, 3, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.4, 1.2]}
)
fig.suptitle(f"Driven damped pendulum simulation (gamma = {gamma})")

ax_pendulum.set_aspect("equal")
ax_pendulum.set_xlim(-1.25 * pendulum_length, 1.25 * pendulum_length)
ax_pendulum.set_ylim(-1.25 * pendulum_length, 0.35 * pendulum_length)
ax_pendulum.set_title("Pendulum")
ax_pendulum.set_xlabel("x / L")
ax_pendulum.set_ylabel("y / L")
ax_pendulum.grid(True, alpha=0.25)
ax_pendulum.plot(0, 0, marker="+", color="black", markersize=10)
rod, = ax_pendulum.plot([], [], color="black", linewidth=2)
bob, = ax_pendulum.plot([], [], "o", color=f.colors[0], markersize=14)
clock_text = ax_pendulum.text(0.04, 0.94, "", transform=ax_pendulum.transAxes)

ax_angle.set_title("Angular displacement")
ax_angle.set_xlabel("Time [s]")
ax_angle.set_ylabel("Angle [rad]")
ax_angle.set_xlim(t_start, t_end)
angle_min, angle_max = np.min(theta), np.max(theta)
angle_pad = max(0.1, 0.05 * (angle_max - angle_min))
ax_angle.set_ylim(angle_min - angle_pad, angle_max + angle_pad)
ax_angle.grid(True, alpha=0.25)
angle_line, = ax_angle.plot([], [], color=f.colors[1], linewidth=1)
angle_cursor, = ax_angle.plot([], [], "o", color=f.colors[0], markersize=5)

late_time_mask = times >= 0.8 * t_end
phase_theta = theta[late_time_mask]
phase_omega = omega[late_time_mask]
ax_phase.set_title("Late-time phase trajectory")
ax_phase.set_xlabel("Angle [rad]")
ax_phase.set_ylabel("Angular velocity [rad/s]")
ax_phase.set_xlim(np.min(phase_theta), np.max(phase_theta))
ax_phase.set_ylim(np.min(phase_omega), np.max(phase_omega))
ax_phase.grid(True, alpha=0.25)
phase_line, = ax_phase.plot([], [], color=f.colors[2], linewidth=0.8)


def update(frame):
    current_theta = theta[frame]
    bob_x = pendulum_length * np.sin(current_theta)
    bob_y = -pendulum_length * np.cos(current_theta)

    rod.set_data([0, bob_x], [0, bob_y])
    bob.set_data([bob_x], [bob_y])
    clock_text.set_text(f"t = {times[frame]:.2f} s")

    angle_line.set_data(times[: frame + 1], theta[: frame + 1])
    angle_cursor.set_data([times[frame]], [current_theta])

    phase_end = frame + 1
    phase_start = np.searchsorted(times[:phase_end], 0.8 * t_end)
    phase_line.set_data(theta[phase_start:phase_end], omega[phase_start:phase_end])
    return rod, bob, clock_text, angle_line, angle_cursor, phase_line


animation = FuncAnimation(
    fig,
    update,
    frames=frame_count,
    interval=1000 / frames_per_second,
    blit=True,
    repeat=False,
)

fig.tight_layout()
plt.show()