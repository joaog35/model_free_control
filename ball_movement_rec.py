import numpy as np
import matplotlib.pyplot as plt
import control as ct
from scipy import signal

t = np.linspace(0, 30, 3000)
freq = 0.1
amp = 15.0

ref_square = amp * signal.square(2 * np.pi * freq * t)
ref_sawtooth = amp * signal.sawtooth(2 * np.pi * freq * t, width=0.5)
ref_sine = amp * np.sin(2 * np.pi * freq * t)

g = 981.0

A = np.array([
    [0, 1, 0, 0],
    [0, 0, g, 0],   
    [0, 0, 0, 1],
    [0, 0, 0, -50] 
])
B = np.array([
    [0],
    [0],
    [0],
    [50]        
])


C = np.eye(4)
D = np.zeros((4, 1))

Q = np.diag([100, 10, 1000, 1]) 
R = np.array([[10]])
K, S, E = ct.lqr(A, B, Q, R)
print(K)
print("Max Eigenvalue:", np.max(np.abs(np.linalg.eigvals(A - B @ K))))
A_cl = A - B @ K

C_pos = np.array([[1, 0, 0, 0]])
DC_gain = C_pos @ np.linalg.inv(-A_cl) @ B
N_bar = 1.0 / DC_gain[0, 0]

sys_cl = ct.ss(A_cl, B * N_bar, C, D)

_, y_square = ct.forced_response(sys_cl, T=t, U=ref_square)
_, y_sawtooth = ct.forced_response(sys_cl, T=t, U=ref_sawtooth)
_, y_sine = ct.forced_response(sys_cl, T=t, U=ref_sine)

pos_sq, ang_sq = y_square[0, :], np.degrees(y_square[2, :])
pos_sw, ang_sw = y_sawtooth[0, :], np.degrees(y_sawtooth[2, :])
pos_sn, ang_sn = y_sine[0, :], np.degrees(y_sine[2, :])

fig, axs = plt.subplots(3, 2, figsize=(14, 10))
fig.suptitle("Ball Balancer Closed-Loop State Responses (LQR Baseline)", fontsize=16)

axs[0, 0].plot(t, ref_square, 'k--', label='Reference')
axs[0, 0].plot(t, pos_sq, 'b-', label='Ball Position')
axs[0, 0].set_title('Position Tracking (Square)')
axs[0, 0].set_ylabel('Position (cm)')
axs[0, 0].grid(True); axs[0, 0].legend(loc='upper right')

axs[0, 1].plot(t, ang_sq, 'r-')
axs[0, 1].set_title('Plate Angle (Square)')
axs[0, 1].set_ylabel('Angle (Degrees)')
axs[0, 1].grid(True)

axs[1, 0].plot(t, ref_sawtooth, 'k--', label='Reference')
axs[1, 0].plot(t, pos_sw, 'b-', label='Ball Position')
axs[1, 0].set_title('Position Tracking (Sawtooth)')
axs[1, 0].set_ylabel('Position (cm)')
axs[1, 0].grid(True); axs[1, 0].legend(loc='upper right')

axs[1, 1].plot(t, ang_sw, 'r-')
axs[1, 1].set_title('Plate Angle (Sawtooth)')
axs[1, 1].set_ylabel('Angle (Degrees)')
axs[1, 1].grid(True)

axs[2, 0].plot(t, ref_sine, 'k--', label='Reference')
axs[2, 0].plot(t, pos_sn, 'b-', label='Ball Position')
axs[2, 0].set_title('Position Tracking (Sine)')
axs[2, 0].set_ylabel('Position (cm)')
axs[2, 0].set_xlabel('Time (s)')
axs[2, 0].grid(True); axs[2, 0].legend(loc='upper right')

axs[2, 1].plot(t, ang_sn, 'r-')
axs[2, 1].set_title('Plate Angle (Sine)')
axs[2, 1].set_ylabel('Angle (Degrees)')
axs[2, 1].set_xlabel('Time (s)')
axs[2, 1].grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()