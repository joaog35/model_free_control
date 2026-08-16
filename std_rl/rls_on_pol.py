from pol_algs import *
import numpy as np
from scipy import signal
from data_gen import next_state, find_stabilizing_K
import matplotlib.pyplot as plt

g = 981.0  # Gravity in cm/s^2
m_ball = 0.003
r_arm = 2.54
r_ball = 1.96
L_plate = 27.5 
J_ball = 2/5*m_ball*r_ball**2
betal = np.pi/4
Kb = (2*m_ball*g*betal*r_arm*r_ball**2/(L_plate*(m_ball*r_ball**2+J_ball)))
tau = 0.0285
print(Kb)

A = np.array([
    [0, 1, 0, 0],
    [0, 0, Kb, 0],
    [0, 0, 0, 1],
    [0, 0, 0, -1/tau] 
])
B = np.array([
    [0],
    [0],
    [0],
    [50]
])
S = np.diag([100, 10, 10, 1]) 
R = np.array([[10]])
C = np.eye(4)
D = np.zeros((4, 1))

n = A.shape[0]
m = B.shape[1]
# 2. Choose a Sampling Time (Delta t)
# This dictates how fast your RL agent makes decisions.
# 0.01s (100 Hz) to 0.05s (20 Hz) is typical for mechanical systems.
dt = 0.05

# 3. Discretize using Zero-Order Hold (ZOH)
sys_continuous = (A, B, C, D)
sys_discrete = signal.cont2discrete(sys_continuous, dt, method='zoh')

# Extract the discrete matrices
Ad, Bd, Cd, Dd, dt = sys_discrete

K_play = find_stabilizing_K(Ad, Bd)

max_iter = int(5e3)

K_now = K_play

mu = 1e-4
tolerance = 1e-6
diff_vec = []
N = 100
beta = 1e3
dim_H = n+m
dim_theta = (dim_H)*(dim_H+1)//2
K_opt = find_stabilizing_K(Ad, Bd,S,R)
print(f"Dist Riccati:{np.linalg.norm(K_opt - K_now, ord=2)}")
theta_estim = np.zeros(shape=(dim_theta,1))
x_t = np.random.randn(n, 1) * 0.1
for i in range(max_iter):
    P = beta*np.eye(dim_theta)
    
    for _ in range(N):    
        u_t, x_t1, c_t = next_state(Ad,Bd,K_now,S,R,10,x_t)
        
        theta_estim, P = rls(x_t,u_t,x_t1,c_t,K_now,theta_estim,P, gamma = 1)
        x_t = x_t1
    
    # Step B: Reconstruct the H matrix (Q-function parameters)
    H_matrix = vector_to_symmetric_matrix(theta_estim, total_dim=dim_H)
    H_matrix = project_matrix_mu(H_matrix, mu=mu)

    H_ux = H_matrix[n:, :n]
    H_uu = H_matrix[n:, n:]

    # Step D: Policy Improvement (Calculate new K)
    K_new = -np.linalg.inv(H_uu) @ H_ux
    # Check for convergence
    matrix_diff = np.linalg.norm(K_new - K_opt, ord=2)
    
    diff_vec.append(matrix_diff)

    if matrix_diff < tolerance:
        print("Optimal policy found!")
        K_now = K_new
        break
    print(f'{i}: erro: {matrix_diff}')  
    print(f"{i}: erro riccati {np.linalg.norm(K_new - K_opt, ord=2)}")
    K_now = K_new

print("\nFinal Optimal K*:")
print(K_now)

print('Riccati')
print(K_opt)
print("Max Eigenvalue:", np.max(np.abs(np.linalg.eigvals(Ad + Bd @ K_now))))
print(f"Dist Riccati: {np.linalg.norm(K_opt - K_now, ord=2)}")
num_steps = 200 # Number of time steps to simulate
time_axis = np.arange(0, num_steps * dt, dt)

# Start from a non-zero initial state to watch it stabilize
# (Assuming your state dimension n=5 or n=4)
n = Ad.shape[0]
x_current = np.zeros((n, 1))
x_current[0, 0] = 0.5  # Give the ball an initial displacement of 0.5 meters/units

state_0_history = []

for _ in range(num_steps):
    state_0_history.append(x_current[0, 0])  # Record state [0]
    
    # Apply control: u = Kx (using your positive convention)
    u_applied = K_now @ x_current
    
    # Step simulation forward
    x_current = Ad @ x_current + Bd @ u_applied

# ==========================================
# 2. Plotting the Graphs
# ==========================================
# (Replace 'k_errors' with your actual vector of ||K_t+1 - K_t||)
diff_vec = np.array(diff_vec) 

# Create a figure with 2 subplots (side-by-side)
fig1, ax1 = plt.subplots(figsize=(8, 5))

ax1.plot(time_axis, state_0_history, color='blue', linewidth=2,
         label='Ball Position (State 0)')
ax1.axhline(0, color='red', linestyle='--',
            label='Target (0.0)')

ax1.set_title('Closed-Loop Response of State [0]', fontsize=14)
ax1.set_xlabel('Time (seconds)', fontsize=12)
ax1.set_ylabel('Position', fontsize=12)
ax1.grid(True)
ax1.legend()

fig1.tight_layout()
plt.show()


# --- Graph 2: Policy Convergence Error ---
fig2, ax2 = plt.subplots(figsize=(8, 5))

iterations = range(len(diff_vec))

ax2.plot(iterations, diff_vec, color='purple', linewidth=2,
         marker='o', markersize=4)

# Use se quiser escala logarítmica:
# ax2.set_yscale('log')

ax2.set_title(r'Convergência: $\|K_o - K_t\|$', fontsize=14)
ax2.set_xlabel('Iteração', fontsize=12)
ax2.set_ylabel('Erro', fontsize=12)
ax2.grid(True, which="both", ls="--")

fig2.tight_layout()
fig2.savefig('/mnt/c/Users/joaog/Desktop/convergencia_politica.png',
             dpi=300,
             bbox_inches='tight')
plt.show() # Add gridlines for the log scale

# ==========================================
# 1. Setup Simulation and Square Wave
# ==========================================
num_steps = 500    
time_axis = np.arange(0, num_steps * dt, dt)

# Generate a Square Wave Reference Signal
period = 6.66        
amplitude = 5.0     
reference_signal = amplitude * np.sign(np.sin(2 * np.pi * (1/period) * time_axis))

# Initialize state
n = A.shape[0]
x_current = np.zeros((n, 1))

state_0_history = []

# ==========================================
# 2. Adapted Simulation Loop
# ==========================================
for i in range(num_steps):
    state_0_history.append(x_current[0, 0]) 
    
    # Grab the current target from the square wave
    r = reference_signal[i] 
    
    # Build the target state vector
    x_target = np.zeros((n, 1))
    x_target[0, 0] = r  # We want state [0] to match the square wave 'r'
    # The rest of the target states (velocities, etc.) remain 0.0
    
    # --- THE TRACKING ADAPTATION ---
    # Shift the control law to act on the difference between current and target
    u_applied = K_new @ (x_current - x_target)
    
    # Step simulation forward
    x_current = Ad @ x_current + Bd @ u_applied

# ==========================================
# 3. Plotting the Tracking Performance
# ==========================================
plt.figure(figsize=(10, 5))

# Plot actual state trajectory
plt.plot(time_axis, state_0_history, color='blue', linewidth=2, label='Actual Position (State 0)')

# Plot the square wave reference
plt.plot(time_axis, reference_signal, color='red', linestyle='--', linewidth=2, label='Square Wave Reference')

plt.title('LQR Tracking a Square Wave Reference', fontsize=14)
plt.xlabel('Time (seconds)', fontsize=12)
plt.ylabel('Position', fontsize=12)
plt.grid(True)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()
