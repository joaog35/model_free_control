import numpy as np
import pandas as pd
import scipy.linalg as la

def find_stabilizing_K(A, B, Q=None, R=None):
    """
    Finds a stabilizing controller K for the system x_next = Ax + Bu
    using the control law: u = Kx.
    
    If Q or R are not provided, they default to Identity matrices.
    Throws an exception if the system is not stabilizable.
    """
    # 1. Determine system dimensions
    n = A.shape[0]
    m = B.shape[1] if B.ndim > 1 else 1
    
    # 2. Set default Q and R to Identity matrices if None
    if Q is None:
        Q = np.eye(n)
    if R is None:
        R = np.eye(m)
        
    # Ensure B is correctly shaped as 2D for the math
    B = B.reshape((n, m))
        
    # 3. Solve the Discrete Algebraic Riccati Equation (DARE)
    try:
        P = la.solve_discrete_are(A, B, Q, R)
    except la.LinAlgError as e:
        # Catch the specific scipy linear algebra error and raise a clear exception
        raise ValueError(
            "The Discrete Algebraic Riccati Equation (DARE) is not solvable. "
            "Please ensure that the pair (A, B) is stabilizable and that your "
            f"penalty matrices are valid. Original error: {e}"
        )
    
    # 4. Calculate the standard LQR gain
    # K_lqr = (R + B^T P B)^-1  * (B^T P A)
    term1 = np.linalg.inv(R + B.T @ P @ B)
    term2 = B.T @ P @ A
    K_lqr = term1 @ term2
    
    K_stabilizing = -K_lqr
    
    return K_stabilizing

def save_data_general(filename, states, actions, cost, next_states):
    """
    Saves trajectory data to a CSV for ANY number of states and actions.
    """
    # Dynamically find the number of states (n) and actions (m)
    n = states.shape[1]
    m = actions.shape[1]
    
    # Dynamically generate column names using list comprehensions
    state_cols = [f'state_{i+1}' for i in range(n)]
    action_cols = [f'action_{i+1}' for i in range(m)]
    next_state_cols = [f'next_state_{i+1}' for i in range(n)]
    cost_col = ['cost']
    # Combine all column names into one list
    columns = state_cols + action_cols + cost_col + next_state_cols
    
    # Stack the data horizontally and create the DataFrame
    data_matrix = np.hstack((states, actions,  cost.reshape(-1, 1), next_states))
    df = pd.DataFrame(data_matrix, columns=columns)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Saved {states.shape[0]} samples to '{filename}'. (States: {n}, Actions: {m})")

def load_data_general(filename):
    """
    Loads trajectory data from a CSV, automatically detecting the 
    number of states and actions based on column names.
    """
    # Read the CSV
    df = pd.read_csv(filename)
    
    # Filter columns by their prefix
    state_cols = [col for col in df.columns if col.startswith('state_')]
    action_cols = [col for col in df.columns if col.startswith('action_')]
    next_state_cols = [col for col in df.columns if col.startswith('next_state_')]
    cost_cols = [col for col in df.columns if col.startswith("cost")]
    # Extract the data back into standard NumPy arrays
    states = df[state_cols].values
    actions = df[action_cols].values
    costs = df[cost_cols].values
    next_states = df[next_state_cols].values
    
    return states, actions,costs, next_states

def generate_exploration_data(Ad, Bd,S,R, K_play, T_steps, sigma_eta, x0=None, rng=None, reference=None):
    """Coleta linear; rng opcional preserva a API e o gerador legado."""
    n = Ad.shape[0]
    m = Bd.shape[1]
    
    states = np.zeros((T_steps, n))
    actions = np.zeros((T_steps, m))
    next_states = np.zeros((T_steps, n))
    cost = np.zeros(T_steps)
    x = np.random.randn(n, 1) * 0.1 if x0 is None else x0.reshape(-1, 1)
    target = None if reference is None else np.asarray(reference).reshape(n, 1)
    
    for t in range(T_steps):
        noise = (np.random if rng is None else rng).normal(0, sigma_eta, size=(m, 1))
        error = x if target is None else x - target
        u = K_play @ error + noise
        x_next = Ad @ x + Bd @ u
        
        states[t] = x.flatten()
        actions[t] = u.flatten()
        cost[t] = (error.T@S@error + u.T@R@u).item()
        next_states[t] = x_next.flatten()
        x = x_next
        
    return states, actions, cost, next_states


def next_state(Ad, Bd, K, S, R, sigma_eta,x_t):
    n = Ad.shape[0]
    m = Bd.shape[1]
    exp_noise = np.random.normal(0,sigma_eta, size=m)
    u = K@x_t + exp_noise
    x_next = Ad@x_t + Bd@u
    c_t = x_t.T@S@x_t + u.T@R@u

    return u,  x_next, c_t
