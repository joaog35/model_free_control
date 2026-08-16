import numpy as np

def vector_to_symmetric_matrix(q_vec,total_dim):
    """
    Reconstructs a symmetric matrix H from a flattened vector q_vec.
    
    Args:
        q_vec (np.ndarray or list): The flattened vector of parameters.
        total_dim (int): The combined dimension of the state and action spaces (n + m).
        
    Returns:
        np.ndarray: The reconstructed (total_dim x total_dim) symmetric matrix.
    """
    
    # Ensure the input is a flat 1D NumPy array
    q_vec = np.asarray(q_vec).flatten()
    
    # Initialize an empty square matrix
    H = np.zeros((total_dim, total_dim))
    
    idx = 0
    # Loop over the upper triangular indices (including the main diagonal)
    for i in range(total_dim):
        for j in range(i, total_dim):
            if i==j:
                H[i,j] = q_vec[idx]
            
            else:
                H[i, j] = q_vec[idx]/2
            
                H[j, i] = q_vec[idx]/2 
            
            idx += 1
            
    return H

def project_matrix_mu(M, mu=1e-3):
    """
    Projects a symmetric matrix M such that all its eigenvalues are >= mu.
    This guarantees the matrix is positive definite and safely invertible.
    
    Args:
        M (np.ndarray): The square, symmetric matrix (e.g., H_uu).
        mu (float): The minimum allowable eigenvalue.
        
    Returns:
        np.ndarray: The projected matrix.
    """
    # 1. Force the matrix to be perfectly symmetric 
    # (Sometimes numerical rounding errors make it slightly asymmetrical)
    M_sym = (M + M.T) / 2.0
    
    # 2. Perform Eigenvalue Decomposition for symmetric matrices
    # eigenvalues are returned in ascending order
    eigenvalues, eigenvectors = np.linalg.eigh(M_sym)
    
    # 3. Clip the eigenvalues so the minimum value is 'mu'
    clipped_eigenvalues = np.maximum(eigenvalues, mu)
    
    # 4. Reconstruct the projected matrix
    # V * Lambda * V^T
    M_proj = eigenvectors @ np.diag(clipped_eigenvalues) @ eigenvectors.T
    
    return M_proj

def s_vec(M):
    """
    Helper function: Extracts the unique elements of a symmetric matrix 
    (the upper triangular part) into a flattened column vector.
    """
    row_idx, col_idx = np.triu_indices(M.shape[0])
    return M[row_idx, col_idx].reshape(-1, 1)


def lstd_q_estimation(states, actions, costs, next_states, K, sigma_w=0.0):
    """
    Calculates the LSTD-Q parameter vector (q_hat) for a given policy K.
    
    Args:
        states (np.ndarray): Array of shape (T, n) containing state trajectory x_t.
        actions (np.ndarray): Array of shape (T, m) containing action trajectory u_t.
        next_states (np.ndarray): Array of shape (T, n) containing next states x_{t+1}.
        K (np.ndarray): The target policy matrix (m x n) being evaluated (u = Kx).
        S (np.ndarray): State cost penalty matrix (n x n) from LQR.
        R (np.ndarray): Action cost penalty matrix (m x m) from LQR.
        sigma_w (float): Standard deviation of the process noise. 
                         (Set to > 0 if your system transition has Gaussian noise).
                         
    Returns:
        np.ndarray: The estimated q_hat vector (flattened 1D array).
    """
    T = states.shape[0]        # Number of time steps in data
    n = states.shape[1]        # Dimension of state space
    m = actions.shape[1]       # Dimension of action space
    
    total_dim = n + m
    # The number of unique elements in a (total_dim x total_dim) symmetric matrix
    phi_dim = total_dim * (total_dim + 1) // 2 
    
    # Initialize the A matrix and b vector for the Least-Squares problem
    A_mat = np.zeros((phi_dim, phi_dim))
    b_vec = np.zeros((phi_dim, 1))
    
    # Process Noise Compensation Factor (f)
    # This accounts for the variance W = sigma_w^2 * I in stochastic systems
    if sigma_w > 0:
        I_n = np.eye(n)
        IK_block = np.vstack((I_n, K))
        f_matrix = (sigma_w ** 2) * (IK_block @ IK_block.T)
        f = s_vec(f_matrix)
    else:
        f = np.zeros((phi_dim, 1))
        
    # Iterate through the collected dataset
    for t in range(T):
        # Ensure vectors are column vectors (shape: dim x 1)
        x_t = states[t].reshape(-1, 1)
        u_t = actions[t].reshape(-1, 1)
        x_t1 = next_states[t].reshape(-1, 1)
        
        # 1. Compute phi_t = phi(x_t, u_t)
        z_t = np.vstack((x_t, u_t))
        phi_t = s_vec(z_t @ z_t.T)
        
        # 2. Compute psi_{t+1} = phi(x_{t+1}, K * x_{t+1})
        u_t1_target = K @ x_t1
        z_t1 = np.vstack((x_t1, u_t1_target))
        psi_t1 = s_vec(z_t1 @ z_t1.T)
        
        # 3. Compute single-step cost c_t
        c_t = costs[t]
        #c_t = float(c_t[0])
        
        # 4. Accumulate into A matrix and b vector
        # A = sum [ phi_t * (phi_t - psi_t1 + f)^T ]
        # b = sum [ phi_t * c_t ]
        A_mat += phi_t @ (phi_t - psi_t1 + f).T
        b_vec += phi_t * c_t
        
    # 5. Solve for q_hat using the Moore-Penrose pseudo-inverse
    # q_hat = A^+ * b
    A_pinv = np.linalg.pinv(A_mat)
    q_hat = A_pinv @ b_vec
    
    return q_hat.flatten()

def rls(x_t, u_t, x_t1, c_t, K, theta, P, gamma = 1):

    z_t = np.vstack((x_t, u_t))
    phi_t = s_vec(z_t @ z_t.T)
    u_t1 = K @ x_t1
    z_t1 = np.vstack((x_t1, u_t1))
    phi_t -= gamma*s_vec(z_t1 @ z_t1.T)

    err = (c_t - phi_t.T @ theta).item()

    norm = 1.0 + (phi_t.T @ P @ phi_t).item()
    
    P_phi = P@phi_t

    theta_1 = theta + (err*P_phi)/norm 

    P_1 = P - (P_phi@P_phi.T)/norm

    P_1 = (P_1 + P_1.T) / 2.0

    return theta_1, P_1
