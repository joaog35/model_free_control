import numpy as np
from scipy import signal
from data_gen import *
g = 981.0
m_ball = 0.003
r_arm = 2.54
r_ball = 1.96
L_plate = 27.5 
J_ball = 2/5*m_ball*r_ball**2
betal = np.pi/4
Kb = (2*m_ball*g*betal*r_arm*r_ball**2/(L_plate*(m_ball*r_ball**2+J_ball)))
tau = 0.0285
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
C = np.eye(4)
D = np.zeros((4, 1))
S = np.diag([100, 10, 10, 1]) 
R = np.array([[10]])

n = A.shape[0]
m = B.shape[1]

dt = 0.01

sys_continuous = (A, B, C, D)
sys_discrete = signal.cont2discrete(sys_continuous, dt, method='zoh')

Ad, Bd, Cd, Dd, dt = sys_discrete

K_play = find_stabilizing_K(Ad, Bd)

states_train, action_train, cost, next_state_train = generate_exploration_data(Ad,Bd,S,R,K_play,int(1e3),10)

save_data_general('train_ball',states_train, action_train, cost, next_state_train)