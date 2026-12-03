"""Linearização ZOH do Van der Pol e ganho LQR de referência."""
import numpy as np
from scipy.linalg import solve_discrete_are

from van_der_pol_aux import linearize_discretize_vdp


def solve_discrete_lqr_positive_convention(Ad, Bd, Q, R):
    """
    Resolve o LQR discreto infinito para

        x_{k+1} = Ad x_k + Bd u_k,
        J = sum x_k' Q x_k + u_k' R u_k.

    A solução padrão costuma ser escrita como u = -F x.
    Como o resto do seu código usa u = K x, retornamos K = -F.
    """
    Ad = np.asarray(Ad, dtype=float)
    Bd = np.asarray(Bd, dtype=float)
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)

    P = solve_discrete_are(Ad, Bd, Q, R)
    F = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    K = -F

    return K, P


# ============================================================
# 2. Linearização do VDP + discretização ZOH + Riccati
# ============================================================
def linearized_vdp_lqr(
    dt,
    mu=0.15,
    omega=1.0,
    b=1.0,
    Q=None,
    R=None,
    x_eq=None,
):
    """
    Lineariza o Van der Pol controlado em x_eq e discretiza por ZOH.

    Dinâmica assumida em van_der_pol_aux.py:
        x1_dot = x2
        x2_dot = mu*(1 - x1**2)*x2 - omega**2*x1 + b*u

    Em seguida resolve a DARE do LQR discreto.
    """
    if Q is None:
        Q = np.eye(2)
    if R is None:
        R = np.array([[1.0]])

    Q = np.asarray(Q, dtype=float).reshape(2, 2)
    R = np.asarray(R, dtype=float).reshape(1, 1)

    Ac, Bc, Ad, Bd = linearize_discretize_vdp(
        dt=dt,
        mu=mu,
        omega=omega,
        b=b,
        x_eq=x_eq,
        method="zoh",
    )

    K_lqr, P_lqr = solve_discrete_lqr_positive_convention(Ad, Bd, Q, R)

    return {
        "Ac": Ac,
        "Bc": Bc,
        "Ad": Ad,
        "Bd": Bd,
        "Q": Q,
        "R": R,
        "K_lqr": K_lqr,
        "P_lqr": P_lqr,
        "eig_linear_cl": np.linalg.eigvals(Ad + Bd @ K_lqr),
    }
