"""
Comparação: LQR do Van der Pol linearizado+ZOH vs RLS/Q-learning model-free.

Coloque este arquivo na mesma pasta de:
    - van_der_pol_aux.py
    - van_der_pol_osc.py
    - pol_algs.py
    - data_gen.py

Convenção usada no seu projeto:
    u_k = K x_k
Logo, o ganho LQR calculado pela Riccati discreta é retornado com sinal negativo:
    K_lqr = -(R + B' P B)^(-1) B' P A
A simulação final dos dois controladores é feita no Van der Pol NÃO LINEAR via RK4.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are

from van_der_pol_aux import linearize_discretize_vdp, rollout_vdp_rk4
from van_der_pol_osc import train_rls_vdp


# ============================================================
# 1. LQR discreto pela equação algébrica de Riccati
# ============================================================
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


# ============================================================
# 3. Orquestrador: Riccati linearizado vs RLS model-free
# ============================================================
def compare_linearized_lqr_vs_rls(
    x0,
    T=5.0,
    dt=1e-2,
    mu=0.15,
    omega=1.0,
    b=1.0,
    Q=None,
    R=None,
    x_eq=None,
    rls_kwargs=None,
    u_clip=None,
):
    """
    Fluxo completo:
        1) lineariza o VDP;
        2) discretiza por ZOH;
        3) resolve Riccati discreta e obtém K_lqr;
        4) treina K_rls pelo RLS/Q-learning usando RK4 no VDP não linear;
        5) simula K_lqr e K_rls no VDP não linear usando rollout_vdp_rk4.

    O custo de rollout é o somatório discreto sem multiplicar por dt,
    como no seu fluxo do RLS.
    """
    if Q is None:
        Q = np.eye(2)
    if R is None:
        R = np.array([[1.0]])
    if rls_kwargs is None:
        rls_kwargs = {}

    x0 = np.asarray(x0, dtype=float).reshape(2, 1)
    Q = np.asarray(Q, dtype=float).reshape(2, 2)
    R = np.asarray(R, dtype=float).reshape(1, 1)

    # Linearização + ZOH + Riccati discreta
    lin_lqr = linearized_vdp_lqr(
        dt=dt,
        mu=mu,
        omega=omega,
        b=b,
        Q=Q,
        R=R,
        x_eq=x_eq,
    )

    Ad = lin_lqr["Ad"]
    Bd = lin_lqr["Bd"]
    K_lqr = lin_lqr["K_lqr"]

    # Treino model-free/RLS no VDP não linear
    call_rls_kwargs = dict(
        Ad=Ad,
        Bd=Bd,
        Q=Q,
        R=R,
        dt=dt,
        mu_vdp=mu,
        omega=omega,
        b=b,
    )
    call_rls_kwargs.update(rls_kwargs)
    rls_train = train_rls_vdp(**call_rls_kwargs)
    K_rls = np.mean(rls_train["K_hist"][100:],axis=0)

    # Avaliação dos dois K no sistema não linear
    sim_lqr = rollout_vdp_rk4(
        K_lqr,
        x0,
        T,
        dt,
        mu=mu,
        omega=omega,
        b=b,
        Q=Q,
        R=R,
        u_clip=u_clip,
    )

    sim_rls = rollout_vdp_rk4(
        K_rls,
        x0,
        T,
        dt,
        mu=mu,
        omega=omega,
        b=b,
        Q=Q,
        R=R,
        u_clip=u_clip,
    )

    # Distância do histórico do RLS ao ganho de Riccati
    K_hist = rls_train.get("K_hist", [])
    dist_to_lqr = np.array(
        [np.linalg.norm(np.asarray(Kk).reshape(1, 2) - K_lqr, ord=2) for Kk in K_hist],
        dtype=float,
    )

    summary = {
        "K_lqr": K_lqr,
        "K_rls": K_rls,
        "P_lqr": lin_lqr["P_lqr"],
        "eig_linear_lqr": lin_lqr["eig_linear_cl"],
        "eig_linear_rls": np.linalg.eigvals(Ad + Bd @ K_rls),
        "J_lqr_nonlinear": float(sim_lqr["J"]),
        "J_rls_nonlinear": float(sim_rls["J"]),
        "ratio_rls_over_lqr": float(sim_rls["J"] / sim_lqr["J"]) if sim_lqr["J"] != 0 else np.nan,
        "xT_norm_lqr": float(np.linalg.norm(sim_lqr["X"][-1])),
        "xT_norm_rls": float(np.linalg.norm(sim_rls["X"][-1])),
        "dist_K_rls_to_K_lqr": float(np.linalg.norm(K_rls - K_lqr, ord=2)),
    }

    return {
        **lin_lqr,
        "K_rls": K_rls,
        "rls_train": rls_train,
        "sim_lqr": sim_lqr,
        "sim_rls": sim_rls,
        "dist_to_lqr": dist_to_lqr,
        "summary": summary,
        "x0": x0,
        "T": T,
        "dt": dt,
        "mu": mu,
        "omega": omega,
        "b": b,
    }


# ============================================================
# 4. Plots
# ============================================================
def plot_state_comparison(result, state_idx=0):
    sim_lqr = result["sim_lqr"]
    sim_rls = result["sim_rls"]

    plt.figure(figsize=(8, 5))
    plt.plot(sim_lqr["t"], sim_lqr["X"][:, state_idx], label=r"VDP linearizado: $x_1$")
    plt.plot(sim_rls["t"], sim_rls["X"][:, state_idx], "--", label=r"RLS model-free: $x_1$")
    plt.xlabel("tempo")
    plt.ylabel(r"$x_1$")
    plt.title(f"Comparação do model-free com a linearização")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def plot_control_comparison(result):
    sim_lqr = result["sim_lqr"]
    sim_rls = result["sim_rls"]

    plt.figure(figsize=(8, 5))
    plt.plot(sim_lqr["t"][:-1], sim_lqr["U"].reshape(-1), label="LQR linearizado: u")
    plt.plot(sim_rls["t"][:-1], sim_rls["U"].reshape(-1), "--", label="RLS model-free: u")
    plt.xlabel("tempo")
    plt.ylabel("u")
    plt.title("Controle aplicado no VDP não linear")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def plot_rls_convergence_to_lqr(result):
    plt.figure(figsize=(8, 5))
    plt.plot(result["dist_to_lqr"])
    plt.xlabel("iteração")
    plt.ylabel(r"$\|K_{RLS,k} - K_{lin}\|$")
    plt.title("Distância do RLS ao ganho da linearização")
    plt.yscale("log")
    plt.grid(True)
    plt.tight_layout()


def plot_all(result, state_idx=0, show=True):
    plot_state_comparison(result, state_idx=state_idx)
    plot_control_comparison(result)
    plot_rls_convergence_to_lqr(result)
    if show:
        plt.show()


# ============================================================
# 5. Exemplo de uso
# ============================================================
if __name__ == "__main__":
    np.set_printoptions(precision=10, suppress=True)

    dt = 1e-2
    T = 5.0
    mu = 0.15
    omega = 1.0
    b = 1.0
    origin = np.zeros(shape=(2,1))
    Q = np.eye(2)
    R = np.array([[1.0]])
    x0 = np.array([0.5, -.5])

    result = compare_linearized_lqr_vs_rls(
        x0=x0,
        T=T,
        dt=dt,
        mu=mu,
        omega=omega,
        b=b,
        Q=Q,
        R=R,
        x_eq=np.zeros(2),
        rls_kwargs={
            "max_iter": 200,
            "N": 100,
            "beta": 1e3,
            "mu": 1e-4,
            "tolerance": 1e-5,
            "gamma": .99,
            "noise_std": 10,
            "x0_train": origin,
            "u_clip": None,
            "verbose": True
            # Se quiser testar convergência local perto da solução, descomente:
            # "K_initial": np.array([[-1.0, -1.0]]),
        },
        u_clip=None,
    )

    print("\nAc:")
    print(result["Ac"])
    print("\nBc:")
    print(result["Bc"])
    print("\nAd:")
    print(result["Ad"])
    print("\nBd:")
    print(result["Bd"])

    print("\nK LQR linearizado, com u = Kx:")
    print(result["K_lqr"])

    print("\nK RLS/model-free, com u = Kx:")
    print(result["K_rls"])

    print("\nResumo:")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    plot_all(result, state_idx=0)
