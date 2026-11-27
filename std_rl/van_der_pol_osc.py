import numpy as np
import matplotlib.pyplot as plt
from pol_algs import rls, vector_to_symmetric_matrix, project_matrix_mu
from data_gen import find_stabilizing_K
from van_der_pol_aux import (
    vdp,
    rk4_step,
    linearize_discretize_vdp,
    solve_vdp_chebyshev,
    rollout_vdp_rk4,
    densify_solution
)



# ============================================================
# 1. Treino RLS para Van der Pol usando RK4 na transição
# ============================================================
def train_rls_vdp(
    Ad,
    Bd,
    Q,
    R,
    dt,
    mu_vdp,
    omega,
    max_iter=int(5e3),
    N=100,
    beta=1e3,
    mu=1e-4,
    tolerance=1e-6,
    gamma=1.0,
    noise_std=10.0,
    x0_train=None,
    Q_play=None,
    R_play=None,
    K_initial=None,
    u_clip=None,
    b=1.0,
    verbose=True,
    rng=None,
):
    """
    Treina um ganho linear u = Kx por RLS/Q-learning para o Van der Pol.

    A estrutura segue o rls_on_pol.py/data_gen.py:
    - K_play inicial vem de find_stabilizing_K(Ad, Bd, Q_play, R_play);
    - a amostra usa exploração u_t = K_now x_t + eta;
    - o alvo no próximo passo dentro de rls() continua sendo u_{t+1}=K_now x_{t+1};
    - a transição do estado é o Van der Pol não linear integrado por RK4.
    """
    Q = np.asarray(Q, dtype=float).reshape(2, 2)
    R = np.asarray(R, dtype=float)
    if R.ndim == 0:
        R = R.reshape(1, 1)
    else:
        R = R.reshape(1, 1)

    Ad = np.asarray(Ad, dtype=float).reshape(2, 2)
    Bd = np.asarray(Bd, dtype=float).reshape(2, 1)

    n = 2
    m = 1
    dim_H = n + m
    dim_theta = dim_H * (dim_H + 1) // 2

    if Q_play is None:
        Q_play = np.array([[2.0, 0.0], [0.0, 1.0]])
    if R_play is None:
        R_play = np.array([[2.0]])

    Q_play = np.asarray(Q_play, dtype=float).reshape(2, 2)
    R_play = np.asarray(R_play, dtype=float).reshape(1, 1)

    if K_initial is None:
        K_now = find_stabilizing_K(Ad, Bd, Q_play, R_play)
    else:
        K_now = np.asarray(K_initial, dtype=float).reshape(m, n)

    theta_estim = np.zeros((dim_theta, 1))
    diff_vec = []
    K_hist = [K_now.copy()]

    if rng is None:
        rng = np.random

    if x0_train is None:
        x_t = rng.standard_normal((n, 1)) * 0.1
    else:
        x_t = np.asarray(x0_train, dtype=float).reshape(n, 1)

    for i in range(max_iter):
        P = beta * np.eye(dim_theta)

        for _ in range(N):
            eta_t = rng.normal(0.0, noise_std, size=(m, 1))
            u_t = K_now @ x_t + eta_t

            if u_clip is not None:
                u_min, u_max = u_clip
                u_t = np.clip(u_t, u_min, u_max)

            x_t1 = rk4_step(
                vdp,
                x_t,
                u_t,
                dt,
                mu=mu_vdp,
                omega=omega,
                b=b,
            )

            c_t = (x_t.T @ Q @ x_t + u_t.T @ R @ u_t).item()

            theta_estim, P = rls(
                x_t,
                u_t,
                x_t1,
                c_t,
                K_now,
                theta_estim,
                P,
                gamma=gamma,
            )

            x_t = x_t1

        H_matrix = vector_to_symmetric_matrix(theta_estim, total_dim=dim_H)
        if not np.isfinite(H_matrix).all():
            K_now = np.full_like(K_now, np.nan)
            K_hist.append(K_now.copy())
            diff_vec.append(np.nan)
            break
        H_matrix = project_matrix_mu(H_matrix, mu=mu)

        H_ux = H_matrix[n:, :n]
        H_uu = H_matrix[n:, n:]

        K_new = -np.linalg.solve(H_uu, H_ux)

        finite_gain = np.isfinite(K_new).all()
        matrix_diff = float(np.linalg.norm(K_new - K_now, ord=2)) if finite_gain else np.nan
        diff_vec.append(matrix_diff)
        K_hist.append(K_new.copy())

        if verbose:
            print(f"{i}: ||K_new - K_now|| = {matrix_diff}")

        K_now = K_new

        if not finite_gain:
            break

        if tolerance is not None and matrix_diff < tolerance:
            if verbose:
                print("Convergência do RLS atingida.")
            break

    return {
        "K": K_now,
        "theta": theta_estim,
        "diff_vec": np.array(diff_vec),
        "K_hist": K_hist,
    }


# ============================================================
# 2. Orquestrador: comparação para UMA condição inicial
# ============================================================
def compare_methods_single_x0(
    x0,
    T,
    cheb_N,
    mu,
    omega,
    gamma,
    dt,
    Q=None,
    R=None,
    Ad=None,
    Bd=None,
    rls_kwargs=None,
):
    """
    Orquestra a comparação entre:
    1) RLS/model-free LQR: treina K e avalia no Van der Pol via RK4;
    2) Van Dooren/Chebyshev: resolve o problema pseudoespectral no mesmo custo.

    O resumo usa o custo discreto sem dt para ambos:
        J_RLS = sum_k l(x_k,u_k)
        J_VD  = J_continuous / dt
    mantendo também J_vandooren_continuous no summary.
    """
    if rls_kwargs is None:
        rls_kwargs = {}

    x0 = np.asarray(x0, dtype=float).reshape(2, 1)

    if Q is None:
        Q = np.eye(2)
    if R is None:
        R = np.eye(1)

    Q = np.asarray(Q, dtype=float).reshape(2, 2)
    R = np.asarray(R, dtype=float)
    if R.ndim == 0:
        R = R.reshape(1, 1)
    else:
        R = R.reshape(1, 1)

    if Ad is None or Bd is None:
        _, _, Ad, Bd = linearize_discretize_vdp(dt, mu=mu, omega=omega)

    rls_call_kwargs = dict(
        Ad=Ad,
        Bd=Bd,
        Q=Q,
        R=R,
        dt=dt,
        mu_vdp=mu,
        omega=omega,
    )
    rls_call_kwargs.update(rls_kwargs)

    rls_result = train_rls_vdp(**rls_call_kwargs)
    K_rls = np.mean(rls_result["K_hist"][100:], axis=0)

    sim_rls = rollout_vdp_rk4(
        K_rls,
        x0,
        T,
        dt,
        mu=mu,
        omega=omega,
        Q=Q,
        R=R,
    )

    sol_vd = solve_vdp_chebyshev(
        N=cheb_N,
        T=T,
        mu=mu,
        omega=omega,
        gamma = gamma,
        x0=float(x0[0, 0]),
        v0=float(x0[1, 0]),
        Q=Q,
        R=R,
        dt_for_discrete_cost=dt,
    )

    J_rls = float(sim_rls["J"])
    J_vd_cont = float(sol_vd["J_continuous"])
    J_vd_disc = float(sol_vd["J_discrete"])

    summary = {
        "x0": x0.ravel(),
        "J_rls": J_rls,
        "J_vandooren": J_vd_disc,
        "J_vandooren_discrete": J_vd_disc,
        "J_vandooren_continuous": J_vd_cont,
        "ratio_rls_over_vd": J_rls / J_vd_disc if J_vd_disc != 0 else np.nan,
        "xT_norm_rls": float(np.linalg.norm(sim_rls["X"][-1])),
        "xT_norm_vandooren": float(np.linalg.norm(sol_vd["X"][-1])),
        "vandooren_success": bool(sol_vd["success"]),
        "vandooren_message": sol_vd["message"],
    }

    print(
        f"x0={summary['x0']}: "
        f"J_RLS={J_rls:.6g}, "
        f"J_VD(discreto)={J_vd_disc:.6g}, "
        f"J_VD(contínuo)={J_vd_cont:.6g}, "
        f"J_RLS/J_VD={summary['ratio_rls_over_vd']:.4g}"
    )

    return {
        "K_rls": K_rls,
        "rls_train": rls_result,
        "summary": summary,
        "x0": x0,
        "rls": sim_rls,
        "vandooren": sol_vd,
        "Ad": Ad,
        "Bd": Bd,
        "Q": Q,
        "R": R,
    }


# ============================================================
# 3. Gráficos para UMA condição inicial
# ============================================================
def _get_X(sim):
    return sim["X"] if "X" in sim else sim["x"]


def _get_U(sim):
    return sim["U"] if "U" in sim else sim["u"]


def _control_time_axis(sim):
    t = np.asarray(sim["t"])
    U = np.asarray(_get_U(sim))
    if U.shape[0] == t.shape[0] - 1:
        return t[:-1]
    return t


def plot_state_comparison_single_x0(result, state_idx=0):
    rls = result["rls"]
    vd = result["vandooren"]
    x0 = result["x0"].ravel()

    X_rls = _get_X(rls)
    X_vd = _get_X(vd)

    plt.figure(figsize=(8, 5))
    plt.plot(vd["t"], X_vd[:, state_idx], label=r"Pseudoespectral: $x_1$")
    plt.plot(rls["t"], X_rls[:, state_idx], "--", label=r"RLS: $x_1$")
    plt.title(f"Comparação de estado para x0 = {x0}")
    plt.xlabel("tempo")
    plt.ylabel(r"$x_{1}$")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        "vdp_gamma99.png",
        dpi=300,
        bbox_inches="tight"
    )



def plot_control_comparison_single_x0(result):
    rls = result["rls"]
    vd = result["vandooren"]
    x0 = result["x0"].ravel()

    plt.figure(figsize=(8, 5))
    plt.plot(_control_time_axis(vd), np.asarray(_get_U(vd)).reshape(-1), label="Van Dooren: u")
    plt.plot(_control_time_axis(rls), np.asarray(_get_U(rls)).reshape(-1), "--", label="RLS: u")
    plt.title(f"Comparação de controle para x0 = {x0}")
    plt.xlabel("tempo")
    plt.ylabel("u")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()


def plot_rls_convergence(result):
    plt.figure(figsize=(8, 5))
    plt.plot(result["rls_train"]["diff_vec"])
    plt.xlabel("iteração")
    plt.ylabel(r"$\|K_{k+1}-K_k\|$")
    plt.title("Convergência do RLS")
    plt.yscale("log")
    plt.grid(True)
    plt.tight_layout()


def plot_comparison_single_x0(result, state_idx=0, show=True):
    """
    Plota tudo para uma única condição inicial:
    1) estado escolhido;
    2) controle;
    3) convergência do RLS.
    """
    plot_state_comparison_single_x0(result, state_idx=state_idx)
    plot_control_comparison_single_x0(result)
    plot_rls_convergence(result)

    if show:
        plt.show()


if __name__ == "__main__":
    T = 5.0
    mu = 0.15
    omega = 1.0
    gamma  = .99
    cheb_N = 30
    dt = 1e-2

    _, _, Ad, Bd = linearize_discretize_vdp(dt, mu=mu, omega=omega)
    Q = 2*np.eye(2)
    R = np.array([[1.0]])

    x0 = np.array([.5, -.5])

    result = compare_methods_single_x0(
        x0=x0,
        T=T,
        cheb_N=cheb_N,
        mu=mu,
        omega=omega,
        gamma = gamma,
        dt=dt,
        Q=Q,
        R=R,
        Ad=Ad,
        Bd=Bd,
        rls_kwargs={
            "max_iter": 200,
            "N": 100,
            "beta": 1e3,
            "mu": 1e-4,
            "tolerance": 1e-6,
            "gamma": .99,
            "noise_std": 10.0,
            # Se quiser começar o treino da mesma condição inicial:
            # "x0_train": x0,
            # Se quiser customizar o LQR usado para K_play:
            # "Q_play": np.array([[2.0, 0.0], [0.0, 1.0]]),
            # "R_play": np.array([[2.0]]),
            # "K_initial": np.array([[-1.0, -1.0]]),
            # "verbose": False,
        },
    )

    print("K aprendido pelo RLS:")
    print(result["K_rls"])

    print("Resumo da comparação:")
    print(result["summary"])

    plot_comparison_single_x0(result, state_idx=0)
