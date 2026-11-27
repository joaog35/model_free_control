import numpy as np
from scipy.optimize import OptimizeResult
from scipy import signal
from scipy.interpolate import BarycentricInterpolator

# ============================================================
# Dinâmica do Van der Pol controlado + RK4
# ============================================================
def _as_col(z, rows=None):
    z = np.asarray(z, dtype=float).reshape(-1, 1)
    if rows is not None and z.shape[0] != rows:
        raise ValueError(f"Esperava vetor com {rows} linhas, recebi shape {z.shape}.")
    return z


def _as_scalar(u):
    return float(np.asarray(u, dtype=float).reshape(-1)[0])


def _as_control_weight(R):
    R = np.asarray(R, dtype=float)
    if R.ndim == 0:
        return float(R)
    return float(R.reshape(-1)[0])


def vdp(x, u, omega=1.0, mu=0.15, b=1.0):
    """
    Van der Pol controlado na forma de primeira ordem:

        x1_dot = x2
        x2_dot = -omega**2*x1 + mu*(1 - x1**2)*x2 + b*u

    A função aceita x como shape (2,), (2,1) etc. e retorna sempre shape (2,1),
    que é a convenção usada pelo RLS e pelo RK4.
    """
    x = _as_col(x, rows=2)
    u = _as_scalar(u)

    x1 = float(x[0, 0])
    x2 = float(x[1, 0])

    return np.array(
        [
            [x2],
            [-omega**2 * x1 + mu * (1.0 - x1**2) * x2 + b * u],
        ],
        dtype=float,
    )


def rk4_step(f, x, u, dt, mu=0.15, omega=1.0, b=1.0):
    """
    Um passo RK4 para a dinâmica f(x,u,mu,omega,b).

    Corrige a inconsistência anterior: o RK4 agora passa mu e omega por keyword,
    preservando a assinatura original vdp(x, u, omega, mu) sem trocar os parâmetros.
    """
    x = _as_col(x, rows=2)
    u = np.asarray(u, dtype=float).reshape(-1, 1)

    k1 = f(x, u, mu=mu, omega=omega, b=b)
    k2 = f(x + 0.5 * dt * k1, u, mu=mu, omega=omega, b=b)
    k3 = f(x + 0.5 * dt * k2, u, mu=mu, omega=omega, b=b)
    k4 = f(x + dt * k3, u, mu=mu, omega=omega, b=b)

    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def generate_exploration_data_vdp(
    S,
    R,
    K_play,
    T_steps,
    sigma_eta,
    dt,
    x0=None,
    mu=0.15,
    omega=1.0,
    b=1.0,
):
    """
    Versão Van der Pol de data_gen.generate_exploration_data.

    Mantém a mesma convenção do arquivo data_gen.py:
        u = K_play @ x + eta
        cost = x.T @ S @ x + u.T @ R @ u

    A diferença é que a transição x_{k+1} é obtida por RK4 no sistema não linear.
    """
    S = np.asarray(S, dtype=float).reshape(2, 2)
    R = np.asarray(R, dtype=float)
    K_play = np.asarray(K_play, dtype=float)

    n = 2
    m = K_play.shape[0]
    if R.ndim == 0:
        R = R.reshape(1, 1)
    else:
        R = R.reshape(m, m)

    states = np.zeros((T_steps, n))
    actions = np.zeros((T_steps, m))
    next_states = np.zeros((T_steps, n))
    cost = np.zeros(T_steps)

    if x0 is None:
        x = np.random.randn(n, 1) * 0.1
    else:
        x = _as_col(x0, rows=n)

    for t in range(T_steps):
        noise = np.random.normal(0.0, sigma_eta, size=(m, 1))
        u = K_play @ x + noise
        x_next = rk4_step(vdp, x, u, dt, mu=mu, omega=omega, b=b)

        states[t] = x.ravel()
        actions[t] = u.ravel()
        cost[t] = float(x.T @ S @ x + u.T @ R @ u)
        next_states[t] = x_next.ravel()

        x = x_next

    return states, actions, cost, next_states


# ============================================================
# Linearização e discretização para obter K_play via LQR/DARE
# ============================================================
def linearize_discretize_vdp(
    dt,
    mu=1.0,
    omega=1.0,
    b=1.0,
    x_eq=None,
    u_eq=0.0,
    method="zoh",
):
    """
    Lineariza o Van der Pol controlado e discretiza por ZOH.

    Dinâmica:
        x1_dot = x2
        x2_dot = mu * (1 - x1**2) * x2 - omega**2 * x1 + b * u

    Para que (x_eq, u_eq) seja um equilíbrio exato, deve valer
        x2_eq = 0
        u_eq = omega**2*x1_eq / b.
    Mesmo quando o ponto passado não é equilíbrio, a função retorna a jacobiana
    local nesse ponto.
    """
    if x_eq is None:
        x_eq = np.zeros((2, 1))
    else:
        x_eq = _as_col(x_eq, rows=2)

    x1e = float(x_eq[0, 0])
    x2e = float(x_eq[1, 0])

    Ac = np.array(
        [
            [0.0, 1.0],
            [-omega**2 - 2.0 * mu * x1e * x2e, mu * (1.0 - x1e**2)],
        ],
        dtype=float,
    )

    Bc = np.array([[0.0], [b]], dtype=float)
    C = np.eye(2)
    D = np.zeros((2, 1))

    Ad, Bd, _, _, _ = signal.cont2discrete((Ac, Bc, C, D), dt, method=method)

    return Ac, Bc, Ad, Bd


# ============================================================
# Método pseudoespectral de Chebyshev / Van Dooren
# ============================================================
def cheb(N):
    """
    Pontos de Chebyshev-Gauss-Lobatto e matriz de diferenciação.
    Retorna t em ordem decrescente: 1, ..., -1.
    """
    if N == 0:
        return np.array([1.0]), np.array([[0.0]])

    k = np.arange(N + 1)
    t = np.cos(np.pi * k / N)

    c = np.ones(N + 1)
    c[0] = 2.0
    c[-1] = 2.0
    c = c * (-1.0) ** k

    X = np.tile(t[:, None], (1, N + 1))
    dX = X - X.T

    D = (c[:, None] / c[None, :]) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))

    return t, D


def hermite_initial_guess(t, x0, dx0):
    """
    Chute inicial satisfazendo:
        x(-1) = x0
        x'(-1) = dx0
    onde a derivada é em relação ao tempo normalizado t.
    """
    return x0 + dx0 * (t + 1.0)


def solve_vdp_chebyshev(
    N=30,
    T=10.0,
    mu=1.0,
    omega=1.0,
    gamma = .99,
    x0=1.0,
    v0=0.0,
    Q=None,
    R=None,
    dt_for_discrete_cost=None,
    maxiter=1000,
    ftol=1e-10,
    disp=False,
    u_clip=None,
    collocate_endpoints=False,
):
    """
    Resolve o problema de controle ótimo do Van der Pol pelo método
    pseudoespectral de Chebyshev com IPOPT, usando a formulação escalar de segunda ordem.

    O estado final fica livre. As únicas condições de contorno impostas são:
        x(0) = x0,  v(0) = v0.

    A dinâmica física é avaliada em tau in [0,T], mas a malha de Chebyshev está
    normalizada em s in [-1,1]:
        d/ds = (T/2) d/dtau.

    O funcional otimizado é compatível com o RLS:
        integral (X.T Q X + u.T R u) dtau,
    onde X = [x, v].

    Além do custo contínuo J, a função retorna J_discrete = J/dt quando
    dt_for_discrete_cost é fornecido, para comparar com somatórios sem dt.
    """
    if Q is None:
        Q = np.eye(2)
    if R is None:
        R = np.eye(1)

    Q = np.asarray(Q, dtype=float).reshape(2, 2)
    R_scalar = _as_control_weight(R)

    x0 = float(np.asarray(x0).reshape(-1)[0])
    v0 = float(np.asarray(v0).reshape(-1)[0])

    s, D = cheb(N)
    D2 = D @ D

    # Derivada inicial em relação ao tempo normalizado s.
    dx0_ds = (T / 2.0) * v0
    x_guess = hermite_initial_guess(s, x0, dx0_ds)

    xd_guess = D @ x_guess
    xdd_guess = D2 @ x_guess

    # Da dinâmica:
    # x''_s - (mu*T/2)(1-x^2)x'_s + (T^2/4)(omega^2*x - u) = 0
    u_guess = (
        omega**2 * x_guess
        + (4.0 / T**2) * xdd_guess
        - (2.0 * mu / T) * (1.0 - x_guess**2) * xd_guess
    )

    z0 = np.concatenate([x_guess, u_guess])

    def unpack(z):
        x = z[: N + 1]
        u = z[N + 1 :]
        return x, u

    import casadi as ca

    if not np.isfinite(gamma) or not 0.0 < gamma <= 1.0:
        raise ValueError("gamma deve estar em (0, 1].")
    if dt_for_discrete_cost is None:
        if gamma != 1.0:
            raise ValueError("Informe dt_for_discrete_cost para aplicar desconto.")
        discount = np.ones_like(s)
    else:
        if not np.isfinite(dt_for_discrete_cost) or dt_for_discrete_cost <= 0.0:
            raise ValueError("dt_for_discrete_cost deve ser positivo.")
        discount = gamma ** ((T / 2.0) * (s + 1.0) / dt_for_discrete_cost)

    # Pesos da quadratura trapezoidal nos nós em ordem decrescente.
    spacing = s[:-1] - s[1:]
    weights = (T / 4.0) * (np.r_[spacing, 0.0] + np.r_[0.0, spacing])

    z = ca.SX.sym("z", 2 * (N + 1))
    x, u = unpack(z)
    xd = ca.DM(D) @ x
    v = (2.0 / T) * xd
    integrand = (
        Q[0, 0] * x**2 + 2.0 * Q[0, 1] * x * v
        + Q[1, 1] * v**2 + R_scalar * u**2
    )
    residual = (
        ca.DM(D2) @ x
        - 0.5 * mu * T * (1.0 - x**2) * xd
        + 0.25 * T**2 * (omega**2 * x - u)
    )
    dynamics = residual if collocate_endpoints else residual[1:N]
    nlp = {
        "x": z,
        "f": ca.dot(ca.DM(weights * discount), integrand),
        "g": ca.vertcat(dynamics, x[-1] - x0, xd[-1] - dx0_ds),
    }
    solver = ca.nlpsol("vdp_chebyshev", "ipopt", nlp, {
        "ipopt.max_iter": maxiter,
        "ipopt.bound_relax_factor": 0.0,
        "ipopt.tol": ftol,
        "ipopt.print_level": 5 if disp else 0,
        "ipopt.sb": "no" if disp else "yes",
        "print_time": disp,
    })
    lbx = np.full_like(z0, -np.inf)
    ubx = np.full_like(z0, np.inf)
    if u_clip is not None:
        lbx[N + 1:], ubx[N + 1:] = u_clip
    solution = solver(x0=np.clip(z0, lbx, ubx), lbx=lbx, ubx=ubx, lbg=0.0, ubg=0.0)
    constraints = solution["g"].full().ravel()
    stats = solver.stats()
    res = OptimizeResult(
        x=solution["x"].full().ravel(),
        fun=float(solution["f"]),
        success=stats["success"],
        message=stats["return_status"],
        nit=stats["iter_count"],
        constr_violation=float(np.max(np.abs(constraints))),
    )

    x_opt, u_opt = unpack(res.x)
    xd_opt = D @ x_opt
    v_opt = (2.0 / T) * xd_opt
    tau = (T / 2.0) * (s + 1.0)

    # Para plotagem e comparação, também retornamos tudo em tempo crescente.
    idx = np.argsort(tau)
    t_inc = tau[idx]
    x_inc = x_opt[idx]
    v_inc = v_opt[idx]
    u_inc = u_opt[idx]
    X_inc = np.column_stack([x_inc, v_inc])
    U_inc = u_inc.reshape(-1, 1)

    J_continuous = float(res.fun)
    J_discrete = (
        float(J_continuous / dt_for_discrete_cost)
        if dt_for_discrete_cost is not None
        else None
    )

    out = {
        "success": bool(res.success),
        "message": res.message,
        "cost": J_continuous,
        "J": J_continuous,
        "J_continuous": J_continuous,
        "J_discrete": J_discrete,
        "t_normalized": s,
        "tau_physical": tau,
        "x": x_opt,
        "x_dot_normalized": xd_opt,
        "v_physical": v_opt,
        "u": u_opt,
        "result": res,
        "dynamics_residual_inf": float(np.max(np.abs(constraints[:-2]), initial=0.0)),
        "initial_residual_inf": float(np.max(np.abs(constraints[-2:]))),
        # Convenção usada pelo orquestrador/plots.
        "t": t_inc,
        "X": X_inc,
        "U": U_inc,
    }

    return out


# ============================================================
# Rollout em malha fechada para avaliar K do RLS
# ============================================================
def rollout_vdp_rk4(
    K,
    x0,
    T,
    dt,
    mu=0.15,
    omega=1.0,
    Q=None,
    R=None,
    u_clip=None,
    reference_fun=None,
    b=1.0,
    control_fun=None,
    gamma=1.0,
):
    """
    Simula o Van der Pol em malha fechada usando RK4.

    Convenção:
        u_k = K (x_k - x_ref_k)

    Com control_fun, aplica u_k = control_fun(t_k) em malha aberta.
    O custo retornado em J é descontado e sem multiplicar por dt,
    compatível com a convenção usada no RLS/data_gen.py.
    """
    if Q is None:
        Q = np.eye(2)
    if R is None:
        R = np.eye(1)

    x = _as_col(x0, rows=2)
    K = np.asarray(K, dtype=float)
    Q = np.asarray(Q, dtype=float).reshape(2, 2)
    R = np.asarray(R, dtype=float)
    if R.ndim == 0:
        R = R.reshape(1, 1)
    else:
        R = R.reshape(K.shape[0], K.shape[0])

    n = x.shape[0]
    m = K.shape[0]

    num_steps = int(np.round(T / dt))
    t = np.arange(num_steps + 1, dtype=float) * dt

    x_hist = np.zeros((num_steps + 1, n))
    u_hist = np.zeros((num_steps, m))
    cost_hist = np.zeros(num_steps)

    x_hist[0, :] = x.ravel()

    for k in range(num_steps):
        tk = t[k]

        if control_fun is not None:
            u = _as_col(control_fun(tk), rows=m)
        else:
            x_ref = np.zeros((n, 1)) if reference_fun is None else _as_col(reference_fun(tk), rows=n)
            u = K @ (x - x_ref)

        if u_clip is not None:
            u_min, u_max = u_clip
            u = np.clip(u, u_min, u_max)

        cost_hist[k] = (x.T @ Q @ x + u.T @ R @ u).item()

        x = rk4_step(vdp, x, u, dt, mu=mu, omega=omega, b=b)
        x_hist[k + 1, :] = x.ravel()
        u_hist[k, :] = u.ravel()

    J = float(gamma ** np.arange(num_steps) @ cost_hist)

    return {
        "t": t,
        "x": x_hist,
        "u": u_hist,
        "X": x_hist,
        "U": u_hist,
        "stage_cost": cost_hist,
        "J": J,
        "J_discrete": J,
        "J_continuous_approx": float(dt * J),
        "terminal_norm": float(np.linalg.norm(x_hist[-1, :])),
    }


# Alias sem underscore, caso algum script antigo tenha usado esse nome.
def rolloutvdp_rk4(*args, **kwargs):
    return rollout_vdp_rk4(*args, **kwargs)

def densify_solution(t, X, n_dense=1000):
    """
    Avalia a trajetória em mais pontos usando interpolação.
    """
    t = np.asarray(t).ravel()
    X = np.asarray(X)

    # garante tempo crescente
    idx = np.argsort(t)
    t_sorted = t[idx]
    X_sorted = X[idx]

    t_dense = np.linspace(t_sorted[0], t_sorted[-1], n_dense)

    X_dense = np.zeros((n_dense, X_sorted.shape[1]))

    for j in range(X_sorted.shape[1]):
        interp_j = BarycentricInterpolator(t_sorted, X_sorted[:, j])
        X_dense[:, j] = interp_j(t_dense)

    return t_dense, X_dense