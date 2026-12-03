"""Experimento da Seção 3: PI/RLS com novas transições da planta linear.

Execute da raiz: python std_rl/section3_lqr.py
A configuração segue os argumentos nomeados dos orquestradores em std_rl.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from data_gen import generate_exploration_data
from pol_algs import rls, s_vec, vector_to_symmetric_matrix
from van_der_pol_lin import linearized_vdp_lqr


def regressors(states, actions, next_states, K, gamma):
    # s_vec extrai o triângulo superior sem escala; a reconstrução existente
    # divide os coeficientes cruzados por 2 para representar z.T @ Theta @ z.
    rows = []
    for x, u, xn in zip(states, actions, next_states):
        z = np.r_[x, u].reshape(3, 1)
        zn = np.r_[xn, K @ xn].reshape(3, 1)
        rows.append(s_vec(z @ z.T - gamma * zn @ zn.T).ravel())
    return np.array(rows)


def evaluate(A, B, Q, R, K):
    F = A + B @ K
    rho = float(np.max(np.abs(np.linalg.eigvals(F))))
    if rho >= 1:
        return {'rho': rho, 'mean_cost': None, 'costs': None}
    W = Q + K.T @ R @ K
    P = solve_discrete_lyapunov(F.T, W)
    np.testing.assert_allclose(P - F.T @ P @ F, W, atol=1e-10)
    initials = np.array([[1., 0.], [0., 1.], [1., 1.]])
    costs = np.einsum('bi,ij,bj->b', initials, P, initials)
    return {'rho': rho, 'mean_cost': float(costs.mean()), 'costs': costs.tolist()}


def run_experiment(N=400, max_iter=20, beta=1e6, tolerance=1e-3,
                   gamma=1., noise_std=.2, seed=123, dt=.1, T=15., mu=1.,
                   Q=None, R=None, initial_gain=None, initial=None):
    Q = 2 * np.eye(2) if Q is None else np.asarray(Q, dtype=float)
    R = np.eye(1) if R is None else np.asarray(R, dtype=float)
    if min(N, max_iter, round(T / dt)) < 1 or beta <= 0 or not 0 < gamma <= 1:
        raise ValueError('Número de amostras, iterações, horizonte, beta ou desconto inválido')
    plant = linearized_vdp_lqr(dt=dt, mu=mu, Q=Q, R=R)
    A, B, Kstar = plant['Ad'], plant['Bd'], plant['K_lqr']
    rng = np.random.default_rng(seed)
    K = np.asarray([[0., -1.5]] if initial_gain is None else initial_gain, dtype=float).reshape(1, 2)
    x0 = np.asarray([1., 0.] if initial is None else initial, dtype=float).reshape(2)
    x = x0.copy()
    theta = np.zeros((6, 1))
    gains, evaluations, batches = [K.copy()], [evaluate(A, B, Q, R, K)], []
    for j in range(max_iter):
        # A/B aparecem somente na coleta (planta) e avaliação externa.
        states, actions, costs, next_states = generate_exploration_data(
            A, B, Q, R, K, N, noise_std, x0=x, rng=rng)
        psi = regressors(states, actions, next_states, K, gamma)
        if j == 0:
            first_psi = psi.copy()
        P = beta * np.eye(6)
        for state, action, cost, xn in zip(states, actions, costs, next_states):
            theta, P = rls(state[:, None], action[:, None], xn[:, None],
                           cost, K, theta, P, gamma=gamma)
        H = vector_to_symmetric_matrix(theta, 3)
        min_uu = float(np.linalg.eigvalsh(H[2:, 2:]).min())
        if min_uu <= 0:
            raise RuntimeError(f'Theta_uu não positiva no lote {j}: {min_uu}')
        Kn = -np.linalg.solve(H[2:, 2:], H[2:, :2])
        delta = float(np.linalg.norm(Kn - K, 'fro'))
        batches.append({'iteration': j, 'delta_K': delta, 'min_eigenvalue_uu': min_uu,
                        'bellman_residual_norm': float(np.linalg.norm(psi @ theta.ravel() - costs))})
        gains.append(Kn.copy())
        evaluations.append(evaluate(A, B, Q, R, Kn))
        x = next_states[-1].copy()
        K = Kn
        if delta <= tolerance:
            break
    zero = generate_exploration_data(A, B, Q, R, gains[0], N, 0., x0=x0,
                                     rng=np.random.default_rng(seed))
    zero_psi = regressors(zero[0], zero[1], zero[3], gains[0], gamma)
    diagnostics = {}
    for label, matrix in [('sem_exploracao', zero_psi), ('com_exploracao', first_psi)]:
        diagnostics[label] = {'rank': int(np.linalg.matrix_rank(matrix)),
                              'singular_values': np.linalg.svd(matrix, compute_uv=False).tolist()}
    responses = []
    for gain in [gains[0], K, Kstar]:
        s, u, _, sn = generate_exploration_data(A, B, Q, R, gain, round(T/dt), 0.,
                                               x0=x0, rng=np.random.default_rng(seed))
        responses.append((np.vstack([s, sn[-1]]), u))
    summary = {'config': dict(N=N, max_iter=max_iter, beta=beta, tolerance=tolerance,
                              gamma=gamma, noise_std=noise_std, seed=seed, dt=dt, T=T,
                              mu=mu, Q=Q.tolist(), R=R.tolist(), forgetting_factor=1.,
                              initial_gain=gains[0].tolist(), initial=x0.tolist()),
               'A': A.tolist(), 'B': B.tolist(), 'K_star': Kstar.tolist(),
               'reference': evaluate(A, B, Q, R, Kstar), 'gains': np.array(gains).tolist(),
               'evaluations': evaluations, 'batches': batches, 'diagnostics': diagnostics,
               'updates': len(batches), 'converged': delta <= tolerance,
               'final_gain_error': float(np.linalg.norm(K - Kstar, 'fro'))}
    return summary, responses, first_psi, zero_psi


def plot_results(result, responses, output):
    paths = []
    def save(fig, name):
        fig.tight_layout()
        for suffix in ['pdf', 'png']:
            path = output / f'{name}.{suffix}'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            paths.append(str(path.resolve()))
        plt.close(fig)
    gains = np.array(result['gains'])
    j = np.arange(len(gains))
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(j, [e['mean_cost'] for e in result['evaluations']], 'o-', label='Iteração de políticas')
    axes[0].axhline(result['reference']['mean_cost'], ls='--', color='black', label='Referência de Riccati')
    axes[0].set_ylabel('Custo médio infinito')
    axes[1].semilogy(j, np.linalg.norm(gains - np.array(result['K_star']), axis=(1, 2)), 'o-', label='Erro do ganho')
    axes[1].set_ylabel(r'$\|K_j-K^\star\|_F$')
    axes[2].plot(j, [e['rho'] for e in result['evaluations']], 'o-', label='Raio espectral')
    axes[2].axhline(1, ls='--', color='red', label='Limite de estabilidade')
    axes[2].set_ylabel(r'$\rho(A+BK_j)$')
    axes[2].set_xlabel('Iteração de política j')
    axes[2].set_xticks(j)
    for ax in axes:
        ax.grid(True, which='both', alpha=.3)
        ax.legend()
    save(fig, 'convergencia_politicas')
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    styles = [('Inicial $K_0$', '-', 'C0', 2.), ('Aprendido', '--', 'C1', 2.5),
              (r'Riccati $K^\star$', ':', 'black', 1.6)]
    for (states, controls), (label, ls, color, width) in zip(responses, styles):
        t = np.arange(len(states)) * result['config']['dt']
        for i in range(2):
            axes[i].plot(t, states[:, i], label=label, ls=ls, color=color, lw=width)
        axes[2].step(t[:-1], controls[:, 0], where='post', label=label, ls=ls, color=color, lw=width)
    for ax, label in zip(axes, ['$x_1(t)$', '$x_2(t)$', '$u(t)$']):
        ax.set_ylabel(label)
        ax.grid(True, alpha=.3)
        ax.legend()
    axes[2].set_xlabel('Tempo (s)')
    save(fig, 'resposta_malha_fechada')
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label in [('sem_exploracao', 'Sem exploração'), ('com_exploracao', r'Exploração $\sigma=0{,}2$')]:
        diag = result['diagnostics'][key]
        ax.semilogy(np.arange(1, 7), diag['singular_values'], 'o-', label=f"{label}; posto {diag['rank']}")
    ax.set_xlabel('Índice do valor singular')
    ax.set_ylabel(r'Valor singular de $\Psi$')
    ax.set_xticks(np.arange(1, 7))
    ax.grid(True, which='both', alpha=.3)
    ax.legend()
    save(fig, 'efeito_exploracao')
    return paths


if __name__ == '__main__':
    import sys

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / 'control_pinn'))
    import ajuste_lqr
    from execucao import compare, run

    argv = sys.argv[1:]
    cli = argparse.ArgumentParser(description=__doc__)
    preset = here / 'rls.json'
    catalog = here / 'pesos.json'
    methods = ('rls', 'riccati')
    if any(arg == '--results' or arg.startswith('--results=') for arg in argv):
        from figuras_execucao import main as render_saved

        render_saved(argv)
    elif '--compare' in argv:
        compare(cli, ajuste_lqr, 'lqr', methods, preset, catalog, argv)
    else:
        run(cli, ajuste_lqr, 'lqr', methods, preset, catalog, argv)
