"""Gera as figuras do Van der Pol não linear para o TCC."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import BarycentricInterpolator

from van_der_pol_aux import rollout_vdp_rk4, solve_vdp_chebyshev
from van_der_pol_lin import linearized_vdp_lqr, solve_discrete_lqr_positive_convention
from van_der_pol_osc import train_rls_vdp


DT, T, MU, OMEGA = .01, 15., 1., 1.
X0 = np.array([.5, -.5])
Q, R = 2 * np.eye(2), np.eye(1)
LIMITS = (-4., 4.)
CHEB_N = 80
HOLD_QUADRATURE_POINTS = 6
BETA, PROJECTION_FLOOR, NOISE_STD = 1e3, 1e-4, 10.
Q_PLAY, R_PLAY = np.diag([2., 1.]), np.array([[2.]])
FEAS_TOL = 1e-7
GAMMAS = (1., .99)
METHODS = (
    ("riccati", "LQR da linearização", "#235789", "-"),
    ("ipopt", "Referência numérica do IPOPT", "#c25420", "--"),
    ("rls", "LQR model-free (ganho médio)", "#23836b", "-."),
)


def safe_array(values):
    values = np.asarray(values)
    return np.where(np.isfinite(values), values, None).tolist()


def summarize_rollout(trace):
    norms = np.linalg.norm(trace["X"], axis=1)
    finite = bool(np.isfinite(norms).all() and np.isfinite(trace["U"]).all()
                  and np.isfinite(trace["J"]))
    return dict(status="finita em [0, 15] s" if finite else "falha numérica",
                custo=trace["J"] if finite else None,
                norma_estado_final=float(norms[-1]) if finite else None,
                norma_estado_max=float(norms.max()) if finite else None,
                controle_abs_max=float(np.max(np.abs(trace["U"]))) if finite else None)


def run_case(gamma, args):
    plant = linearized_vdp_lqr(DT, mu=MU, omega=OMEGA, Q=Q_PLAY, R=R_PLAY)
    A, B = plant["Ad"], plant["Bd"]
    np.testing.assert_allclose(plant["Ac"], [[0, 1], [-1, 1]])
    np.testing.assert_allclose(plant["Bc"], [[0], [1]])
    K_initial = plant["K_lqr"]
    K, P = solve_discrete_lqr_positive_convention(np.sqrt(gamma) * A, np.sqrt(gamma) * B, Q, R)
    F = A + B @ K
    np.testing.assert_allclose(P, Q + K.T @ R @ K + gamma * F.T @ P @ F, atol=1e-9)

    rng = np.random.default_rng(args.seed)
    x0_train = .1 * rng.standard_normal((2, 1))
    train = train_rls_vdp(
        A, B, Q, R, DT, MU, OMEGA, max_iter=args.updates, N=args.samples,
        beta=BETA, mu=PROJECTION_FLOOR, tolerance=None, gamma=gamma, noise_std=NOISE_STD,
        K_initial=K_initial, x0_train=x0_train, u_clip=LIMITS, rng=rng, verbose=False,
    )
    gains = np.asarray(train["K_hist"]).reshape(-1, 2)
    # O índice zero é K inicial. A janela contém somente atualizações efetivas.
    first = args.updates - args.window + 1
    window = gains[first:args.updates + 1]
    usable = len(window) == args.window and np.isfinite(window).all()
    mean = window.mean(axis=0) if usable else np.full(2, np.nan)
    delta = mean - K.ravel()

    sol = solve_vdp_chebyshev(
        N=CHEB_N, T=T, mu=MU, omega=OMEGA, gamma=gamma, x0=X0[0], v0=X0[1],
        Q=Q, R=R, dt_for_discrete_cost=DT, u_clip=LIMITS, collocate_endpoints=True,
    )
    bound_error = float(np.max(np.maximum(LIMITS[0] - sol["U"], sol["U"] - LIMITS[1]), initial=0.))
    feasible = bool(sol["result"].constr_violation <= FEAS_TOL and bound_error <= FEAS_TOL)
    if not (sol["success"] and feasible):
        raise RuntimeError(f"IPOPT γ={gamma}: {sol['message']}; "
                           f"resíduo {sol['result'].constr_violation:g}; violação do controle {bound_error:g}")

    common = dict(mu=MU, omega=OMEGA, Q=Q, R=R, gamma=gamma, u_clip=LIMITS)
    controls = sol["U"].ravel()
    control_interp = BarycentricInterpolator(sol["t"], controls)
    # A ação constante preserva a integral do controle interpolado em cada passo.
    points, weights = np.polynomial.legendre.leggauss(HOLD_QUADRATURE_POINTS)
    steps = np.arange(round(T / DT))[:, None]
    quadrature_times = DT * (steps + (1 + points) / 2)
    hold_actions = control_interp(quadrature_times) @ (weights / 2)
    traces = {
        "riccati": rollout_vdp_rk4(K, X0, T, DT, **common),
        "ipopt": rollout_vdp_rk4(K, X0, T, DT, **common,
                                control_fun=lambda t: hold_actions[round(t / DT)]),
    }
    with np.errstate(over="ignore", invalid="ignore"):
        traces["rls"] = rollout_vdp_rk4(mean[None, :], X0, T, DT, **common)
    details = {name: summarize_rollout(trace) for name, trace in traces.items()}
    if not usable:
        details["rls"]["status"] = "ganho médio indefinido: janela incompleta ou não finita"
    replay_error = np.column_stack([
        np.interp(sol["t"], traces["ipopt"]["t"], traces["ipopt"]["X"][:, i])
        for i in range(2)
    ]) - sol["X"]
    summary = dict(
        gamma=gamma, K_riccati=K.ravel().tolist(), K_medio=safe_array(mean), delta_K=safe_array(delta),
        K_inicial=K_initial.ravel().tolist(), x0_treino=x0_train.ravel().tolist(),
        atualizacoes_registradas=len(gains) - 1,
        iteracoes_com_ganho_nao_finito=np.flatnonzero(~np.isfinite(gains).all(axis=1)).tolist(),
        janela_planejada=[first, args.updates], ganhos_usados=len(window) if usable else 0,
        desvio_padrao_janela=safe_array(window.std(axis=0)) if usable else None,
        media_primeira_metade=safe_array(window[:len(window)//2].mean(axis=0)) if usable and len(window) > 1 else None,
        media_segunda_metade=safe_array(window[len(window)//2:].mean(axis=0)) if usable else None,
        raio_espectral_riccati=float(max(abs(np.linalg.eigvals(F)))),
        raio_espectral_rls=float(max(abs(np.linalg.eigvals(A + B @ mean[None, :])))) if usable else None,
        avaliacao=details,
        ipopt=dict(sucesso=sol["success"], status=sol["message"], viavel=feasible,
                   iteracoes=sol["result"].nit, custo_quadratura=sol["cost"],
                   residuo_dinamica_normalizada=sol["dynamics_residual_inf"],
                   residuo_inicial_normalizado=sol["initial_residual_inf"],
                   violacao_limites=bound_error, controle_abs_max_nos=float(np.max(abs(controls))),
                   controle_abs_max_amostrado_antes_saturacao=float(np.max(abs(hold_actions))),
                   erro_max_estado_reintegrado_nos=safe_array(np.max(abs(replay_error), axis=0))),
    )
    return summary, gains, traces


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=320)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def plot_response(out, summary, traces, name):
    gamma = summary["gamma"]
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 8), sharex=True, layout="constrained")
    for method, label, color, style in METHODS:
        trace = traces[method]
        details = summary["avaliacao"][method]
        if details["custo"] is None:
            label += " (falha)"
        else:
            cost = f"{details['custo']:.3f}".replace(".", ",")
            label += f" · J = {cost}"
        t = trace["t"]
        for i in range(2):
            axes[i].plot(t, trace["X"][:, i], ls=style, color=color, label=label)
        axes[2].step(t, np.r_[trace["U"][:, 0], trace["U"][-1, 0]], where="post",
                     ls=style, color=color, label=label)
    invalid = [label for method, label, _, _ in METHODS if summary["avaliacao"][method]["custo"] is None]
    if invalid:
        axes[0].text(.02, .06, "Falha na avaliação: " + ", ".join(invalid), transform=axes[0].transAxes)
    for ax, label in zip(axes, ("$x_1$ (adim.)", "$x_2$ (adim.)", "$u$ (adim.)")):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    for ax in axes[:2]:
        ax.axhline(0, color=".4", lw=.8, zorder=0)
    axes[0].legend(loc="best", fontsize=9)
    axes[-1].set(xlabel="Tempo (s)", xlim=(0, T))
    fig.suptitle(f"Van der Pol não linear · μ = 1 · T = 15 s · γ = {gamma:g}".replace(".99", ",99"))
    save(fig, out, name)


def plot_gains(out, runs):
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    ax.axhline(0, color=".35", lw=.8)
    for (summary, gains, _), color in zip(runs, ("#235789", "#c25420")):
        label = f"γ = {summary['gamma']:g}".replace(".99", ",99")
        first, last = summary["janela_planejada"]
        delta = gains[1:] - summary["K_riccati"]
        ax.plot(np.arange(1, len(gains)), np.linalg.norm(delta, axis=1),
                color=color, lw=1, label=label)
        ax.axvspan(first - .5, last + .5, color=color, alpha=.10)
        if summary["ganhos_usados"]:
            average_gap = np.linalg.norm(summary["delta_K"])
            ax.axhline(average_gap, color=color, ls="--", lw=1.2,
                       label=f"{label} · ganho médio")
        else:
            ax.text(.02, .04 + .08 * (summary["gamma"] < 1), f"{label} · média indefinida",
                    transform=ax.transAxes, color=color)
    ax.set(xlabel="Iteração de atualização do ganho $j$",
           ylabel=r"$\|K_{\mathrm{RLS},j}-K_{\mathrm{Riccati}}\|_F$",
           title="Distância ao ganho de Riccati")
    ax.grid(alpha=.2)
    ax.legend(ncol=2, fontsize=9)
    save(fig, out, "van_der_pol_diferenca_ganhos")


def write_control_report(out, runs):
    report = [
        "Van der Pol não linear — controles de Riccati e LQR model-free",
        "",
        "Avaliação por RK4 a 0,01 s por passo, em [0, 15] s, com μ = 1.",
        "Condição inicial (0,5; −0,5), Q = 2I e R = 1.",
        "Aplica-se u = clip(Kx, −4, 4), com ação constante durante o passo.",
        "",
    ]
    with (out / "controles_riccati_model_free.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["gamma", "tempo_s", "u_riccati", "u_model_free"])
        for summary, _, traces in runs:
            gamma = summary["gamma"]
            report.append(f"γ = {gamma:g}")
            for method, label, key in (
                ("riccati", "Riccati da linearização", "K_riccati"),
                ("rls", "LQR model-free", "K_medio"),
            ):
                gain = summary[key]
                cost = summary["avaliacao"][method]["custo"]
                report.append(f"  {label}")
                if None in gain:
                    report.append("    Ganho indefinido.")
                else:
                    k1, k2 = gain
                    report.append(f"    K = [{k1:.9f}, {k2:.9f}]")
                    report.append(f"    u = clip(({k1:.9f}) x₁ + ({k2:.9f}) x₂, −4, 4)")
                if cost is None:
                    report.append(f"    {summary['avaliacao'][method]['status']}")
                else:
                    report.append(f"    Custo descontado J = {cost:.6f}")
            first, last = summary["janela_planejada"]
            report.extend([f"  Janela RLS {first}–{last}, {summary['ganhos_usados']} ganhos usados.", ""])
            writer.writerows(zip(
                np.full(len(traces["riccati"]["U"]), gamma),
                traces["riccati"]["t"][:-1],
                traces["riccati"]["U"].ravel(),
                traces["rls"]["U"].ravel(),
            ))
    report.append("Ações aplicadas a cada amostra em controles_riccati_model_free.csv.")
    (out / "report_controles.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--window", type=int, help="Padrão: últimos 20%% das atualizações.")
    parser.add_argument("--samples", type=int, default=100, help="Transições por atualização.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results_nonlinear_vdp")
    args = parser.parse_args()
    if args.window is None:
        args.window = max(1, args.updates // 5)
    if not 1 <= args.window <= args.updates <= 2000 or args.samples < 6:
        parser.error("Use 1 ≤ window ≤ updates ≤ 2000 e samples ≥ 6.")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = []
    for gamma, name in zip(GAMMAS, ("van_der_pol_gamma_1", "van_der_pol_gamma_099")):
        run = run_case(gamma, args)
        runs.append(run)
        plot_response(args.output, run[0], run[2], name)
    plot_gains(args.output, runs)
    write_control_report(args.output, runs)
    with (args.output / "historico_ganhos.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["gamma", "atualizacao", "K1", "K2", "delta_K1", "delta_K2", "usado_na_media"])
        for summary, gains, _ in runs:
            first, last = summary["janela_planejada"]
            for j, (gain, delta) in enumerate(zip(gains, gains - summary["K_riccati"])):
                used = bool(summary["ganhos_usados"] and first <= j <= last)
                writer.writerow([summary["gamma"], j, *gain, *delta, int(used)])
    report = dict(
        parametros=dict(mu=MU, omega=OMEGA, b=1., T_segundos=T, dt_segundos=DT, x0=X0.tolist(),
                        Q=Q.tolist(), R=R.tolist(), limites_controle=LIMITS, seed=args.seed,
                        atualizacoes_planejadas=args.updates, tamanho_janela=args.window,
                        amostras_por_atualizacao=args.samples, passos_avaliacao=round(T / DT),
                        beta=BETA, piso_projecao=PROJECTION_FLOOR, exploracao_desvio_padrao=NOISE_STD,
                        Q_inicializacao=Q_PLAY.tolist(), R_inicializacao=R_PLAY.tolist(),
                        chebyshev_grau=CHEB_N, chebyshev_nos=CHEB_N + 1,
                        pontos_quadratura_por_passo=HOLD_QUADRATURE_POINTS, tolerancia_viabilidade=FEAS_TOL),
        convencoes=dict(ganho="u = Kx, com saturação", planta="Van der Pol não linear, RK4 com ação constante por passo",
                        custo="sum_k gamma**k * (x[k]' Q x[k] + u[k]' R u[k]), sem dt e sem custo terminal",
                        ipopt="CasADi, Chebyshev com colocação inclusive nos extremos, estado final livre, "
                              "quadratura trapezoidal com gamma**(t/dt); média do controle interpolado "
                              "em cada intervalo por quadratura de Gauss–Legendre, mantida no passo RK4",
                        rls="Treino por orçamento fixo, média aritmética dos ganhos da janela final"),
        casos=[run[0] for run in runs],
    )
    (args.output / "resumo.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
