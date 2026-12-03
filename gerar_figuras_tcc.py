"""Gera as duas figuras de Van der Pol para a apresentação do TCC."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.extend(str(ROOT / folder) for folder in ("std_rl", "deep_rl"))

from data_gen import generate_exploration_data
from eval_controler import controller, load_actor
from nominal_control import solve_nominal_lqr
from train_ddpg import VanDerPolControlado
from van_der_pol_lin import linearized_vdp_lqr

SUMMARY = ROOT / "std_rl/results_section3/resumo.json"
CHECKPOINT = ROOT / "deep_rl/td3_vdp_mu1_gamma09_seed10.pt"
SLIDES = "apresentacao_tcc_controle_otimo.tex"
INITIAL = np.array([1.0, 0.0])


def simulate_linear(plant, gain, time):
    states, actions, costs, next_states = generate_exploration_data(
        plant["Ad"], plant["Bd"], plant["Q"], plant["R"], gain,
        len(time) - 1, 0.0, x0=INITIAL, rng=np.random.default_rng(123),
    )
    return np.vstack((states, next_states[-1])), actions[:, 0], costs


def discounted_cost(costs, gamma):
    return float(gamma ** np.arange(len(costs)) @ costs)


def time_grid(horizon, dt):
    steps = round(horizon / dt)
    if steps < 1 or not np.isclose(steps * dt, horizon):
        raise ValueError(f"O horizonte deve ser um múltiplo positivo de {dt:g} s.")
    return np.arange(steps + 1) * dt


def simulate_nonlinear(time, dt, mu, policy):
    env = VanDerPolControlado(dt=dt, mu=mu, seed=0)
    states = np.empty((len(time), 2))
    actions = np.empty(len(time) - 1, dtype=np.float32)
    costs = np.empty(len(actions))
    states[0] = env.resetar(INITIAL)
    for step in range(len(actions)):
        actions[step] = policy(states[step])
        states[step + 1], reward = env.passo(actions[step:step + 1])
        costs[step] = -reward
    return states, actions, costs


def format_cost(cost):
    return f"{cost:.3f}".replace(".", ",")


def save_figure(path, time, series, gamma):
    with plt.rc_context({
        "font.size": 14, "axes.titlesize": 17, "axes.labelsize": 15,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    }):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, layout="constrained")
        for ax, title in zip(axes, (r"Posição $x_1$", r"Velocidade $x_2$", r"Controle $u$")):
            ax.set(title=title, xlabel="Tempo (s)", xlim=(time[0], time[-1]))
            ax.axhline(0, color="0.48", lw=0.9, zorder=1)
            ax.grid(color="0.85", linewidth=0.65, alpha=0.7)
            ax.set_axisbelow(True)

        for label, color, style, (states, actions, costs) in series:
            label = f"{label}  ·  $J$ = {format_cost(costs.sum())}"
            if gamma != 1.0:
                label += rf"  ·  $J_\gamma$ = {format_cost(discounted_cost(costs, gamma))}"
            for column, ax in enumerate(axes[:2]):
                ax.plot(time, states[:, column], color=color, ls=style, lw=1.5, label=label)
            axes[2].stairs(actions, time, baseline=None, color=color, ls=style, lw=1.5)
            print(label)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
        fig.savefig(path, dpi=300)
        plt.close(fig)
    print(f"Figura salva em {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Diretório das figuras.")
    parser.add_argument(
        "--checkpoint", type=Path, default=CHECKPOINT, help="Checkpoint TD3 para avaliação.",
    )
    parser.add_argument("--horizon", type=float, default=5.0, help="Janela de avaliação em segundos.")
    args = parser.parse_args()
    if not np.isfinite(args.horizon) or args.horizon <= 0:
        parser.error("--horizon deve ser finito e positivo.")
    slides = sorted(ROOT.rglob(SLIDES))
    output = args.output_dir or (slides[0].parent if slides else ROOT)
    output.mkdir(parents=True, exist_ok=True)

    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.is_file() else {}
    config = summary.get("config", {})
    horizon = args.horizon
    dt_linear = config.get("dt", 0.1)
    time_linear = time_grid(horizon, dt_linear)
    plant = linearized_vdp_lqr(
        dt=dt_linear, mu=config.get("mu", 1.0),
        Q=config.get("Q", 2 * np.eye(2)), R=config.get("R", np.eye(1)),
    )
    gain = plant["K_lqr"]
    gamma_linear = config.get("gamma", 1.0)
    linear_series = [
        ("LQR (Riccati)", "#174c85", "-", simulate_linear(plant, gain, time_linear)),
    ]
    print(f"x(0)={INITIAL}, T={horizon:g} s")
    print(f"LQR: dt={dt_linear:g} s, sem saturação, u=Kx, K={gain}")
    if len(summary.get("gains", [])) > 1:
        learned = np.asarray(summary["gains"][-1])
        linear_series.append(
            ("Model-free (PI/RLS)", "#c65316", "--",
             simulate_linear(plant, learned, time_linear))
        )
        print(f"PI/RLS: K={learned}")
    else:
        print(f"Ganho model-free indisponível. É necessário o arquivo {SUMMARY} com o ganho final.")
    save_figure(output / "controle_lqr.png", time_linear, linear_series, gamma_linear)

    checkpoint = args.checkpoint
    if not checkpoint.is_file():
        parser.exit(1, f"Para gerar controle_deep_rl.png, é necessário {checkpoint}.\n")

    device = torch.device("cpu")
    metadata = torch.load(checkpoint, map_location=device, weights_only=True)["metadata"]
    dt_deep = metadata["dt"]
    mu = metadata["mu"]
    gamma = metadata["gamma"]
    action_limit = metadata["action_limit"]
    time_deep = time_grid(horizon, dt_deep)
    actor = load_actor(checkpoint, action_limit, device)
    _, _, _, nominal_gain = solve_nominal_lqr(mu=mu)
    controlled = simulate_nonlinear(
        time_deep, dt_deep, mu,
        lambda state: controller(state, actor, -action_limit, action_limit),
    )
    nominal = simulate_nonlinear(
        time_deep, dt_deep, mu,
        lambda state: np.clip(-nominal_gain.ravel() @ state, -action_limit, action_limit),
    )
    save_figure(output / "controle_deep_rl.png", time_deep, [
        ("TD3", "#174c85", "-", controlled),
        ("LQR nominal", "#c65316", "--", nominal),
    ], gamma)
    print(f"TD3: {checkpoint}, dt={dt_deep:g} s, mu={mu:g}, gamma={gamma:g}, limites ±{action_limit:g}")
    print(f"LQR nominal: u=-Kx antes da saturação, K={nominal_gain}")
    print(f"Controle aplicado entre {controlled[1].min():.5f} e {controlled[1].max():.5f}.")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if any(arg == "--results" or arg.startswith("--results=") for arg in sys.argv[1:]):
        sys.path.insert(0, str((Path(__file__).resolve().parent / 'control_pinn').resolve()))
        from figuras_execucao import main as render_saved

        render_saved()
    else:
        main()
