"""Plots for the three full-budget Van der Pol TD3 variants."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_td3_full import INITIALS, ROOT, TEST, read_csv
from plot_td3_study import learning_plots

VARIANTS = ("full_A", "full_B", "full_C")
COLORS = dict(zip(VARIANTS, ("#80522b", "#1865a4", "#15835a")))


def load_best(root, variant, seed):
    folder = root / "evaluation" / variant / str(seed) / "best"
    info = json.loads((folder / "evaluation.json").read_text())
    with np.load(folder / "trace.npz") as data:
        return info["metadata"]["dt"], data["states"], data["actions"]


def trajectory_grid(traces, dest, seed, index):
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    phase, ax_phase = plt.subplots(figsize=(6, 5))
    for label, (dt, states, actions) in traces.items():
        x = states[:, index].astype(np.float64)
        u = actions[:, index].astype(np.float64)
        t = dt * np.arange(len(x))
        norm = np.linalg.norm(x, axis=1)
        rate = 2 * norm[:-1] ** 2 + u ** 2
        y = (x[:, 0], x[:, 1], u, np.r_[0, dt * np.cumsum(rate)], norm, rate)
        for ax, a in zip(axes.flat, y):
            ax.plot(t[:len(a)], a, color=COLORS[label], label=label[-1], linewidth=1.1)
        ax_phase.plot(*x.T, color=COLORS[label], label=label[-1], linewidth=1.)
        ax_phase.scatter(*x[-1], s=18, color=COLORS[label])
    for axis, name in zip(axes.flat, ("x₁", "x₂", "u", "Custo acumulado", "‖x‖₂", "Taxa de custo")):
        axis.set_ylabel(name)
        axis.axvspan(64, 80, alpha=.12, color="grey")
        axis.grid(alpha=.2)
    for axis in axes[-1]:
        axis.set_xlabel("Tempo (s)")
    axes[0, 0].legend(ncols=3)
    title = f"Seed {seed} · condição inicial {tuple(round(v, 6) for v in INITIALS[index])}"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(dest.with_name(dest.name + "_tempo.png"), dpi=150)
    ax_phase.set(xlabel="x₁", ylabel="x₂", title=title)
    ax_phase.legend()
    ax_phase.grid(alpha=.2)
    phase.tight_layout()
    phase.savefig(dest.with_name(dest.name + "_fase.png"), dpi=150)
    plt.close(fig)
    plt.close(phase)


def small_perturbations(traces, output, window):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey=True)
    for col, variant in enumerate(VARIANTS):
        for seed, style in zip((10, 11, 12), ("-", "--", ":")):
            dt, x, _ = traces[variant, seed]
            n = round(window / dt)
            t = dt * np.arange(n + 1)
            for row, radius in enumerate((.1, .01, .001)):
                start = len(TEST) + 8 * row
                norm = np.linalg.norm(x[:n + 1, start:start + 8], axis=-1) / radius
                ax = axes[row, col]
                ax.plot(t, np.maximum(np.nanmedian(norm, axis=1), 1e-10),
                        linestyle=style, color=COLORS[variant], label=f"seed {seed}", linewidth=1.1)
                ax.fill_between(t, np.maximum(np.nanmin(norm, axis=1), 1e-10),
                                np.maximum(np.nanmax(norm, axis=1), 1e-10),
                                color=COLORS[variant], alpha=.10, linewidth=0)
                ax.axhline(1, linewidth=.7, color="grey")
                ax.set_yscale("log")
                ax.grid(alpha=.16)
        axes[0, col].set_title(f"Configuração {variant[-1]}")
        axes[0, col].legend(fontsize=8)
    for row, radius in enumerate((.1, .01, .001)):
        axes[row, 0].set_ylabel(f"‖x(t)‖ / ‖x(0)‖\n‖x(0)‖ = {radius:g}")
    for ax in axes[-1]:
        ax.set_xlabel("Tempo (s)")
    fig.suptitle("Perturbações em oito direções · mediana e faixa por seed")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def cost_summary(root, output):
    rows = read_csv(root / "evaluation" / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for j, group in enumerate(("domain", "near")):
        for variant in VARIANTS:
            selected = sorted((r for r in rows if r["variant"] == variant
                               and r["group"] == group and r["checkpoint_kind"] == "best"),
                              key=lambda r: float(r["seconds"]))
            t = [float(r["seconds"]) for r in selected]
            for i, metric in enumerate(("cost", "tail_cost_rate")):
                val = [float(r[metric + "_mean"]) for r in selected]
                sd = [float(r[metric + "_sd"]) if r[metric + "_sd"] else 0. for r in selected]
                axes[i, j].errorbar(t, val, yerr=sd, marker="o", color=COLORS[variant],
                                    label=variant[-1], capsize=3)
        axes[0, j].legend()
        axes[1, j].set_xlabel("Horizonte (s)")
        axes[0, j].set_title("Domínio" if group == "domain" else "Perturbações")
    axes[0, 0].set_ylabel("Custo acumulado")
    axes[1, 0].set_ylabel("Taxa de custo final")
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results_td3_full")
    args = parser.parse_args()
    root = args.root
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    runs = {f"{v[-1]}/{s}": root / v / str(s) for v in VARIANTS for s in (10, 11, 12)}
    learning_plots(runs, out / "validacao.png", ("cost", "tail_cost_rate", "tail_norm"),
                   "validation.csv", ("Custo sem desconto", "Taxa de custo final", "Norma RMS final"))
    for variant in VARIANTS:
        learning_plots({k: v for k, v in runs.items() if k.startswith(variant[-1])},
                       out / f"criticos_{variant[-1]}.png",
                       ("q1_mean", "target_abs_max", "td1_abs_mean", "critic1_grad_norm", "actor_grad_norm"),
                       "critics.csv", ("Q₁ médio", "Alvo máximo absoluto", "Erro TD absoluto",
                                       "Gradiente de Q₁", "Gradiente do ator"))
    traces = {(v, s): load_best(root, v, s) for v in VARIANTS for s in (10, 11, 12)}
    for seed in (10, 11, 12):
        trace = {v: traces[v, seed] for v in VARIANTS}
        for i, group in ((0, "dominio"), (10, "origem"), (len(TEST) + 16, "pequena")):
            trajectory_grid(trace, out / f"{group}_seed{seed}", seed, i)
    small_perturbations(traces, out / "perturbacoes_ampliadas.png", 10)
    small_perturbations(traces, out / "perturbacoes_80s.png", 80)
    cost_summary(root, out / "custo_horizonte.png")


if __name__ == "__main__":
    main()
