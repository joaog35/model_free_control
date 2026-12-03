"""Summarize saved trials and render the study's deterministic traces."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from td3_study import OUT, evaluate, write_csv


def csv_rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def trajectory_plots(directories, output, initial):
    figure, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
    phase, ax_phase = plt.subplots(figsize=(6, 5))
    for label, directory in directories.items():
        info = json.loads((directory / "evaluation.json").read_text())
        dt = info["metadata"]["dt"]
        index = info["initials"].index(initial)
        with np.load(directory / "trace.npz") as data:
            n = min(len(data["actions"]), round(20 / dt))
            x = data["states"][:n + 1, index].astype(float)
            u = data["actions"][:n, index].astype(float)
        t = dt * np.arange(n + 1)
        tail_start = t[n - n // 5]
        norm = np.linalg.norm(x, axis=1)
        cost = 2 * norm[:-1] ** 2 + u ** 2
        for axis, time, values in zip(axes.flat, [t, t, t[:-1], t, t, t[:-1]],
                                      [x[:, 0], x[:, 1], u, np.r_[0, np.cumsum(cost) * dt], norm, cost]):
            axis.plot(time, values, label=label, linewidth=1.2)
            axis.axvspan(tail_start, t[-1], color="0.7", alpha=.08)
        ax_phase.plot(x[:, 0], x[:, 1], label=label, linewidth=1)
        ax_phase.scatter(x[-1, 0], x[-1, 1], s=12)
    for axis, name in zip(axes.flat, ["x₁", "x₂", "u", "Custo acumulado", "‖x‖₂", "Taxa de custo"]):
        axis.set_ylabel(name)
        axis.grid(alpha=.2)
    for axis in axes[-1]:
        axis.set_xlabel("Tempo (s)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8)
    figure.suptitle(f"Trajetórias a partir de {tuple(initial)}", y=0.95)
    figure.tight_layout(rect=(0, 0, 1, .93))
    figure.savefig(output.with_name(output.name + "_tempo.png"), dpi=160)
    ax_phase.set(xlabel="x₁", ylabel="x₂", title=f"Retrato de fase a partir de {tuple(initial)}")
    ax_phase.grid(alpha=.2)
    ax_phase.legend(fontsize=8)
    phase.tight_layout()
    phase.savefig(output.with_name(output.name + "_fase.png"), dpi=160)
    plt.close(figure)
    plt.close(phase)


def learning_plots(runs, output, fields, filename, names=None):
    fig, axes = plt.subplots(len(fields), 1, figsize=(10, 2.5 * len(fields)), sharex=True)
    for name, run in runs.items():
        if not (run / filename).exists():
            continue
        rows = csv_rows(run / filename)
        n = [int(r["transitions"]) for r in rows]
        for ax, field in zip(axes, fields):
            values = [float(r[field]) if r.get(field) else np.nan for r in rows]
            ax.plot(n, values, label=name, linewidth=1, marker="." if filename == "validation.csv" else None)
    for ax, title in zip(axes, names or fields):
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Transições")
    axes[0].legend(ncols=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def summarize(reference, candidate, extra, run_evaluation, out):
    selected = [reference, candidate, *extra]
    runs = {str(p.parent.relative_to(OUT)): p.parent for p in sorted(OUT.glob("*/*/last.pt"))}
    finalists = {}
    triage_rows = []
    final_rows = []
    for name, run in runs.items():
        trial, seed = name.split("/")
        checkpoint = run / "best.pt"
        meta = json.loads((run / "run.json").read_text())
        val = min(csv_rows(run / "validation.csv"), key=lambda r: (
            int(r["failures"]), float(r["cost"]) + 4 * float(r["tail_cost_rate"])))
        common = dict(trial=trial, seed=int(seed), checkpoint=checkpoint.relative_to(OUT),
                      budget=meta["budget"], **meta["config"])
        triage_rows.append({**common, **val, "parent": meta["parent"],
                            "steps": meta["metadata"]["steps_per_episode"],
                            "horizon": meta["metadata"]["horizon"],
                            "score": float(val["cost"]) + 4 * float(val["tail_cost_rate"])})
        if trial not in selected:
            continue
        dest = out / "holdout" / trial / seed
        if run_evaluation or not (dest / "trajectories.csv").exists():
            evaluate(checkpoint, dest)
        finalists[name] = dest
        for r in csv_rows(dest / "trajectories.csv"):
            norm0 = np.hypot(float(r["x1"]), float(r["x2"]))
            group = "origin" if norm0 == 0 else "near" if norm0 < .1 else "domain"
            final_rows.append({**common, **r, "seed": int(seed), "group": group})
    write_csv(out / "experiments.csv", triage_rows)
    write_csv(out / "holdout_trajectories.csv", final_rows)
    summaries = []
    group_summaries = []
    for trial in selected:
        horizons = sorted({float(r["seconds"]) for r in final_rows if r["trial"] == trial})
        for seconds in horizons:
            rr = [r for r in final_rows if r["trial"] == trial and float(r["seconds"]) == seconds]
            seeds = sorted({r["seed"] for r in rr})
            summaries.append(dict(trial=trial, seconds=seconds, seeds=len(seeds),
                failed_seeds=sum(any(int(r["failed"]) for r in rr if r["seed"] == s) for s in seeds),
                **seed_summary(rr, seeds)))
            for group in ("domain", "near", "origin"):
                group_summaries.append(dict(trial=trial, seconds=seconds, group=group, seeds=len(seeds),
                    **seed_summary([r for r in rr if r["group"] == group], seeds)))
    write_csv(out / "holdout_summary.csv", summaries)
    write_csv(out / "holdout_by_initial_group.csv", group_summaries)
    historical = {
        ("μ=.15; γ=.99" if p.parent.name == "td3_vdp" else
         p.parent.name.removeprefix("td3_vdp_mu1_").replace("gamma09", "γ=.9 ")
         .replace("gamma1", "γ=1 ").replace("_seed", " seed "))
        : p.parent for p in sorted((OUT / "historical").glob("*/evaluation.json"))
    }
    if historical:
        old_holdout = []
        for directory in historical.values():
            info = json.loads((directory / "evaluation.json").read_text())
            dest = out / "historical_holdout" / directory.name
            if run_evaluation or not (dest / "trajectories.csv").exists():
                evaluate(Path(info["checkpoint"]), dest)
            old_holdout.extend({"checkpoint": directory.name, **r}
                               for r in csv_rows(dest / "trajectories.csv"))
        write_csv(out / "historical_holdout_trajectories.csv", old_holdout)
        write_csv(out / "historical_trajectories.csv", [
            {"checkpoint": d.name, **row} for d in historical.values()
            for row in csv_rows(d / "trajectories.csv")])
        for initial, suffix in (([.5, -.5], "dominio"), ([0, 0], "origem")):
            trajectory_plots(historical, out / f"historico_{suffix}", initial)
    paired = {f"{label} (seed 10)": finalists[f"{label}/10"]
              for label in (reference, candidate) if f"{label}/10" in finalists}
    if len(paired) >= 2:
        for initial, suffix in (([-1.85, .65], "dominio"), ([0, 0], "origem")):
            trajectory_plots(paired, out / f"comparacao_{suffix}", initial)
    learning_plots({k: v for k, v in runs.items() if k.endswith("/10")},
                   out / "validacao.png", ("cost", "tail_cost_rate"), "validation.csv",
                   ("Custo sem desconto", "Taxa de custo final"))
    learning_plots({k: v for k, v in runs.items() if k.split("/")[0] in {reference, candidate, "g1", "g1_quiet"}
                    and k.endswith("/10")}, out / "criticos.png",
                   ("q1_mean", "target_q_mean", "td1_abs_mean", "critic1_grad_norm", "actor_grad_norm"),
                   "critics.csv", ("Q₁ médio", "Alvo médio", "Erro TD absoluto", "Gradiente de Q₁", "Gradiente do ator"))


def seed_summary(rows, seeds):
    result = dict(failed_trajectories=sum(int(r["failed"]) for r in rows))
    for field in ("cost", "discounted_cost", "state_cost", "control_cost", "tail_norm",
                  "tail_cost_rate", "saturation", "origin_action"):
        batches = [[float(r[field]) for r in rows if r["seed"] == s and r[field] != ""]
                   for s in seeds]
        means = [np.mean(batch) for batch in batches if batch]
        result[field + "_mean"] = np.mean(means) if means else None
        result[field + "_sd"] = np.std(means, ddof=1) if len(means) > 1 and np.isfinite(means).all() else None
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if any(arg == "--results" or arg.startswith("--results=") for arg in sys.argv[1:]):
        sys.path.insert(0, str((Path(__file__).resolve().parent / '../control_pinn').resolve()))
        from figuras_execucao import main as render_saved

        render_saved()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("reference")
        parser.add_argument("candidate")
        parser.add_argument("--also", action="append", default=[])
        parser.add_argument("--evaluate", action="store_true")
        parser.add_argument("--output", type=Path, default=OUT / "comparison")
        args = parser.parse_args()
        import torch
        torch.set_num_threads(1)
        args.output.mkdir(parents=True, exist_ok=True)
        summarize(args.reference, args.candidate, args.also, args.evaluate, args.output)
