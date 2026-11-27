"""Stage selection, GPU scheduling and final evaluation for pendulum TD3."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pendulum_ablation import VARIANTS
from pendulum_td3 import Pendulum, TEST, VALIDATION, rollout, symmetric, wrap
from td3_study import write_csv

SEEDS = (10, 11, 12)
BUDGET = 100_000
ORIGINAL = Path(__file__).parent / "results_pendulum"
FINAL_POINTS = [(2.65, -3.5), (.085, .10), (.24, -.38), (.85, -.64),
                (1.8, .25), (2.37, -2.), (2.99, .12), (1.15, 2.3)]


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run_path(root, variant, seed):
    stage = "screen" if seed == SEEDS[0] else "confirm"
    return root/stage/variant/str(seed)


def summarize(root, variants, seeds):
    rows = []
    for variant in variants:
        for seed in seeds:
            path = run_path(root, variant, seed)
            if not (path/"last.pt").is_file():
                raise FileNotFoundError(f"Missing completed run in {path}")
            validation = read_csv(path/"validation.csv")
            best = min(validation, key=lambda r: float(r["cost"]))
            last = validation[-1]
            assert int(last["transitions"]) == BUDGET
            rows.append(dict(variant=variant, seed=seed, checkpoint=str(path/"best.pt"),
                             best_step=int(best["transitions"]), cost=float(best["cost"]),
                             stabilization=float(best["stabilization"]), worst=float(best["worst_cost"]),
                             near_limit=float(best["near_limit"]), mirror_gap=float(best["mirror_gap"]),
                             transitions=int(last["transitions"]), updates=int(last["updates"]),
                             elapsed_s=float(last["seconds"])))
    return rows


def launch(root, jobs, devices):
    def lane(position):
        device = devices[position]
        for variant, seed in jobs[position::len(devices)]:
            dest = run_path(root, variant, seed)
            if (dest/"last.pt").is_file():
                continue
            log = dest.parents[1]/"logs"/f"{variant}_{seed}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            with log.open("x") as stream:
                subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("pendulum_ablation.py")),
                                variant, "--seed", str(seed), "--budget", str(BUDGET),
                                "--device", device, "--output", str(dest)],
                               env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        list(executor.map(lane, range(len(devices))))


def screen_select(root):
    results = summarize(root, VARIANTS, SEEDS[:1])
    write_csv(root/"screen.csv", results)
    challengers = sorted((r for r in results if r["variant"] != "baseline"),
                         key=lambda r: r["cost"])[:2]
    candidates = ["baseline"]+[r["variant"] for r in challengers]
    (root/"confirmation_plan.json").write_text(json.dumps(dict(variants=candidates, seeds=SEEDS,
        selection="two lowest mean validation costs among screen variants",
        confirmation_rule="at least 2 paired seed gains and at least 1% mean gain over baseline"), indent=2))
    return candidates


def freeze(root, candidates):
    results = summarize(root, candidates, SEEDS)
    write_csv(root/"confirmation.csv", results)
    scores = {v: np.array([row["cost"] for row in results if row["variant"] == v]) for v in candidates}
    means = {v: float(values.mean()) for v, values in scores.items()}
    eligible = [v for v in candidates[1:] if means[v] < .99*means["baseline"]
                and np.count_nonzero(scores[v] < scores["baseline"]) >= 2]
    winner = min(eligible, key=means.get) if eligible else "baseline"
    finalists = [r for r in results if r["variant"] == winner]
    selected = min(finalists, key=lambda r: r["cost"])
    result = dict(variant=winner, selected=selected, seeds=finalists, mean_validation=means,
                  std_validation={v: float(np.std(cost, ddof=1)) for v,cost in scores.items()},
                  original=str(ORIGINAL/"seed11"/"best.pt"), eligible=eligible,
                  budget=BUDGET, validation=symmetric(VALIDATION).tolist(),
                  test=symmetric(FINAL_POINTS).tolist())
    (root/"frozen.json").write_text(json.dumps(result, indent=2))


def plot_curves(root, folder):
    import matplotlib.pyplot as plt

    for stage, references in (("screen", read_csv(root/"screen.csv")),
                              ("confirm", read_csv(root/"confirmation.csv"))):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        colors = {}
        for row in references:
            variant, seed = row["variant"], row["seed"]
            history = read_csv(Path(row["checkpoint"]).parent/"validation.csv")
            line, = ax.plot([int(r["transitions"]) for r in history], [float(r["cost"]) for r in history],
                            ".-", label=variant if variant not in colors else None,
                            color=colors.get(variant), alpha=1 if seed == "10" else .55)
            colors[variant] = line.get_color()
        ax.set(xlabel="Interações reais de treino", ylabel="Custo médio da validação")
        ax.legend(ncols=2)
        fig.savefig(folder/f"validation_{stage}.png", dpi=155)
        plt.close(fig)


def plot_traces(folder, time, initials, traces, methods):
    import matplotlib.pyplot as plt

    colors = dict(zip(methods, ["tab:orange", "tab:blue", "tab:red", "tab:green"]))
    for i in range(0, len(initials), 2):
        fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True, sharey="row", layout="constrained")
        for j, col in enumerate(axes.T, start=i):
            theta, omega = initials[j]
            prefix = ("A · " if j == 0 else "B · ") if i == 0 else ""
            col[0].set_title(f"{prefix}θ₀={theta:.3f}, ω₀={omega:.3f}")
            for method, (x, u) in traces[j].items():
                c = colors[method]
                col[0].plot(time, x[:, 0], label=method, color=c)
                error = wrap(x[:, 0])
                error[np.r_[False, abs(np.diff(error)) > np.pi]] = np.nan
                col[1].plot(time, error, color=c)
                col[2].plot(time, x[:, 1], color=c)
                col[3].step(time, np.r_[u, u[-1]], where="post", color=c)
            col[-1].set_xlabel("Tempo (s)")
        for ax, label in zip(axes[:, 0], ("θ contínuo (rad)", "Erro periódico (rad)", "ω (rad/s)", "Torque (N m)")):
            ax.set_ylabel(label)
        axes[0, 0].legend(fontsize=8, ncols=2)
        fig.savefig(folder/f"time_{i//2+1:02}.png", dpi=155)
        plt.close(fig)


def evaluate(root, folder):
    from pendulum_evaluate import Reference, evaluation_step, load_policy, metrics, warm_starts

    frozen = json.loads((root/"frozen.json").read_text())
    seed_models = [(r["seed"], load_policy(r["checkpoint"])) for r in frozen["seeds"]]
    original_meta, original_policy = load_policy(frozen["original"])
    plant = Pendulum(**original_meta["plant"])
    assert all(meta["plant"] == asdict(plant) for _, (meta, _) in seed_models)
    initials = np.array(frozen["test"])
    previous = set(map(tuple, symmetric(VALIDATION+TEST)))
    assert set(map(tuple, initials[2:])).isdisjoint(previous)
    chosen_seed = frozen["selected"]["seed"]
    chosen_model = dict(seed_models)[chosen_seed][1]
    gain = plant.lqr_gain()
    folder.mkdir(parents=True)
    time = plant.dt*np.arange(plant.steps+1)

    def lqr(x):
        return -(gain[0]*wrap(x[:, 0])+gain[1]*x[:, 1])
    def step(theta, omega, torque):
        return evaluation_step(plant, theta, omega, torque)

    policies = {"LQR": lqr, "TD3 original": original_policy, "TD3 selecionado": chosen_model}
    selected_traces = {name: rollout(plant, initials, policy, step) for name,policy in policies.items()}
    seed_traces = {seed: rollout(plant, initials, policy, step) for seed, (_, policy) in seed_models}
    ref = Reference(plant)
    rows, attempts, trajectories = [], [], []
    for i, initial in enumerate(initials):
        traces = {name: (x[i], u[i]) for name, (x,u) in selected_traces.items()}
        guesses = warm_starts(plant, initial, traces["LQR"][1], traces["TD3 original"][1], gain)
        guesses["TD3 selecionado"] = traces["TD3 selecionado"][1]
        candidate, results = ref.solve(initial, guesses)
        archive = {"time": time}
        for row in results:
            attempts.append(dict(case=i+1, selected=candidate is not None and row["start"] == candidate[1], **row))
        ref_cost = None
        if candidate is not None:
            ref_cost, start, x, u, optimized, precise, raw = candidate
            traces["IPOPT"] = (x, u)
            archive.update(ipopt_start=start, ipopt_optimized=optimized, ipopt_precise=precise, ipopt_raw_u=raw)
        trajectories.append(traces)
        all_traces = traces | {f"seed_{s}": (x[i],u[i]) for s,(x,u) in seed_traces.items()}
        for name, (x,u) in all_traces.items():
            row = metrics(plant,x,u)
            gap = None if ref_cost is None else row["cost"]-ref_cost
            rows.append(dict(case=i+1, group="A/B" if i<2 else "inédito", method=name,
                             theta0=initial[0], omega0=initial[1], continuous_final=x[-1,0],
                             gap_absolute=gap, gap_percent=None if ref_cost is None or ref_cost <= 1e-12
                             else 100*gap/ref_cost, **row))
            key = name.lower().replace(" ","_")
            archive.update({f"{key}_x":x, f"{key}_u":u})
        np.savez_compressed(folder/f"case_{i+1:02}.npz", **archive)
        write_csv(folder/"metrics.csv", rows)
        write_csv(folder/"ipopt_attempts.csv", attempts)
        print(i+1, ref_cost, sum(r["accepted"] for r in results), flush=True)

    summaries = []
    for method in dict.fromkeys(r["method"] for r in rows):
        for group in ("A/B", "inédito", "todos"):
            subset = [r for r in rows if r["method"] == method and (group == "todos" or r["group"] == group)]
            if not subset:
                continue
            summaries.append(dict(method=method, group=group, count=len(subset),
                                  mean_cost=np.mean([r["cost"] for r in subset]),
                                  stabilization=np.mean([r["stabilized"] for r in subset])))
    seed_rows = [r for r in summaries if r["method"].startswith("seed_")]
    for group in ("A/B", "inédito", "todos"):
        subset = [r for r in seed_rows if r["group"] == group]
        summaries.append(dict(method="TD3 confirmação", group=group, count=len(subset),
            mean_cost=np.mean([r["mean_cost"] for r in subset]),
            std_cost=np.std([r["mean_cost"] for r in subset], ddof=1),
            stabilization=np.mean([r["stabilization"] for r in subset]),
            std_stabilization=np.std([r["stabilization"] for r in subset], ddof=1)))
    write_csv(folder/"summary.csv", summaries)
    plot_curves(root, folder)
    plot_traces(folder,time,initials,trajectories,[*policies,"IPOPT"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen","confirm","freeze","evaluate"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["cuda:0","cuda:1"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "screen":
        launch(args.root, [(v, SEEDS[0]) for v in VARIANTS], args.devices)
        screen_select(args.root)
    elif args.stage == "confirm":
        if (args.root/"screen"/"logs").is_dir():
            # Give the final concurrent writer time to finish saving its model.
            for _ in range(30):
                if all((run_path(args.root, v, SEEDS[0])/"last.pt").is_file() for v in VARIANTS):
                    break
                time.sleep(5)
        candidates = screen_select(args.root)
        launch(args.root, [(v,s) for v in candidates for s in SEEDS[1:]], args.devices)
        freeze(args.root, candidates)
    elif args.stage == "freeze":
        freeze(args.root, screen_select(args.root))
    else:
        evaluate(args.root, args.output or args.root/"evaluation")


if __name__ == "__main__":
    main()
