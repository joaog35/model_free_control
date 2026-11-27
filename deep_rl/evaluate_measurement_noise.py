"""Evaluate best and final policies on paired, fixed measurement noise."""
import argparse
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_ddpg_td3 import ROOT, SEEDS, read_json, write_json
from eval_controler import load_actor
from evaluate_ddpg_td3 import COLORS, pendulum_cases, vdp_test
from vdp_nominal_reference import specification as vdp_specification
from measurement_noise_study import CONDITIONS, SYSTEMS, noise_bank, pend_trace, source_config
from pendulum_evaluate import draw_time_panels, evaluation_step
from pendulum_td3 import Pendulum
from reselect_td3 import batch_rollout, evaluate
from reuse_td3_comparison import rows
from td3_study import write_csv
from train_ddpg import VanDerPolControlado as ControlledVanDerPol

KINDS = ("best", "last")
FIELDS = ("discounted_cost", "cost", "success", "effort", "saturation", "failed")
A, B = ("A_g1", "A_g099"), ("B_g099", "B_g098")
REFERENCE = ROOT / "results_pendulum_ablation/evaluation/comparacao_pendulo_gamma"


def test_data(system):
    if system == "vdp":
        return vdp_test(system, None)
    frozen = read_json(ROOT / "results_pendulum_ablation/frozen.json")["test"]
    assert frozen[0] == [2.65, -3.5]
    return dict(points=[dict(x=x, group="A/B" if i < 2 else "inédito")
                        for i, x in enumerate(frozen)])


def assessment(system, condition, out):
    run_dir = out / system / condition
    dest = run_dir / "evaluation"
    dest.mkdir(exist_ok=True)
    data = test_data(system)
    initials = np.asarray([p["x"] for p in data["points"]])
    gamma, noisy = CONDITIONS[condition]
    sigma = read_json(out / "study.json")["sigma"][system]
    dt, seconds, limit = (.01, 80., 4.) if system == "vdp" else (.02, 10., 2.)
    intervals = round(seconds / dt)
    seed, reps, measurement = noise_bank(system, "test", noisy, np.asarray(sigma), intervals, len(initials))
    tiled = np.tile(initials, (reps, 1))
    details = []
    for algorithm in ("td3", "ddpg"):
        for train_seed in SEEDS:
            path = run_dir / algorithm / str(train_seed)
            run = read_json(path / "run.json")
            assert (path / "last.pt").is_file()
            assert run["measurement"]["enabled"] == noisy
            prior = read_json(source_config(system, train_seed, algorithm) / "run.json")
            cfg = "config" if system == "vdp" else "td3"
            assert run[cfg] == prior[cfg] | {"gamma": gamma}
            assert run["budget"] == prior["budget"]
            assert run["validation"] == prior["validation"]
            if system == "vdp":
                assert run["metadata"] == prior["metadata"] | {"gamma": gamma}
            else:
                assert run["plant"] == prior["plant"] | {"gamma": gamma}
                assert run["variant"] == prior["variant"]
            assert run["device"].startswith("cuda")
            validation = run["validation"]
            val_x = ([p["x"] for p in validation["points"]] if system == "vdp" else validation)
            assert set(map(tuple, initials)).isdisjoint(map(tuple, val_x))
            curves = rows(path / "validation.csv")
            assert int(curves[-1]["transitions"]) == run["budget"]
            for kind in KINDS:
                ckpt = torch.load(path / f"{kind}.pt", map_location="cpu", weights_only=True)
                assert ckpt["config"]["gamma"] == gamma
                assert ckpt["config"]["policy_noise"] == 0.
                assert ckpt["config"]["policy_delay"] == (2 if algorithm == "td3" else 1)
                assert ("critic2" in ckpt) == (algorithm == "td3")
                ranking = min(curves, key=lambda r: (int(r.get("failures", 0)),
                                                      float(r.get("score", r["cost"]))))
                selected = int((ranking if kind == "best" else curves[-1])["transitions"])
                assert selected == ckpt["metadata"]["transitions"]
                actor = load_actor(str(path / f"{kind}.pt"), limit, "cpu")
                if system == "pendulum":
                    plant = Pendulum(**run["plant"])
                    trace = pend_trace(actor, plant, tiled, measurement,
                                       lambda *args: evaluation_step(plant, *args))
                    # Case tags repeat in each realization.
                    case_rows = list(pendulum_cases(plant, tiled, *trace))
                else:
                    trace = batch_rollout(actor, run["metadata"], tiled, seconds,
                                          measurement=measurement)
                    case_rows = evaluate(trace, run["metadata"], dict(points=data["points"] * reps), seconds)
                    for row in case_rows:
                        row.update(success=row["settled"], effort=row["control_cost"])
                    trace = trace[0].transpose(1, 0, 2), trace[1].T
                for i, row in enumerate(case_rows):
                    replicate, case = divmod(i, len(initials))
                    details.append(row | dict(algorithm=algorithm, seed=train_seed, checkpoint=kind,
                                              transitions=selected, replicate=replicate, case=case,
                                              group=data["points"][case]["group"]))
                np.savez_compressed(dest / f"{algorithm}_{train_seed}_{kind}.npz",
                                    states=trace[0].reshape(reps, len(initials), intervals+1, 2),
                                    actions=trace[1].reshape(reps, len(initials), intervals))
    write_csv(dest / "cases.csv", details)
    write_json(dest / "protocol.json", dict(initials=initials.tolist(), dt=dt, seconds=seconds,
                                          test_seed=seed, replicates=reps, gamma=gamma,
                                          measurement_enabled=noisy, sigma=sigma,
                                          measurement_sha256=(hashlib.sha256(measurement.tobytes()).hexdigest()
                                                              if noisy else None)))
    summaries, per_seed = aggregate(details, reps)
    write_csv(dest / "by_seed.csv", per_seed)
    write_csv(dest / "summary.csv", summaries)


def sd(values):
    return (float(np.std(values, ddof=1)) if len(values) > 1 and np.isfinite(values).all()
            else (0. if len(values) == 1 and np.isfinite(values).all() else np.nan))


def mean(rows_, field):
    return float(np.mean([r[field] for r in rows_]))


def aggregate(details, reps):
    summaries, per_seed = [], []
    for alg in ("td3", "ddpg"):
        for kind in KINDS:
            pool = [r for r in details if r["algorithm"] == alg and r["checkpoint"] == kind]
            selected = [r for r in pool if r["seed"] == SEEDS[0]]
            cases = sorted({r["case"] for r in selected})
            grouped = {(r["seed"], r["case"], r["replicate"]): r for r in pool}
            seed_means = []
            for seed in SEEDS:
                sample = [r for r in pool if r["seed"] == seed]
                row = dict(algorithm=alg, checkpoint=kind, seed=seed, transitions=sample[0]["transitions"])
                for field in FIELDS:
                    row[field] = mean(sample, field)
                seed_means.append(row)
                per_seed.append(row)
            row = dict(algorithm=alg, checkpoint=kind, rollouts=len(pool), failures=sum(r["failed"] for r in pool))
            for field in FIELDS:
                values = [r[field] for r in seed_means]
                row[field] = float(np.mean(values))
                row[field + "_seed_sd"] = sd(values)
                row[field + "_noise_sd"] = float(np.mean([
                    sd([grouped[seed, case, rep][field] for rep in range(reps)])
                    for seed in SEEDS for case in cases]))
            summaries.append(row)
    return summaries, per_seed


def nominal_reference(gamma, meta, initial, local_folder=None):
    if gamma == .98 and local_folder is not None:
        stem = local_folder / "nominal_ipopt"
        if not stem.with_suffix(".npz").exists():
            return None
        info = read_json(stem.with_suffix(".json"))
        source_plant = info["plant"]
        state_key, action_key = "states", "controls"
    elif gamma in (1., .99) and REFERENCE.with_suffix(".npz").exists():
        stem = REFERENCE
        info = read_json(stem.with_suffix(".json"))
        source_plant = next(r["plant"] for r in info["runs"] if r["plant"]["gamma"] == gamma)
        key = f"gamma_{gamma:.2f}_ipopt"
        state_key, action_key = key + "_x", key + "_u"
    else:
        return None
    if source_plant != meta or not np.array_equal(initial, info["initial"]) or info["terminal_cost"] != 0:
        return None
    with np.load(stem.with_suffix(".npz")) as ref:
        states, actions = ref[state_key], ref[action_key]
    if len(actions) != round(meta["T"]/meta["dt"]) or abs(actions).max() > meta["u_max"] + 1e-8:
        return None
    return states, actions


def vdp_nominal_reference(root, condition):
    # The deterministic nominal problem is shared by both γ = 0.99 conditions.
    source = "A_g099" if condition == "B_g099" else condition
    stem = root / "vdp" / source / "nominal_ipopt"
    if not stem.with_suffix(".npz").exists():
        return None
    metadata = read_json(stem.with_suffix(".json"))
    if metadata["specification"] != vdp_specification(root, condition):
        return None
    with np.load(stem.with_suffix(".npz")) as ref:
        return ref["states"], ref["controls"], float(ref["cost"])


def label_number(value, decimals=3):
    return f"{float(value):.{decimals}f}".replace(".", ",")


def trajectory_title(system, run, protocol, initial):
    noisy = protocol["measurement_enabled"]
    regime = "Medições ruidosas" if noisy else "Medições sem ruído"
    fmt = lambda x: f"{x:g}"
    sigma_1, sigma_2 = map(fmt, protocol["sigma"] if noisy else (0, 0))
    if system == "pendulum":
        plant = run["plant"]
        name = "Pêndulo invertido"
        physics = (f"m = {fmt(plant['m'])} kg · l = {fmt(plant['l'])} m · "
                   f"g = {fmt(plant['g'])} m/s² · b = {fmt(plant['b'])} N·m·s/rad · "
                   f"|u| ≤ {fmt(plant['u_max'])} N·m")
        cost = (f"qθ = {fmt(plant['q_theta'])} · qω = {fmt(plant['q_omega'])} · "
                f"r = {fmt(plant['r'])}")
        ic = f"(θ₀, ω₀) = ({fmt(initial[0])} rad, {fmt(initial[1])} rad/s) · topo θ = 0 mod 2π"
        sensor = rf"$\sigma_{{\theta}} = {sigma_1}$ rad · $\sigma_{{\omega}} = {sigma_2}$ rad/s"
    else:
        meta = run["metadata"]
        plant = ControlledVanDerPol(dt=meta["dt"], mu=meta["mu"])
        name = "Van der Pol"
        physics = f"μ = {fmt(plant.mu)} · u ∈ [−{fmt(meta['action_limit'])}, {fmt(meta['action_limit'])}]"
        cost = f"Q = diag({fmt(plant.Q[0,0])}, {fmt(plant.Q[1,1])}) · R = {fmt(plant.R)}"
        ic = f"$(x_1(0), x_2(0))$ = ({initial[0]:.3f}; {initial[1]:.3f})"
        sensor = rf"$\sigma_{{x_1}} = {sigma_1}$ · $\sigma_{{x_2}} = {sigma_2}$"
    timing = f"Δt = {fmt(protocol['dt'])} s · T = {fmt(protocol['seconds'])} s"
    return "\n".join((f"{name} · {regime}", f"{physics} · {timing}",
                      f"{ic} · {cost}", f"{sensor} · sem ruído de processo"))


def plot_group(root, system, conditions, kind, output=None):
    historical_pendulum = system == "pendulum"
    # Match the historical two-discount pendulum panel (1980 x 1332 px).
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.4), sharex=True, sharey="row",
                             layout="constrained")
    styles = {"td3": ("tab:green", "--"), "ddpg": ("tab:blue", "-")}
    # Seed, case and sensor realization are fixed independently of costs.
    seed, index, replicate = SEEDS[0], 0, 0
    for column, condition in zip(axes.T, conditions):
        base = root / system / condition
        folder = base / "evaluation"
        config = read_json(folder / "protocol.json")
        initial = config["initials"][index]
        time = np.arange(round(config["seconds"]/config["dt"]) + 1)*config["dt"]
        gamma_label = f'{config["gamma"]:g}'
        column[0].set_title(f"$\\gamma = {gamma_label}$")
        case_costs = {r["algorithm"]: r["discounted_cost"] for r in rows(folder/"cases.csv")
                      if (r["checkpoint"], r["seed"], r["case"], r["replicate"]) ==
                      (kind, str(seed), str(index), str(replicate))}
        for algo in ("ddpg", "td3"):
            with np.load(folder / f"{algo}_{seed}_{kind}.npz") as trace:
                x = trace["states"][replicate, index]
                u = trace["actions"][replicate, index]
            color, line = styles[algo]
            label = f"{algo.upper()} model-free  ·  $J$ = {label_number(case_costs[algo])}"
            draw_time_panels(column, time, x, u, color, label, line)
        if historical_pendulum:
            run = read_json(base / "td3/10/run.json")
            ref = nominal_reference(config["gamma"], run["plant"], initial, local_folder=base)
            if ref is not None:
                reference = (*ref, float(sum(Pendulum(**run["plant"]).costs(*ref))))
            else:
                reference = None
        else:
            reference = vdp_nominal_reference(root, condition)
        if reference is not None:
            xs, us, cost = reference
            label = f"IPOPT nominal determinístico  ·  $J$ = {label_number(cost)}"
            draw_time_panels(column, time, xs, us, "tab:orange", label)
        column[2].set(xlabel="Tempo (s)", xlim=(0, config["seconds"]))
        column[0].legend(fontsize=9, loc="upper right")
    labels = (("$x_1$", "$x_2$", "$u$") if not historical_pendulum else
              (r"$\theta$ (rad)", r"$\omega$ (rad/s)", r"$u$ (N$\cdot$m)"))
    for ax, label in zip(axes[:, 0], labels):
        ax.set_ylabel(label)
    for ax in axes.flat:
        ax.grid(alpha=.22)
    if output is not None:
        run = read_json(root / system / conditions[0] / "td3" / str(seed) / "run.json")
        protocol = read_json(root / system / conditions[0] / "evaluation" / "protocol.json")
        fig.suptitle(trajectory_title(system, run, protocol, protocol["initials"][index]), fontsize=11)
        group = "ruido_medicao" if protocol["measurement_enabled"] else "deterministico"
        target = output / f"{system}_{group}.png"
    else:
        if historical_pendulum:
            fig.suptitle(r"$(\theta_0,\omega_0)=(2{,}65;\,-3{,}50)$" "\n"
                         r"$m=1\,\mathrm{kg},\quad l=1\,\mathrm{m},\quad "
                         r"g=9{,}81\,\mathrm{m/s^2},\quad b=0{,}1\,\mathrm{N\,m\,s/rad},\quad "
                         r"|u|\leq2\,\mathrm{N\,m}$")
        else:
            a, b = (label_number(i) for i in initial)
            fig.suptitle(f"$(x_1(0), x_2(0))$ = ({a}; {b})")
        target = root / system / f"trajectories_{conditions[0][0]}_{kind}.png"
    fig.savefig(target, dpi=180)
    plt.close(fig)


def plot_validation(root, system):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    for ax, condition in zip(axes.flat, CONDITIONS):
        for algo in ("td3", "ddpg"):
            histories = [rows(root / system / condition / algo / str(seed) / "validation.csv")
                         for seed in SEEDS]
            x = [int(r["transitions"]) for r in histories[0]]
            y = np.asarray([[float(r["cost"]) for r in h] for h in histories])
            avg, deviation = y.mean(axis=0), y.std(axis=0, ddof=1)
            ax.plot(x, avg, color=COLORS[algo], label=algo.upper())
            ax.fill_between(x, np.maximum(0, avg-deviation), avg+deviation, color=COLORS[algo], alpha=.15)
            for line in y:
                ax.plot(x, line, color=COLORS[algo], alpha=.27, linewidth=.7)
        ax.set_title(condition)
        ax.set_ylabel("Custo de validação")
        ax.grid(alpha=.18)
    matched = axes[0, 1], axes[1, 0]
    ceiling = max(ax.get_ylim()[1] for ax in matched)
    for ax in matched:
        ax.set_ylim(0., ceiling)
    for ax in axes[-1]:
        ax.set_xlabel("Interações")
    axes[0, 0].legend()
    fig.savefig(root / system / "validation.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--system", choices=SYSTEMS)
    p.add_argument("--condition", choices=CONDITIONS)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--best-figures", type=Path, help="Export only selected checkpoints with full titles")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.best_figures:
        a.best_figures.mkdir(parents=True, exist_ok=True)
        for system in ([a.system] if a.system else SYSTEMS):
            for group in (A, B):
                plot_group(a.root, system, group, "best", output=a.best_figures)
        return
    for system in ([a.system] if a.system else SYSTEMS):
        if not a.plots:
            for condition in ([a.condition] if a.condition else CONDITIONS):
                assessment(system, condition, a.root)
        if a.plots or a.condition is None:
            available = {name for name in CONDITIONS
                         if (a.root / system / name / "evaluation" / "summary.csv").exists()}
            for group in (A, B):
                if available.issuperset(group):
                    for kind in KINDS:
                        plot_group(a.root, system, group, kind)
            if available.issuperset(CONDITIONS):
                plot_validation(a.root, system)


if __name__ == "__main__":
    main()
