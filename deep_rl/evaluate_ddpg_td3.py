"""Evaluate the selected seed policies on fixed, disjoint closed-loop tests."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import pendulum_td3 as pend
from compare_ddpg_td3 import ROOT, SECONDARY, SEEDS, SYSTEMS, read_json, write_json
from eval_controler import load_actor
from pendulum_evaluate import evaluation_step
from reselect_td3 import batch_rollout, evaluate
from reuse_td3_comparison import rows
from td3_optimality import test_set
from td3_study import rollout, write_csv

METHODS = ("td3", "ddpg")
COLORS = {"td3": "#17689d", "ddpg": "#bd5229"}
FIELDS = ("cost", "discounted_cost", "success", "effort", "saturation", "failed")


def vdp_test(system, run):
    if system == "vdp":
        return {**test_set(), "points": [p for p in test_set()["points"] if p["group"] != "origin"]}
    return dict(points=[dict(x=x, group="domain" if i < 6 else "near")
                        for i, x in enumerate(run["test"]) if x != [0, 0]])


def assert_protocol(system, td3, ddpg, td3_curves, ddpg_curves):
    algorithm_fields = {"policy_delay", "policy_noise", "noise_clip", "noise_radius"}
    if system == "pendulum":
        matching = ("plant", "seed", "budget", "validation", "steps_per_block", "random_steps",
                    "learning_starts", "exploration", "ou_sigma", "ou_theta", "ou_dt",
                    "reset_theta", "reset_omega", "reward_scale", "validation_interval",
                    "horizon", "terminal_cost", "selection", "variant")
        config_field = "td3"
    else:
        matching = ("budget", "validation")
        config_field = "config"
        historical_defaults = dict(random_steps=1000, learning_starts=1000, ou_sigma=.5,
                                   ou_theta=.15, exploration_noise=.1, near_fraction=0.,
                                   exploration_end=1., reward_scale=1.)
        assert historical_defaults | td3["metadata"] == ddpg["metadata"]
        assert td3.get("validation_seconds", 20) == ddpg["validation_seconds"]
        assert int(td3_curves[0]["transitions"]) == min(ddpg["validation_interval"], ddpg["budget"])
    assert all(td3[k] == ddpg[k] for k in matching)
    assert all(td3[config_field][k] == ddpg[config_field][k]
               for k in td3[config_field].keys() - algorithm_fields)
    assert (ddpg[config_field]["policy_delay"], ddpg[config_field]["policy_noise"]) == (1, 0.)
    assert [r["transitions"] for r in td3_curves] == [r["transitions"] for r in ddpg_curves]


def pendulum_cases(plant, initials, states, actions):
    tail = round(1 / plant.dt) + 1
    for i, (initial, x, u) in enumerate(zip(initials, states, actions)):
        failed = not (np.isfinite(x).all() and np.isfinite(u).all())
        s, a = plant.stage(*x[:-1].T, u)
        j = plant.dt * (s + a)
        yield dict(case=i, group="A/B" if i < 2 else "inédito", x1=initial[0], x2=initial[1],
                   failed=int(failed), cost=float("inf") if failed else j.sum(),
                   discounted_cost=float("inf") if failed else j @ (plant.gamma ** np.arange(plant.steps)),
                   success=int(not failed and ((abs(pend.wrap(x[-tail:, 0])) < .1) &
                                               (abs(x[-tail:, 1]) < .2)).all()),
                   effort=float("inf") if failed else plant.dt * (u @ u),
                   saturation=np.nan if failed else (abs(u) >= plant.u_max - 1e-5).mean())


def references(system):
    if system == "vdp":
        src = ROOT / "results_td3_optimality/numerical_ipopt/reference.csv"
        return {(float(r["x1"]), float(r["x2"])): float(r["cost"])
                for r in rows(src) if r["horizon"] == "80" and r["solver_success"] == "1"}
    if system == "pendulum":
        src = ROOT / "results_pendulum_ablation/evaluation/metrics.csv"
        return {(float(r["theta0"]), float(r["omega0"])): float(r["cost"])
                for r in rows(src) if r["method"] == "IPOPT"}
    return {}


def measure(system, root):
    original = ROOT / "results_td3_study" / SECONDARY[system] / "10" / "run.json" if system in SECONDARY else None
    if system == "pendulum":
        initials = np.array(read_json(ROOT / "results_pendulum_ablation/frozen.json")["test"])
    else:
        data = vdp_test(system, read_json(original) if original else None)
        initials = np.array([p["x"] for p in data["points"]])
    base = root / system
    result, summaries, traces, curves = [], [], {}, {}
    refs = references(system)
    for seed in SEEDS:
        runs = {method: read_json(base / method / str(seed) / "run.json") for method in METHODS}
        for method in METHODS:
            path = base / method / str(seed)
            if not (path / "last.pt").is_file():
                raise FileNotFoundError(f"Treino incompleto: {path}")
            curves[method, seed] = rows(path / "validation.csv")
        assert_protocol(system, runs["td3"], runs["ddpg"], curves["td3", seed], curves["ddpg", seed])
        for method in METHODS:
            path = base / method / str(seed)
            run = runs[method]
            ckpt = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
            best = min(curves[method, seed], key=lambda r: (int(r.get("failures", 0)), float(r.get("score", r["cost"]))))
            assert int(best["transitions"]) == ckpt["metadata"]["transitions"]
            assert ("critic2" in ckpt) == (method == "td3")
            assert int(curves[method, seed][-1]["transitions"]) == run["budget"]
            if system == "pendulum":
                assert set(map(tuple, initials)).isdisjoint(map(tuple, run["validation"]))
                plant = pend.Pendulum(**run["plant"])
                actor = load_actor(str(path / "best.pt"), plant.u_max, "cpu")
                xs, us = pend.rollout(plant, initials, pend.actor_policy(actor),
                                       lambda *args: evaluation_step(plant, *args))
                cases = list(pendulum_cases(plant, initials, xs, us))
                dt, limit = plant.dt, plant.u_max
            else:
                meta = run["metadata"]
                validation = run["validation"]
                val_initials = [point["x"] for point in validation["points"]] if isinstance(validation, dict) else validation
                assert set(map(tuple, initials)).isdisjoint(map(tuple, val_initials))
                dt, limit = meta["dt"], meta["action_limit"]
                actor = load_actor(str(path / "best.pt"), limit, "cpu")
                test_seconds = 80 if system == "vdp" else (meta["steps_per_episode"] * dt if
                                                          meta["horizon"] == "legacy_finite" else 20)
                simulate = batch_rollout if system == "vdp" else rollout
                states, actions = simulate(actor, meta, initials, test_seconds)
                case_rows = evaluate((states, actions), meta, data, test_seconds)
                xs, us = states.transpose(1, 0, 2), actions.T
                cases = [r | dict(case=i, success=r["settled"], effort=r["control_cost"])
                         for i, r in enumerate(case_rows)]
            traces[method, seed] = xs, us
            for r in cases:
                x = (r["x1"], r["x2"])
                if x in refs:
                    ref = refs[x]
                    r.update(reference_cost=ref, gap=r["discounted_cost"] - ref)
                result.append(dict(algorithm=method, seed=seed, **r))
            last = curves[method, seed][-1]
            if (path / "provenance.json").exists():
                timing = read_json(path / "provenance.json")
            else:
                timing = {key: last[key] for key in ("seconds", "critic_rounds", "critic_updates",
                                                     "actor_updates", "actor_parameters", "critic_parameters",
                                                     "online_parameters", "parameters_with_targets")}
                timing.update(device=run["device"], hardware=run["hardware"], timing_method="cronômetro do treino")
            summaries.append(dict(algorithm=method, seed=seed, best_step=int(best["transitions"]),
                                  best_validation=float(best["cost"]),
                                  best_score=float(best.get("score", best["cost"])),
                                  interactions=int(last["transitions"]), **{k: v for k, v in timing.items()
                                                                           if k not in {"best_step", "sha256"}},
                                  **{k: np.mean([r[k] for r in cases]) for k in FIELDS}))
    out = base / "evaluation"
    out.mkdir(exist_ok=True)
    write_csv(out / "cases.csv", result)
    write_csv(out / "seeds.csv", summaries)
    write_json(out / "protocol.json", dict(test=initials.tolist(), dt=dt, action_limit=limit,
                                          window_s=us.shape[-1]*dt, seeds=SEEDS))
    np.savez_compressed(out / "traces.npz", initials=initials, time=np.arange(us.shape[-1]+1)*dt,
                        **{f"{method}_{seed}_{key}": arr for (method, seed), pair in traces.items()
                           for key, arr in zip(("states", "actions"), pair)})
    summarize(out, result)
    plots(out, system, initials, dt, limit, traces, curves, result)


def summarize(out, cases):
    table = []
    for method in METHODS:
        for group in ("todos", *dict.fromkeys(r["group"] for r in cases)):
            subset = [r for r in cases if r["algorithm"] == method and (group == "todos" or r["group"] == group)]
            seed_rows = [[r for r in subset if r["seed"] == seed] for seed in SEEDS]
            row = dict(algorithm=method, group=group, rollouts=len(subset))
            for k in FIELDS:
                values = np.array([np.mean([r[k] for r in rs]) for rs in seed_rows])
                row[k] = float(values.mean())
                row[k + "_sd"] = float(values.std(ddof=1)) if np.isfinite(values).all() else np.nan
            row["median_cost"] = float(np.median([r["cost"] for r in subset]))
            row["failures"] = sum(r["failed"] for r in subset)
            matches = [r for r in subset if "reference_cost" in r]
            if matches:
                row["reference_cases"] = len({r["case"] for r in matches})
                row["reference_cost"] = np.mean([r["reference_cost"] for r in matches])
                row["policy_cost_on_reference_cases"] = np.mean([r["discounted_cost"] for r in matches])
                row["reference_gap"] = np.mean([r["gap"] for r in matches])
                row["reference_gap_percent"] = np.mean([
                    100 * r["gap"] / r["reference_cost"] for r in matches
                ])
            table.append(row)
    write_csv(out / "summary.csv", table)
    paired = []
    for seed in SEEDS:
        lookup = {(r["algorithm"], r["case"]): r for r in cases if r["seed"] == seed}
        deltas = [lookup["ddpg", i]["discounted_cost"] - r["discounted_cost"]
                  for (method, i), r in lookup.items() if method == "td3"]
        paired.append(dict(seed=seed, ddpg_minus_td3=np.mean(deltas)))
    write_csv(out / "paired.csv", paired)


def save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def plots(out, system, initials, dt, limit, traces, curves, cases):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for method in METHODS:
        per_seed = [curves[method, seed] for seed in SEEDS]
        steps = [int(r["transitions"]) for r in per_seed[0]]
        y = np.array([[float(r["cost"]) for r in curve] for curve in per_seed])
        y[~np.isfinite(y)] = np.nan
        mean, sd = y.mean(axis=0), y.std(axis=0, ddof=1)
        ax.plot(steps, mean, label=method.upper(), color=COLORS[method])
        lower = np.maximum(0., mean - sd)
        ax.fill_between(steps, lower, mean + sd, alpha=.18, color=COLORS[method])
        for line in y:
            ax.plot(steps, line, lw=.65, alpha=.28, color=COLORS[method])
    ax.set(xlabel="Interações com o ambiente", ylabel="Custo de validação")
    if system == "vdp":
        ax.set_yscale("symlog", linthresh=1.)
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, out / "validation.png")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for method in METHODS:
        costs = np.sort([r["discounted_cost"] for r in cases
                         if r["algorithm"] == method and np.isfinite(r["discounted_cost"])])
        total = sum(r["algorithm"] == method for r in cases)
        ax.step(costs, np.arange(1, len(costs)+1)/total, where="post",
                color=COLORS[method], label=f"{method.upper()} · {total-len(costs)} falhas")
    ax.set(xlabel="Custo acumulado com desconto", ylabel="Fração acumulada dos rollouts", ylim=(0, 1.03))
    ax.legend()
    ax.grid(alpha=.2)
    save(fig, out / "distribution.png")

    # Choose examples by pooled difficulty from both methods and all seeds.
    domain = [i for i in range(len(initials)) if any(
        r["case"] == i and r["group"] != "near" for r in cases)]
    ranked = sorted(domain, key=lambda i: np.mean([r["cost"] for r in cases if r["case"] == i]))
    indices = [ranked[len(ranked)//2], ranked[-1]]
    write_json(out / "illustrated_cases.json", dict(median=indices[0], hardest=indices[1]))
    states_fig, state_axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(10, 5), layout="constrained")
    action_fig, action_axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 3), layout="constrained")
    phase_fig, phase_axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4), layout="constrained")
    for j, (i, desc) in enumerate(zip(indices, ("Mediano", "Maior custo médio"))):
        label = f"{desc} · ({initials[i, 0]:.3f}, {initials[i, 1]:.3f})"
        for axis in (state_axes[0, j], action_axes[j], phase_axes[j]):
            axis.set_title(label)
        for method in METHODS:
            for seed in SEEDS:
                all_x, all_u = traces[method, seed]
                x, u = all_x[i].copy(), all_u[i]
                t = dt * np.arange(len(x))
                if system == "pendulum":
                    x[:, 0] = pend.wrap(x[:, 0])
                    x[np.r_[False, abs(np.diff(x[:, 0])) > np.pi], 0] = np.nan
                style = dict(color=COLORS[method], alpha=.72, lw=1.,
                             linestyle=("-", "--", ":")[SEEDS.index(seed)],
                             label=f"{method.upper()} {seed}")
                for k in range(2):
                    state_axes[k, j].plot(t, x[:, k], **style)
                action_axes[j].step(t, np.r_[u, u[-1]], where="post", **style)
                phase_axes[j].plot(x[:, 0], x[:, 1], **style)
        state_axes[1, j].set_xlabel("Tempo (s)")
        action_axes[j].set(xlabel="Tempo (s)", ylim=(-1.05 * limit, 1.05 * limit))
        phase_axes[j].set_xlabel("Erro angular (rad)" if system == "pendulum" else "x₁")
    state_axes[0, 0].set_ylabel("Erro angular (rad)" if system == "pendulum" else "x₁")
    state_axes[1, 0].set_ylabel("ω (rad/s)" if system == "pendulum" else "x₂")
    phase_axes[0].set_ylabel(state_axes[1, 0].get_ylabel())
    action_axes[0].set_ylabel("Torque (N·m)" if system == "pendulum" else "Controle")
    for fig, axes, name in ((states_fig, state_axes, "states"), (action_fig, action_axes, "control"),
                             (phase_fig, phase_axes, "phase")):
        for ax in axes.flat:
            ax.grid(alpha=.18)
        axes.flat[0].legend(fontsize=7, ncol=2)
        save(fig, out / f"{name}.png")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    selectors = ('--compare', '--config', '--output-dir', '--case')
    if any(arg.split('=', 1)[0] in selectors or arg.split('=', 1)[0].endswith('-weights')
           for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['../control_pinn']]
        import politicas as backend
        from execucao import compare

        compare(argparse.ArgumentParser(description=__doc__), backend, 'vanderpol',
                ('td3', 'ddpg', 'ipopt'), here / 'vanderpol.json', here / 'pesos.json', sys.argv[1:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("root", type=Path)
        parser.add_argument("--system", choices=SYSTEMS, action="append")
        args = parser.parse_args()
        torch.set_num_threads(1)
        for name in args.system or SYSTEMS:
            measure(name, args.root)
            print(f"{name}: avaliação concluída", flush=True)
