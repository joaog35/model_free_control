"""Paired model-free TD3/DDPG training using the repository's plant runners."""
import argparse
import copy
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import pendulum_td3 as pend
from reselect_td3 import batch_rollout, evaluate, groups
from td3_fun import MatchedDDPGAgent, TD3Agent, TD3Config
from td3_study import ROOT, metrics, rollout, write_csv
from train_td3 import train_van_der_pol

AGENTS = {"td3": TD3Agent, "ddpg": MatchedDDPGAgent}
SEEDS = (10, 11, 12)
# Distinct validated Van der Pol tasks in the historical short-budget study.
SECONDARY = {
    "vdp_g09_legacy": "legacy",
    "vdp_g1_legacy": "legacy_g1",
    "vdp_g09_5s": "continuous",
    "vdp_g09_10s": "2T",
    "vdp_g09_20s": "4T",
    "vdp_g0995": "no_wd_g0995",
    "vdp_g0999": "g0999",
}
SYSTEMS = ("vdp", "pendulum", *SECONDARY)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def counts(agent):
    networks = [agent.actor, agent.critic1]
    if agent.twin_critics:
        networks.append(agent.critic2)
    sizes = [sum(p.numel() for p in model.parameters()) for model in networks]
    return dict(critic_rounds=agent.total_updates,
                critic_updates=agent.total_updates * (len(networks) - 1),
                actor_updates=agent.total_updates // agent.config.policy_delay,
                actor_parameters=sizes[0], critic_parameters=sizes[1],
                online_parameters=sum(sizes), parameters_with_targets=2 * sum(sizes))


def vdp_train(dest, factory, config, meta, source, device, validation, seconds, interval):
    dest.mkdir(parents=True)
    history = []
    best = (np.inf, np.inf)
    started = time.perf_counter()
    budget = meta["episodes"] * meta["steps_per_episode"]
    grouped = isinstance(validation, dict)
    initials = [point["x"] for point in validation["points"]] if grouped else validation

    def progress(agent, n, stats):
        nonlocal best
        if n % interval and n != budget:
            return
        actor = copy.deepcopy(agent.actor).cpu().eval()
        simulate = batch_rollout if grouped else rollout
        trace = simulate(actor, meta, initials, seconds)
        if grouped:
            result = {r["group"]: r for r in groups(evaluate(trace, meta, validation, seconds))}
            score = sum(.5 * (result[g]["cost"] + 4 * result[g]["tail_cost_rate"])
                        for g in ("domain", "near"))
            failures = sum(result[g]["failures"] for g in ("domain", "near", "origin"))
            cost = float(np.mean([result[g]["cost"] for g in ("domain", "near")]))
        else:
            cases = metrics(trace, meta, initials, seconds)
            failures = sum(r["failed"] for r in cases)
            cost = float(np.mean([r["cost"] for r in cases]))
            score = cost + 4 * float(np.mean([r["tail_cost_rate"] for r in cases]))
        if not history:
            write_json(dest / "run.json", dict(
                config=asdict(agent.config), algorithm=agent.algorithm, metadata=meta,
                source=str(source.relative_to(ROOT)), validation=validation,
                validation_seconds=seconds, validation_interval=interval, budget=budget,
                selection="failures, group-weighted J + 4*tail rate" if grouped else "failures, mean J + 4*tail rate",
                device=device, hardware=hardware(device), torch_version=str(torch.__version__)))
        row = dict(transitions=n, failures=int(failures), cost=cost, score=float(score),
                   seconds=time.perf_counter()-started, **counts(agent))
        history.append(row)
        write_csv(dest / "validation.csv", history)
        rank = failures, score
        if rank < best:
            best = rank
            agent.save(dest / "best.pt", meta | row)
        print(n, row, flush=True)

    agent = train_van_der_pol(device=torch.device(device), config=config, on_progress=progress,
                             agent_factory=factory, **meta)
    agent.save(dest / "last.pt", meta | history[-1])


def hardware(device):
    if torch.device(device).type == "cuda":
        return torch.cuda.get_device_name(device)
    text = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    return next((line.split(":", 1)[1].strip() for line in text.splitlines()
                 if line.startswith("model name")), platform.machine())


def train(system, algorithm, seed, output, device, budget=None):
    dest = output / system / algorithm / str(seed)
    factory = AGENTS[algorithm]
    if system == "vdp" or system in SECONDARY:
        if system == "vdp":
            source = ROOT / "results_td3_optimality" / "slow" / str(seed) / "run.json"
        else:
            source = ROOT / "results_td3_study" / SECONDARY[system] / "10" / "run.json"
        settings = read_json(source)
        meta = dict(random_steps=1000, learning_starts=1000, ou_sigma=.5, ou_theta=.15,
                    exploration_noise=.1, near_fraction=0., exploration_end=1., reward_scale=1.)
        meta.update(settings["metadata"], seed=seed)
        if budget is not None:
            meta["episodes"], remainder = divmod(budget, meta["steps_per_episode"])
            if remainder:
                raise ValueError("Orçamento deve ser múltiplo do bloco de coleta")
        vdp_train(dest, factory, TD3Config(**settings["config"]), meta, source, device,
                  settings["validation"], settings.get("validation_seconds", 20), settings.get("validation_interval", settings["budget"] // 4))
    elif system == "pendulum":
        base = ROOT / "results_pendulum_ablation"
        source = base / ("screen" if seed == 10 else "confirm") / "tau_fast" / str(seed) / "run.json"
        settings = read_json(source)
        inherited = read_json(pend.SOURCE)
        pend.train(dest, device, seed, pend.Pendulum(**settings["plant"]), inherited,
                   settings["budget"] if budget is None else budget, settings["variant"],
                   agent_factory=factory, on_validation=lambda agent, xs, us: counts(agent))
        run_file = dest / "run.json"
        write_json(run_file, read_json(run_file) | dict(hardware=hardware(device),
                                                       selected_source=str(source.relative_to(ROOT))))
    else:
        raise ValueError(system)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("algorithm", choices=AGENTS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.system, args.algorithm, args.seed, args.output, args.device, args.budget)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if "--mode" in sys.argv[1:] or any(
            arg.startswith("--mode" + "=") for arg in sys.argv[1:]):
        import argparse

        here = Path(__file__).resolve().parent
        sys.path[:0] = [str((here / path).resolve()) for path in ['../control_pinn']]
        import politicas as backend
        from execucao import run

        run(argparse.ArgumentParser(description=__doc__), backend, 'vanderpol',
                ('td3', 'ddpg', 'ipopt'), here / 'vanderpol.json', here / 'pesos.json', sys.argv[1:])
    else:
        main()
