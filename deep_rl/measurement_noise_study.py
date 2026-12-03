"""Measurement-only noise study with frozen training and assessment protocols."""
import argparse
import copy
import hashlib
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

import pendulum_td3 as pend
from compare_ddpg_td3 import AGENTS, ROOT, SEEDS, counts, hardware, read_json, write_json
from reselect_td3 import batch_rollout, evaluate
from td3_fun import TD3Config
from td3_study import write_csv
from train_td3 import train_van_der_pol

CONDITIONS = dict(A_g1=(1., False), A_g099=(.99, False),
                  B_g099=(.99, True), B_g098=(.98, True))
SYSTEMS = ("vdp", "pendulum")
PRIOR = ROOT / "results_ddpg_td3"
DEFAULT_SIGMA = dict(vdp=[.02, .02], pendulum=[.02, .05])
VAL_SEED = 81021
TEST_SEED = 91021
VAL_REPS = 3
TEST_REPS = 12


def mseed(system, seed):
    return 71000 + 100 * SYSTEMS.index(system) + seed


def sampler(system, seed, sigma, *, noise_seed=None):
    rng = np.random.default_rng(mseed(system, seed) if noise_seed is None else noise_seed)

    def vdp(x):
        return x + rng.normal(scale=sigma).astype(np.float32)

    def pendulum(theta, omega):
        error = rng.normal(scale=sigma)
        return pend.observe(theta + error[0], omega + error[1])

    return vdp if system == "vdp" else pendulum


def noise_bank(system, stage, noisy, sigma, steps, cases, *, seed=None, replicates=None):
    root = VAL_SEED if stage == "validation" else TEST_SEED
    seed = root + SYSTEMS.index(system) if seed is None else seed
    reps = (replicates or (VAL_REPS if stage == "validation" else TEST_REPS)) if noisy else 1
    bank = None
    if noisy:
        bank = np.random.default_rng(seed).normal(size=(steps, reps, cases, 2)) * sigma
        if system == "vdp":
            bank = bank.astype(np.float32)
        bank = bank.reshape(steps, reps * cases, 2)
    return seed, reps, bank


def pend_trace(actor, plant, initials, measurement, integrator, action_filter=None):
    policy = pend.actor_policy(actor)
    offsets = iter(measurement) if measurement is not None else None

    def act(x):
        proposed = policy(x if offsets is None else x + next(offsets))
        return proposed if action_filter is None else action_filter(proposed)

    return pend.rollout(plant, initials, act, integrator)


def source_config(system, seed, algorithm):
    return PRIOR / system / algorithm / str(seed)


def train(system, condition, algorithm, seed, output, device, sigma):
    path = output / system / condition / algorithm / str(seed)
    if (path / "last.pt").exists():
        return
    gamma, noisy = CONDITIONS[condition]
    source = source_config(system, seed, algorithm)
    original = read_json(source / "run.json")
    fit_condition(path, system, condition, algorithm, seed, device, sigma, original, gamma, noisy,
                  source=source, inherited=read_json(pend.SOURCE) if system == 'pendulum' else None)


def fit_condition(path, system, condition, algorithm, seed, device, sigma, original, gamma, noisy,
                  *, source=None, inherited=None, noise_settings=None, agent_factory=None):
    if not np.isfinite(sigma).all() or sigma.shape != (2,) or (sigma < 0).any():
        raise ValueError('sigma deve conter dois desvios padrão de medição finitos e não negativos')
    noise_settings = {} if noise_settings is None else noise_settings
    val_seed, reps, bank = noise_bank(
        system, "validation", noisy, sigma,
        round(original["validation_seconds"] / original["metadata"]["dt"]) if system == "vdp"
        else pend.Pendulum(**original["plant"]).steps,
        len(original["validation"]["points"] if system == "vdp" else original["validation"]),
        seed=noise_settings.get('validation_seed'), replicates=noise_settings.get('validation_replicates'))
    training_seed = noise_settings.get('training_seed', mseed(system, seed))
    metadata = dict(condition=condition, measurement=dict(enabled=noisy, sigma=sigma.tolist(),
                    training_seed=training_seed, validation_seed=val_seed,
                    test_seed=noise_settings.get('test_seed', TEST_SEED + SYSTEMS.index(system)),
                    validation_replicates=reps,
                    test_replicates=noise_settings.get('test_replicates', TEST_REPS) if noisy else 1),
                    baseline=str(source.relative_to(ROOT)) if source else None, process_noise=False)
    factory = AGENTS[algorithm] if agent_factory is None else agent_factory
    measurement = sampler(system, seed, sigma, noise_seed=training_seed) if noisy else None
    if system == "pendulum":
        plant = replace(pend.Pendulum(**original["plant"]), gamma=gamma)
        initial = np.tile(np.asarray(original["validation"]), (reps, 1))
        selection = "mean discounted validation cost across fixed measurement replicates"
        metadata.update(validation=original["validation"], selection=selection)
        pend.train(path, device, seed, plant, inherited, original["budget"], original["variant"],
                   agent_factory=factory, on_validation=lambda a, x, u: counts(a),
                   observe_state=measurement or pend.observe,
                   validation_rollout=lambda actor: pend_trace(actor, plant, initial, bank, plant.rk4),
                   run_metadata=metadata)
        return

    path.mkdir(parents=True)
    config = TD3Config(**(original["config"] | {"gamma": gamma}))
    meta = original["metadata"] | {"gamma": gamma}
    seconds = original["validation_seconds"]
    interval, budget = original["validation_interval"], original["budget"]
    points = original["validation"]["points"] * reps
    initials = [p["x"] for p in points]
    tags = np.array([p["group"] for p in points])
    history = []
    best = (np.inf, np.inf)
    started = time.perf_counter()
    write_json(path / "run.json", original | metadata | dict(
        config=asdict(config), metadata=meta, algorithm=algorithm.upper(),
        device=device, hardware=hardware(device), torch_version=str(torch.__version__)))

    def progress(agent, n, _):
        nonlocal best
        if n % interval and n != budget:
            return
        actor = copy.deepcopy(agent.actor).cpu().eval()
        trace = batch_rollout(actor, meta, initials, seconds, measurement=bank)
        cases = evaluate(trace, meta, dict(points=points), seconds)
        costs = np.asarray([r["cost"] for r in cases])
        tails = np.asarray([r["tail_cost_rate"] for r in cases])
        discounted = np.asarray([r["discounted_cost"] for r in cases])
        groups = [tags == name for name in ("domain", "near")]
        cost = float(np.mean([costs[g].mean() for g in groups]))
        score = float(np.mean([(costs[g] + 4 * tails[g]).mean() for g in groups]))
        failures = int(sum(r["failed"] for r in cases))
        row = dict(transitions=n, failures=failures, cost=cost, score=score,
                   discounted_cost=float(np.mean([discounted[g].mean() for g in groups])),
                   seconds=time.perf_counter()-started, **counts(agent))
        history.append(row)
        write_csv(path / "validation.csv", history)
        if (failures, score) < best:
            best = failures, score
            agent.save(path / "best.pt", meta | metadata | row)
        print(row, flush=True)

    agent = train_van_der_pol(**meta, device=torch.device(device), config=config,
                             agent_factory=factory, on_progress=progress, measure_state=measurement)
    agent.save(path / "last.pt", meta | metadata | history[-1])


def init(output, sigma):
    output.mkdir(parents=True)
    for system in SYSTEMS:
        for alg in AGENTS:
            for seed in SEEDS:
                source = source_config(system, seed, alg)
                dest = output / system / "A_g1" / alg / str(seed)
                dest.mkdir(parents=True)
                for name in ("run.json", "validation.csv", "best.pt", "last.pt", "provenance.json"):
                    if (source / name).exists():
                        shutil.copy2(source / name, dest / name)
                run = read_json(dest / "run.json")
                run["measurement"] = dict(enabled=False, sigma=sigma[system], validation_replicates=1,
                                          test_replicates=1)
                run.update(condition="A_g1", process_noise=False, reuse=str(source.relative_to(ROOT)))
                run["checkpoint_sha256"] = {
                    name: hashlib.sha256((dest / f"{name}.pt").read_bytes()).hexdigest()
                    for name in ("best", "last")
                }
                write_json(dest / "run.json", run)
    write_json(output / "study.json", dict(conditions=CONDITIONS, sigma=sigma, seeds=SEEDS,
                                          validation_seed=VAL_SEED, test_seed=TEST_SEED,
                                          validation_replicates=VAL_REPS, test_replicates=TEST_REPS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--algorithm", choices=AGENTS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vdp-sigma", type=float, nargs=2, default=DEFAULT_SIGMA["vdp"])
    parser.add_argument("--pendulum-sigma", type=float, nargs=2, default=DEFAULT_SIGMA["pendulum"])
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.init:
        sigma = dict(vdp=a.vdp_sigma, pendulum=a.pendulum_sigma)
        if not all(np.isfinite(v) and v >= 0 for values in sigma.values() for v in values):
            parser.error("Os desvios padrão devem ser finitos e não negativos")
        init(a.output, sigma)
    else:
        if None in (a.system, a.condition, a.algorithm, a.seed):
            parser.error("Especifique sistema, condição, algoritmo e semente")
        config = read_json(a.output / "study.json")
        train(a.system, a.condition, a.algorithm, a.seed, a.output, a.device,
              np.asarray(config["sigma"][a.system]))


if __name__ == "__main__":
    main()
