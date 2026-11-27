"""Controlled TD3 trials and deterministic evaluation for Van der Pol."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from eval_controler import load_actor
from td3_fun import TD3Config
from train_td3 import ControlledVanDerPol, train_van_der_pol

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TD3_STUDY_OUT", ROOT / "results_td3_study")).resolve()
VALIDATION = [[-1.6, 1.2], [1.5, -1.4], [0.4, 1.6], [-0.08, 0.05], [0.08, -0.05], [0, 0]]
DIAGNOSTIC = [[0.5, -0.5], [1, 0], [-1.8, -1.4], [1.8, 1.6], [-1.1, 1.8],
        [0.3, -1.7], [0.03, 0.04], [-0.04, -0.03], [0.01, -0.01], [0, 0]]
TEST = [[-1.85, 0.65], [1.75, -0.9], [0.6, 1.85], [-0.7, -1.7],
        [1.2, 1.3], [-1.4, -0.75], [0.025, -0.035], [-0.035, 0.02],
        [0.005, 0.008], [-0.01, -0.005], [0, 0]]
TRIALS = {
    "legacy": dict(horizon="legacy_finite"),
    "full_A": dict(gamma=1., horizon="legacy_finite"),
    "full_B": dict(gamma=1., horizon="infinite", critic_weight_decay=0., policy_noise=0.,
                   origin_radius=0., fixed_actor_bn=True, centered_actor=False),
    "full_C": dict(gamma=1., horizon="infinite", critic_weight_decay=0., policy_noise=0.,
                   origin_radius=0., fixed_actor_bn=True, centered_actor=True),
    "legacy_g1": dict(horizon="legacy_finite", gamma=1.),
    "continuous": {},
    "2T": dict(steps_per_episode=1000),
    "4T": dict(steps_per_episode=2000),
    "g0995": dict(gamma=.995),
    "g0999": dict(gamma=.999),
    "g1": dict(gamma=1.),
    "g1_quiet": dict(gamma=1., policy_noise=0.),
    "g1_local_noise": dict(gamma=1., noise_radius=.3),
    "near": dict(near_fraction=.25),
    "decay": dict(exploration_end=.2),
    "origin": dict(origin_radius=.1),
    "no_wd": dict(critic_weight_decay=0.),
    "no_wd_origin": dict(critic_weight_decay=0., origin_radius=.1),
    "no_wd_fast": dict(critic_weight_decay=0., tau=.005),
    "no_wd_g0995": dict(critic_weight_decay=0., gamma=.995),
    "no_wd_standard": dict(critic_weight_decay=0., gamma=1.),
    "rescale": dict(reward_scale=10.),
    "faster_target": dict(tau=.005),
    "slow_actor": dict(actor_lr=3e-5),
    "delay4": dict(policy_delay=4),
}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def rollout(actor, meta, initials, seconds):
    dt, mu, limit = (meta[k] for k in ("dt", "mu", "action_limit"))
    steps = round(seconds / dt)
    if steps <= 0 or not np.isclose(steps * dt, seconds):
        raise ValueError("Evaluation duration must be a positive multiple of dt")
    envs = [ControlledVanDerPol(dt=dt, mu=mu) for _ in initials]
    state = np.stack([env.resetar(x) for env, x in zip(envs, initials)])
    states = np.full((steps + 1, len(envs), 2), np.nan, dtype=np.float32)
    actions = np.full((steps, len(envs)), np.nan, dtype=np.float32)
    states[0] = state
    device = next(actor.parameters()).device
    obs_dim = actor.fc1.in_features
    was_training = actor.training
    actor.eval()
    try:
        for k in range(steps):
            valid = np.isfinite(state).all(axis=1)
            if not valid.any():
                break
            obs = state[valid]
            if obs_dim == 3:
                remaining = 1 - k / meta["steps_per_episode"]
                if remaining <= 0:
                    raise ValueError("Evaluation exceeds the time-aware policy's horizon")
                obs = np.column_stack((obs, np.full(len(obs), remaining, dtype=np.float32)))
            u = actor(torch.from_numpy(obs).to(device)).cpu().numpy().reshape(-1)
            for i, action in zip(np.flatnonzero(valid), u):
                if not np.isfinite(action):
                    state[i] = np.nan
                    continue
                action = np.clip(action, -limit, limit)
                actions[k, i] = action
                x, _ = envs[i].passo(action)
                state[i] = x if np.isfinite(x).all() and np.linalg.norm(x) <= 100 else np.nan
            states[k + 1] = state
    finally:
        actor.train(was_training)
    return states, actions


def metrics(trace, meta, initials, seconds):
    states, actions = (a.astype(np.float64) for a in trace)
    dt, gamma = meta["dt"], meta["gamma"]
    steps = round(seconds / dt)
    state = states[:steps + 1]
    u = actions[:steps]
    plant = ControlledVanDerPol(dt=dt, mu=meta["mu"])
    cs = np.einsum("tni,ij,tnj->tn", state[:-1], plant.Q, state[:-1])
    cu = plant.R * np.square(u)
    cost = cs + cu
    tail = slice(steps - max(1, steps // 5), steps)
    rows = []
    for j, (x1, x2) in enumerate(initials):
        failed = not np.isfinite(state[:, j]).all() or not np.isfinite(u[:, j]).all()
        norm = np.linalg.norm(state[:, j], axis=1)
        last = state[tail, j]
        rows.append(dict(
            seconds=seconds, initial=j, x1=x1, x2=x2, failed=int(failed),
            cost=float("inf") if failed else dt * cost[:, j].sum(),
            discounted_cost=float("inf") if failed else dt * (gamma ** np.arange(steps) @ cost[:, j]),
            state_cost=float("inf") if failed else dt * cs[:, j].sum(),
            control_cost=float("inf") if failed else dt * cu[:, j].sum(),
            tail_norm=float("inf") if failed else np.sqrt(np.mean(norm[tail] ** 2)),
            end_norm=norm[-1],
            tail_mean_x1=np.mean(last[:, 0]), tail_mean_x2=np.mean(last[:, 1]),
            tail_state_std=np.sqrt(np.var(last, axis=0).sum()),
            tail_cost_rate=float("inf") if failed else np.mean(cost[tail, j]),
            saturation=np.mean(np.abs(u[:, j]) >= meta["action_limit"] - 1e-5),
            origin_action=u[0, j] if x1 == x2 == 0 else None,
        ))
    return rows


def aggregate(rows):
    return {"failures": sum(r["failed"] for r in rows), **{
        key: float(np.mean([r[key] for r in rows]))
        for key in ("cost", "discounted_cost", "tail_norm", "tail_cost_rate", "saturation")
    }}


def load(path, device="cpu"):
    c = torch.load(path, map_location=device, weights_only=True)
    m = c["metadata"]
    return load_actor(path, m["action_limit"], device), m, c["config"]


def train(trial, seed, budget, device, parent, tag):
    out = OUT / (tag or trial) / str(seed)
    if out.exists():
        raise FileExistsError(out)
    if trial.startswith("full_") and parent:
        raise ValueError("Full-budget variants have explicit configurations")
    settings = {**TRIALS[parent], **TRIALS[trial]} if parent else TRIALS[trial].copy()
    steps = settings.pop("steps_per_episode", 500)
    if budget % steps:
        raise ValueError("Budget must be divisible by the collection horizon")
    cfg_keys = TD3Config.__dataclass_fields__
    cfg = TD3Config(**{"gamma": .9, **{k: settings.pop(k) for k in list(settings) if k in cfg_keys}})
    meta = dict(dt=.01, mu=1., seed=seed, exploration="ou", action_limit=4.,
                gamma=cfg.gamma, steps_per_episode=steps, episodes=budget // steps,
                horizon="infinite", random_steps=1000, learning_starts=1000,
                ou_sigma=.5, ou_theta=.15, exploration_noise=.1, near_fraction=0., exploration_end=1., reward_scale=1.)
    meta.update(settings)
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check access to the NVIDIA device files.")
    hardware = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else "CPU"
    validation = []
    diagnostics = []
    best = None
    validation_interval = 5000 if trial.startswith("full_") else budget // 4
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps(dict(trial=trial, parent=parent, tag=tag,
        budget=budget, device=device, hardware=hardware, torch_version=torch.__version__,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        metadata=meta, config=vars(cfg), validation=VALIDATION, test=TEST,
        validation_seconds=20, validation_interval=validation_interval,
        selection="(failures, mean_cost + 4 * tail_cost_rate)"), indent=2))

    def progress(agent, n, stats):
        nonlocal best
        if stats and n % 1000 == min(cfg.policy_delay - 1, 3):
            diagnostics.append(dict(transitions=n, **stats))
            write_csv(out / "critics.csv", diagnostics)
        if n % validation_interval and n != budget:
            return
        val = aggregate(metrics(rollout(agent.actor, meta, VALIDATION, 20), meta, VALIDATION, 20))
        validation.append(dict(transitions=n, **val))
        write_csv(out / "validation.csv", validation)
        # Add the cost of one extra tail-length at its measured rate.
        score = val["failures"], val["cost"] + 4 * val["tail_cost_rate"]
        if best is None or score < best:
            best = score
            agent.save(out / "best.pt", {**meta, "transitions": n, "validation": val})
        print(f"{trial} seed={seed} n={n} validation={val}", flush=True)

    agent = train_van_der_pol(device=torch.device(device), config=cfg, on_progress=progress, **meta)
    agent.save(out / "last.pt", {**meta, "transitions": budget})


def evaluate(path, out, initials=TEST):
    actor, meta, config = load(path)
    out.mkdir(parents=True, exist_ok=True)
    duration = meta["dt"] * meta["steps_per_episode"]
    horizons = sorted({5., 10., 20., duration, 2 * duration, 4 * duration})
    if actor.fc1.in_features == 3:
        horizons = [duration]
    trace = rollout(actor, meta, initials, horizons[-1])
    rows = [r for seconds in horizons for r in metrics(trace, meta, initials, seconds)]
    write_csv(out / "trajectories.csv", rows)
    np.savez_compressed(out / "trace.npz", states=trace[0], actions=trace[1])
    (out / "evaluation.json").write_text(json.dumps(dict(checkpoint=str(path), metadata=meta,
        config=config, horizons=horizons, initials=initials), indent=2))
    return aggregate([r for r in rows if r["seconds"] == horizons[-1]])


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("trial", choices=TRIALS)
    fit.add_argument("--seed", type=int, default=10)
    fit.add_argument("--budget", type=int, default=20000)
    fit.add_argument("--device", default="cuda")
    fit.add_argument("--parent", choices=TRIALS)
    fit.add_argument("--tag")
    ev = sub.add_parser("evaluate")
    ev.add_argument("checkpoint", type=Path)
    ev.add_argument("output", type=Path)
    ev.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        train(args.trial, args.seed, args.budget, args.device, args.parent, args.tag)
    else:
        print(evaluate(args.checkpoint, args.output, DIAGNOSTIC if args.diagnostic else TEST))


if __name__ == "__main__":
    main()
