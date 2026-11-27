"""Full-budget TD3 ablations with common long validation."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_td3_full import stability
from reselect_td3 import batch_rollout, evaluate, groups, points
from td3_study import ROOT, write_csv
from train_td3 import TD3Config, train_van_der_pol

OUT = ROOT / "results_td3_optimality"
SOURCE = ROOT / "results_td3_full"
VARIANTS = {
    "reference": {}, "fixed": {"fixed_critic_scales": True},
    "slow": {"actor_lr": 3e-5}, "delay": {"policy_delay": 4},
    "near": {}, "odd": {"centered_actor": False, "odd_actor": True},
}
BINS = [0., .001, .01, .1, .15, .5, 1., 2., 3., np.inf]


def validation_set():
    return points(65109, 8, 4)


def test_set():
    return points(72841, 14, 8)


def fit(variant, seed, base, budget, device, output):
    stored = torch.load(SOURCE / "full_C" / str(seed) / "last.pt",
                        map_location="cpu", weights_only=True)
    meta = {k: v for k, v in stored["metadata"].items() if k != "transitions"}
    meta["episodes"] = budget // meta["steps_per_episode"]
    if meta["episodes"] * meta["steps_per_episode"] != budget:
        raise ValueError("Budget does not divide collection length")
    options = stored["config"] | VARIANTS[base] | VARIANTS[variant]
    cfg = TD3Config(**options)
    if variant == "near":
        meta.update(near_fraction=.25, radial_near=True)
    dest = output / variant / str(seed)
    dest.mkdir(parents=True)
    config = dict(metadata=meta, config=vars(cfg), budget=budget, base=base, variant=variant,
                  device=device, torch_version=torch.__version__,
                  hardware=torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
                  validation_interval=10000, validation_seconds=80, validation=validation_set())
    (dest / "run.json").write_text(json.dumps(config, indent=2))
    history, diagnostics, visits, resets = [], [], [], []
    scores = {}
    data = config["validation"]
    initials = [p["x"] for p in data["points"]]

    def visit(state, reset, near):
        visits.append(float(np.hypot(*state[:2])))
        if reset:
            resets.append(dict(radius=visits[-1], near=int(near), x1=float(state[0]), x2=float(state[1])))

    def progress(agent, n, stats):
        if stats and "replay_bin_0" in stats and n % 1000 == (max(meta["learning_starts"], cfg.batch_size) - 1 + cfg.policy_delay) % 1000:
            diagnostics.append(dict(transitions=n, **stats))
            write_csv(dest / "critics.csv", diagnostics)
        if n % 10000 and n != budget:
            return
        actor = copy.deepcopy(agent.actor).cpu().eval()
        local, _ = stability(actor, meta)
        result = {r["group"]: r for r in groups(evaluate(batch_rollout(actor, meta, initials, 80), meta, data, 80))}
        score = sum(.5 * (result[g]["cost"] + 4 * result[g]["tail_cost_rate"]) for g in ("domain", "near"))
        failures = sum(result[g]["failures"] for g in ("domain","near","origin"))
        row = dict(transitions=n, score=score, failures=failures, classification=local["classification"],
                   rho=local.get("spectral_radius"), **{
                       f"{g}_{field}": result[g][field] for g in ("domain","near","origin")
                       for field in ("cost","tail_cost_rate","tail_norm","settled")})
        row = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
        history.append(row)
        write_csv(dest / "validation.csv", history)
        for name, eligible in (("best", True), ("stable", not failures and local["classification"] == "locally_stable")):
            rank = failures, score
            if eligible and rank < scores.get(name, (float("inf"), float("inf"))):
                scores[name] = rank
                agent.save(dest / f"{name}.pt", meta | {"transitions": n, "validation": row})
        print(variant, seed, n, score, local["classification"], flush=True)

    agent = train_van_der_pol(device=torch.device(device), config=cfg, on_progress=progress,
                             on_visit=visit, **meta)
    counts = np.histogram(visits, bins=BINS)[0]
    write_csv(dest / "coverage.csv", [
        dict(lower=BINS[i], upper=BINS[i+1], visited=int(n),
             sampled=sum(r[f"replay_bin_{i}"] for r in diagnostics)) for i, n in enumerate(counts)])
    write_csv(dest / "resets.csv", resets)
    agent.save(dest / "last.pt", meta | {"transitions": budget, "validation": history[-1]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--base", choices=("reference","fixed"), default="reference")
    parser.add_argument("--budget", type=int, default=250000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.variant, args.seed, args.base, args.budget, args.device, args.output)


if __name__ == "__main__":
    main()
