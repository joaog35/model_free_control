"""Import validation-compatible TD3 runs without modifying their originals."""
import argparse
import hashlib
import shutil
from pathlib import Path

import torch

from compare_ddpg_td3 import ROOT, SECONDARY, SEEDS, read_json, write_json
from td3_study import write_csv
from csv import DictReader


def rows(path):
    with path.open(newline="") as handle:
        return list(DictReader(handle))


def historical_sources():
    for seed in SEEDS:
        yield "vdp", seed, ROOT / "results_td3_optimality" / "slow" / str(seed)
        stage = "screen" if seed == 10 else "confirm"
        yield "pendulum", seed, ROOT / "results_pendulum_ablation" / stage / "tau_fast" / str(seed)
        for system, trial in SECONDARY.items():
            source = ROOT / "results_td3_study" / trial / str(seed)
            if (source / "last.pt").exists():
                yield system, seed, source


def import_run(output, system, seed, source):
    dest = output / system / "td3" / str(seed)
    if (dest / "provenance.json").is_file():
        return
    run = read_json(source / "run.json")
    history = rows(source / "validation.csv")
    config = run["td3"] if system == "pendulum" else run["config"]
    settings = run if system == "pendulum" else run["metadata"]
    budget = run["budget"]
    interval = run.get("validation_interval", budget // 4)
    assert int(settings["seed"]) == seed
    assert [int(row["transitions"]) for row in history] == list(range(interval, budget+1, interval))
    for row in history:
        if system == "vdp":
            row["cost"] = (float(row["domain_cost"]) + float(row["near_cost"])) / 2
        elif system in SECONDARY:
            row["score"] = float(row["cost"]) + 4 * float(row["tail_cost_rate"])
        else:
            row["score"] = row["cost"]
    best = min(history, key=lambda row: (int(row.get("failures", 0)), float(row["score"])))
    checkpoints = {name: torch.load(source / f"{name}.pt", map_location="cpu", weights_only=True)
                   for name in ("best", "last")}
    for name, row in (("best", best), ("last", history[-1])):
        checkpoint = checkpoints[name]
        assert checkpoint["metadata"]["transitions"] == int(row["transitions"])
        assert all(checkpoint["config"][key] == value for key, value in config.items())
    last = checkpoints["last"]
    n = last["total_updates"]
    assert n == budget - max(settings.get("learning_starts", 1000), config["batch_size"]) + 1
    parameters = {key: sum(t.numel() for pname, t in last[key].items()
                           if pname.endswith((".weight", ".bias"))) for key in ("ator", "critico", "critic2")}
    if system == "pendulum":
        elapsed = float(history[-1]["seconds"])
        clock = "cronômetro do treino histórico"
    else:
        elapsed = max(0., (source / "last.pt").stat().st_mtime - (source / "run.json").stat().st_mtime)
        clock = "estimativa por mtime de run.json e last.pt"
    provenance = dict(source=str(source.relative_to(ROOT)), seconds=elapsed if elapsed > 0 else None,
                      timing_method=clock, device=run["device"], hardware=run.get("hardware", "NVIDIA GeForce RTX 5090 (relatório histórico)"),
                      best_step=int(best["transitions"]), critic_rounds=n, critic_updates=2*n,
                      actor_updates=n//config["policy_delay"], actor_parameters=parameters["ator"],
                      critic_parameters=parameters["critico"], online_parameters=sum(parameters.values()),
                      parameters_with_targets=2*sum(parameters.values()),
                      sha256={name: hashlib.sha256((source / f"{name}.pt").read_bytes()).hexdigest()
                              for name in checkpoints})
    dest.mkdir(parents=True)
    for name in ("run.json", "best.pt", "last.pt"):
        shutil.copy2(source / name, dest / name)
    write_csv(dest / "validation.csv", history)
    write_json(dest / "provenance.json", provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for system, seed, source in historical_sources():
        import_run(args.output, system, seed, source)
