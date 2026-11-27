"""Inventory historical validation records and their retained TD3 checkpoints."""
import argparse
from pathlib import Path

from compare_ddpg_td3 import ROOT, SECONDARY, read_json
from reuse_td3_comparison import rows
from td3_study import write_csv


def audit(output):
    records = []
    families = ("results_td3_study", "results_td3_full", "results_td3_optimality",
                "results_pendulum", "results_pendulum_ablation")
    for family in families:
        for history in sorted((ROOT / family).rglob("validation.csv")):
            run_path = history.with_name("run.json")
            if not run_path.is_file():
                continue
            run = read_json(run_path)
            is_pendulum = "plant" in run
            md = run if is_pendulum else run["metadata"]
            cfg = run["td3" if is_pendulum else "config"]

            def score(row):
                if is_pendulum:
                    return float(row["cost"])
                if "score" in row:
                    return float(row["score"])
                return float(row["cost"]) + 4 * float(row["tail_cost_rate"])

            best = min(rows(history), key=lambda row: (int(row.get("failures", 0)), score(row)))
            cost = best.get("cost")
            if cost is None:
                cost = (float(best["domain_cost"]) + float(best["near_cost"])) / 2
            directory = history.parent
            selected = False
            if family == "results_td3_optimality":
                selected = directory.parent.name == "slow"
            elif family == "results_pendulum_ablation":
                selected = directory.parent.name == "tau_fast"
            elif family == "results_td3_study":
                selected = directory.parent.name in SECONDARY.values()
            records.append(dict(family=family, path=str(directory.relative_to(ROOT)),
                                seed=md["seed"], gamma=cfg["gamma"],
                                block_steps=md.get("steps_per_block", md.get("steps_per_episode")),
                                horizon=md["horizon"], budget=run["budget"],
                                validation_seconds=run["plant"]["T"] if is_pendulum else run.get("validation_seconds", 20),
                                first_rank_step=best["transitions"], failures=best.get("failures", 0),
                                cost=cost, score=score(best),
                                best_exists=history.with_name("best.pt").exists(),
                                last_exists=history.with_name("last.pt").exists(),
                                transferred_configuration=selected))
    write_csv(output / "historical_validation.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    audit(parser.parse_args().output)
