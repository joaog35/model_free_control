"""Learn a magnetic-diffusion control operator from sine-series inputs.

Examples:
  python magnetic_diffusion_deeponet.py --config config_deeponet.json --mode all
  python magnetic_diffusion_deeponet.py --config config_deeponet.json --mode generate
  python magnetic_diffusion_deeponet.py --config config_deeponet.json --mode train
  python magnetic_diffusion_deeponet.py --config config_deeponet.json --mode evaluate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from magnetic_diffusion_numeric import (ProblemConfig, rollout_controls,
                                        save_results, solve_magnetic_ipopt)
from operator_config import (default_config, evaluation_problem, load_config,
                             write_json)
from operator_data import generate_dataset, load_dataset


def comparison(result, target_u, target_x, target_cost, label):
    gap = float(result["J"] - target_cost)
    return {
        "reference_method": label, "operator_cost": float(result["J"]),
        "reference_cost": float(target_cost), "absolute_cost_gap": gap,
        "relative_cost_gap": gap / abs(target_cost) if abs(target_cost) > 1e-12 else None,
        "control_rmse": float(np.sqrt(np.mean((result["U"] - target_u) ** 2))),
        "state_rmse": float(np.sqrt(np.mean((result["X"] - target_x) ** 2))),
    }


def evaluate_case(operator, problem):
    started = time.perf_counter()
    controls = operator.controls(problem)
    inference_seconds = time.perf_counter() - started
    result = rollout_controls(problem, controls)
    result.update(method="deeponet_control_operator", feedback=False,
                  inference_seconds=inference_seconds,
                  cost_evaluation="Feasible replay in the original FEM/implicit-Euler plant",
                  control_representation="DeepONet sampled at spatial cell centers and held over each time interval")
    return result


def evaluate_operator(operator, config, directory, dataset_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if config["sensors"] != operator.config["sensors"]:
        raise ValueError("Inference must use the sensor grids stored in the checkpoint.")
    problem = evaluation_problem(config)
    result = evaluate_case(operator, problem)
    output = {"example_cost": result["J"], "feedback": False,
              "example_inference_seconds": result["inference_seconds"],
              "checkpoint_selection": operator.checkpoint_info,
              "loss_config": operator.config["loss"],
              "fourier_features": operator.config["model"]["fourier_features"]}
    if config["evaluation"]["compare_ipopt"]:
        target = solve_magnetic_ipopt(problem)
        output["example_comparison"] = comparison(result, target["U"], target["X"], target["J"], "ipopt")
        save_results(target, directory / "example_ipopt", plots=config["evaluation"]["plots"])
    save_results(result, directory / "example_deeponet", plots=config["evaluation"]["plots"])
    if dataset_path is not None and Path(dataset_path).exists():
        data = load_dataset(dataset_path)
        if str(data["signature"]) != operator.checkpoint_info["dataset_signature"]:
            raise ValueError("The evaluation dataset does not belong to this checkpoint.")
        from deeponet_model import errors, assess_operator
        output["test_control_metrics"] = errors(operator.model, data, data["test_indices"],
                                                operator.config["training"]["prediction_chunk"])
        output["test_trajectory_metrics"] = assess_operator(operator.model, data, data["test_indices"])
        rows = []
        for index in data["test_indices"][:config["evaluation"]["test_rollouts"]]:
            case_problem = ProblemConfig(**json.loads(str(data["cases_json"][index])))
            replay = evaluate_case(operator, case_problem)
            metric = comparison(replay, data["U"][index].reshape(replay["U"].shape),
                                data["X"][index], float(data["J"][index]),
                                operator.config["dataset"]["teacher"])
            metric.update(case_index=int(index), dynamics_residual=replay["max_dynamics_residual"])
            rows.append(metric)
        output["test_rollouts"] = rows
    write_json(directory / "evaluation_summary.json", output)
    print(json.dumps(output, indent=2, allow_nan=False), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("generate", "train", "evaluate", "all"), default="all")
    parser.add_argument("--out", type=Path, default=Path("results_deeponet"))
    parser.add_argument("--dataset", type=Path, help="Existing dataset.npz, for train/evaluate.")
    parser.add_argument("--checkpoint", type=Path, help="Existing deeponet.pt, for evaluate.")
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:0; overrides DeepONet execution only.")
    parser.add_argument("--write-default-config", type=Path)
    args = parser.parse_args()
    if args.write_default_config:
        write_json(args.write_default_config, default_config())
        return
    if args.checkpoint and args.mode != "evaluate":
        parser.error("--checkpoint is only used with --mode evaluate.")
    if args.dataset and args.mode in ("generate", "all"):
        parser.error("Use --dataset with train/evaluate, or let all generate into --out.")
    dataset_path = args.dataset or args.out / "dataset.npz"
    if args.mode == "evaluate":
        from deeponet_model import load_operator
        operator = load_operator(args.checkpoint or args.out / "deeponet.pt", args.device or "auto")
        config = load_config(args.config) if args.config is not None else operator.config
        evaluate_operator(operator, config, args.out / "evaluation", dataset_path)
        return
    config = load_config(args.config)
    if args.device is not None:
        config["training"]["device"] = args.device
        from operator_config import validate_config
        validate_config(config)
    if args.mode in ("generate", "all"):
        dataset_path = generate_dataset(config, args.out)
    if args.mode in ("train", "all"):
        if not dataset_path.exists():
            parser.error("Dataset not found. Run --mode generate or --mode all first.")
        from deeponet_model import train_operator
        operator, _ = train_operator(config, dataset_path, args.out)
        if args.mode == "all":
            evaluate_operator(operator, config, args.out / "evaluation", dataset_path)


if __name__ == "__main__":
    main()
