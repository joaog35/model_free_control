"""Generate and resume teacher trajectories without importing PyTorch for IPOPT."""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from magnetic_diffusion_numeric import ProblemConfig, LinearMagneticModel, solve_magnetic_ipopt
from operator_config import (branch_values, dataset_signature, sample_problem,
                             sensor_grids, write_json)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    os.replace(temporary, path)


def load_dataset(path, config=None):
    with np.load(path, allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    if str(data.get("format_version")) != "1":
        raise ValueError("Unsupported dataset format.")
    if config is not None and str(data["signature"]) != dataset_signature(config):
        raise ValueError("Dataset settings differ from this JSON. Use the original settings or generate into another --out directory.")
    return data


def generate_dataset(config, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    signature = dataset_signature(config)
    settings = config["dataset"]
    counts = [settings[k] for k in ("train_cases", "validation_cases", "test_cases")]
    total = sum(counts)
    grids = sensor_grids(config)
    manifest = directory / "dataset_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError("This output directory contains a different dataset. Choose a new --out directory.")
    write_json(manifest, {"format_version": 1, "signature": signature, "configuration": config})
    base = ProblemConfig(**config["problem"])
    model = LinearMagneticModel(base)
    x, t = np.meshgrid(model.x_control, model.t[:-1])
    coordinates = np.column_stack((x.ravel(), t.ravel()))
    features, controls, states, cases, costs, diagnostics = [], [], [], [], [], []
    started = time.perf_counter()
    for index in range(total):
        problem = sample_problem(config, index)
        case_path = directory / "cases" / f"case_{index:06d}.npz"
        reused = settings["resume"] and case_path.exists()
        if reused:
            with np.load(case_path, allow_pickle=False) as file:
                if str(file["signature"]) != signature or json.loads(str(file["case_json"])) != json.loads(json.dumps(asdict(problem))):
                    raise ValueError(f"Cached case {index} belongs to different settings.")
                item = {key: file[key] for key in file.files}
        else:
            if settings["teacher"] == "ipopt":
                result = solve_magnetic_ipopt(problem)
                diagnostic = {"teacher": "ipopt", "success": bool(result["success"]),
                              "message": result["message"], "J": float(result["J"]),
                              "dynamics_residual": float(result["max_dynamics_residual"])}
            else:
                from magnetic_diffusion_ocp_pinn import TrainingConfig, train_one
                training = TrainingConfig(**settings["ocp_pinn_training"])
                training = replace(training, seed=training.seed + index)
                _, result, _ = train_one(problem, training, verbose=True)
                diagnostic = {"teacher": "ocp_pinn", "success": bool(result["success"]),
                              "message": result["message"], "J": float(result["J"]),
                              "max_scaled_residual": float(result["pinn_residual_max_scaled"]),
                              "state_replay_rms_error": float(result["state_replay_rms_error"])}
                if settings["require_pinn_success"] and not result["success"]:
                    raise RuntimeError(f"OCP-PINN case {index} did not meet its residual tolerance; it was not saved. Increase teacher training or explicitly set require_pinn_success=false to use approximate labels.")
            item = {
                "signature": signature, "case_json": json.dumps(asdict(problem)),
                "branch": branch_values(problem, grids), "U": result["U"],
                "X": result["X"], "J": result["J"],
                "diagnostics_json": json.dumps(diagnostic),
            }
            save_npz(case_path, **item)
        u, z = np.asarray(item["U"]), np.asarray(item["X"])
        if u.shape != (base.n_steps, model.m) or z.shape != (base.n_steps + 1, model.n):
            raise ValueError(f"Teacher case {index} has an invalid trajectory shape.")
        if not np.all(np.isfinite(u)) or not np.all(np.isfinite(z)):
            raise ValueError(f"Teacher case {index} has non-finite values.")
        if base.action_limit is not None and np.max(np.abs(u)) > base.action_limit + 1e-6:
            raise ValueError(f"Teacher case {index} violates the action bound.")
        features.append(np.asarray(item["branch"]))
        controls.append(u.ravel())
        states.append(z)
        cases.append(str(item["case_json"]))
        costs.append(float(item["J"]))
        diagnostics.append(json.loads(str(item["diagnostics_json"])))
        print(f"Dataset {index + 1}/{total}: {'cached' if reused else settings['teacher']}, J={costs[-1]:.6g}", flush=True)
    permutation = np.random.default_rng(config["sampling"]["seed"] + 1).permutation(total)
    train, validation, test = np.split(permutation, np.cumsum(counts)[:-1])
    branch = np.asarray(features)
    unique_count = len(np.unique(np.round(branch, decimals=12), axis=0))
    if unique_count < total:
        warnings.warn("Repeated input functions were generated. Fixed/zero families can repeat across splits; these repeats do not measure generalization.", stacklevel=2)
    path = directory / "dataset.npz"
    save_npz(path, format_version=1, signature=signature,
             config_json=json.dumps(config), branch=branch,
             coordinates=coordinates, U=np.asarray(controls), X=np.asarray(states),
             J=np.asarray(costs), cases_json=np.asarray(cases),
             train_indices=train, validation_indices=validation, test_indices=test,
             initial_sensors=grids[0], reference_sensors=grids[1], reference_times=grids[2])
    write_json(directory / "dataset_summary.json", {
        "teacher": settings["teacher"], "cases": total, "unique_input_functions": unique_count,
        "train_cases": len(train), "validation_cases": len(validation), "test_cases": len(test),
        "branch_dimension": branch.shape[1], "control_queries_per_case": len(coordinates),
        "elapsed_seconds": time.perf_counter() - started,
        "split_unit": "complete initial-state/reference pairs", "cases_diagnostics": diagnostics,
    })
    return path
