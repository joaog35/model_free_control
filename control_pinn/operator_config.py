"""JSON settings, reproducible sine families and branch sensors."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from magnetic_diffusion_numeric import ProblemConfig, initial_profile, reference_profile


SERIES_KEYS = (
    "initial_modes", "initial_mode_numbers", "reference_modes",
    "reference_mode_numbers", "reference_frequencies", "reference_phases",
)


def default_config():
    problem = asdict(ProblemConfig())
    # Training cases are defined by sampling; the example case is in evaluation.
    for key in SERIES_KEYS:
        problem.pop(key)
    return {
        "format_version": 2,
        "problem": problem,
        "sampling": {
            "seed": 42,
            "initial_terms": [
                {"spatial_modes": [1], "amplitude": [-1.0, 1.0], "probability": 1.0},
                {"spatial_modes": [2], "amplitude": [-0.4, 0.4], "probability": 1.0},
                {"spatial_modes": [3, 4], "amplitude": [-0.2, 0.2], "probability": 0.8},
                {"spatial_modes": [5], "amplitude": [-0.1, 0.1], "probability": 0.5},
            ],
            "reference_terms": [
                {"spatial_modes": [1], "amplitude": [-0.6, 0.6],
                 "temporal_frequency_hz": [0.0, 0.0],
                 "phase_radians": math.pi / 2, "probability": 1.0},
                {"spatial_modes": [2, 3], "amplitude": [-0.2, 0.2],
                 "temporal_frequency_hz": [0.1, 0.5],
                 "phase_radians": [0.0, 2 * math.pi], "probability": 0.8},
            ],
        },
        "sensors": {"initial_points": 65, "reference_points": 33, "reference_times": 25},
        "dataset": {
            "train_cases": 64, "validation_cases": 12, "test_cases": 12,
            "teacher": "ipopt", "resume": True, "require_pinn_success": True,
            "ocp_pinn_training": {
                "adam_epochs": 6000, "lbfgs_steps": 1500, "device": "auto",
                "dtype": "float64", "log_every": 500, "residual_tolerance": 0.001,
            },
        },
        "model": {
            "latent_dim": 128, "branch_hidden": [128, 128, 128],
            "trunk_hidden": [128, 128, 128], "activation": "tanh",
            "fourier_features": {
                "enabled": True, "include_coordinates": True,
                "spatial_modes": [1, 2, 3, 4, 5, 6],
                "temporal_frequencies_hz": [0.25, 0.5, 1, 2, 4, 8, 16, 32],
            },
        },
        "loss": {
            "control_weight": 1.0, "state_weight": 1.0, "cost_weight": 0.25,
            "warmup_epochs": 10, "ramp_epochs": 30, "rollout_batch_size": 4,
            "cost_scale": None, "scale_floor": 1e-6,
        },
        "training": {
            "device": "auto", "dtype": "float32", "cpu_threads": 1, "seed": 10,
            "epochs": 1000, "steps_per_epoch": 20, "functions_per_batch": 8,
            "points_per_batch": 256, "time_sampling_power": 2.0,
            "learning_rate": 0.001, "final_learning_rate": 0.00001,
            "weight_decay": 0.000001, "gradient_clip": 1.0,
            "validate_every": 10, "log_every": 10, "patience": 150,
            "prediction_chunk": 4096,
            "selection_metric": "mean_cost",
        },
        "evaluation": {
            "initial_modes": [0.8, -0.2, 0.08], "initial_mode_numbers": [1, 2, 4],
            "reference_modes": [0.3, 0.1], "reference_mode_numbers": [1, 2],
            "reference_frequencies": [0.0, 0.25],
            "reference_phases": [math.pi / 2, math.pi / 2],
            "compare_ipopt": True, "test_rollouts": 4, "plots": True,
        },
    }


def write_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _merge(default, supplied, context="config"):
    if not isinstance(supplied, dict):
        raise ValueError(f"{context} must be an object.")
    unknown = set(supplied) - set(default)
    if unknown:
        raise ValueError(f"Unknown keys in {context}: {sorted(unknown)}")
    result = copy.deepcopy(default)
    for key, value in supplied.items():
        if isinstance(result[key], dict) and key != "ocp_pinn_training":
            result[key] = _merge(result[key], value, f"{context}.{key}")
        else:
            result[key] = value
    return result


def resolve_config(supplied=None, legacy_checkpoint=False):
    supplied = {} if supplied is None else supplied
    config = _merge(default_config(), supplied)
    if config["format_version"] not in (1, 2):
        raise ValueError("Unsupported configuration format_version.")
    config["format_version"] = 2
    if legacy_checkpoint:
        # Old weights were fitted with a two-coordinate trunk and control MSE.
        config["model"]["fourier_features"]["enabled"] = False
        config["loss"].update(control_weight=1.0, state_weight=0.0, cost_weight=0.0,
                              warmup_epochs=0, ramp_epochs=0)
        config["training"]["selection_metric"] = "control_mse"
    validate_config(config)
    return config


def load_config(path=None):
    return resolve_config(None if path is None else json.loads(Path(path).read_text(encoding="utf-8")))


def positive_integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}.")


def interval(value, label):
    values = value if isinstance(value, (list, tuple)) else [value, value]
    if len(values) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                               or not math.isfinite(x) for x in values):
        raise ValueError(f"{label} must be a number or [minimum, maximum].")
    if values[0] > values[1]:
        raise ValueError(f"{label}: minimum exceeds maximum.")
    return float(values[0]), float(values[1])


def validate_config(config):
    if config["format_version"] not in (1, 2):
        raise ValueError("Unsupported configuration format_version.")
    p = ProblemConfig(**config["problem"])
    sensors, data, model, train = (config[k] for k in ("sensors", "dataset", "model", "training"))
    for key, value in sensors.items():
        positive_integer(value, f"sensors.{key}", 3 if key != "reference_times" else 1)
    for key in ("train_cases", "validation_cases", "test_cases"):
        positive_integer(data[key], f"dataset.{key}")
    if data["teacher"] not in ("ipopt", "ocp_pinn"):
        raise ValueError("dataset.teacher must be ipopt or ocp_pinn.")
    for key in ("resume", "require_pinn_success"):
        if not isinstance(data[key], bool):
            raise ValueError(f"dataset.{key} must be boolean.")
    if not isinstance(data["ocp_pinn_training"], dict):
        raise ValueError("dataset.ocp_pinn_training must be an object.")
    positive_integer(config["sampling"]["seed"], "sampling.seed", 0)
    for family in ("initial", "reference"):
        terms = config["sampling"][family + "_terms"]
        if not isinstance(terms, list):
            raise ValueError(f"sampling.{family}_terms must be an array; [] means zero.")
        for i, term in enumerate(terms):
            label = f"sampling.{family}_terms[{i}]"
            allowed = {"spatial_modes", "amplitude", "probability"}
            if family == "reference":
                allowed |= {"temporal_frequency_hz", "phase_radians"}
            if not isinstance(term, dict) or set(term) - allowed:
                raise ValueError(f"Invalid keys in {label}.")
            modes = term.get("spatial_modes")
            if not isinstance(modes, list) or not modes:
                raise ValueError(f"{label}.spatial_modes must be a nonempty list.")
            for mode in modes:
                positive_integer(mode, label + ".spatial_modes")
                count = sensors[family + "_points"]
                if mode >= min(p.n_elements, count - 1):
                    raise ValueError(f"{label}: spatial mode {mode} is unresolved; increase n_elements and {family}_points.")
            interval(term.get("amplitude"), label + ".amplitude")
            prob = term.get("probability", 1.0)
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob) or not 0 <= prob <= 1:
                raise ValueError(f"{label}.probability must be in [0,1].")
            if family == "reference":
                low, high = interval(term.get("temporal_frequency_hz", 0.0), label + ".temporal_frequency_hz")
                interval(term.get("phase_radians", math.pi / 2), label + ".phase_radians")
                if low < 0:
                    raise ValueError(f"{label}: temporal frequency must be nonnegative.")
                if high > 0 and (sensors["reference_times"] < 3 or
                        high * p.T / (sensors["reference_times"] - 1) >= 0.5 or high * p.dt >= 0.5):
                    raise ValueError(f"{label}: temporal frequency violates Nyquist sampling; increase reference_times or reduce dt.")
    if model["activation"] not in ("tanh", "silu", "gelu"):
        raise ValueError("model.activation must be tanh, silu or gelu.")
    positive_integer(model["latent_dim"], "model.latent_dim")
    for key in ("branch_hidden", "trunk_hidden"):
        if not isinstance(model[key], list) or not model[key]:
            raise ValueError(f"model.{key} must be a nonempty list of layer widths.")
        for width in model[key]:
            positive_integer(width, f"model.{key}")
    fourier = model["fourier_features"]
    for key in ("enabled", "include_coordinates"):
        if not isinstance(fourier[key], bool):
            raise ValueError(f"model.fourier_features.{key} must be boolean.")
    for key in ("spatial_modes", "temporal_frequencies_hz"):
        if not isinstance(fourier[key], list):
            raise ValueError(f"model.fourier_features.{key} must be an array.")
        for value in fourier[key]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"model.fourier_features.{key} must contain positive finite frequencies.")
    if fourier["enabled"] and not fourier["include_coordinates"] and not (
            fourier["spatial_modes"] or fourier["temporal_frequencies_hz"]):
        raise ValueError("The Fourier trunk needs coordinates or at least one Fourier frequency.")
    losses = config["loss"]
    for key in ("control_weight", "state_weight", "cost_weight"):
        value = losses[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"loss.{key} must be finite and nonnegative.")
    if sum(losses[key] for key in ("control_weight", "state_weight", "cost_weight")) <= 0:
        raise ValueError("At least one loss weight must be positive.")
    for key in ("warmup_epochs", "ramp_epochs"):
        positive_integer(losses[key], f"loss.{key}", 0)
    positive_integer(losses["rollout_batch_size"], "loss.rollout_batch_size")
    for key in ("cost_scale", "scale_floor"):
        value = losses[key]
        if value is None and key == "cost_scale":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"loss.{key} must be positive; cost_scale may also be null.")
    if train["selection_metric"] not in ("mean_cost", "control_mse", "total_loss"):
        raise ValueError("training.selection_metric must be mean_cost, control_mse or total_loss.")
    for key in ("cpu_threads", "epochs", "steps_per_epoch", "functions_per_batch", "points_per_batch",
                "validate_every", "log_every", "prediction_chunk"):
        positive_integer(train[key], f"training.{key}")
    for key in ("seed", "patience"):
        positive_integer(train[key], f"training.{key}", 0)
    for key in ("learning_rate", "final_learning_rate", "gradient_clip", "time_sampling_power"):
        lo, _ = interval(train[key], f"training.{key}")
        if not isinstance(train[key], (int, float)) or lo <= 0:
            raise ValueError(f"training.{key} must be positive.")
    if train["time_sampling_power"] < 1 or train["final_learning_rate"] > train["learning_rate"]:
        raise ValueError("time_sampling_power must be >= 1 and final_learning_rate <= learning_rate.")
    lo, _ = interval(train["weight_decay"], "training.weight_decay")
    if not isinstance(train["weight_decay"], (int, float)) or lo < 0:
        raise ValueError("weight_decay must be nonnegative.")
    if train["dtype"] not in ("float32", "float64"):
        raise ValueError("training.dtype must be float32 or float64.")
    device = train["device"]
    if not isinstance(device, str) or (device not in ("auto", "cpu") and not device.startswith("cuda")):
        raise ValueError("training.device must be auto, cpu or a CUDA device.")
    e = config["evaluation"]
    positive_integer(e["test_rollouts"], "evaluation.test_rollouts", 0)
    if not isinstance(e["plots"], bool) or not isinstance(e["compare_ipopt"], bool):
        raise ValueError("evaluation.plots and compare_ipopt must be boolean.")
    evaluation_problem(config)


def sample_problem(config, case_index):
    """Each case has its own seed, so resuming never changes the remaining cases."""
    rng = np.random.default_rng(np.random.SeedSequence([config["sampling"]["seed"], case_index]))
    values = {key: () for key in SERIES_KEYS}
    for family in ("initial", "reference"):
        amplitudes, modes, frequencies, phases = [], [], [], []
        for term in config["sampling"][family + "_terms"]:
            if rng.random() >= term.get("probability", 1.0):
                continue
            amplitudes.append(float(rng.uniform(*interval(term["amplitude"], "amplitude"))))
            modes.append(int(rng.choice(term["spatial_modes"])))
            if family == "reference":
                frequencies.append(float(rng.uniform(*interval(term.get("temporal_frequency_hz", 0.0), "frequency"))))
                phases.append(float(rng.uniform(*interval(term.get("phase_radians", math.pi / 2), "phase"))))
        values[family + "_modes"] = tuple(amplitudes)
        values[family + "_mode_numbers"] = tuple(modes)
        if family == "reference":
            values["reference_frequencies"], values["reference_phases"] = tuple(frequencies), tuple(phases)
    return replace(ProblemConfig(**config["problem"]), **values)


def evaluation_problem(config):
    return replace(ProblemConfig(**config["problem"]), **{
        key: tuple(config["evaluation"][key]) for key in SERIES_KEYS})


def sensor_grids(config):
    p, s = ProblemConfig(**config["problem"]), config["sensors"]
    return (np.linspace(0, p.length, s["initial_points"]),
            np.linspace(0, p.length, s["reference_points"]),
            np.linspace(0, p.T, s["reference_times"]))


def branch_values(problem, grids, initial_values=None):
    """Pack [z0(x_i), z_ref(x_j,t_k)] with the time index outermost."""
    x0, xr, tr = grids
    initial = initial_profile(x0, problem) if initial_values is None else np.asarray(initial_values)
    if initial.shape != x0.shape or not np.all(np.isfinite(initial)):
        raise ValueError("initial_values must contain one finite z0 value per initial sensor.")
    target = reference_profile(xr[None, :], tr[:, None], problem)
    return np.concatenate((initial, target.ravel()))


def dataset_signature(config):
    # Training, plotting and inference choices do not change an existing dataset.
    relevant = {key: copy.deepcopy(config[key]) for key in ("problem", "sampling", "sensors", "dataset")}
    relevant["dataset"].pop("resume")
    if relevant["dataset"]["teacher"] == "ipopt":
        relevant["dataset"].pop("ocp_pinn_training")
        relevant["dataset"].pop("require_pinn_success")
    encoded = json.dumps(relevant, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()
