"""PyTorch DeepONet: sampled (z0, z_ref) -> distributed control u(x,t)."""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from magnetic_diffusion_numeric import ProblemConfig
from operator_config import (SERIES_KEYS, branch_values, dataset_signature, sensor_grids,
                             write_json, resolve_config)
from operator_data import load_dataset
from differentiable_magnetic_model import DifferentiableMagneticModel, ReplayData


def runtime(training, device=None):
    torch.set_num_threads(training["cpu_threads"])
    name = training["device"] if device is None else device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch installation.")
    return torch.device(name), getattr(torch, training["dtype"])


def mlp(input_dim, hidden, output_dim, activation):
    layers = []
    dimensions = [input_dim, *hidden, output_dim]
    kind = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}[activation]
    for i, (n_in, n_out) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        layer = nn.Linear(n_in, n_out)
        nn.init.xavier_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if i < len(dimensions) - 2:
            layers.append(kind())
    return nn.Sequential(*layers)


class FourierFeatures(nn.Module):
    """Fixed spatial sine modes and temporal frequencies in physical Hz."""

    def __init__(self, problem, settings):
        super().__init__()
        self.problem, self.settings = problem, settings
        self.enabled = settings["enabled"]
        for name in ("spatial_modes", "temporal_frequencies_hz"):
            values = settings[name] if self.enabled else []
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32))
        self.output_dim = 2
        if self.enabled:
            self.output_dim = (2 * int(settings["include_coordinates"]) +
                               2 * (len(self.spatial_modes) + len(self.temporal_frequencies_hz)))

    def forward(self, coordinates):
        x, t = coordinates[:, :1] / self.problem.length, coordinates[:, 1:2]
        raw = torch.cat((2 * x - 1, 2 * t / self.problem.T - 1), dim=1)
        if not self.enabled:
            return raw
        features = [raw] if self.settings["include_coordinates"] else []
        if self.spatial_modes.numel():
            phase = math.pi * x * self.spatial_modes[None]
            features.extend((torch.sin(phase), torch.cos(phase)))
        if self.temporal_frequencies_hz.numel():
            phase = 2 * math.pi * t * self.temporal_frequencies_hz[None]
            features.extend((torch.sin(phase), torch.cos(phase)))
        return torch.cat(features, dim=1)


class DeepONet(nn.Module):
    """One branch for the two concatenated input functions; one (x,t) trunk.

    The same branch encoding is reused for every space-time query of a case.
    No boundary factor is applied to u: the zero boundary conditions constrain
    the state potential, not the distributed current density.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.problem = ProblemConfig(**config["problem"])
        s, m = config["sensors"], config["model"]
        self.initial_dimension = s["initial_points"]
        dimension = self.initial_dimension + s["reference_points"] * s["reference_times"]
        self.branch = mlp(dimension, m["branch_hidden"], m["latent_dim"], m["activation"])
        self.trunk_features = FourierFeatures(self.problem, m["fourier_features"])
        self.trunk = mlp(self.trunk_features.output_dim, m["trunk_hidden"], m["latent_dim"], m["activation"])
        # Start with small distributed currents before cost-guided training.
        with torch.no_grad():
            self.trunk[-1].weight.mul_(0.1)
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("input_mean", torch.zeros(dimension))
        self.register_buffer("input_scale", torch.ones(dimension))
        self.register_buffer("output_scale", torch.ones(()))
        self.register_buffer("cost_loss_scale", torch.ones(()))

    @torch.no_grad()
    def fit_normalization(self, training_branches, training_controls, training_costs=None):
        """Only the training split determines the input/output normalization."""
        features = np.asarray(training_branches)
        mean = features.mean(axis=0)
        scale = np.ones_like(mean)
        for indices in (slice(0, self.initial_dimension), slice(self.initial_dimension, None)):
            scale[indices] = max(float(np.sqrt(np.mean((features[:, indices] - mean[indices]) ** 2))), 1e-3)
        self.input_mean.copy_(torch.as_tensor(mean, device=self.bias.device, dtype=self.bias.dtype))
        self.input_scale.copy_(torch.as_tensor(scale, device=self.bias.device, dtype=self.bias.dtype))
        output_scale = self.problem.action_limit
        if output_scale is None:
            output_scale = max(float(np.sqrt(np.mean(np.asarray(training_controls) ** 2))), 1e-3)
        self.output_scale.fill_(output_scale)
        scale = self.config["loss"]["cost_scale"]
        if scale is None:
            scale = 1.0 if training_costs is None else float(np.mean(training_costs))
            scale = max(scale, self.config["loss"]["scale_floor"])
        if not math.isfinite(scale):
            raise ValueError("Non-finite teacher costs cannot define the loss scale.")
        self.cost_loss_scale.fill_(scale)

    def encode_branch(self, features):
        return self.branch((features - self.input_mean) / self.input_scale)

    def encode_trunk(self, coordinates):
        return self.trunk(self.trunk_features(coordinates))

    def combine(self, branch_code, trunk_code):
        raw = branch_code @ trunk_code.T / math.sqrt(self.config["model"]["latent_dim"]) + self.bias
        if self.problem.action_limit is not None:
            return self.problem.action_limit * torch.tanh(raw)
        return self.output_scale * raw

    def forward(self, features, coordinates):
        """Cartesian output (n_functions,n_queries), with physical x [m],t [s]."""
        return self.combine(self.encode_branch(features), self.encode_trunk(coordinates))


def prediction_tensor(model, features, coordinates, chunk=4096):
    """Differentiable Cartesian queries; reuse the branch code across chunks."""
    ref = model.bias
    features = torch.as_tensor(features, device=ref.device, dtype=ref.dtype)
    coordinates = torch.as_tensor(coordinates, device=ref.device, dtype=ref.dtype)
    code = model.encode_branch(features)
    return torch.cat([
        model.combine(code, model.encode_trunk(coordinates[start:start + chunk]))
        for start in range(0, len(coordinates), chunk)
    ], dim=1)


@torch.no_grad()
def prediction_matrix(model, features, coordinates, chunk=4096):
    model.eval()
    return prediction_tensor(model, features, coordinates, chunk).cpu().numpy()


@torch.no_grad()
def errors(model, dataset, indices, chunk=4096):
    """Legacy control-only diagnostics, also used for inexpensive comparisons."""
    squared_error = squared_target = 0.0
    count, maximum = 0, 0.0
    for start in range(0, len(indices), 8):
        selection = indices[start:start + 8]
        prediction = prediction_matrix(model, dataset["branch"][selection], dataset["coordinates"], chunk)
        target = dataset["U"][selection]
        difference = prediction - target
        squared_error += float(np.sum(difference ** 2))
        squared_target += float(np.sum(target ** 2))
        count += difference.size
        maximum = max(maximum, float(np.max(np.abs(difference))))
    return {"mse": squared_error / count, "rmse": math.sqrt(squared_error / count),
            "relative_l2": math.sqrt(squared_error / squared_target) if squared_target > 1e-24 else None,
            "max_absolute_error": maximum, "cases": len(indices)}


def physical_weight_factor(config, epoch):
    """Warm up with supervised control loss, then introduce full replay losses."""
    losses = config["loss"]
    if losses["control_weight"] == 0:
        return 1.0  # A cost-only/state-only run must have a nonzero objective.
    if epoch <= losses["warmup_epochs"]:
        return 0.0
    if losses["ramp_epochs"] == 0:
        return 1.0
    return min(1.0, (epoch - losses["warmup_epochs"]) / losses["ramp_epochs"])


def weighted_loss(terms, settings, factor=1.0):
    return (settings["control_weight"] * terms["control_loss"] +
            factor * settings["state_weight"] * terms["state_loss"] +
            factor * settings["cost_weight"] * terms["cost_loss"])


@torch.no_grad()
def assess_operator(model, dataset, indices, plant=None, replay_data=None):
    """Whole-trajectory validation, with fixed weights independent of warm-up."""
    model.eval()
    settings, losses = model.config["training"], model.config["loss"]
    ref = model.bias
    if plant is None:
        plant = DifferentiableMagneticModel(model.problem).to(device=ref.device, dtype=ref.dtype)
    if replay_data is None:
        replay_data = ReplayData(dataset, model.problem)
    sums = dict(squared_error=0.0, squared_target=0.0, cost=0.0, state_error=0.0)
    maximum, count = 0.0, 0
    batch = losses["rollout_batch_size"]
    for start in range(0, len(indices), batch):
        selection = indices[start:start + batch]
        flat = prediction_tensor(model, dataset["branch"][selection], dataset["coordinates"],
                                 settings["prediction_chunk"])
        target = torch.as_tensor(dataset["U"][selection], device=ref.device, dtype=ref.dtype)
        difference = flat - target
        controls = flat.reshape(len(selection), model.problem.n_steps, model.problem.n_elements)
        initial, reference, states = replay_data.tensors(selection, ref)
        costs, state_error = plant(controls, initial, reference, states)
        sums["squared_error"] += float(difference.square().sum())
        sums["squared_target"] += float(target.square().sum())
        sums["cost"] += float(costs.sum())
        sums["state_error"] += float(state_error.sum())
        count += difference.numel()
        maximum = max(maximum, float(difference.abs().max()))
    mse = sums["squared_error"] / count
    mean_cost = sums["cost"] / len(indices)
    teacher_cost = float(np.mean(dataset["J"][indices]))
    scale = float(model.cost_loss_scale)
    terms = {"control_loss": mse / float(model.output_scale) ** 2,
             "state_loss": sums["state_error"] / len(indices) / scale,
             "cost_loss": mean_cost / scale}
    metrics = {
        "mse": mse, "rmse": math.sqrt(mse),
        "relative_l2": math.sqrt(sums["squared_error"] / sums["squared_target"])
                       if sums["squared_target"] > 1e-24 else None,
        "max_absolute_error": maximum, "cases": len(indices),
        "mean_cost": mean_cost, "mean_teacher_cost": teacher_cost,
        "mean_cost_gap": mean_cost - teacher_cost,
        "relative_mean_cost_gap": ((mean_cost - teacher_cost) / abs(teacher_cost)
                                   if abs(teacher_cost) > losses["scale_floor"] else None),
        **terms, "total_loss": weighted_loss(terms, losses),
    }
    if not all(math.isfinite(metrics[key]) for key in
               ("mse", "mean_cost", "state_loss", "cost_loss", "total_loss")):
        raise FloatingPointError("Non-finite validation quantities.")
    return metrics


def selection_score(metrics, name):
    return metrics[{"mean_cost": "mean_cost", "control_mse": "mse", "total_loss": "total_loss"}[name]]


def save_checkpoint(model, config, path, epoch, metrics):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    name = config["training"]["selection_metric"]
    torch.save({"format_version": 2, "architecture": "initial_reference_control_deeponet",
                "config": config, "dataset_signature": dataset_signature(config),
                "best_epoch": epoch, "validation_mse": metrics["mse"],
                "validation_mean_cost": metrics["mean_cost"], "selection_metric": name,
                "selection_score": selection_score(metrics, name),
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()}},
               temporary)
    os.replace(temporary, path)


def train_operator(config, dataset_path, directory):
    config = resolve_config(config)
    data = load_dataset(dataset_path, config)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings, losses = config["training"], config["loss"]
    device, dtype = runtime(settings)
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    model = DeepONet(config).to(device=device, dtype=dtype)
    p = model.problem
    train_indices, val_indices = data["train_indices"], data["validation_indices"]
    model.fit_normalization(data["branch"][train_indices], data["U"][train_indices],
                            data["J"][train_indices])
    plant = DifferentiableMagneticModel(p).to(device=device, dtype=dtype)
    replay_data = ReplayData(data, p)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["epochs"] * settings["steps_per_epoch"],
        eta_min=settings["final_learning_rate"])
    chunk = settings["prediction_chunk"]
    checkpoint = directory / "deeponet.pt"
    initial = assess_operator(model, data, val_indices, plant, replay_data)
    criterion = settings["selection_metric"]
    best_score, best_epoch = selection_score(initial, criterion), 0
    save_checkpoint(model, config, checkpoint, 0, initial)
    history = []

    def record(epoch, averages, factor, validation):
        row = dict(epoch=epoch, **averages, physics_weight_factor=factor,
                   effective_control_weight=losses["control_weight"],
                   effective_state_weight=factor * losses["state_weight"],
                   effective_cost_weight=factor * losses["cost_weight"],
                   validation_mse=validation["mse"], validation_rmse=validation["rmse"],
                   validation_mean_cost=validation["mean_cost"],
                   validation_state_loss=validation["state_loss"],
                   validation_cost_loss=validation["cost_loss"],
                   validation_total_loss=validation["total_loss"],
                   selection_metric=criterion,
                   selection_score=selection_score(validation, criterion),
                   learning_rate=scheduler.get_last_lr()[0])
        history.append(row)

    keys = ("train_total_loss", "train_control_loss", "train_state_loss",
            "train_cost_loss", "train_mean_cost", "train_scaled_mse")
    record(0, dict.fromkeys(keys, None), physical_weight_factor(config, 0), initial)
    started = time.perf_counter()
    print(f"Training on {device}; losses (control,state,cost)="
          f"({losses['control_weight']},{losses['state_weight']},{losses['cost_weight']}); "
          f"normalization J={float(model.cost_loss_scale):.6g}; selection={criterion}; "
          f"initial validation J={initial['mean_cost']:.6g}", flush=True)
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        totals = dict.fromkeys(keys, 0.0)
        factor = physical_weight_factor(config, epoch)
        use_replay = factor > 0 and (losses["state_weight"] > 0 or losses["cost_weight"] > 0)
        for _ in range(settings["steps_per_epoch"]):
            cases = rng.choice(train_indices, size=settings["functions_per_batch"], replace=True)
            n = settings["points_per_batch"]
            times = rng.random(n)
            times[n // 2:] **= settings["time_sampling_power"]
            time_ids = np.minimum((times * p.n_steps).astype(int), p.n_steps - 1)
            point_ids = time_ids * p.n_elements + rng.integers(0, p.n_elements, size=n)
            features = torch.as_tensor(data["branch"][cases], device=device, dtype=dtype)
            coordinates = torch.as_tensor(data["coordinates"][point_ids], device=device, dtype=dtype)
            target = torch.as_tensor(data["U"][cases[:, None], point_ids[None, :]],
                                     device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            control_loss = (((model(features, coordinates) - target) / model.output_scale) ** 2).mean()
            terms = dict(control_loss=control_loss,
                         state_loss=model.bias.new_zeros(()), cost_loss=model.bias.new_zeros(()))
            mean_cost = model.bias.new_zeros(())
            if use_replay:
                selected = cases[:min(losses["rollout_batch_size"], len(cases))]
                full = prediction_tensor(model, data["branch"][selected], data["coordinates"], chunk)
                controls = full.reshape(len(selected), p.n_steps, p.n_elements)
                initial_state, reference, teacher_states = replay_data.tensors(selected, model.bias)
                costs, state_errors = plant(controls, initial_state, reference, teacher_states)
                mean_cost = costs.mean()
                terms["cost_loss"] = mean_cost / model.cost_loss_scale
                terms["state_loss"] = state_errors.mean() / model.cost_loss_scale
            total = weighted_loss(terms, losses, factor)
            if not torch.isfinite(total):
                raise FloatingPointError("Non-finite total loss; check scales and learning rate.")
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            values = dict(train_total_loss=total, train_control_loss=terms["control_loss"],
                          train_state_loss=terms["state_loss"], train_cost_loss=terms["cost_loss"],
                          train_mean_cost=mean_cost, train_scaled_mse=terms["control_loss"])
            for key in keys:
                totals[key] += float(values[key].detach()) / settings["steps_per_epoch"]
        if not use_replay:
            # Do not confuse a skipped replay with a measured zero physical loss.
            for key in ("train_state_loss", "train_cost_loss", "train_mean_cost"):
                totals[key] = None
        monitored = epoch % settings["validate_every"] == 0 or epoch == settings["epochs"]
        if monitored:
            validation = assess_operator(model, data, val_indices, plant, replay_data)
            score = selection_score(validation, criterion)
            record(epoch, totals, factor, validation)
            if score < best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(model, config, checkpoint, epoch, validation)
        if epoch % settings["log_every"] == 0 or epoch == settings["epochs"]:
            state_text = "off" if totals["train_state_loss"] is None else f"{totals['train_state_loss']:.3e}"
            cost_text = "off" if totals["train_cost_loss"] is None else f"{totals['train_cost_loss']:.3e}"
            print(f"Epoch {epoch:5d} | total={totals['train_total_loss']:.3e} "
                  f"control={totals['train_control_loss']:.3e} "
                  f"state={state_text} cost={cost_text} alpha={factor:.2f} | "
                  f"validation J={history[-1]['validation_mean_cost']:.6g} | best epoch={best_epoch}",
                  flush=True)
        ramp_end = (losses["warmup_epochs"] + losses["ramp_epochs"]
                    if losses["control_weight"] > 0 and
                    (losses["state_weight"] > 0 or losses["cost_weight"] > 0) else 0)
        if (monitored and settings["patience"] and
                epoch - max(best_epoch, ramp_end) >= settings["patience"]):
            print(f"Early stopping at epoch {epoch}; restoring epoch {best_epoch}.", flush=True)
            break
    elapsed = time.perf_counter() - started
    operator = load_operator(checkpoint, device=str(device))
    summary = {
        "best_epoch": best_epoch, "epochs_run": epoch, "training_seconds": elapsed,
        "device": str(device), "selection_metric": criterion, "best_selection_score": best_score,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "initial_validation_rmse": initial["rmse"],
        "initial_validation_mean_cost": initial["mean_cost"],
        "validation": assess_operator(operator.model, data, val_indices, plant, replay_data),
        "test": assess_operator(operator.model, data, data["test_indices"], plant, replay_data),
        "loss_config": losses,
        "loss_normalization": {"control_scale": float(model.output_scale),
                               "cost_scale": float(model.cost_loss_scale),
                               "cost_scale_source": "training_teacher_mean" if losses["cost_scale"] is None else "manual"},
        "replay": "Full-order original FEM/implicit Euler, exact linear recurrence by temporal FFT",
        "fourier_features": config["model"]["fourier_features"],
        "supervision": config["dataset"]["teacher"], "feedback": False,
    }
    write_json(directory / "training_summary.json", summary)
    write_json(directory / "config_used.json", config)
    with (directory / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved best DeepONet: validation J={summary['validation']['mean_cost']:.6g}, "
          f"test J={summary['test']['mean_cost']:.6g}", flush=True)
    return operator, summary


class ControlOperator:
    """Inference helper. Each input pair determines a finite-horizon trajectory."""

    def __init__(self, model, checkpoint_info=None):
        self.model = model
        self.config = model.config
        self.problem = model.problem
        self.grids = sensor_grids(self.config)
        self.checkpoint_info = checkpoint_info or {}

    def _check_problem(self, problem):
        current, expected = asdict(problem), asdict(self.problem)
        ignored = set(SERIES_KEYS) | {"seed", "ipopt_tol", "ipopt_max_iter", "ipopt_print_level", "include_remaining_time"}
        changed = [key for key in expected if key not in ignored and current[key] != expected[key]]
        if changed:
            raise ValueError(f"The checkpoint was trained for different physical/cost/grid settings: {changed}. Retrain for this problem.")
        for prefix, count in (("initial", len(self.grids[0])), ("reference", len(self.grids[1]))):
            modes = getattr(problem, prefix + "_mode_numbers") or range(1, len(getattr(problem, prefix + "_modes")) + 1)
            if any(mode >= min(problem.n_elements, count - 1) for mode in modes):
                raise ValueError(f"The {prefix} profile is unresolved by the saved mesh/sensors.")
        f = max(problem.reference_frequencies, default=0.0)
        if f > 0 and (len(self.grids[2]) < 3 or f * problem.T / (len(self.grids[2]) - 1) >= 0.5 or f * problem.dt >= 0.5):
            raise ValueError("The reference frequency is unresolved by the saved time sensors/grid.")

    def predict_samples(self, initial_samples, reference_samples, coordinates):
        """Input functions may also be supplied directly at the saved sensors.

        z0 shape (initial_points,), reference shape (reference_times,reference_points).
        All values are normalized potential z=a/potential_scale.
        """
        initial = np.asarray(initial_samples, dtype=float)
        target = np.asarray(reference_samples, dtype=float)
        if initial.shape != self.grids[0].shape or target.shape != (len(self.grids[2]), len(self.grids[1])):
            raise ValueError("Input samples do not match the checkpoint sensor grids.")
        features = np.r_[initial, target.ravel()][None, :]
        if not np.all(np.isfinite(features)):
            raise ValueError("Input samples must be finite.")
        if max(np.max(np.abs(initial[[0, -1]])), np.max(np.abs(target[:, [0, -1]]))) > 1e-7:
            raise ValueError("Input potential samples must satisfy the zero boundary conditions.")
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) == 0 or not np.all(np.isfinite(coordinates)):
            raise ValueError("coordinates must be a nonempty finite (n,2) array of x [m], t [s].")
        if np.any(coordinates < 0) or np.any(coordinates[:, 0] > self.problem.length) or np.any(coordinates[:, 1] > self.problem.T):
            raise ValueError("Coordinates must lie inside [0,L] x [0,T].")
        return prediction_matrix(self.model, features, coordinates, self.config["training"]["prediction_chunk"])[0]

    def predict(self, problem, coordinates, initial_samples=None):
        self._check_problem(problem)
        values = branch_values(problem, self.grids, initial_samples)
        return self.predict_samples(values[:len(self.grids[0])],
                                   values[len(self.grids[0]):].reshape(len(self.grids[2]), len(self.grids[1])),
                                   coordinates)

    def controls(self, problem):
        """Sample cell centers at interval starts: (n_steps,n_elements)."""
        x = (np.arange(problem.n_elements) + 0.5) * problem.length / problem.n_elements
        t = np.arange(problem.n_steps) * problem.dt
        xx, tt = np.meshgrid(x, t)
        return self.predict(problem, np.c_[xx.ravel(), tt.ravel()]).reshape(problem.n_steps, problem.n_elements)


def load_operator(path, device="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint.get("format_version")
    if version not in (1, 2) or checkpoint.get("architecture") != "initial_reference_control_deeponet":
        raise ValueError("This is not a supported initial/reference DeepONet checkpoint.")
    config = resolve_config(checkpoint["config"], legacy_checkpoint=version == 1)
    target, dtype = runtime(config["training"], device)
    model = DeepONet(config).to(device=target, dtype=dtype)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    allowed = {"cost_loss_scale", "trunk_features.spatial_modes", "trunk_features.temporal_frequencies_hz"} if version == 1 else set()
    if unexpected or set(missing) - allowed:
        raise ValueError(f"Checkpoint parameters do not match the architecture: missing={missing}, unexpected={unexpected}")
    model.eval()
    info = {key: checkpoint[key] for key in ("best_epoch", "validation_mse", "dataset_signature")}
    info.update(selection_metric=checkpoint.get("selection_metric", "control_mse"),
                selection_score=checkpoint.get("selection_score", checkpoint["validation_mse"]),
                validation_mean_cost=checkpoint.get("validation_mean_cost"))
    return ControlOperator(model, info)
