"""DeepONet with an auxiliary FEM costate and identical with/without metrics.

Place beside magnetic_diffusion_deeponet.py and its existing helper modules.
The original modules are imported, never patched or duplicated.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deeponet_model import (ControlOperator, DeepONet, load_operator as load_original,
                            physical_weight_factor, prediction_tensor, runtime,
                            selection_score, weighted_loss)
from differentiable_magnetic_model import DifferentiableMagneticModel, ReplayData
from magnetic_diffusion_deeponet import comparison, evaluate_case
from magnetic_diffusion_numeric import (LinearMagneticModel, ProblemConfig,
                                        save_results, solve_magnetic_ipopt)
from operator_config import (branch_values, dataset_signature, evaluation_problem,
                             positive_integer, resolve_config, write_json)
from operator_data import generate_dataset, load_dataset, save_npz


COSTATE_DEFAULTS = {
    "enabled": True,
    "supervision_weight": 1.0,
    "adjoint_weight": 0.1,
    "terminal_weight": 1.0,
    "optimality_weight": 0.1,
    "scale": None,
    "points_per_batch": 256,
    "adjoint_steps_per_batch": 16,
}
TERM_NAMES = ("control_loss", "state_loss", "cost_loss", "cost_gap_loss",
              "costate_loss", "adjoint_loss", "terminal_loss", "optimality_loss")


def core_config(config):
    """Keep the original strict schema and dataset signature unchanged."""
    result = copy.deepcopy(config)
    result.pop("costate", None)
    result.get("loss", {}).pop("cost_gap_weight", None)
    return result


def resolve_costate_config(supplied=None):
    supplied = copy.deepcopy(supplied or {})
    auxiliary = supplied.pop("costate", {})
    gap_weight = supplied.get("loss", {}).pop("cost_gap_weight", 0.25)
    config = resolve_config(supplied)
    if not isinstance(auxiliary, dict) or set(auxiliary) - set(COSTATE_DEFAULTS):
        raise ValueError("Unknown keys or invalid object in costate settings.")
    config["costate"] = {**COSTATE_DEFAULTS, **auxiliary}
    config["loss"]["cost_gap_weight"] = gap_weight
    c = config["costate"]
    if not isinstance(c["enabled"], bool):
        raise ValueError("costate.enabled must be boolean.")
    for key in ("supervision_weight", "adjoint_weight", "terminal_weight", "optimality_weight"):
        value = c[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"costate.{key} must be finite and nonnegative.")
    if isinstance(gap_weight, bool) or not isinstance(gap_weight, (int, float)) or not math.isfinite(gap_weight) or gap_weight < 0:
        raise ValueError("loss.cost_gap_weight must be finite and nonnegative.")
    if c["scale"] is not None and (isinstance(c["scale"], bool) or
            not isinstance(c["scale"], (int, float)) or not math.isfinite(c["scale"]) or c["scale"] <= 0):
        raise ValueError("costate.scale must be null or positive and finite.")
    for key in ("points_per_batch", "adjoint_steps_per_batch"):
        positive_integer(c[key], "costate." + key)
    return config


def load_costate_config(path=None):
    return resolve_costate_config(None if path is None else json.loads(Path(path).read_text(encoding="utf-8")))


class CostateDeepONet(DeepONet):
    """Original control output, shared branch/trunk, one extra costate head.

    The learned field P is defined by lambda_k = M P_k, where lambda_k is
    the Euclidean gradient of the absolute discounted discrete cost-to-go.
    P is neither an IPOPT constraint multiplier nor an extra measured input.
    """

    def __init__(self, config):
        super().__init__(config)
        dimension = config["model"]["latent_dim"]
        self.costate_head = nn.Linear(config["model"]["trunk_hidden"][-1], dimension)
        nn.init.xavier_normal_(self.costate_head.weight)
        nn.init.zeros_(self.costate_head.bias)
        self.costate_bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("costate_scale", torch.ones(()))

    def encode_costate_trunk(self, coordinates):
        # Share all hidden trunk layers, but give P its own final projection.
        # The original control projection starts deliberately small (x0.1);
        # the costate projection uses its natural normalized Xavier scale.
        hidden = self.trunk_features(coordinates)
        for layer in list(self.trunk.children())[:-1]:
            hidden = layer(hidden)
        return self.costate_head(hidden)

    def combine_costate(self, branch_code, trunk_code, coordinates):
        raw = (branch_code @ trunk_code.T /
               math.sqrt(self.config["model"]["latent_dim"]) + self.costate_bias)
        xi = coordinates[:, 0] / self.problem.length
        return self.costate_scale * raw * (4 * xi * (1 - xi))[None]

    def costate(self, features, coordinates):
        return self.combine_costate(self.encode_branch(features), self.encode_costate_trunk(coordinates), coordinates)


def costate_tensor(model, features, coordinates, chunk=None):
    ref = model.bias
    features = torch.as_tensor(features, device=ref.device, dtype=ref.dtype)
    coordinates = torch.as_tensor(coordinates, device=ref.device, dtype=ref.dtype)
    code = model.encode_branch(features)
    chunk = chunk or model.config["training"]["prediction_chunk"]
    return torch.cat([
        model.combine_costate(code, model.encode_costate_trunk(query), query)
        for query in coordinates.split(chunk)
    ], dim=1)


def costate_grid(model, features, steps):
    steps = np.asarray(steps, dtype=int)
    x = np.linspace(0, model.problem.length, model.problem.n_elements + 1)[1:-1]
    xx, tt = np.meshgrid(x, steps * model.problem.dt)
    coordinates = np.c_[xx.ravel(), tt.ravel()]
    return costate_tensor(model, features, coordinates).reshape(len(features), len(steps), len(x))


def reconstruct_costate(states, reference, problem, numerical=None):
    """Exact backward adjoint of the SAME discrete objective as IPOPT.

    lambda_N = 2*wN*Q*(X_N-reference_N)
    lambda_k = 2*wk*Q*(X_k-reference_k) + Ad.T*lambda_(k+1)
    P_k = solve(M, lambda_k). Supports one trajectory or a leading batch.
    """
    m = numerical or LinearMagneticModel(problem)
    error = np.asarray(states, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    if error.shape[-2:] != (problem.n_steps + 1, m.n):
        raise ValueError("State/reference arrays have an invalid adjoint grid.")
    value = np.empty_like(error)
    weights = problem.stage_multiplier * problem.gamma ** np.arange(problem.n_steps)
    terminal = (problem.gamma ** problem.n_steps * problem.stage_multiplier /
                problem.dt * problem.terminal_weight)
    value[..., -1, :] = 2 * terminal * (error[..., -1, :] @ m.Q.T)
    for k in range(problem.n_steps - 1, -1, -1):
        value[..., k, :] = (2 * weights[k] * (error[..., k, :] @ m.Q.T) +
                            value[..., k + 1, :] @ m.Ad)
    return np.linalg.solve(m.mass, value.reshape(-1, m.n).T).T.reshape(value.shape)


class CostateData:
    """Reconstruct labels from saved teacher states; never solve IPOPT again."""

    def __init__(self, dataset, problem, replay_data):
        self.dataset, self.problem, self.replay_data = dataset, problem, replay_data
        self.numerical = LinearMagneticModel(problem)
        self.cache = {}

    def labels(self, indices):
        missing = [int(i) for i in np.unique(indices) if int(i) not in self.cache]
        if missing:
            _, reference, states = self.replay_data.tensors(missing, torch.zeros((), dtype=torch.float64))
            values = reconstruct_costate(states.numpy(), reference.numpy(), self.problem, self.numerical)
            self.cache.update(zip(missing, values))
        return np.stack([self.cache[int(i)] for i in indices])


class CostatePhysics(DifferentiableMagneticModel):
    """Full-order replay plus discrete adjoint and projected KKT residuals."""

    def __init__(self, problem):
        super().__init__(problem)
        m = LinearMagneticModel(problem)
        arrays = {
            "adjoint_source": 2 * np.linalg.solve(m.mass, m.Q),
            "adjoint_transition": np.linalg.solve(m.mass, m.Ad.T @ m.mass),
            "mass_input": m.mass @ m.Bd,
        }
        for name, array in arrays.items():
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float64))

    def replay(self, controls, initial, reference, teacher_states):
        modes = self._mode_states(controls, initial)
        costs = self._state_penalties(modes - reference @ self.to_modes.T)
        costs = costs + ((self.control_multiplier * controls.square().sum(-1)) * self.stage_weights).sum(1)
        state_errors = self._state_penalties(modes - teacher_states @ self.to_modes.T)
        states = modes @ self.vectors.T
        return costs, state_errors, states

    def residuals(self, model, features, controls, states, reference, steps):
        steps = np.asarray(steps, dtype=int)
        # Evaluate each required time only once, on all interior FEM nodes.
        times, inverse = np.unique(np.r_[steps, steps + 1, self.problem.n_steps], return_inverse=True)
        predicted = costate_grid(model, features, times)
        k = torch.as_tensor(steps, device=controls.device, dtype=torch.long)
        inv = torch.as_tensor(inverse, device=controls.device, dtype=torch.long)
        count = len(steps)
        current, following = predicted[:, inv[:count]], predicted[:, inv[count:2 * count]]
        source = (states[:, k] - reference[:, k]) @ self.adjoint_source.T
        target = (source * self.stage_weights[k][None, :, None] +
                  following @ self.adjoint_transition.T)
        adjoint = ((current - target) / model.costate_scale).square().mean()
        terminal_target = (self.terminal_multiplier *
                           (states[:, -1] - reference[:, -1]) @ self.adjoint_source.T)
        terminal = ((predicted[:, inv[-1]] - terminal_target) / model.costate_scale).square().mean()
        gradient = (2 * self.control_multiplier * self.stage_weights[k][None, :, None] * controls[:, k] +
                    following @ self.mass_input)
        # Positive fixed step: projected-gradient residual is valid at bounds
        # and for gamma != 1. No division by tiny late discount weights.
        projected = controls[:, k] - gradient / (2 * self.control_multiplier * self.problem.stage_multiplier)
        if self.problem.action_limit is not None:
            projected = projected.clamp(-self.problem.action_limit, self.problem.action_limit)
        optimality = ((controls[:, k] - projected) / model.output_scale).square().mean()
        return dict(adjoint_loss=adjoint, terminal_loss=terminal, optimality_loss=optimality)


def total_loss(terms, config, factor=1.0):
    result = weighted_loss(terms, config["loss"], factor)
    result = result + factor * config["loss"]["cost_gap_weight"] * terms["cost_gap_loss"]
    c = config["costate"]
    if c["enabled"]:
        result = result + c["supervision_weight"] * terms["costate_loss"]
        result = result + factor * (c["adjoint_weight"] * terms["adjoint_loss"] +
                                   c["terminal_weight"] * terms["terminal_loss"] +
                                   c["optimality_weight"] * terms["optimality_loss"])
    return result


def make_context(model, data):
    plant = CostatePhysics(model.problem).to(device=model.bias.device, dtype=model.bias.dtype)
    replay = ReplayData(data, model.problem)
    auxiliary = CostateData(data, model.problem, replay) if model.config["costate"]["enabled"] else None
    return plant, replay, auxiliary


def full_replay(model, data, indices, plant, replay):
    flat = prediction_tensor(model, data["branch"][indices], data["coordinates"],
                             model.config["training"]["prediction_chunk"])
    controls = flat.reshape(len(indices), model.problem.n_steps, model.problem.n_elements)
    initial, reference, teacher_states = replay.tensors(indices, model.bias)
    costs, state_errors, states = plant.replay(controls, initial, reference, teacher_states)
    teacher_costs = torch.as_tensor(data["J"][indices], device=flat.device, dtype=flat.dtype)
    terms = {name: flat.new_zeros(()) for name in TERM_NAMES}
    target = torch.as_tensor(data["U"][indices], device=flat.device, dtype=flat.dtype)
    terms.update(control_loss=((flat - target) / model.output_scale).square().mean(),
                 state_loss=state_errors.mean() / model.cost_loss_scale,
                 cost_loss=costs.mean() / model.cost_loss_scale,
                 cost_gap_loss=((costs - teacher_costs) / model.cost_loss_scale).square().mean())
    return terms, controls, costs, states, reference, teacher_states


@torch.no_grad()
def assess(model, data, indices, context=None, rows=None):
    """Same fixed full-grid metrics on TRAIN, validation and TEST partitions."""
    if len(indices) == 0:
        raise ValueError("Cannot assess an empty partition.")
    model.eval()
    plant, replay, auxiliary = context or make_context(model, data)
    config, ref = model.config, model.bias
    term_sums = dict.fromkeys(TERM_NAMES, 0.0)
    statistics = dict(u_square=0.0, u_target=0.0, u_max=0.0,
                      z_square=0.0, z_target=0.0, z_max=0.0,
                      p_square=0.0, p_target=0.0, p_max=0.0,
                      cost=0.0, gap_abs=0.0, gap_square=0.0)
    for start in range(0, len(indices), config["loss"]["rollout_batch_size"]):
        selection = indices[start:start + config["loss"]["rollout_batch_size"]]
        terms, controls, costs, states, reference, teachers = full_replay(model, data, selection, plant, replay)
        control_error = controls.flatten(1) - torch.as_tensor(data["U"][selection], device=ref.device, dtype=ref.dtype)
        state_error = states - teachers
        for prefix, difference, target in (("u", control_error, data["U"][selection]),
                                            ("z", state_error, data["X"][selection])):
            statistics[prefix + "_square"] += float(difference.square().sum())
            statistics[prefix + "_target"] += float(np.square(target).sum())
            statistics[prefix + "_max"] = max(statistics[prefix + "_max"], float(difference.abs().max()))
        if auxiliary is not None:
            times = np.arange(model.problem.n_steps + 1)
            prediction = costate_grid(model, data["branch"][selection], times)
            target_p = torch.as_tensor(auxiliary.labels(selection), device=ref.device, dtype=ref.dtype)
            difference = prediction - target_p
            terms["costate_loss"] = (difference / model.costate_scale).square().mean()
            terms.update(plant.residuals(model, data["branch"][selection], controls, states, reference, times[:-1]))
            statistics["p_square"] += float(difference.square().sum())
            statistics["p_target"] += float(target_p.square().sum())
            statistics["p_max"] = max(statistics["p_max"], float(difference.abs().max()))
        cost_array = costs.cpu().numpy().astype(float)
        gap = cost_array - data["J"][selection]
        statistics["cost"] += float(cost_array.sum())
        statistics["gap_abs"] += float(np.abs(gap).sum())
        statistics["gap_square"] += float(np.square(gap).sum())
        for name in TERM_NAMES:
            term_sums[name] += float(terms[name]) * len(selection)
        if rows is not None:
            for local, index in enumerate(selection):
                teacher_cost = float(data["J"][index])
                rows.append(dict(case_index=int(index), operator_cost=float(cost_array[local]),
                                 teacher_cost=teacher_cost, cost_gap=float(gap[local]),
                                 absolute_cost_gap=float(abs(gap[local])),
                                 relative_cost_gap=float(gap[local] / abs(teacher_cost))
                                 if abs(teacher_cost) > config["loss"]["scale_floor"] else None,
                                 control_rmse=float(control_error[local].square().mean().sqrt()),
                                 state_rmse=float(state_error[local].square().mean().sqrt())))
    count = len(indices)
    terms = {name: value / count for name, value in term_sums.items()}
    n_u = data["U"][indices].size
    n_z = data["X"][indices].size
    mse = statistics["u_square"] / n_u
    mean_cost, teacher_cost = statistics["cost"] / count, float(np.mean(data["J"][indices]))
    relative = lambda error, target: math.sqrt(error / target) if target > 1e-24 else None
    metrics = dict(cases=count, mse=mse, rmse=math.sqrt(mse), control_rmse=math.sqrt(mse),
                   relative_l2=relative(statistics["u_square"], statistics["u_target"]),
                   max_absolute_error=statistics["u_max"], state_rmse=math.sqrt(statistics["z_square"] / n_z),
                   state_relative_l2=relative(statistics["z_square"], statistics["z_target"]),
                   state_max_absolute_error=statistics["z_max"], mean_cost=mean_cost,
                   mean_teacher_cost=teacher_cost, mean_cost_gap=mean_cost - teacher_cost,
                   mean_absolute_cost_gap=statistics["gap_abs"] / count,
                   cost_gap_rmse=math.sqrt(statistics["gap_square"] / count),
                   relative_mean_cost_gap=(mean_cost - teacher_cost) / abs(teacher_cost)
                   if abs(teacher_cost) > config["loss"]["scale_floor"] else None,
                   **terms, total_loss=float(total_loss(terms, config)))
    metrics.update(costate_rmse=math.sqrt(statistics["p_square"] / n_z) if auxiliary is not None else None,
                   costate_relative_l2=relative(statistics["p_square"], statistics["p_target"])
                   if auxiliary is not None else None,
                   costate_max_absolute_error=statistics["p_max"] if auxiliary is not None else None)
    if auxiliary is None:
        # An absent auxiliary head is not a perfect (zero-error) costate.
        for name in ("costate_loss", "adjoint_loss", "terminal_loss", "optimality_loss"):
            metrics[name] = None
    if not all(value is None or math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Non-finite evaluation quantities.")
    return metrics


class CostateOperator(ControlOperator):
    @torch.no_grad()
    def predict_costate(self, problem, coordinates):
        if not self.config["costate"]["enabled"]:
            raise ValueError("This checkpoint has no costate head.")
        # Reuse all the original sensor, boundary and coordinate validation.
        self.predict(problem, coordinates)
        features = branch_values(problem, self.grids)[None]
        return costate_tensor(self.model, features, coordinates)[0].cpu().numpy()


def save_checkpoint(model, path, epoch, metrics):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    name = model.config["training"]["selection_metric"]
    torch.save(dict(format_version=3, architecture="initial_reference_control_costate_deeponet",
                    config=model.config, dataset_signature=dataset_signature(core_config(model.config)),
                    best_epoch=epoch, validation_mse=metrics["mse"], validation_mean_cost=metrics["mean_cost"],
                    selection_metric=name, selection_score=selection_score(metrics, name),
                    state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()}), temporary)
    os.replace(temporary, path)


def load_operator(path, device="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") == "initial_reference_control_deeponet":
        old = load_original(path, device)
        config = resolve_costate_config({**old.config, "costate": {"enabled": False}})
        config["loss"]["cost_gap_weight"] = 0.0
        old.model.config = config
        return CostateOperator(old.model, old.checkpoint_info)
    if checkpoint.get("format_version") != 3 or checkpoint.get("architecture") != "initial_reference_control_costate_deeponet":
        raise ValueError("Unsupported costate DeepONet checkpoint.")
    config = resolve_costate_config(checkpoint["config"])
    target, dtype = runtime(config["training"], device)
    kind = CostateDeepONet if config["costate"]["enabled"] else DeepONet
    model = kind(config).to(device=target, dtype=dtype)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    info = {key: checkpoint[key] for key in ("best_epoch", "validation_mse", "dataset_signature",
                                            "selection_metric", "selection_score", "validation_mean_cost")}
    return CostateOperator(model, info)


def sample_points(rng, count, steps, power):
    times = rng.random(count)
    times[count // 2:] **= power
    return np.minimum((times * steps).astype(int), steps - 1)


def train_operator(config, dataset_path, directory):
    config = resolve_costate_config(config)
    data = load_dataset(dataset_path, core_config(config))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings, losses, auxiliary_settings = config["training"], config["loss"], config["costate"]
    device, dtype = runtime(settings)
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    # Separate RNG for the auxiliary tasks preserves the original control
    # case/point sampling in paired with/without-costate experiments.
    rng = np.random.default_rng(settings["seed"])
    aux_rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], 371]))
    kind = CostateDeepONet if auxiliary_settings["enabled"] else DeepONet
    model = kind(config).to(device=device, dtype=dtype)
    p = model.problem
    train, validation, test = (data[key] for key in ("train_indices", "validation_indices", "test_indices"))
    model.fit_normalization(data["branch"][train], data["U"][train], data["J"][train])
    context = make_context(model, data)
    plant, replay, auxiliary = context
    if auxiliary is not None:
        scale = auxiliary_settings["scale"]
        if scale is None:
            scale = max(float(np.sqrt(np.mean(auxiliary.labels(train) ** 2))), losses["scale_floor"])
        model.costate_scale.fill_(scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
        T_max=settings["epochs"] * settings["steps_per_epoch"], eta_min=settings["final_learning_rate"])
    checkpoint = directory / ("deeponet_costate.pt" if auxiliary is not None else "deeponet_without_costate.pt")
    criterion = settings["selection_metric"]
    initial = assess(model, data, validation, context)
    best_score, best_epoch = selection_score(initial, criterion), 0
    save_checkpoint(model, checkpoint, 0, initial)
    history = []

    def record(epoch, stochastic, factor, train_metrics, validation_metrics):
        row = dict(epoch=epoch, physics_weight_factor=factor, **stochastic,
                   learning_rate=scheduler.get_last_lr()[0], selection_metric=criterion,
                   selection_score=selection_score(validation_metrics, criterion))
        weights = dict(control=losses["control_weight"], state=factor * losses["state_weight"],
                       cost=factor * losses["cost_weight"], cost_gap=factor * losses["cost_gap_weight"],
                       costate=auxiliary_settings["supervision_weight"] if auxiliary is not None else 0.0,
                       adjoint=factor * auxiliary_settings["adjoint_weight"] if auxiliary is not None else 0.0,
                       terminal=factor * auxiliary_settings["terminal_weight"] if auxiliary is not None else 0.0,
                       optimality=factor * auxiliary_settings["optimality_weight"] if auxiliary is not None else 0.0)
        row.update({"effective_" + key + "_weight": value for key, value in weights.items()})
        for prefix, metrics in (("train", train_metrics), ("validation", validation_metrics)):
            row.update({prefix + "_" + key: value for key, value in metrics.items()})
        history.append(row)

    stochastic_keys = ["batch_" + name for name in (*TERM_NAMES, "total_loss", "mean_cost")]
    record(0, dict.fromkeys(stochastic_keys), physical_weight_factor(config, 0),
           assess(model, data, train, context), initial)
    print(f"Training on {device}; costate={auxiliary is not None}; selection={criterion}; "
          f"initial validation J={initial['mean_cost']:.6g}", flush=True)
    started = time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        totals = dict.fromkeys(stochastic_keys, 0.0)
        factor = physical_weight_factor(config, epoch)
        physical_active = factor > 0 and (losses["state_weight"] > 0 or losses["cost_weight"] > 0 or
            losses["cost_gap_weight"] > 0 or (auxiliary is not None and any(
                auxiliary_settings[key] > 0 for key in ("adjoint_weight", "terminal_weight", "optimality_weight"))))
        for _ in range(settings["steps_per_epoch"]):
            cases = rng.choice(train, size=settings["functions_per_batch"], replace=True)
            n = settings["points_per_batch"]
            time_ids = sample_points(rng, n, p.n_steps, settings["time_sampling_power"])
            point_ids = time_ids * p.n_elements + rng.integers(0, p.n_elements, size=n)
            features = torch.as_tensor(data["branch"][cases], device=device, dtype=dtype)
            coordinates = torch.as_tensor(data["coordinates"][point_ids], device=device, dtype=dtype)
            targets = torch.as_tensor(data["U"][cases[:, None], point_ids[None, :]], device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            terms = {name: model.bias.new_zeros(()) for name in TERM_NAMES}
            terms["control_loss"] = ((model(features, coordinates) - targets) / model.output_scale).square().mean()
            if auxiliary is not None and auxiliary_settings["supervision_weight"] > 0:
                n_aux = auxiliary_settings["points_per_batch"]
                times = sample_points(aux_rng, n_aux, p.n_steps + 1, settings["time_sampling_power"])
                nodes = aux_rng.integers(0, p.n_elements - 1, size=n_aux)
                coords_p = np.c_[(nodes + 1) * p.length / p.n_elements, times * p.dt]
                target_p = torch.as_tensor(auxiliary.labels(cases)[:, times, nodes], device=device, dtype=dtype)
                terms["costate_loss"] = ((costate_tensor(model, features, coords_p) - target_p) /
                                          model.costate_scale).square().mean()
            mean_cost = model.bias.new_zeros(())
            if physical_active:
                selected = cases[:min(losses["rollout_batch_size"], len(cases))]
                full_terms, controls, costs, states, reference, _ = full_replay(model, data, selected, plant, replay)
                mean_cost = costs.mean()
                for name in ("state_loss", "cost_loss", "cost_gap_loss"):
                    terms[name] = full_terms[name]
                if auxiliary is not None and any(auxiliary_settings[key] > 0 for key in
                                                 ("adjoint_weight", "terminal_weight", "optimality_weight")):
                    count = min(auxiliary_settings["adjoint_steps_per_batch"], p.n_steps)
                    steps = np.unique(sample_points(aux_rng, count, p.n_steps, settings["time_sampling_power"]))
                    terms.update(plant.residuals(model, data["branch"][selected], controls, states, reference, steps))
            objective = total_loss(terms, config, factor)
            if not torch.isfinite(objective):
                raise FloatingPointError("Non-finite training loss; check scales and learning rate.")
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            values = {**terms, "total_loss": objective, "mean_cost": mean_cost}
            for name, value in values.items():
                totals["batch_" + name] += float(value.detach()) / settings["steps_per_epoch"]
        if not physical_active:
            for name in ("state_loss", "cost_loss", "cost_gap_loss", "adjoint_loss",
                         "terminal_loss", "optimality_loss", "mean_cost"):
                totals["batch_" + name] = None
        if auxiliary is None:
            for name in ("costate_loss", "adjoint_loss", "terminal_loss", "optimality_loss"):
                totals["batch_" + name] = None
        monitored = epoch % settings["validate_every"] == 0 or epoch == settings["epochs"]
        if monitored:
            # Test is deliberately absent here: it is evaluated only AFTER
            # selecting and restoring the best validation checkpoint.
            train_metrics = assess(model, data, train, context)
            val_metrics = assess(model, data, validation, context)
            record(epoch, totals, factor, train_metrics, val_metrics)
            score = selection_score(val_metrics, criterion)
            if score < best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(model, checkpoint, epoch, val_metrics)
        if epoch % settings["log_every"] == 0 or epoch == settings["epochs"]:
            last = history[-1]
            print(f"Epoch {epoch:5d} | batch loss={totals['batch_total_loss']:.3e} alpha={factor:.2f} | "
                  f"full-grid metrics at epoch {last['epoch']}: "
                  f"train u_RMSE={last['train_control_rmse']:.3e} J={last['train_mean_cost']:.6g}, "
                  f"val u_RMSE={last['validation_control_rmse']:.3e} J={last['validation_mean_cost']:.6g} | "
                  f"best epoch={best_epoch}", flush=True)
        ramp_end = losses["warmup_epochs"] + losses["ramp_epochs"] if losses["control_weight"] > 0 else 0
        if monitored and settings["patience"] and epoch - max(best_epoch, ramp_end) >= settings["patience"]:
            print(f"Early stopping at epoch {epoch}; restoring epoch {best_epoch}.", flush=True)
            break
    elapsed = time.perf_counter() - started
    operator = load_operator(checkpoint, str(device))
    final_context = make_context(operator.model, data)
    final_rows = []
    partitions = {}
    for name, selection in (("train", train), ("validation", validation), ("test", test)):
        rows = []
        partitions[name] = assess(operator.model, data, selection, final_context, rows)
        final_rows.extend({"split": name, **row} for row in rows)
    generalization = {
        "test_minus_train_control_rmse": partitions["test"]["control_rmse"] - partitions["train"]["control_rmse"],
        "test_minus_train_state_rmse": partitions["test"]["state_rmse"] - partitions["train"]["state_rmse"],
        "test_minus_train_normalized_cost_gap_rmse":
            (partitions["test"]["cost_gap_rmse"] - partitions["train"]["cost_gap_rmse"]) / float(operator.model.cost_loss_scale),
        "interpretation": "Train/test cost levels depend on case difficulty; compare errors and gaps to each case's own teacher.",
    }
    summary = dict(best_epoch=best_epoch, epochs_run=epoch, training_seconds=elapsed,
                   device=str(device), selection_metric=criterion, best_selection_score=best_score,
                   parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                   initial_validation_rmse=initial["rmse"], initial_validation_mean_cost=initial["mean_cost"],
                   **partitions, generalization=generalization, loss_config=losses, costate_config=auxiliary_settings,
                   loss_normalization=dict(control_scale=float(operator.model.output_scale),
                                           cost_scale=float(operator.model.cost_loss_scale),
                                           costate_scale=float(operator.model.costate_scale) if auxiliary is not None else None,
                                           automatic_scales_source="training split only"),
                   checkpoint=checkpoint.name, dataset_signature=str(data["signature"]),
                   split_unit="complete initial-state/reference pairs",
                   replay="Original full-order FEM/implicit Euler; no reduced modes",
                   costate_definition="M P_k = gradient_Xk of the absolute discounted discrete cost-to-go",
                   supervision=config["dataset"]["teacher"], feedback=False)
    write_json(directory / "training_summary.json", summary)
    write_json(directory / "config_used.json", config)
    for name, rows in (("training_history.csv", history), ("split_case_metrics.csv", final_rows)):
        with (directory / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"best_epoch": best_epoch, **partitions, "generalization": generalization}, indent=2, allow_nan=False), flush=True)
    return operator, summary


def evaluate_operator(operator, config, directory, dataset_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if config["sensors"] != operator.config["sensors"]:
        raise ValueError("Inference must use the checkpoint sensor grids.")
    problem = evaluation_problem(core_config(config))
    result = evaluate_case(operator, problem)
    result["method"] = "deeponet_with_costate" if operator.config["costate"]["enabled"] else "deeponet_without_costate"
    output = dict(example_cost=result["J"], feedback=False, checkpoint_selection=operator.checkpoint_info,
                  loss_config=operator.config["loss"], costate_config=operator.config["costate"])
    if config["evaluation"]["compare_ipopt"]:
        target = solve_magnetic_ipopt(problem)
        output["example_comparison"] = comparison(result, target["U"], target["X"], target["J"], "ipopt")
        save_results(target, directory / "example_ipopt", plots=config["evaluation"]["plots"])
    save_results(result, directory / "example_deeponet", plots=config["evaluation"]["plots"])
    if operator.config["costate"]["enabled"]:
        steps = np.arange(problem.n_steps + 1)
        features = branch_values(problem, operator.grids)[None]
        with torch.no_grad():
            predicted = costate_grid(operator.model, features, steps)[0].cpu().numpy()
        numerical = LinearMagneticModel(problem)
        arrays = dict(P=predicted, x=numerical.x[1:-1], t=numerical.t,
                      definition=np.asarray("M P_k = absolute discounted discrete value gradient"))
        if config["evaluation"]["compare_ipopt"]:
            label = reconstruct_costate(target["X"], numerical.reference_states, problem, numerical)
            arrays["P_teacher"] = label
            output["example_costate_rmse"] = float(np.sqrt(np.mean((predicted - label) ** 2)))
        save_npz(directory / "example_costate.npz", **arrays)
    if dataset_path is not None:
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")
        data = load_dataset(dataset_path)
        if str(data["signature"]) != operator.checkpoint_info["dataset_signature"]:
            raise ValueError("The evaluation dataset does not belong to this checkpoint.")
        context = make_context(operator.model, data)
        for name in ("train", "validation", "test"):
            output[name] = assess(operator.model, data, data[name + "_indices"], context)
    write_json(directory / "evaluation_summary.json", output)
    print(json.dumps(output, indent=2, allow_nan=False), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mode", choices=("generate", "train", "evaluate", "all"), default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--without-costate", action="store_true", help="Original control architecture, same runner and metrics.")
    parser.add_argument("--write-default-config", type=Path)
    args = parser.parse_args()
    if args.write_default_config:
        write_json(args.write_default_config, resolve_costate_config())
        return
    if args.checkpoint and args.mode != "evaluate":
        parser.error("--checkpoint is only used with --mode evaluate.")
    if args.dataset and args.mode in ("generate", "all"):
        parser.error("Use --dataset with train/evaluate, or let all generate into --out.")
    if args.mode == "evaluate":
        directory = args.out or Path("results_deeponet_without_costate" if args.without_costate else "results_deeponet_costate")
        checkpoint = args.checkpoint or directory / ("deeponet_without_costate.pt" if args.without_costate else "deeponet_costate.pt")
        operator = load_operator(checkpoint, args.device or "auto")
        if args.without_costate and operator.config["costate"]["enabled"]:
            parser.error("--without-costate cannot disable a head in an already trained costate checkpoint.")
        config = load_costate_config(args.config) if args.config else operator.config
        data_path = args.dataset or directory / "dataset.npz"
        evaluate_operator(operator, config, directory / "evaluation", data_path if args.dataset or data_path.exists() else None)
        return
    config = load_costate_config(args.config)
    if args.without_costate:
        config["costate"]["enabled"] = False
    if args.device:
        config["training"]["device"] = args.device
        config = resolve_costate_config(config)
    directory = args.out or Path("results_deeponet_costate" if config["costate"]["enabled"] else "results_deeponet_without_costate")
    data_path = args.dataset or directory / "dataset.npz"
    if args.mode in ("generate", "all"):
        data_path = generate_dataset(core_config(config), directory)
    if args.mode in ("train", "all"):
        if not data_path.exists():
            parser.error("Dataset not found. Generate it first, or supply --dataset.")
        operator, _ = train_operator(config, data_path, directory)
        if args.mode == "all":
            evaluate_operator(operator, config, directory / "evaluation", data_path)


if __name__ == "__main__":
    main()
